# !/usr/bin/python
# coding=utf-8
"""The Lightmap Baker's workflow, with no DCC.

What a bake is of, in which order it checks, renders, records and judges, what a
re-bake of what changed redoes and into which cells of which atlas, which folder
and file name a map takes, and how a split atlas is packed into one, are written
here once. The scene and the renderer are the host's: :class:`LightmapBakerBase`
reaches the scene through its records' host
(:class:`~pythontk.core_utils.engines.lighting.lightmap_host.LightmapHost`), and says
what it uses of the renderer its host binds beside it.
"""

import contextlib
import functools
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Type,
)

from pythontk.core_utils.engines.lighting.lightmap_records import LightmapRecordsBase
from pythontk.core_utils.engines.scene_export.bake_baseline import BakeBaseline, StaleReport
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.file_dependencies import FileDependencies
from pythontk.file_utils.temp_artifacts import TempArtifacts

if TYPE_CHECKING:
    from pythontk.str_utils.report_doc import ReportDoc

__all__ = ["LightmapBakeResult", "LightmapBakerBase"]


def _undo_step(label: str) -> Callable[[Callable], Callable]:
    """Decorate a method of a baker as one undo step of its host, called *label*."""

    def decorate(method: Callable) -> Callable:
        @functools.wraps(method)
        def run(self, *args, **kwargs):
            with self.RECORDS.HOST.undo_step(label):
                return method(self, *args, **kwargs)

        return run

    return decorate


@dataclass
class LightmapBakeResult:
    """What one :meth:`LightmapBakerBase.bake` did, the same shape in every host.

    Attributes:
        maps: ``{object: map path}``, every map the bake wrote and recorded.
        rects: ``{object: [scaleX, scaleY, offsetX, offsetY]}``, each object's
            engine binding into its map (the identity for a map of its own).
        excluded: Objects the scene's lightmap exclusion set left out. They
            keep any map they already had.
        hidden: Objects left out because the renderer shows nothing of them
            (:meth:`LightmapBakerBase.bake_targets`). They keep any map they
            already had. Empty in a host whose bakes include hidden objects.
        unbaked: Objects the bake was asked for and produced nothing for (a
            cancel, a failed render, no lightmap UVs, a re-bake's way of
            baking that was refused while another baked: the log says why).
            They keep any map they already had.
        moving: Objects left out because the scene's animation moves them
            (``LightmapHost.moving``): a map baked in one pose is wrong in every
            other (a door baked shut shows the cabinet's dark on its inside
            once it opens). They are out of the bake's render and the probe's
            room, the room's probe lights them, and a map one had is dropped.
        retired: Map files the bake superseded, set aside when the scene is
            saved (the Recycle Bin, or the ``superseded`` temp store) -- what
            its objects read before, that nothing reads now
            (:meth:`LightmapRecordsBase.superseding`).
        refused: Why nothing was baked, as a sentence for the artist, or
            ``None``.
        verdict: A warning about the finished maps' level (an unlit or a
            blown-out bake), as a sentence, or ``None``.
        probe: The reflection probe the bake captured of the room it lit
            (:meth:`LightmapBakerBase.bake_probe`), or ``None``.
        in_place: Objects written back into the cells they own in the atlas
            they read (:meth:`LightmapBakerBase._in_place_plan`): every other
            object reading it keeps every texel it had.
        repacked: ``{atlas file name: why}`` -- the atlases whose whole
            group re-baked into a fresh layout rather than in place, and why
            (a cell that no longer fits, a member new to it, one baked before
            cells were recorded).
        report: What :meth:`LightmapBakerBase.rebake_changed` found changed and
            re-baked (``StaleReport``), its ``in_place`` / ``repack`` as
            the bake did them; ``None`` for any other bake.
        cancelled: The artist cancelled it (``on_progress`` answered
            ``False``): what it finished is kept, nothing after it ran.
    """

    maps: Dict[str, str] = field(default_factory=dict)
    rects: Dict[str, List[float]] = field(default_factory=dict)
    excluded: List[str] = field(default_factory=list)
    hidden: List[str] = field(default_factory=list)
    unbaked: List[str] = field(default_factory=list)
    moving: List[str] = field(default_factory=list)
    retired: List[str] = field(default_factory=list)
    refused: Optional[str] = None
    verdict: Optional[str] = None
    probe: Optional[str] = None
    in_place: List[str] = field(default_factory=list)
    repacked: Dict[str, str] = field(default_factory=dict)
    report: Optional[StaleReport] = None
    cancelled: bool = False

    def __bool__(self) -> bool:
        return bool(self.maps)

    @property
    def files(self) -> List[str]:
        """The distinct map files, sorted: an atlas 40 objects share counts once."""
        return sorted(set(self.maps.values()))

    @property
    def folders(self) -> List[str]:
        """The distinct folders the maps go in, compared the way the disk does
        -- a map waiting in the session for the save, its home's."""
        spelled: Dict[str, str] = {}
        for path in self.maps.values():
            folder = os.path.dirname(LightmapRecordsBase._home(path))
            spelled.setdefault(os.path.normcase(os.path.abspath(folder)), folder)
        return sorted(spelled.values())


@dataclass
class _BakeLights:
    """Which of the scene's light shapes one bake renders with.

    :meth:`LightmapBakerBase._bake_lights` answers it once for the bake, its
    reflection probe, the all-lights-off refusal and the light audit, so none
    of them can disagree about what lights a map.

    Attributes:
        lights: Every light the bake renders with, on or off as authored: the
            scene's fixtures, or the Scope's with Include Scene Lighting off,
            and the environment's with Include Environment on.
        outside: The fixtures the Scope leaves out (Include Scene Lighting
            off), switched off for the bake.
        hidden: The *lights* switched off as authored, at a non-zero
            intensity, that Include Hidden Lights switches on (empty with it
            off).
    """

    lights: List[str] = field(default_factory=list)
    outside: List[str] = field(default_factory=list)
    hidden: List[str] = field(default_factory=list)


@dataclass
class _InPlacePlan:
    """Which of a bake's targets write back into their own atlas cells.

    :meth:`LightmapBakerBase._in_place_plan` decides it once per bake: the one
    decision point between writing an atlas in place and re-packing its whole
    group.

    Attributes:
        in_place: ``{atlas path: [targets]}`` -- written into their cells.
        readers: ``{atlas path: [objects]}`` -- every object reading each of
            those atlases, the targets among them.
        entries: ``{object: baseline entry}`` for every reader -- its cell,
            extent and size (``BakeBaseline``).
        rects: ``{object: [sx, sy, ox, oy]}`` -- each reader's published
            binding (its marker's ``scaleOffset``): where a held cell's seam
            is read.
        repack: ``{atlas file name: why}`` -- the atlases whose whole group
            re-bakes instead, and why.
        expand: The members those groups add to the bake.
        forks: ``{atlas path: the scene file that wrote it}`` -- in-place
            atlases another scene file wrote (a Save As copy's source): their
            cells are written into this scene's own copy of the atlas.
    """

    in_place: Dict[str, List[str]] = field(default_factory=dict)
    readers: Dict[str, List[str]] = field(default_factory=dict)
    entries: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    rects: Dict[str, List[float]] = field(default_factory=dict)
    repack: Dict[str, str] = field(default_factory=dict)
    expand: List[str] = field(default_factory=list)
    forks: Dict[str, str] = field(default_factory=dict)

    @property
    def placed(self) -> List[str]:
        """Every target written in place."""
        return [obj for objs in self.in_place.values() for obj in objs]


@dataclass
class _AtlasBake:
    """What :meth:`LightmapBakerBase._bake_atlas` did -- what the public
    :meth:`~LightmapBakerBase.bake_atlas` returns of it is :attr:`packed`.

    Attributes:
        packed: ``{object: (map path, rect)}``.
        cells: ``{object: {"cell", "extent", "size", "packing"}}`` -- where
            in its map each object was written, for the bake baseline
            (:meth:`LightmapRecordsBase.commit`'s ``cells``).
        in_place: Objects written back into their own cells.
        repacked: ``{atlas file name: why}`` -- groups re-packed whole.
    """

    packed: Dict[str, Tuple[str, List[float]]] = field(default_factory=dict)
    cells: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    in_place: List[str] = field(default_factory=list)
    repacked: Dict[str, str] = field(default_factory=dict)


class _LightmapBakerInternal:
    """The baker's parts: which meshes and folders, the cells of an atlas, the files."""

    #: The scene record the bakes are kept in, as the host binds it
    #: (:class:`LightmapRecordsBase`); its ``HOST`` is this baker's too.
    RECORDS: Type[LightmapRecordsBase] = LightmapRecordsBase

    #: What a bake the host renders is told and answers.
    _BakeLights = _BakeLights
    _InPlacePlan = _InPlacePlan
    _AtlasBake = _AtlasBake

    #: The kind folder lightmaps go to under the scene project's texture
    #: folder when no output directory is given -- by the API and by the
    #: panel's empty field alike, in every host.
    OUTPUT_SUBDIR: str = "lightmaps"

    # The scene record's names, for the callers that read them off the baker.
    LIGHTMAP_INFO_ATTR: str = LightmapRecordsBase.LIGHTMAP_INFO_ATTR
    FOUND_BY_HINT: str = LightmapRecordsBase.FOUND_BY_HINT
    FOUND_BY_SEARCH: str = LightmapRecordsBase.FOUND_BY_SEARCH

    #: The Exclude set, as a message names it.
    EXCLUDE_SET: str = "the Exclude set"
    #: Where a person reads the host's log.
    LOG_NAME: str = "the log"
    #: Why a mesh the renderer shows nothing of is left out, and what of it.
    HIDDEN_WHY: Tuple[str, str] = ("hidden", "the renderer shows none")
    #: What sets a light's level, and what to check when a bake is unlit.
    LIGHT_DIAL: str = "intensities"
    UNLIT_FIX: str = "check that they are on and bright enough."

    #: The keyword arguments :meth:`from_preset` passes on that no preset stores.
    _BEYOND_PRESET: Tuple[str, ...] = ("device",)

    #: Whether a bake records itself in the scene: off for a measurement, whose
    #: maps and probe land in the folder it is given.
    record: bool = True

    #: The switches a preset saved from a panel adds to its quality dials.
    PRESET_BOOL_KEYS: Tuple[str, ...] = (
        "adaptive",
        "include_scene_lights",
        "include_environment",
        "include_hidden_lights",
        "denoise",
        "beside_textures",
        "reflection_probe",
    )

    #: A fresh pack re-lays the lightmap layouts that are its own to move
    #: (:meth:`_refittable`) to the cells it plans for them (:meth:`atlas_plan`
    #: ``refit``, :meth:`_fit_layouts`). Off: every layout keeps its shape.
    refit_layouts: bool = True

    # A finished bake whose brightest map's mean sits below this is not a dark
    # look, it is an unlit render. The line separates two MEASURED populations:
    #   unlit  0.008  (a room lit only by intensity-1 normalized area lights)
    #          0.0283
    #   lit    1.0+   (the same room lit properly)
    #          4.14   (reconstructed linear mean)
    # 0.2 sits ~7x above the brightest measured failure and ~5x below the
    # dimmest measured success, almost exactly their geometric midpoint. A line
    # calibrated against the darkest case alone let a 0.0283 re-bake of a room
    # that had shipped out in silence.
    UNLIT_BAKE_MEAN: float = 0.2

    #: ...and at or above which it is not a bright room but a unit error
    #: upstream. A lightmap is scene-relative irradiance, so a correctly lit
    #: room lands within a few multiples of 1.0 whatever its exposure; this
    #: sits ~2 orders above a hot-but-real bake. The failure it was written for:
    #: an area light that reached a bake at 5.4e8 W saturated every atlas at the
    #: half-float ceiling and reported success.
    BLOWN_BAKE_MEAN: float = 64.0

    #: The prefix of the folder Combine cuts its tiles into (``TempArtifacts``:
    #: ``<temp>/<prefix>/<prefix>_<tag>``, so it counts twice).
    STAGING_PREFIX: str = "lightmap_combine"

    #: The probe's width bounds in texels (its height is half): half the bake's
    #: resolution, so it follows the tier -- 512 for mobile, 1024 for desktop.
    PROBE_WIDTH_RANGE: Tuple[int, int] = (256, 1024)

    #: The largest atlas :meth:`combine_sizes` offers, in px.
    COMBINE_MAX_SIZE: int = 8192

    #: The share of every object's cell edge a size must keep to count as
    #: keeping all its detail (:meth:`combine_sizes`): rounding to whole
    #: texels and block-aligned slots loses a hair of it at any size.
    COMBINE_KEEP: float = 0.97

    # Sanitize + write policy for every lightmap EXR this pipeline emits.
    # Irradiance is non-negative and the maps are consumed as half-precision
    # (BC6H is half), so values are clamped to [0, 65504] -- a float32
    # firefly above half-max would otherwise become inf in the half encode.
    HALF_FLOAT_MAX: float = 65504.0

    #: Whether the bake under way records its maps (:meth:`bake`, a
    #: recording baker): its maps then wait in the session until the scene is
    #: saved (``LightmapRecordsBase._stage``). Off for a mechanism called alone
    #: (:meth:`bake_separated`, :meth:`bake_atlas`, :meth:`bake_probe`), which
    #: writes into the folder it is given -- a bridge's bake, a script that
    #: places its maps itself. A cell written in place, Combine and a transfer
    #: record as they write, and always stage.
    _staging: bool = False

    #: The lighting switches a recorded rule carries, by attribute name.
    _RULE_SWITCHES: Tuple[str, ...] = (
        "include_scene_lights",
        "include_environment",
        "include_hidden_lights",
    )

    # Identity atlas transform: the object's 0-1 lightmap UVs map to the whole
    # texture (the per-object, non-atlased case). The record's constant.
    _IDENTITY_SCALE_OFFSET: Tuple[float, float, float, float] = (
        LightmapRecordsBase.IDENTITY_SCALE_OFFSET
    )

    #: How far, per axis, a re-baked object's atlas extent may drift from the
    #: one its cell was sized for and still be written back into it
    #: (``BakeBaseline.cell_fits``); ``None`` is the baseline's own
    #: ``CELL_TOLERANCE`` (10%).
    _IN_PLACE_TOLERANCE: Optional[float] = None

    #: Smallest atlas cell, in texels per axis: under this an object's
    #: lighting is a single color, and the published rect needs two texels
    #: per axis to aim at border-texel centers.
    _ATLAS_MIN_TEXELS: int = 4

    #: The slot grid every atlas cell's padded slot lies on, in texels: the
    #: 4 x 4 blocks BC6H (an engine's HDR lightmaps) and UASTC / ASTC (the web
    #: deliverable's KTX2) encode, so no block mixes two objects' light, and
    #: the first two mip levels with it.
    _ATLAS_BLOCK: int = 4

    #: Island coverage assumed for an object with no lightmap layout yet --
    #: ``create_lightmap_uvs`` packs one after the plan, against the cell.
    _UNWRAP_FILL: float = 0.75

    #: Crop a source into its cell only when the island's bbox leaves real
    #: dead space (either axis under this coverage). Auto-unwraps run near
    #: full 0-1 (a few percent of margin) and gain nothing from a crop --
    #: and their published rects then stay within the unit square.
    _CROP_MAX_COVERAGE: float = 0.85

    #: Rendered-dead rescue (see :meth:`_dilate_lightmap`): a texel at or
    #: below ``max(_DEAD_TEXEL_ABS, _DEAD_TEXEL_FRACTION * median lit
    #: luminance)`` is occluded geometry (below the floor slab, behind trim /
    #: a door leaf), not signal, and is refilled from lit neighbors. 1% of
    #: median sits ~20x under real contact shadow and ~10x over the GI
    #: leak-through measured inside occluded corridors.
    _DEAD_TEXEL_ABS: float = 1e-4
    _DEAD_TEXEL_FRACTION: float = 0.01

    #: Seam matching (:meth:`_seam_pairs`): two open edges are one 3D edge
    #: when both of one's endpoints lie this close to the other's line -- as a
    #: fraction of the atlas group's extent, and never more than a thousandth
    #: of its median edge -- so float noise in an instance's transform passes
    #: and a baseboard standing ~1 cm in front of a wall's edge (0.05% of a
    #: large room) does not. Their faces must also face the same way
    #: within :attr:`_SEAM_COPLANAR` (a wall meeting a floor shares an edge
    #: but not its light) and lie on OPPOSITE sides of the edge (a decal along
    #: a panel's border is not its neighbor).
    _SEAM_TOLERANCE: float = 1e-4
    _SEAM_COPLANAR: float = 0.99

    @contextlib.contextmanager
    def _staged(self, on: bool = True):
        """:attr:`_staging` set to *on* for the block (re-entrant)."""
        was, self._staging = self._staging, bool(on) or self._staging
        try:
            yield
        finally:
            self._staging = was

    # ------------------------------------------------------------------
    # What a bake is of
    # ------------------------------------------------------------------

    def _handed(self, objects: Optional[Iterable[Any]]) -> Iterable[Any]:
        """*objects*, or the selection for ``None``: what a bake was handed, read
        once (the lights among them are the Scope's own)."""
        return self.RECORDS.HOST.selected() if objects is None else objects

    @staticmethod
    def _leaf(name: str) -> str:
        """*name* as a message says it: the object's own, off the path to it."""
        return name.rsplit("|", 1)[-1]

    @classmethod
    def _listed(cls, names: Sequence[str]) -> str:
        """The first of *names*, for a message."""
        return ", ".join(map(cls._leaf, names[:8])) + (" ..." if len(names) > 8 else "")

    @classmethod
    def _targets(
        cls, objects: Optional[Iterable[Any]] = None
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """``(targets, hidden, excluded, moving)`` for *objects*, by name: the one
        scoping every bake entry runs. :meth:`bake_targets` is its first list;
        :meth:`bake` keeps all four for its report.

        Kept apart because only one of them is the Exclude set's doing: a mesh the
        set names counts as excluded whether or not it renders. Each group left
        out is logged by name.
        """
        meshes = cls.RECORDS.HOST.meshes_under(objects)
        if not meshes:
            return [], [], [], []
        in_set = cls.RECORDS.HOST.excluded()
        excluded = [m for m in meshes if m in in_set]
        rest = [m for m in meshes if m not in in_set]
        hidden = cls._unrendered(rest)
        if excluded:
            cls.logger.info(
                "Skipping %d object(s) in the lightmap exclusion set (%s); they "
                "still light the bake: %s",
                len(excluded),
                cls.EXCLUDE_SET,
                cls._listed(excluded),
            )
        if hidden:
            left_out = set(hidden)
            rest = [m for m in rest if m not in left_out]
        moving = cls._moving(rest)
        if moving:
            cls.logger.info(
                "Leaving out %d mesh(es) the animation moves: a map baked in one "
                "pose is wrong in every other, so they are out of the bake and its "
                "render, and the room's probe lights them: %s",
                len(moving),
                cls._listed(moving),
            )
            left_out = set(moving)
            rest = [m for m in rest if m not in left_out]
        return rest, hidden, excluded, moving

    @classmethod
    def _moving(cls, names: Sequence[str]) -> List[str]:
        """Those of *names* the animation moves, in their order."""
        if not names:
            return []
        moving = cls.RECORDS.HOST.moving(list(names))
        return [n for n in names if n in moving]

    def _drop_moving(self, moving: List[str]) -> List[str]:
        """Drop the maps the meshes among *moving* were baked with before (a recording
        bake only): each leaves the export's lightmaps, and the room's probe lights
        it. Returns those dropped."""
        if not moving or not self.record:
            return []
        baked = set(self.RECORDS.baked_objects())
        dropped = [m for m in moving if m in baked]
        if dropped:
            self.RECORDS.revert(dropped)
            self.logger.info(
                "Dropped the maps of %d mesh(es) the animation moves (baked in one pose, "
                "wrong in every other); the room's probe lights them: %s",
                len(dropped),
                self._listed(dropped),
            )
        return dropped

    @classmethod
    def _nothing_to_bake(
        cls, hidden: List[str], excluded: List[str], moving: Sequence[str] = ()
    ) -> str:
        """Why a bake whose every mesh was left out refused, as a sentence:
        each reason an object was left out for, with its count."""

        def are(count: int) -> str:
            return "the object is" if count == 1 else f"all {count} objects are"

        reasons = [
            f"{len(objs)} {why}"
            for objs, why in (
                (excluded, "in the Exclude set"),
                (hidden, cls.HIDDEN_WHY[0]),
                (moving, "moved by the animation"),
            )
            if objs
        ]
        if len(reasons) > 1:
            return f"Nothing to bake: {', '.join(reasons)}."
        if moving:
            return (
                f"Nothing to bake: {are(len(moving))} moved by the animation, and a map "
                "baked in one pose is wrong in every other; the room's probe lights them."
            )
        if hidden:
            return (
                f"Nothing to bake: {are(len(hidden))} {cls.HIDDEN_WHY[0]}, and "
                f"{cls.HIDDEN_WHY[1]}. Show them to bake them."
            )
        return f"Nothing to bake: {are(len(excluded))} in the Exclude set."

    # ------------------------------------------------------------------
    # Re-bake: what changed, each the way it was baked
    # ------------------------------------------------------------------

    def _stale_report(
        self,
        objects: Optional[List[str]] = None,
        reach: Optional[float] = None,
        lighting: bool = True,
        intensity: Optional[float] = None,
        output_dir: Optional[str] = None,
    ) -> StaleReport:
        """:meth:`stale_report`; *lighting* ``False`` leaves the lights out,
        *intensity* is the one the re-bake applies (``None``: not asked)."""
        HOST = self.RECORDS.HOST
        ids = None if objects is None else HOST.meshes_under(list(objects))
        scope = (
            list(objects) if objects is not None else self.RECORDS.baked_objects()
        )

        def lit(rule):
            # The lighting now, read by a recorded rule as a re-bake lights by
            # it; ``None`` (recorded without one): this baker's over *scope*.
            with self._lit_as(rule):
                return self._lighting_state(scope)

        # The scene and its lighting read as the bake rendered them, at rest:
        # one bracket, the playhead moved once.
        with HOST.at_rest():
            current = self.RECORDS.scene_state()
            report = BakeBaseline.assess(
                self.RECORDS.bake_state(),
                current,
                lighting=lit if lighting else None,
                missing=self.RECORDS._missing_maps(),
                reach=1.0 if reach is None else float(reach),
                objects=ids,
            )
        report = replace(
            report, out_of_bake=tuple(self._out_of_bake(ids)), **self._split_fields()
        )
        return self._planned(report, intensity, output_dir)

    def _planned(
        self,
        report: StaleReport,
        intensity: Optional[float] = None,
        output_dir: Optional[str] = None,
    ) -> StaleReport:
        """*report* with the packing plan its targets would bake by
        (:meth:`_in_place_plan`, into the folders :meth:`_bake_folders`
        names): ``in_place``, ``repack``, ``joining`` and ``forked``.
        Read-only."""
        if not report.targets:
            return report
        targets = list(report.targets)
        with self._cached_reads():
            try:
                folders = self._bake_folders(targets, output_dir)
            except ValueError:  # no project: the bake refuses before it plans
                folders = None
            placing = self._in_place_plan(targets, intensity=intensity, folders=folders)
        return replace(
            report,
            in_place=tuple(sorted(placing.placed)),
            repack=dict(placing.repack),
            joining=tuple(sorted(placing.expand)),
            forked={os.path.basename(a): w for a, w in placing.forks.items()},
        )

    @staticmethod
    def _check_rebake_packing(packing: Optional[str]) -> None:
        if packing not in (None, "atlas", "per_object"):
            raise ValueError(
                f"packing must be None, 'atlas' or 'per_object', got {packing!r}"
            )

    def _rebake(
        self,
        report: StaleReport,
        packing: Optional[str],
        label: str,
        bake_kwargs: Dict[str, Any],
    ) -> LightmapBakeResult:
        """Bake *report*'s targets the way each was RECORDED as baked.

        One :meth:`bake` per way of baking -- packed (atlases first; *packing*
        forces one way) and lit (the recorded rule, :meth:`_lit_as`; ``None``:
        none recorded) -- the reflection probe after the last (that way
        refused, once after the ways, lit as the last that baked). A way refused
        (its lights all off, say) costs only its own objects: they are
        reported unbaked and the rest still bake; ``refused`` only when every
        way was. The shared body of :meth:`rebake_changed` and :meth:`rebake`;
        the caller holds the folders (:meth:`_keeping_folders`).
        """
        result = LightmapBakeResult(report=report)
        if not report.targets:
            result.refused = report.summary()
            return result
        self.logger.info("%s: %s", label, report.summary())
        for line in report.lines():
            self.logger.info("  %s", line)
        recorded = self.RECORDS.bake_state()
        rules = BakeBaseline.lighting_rules(recorded)
        passes: List[Tuple[str, Optional[Dict[str, Any]], List[str]]] = []
        for target in report.targets:
            chosen = packing or (recorded["objects"].get(target) or {}).get("packing")
            chosen = chosen if chosen in ("atlas", "per_object") else "atlas"
            rule = rules.get(target)
            same = next((p for p in passes if p[:2] == (chosen, rule)), None)
            if same is None:
                passes.append((chosen, rule, [target]))
            else:
                same[2].append(target)
        passes.sort(key=lambda p: p[0] != "atlas")

        bake_kwargs = dict(bake_kwargs)
        on_progress = bake_kwargs.pop("on_progress", None)
        cancelled = False

        def tick(done: int, total: int, name: str) -> bool:
            nonlocal cancelled
            keep = on_progress(done, total, name)
            cancelled = cancelled or keep is False
            return keep

        probe = self.reflection_probe
        not_baked: List[str] = []
        part = None
        lit_last = None  # the rule of the last way that baked
        try:
            for i, (chosen, rule, targets) in enumerate(passes):
                # One probe, of the room as the LAST bake leaves it.
                self.reflection_probe = probe and i == len(passes) - 1
                with self._lit_as(rule):
                    part = self.bake(
                        targets,
                        packing=chosen,
                        on_progress=tick if on_progress is not None else None,
                        **bake_kwargs,
                    )
                self._merge_result(result, part)
                if part.maps:
                    lit_last = rule
                if cancelled:
                    break
                if part.refused and not part.maps:
                    # The objects the refusal did not already report (one
                    # left nothing to bake names its hidden, excluded, moving).
                    told = set(part.excluded) | set(part.hidden) | set(part.moving)
                    missed = [t for t in targets if t not in told]
                    if missed:
                        self.logger.warning(
                            "%s: %d not baked: %s", label, len(missed), part.refused
                        )
                    not_baked.extend(missed)
        finally:
            self.reflection_probe = probe
        last_refused = part is not None and not part.maps
        if probe and not cancelled and result.maps and last_refused:
            # The probe was the last way's to take, and that way was refused:
            # taken once, lit as the last way that baked (bake's own guard).
            try:
                with self._lit_as(lit_last), self._lighting(list(result.maps)):
                    with self._staged(self.record):
                        result.probe = self.bake_probe(result.maps)
            except Exception as e:
                self.logger.warning("Reflection probe not captured: %s", e)
        if result.maps:
            result.refused = None
            result.unbaked.extend(o for o in not_baked if o not in result.unbaked)
        result.report = replace(
            report, in_place=tuple(result.in_place), repack=dict(result.repacked)
        )
        return result

    @classmethod
    def _map_records(cls) -> List[Dict[str, Any]]:
        """Every lightmap the scene reads, as :meth:`StaleReport.doc` takes
        it: file, folder, readers, writer and size; the probe has no
        readers. A map waiting in the session for the save
        (``LightmapRecordsBase._stage``) gives the file it becomes then
        (``saves_to``), and that one's folder."""
        from pythontk.img_utils._img_utils import ImgUtils

        writers = cls.RECORDS._writers()
        rows = []
        for dep in cls.RECORDS.lightmap_dependencies() or []:
            path = dep.get("path") or None
            readers = list(dep.get("objects") or [])
            home = cls.RECORDS._home(path) if path else None
            saves_to = home if home != path else None
            rows.append(
                {
                    "map": dep["map"],
                    "path": path,
                    "saves_to": saves_to,
                    "folder": cls.RECORDS._portable_dir(saves_to)
                    if saves_to
                    else dep.get("dir"),
                    "objects": readers,
                    "writer": cls.RECORDS.foreign_writer(dep["map"], writers),
                    "size": ImgUtils.get_image_size(path) if path else None,
                    "probe": not readers,
                }
            )
        return rows

    @staticmethod
    def _merge_result(into: LightmapBakeResult, part: LightmapBakeResult) -> None:
        """Fold one of :meth:`rebake_changed`'s bakes into its result."""
        into.maps.update(part.maps)
        into.rects.update(part.rects)
        for name in ("excluded", "hidden", "unbaked", "moving", "retired", "in_place"):
            getattr(into, name).extend(getattr(part, name))
        into.repacked.update(part.repacked)
        into.refused = into.refused or part.refused
        into.cancelled = into.cancelled or part.cancelled
        into.verdict = part.verdict or into.verdict
        into.probe = part.probe or into.probe

    # ------------------------------------------------------------------
    # Which lights, and which folder
    # ------------------------------------------------------------------

    def _light_rule(self, ids) -> Dict[str, Any]:
        """The rule a bake lights by, as the baseline records it (``@rule``).

        The lighting switches, and with Include Scene Lighting off the
        Scope's lights by id (*ids*: those the bake resolved, the environment
        not among them) -- what :meth:`_lit_as` re-applies, so a re-bake and
        a dry run read the lights this bake did. Inside :meth:`_lit_as`, the
        rule in force, as recorded. One shape in every host.
        """
        held = getattr(self, "_rule", None)
        if held is not None:
            return dict(held)
        rule: Dict[str, Any] = {k: bool(getattr(self, k)) for k in self._RULE_SWITCHES}
        rule["scope"] = None if self.include_scene_lights else sorted(ids)
        return rule

    @contextlib.contextmanager
    def _lit_as(self, rule: Optional[Dict[str, Any]]):
        """Light the bakes in this block by a recorded *rule* -- handed back after.

        Its switches (:attr:`_RULE_SWITCHES`), whatever this baker's say, and
        with Include Scene Lighting off its Scope's lights by id
        (:meth:`_bake_lights`), whatever a bake is handed: how a re-bake
        lights each object the way it was baked, and a dry run reads the
        lights that bake used. ``None`` (no rule recorded): this baker's own.
        """
        if not rule:
            yield
            return
        was = {k: getattr(self, k) for k in self._RULE_SWITCHES}
        held = getattr(self, "_rule", None)
        try:
            for k in self._RULE_SWITCHES:
                if k in rule:
                    setattr(self, k, bool(rule[k]))
            self._rule = dict(rule)
            yield
        finally:
            for k, value in was.items():
                setattr(self, k, value)
            self._rule = held

    @contextlib.contextmanager
    def _keeping_folders(self, keep: bool = True):
        """Place each map the bakes in this block rewrite in the folder it is
        in now -- handed back after. How a re-bake updates a bake where it
        lies: the output folder takes only a map with no file yet
        (:meth:`_homes`). *keep* ``False`` leaves the bake's folders as they
        are (a re-bake told to relocate)."""
        held = self._keep_folders
        self._keep_folders = bool(keep)
        try:
            yield
        finally:
            self._keep_folders = held

    @classmethod
    def _probe_folder(cls, maps: Optional[Dict[str, str]]) -> Optional[str]:
        """The folder most of *maps* landed in, else the scene's first lightmap folder."""
        folders = Counter(os.path.dirname(path) for path in (maps or {}).values())
        if folders:
            return folders.most_common(1)[0][0]
        found = cls.RECORDS.search_dirs()
        return found[0] if found else None

    @contextlib.contextmanager
    def _cached_reads(self):
        """Hold the per-object scene reads one bake repeats, for that bake only.

        A bake asked each object for its texture set two or three times (the
        stem that names its map, the folder :attr:`beside_textures` puts it
        in, its atlas's name) and read its lightmap UV layout three times, two
        of them by switching the current UV set (the tile size plan, the
        coverage mask, the crop), and its surface area as often (the plan, the
        cell, the shape pack). None changes during a bake -- nothing in
        it edits a material, and the one UV edit, a fresh pack re-laying its
        layouts (:meth:`_fit_layouts`), drops their reads -- so each is read
        once. Re-entrant: an
        inner bake step shares the outer one's reads, and nothing outlives the
        outermost, so a scene edited between two bakes is read afresh.
        """
        if getattr(self, "_reads", None) is not None:
            yield
            return
        self._reads = defaultdict(dict)
        try:
            yield
        finally:
            self._reads = None

    def _cached(self, kind: str, obj: str, read: Callable[[str], Any]) -> Any:
        """*read(obj)*, once per bake while :meth:`_cached_reads` holds."""
        reads = getattr(self, "_reads", None)
        if reads is None:
            return read(obj)
        cache = reads[kind]
        if obj not in cache:
            cache[obj] = read(obj)
        return cache[obj]

    def _forget(self, obj: str) -> None:
        """Drop the bake's reads of *obj* (:meth:`_cached_reads`): its layout
        changed, so what follows reads it as it now is."""
        for cache in (getattr(self, "_reads", None) or {}).values():
            cache.pop(obj, None)

    def _bake_folders(
        self,
        targets: List[str],
        output_dir: Optional[str] = None,
        homes: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        """``{target: folder}`` -- where a bake of *targets* writes each map.

        Its entry in *homes* (:meth:`_homes`, read here when ``None``: the
        folder its map is in while a re-bake keeps folders, else its texture
        folder under :attr:`beside_textures`), else *output_dir* (``None``:
        the bake's default). One answer for the bake's in-place plan and the
        dry run's (:meth:`_in_place_plan`'s *folders*).

        Raises:
            ValueError: *output_dir* is ``None`` and the scene has no project.
        """
        output_dir = output_dir or self.RECORDS.HOST.output_dir(self.OUTPUT_SUBDIR)
        if homes is None:
            homes = self._homes(targets)
        return {t: (homes or {}).get(t) or output_dir for t in targets}

    def _homes(self, objects: List[str]) -> Optional[Dict[str, str]]:
        """``{object: folder}`` a bake places each map in, or ``None``: every
        map in the bake's output folder.

        While a re-bake keeps folders (:meth:`_keeping_folders`), the folder
        of the map each object reads now; else, with :attr:`beside_textures`,
        its texture set's (:meth:`_texture_homes`). An object with neither
        takes the output folder -- as does one whose map is outside the
        scene's project and not this scene's own (a referenced module's, a
        Save As source's in another project): a re-bake there wrote this
        scene's maps into a folder it does not own, which a copy of the
        project alone then lacked.
        """
        if not (self._keep_folders or self.beside_textures):
            return None
        homes = self._texture_homes(objects) if self.beside_textures else {}
        if self._keep_folders:
            wanted = set(objects)
            project = self.RECORDS.project_root()
            writers = self.RECORDS._writers()
            # A map waiting in the session for the save is placed by its home.
            homes.update(
                (t, os.path.dirname(p))
                for t, n, p in (
                    (t, n, self.RECORDS._home(p) if p else p)
                    for t, n, p in self.RECORDS._reads()
                )
                if p
                and t in wanted
                and (
                    not project
                    or FileUtils.is_under(os.path.abspath(p), project)
                    or self.RECORDS.wrote(n, writers)
                )
            )
        return homes

    # ------------------------------------------------------------------
    # An atlas, and the cells of it a re-bake writes
    # ------------------------------------------------------------------

    def _plan_cells(
        self,
        plan: Dict[str, List[Tuple[str, List[float]]]],
        packed: Dict[str, Tuple[str, List[float]]],
    ) -> Dict[str, Dict[str, Any]]:
        """``{object: {"cell", "extent", "size", "packing"}}`` for the bake baseline.

        Each packed object's plan cell, the :meth:`_atlas_extent` it was sized
        for and the atlas size -- what a later bake checks before writing it
        back in place (:meth:`_in_place_plan`). A group whose members did not
        land in one file (its pack failed, each kept its own map) is recorded
        per-object, with no cell.
        """
        cells: Dict[str, Dict[str, Any]] = {}
        for entries in plan.values():
            files = {packed[n][0] for n, _rect in entries if n in packed}
            for name, rect in entries:
                if name not in packed:
                    continue
                if len(files) == 1:
                    cells[name] = {
                        "cell": [float(v) for v in rect],
                        "extent": [float(v) for v in self._atlas_extent(name)],
                        "size": int(self.resolution),
                        "packing": "atlas",
                    }
                else:
                    cells[name] = {
                        "packing": "per_object",
                        "size": int(self.resolution),
                    }
        return cells

    def _in_place_plan(
        self,
        targets: List[str],
        intensity: Optional[float] = None,
        folders: Optional[Dict[str, str]] = None,
        expand: bool = True,
    ) -> _InPlacePlan:
        """Which *targets* write back into their own atlas cells -- the one decision point.

        Each atlas group (:meth:`_atlas_keys`) is decided whole, against the
        atlases it owns (:meth:`_atlas_files`) -- an atlas is the group's
        most of whose readers are. One that owns none bakes as any group
        does. One that owns ONE goes in place when every target of it can
        (:meth:`_in_place_refusal`): the atlas is on disk at this
        bake's :attr:`resolution` and in the folder the bake writes the group
        to, every object reading it has a recorded cell (the bake baseline,
        :meth:`LightmapRecordsBase.bake_state`) at the intensity this bake
        applies, and each target reads it already and still fits its cell.
        An atlas another scene file wrote (a Save As copy's source,
        :meth:`LightmapRecordsBase.foreign_writer`) goes in place too, into this
        scene's own copy of it (``forks``): the source keeps its file.

        Otherwise -- or when the group owns two atlases, a split an earlier
        partial bake left, or one material in two shading groups baked before
        they were one group (a map an atlas bake gave a group of one counts;
        :meth:`_splits`) -- its WHOLE group re-bakes into a
        fresh layout: with *expand*, every object reading those atlases whose
        primary material is still the group's joins the bake (``repack`` says
        why, once). That heals a legacy split, and a legacy atlas baked before
        cells were recorded, once; their next partial re-bake goes in place.
        A bridge's bake records its cells too; one that returned none re-packs
        its group the first time, as a legacy atlas does.

        Read-only: nothing is baked or written.

        Parameters:
            targets: The names of the meshes the bake renders.
            intensity: The multiplier the bake applies; ``None`` does not ask
                (the dry run, which does not know it).
            folders: ``{target: folder}`` the bake writes each to; ``None``
                does not ask.
            expand: Whether a group that cannot go in place brings its other
                members into the bake (a pack of maps already rendered cannot).
        """
        plan = _InPlacePlan()
        if not targets:
            return plan
        targets = list(dict.fromkeys(targets))
        found = self._atlas_files(targets)
        if found is None:
            return plan  # every map is its object's own
        markers, entries, group = found.markers, found.entries, found.group
        by_file, spelled, lone = found.by_file, found.spelled, found.lone
        chosen = set(targets)
        for key in dict.fromkeys(group[t] for t in targets):
            files = sorted(found.owned.get(key, ()))
            if not files or (len(files) == 1 and files[0] in lone):
                continue
            members = [t for t in targets if group[t] == key]
            if len(files) > 1:
                why = (
                    f"{len(files)} atlases split this material ("
                    + ", ".join(os.path.basename(spelled[f]) for f in files)
                    + ")"
                )
            elif set(by_file[files[0]]) <= chosen:
                # In place pays only for a partial re-bake (the untouched cells
                # keep their texels); every reader re-baking renders every cell
                # either way, and a fresh layout is denser (re-laid, refit).
                why = "every object reading it re-bakes: laid out afresh"
            else:
                why = self._in_place_refusal(
                    spelled[files[0]],
                    members,
                    by_file[files[0]],
                    entries,
                    markers,
                    intensity,
                    folders,
                )
            if why is None:
                atlas = spelled[files[0]]
                plan.in_place[atlas] = members
                plan.readers[atlas] = list(by_file[files[0]])
                writer = self.RECORDS.foreign_writer(os.path.basename(atlas))
                if writer:  # a Save As copy's source still reads it
                    plan.forks[atlas] = writer
                for reader in by_file[files[0]]:
                    plan.entries[reader] = entries[reader]
                    plan.rects[reader] = [
                        float(v)
                        for v in markers[reader].get(
                            "scaleOffset", self._IDENTITY_SCALE_OFFSET
                        )
                    ]
                continue
            extra = list(
                dict.fromkeys(
                    r
                    for f in files
                    for r in by_file[f]
                    if r not in chosen and group[r] == key
                )
            )
            if expand and extra:
                n = len(extra)
                why += f"; its {n} other member{'s' if n != 1 else ''} re-bake with it"
                plan.expand.extend(r for r in extra if r not in plan.expand)
            for f in files:
                plan.repack[os.path.basename(spelled[f])] = why
        return plan

    def _atlas_files(
        self, objects: List[str] = ()
    ) -> "Optional[BakeBaseline.AtlasFiles]":
        """The atlases the scene's objects read and the atlas group owning
        each, with *objects*' groups read beside theirs; ``None`` when every
        map is its object's own (nothing to write into, nothing split).

        Each atlas is the group's most of its readers belong to: a reader
        whose material changed since (Texture Combine's merge, a reassigned
        object) is new to its NEW group's atlas, never the owner of its old.
        Groups are :meth:`_atlas_keys`', so a material in two shading groups
        owns both maps they baked -- a split. Read-only.
        """
        markers = self.RECORDS._markers()
        path_of = {t: p for t, _n, p in self.RECORDS._reads() if p}
        return BakeBaseline.atlas_files(
            markers, path_of, self.RECORDS.bake_state(), self._atlas_keys, objects
        )

    def _splits(self) -> Dict[str, Tuple[List[str], List[str]]]:
        """``{atlas group: (map paths, objects)}`` -- each group that reads
        more than one map (one material in two shading groups, or a
        duplicate, baked apart before :meth:`_atlas_keys` grouped them): its
        maps, most-read first, and the group's objects reading them. What
        :meth:`combine` packs into one atlas, and what the Manage table names
        *split*. Read-only."""
        found = self._atlas_files()
        return {} if found is None else found.splits()

    def _split_fields(self) -> Dict[str, Dict[str, Tuple[str, ...]]]:
        """``StaleReport``'s ``split`` and ``split_materials`` from
        :meth:`_splits`: each split map's group maps, and the materials its
        objects use -- more than one is a duplicate still in the scene."""
        split: Dict[str, Tuple[str, ...]] = {}
        materials: Dict[str, Tuple[str, ...]] = {}
        for paths, readers in self._splits().values():
            names = tuple(os.path.basename(p) for p in paths)
            used = tuple(sorted(set(self._materials_of(readers))))
            for name in names:
                split[name], materials[name] = names, used
        return {"split": split, "split_materials": materials}

    def _in_place_refusal(
        self,
        atlas: str,
        members: List[str],
        readers: List[str],
        entries: Dict[str, Dict[str, Any]],
        markers: Dict[str, Dict[str, Any]],
        intensity: Optional[float],
        folders: Optional[Dict[str, str]],
    ) -> Optional[str]:
        """Why *members* cannot be written back into their cells of *atlas*, or ``None``.

        The checks :meth:`_in_place_plan` documents, cheapest first, the
        first that fails worded for the log and the report.
        """
        from pythontk.img_utils._img_utils import ImgUtils

        name = os.path.basename(atlas)
        res = int(self.resolution)
        size = ImgUtils.get_image_size(atlas)
        if not size:
            return f"{name} cannot be read"
        if tuple(size) != (res, res):
            return f"it is {size[0]} x {size[1]} px, this bake {res} px"
        if folders:
            home = os.path.normcase(
                os.path.dirname(os.path.abspath(self.RECORDS._home(atlas)))
            )
            wanted = {
                os.path.normcase(os.path.abspath(folders[m]))
                for m in members
                if folders.get(m)
            }
            if wanted and wanted != {home}:
                return "this bake writes its maps to another folder"
        untracked = [r for r in readers if not (entries.get(r) or {}).get("cell")]
        if untracked:
            return (
                f"{len(untracked)} of its {len(readers)} readers have no recorded "
                "cell (baked before change tracking, or by a bridge that "
                "returned none)"
            )
        other = [
            r
            for r in readers
            if entries[r].get("packing") != "atlas"
            or entries[r].get("size") != res
            or entries[r].get("map") != name.lower()
        ]
        if other:
            return f"{len(other)} of its readers were recorded against another map"
        if intensity is not None:
            for reader in readers:
                was = float(markers[reader].get("intensity", 1.0))
                if abs(was - float(intensity)) > 1e-6 * max(1.0, abs(was)):
                    return f"it holds intensity {was:g}, this bake {float(intensity):g}"
        for member in members:
            leaf = self._leaf(member)
            if member not in readers:
                return f"{leaf} is new to it"
            recorded = entries[member]["extent"]
            now = [float(v) for v in self._atlas_extent(member)]
            if not BakeBaseline.cell_fits(recorded, now, self._IN_PLACE_TOLERANCE):
                area = (now[0] * now[1]) / max(
                    (recorded or [1.0, 1.0])[0] * (recorded or [1.0, 1.0])[1], 1e-12
                )
                return f"{leaf}: its cell no longer fits ({area - 1.0:+.0%} area)"
        return None

    def _write_in_place(
        self,
        atlas: str,
        tiles: Dict[str, str],
        placing: _InPlacePlan,
        intensity: float = 1.0,
        regions: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
        claims: Optional[Dict[str, FrozenSet[str]]] = None,
        used: Optional[set] = None,
    ) -> Dict[str, Tuple[str, List[float]]]:
        """:meth:`_pack_in_place` -- into this scene's own copy of an atlas
        another scene file wrote (:attr:`_InPlacePlan.forks`, a Save As
        copy's source), whose file stays as it was: every reader here then
        reads the copy (``LightmapRecordsBase.fork_lightmap``). The one way every
        in-place write goes, so none writes a file another scene reads -- nor
        the one the scene file on disk reads: the atlas, cells and all, is
        written to the session until the scene is saved
        (``LightmapRecordsBase._stage``).

        A fork's name is the bake's once chosen: taken in *used* (the paths
        this bake has named) and claimed by its readers in *claims* (mutated),
        which were read before the copy existed -- so neither the next fork
        nor :meth:`pack_atlas`'s groups, handed the same two, can name an
        atlas of their own onto it.

        Raises:
            Whatever :meth:`_pack_in_place` raises; nothing is re-stamped.
        """
        dest = self.RECORDS._stage(atlas)
        forked = atlas in placing.forks
        if forked:
            if claims is None:
                claims = self.RECORDS.claims()
            dest = self._unique_atlas_path(
                self.RECORDS._pending().folder(os.path.dirname(atlas)),
                os.path.splitext(os.path.basename(atlas))[0],
                set() if used is None else used,
                claims=claims,
                owners=placing.readers[atlas],
            )
        written = self._pack_in_place(
            atlas, tiles, placing, intensity, regions, dest=dest
        )
        if written and forked:
            key = os.path.basename(dest).lower()
            claims[key] = claims.get(key, frozenset()) | frozenset(
                placing.readers[atlas]
            )
        if written and os.path.basename(dest) != os.path.basename(atlas):
            self.RECORDS.fork_lightmap(
                os.path.basename(atlas), os.path.basename(dest)
            )
            self.logger.info(
                "%s was written by %s: copied to %s, which its readers here "
                "now read; the original is as it was.",
                os.path.basename(atlas),
                placing.forks[atlas],
                os.path.basename(dest),
            )
        return written

    def _cells_mask(self, cells: List[List[float]]) -> Any:
        """``(resolution, resolution)`` bool: the texels of *cells* -- exact
        (``ImgUtils.atlas_pixel_rects``, the rounding placement uses),
        clamped to the frame both ways: a rect edge that rounds past it would
        otherwise leave the frame outside the mask."""
        import numpy as np

        from pythontk.img_utils._img_utils import ImgUtils

        mask = np.zeros((self.resolution, self.resolution), dtype=bool)
        if not cells:
            return mask
        h, w = mask.shape
        for row0, row1, col0, col1 in ImgUtils.atlas_pixel_rects(
            cells, self.resolution
        ):
            mask[
                max(row0, 0) : min(max(row1, 0), h), max(col0, 0) : min(max(col1, 0), w)
            ] = True
        return mask

    @staticmethod
    def _to_region_rect(region: Tuple[float, float, float, float]) -> List[float]:
        """The ``scaleOffset`` taking layout uv into *region*'s own 0-1 frame."""
        u0, v0, u1, v1 = region
        su, sv = u1 - u0, v1 - v0
        return [1.0 / su, 1.0 / sv, -u0 / su, -v0 / sv]

    @classmethod
    def _onto_layout(cls, rect, obj, regions) -> List[float]:
        """*rect*, which maps the map of *obj*'s own 0-1 -- its REGION's, when
        *regions* names it -- as the binding the engine applies to LAYOUT uv
        (the layout -> region step folded in)."""
        from pythontk.img_utils._img_utils import ImgUtils

        if not regions or obj not in regions:
            return list(rect)
        return list(ImgUtils.compose_rect(rect, cls._to_region_rect(regions[obj])))

    def _atlas_gutter(self) -> int:
        """Bleed margin (px) freed around each rect, scaled to the atlas resolution."""
        return max(2, self.resolution // 256)

    @staticmethod
    def _edges_in_atlas(edges, rect):
        """:meth:`_boundary_edges` rows with their UVs taken through *rect* --
        atlas space, so members with different rects can be matched as one."""
        sx, sy, ox, oy = (float(v) for v in rect)
        out = edges.copy()
        out[:, [6, 8]] = edges[:, [6, 8]] * sx + ox
        out[:, [7, 9]] = edges[:, [7, 9]] * sy + oy
        return out

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def _place_unpacked(
        self,
        packed: Dict[str, Tuple[str, Optional[List[float]]]],
        output_dir: str,
        homes: Optional[Dict[str, str]] = None,
        claims: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Tuple[str, Optional[List[float]]]]:
        """Move each map still outside its folder into it; return the fixed mapping.

        A map's folder is its object's entry in *homes* (the texture folders
        :attr:`beside_textures` places maps in), else *output_dir*.
        :meth:`bake_atlas` stages its tiles in a swept temp dir, so a map the
        pack left un-consolidated (a failed group keeps its per-object map, and
        a missing cv2 keeps all of them) would otherwise be handed back as a
        path that is about to stop existing. One move per unique file -- an
        atlas shared by six objects is not moved six times, and the first of
        them (plan order) decides its folder. No file lands on a name *claims*
        (:meth:`LightmapRecordsBase.claims`) gives to an object the file is not
        placed for, nor over a file on disk the objects it is placed for do
        not ALL read (see below).

        A map that cannot be placed at all is left out of the returned
        mapping -- the caller reports its objects unbaked, and they keep the
        map and marker they had. Handing back its work-dir path instead
        pointed the marker at a file the caller was about to sweep.

        A recorded bake (:attr:`_staging`) places each map in the session
        instead (``LightmapRecordsBase._stage``), named as above for its folder,
        which it reaches when the scene is saved.
        """
        homes = homes or {}
        claims = claims or {}

        def staged(path: str) -> str:
            return self.RECORDS._stage(path) if self._staging else path

        failed: set = set()
        # The objects each source file is placed for: a name only they read is
        # theirs to replace, a name anyone else reads is not.
        placed_for: Dict[str, set] = {}
        for name, (path, _rect) in packed.items():
            placed_for.setdefault(os.path.abspath(path), set()).add(name)
        moved: Dict[str, str] = {}
        out: Dict[str, Tuple[str, Optional[List[float]]]] = {}
        for name, (path, rect) in packed.items():
            source = os.path.abspath(path)
            if source in moved:
                out[name] = (moved[source], rect)
                continue
            if source in failed:
                continue
            folder = homes.get(name) or output_dir
            if os.path.normcase(
                os.path.dirname(self.RECORDS._home(source))
            ) == os.path.normcase(os.path.abspath(folder)):
                moved[source] = path
                out[name] = (path, rect)
                continue
            stem, ext = os.path.splitext(os.path.basename(path))
            if not self._staging:  # a session folder is made as it is staged
                os.makedirs(folder, exist_ok=True)
            # An adjacent name rather than a refusal when the destination is
            # held open (the DCC's own texture cache, or a cloud sync indexing
            # the fresh render) -- and here it is not merely
            # cosmetic: the source sits in a work dir the caller is about to
            # sweep, so refusing loses the bake outright. A name is this map's
            # only when no one else reads it, and a file already THERE only
            # when the objects it is placed for are all its readers -- a
            # re-bake over its own map. A file no marker in this scene claims
            # is someone else's: a texture folder other scenes share (Beside
            # Material Textures) holds their maps under the same names, and
            # replacing one handed that scene this one's lighting. Nothing
            # placed earlier in this call is replaced at all.
            placed = {os.path.normcase(self.RECORDS._home(p)) for p in moved.values()}
            owners = placed_for.get(source, set())
            dst, error = None, None
            k = attempts = 0
            while attempts < 4:
                candidate = os.path.join(
                    folder, f"{stem}{ext}" if k == 0 else f"{stem}_{k}{ext}"
                )
                k += 1
                readers = claims.get(os.path.basename(candidate).lower())
                mine = bool(readers) and set(readers) <= owners
                if (
                    os.path.normcase(candidate) in placed
                    or (readers and not mine)
                    or (os.path.exists(candidate) and not mine)
                ):
                    continue
                attempts += 1
                try:
                    target = staged(candidate)
                    self._move_into_place(source, target)
                    dst = target
                    break
                except OSError as e:
                    error = e
            if dst is None:
                self.logger.error(
                    "Could not place %s in %s (%s); %s keep the map they had.",
                    os.path.basename(path),
                    folder,
                    error,
                    ", ".join(sorted(map(self._leaf, owners))) or name,
                )
                failed.add(source)
                continue
            if os.path.basename(dst) != f"{stem}{ext}":
                self.logger.warning(
                    "%s%s is held by another process or another file's map; "
                    "wrote %s instead.",
                    stem,
                    ext,
                    os.path.basename(dst),
                )
            moved[source] = dst
            out[name] = (dst, rect)
        return out

    @staticmethod
    def _move_into_place(source: str, destination: str) -> None:
        """Move *source* onto *destination*, never deleting what is there first.

        ``FileUtils.move_file`` replaces it in one rename (staged and swapped
        in only across volumes), so a failure leaves the destination's old file as
        it was -- the object keeps its map -- and a swap that fails puts the source
        back, for the caller's next name.

        Raises:
            OSError: The move or the swap failed; *destination* is untouched.
        """
        destination = os.path.abspath(destination)
        FileUtils.move_file(
            source, os.path.dirname(destination), new_name=os.path.basename(destination)
        )

    @classmethod
    def _unique_atlas_path(
        cls,
        output_dir: str,
        name: str,
        used: set,
        avoid: "set" = frozenset(),
        claims: Optional[Dict[str, Any]] = None,
        owners: Any = (),
    ) -> str:
        """Atlas path for *name*, unique within one pack and clear of *avoid*.

        Re-running a bake should overwrite the same per-material atlas (the whole
        point of consolidation), so a name only the group's own *owners* read
        stays theirs; two groups resolving to the same name in a single pack
        (``used``), a name landing on another group's not-yet-consumed source
        map (*avoid*, a set of abspaths), or a file name anyone else reads
        (*claims* -- see :meth:`LightmapRecordsBase.claims`) are disambiguated
        (``{name}_1`` ...). The rule is :meth:`FileUtils.unique_path`.

        A session folder (``LightmapRecordsBase._stage``) is named for as its home
        -- the folder the name lands in at the save -- and the path handed
        back is in the session folder.
        """
        home = cls.RECORDS._home(output_dir)
        # Nor onto another scene's file the claims cannot see (one sharing
        # this folder and texture set): LightmapRecordsBase.strangers.
        avoid = {cls.RECORDS._home(p) for p in avoid} | cls.RECORDS.strangers(
            home, name, ".exr", claims
        )
        path = FileUtils.unique_path(
            home, name, ".exr", used, claims=claims, owners=owners, avoid=avoid
        )
        return path if home == output_dir else cls.RECORDS._stage(path)

    @staticmethod
    def _claimed_by(claims, outputs: Dict[str, str]):
        """*claims* plus each map *outputs* (``{object: path}``) wrote, read by its object.

        What a later pass of one bake (:meth:`_isolation_passes`) hands
        the renderer: its names stay clear of the earlier passes'
        maps as one batch's stay clear of each other. *claims* is a
        ``{file name: readers}`` map or ``None``; returned as given when there
        is nothing to add.
        """
        if not outputs:
            return claims
        return FileDependencies.claims(
            [
                (reader, name)
                for name, readers in (claims or {}).items()
                for reader in readers
            ]
            + list(outputs.items())
        )

    # ------------------------------------------------------------------
    # Combine
    # ------------------------------------------------------------------

    def _combine_groups(
        self, maps: Optional[List[str]] = None
    ) -> List[Tuple[List[str], List[str]]]:
        """The :meth:`_splits` groups ``(maps, objects)`` reading any of *maps*."""
        groups = list(self._splits().values())
        if maps is None:
            return groups
        wanted = {os.path.basename(str(m)).lower() for m in maps}
        return [
            (paths, readers)
            for paths, readers in groups
            if wanted & {os.path.basename(p).lower() for p in paths}
        ]

    def _combine_group(
        self,
        paths: List[str],
        readers: List[str],
        size: int,
        merge: bool,
        on_progress: Optional[Callable[[int, int, str], Any]] = None,
    ) -> LightmapBakeResult:
        """:meth:`combine` of one split group, into a *size* px atlas."""
        result = LightmapBakeResult()
        # A legacy marker's squeezed UVs become its binding first, as a bake
        # migrates them: the cut reads each cell through its binding.
        self.RECORDS.migrate_legacy(readers)

        def read(path: str) -> Any:  # None: it does not decode (cut short, gone)
            try:
                texels = self.RECORDS.HOST.read_map(path)
            except Exception:
                return None
            return texels if texels.size else None

        # Every map is read first: one that does not decode leaves its objects
        # their map -- named below -- and holds back the merge, which deletes
        # the duplicates.
        reads = self.RECORDS._reads()
        path_of = {t: p for t, _n, p in reads if p}
        cache: Dict[str, Any] = {
            p: read(p) for p in {path_of.get(r) for r in readers} if p
        }
        group = set(readers)
        unread = sorted(
            {n for t, n, _p in reads if t in group and cache.get(path_of.get(t)) is None}
        )
        before = self.RECORDS.bake_state()
        markers = self.RECORDS._markers()
        levels = {r: float(markers[r].get("intensity", 1.0)) for r in readers}
        # One intensity per atlas: a minority cell is rescaled to the most
        # common one, which the marker then records.
        values = list(levels.values())
        intensity = max(set(values), key=values.count)
        with self._at_resolution(size), TempArtifacts(
            self.STAGING_PREFIX, policy="scoped"
        ) as tmp:
            plan = self.atlas_plan(readers)
            sizes = self.plan_sizes(plan)
            tiles: Dict[str, str] = {}
            for i, obj in enumerate(sorted(sizes)):
                name = self._leaf(obj)
                if on_progress is not None and on_progress(i, len(sizes), name) is False:
                    result.refused = "Combine cancelled: nothing written."
                    result.cancelled = True
                    return result
                image = cache.get(path_of.get(obj))
                if image is None:  # unreadable: it keeps its map (below)
                    continue
                tile = self._reused_tile(
                    image, self._binding(markers[obj]), obj, sizes[obj]
                )
                tiles[obj] = os.path.join(tmp.dir_path(), f"tile_{i}.exr")
                # A map baked at intensity 0 holds no light to rescale.
                scale = intensity / levels[obj] if levels[obj] else 1.0
                self._write_tile(tiles[obj], tile * scale, obj)
            # Merged last: the plan already groups the duplicates as one
            # (_atlas_keys), so nothing above needs it, and a cancel or a map
            # that cannot be read leaves every material as it was.
            if merge and unread:
                self.logger.warning(
                    "Combine: no material merged -- %s could not be read.",
                    ", ".join(unread),
                )
            elif merge:
                self._merge_duplicates(readers)
            # A map this scene did not write (another scene's, a module's, or
            # one older than the writer record) is never written over: the
            # atlas takes a name of its own, and the old file stays.
            claims = self.RECORDS.claims()
            for path in paths:
                key = os.path.basename(path).lower()
                if not self.RECORDS.wrote(key):
                    claims[key] = claims.get(key, frozenset()) | {self.RECORDS.FOREIGN}
            # Into the session, its own name kept: the file the scene on disk
            # reads is untouched until the scene is saved (_stage).
            packed = self.pack_atlas(
                tiles,
                output_dir=self.RECORDS._pending().folder(os.path.dirname(paths[0])),
                plan=plan,
                claims=claims,
            )
            cells = self._plan_cells(plan, packed)
        left = sorted(set(readers) - set(packed))
        if left:
            self.logger.warning(
                "Combine: %d object(s) keep their map (left out of the bake, or "
                "unreadable): %s",
                len(left),
                ", ".join(map(self._leaf, left)),
            )
        result.maps = {o: p for o, (p, _rect) in packed.items()}
        result.rects = {o: [float(v) for v in r] for o, (_p, r) in packed.items()}
        if not result.maps:
            result.refused = f"Combine wrote nothing (see {self.LOG_NAME})."
            return result
        with self.RECORDS.superseding(result.maps) as retired:
            self.RECORDS.commit(
                result.maps, scale_offsets=result.rects, intensity=intensity, cells=cells
            )
        result.retired = retired
        # Packed, not re-baked: each keeps when and how it was lit.
        self.RECORDS._keep_bake_state(before, list(result.maps))
        return result

    def _reused_tile(
        self, image: Any, scale_offset: List[float], obj: str, cell: Tuple[int, int]
    ) -> Any:
        """*obj*'s lighting cut from *image*, the map it reads: its whole
        layout (uv 0-1) through its binding *scale_offset*, as a bake renders
        a tile -- at the old cell's density or the new *cell*'s, whichever is
        finer (``ImgUtils.warp_quad``, supersampled where it shrinks)."""
        from pythontk.img_utils._img_utils import ImgUtils

        height, width = image.shape[:2]
        sx, sy, ox, oy = (float(v) for v in scale_offset)
        u0, v0, u1, v1 = self._lightmap_uv_bbox(obj) or (0.0, 0.0, 1.0, 1.0)
        span_u, span_v = max(u1 - u0, 1e-6), max(v1 - v0, 1e-6)
        cap = self.COMBINE_MAX_SIZE
        out = (
            int(min(cap, math.ceil(max(sx * width, cell[0] / span_u)))),
            int(min(cap, math.ceil(max(sy * height, cell[1] / span_v)))),
        )

        def at(u, v):  # layout uv -> the map's pixel-edge coordinates, rows down
            return ((u * sx + ox) * width, (1.0 - (v * sy + oy)) * height)

        corners = [at(0.0, 1.0), at(1.0, 1.0), at(1.0, 0.0), at(0.0, 0.0)]
        return ImgUtils.warp_quad(image[..., :3], corners, out)

    def _cell_texels(
        self, objects: List[str], dims: Dict[str, Tuple[int, int]]
    ) -> Dict[str, Tuple[float, float]]:
        """``{object: (w, h)}`` -- the texels of its cropped cell in the map it
        reads now (*dims*: ``{path: (width, height)}``): its binding's span of
        the map over its island's span."""
        markers = self.RECORDS._markers()
        path_of = {t: p for t, _n, p in self.RECORDS._reads() if p}
        out: Dict[str, Tuple[float, float]] = {}
        for obj in objects:
            path = path_of.get(obj)
            if path not in dims or obj not in markers:
                continue
            width, height = dims[path]
            sx, sy = self._binding(markers[obj])[:2]
            u0, v0, u1, v1 = self._lightmap_uv_bbox(obj) or (0.0, 0.0, 1.0, 1.0)
            out[obj] = (sx * width * (u1 - u0), sy * height * (v1 - v0))
        return out

    @classmethod
    def _binding(cls, marker: Dict[str, Any]) -> List[float]:
        """A marker's ``scaleOffset`` -- the identity for one that predates it."""
        return [float(v) for v in marker.get("scaleOffset") or cls._IDENTITY_SCALE_OFFSET]


class LightmapBakerBase(_LightmapBakerInternal):
    """The Lightmap Baker, less its host's renderer.

    A host library's ``LightmapBaker`` (this and ``LoggingMixin``) binds
    :attr:`RECORDS` and the texts above, and adds what lights, renders and packs
    the scene, its constructor included: :attr:`HOST_MEMBERS`. A subclass and not
    an injected renderer, because each of those reads the settings of the one bake
    it is part of, and the class a caller builds, tunes and derives from is one.
    """

    #: What the rules here use of a host's ``LightmapBaker``, and so every one has.
    HOST_MEMBERS: Tuple[str, ...] = (
        # its settings
        "resolution",
        "include_scene_lights",
        "include_environment",
        "include_hidden_lights",
        "reflection_probe",
        "beside_textures",
        "_keep_folders",
        "_rule",
        "PRESET_INT_KEYS",
        "preset_store",
        # the render: ``_lighting`` is a block lit for what a bake was handed
        "preflight",
        "_lighting",
        "_lighting_state",
        "_light_audit",
        "bake_separated",
        "_bake_atlas",
        "bake_probe",
        "_apply_intensity",
        "map_levels",
        # which meshes (``_unrendered``: the renderer shows nothing of them)
        "_unrendered",
        "_out_of_bake",
        # which atlas
        "_atlas_keys",
        "_materials_of",
        "_merge_duplicates",
        # an atlas
        "atlas_plan",
        "pack_atlas",
        "_pack_in_place",
        "_atlas_extent",
        "_lightmap_uv_bbox",
        "_at_resolution",
        "_write_tile",
        "_map_dims",
        "_texture_homes",
    )

    @classmethod
    def from_preset(cls, name: str, **overrides) -> "LightmapBakerBase":
        """Construct a baker from a named quality preset.

        A preset is a small JSON dict of :attr:`PRESET_INT_KEYS` (the quality
        dials every built-in stores) and :attr:`PRESET_BOOL_KEYS` (the
        switches a preset saved from the panel adds) -- the rest of the
        pipeline derives from resolution (gutter padding, dilation width) or
        has a sound default. ``overrides`` win over the preset (e.g.
        ``from_preset("mobile", resolution=1536)``); extra preset keys
        (``description``, the panel's ``packing``) are ignored.

        Built-ins, the host's own numbers (the JSON in its ``presets/`` is the
        source): ``preview``, ``mobile`` (the default tier), ``desktop`` and
        ``hero``.

        Raises:
            ValueError: The store has no preset *name*.
        """
        store = cls.preset_store()
        if not store.exists(name):
            raise ValueError(
                f"Unknown lightmap preset {name!r}. Available: {store.list()}"
            )
        data = {**store.load(name), **overrides}
        # Pass only the keys the preset provides; absent ones fall back to the
        # constructor's own defaults (no duplicated default literals to drift).
        kwargs: Dict[str, Any] = {
            k: int(data[k]) for k in cls.PRESET_INT_KEYS if k in data
        }
        kwargs.update({k: bool(data[k]) for k in cls.PRESET_BOOL_KEYS if k in data})
        # ...and the knobs a preset never stores but an override legitimately
        # passes. Filtering to the preset keys alone silently DROPPED them, so
        # from_preset("mobile", device="GPU") built a baker on the scene's
        # device and said nothing.
        for key in cls._BEYOND_PRESET:
            if key in overrides:
                kwargs[key] = overrides[key]
        return cls(**kwargs)

    @classmethod
    def bake_targets(cls, objects: Optional[List[str]] = None) -> List[str]:
        """The names of the meshes a bake of *objects* acts on (default: the selection).

        The host's one definition of a bakeable mesh (``LightmapHost.meshes_under``:
        a group or a locator counts the meshes below it), minus the scene's Exclude
        set. An excluded mesh is only left without a map of its own: it stays in the
        render, so it still casts shadows and bounces light onto the meshes that
        bake. A mesh the scene's animation moves is left out altogether: no map, out
        of the render, lit by the room's probe. Every bake entry point filters
        through here, so the panel, a headless bake and a preset run of the same
        scene all skip the same objects.

        A mesh the renderer shows nothing of (``_unrendered``) is left out too, and
        named: its bake returns normally with no map, which a bake reads as the
        render having been stopped.
        """
        return cls._targets(objects)[0]

    @_undo_step("Bake Lightmaps")
    def bake(
        self,
        objects: Optional[List[str]] = None,
        packing: str = "atlas",
        output_dir: Optional[str] = None,
        prefix: str = "",
        suffix: str = "_Lightmap",
        on_progress: Optional[Callable[[int, int, str], bool]] = None,
        intensity: float = 1.0,
        **kwargs,
    ) -> LightmapBakeResult:
        """Bake *objects*' lightmaps and record them: the whole workflow, as the panel runs it.

        1. The meshes in *objects* (default: the selection), minus the scene's
           Exclude set and the meshes the renderer shows nothing of
           (:meth:`bake_targets`), reported apart.
        2. ``preflight``: the renderer ready, the tool's own authored lights
           upgraded, and a refusal when the bake has lights and none of them
           can light it.
        3. The bake: :meth:`bake_atlas` (``packing="atlas"``, one shared map
           per material) or :meth:`bake_separated` (``"per_object"``). An
           atlas bake of part of a material group writes those objects back
           into the cells they own in the atlas the rest of the group reads
           (:meth:`_in_place_plan`, ``in_place``), every other cell kept
           texel for texel; a target that no longer fits its cell, or is new
           to the group, re-bakes the whole group into a fresh layout
           instead (``repacked``, logged with why). Both
           migrate the targets' legacy markers first
           (:meth:`LightmapRecordsBase.migrate_legacy`), and both bake each
           member of the Isolate set in a pass of its own, out of
           every other pass's render (:meth:`_isolation_passes`). The scene's
           lights are set for it as :meth:`_bake_lights` says -- every one, or
           the Scope's (:attr:`include_scene_lights`), the environment by its
           own switch, the hidden ones switched on
           (:attr:`include_hidden_lights`); inside :meth:`_lit_as`, as a
           recorded rule says -- and handed back after.
        4. *intensity*, when not 1.0, scaled into the maps this bake just
           wrote -- once, so re-recording them can never apply it twice; a
           cell written in place is scaled as its tile, never the atlas
           around it.
        5. :meth:`LightmapRecordsBase.commit` records each map with its rect, and
           in the bake baseline its cell, the lighting it rendered with and
           the rule that chose those lights (:meth:`_lighting_state`) -- what
           :meth:`rebake_changed` diffs against and re-lights by, and the
           lights the manifest ships for highlights. Every map waits in the
           session until the scene is saved (``LightmapRecordsBase._stage``): an
           unsaved bake changes no file the saved scene reads. The maps the
           baked objects read before -- when this scene wrote them and
           nothing reads them now -- are set aside at that save
           (:meth:`LightmapRecordsBase.superseding`): a bake after an output
           option changed leaves no old maps behind.
        6. :meth:`bake_verdict` reads the finished maps' level.
        7. :meth:`bake_probe` captures the room as a reflection probe
           (:attr:`reflection_probe`) -- not after a cancel, and a probe that
           fails is logged, never raised: the bake is committed by then.

        Nothing is reverted first. An object the bake does not finish (a
        cancel, a failed render) keeps the map it had, and that map is intact:
        a bake never changes the texels another object reads. It replaces a
        file only the objects it rewrote read (:meth:`LightmapRecordsBase.claims`),
        or writes the cells those objects own in an atlas they share -- and
        the only files it sets aside are ones no object reads any more.

        One undo step (``LightmapHost.undo_step``): one Undo takes back every
        change it made to the scene -- the markers, the records, the lights
        preflight upgraded. The files it wrote are not the scene's to undo: a
        map waits in the session until the save, so one the scene no longer
        reads goes nowhere (:meth:`LightmapRecordsBase._commit_pending`), but a
        map an unsaved bake had written there already keeps what this one
        wrote over it.

        Parameters:
            objects: Mesh transforms, their shapes or components; ``None``
                for the selection. A group, a locator or any other node
                that is not a mesh bakes the meshes under it. A light
                among them, or under them, is the Scope's own: what lights
                the bake with :attr:`include_scene_lights` off.
            packing: ``"atlas"`` or ``"per_object"``.
            output_dir: Where the maps go (see :meth:`bake_separated`).
            prefix / suffix: Name affix around each map's texture-set stem.
            on_progress: ``(done, total, name) -> bool`` per object; return
                ``False`` to cancel the rest (and the probe).
            intensity: A multiplier baked into the texels. 1.0 matches the
                host's render in every reader: a texel is a white card's
                radiance (``E / pi``), and an engine's lit shader draws it as
                stored, ``texel x albedo`` (``HandoffRecord``'s probe clause).
                Recorded in the markers, informationally.
            kwargs: Forwarded to the bake mechanism.

        Returns:
            :class:`LightmapBakeResult`: the maps and rects, the
            excluded, hidden and unbaked objects, and the ``refused`` / ``verdict``
            sentences for the artist.

        Raises:
            ValueError: *packing* is neither ``"atlas"`` nor ``"per_object"``.
        """
        if packing not in ("atlas", "per_object"):
            raise ValueError(
                f"packing must be 'atlas' or 'per_object', got {packing!r}"
            )
        result = LightmapBakeResult()
        # Read once: the Scope's lights are found in what the bake was handed,
        # and the bake itself selects and deselects along the way.
        objects = self._handed(objects)
        # The Exclude set, and what the renderer shows nothing of, come off
        # BEFORE anything else touches the scene.
        targets, result.hidden, result.excluded, result.moving = self._targets(objects)
        if not (targets or result.hidden or result.excluded or result.moving):
            result.refused = "Nothing to bake: no mesh among the given objects."
            return result
        self._drop_moving(result.moving)
        if not targets:
            result.refused = self._nothing_to_bake(result.hidden, result.excluded, result.moving)
            return result
        result.refused = self.preflight(objects)
        if result.refused:
            return result

        # A cancel ends the bake, not just its renders: the maps it finished
        # are committed, but no reflection probe follows -- one more render,
        # and one the artist cannot stop.
        cancelled = False

        def tick(done: int, total: int, name: str) -> bool:
            nonlocal cancelled
            keep = on_progress(done, total, name)
            cancelled = cancelled or keep is False
            return keep

        # Atlas packing is chosen BEFORE baking, not after: bake_atlas plans
        # the layout up front so each object bakes at a bounded multiple of the
        # size it will occupy in the atlas, instead of rendering a full map per
        # object and downscaling most of it away (a 50-object room: 6.7 hours
        # full-size on the CPU).
        common = dict(
            output_dir=output_dir,
            prefix=prefix,
            suffix=suffix,
            on_progress=tick if on_progress is not None else None,
            **kwargs,
        )
        # Posed as the scene rests, whatever frame it was saved on, for the
        # lighting read and the renders alike: one bracket, so the playhead
        # moves once.
        with self.RECORDS.HOST.at_rest():
            # The lighting the maps are about to see, as the baseline records
            # it (:meth:`_lighting_state`): read as authored, before the bake
            # switches anything, and after preflight upgraded the tool's lights.
            try:
                lighting = self._lighting_state(objects)
            except Exception as e:  # the baseline is never what loses a bake
                self.logger.warning("Bake lighting not recorded: %s", e)
                lighting = None
            # Lit for what the bake was HANDED: the mechanisms below see meshes
            # alone, and keep this (re-entrant) rather than re-reading the Scope.
            with self._lighting(objects), self._staged(self.record):
                if packing == "atlas":
                    atlas = self._bake_atlas(targets, intensity=intensity, **common)
                    packed, cells = atlas.packed, atlas.cells
                    result.in_place, result.repacked = atlas.in_place, atlas.repacked
                else:
                    packed = {
                        o: (path, None)
                        for o, path in self.bake_separated(targets, **common).items()
                    }
                    cells = {
                        o: {"packing": "per_object", "size": int(self.resolution)}
                        for o in packed
                    }
        result.maps = {o: path for o, (path, _rect) in packed.items()}
        result.rects = {
            o: [float(v) for v in (rect or self._IDENTITY_SCALE_OFFSET)]
            for o, (_path, rect) in packed.items()
        }
        result.unbaked = [o for o in targets if o not in result.maps]
        result.cancelled = cancelled
        if result.unbaked:
            self.logger.warning("%s", BakeBaseline.unbaked_note(result.unbaked))
        if not result.maps:
            return result
        # An atlas bake scaled its own maps -- a cell written in place, into
        # the tile alone (:meth:`_bake_atlas`).
        if float(intensity) != 1.0 and packing != "atlas":
            self._apply_intensity(result.maps.values(), intensity)
        if self.record:
            with self.RECORDS.superseding(result.maps) as retired:
                self.RECORDS.commit(
                    result.maps,
                    scale_offsets=result.rects,
                    intensity=intensity,
                    cells={o: cells[o] for o in result.maps if o in cells},
                    lighting=lighting,
                )
            result.retired = retired
        result.verdict = self.bake_verdict(result.maps.values())
        if self.reflection_probe and not cancelled:
            # After the commit, so it must never be what loses the bake: a
            # render that fails, or a probe file held open, costs the probe.
            # Lit as the maps were: a probe of other lights is another room.
            try:
                with self._lighting(objects), self._staged(self.record):
                    result.probe = self.bake_probe(result.maps, room=result.unbaked)
            except Exception as e:
                self.logger.warning("Reflection probe not captured: %s", e)
        return result

    def stale_report(
        self,
        objects: Optional[List[str]] = None,
        reach: Optional[float] = None,
        output_dir: Optional[str] = None,
        relocate: bool = False,
    ) -> StaleReport:
        """What a re-bake of the changed objects would redo, and why -- the dry run.

        The scene (:meth:`LightmapRecordsBase.scene_state`) read against what each
        map was baked against (:meth:`LightmapRecordsBase.bake_state`) by
        ``BakeBaseline.assess``, the stale rule every host shares. Stale: an
        object whose own state changed (moved, deformed, remodeled, its
        lightmap UVs re-laid, its material regrouped, shown or hidden), whose
        map is missing, or whose lighting changed (:meth:`_lighting_state`:
        the lights its bake rendered with, the environment when it was
        included, and every setting that changes the light) -- and every
        static object a change reaches, a neighbor. Each map's lighting is
        read again by the rule it was baked by (:meth:`_lit_as`: its switches
        and, Scope-lit, its lights by name) whatever this baker's switches
        say, so a light renamed, deleted, changed, or added where the rule
        reaches is a lighting change for what it lit. The report's packing
        plan (:meth:`_planned`) says which targets would be written back into
        their atlas cells -- a Save As copy's into its own copy of its
        source's atlas (``forked``) -- which atlases re-pack whole and what
        they bring in (``joining``); ``out_of_bake`` names the visible meshes
        no bake renders (:meth:`_out_of_bake`). Nothing is rendered or
        written.

        Not seen: an emissive material's strength and an albedo edit change
        the bounce, not any state the baseline records (:meth:`rebake` redoes
        given objects for those).

        Parameters:
            objects: Report only these objects and what lies under them;
                ``None`` reports the scene. Causes come from the whole scene
                either way. A lighting recorded before rules were is read by
                this baker's switches over them (every baked object for
                ``None``), and reads as changed once.
            reach: A multiplier on how far a change reaches its neighbors
                (``BakeBaseline.STALE_REACH``); 0 names none. ``None``: 1.
            output_dir: The folder the re-bake would write to, as
                :meth:`rebake_changed` is handed it; ``None``: the bake's
                default.
            relocate: As :meth:`rebake_changed`.

        Returns:
            ``StaleReport`` -- ``summary()`` for a footer, ``lines()`` for
            a log, ``doc()`` for a viewer.
        """
        with self._keeping_folders(not relocate):
            return self._stale_report(objects, reach, output_dir=output_dir)

    @_undo_step("Re-bake Changed Lightmaps")
    def rebake_changed(
        self,
        packing: Optional[str] = None,
        reach: Optional[float] = None,
        lighting: bool = True,
        relocate: bool = False,
        **bake_kwargs,
    ) -> LightmapBakeResult:
        """Re-bake what changed since the last bake, and what that change shades.

        :meth:`stale_report`'s targets through :meth:`bake`, so every check,
        the record and the verdict are the bake's own. Each target re-bakes
        the way it was RECORDED as baked (:meth:`_rebake`): packed so
        (*packing* forces one way for all), lit so -- by the rule its lighting
        recorded (:meth:`_lit_as`), whatever this baker's lighting switches
        say, so the next dry run reads what it rendered -- and written back to
        the folder its map is in (:meth:`_keeping_folders`). An atlas target
        is written back into the cell it owns where it still fits
        (:meth:`_in_place_plan`), so each material keeps ONE atlas and every
        other cell keeps its texels; a Save As copy writes its source's atlas
        into a copy of its own (``forked``), the source's untouched. Each way
        of baking is one :meth:`bake` call, the reflection probe captured
        after the last. A lighting change stales everything lit by it, said
        before anything renders. One undo step, as :meth:`bake` is.

        Parameters:
            packing: ``"atlas"`` or ``"per_object"`` for every target;
                ``None`` re-bakes each the way it was baked (an atlas when no
                record says).
            reach: As :meth:`stale_report`.
            lighting: Whether a lighting change counts. ``False`` re-bakes
                only what changed in the scene itself.
            relocate: Write every map it rewrites to ``output_dir`` (the
                bake's default when not given) instead of the folder it is
                in -- an atlas elsewhere then re-packs whole into it.
            bake_kwargs: Forwarded to :meth:`bake` (``output_dir``,
                ``prefix``, ``suffix``, ``on_progress``, ``intensity``, ...);
                ``output_dir`` takes only a map with no file yet unless
                *relocate*.

        Returns:
            :class:`LightmapBakeResult` -- its ``report`` the dry run it acted
            on, ``in_place`` / ``repack`` as done. With nothing changed:
            no maps, and ``refused`` says so.

        Raises:
            ValueError: *packing* is not ``None``, ``"atlas"`` or
                ``"per_object"``.
        """
        self._check_rebake_packing(packing)
        # A baked mesh the animation now moves leaves the room first: its map
        # dropped, the baseline reads it gone, and what it shaded re-bakes.
        self._drop_moving(self._moving(self.RECORDS.baked_objects()))
        with self._keeping_folders(not relocate):
            report = self._stale_report(
                reach=reach,
                lighting=lighting,
                intensity=float(bake_kwargs.get("intensity", 1.0)),
                output_dir=bake_kwargs.get("output_dir"),
            )
            return self._rebake(report, packing, "Re-bake Changed", bake_kwargs)

    def rebake_report(
        self,
        objects: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
        relocate: bool = False,
        intensity: Optional[float] = None,
    ) -> StaleReport:
        """What :meth:`rebake` of *objects* would redo -- its dry run.

        The baked meshes among *objects* (default: the selection; a group
        stands for the meshes under it), with the packing plan they would
        bake by (:meth:`_planned`). Nothing is rendered or written.
        """
        objects = list(self._handed(objects))
        meshes = self.RECORDS.HOST.meshes_under(objects) if objects else []
        baked = self.RECORDS.baked_objects(meshes)
        with self._keeping_folders(not relocate):
            return self._planned(
                StaleReport(targets=tuple(sorted(set(baked)))),
                intensity,
                output_dir,
            )

    @_undo_step("Re-bake Lightmaps")
    def rebake(
        self,
        objects: Optional[List[str]] = None,
        packing: Optional[str] = None,
        relocate: bool = False,
        **bake_kwargs,
    ) -> LightmapBakeResult:
        """Re-bake *objects* the way each was baked, changed or not.

        What the bake baseline cannot see -- an albedo or emissive edit, a
        noisy render -- redone for exactly these objects, as
        :meth:`rebake_changed` redoes what it can see: each packed, lit and
        placed as recorded (:meth:`_rebake`), an atlas member written back
        into its own cell where it fits. Objects with no lightmap yet are
        left out: :meth:`bake` bakes them. One undo step, as :meth:`bake` is.

        Parameters:
            objects: Default: the selection (:meth:`rebake_report`).
            packing / relocate / bake_kwargs: As :meth:`rebake_changed`.

        Returns:
            :class:`LightmapBakeResult`; ``refused`` when none of *objects*
            has a lightmap.

        Raises:
            ValueError: *packing* is not ``None``, ``"atlas"`` or
                ``"per_object"``.
        """
        self._check_rebake_packing(packing)
        with self._keeping_folders(not relocate):
            report = self.rebake_report(
                objects,
                output_dir=bake_kwargs.get("output_dir"),
                relocate=relocate,
                intensity=float(bake_kwargs.get("intensity", 1.0)),
            )
            if not report.targets:
                return LightmapBakeResult(
                    report=report,
                    refused="None of these objects is baked yet; Bake them first.",
                )
            return self._rebake(report, packing, "Re-bake", bake_kwargs)

    def map_folders(self, objects: Optional[List[str]] = None) -> Dict[str, List[str]]:
        """``{folder: [map file names]}`` -- where the maps *objects* read are
        on disk (default: every baked object), a map waiting in the session
        for the save by its home, the folder the save puts it in. A missing
        map is in none. What a panel weighs an Output Directory against
        before a re-bake (``relocate``)."""
        wanted = None if objects is None else set(map(self.RECORDS._name, objects))
        out: Dict[str, List[str]] = {}
        for transform, name, path in self.RECORDS._reads():
            if path and (wanted is None or transform in wanted):
                home = os.path.dirname(self.RECORDS._home(path))
                names = out.setdefault(os.path.normpath(home), [])
                if name not in names:
                    names.append(name)
        return out

    def bake_breakdown(
        self, output_dir: Optional[str] = None, relocate: bool = False
    ) -> "ReportDoc":
        """The scene's bake state, map by map -- the Bake State viewer.

        Every lightmap the scene reads and its reflection probe: the file and
        its folder, who reads it, its size, which scene file wrote it, and
        whether it is up to date, missing, or re-bakes (and how) -- with what
        :meth:`stale_report` would redo and why, and the visible meshes out of
        the bake (``StaleReport.doc``). Read-only.

        Parameters:
            output_dir / relocate: As :meth:`stale_report`.
        """
        report = self.stale_report(output_dir=output_dir, relocate=relocate)
        return report.doc(self._map_records())

    def bake_maps(
        self,
        report: Optional[StaleReport] = None,
        output_dir: Optional[str] = None,
        relocate: bool = False,
    ) -> List[Dict[str, Any]]:
        """The lightmaps the scene reads, each with its state -- the Lightmap
        Baker's Manage table (``StaleReport.map_rows``).

        Parameters:
            report: The dry run the states read; default :meth:`stale_report`
                with *output_dir* / *relocate*.
            output_dir / relocate: As :meth:`stale_report`.

        Returns:
            One dict per map: ``map``, ``path`` (``None`` when missing),
            ``folder``, ``objects`` (its readers), ``writer`` (the other scene
            file that wrote it, or ``None``), ``size``, ``probe``, ``state``,
            ``level`` and ``stale``.
        """
        if report is None:
            report = self.stale_report(output_dir=output_dir, relocate=relocate)
        return report.map_rows(self._map_records())

    @classmethod
    def peak_level(cls, paths) -> Optional[Tuple[str, float, float]]:
        """``(path, mean, saturated)`` for the BRIGHTEST map, or ``None`` if none reads.

        Both level checks judge a bake by its brightest map: an unlit one
        because a single lit map disproves "unlit", a blown one because the
        worst offender is what the artist has to be shown.
        """
        levels = cls.map_levels(paths)
        if not levels:
            return None
        path = max(levels, key=lambda p: levels[p][0])
        return (path, *levels[path])

    def bake_verdict(self, paths) -> Optional[str]:
        """A warning about a finished bake's level, or ``None`` when it is plausible.

        The bake renders whatever light the scene supplies, so an unlit or a
        blown-out result is FAITHFUL: nothing upstream errors, and the artist
        otherwise finds out in the web preview, where it reads as a pipeline
        bug. Both directions, because each is a successful render of a wrong
        scene: :attr:`UNLIT_BAKE_MEAN`, :attr:`BLOWN_BAKE_MEAN`. Each
        verdict is logged with a light audit, so a bad result carries its own
        diagnosis.

        Phrased as UNLIT rather than black: at :attr:`UNLIT_BAKE_MEAN` the maps
        this catches are dim but plainly non-zero, and telling an artist
        staring at visible texels that the bake is "black" sends them looking
        for the wrong failure.
        """
        try:
            peak = self.peak_level(paths)
        except Exception:  # the check must never break a finished bake
            return None
        if peak is None:
            return None
        _path, mean, saturated = peak
        if mean < self.UNLIT_BAKE_MEAN:
            self.logger.warning(
                "Bake is essentially UNLIT (brightest map mean %.4f, expected "
                "1.0+). The bake renders the scene's own lights: %s\n"
                "Scene lights at bake time:\n%s",
                mean,
                self.UNLIT_FIX,
                self._light_audit(getattr(self, "_last_lit", None)),
            )
            return (
                f"bake is essentially UNLIT — check light {self.LIGHT_DIAL} "
                f"(see {self.LOG_NAME})."
            )
        if mean >= self.BLOWN_BAKE_MEAN:
            self.logger.warning(
                "Bake is BLOWN OUT (brightest map mean %.4g%s). A lightmap is "
                "scene-relative irradiance and should land within a few "
                "multiples of 1.0 whatever the exposure, so this is a problem "
                "of the light %s rather than a bright room.\n"
                "Scene lights at bake time:\n%s",
                mean,
                ", %.0f%% of it at the half-float ceiling -- data lost"
                % (saturated * 100.0)
                if saturated > 0.001
                else "",
                self.LIGHT_DIAL,
                self._light_audit(getattr(self, "_last_lit", None)),
            )
            return (
                f"bake is BLOWN OUT — check light {self.LIGHT_DIAL} "
                f"(see {self.LOG_NAME})."
            )
        return None

    def plan_sizes(
        self, plan: Dict[str, List[Tuple[str, List[float]]]]
    ) -> Dict[str, Tuple[int, int]]:
        """``{object: (width, height)}`` -- the pixel footprint each object occupies.

        The size that makes an :meth:`atlas_plan` exact: the assembler resizes
        each tile into these dimensions anyway, so producing them at any other
        size is work thrown away. Derived through
        ``ImgUtils.atlas_pixel_rects``, the same rounding SSoT
        :meth:`_pack_group` places with, so a tile never needs rescaling.
        """
        from pythontk.img_utils._img_utils import ImgUtils

        sizes: Dict[str, Tuple[int, int]] = {}
        for entries in plan.values():
            pixel_rects = ImgUtils.atlas_pixel_rects(
                [rect for _n, rect in entries], self.resolution
            )
            for (name, _rect), (row0, row1, col0, col1) in zip(entries, pixel_rects):
                sizes[name] = (max(1, col1 - col0), max(1, row1 - row0))
        return sizes

    def commit_lightmap(
        self,
        mapping: Dict[str, str],
        *,
        scale_offsets: Optional[Dict[str, List[float]]] = None,
    ) -> Dict[str, str]:
        """Record maps baked elsewhere: :meth:`LightmapRecordsBase.commit`.

        :meth:`bake` records its own maps; this is for a caller that ran
        :meth:`bake_separated` / :meth:`bake_atlas` itself. *mapping* is
        ``{object: lightmap path}`` and *scale_offsets* each object's atlas
        rect (see :meth:`pack_atlas`).

        Returns:
            ``{object: lightmap path}`` for each object recorded.
        """
        return self.RECORDS.commit(mapping, scale_offsets=scale_offsets)

    def revert(self, objects: Optional[List[str]] = None) -> List[str]:
        """Take the lightmaps off *objects*, or off every baked object for ``None``.

        :meth:`LightmapRecordsBase.revert`: the markers go and the manifest is
        republished, in one undo chunk. The materials were never changed and
        the EXR files stay on disk. Returns the nodes cleared.
        """
        return self.RECORDS.revert(objects)

    def revert_lightmap(self, objects: Optional[List[str]] = None) -> List[str]:
        """:meth:`revert`, under its original name."""
        return self.RECORDS.revert(objects)

    def baked_objects(self, objects: Optional[List[str]] = None) -> List[str]:
        """The objects :meth:`revert` would take the lightmap from.

        :meth:`LightmapRecordsBase.baked_objects`: those of *objects* carrying a
        lightmap marker or named in the scene's lightmaps record, or every one
        for ``None``.
        """
        return self.RECORDS.baked_objects(objects, unmarked=True)

    def track(self, objects: Optional[List[str]] = None) -> List[str]:
        """Start tracking *objects*' untracked maps as they stand -- no render.

        :meth:`LightmapRecordsBase.track`, under the lighting this baker would
        bake *objects* with (:meth:`_lighting_state`): for maps known to match
        the scene, so their changes from here on are detected. A map that may
        be out of date wants :meth:`rebake` instead. Returns the transforms
        now tracked.
        """
        return self.RECORDS.track(objects, lighting=self._lighting_state(objects))

    def combine_sizes(
        self, maps: Optional[List[str]] = None
    ) -> List[Tuple[int, float]]:
        """``[(size, kept)]`` -- the atlas sizes :meth:`combine` of *maps* can
        take, smallest first: from the largest map the groups read now, by
        powers of two, up to the first that keeps every object's detail
        (``kept``: the least of any object's new cell edge over its old one,
        1.0 at most), at most :attr:`COMBINE_MAX_SIZE`. The last keeps the
        most. Laid out as :meth:`combine` lays it; nothing written.
        """
        groups = self._combine_groups(maps)
        if not groups:
            return []
        readers = [r for _paths, objs in groups for r in objs]
        dims = {p: self._map_dims(p) for paths, _objs in groups for p in paths}
        old = self._cell_texels(readers, dims)
        # A map that cannot be read sizes nothing: the baker's own resolution.
        largest = max(max(d) for d in dims.values()) or int(self.resolution)
        size = 1 << max(0, int(math.ceil(math.log2(max(largest, 1)))))
        out: List[Tuple[int, float]] = []
        while True:
            with self._at_resolution(size):
                new = self.plan_sizes(self.atlas_plan(readers))
            kept = min(
                (
                    min(1.0, new[o][0] / max(old[o][0], 1.0), new[o][1] / max(old[o][1], 1.0))
                    for o in new
                    if o in old
                ),
                default=1.0,
            )
            out.append((size, kept))
            if kept >= self.COMBINE_KEEP or size >= self.COMBINE_MAX_SIZE:
                return out
            size *= 2

    def combine(
        self,
        maps: Optional[List[str]] = None,
        size: Optional[int] = None,
        merge_materials: bool = True,
        on_progress: Optional[Callable[[int, int, str], Any]] = None,
    ) -> LightmapBakeResult:
        """Pack each split group *maps* belong to into one atlas -- no render.

        A split (:meth:`_splits`): one material in two shading groups, or a
        duplicate of it, baked apart. Each object's lighting is cut from the
        map it reads now (:meth:`_reused_tile`: its cell, through its
        binding) and packed as a fresh bake packs it (:meth:`atlas_plan`,
        :meth:`pack_atlas`: one texel density, gutters filled, seams
        stitched) into the group's own folder -- under a name no other scene
        file reads, so a map another scene shares is never written -- when
        the scene is saved; until then it waits in the session
        (``LightmapRecordsBase._stage``), and an unsaved Combine leaves the saved
        scene's maps as they were. The maps nothing reads any more are set
        aside at that save (:meth:`LightmapRecordsBase.superseding`); each object keeps when, and
        under what lighting, it was baked. One undo step for the scene's part.

        Parameters:
            maps: Map file names (or paths) whose groups combine; ``None``:
                every split.
            size: The atlas size, px; ``None``: the last of
                :meth:`combine_sizes` (every object's detail kept).
            merge_materials: Merge the group's duplicate materials into one
                (``_merge_duplicates``): the duplicates
                are what split the maps. Last, once every object is cut: a
                cancel, or a map that cannot be read, merges nothing.
            on_progress: ``(done, total, object) -> bool`` per object cut, as
                :meth:`bake`'s; ``False`` cancels before anything is written.

        Returns:
            :class:`LightmapBakeResult` -- ``refused`` when nothing is split,
            or the combine was cancelled.
        """
        result = LightmapBakeResult()
        groups = self._combine_groups(maps)
        if not groups:
            result.refused = "Nothing to combine: no map is split."
            return result
        with self.RECORDS.HOST.undo_step("Combine Lightmaps"):
            for paths, readers in groups:
                names = [os.path.basename(p) for p in paths]
                # An earlier group's merge can mend a later one: no longer
                # split, it has nothing to combine and no size to offer.
                if not self._combine_groups(names):
                    continue
                chosen = size or self.combine_sizes(names)[-1][0]
                part = self._combine_group(
                    paths, readers, chosen, merge_materials, on_progress
                )
                self._merge_result(result, part)
                if part.refused and not part.maps:
                    break
        if not result.maps and not result.refused:
            result.refused = "Nothing to combine: no map is split."
        return result

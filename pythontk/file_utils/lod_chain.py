# !/usr/bin/python
# coding=utf-8
"""``LodChain``: the one level-of-detail convention every carrier writes.

A LOD group is a node ``<base>`` whose children ``<base>_LOD0`` ..
``<base>_LOD<n>`` are its levels, most detailed first, at most
:attr:`LodChain.MAX_LEVELS`. Its switch points are screen-relative heights,
one per level: the height (0..1 of the screen) below which that level stops
being drawn, the last one the cull height (0: never culled).

Adopted, not invented. The names are the ``_LOD<n>`` convention game
engines' model importers read, and LOD0 is the most detailed in every source
(the engines, glTF's ``MSFT_lod``, OpenUSD, the FBX SDK, RealityKit). Each
format then states the group in its own terms around the same names: FBX an
``FbxLODGroup`` node attribute on ``<base>`` (thresholds in percent, one fewer
than its children), glTF ``MSFT_lod`` on the LOD0 node, USD a variant set
``LOD`` with variants ``LOD0..n`` (the convention engines' USD importers
read). The heights read straight across: an engine's screen-relative
transition height and ``MSFT_screencoverage`` are per level with the cull last.

Reads every known form: the names in any case, and the ``LOD_<n>`` level
containers DCCs' LOD generators write (named in :attr:`notes`: engines'
importers read neither).

Plain values in and out, so the hosts, the converters and the importers share
one reading; nothing here touches a scene or a file.
"""

import logging
import math
import numbers
import re
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from pythontk.core_utils.field_rules import FieldRules
from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.file_utils.mesh_reduction import MeshReduction
from pythontk.str_utils._str_utils import StrUtils

logger = logging.getLogger(__name__)


class LodChain(HelpMixin):
    """The LOD convention: level names, groups, their issues and switch heights.

    A *node* given to :meth:`groups` is a mapping with ``path`` (a ``|``
    separated path, the leaf the name), ``parent`` (its parent's path, ``None``
    at the scene root) and optionally ``triangles`` and ``bounds`` (its world
    box with its subtree, ``((xmin, ymin, zmin), (xmax, ymax, zmax))``), each
    ``None`` when unknown.
    """

    #: The level suffix written; read in any case.
    SUFFIX = "_LOD"
    #: The strictest reader's limit (a game engine's LOD group).
    MAX_LEVELS = 8
    #: How far a level's box corner may stray from LOD0's, as a share of
    #: LOD0's diagonal, before it is noted: a reduction moves the surface a
    #: little; a level that moved or lost a part pops at its switch.
    BOUNDS_TOLERANCE = 0.1

    _LEVEL = re.compile(r"^(?P<base>.+?)_lod(?P<index>\d+)$", re.IGNORECASE)
    _CONTAINER = re.compile(r"^lod_?(?P<index>\d+)$", re.IGNORECASE)

    # ------------------------------------------------------------ names
    @staticmethod
    def _leaf(path: str) -> str:
        return str(path).rsplit("|", 1)[-1]

    @classmethod
    def parse(cls, name: str) -> Optional[Tuple[str, int]]:
        """``(base, index)`` for a level name ``<base>_LOD<n>`` (any case), else ``None``.

        A path is read by its leaf; a namespace stays part of the base.
        """
        match = cls._LEVEL.match(cls._leaf(name))
        if not match:
            return None
        return match.group("base"), int(match.group("index"))

    @classmethod
    def parse_container(cls, name: str) -> Optional[int]:
        """The level a ``LOD_<n>`` / ``LOD<n>`` container holds (DCCs' LOD
        generators, USD's ``LOD`` variants), else ``None``."""
        match = cls._CONTAINER.match(cls._leaf(name))
        return int(match.group("index")) if match else None

    @classmethod
    def level_name(cls, base: str, index: int) -> str:
        """The name of level *index* of *base*: ``<base>_LOD<index>``."""
        if not 0 <= int(index) < cls.MAX_LEVELS:
            raise ValueError(f"A LOD level is 0..{cls.MAX_LEVELS - 1}, not {index}.")
        return f"{base}{cls.SUFFIX}{int(index)}"

    # ------------------------------------------------------------ groups
    @classmethod
    def groups(cls, nodes: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """The LOD groups among *nodes*, ordered by parent then base.

        Returns:
            One dict per group: ``parent`` (the group's node, ``None`` at the
            scene root), ``base``, ``form`` (``"names"`` or ``"containers"``),
            ``levels`` (paths by level, ``None`` where one is missing),
            ``triangles`` (each level's count, ``None`` where unknown),
            ``issues`` (what keeps it from being written as a group: it then
            ships as plain nodes, as authored) and ``notes`` (what a reader
            should know but does not block it).
        """
        nodes = [dict(n) for n in nodes]
        children: Dict[Optional[str], Set[str]] = {}
        for node in nodes:
            children.setdefault(node.get("parent"), set()).add(node["path"])

        found: Dict[Tuple[Optional[str], str, str], Dict[str, Any]] = {}
        for node in nodes:
            parent = node.get("parent")
            parsed = cls.parse(node["path"])
            if parsed is not None:
                base, index = parsed
                key = (parent, "names", base.casefold())
                spelled = base
            else:
                index = cls.parse_container(node["path"])
                if index is None:
                    continue
                key = (parent, "containers", "")
                spelled = cls._leaf(parent) if parent else "LOD containers at the scene root"
            entry = found.setdefault(key, {"base": spelled, "members": []})
            entry["members"].append((index, node["path"], node.get("triangles"), node.get("bounds")))

        groups = []
        for (parent, form, _), entry in found.items():
            members = sorted(entry["members"], key=lambda m: (m[0], m[1]))
            if len(members) < 2:
                continue  # a lone level: see lone_levels
            groups.append(cls._group(parent, form, entry["base"], members, children.get(parent, set())))
        groups.sort(key=lambda g: (g["parent"] or "", g["base"].casefold(), g["form"]))
        return groups

    @classmethod
    def _group(
        cls,
        parent: Optional[str],
        form: str,
        base: str,
        members: Sequence[Tuple[int, str, Optional[int], Any]],
        siblings: Set[str],
    ) -> Dict[str, Any]:
        issues: List[str] = []
        notes: List[str] = []
        top = max(member[0] for member in members)
        if top >= cls.MAX_LEVELS:
            # Bounded before anything is sized by it: a name states the number
            # (a building model's Wall_LOD300 is a level of development).
            issues.append(
                f"{base}: LOD{top} is past the {cls.MAX_LEVELS}-level limit "
                f"(LOD0..LOD{cls.MAX_LEVELS - 1}); not read as a LOD group."
            )
            return {
                "parent": parent,
                "base": base,
                "form": form,
                "levels": [member[1] for member in members],
                "triangles": [member[2] for member in members],
                "issues": issues,
                "notes": notes,
            }
        levels: List[Optional[str]] = [None] * (top + 1)
        triangles: List[Optional[int]] = [None] * (top + 1)
        bounds: List[Any] = [None] * (top + 1)
        for index, path, count, box in members:
            if levels[index] is not None:
                issues.append(f"{base}: LOD{index} is named twice ({levels[index]}, {path}).")
                continue
            levels[index], triangles[index], bounds[index] = path, count, box
        if levels[0] is None:
            issues.append(f"{base}: no LOD0, the most detailed level.")
        for index in range(1, top):
            if levels[index] is None:
                issues.append(f"{base}: LOD{index} is missing between LOD0 and LOD{top}.")
        known = [(i, t) for i, t in enumerate(triangles) if t is not None]
        for (_, before), (index, count) in zip(known, known[1:]):
            if count >= before:
                issues.append(f"{base}: LOD{index} has no fewer triangles than LOD{index - 1}.")
        if parent is None:
            issues.append(f"{base}: its levels sit at the scene root; a LOD group needs a node of its own.")
        elif len(siblings) > len({member[1] for member in members}):  # its levels are among them
            issues.append(f"{base}: its node {parent} holds other nodes beside its levels; a LOD group's node holds its levels alone.")
        strays = cls._stray_levels(bounds)
        if strays:
            notes.append(
                f"{base}: " + "; ".join(f"LOD{i}'s bounds stray {share:.0%} of LOD0's size from LOD0's" for i, share in strays)
                + ". A level that moved, or lost or gained a part, pops at its switch."
            )
        if form == "containers":
            notes.append(
                f"{base}: levels held in LOD_<n> containers (a DCC's LOD generator); "
                "game engines do not read that form: they read levels named <base>_LOD<n>."
            )
        return {
            "parent": parent,
            "base": base,
            "form": form,
            "levels": levels,
            "triangles": triangles,
            "issues": issues,
            "notes": notes,
        }

    @classmethod
    def _stray_levels(cls, bounds: Sequence[Any]) -> List[Tuple[int, float]]:
        """``(level, share)`` for each level whose box corner strays from
        LOD0's by more than :attr:`BOUNDS_TOLERANCE` of LOD0's diagonal; none
        when LOD0's box is unknown or flat. A level of unknown box is not measured."""
        try:
            (low0, high0) = bounds[0]
            diagonal = sum((float(b) - float(a)) ** 2 for a, b in zip(low0, high0)) ** 0.5
        except (TypeError, ValueError, IndexError):
            return []
        if not diagonal > 0.0:
            return []
        strays = []
        for index, box in enumerate(bounds[1:], 1):
            try:
                low, high = box
                share = max(
                    abs(float(v) - float(v0))
                    for corner, corner0 in ((low, low0), (high, high0))
                    for v, v0 in zip(corner, corner0)
                ) / diagonal
            except (TypeError, ValueError):
                continue
            if share > cls.BOUNDS_TOLERANCE:
                strays.append((index, share))
        return strays

    @classmethod
    def lone_levels(
        cls, nodes: Iterable[Mapping[str, Any]], groups: Optional[Sequence[Mapping[str, Any]]] = None
    ) -> List[str]:
        """Level-named nodes with no sibling level: plain nodes with a suffix.
        *groups*: :meth:`groups` of the same *nodes*, when the caller has them."""
        nodes = list(nodes)
        grouped = {p for g in (cls.groups(nodes) if groups is None else groups) for p in g["levels"] if p}
        return sorted(n["path"] for n in nodes if cls.parse(n["path"]) and n["path"] not in grouped)

    #: What an export may ship of the LOD groups (the Scene Exporter's LODs row).
    MODES = ("authored", "lod0", "generate")

    @classmethod
    def names_levels(cls, paths: Iterable[str]) -> bool:
        """Whether any of *paths* is named as a LOD level or level container:
        the cheap gate a host runs before it counts a triangle."""
        return any(cls.parse(p) or cls.parse_container(p) is not None for p in paths)

    @classmethod
    def plan(cls, nodes: Iterable[Mapping[str, Any]], mode: str = "authored") -> Dict[str, Any]:
        """What an export ships of the LOD groups among *nodes* -- the one
        decision every Scene Exporter applies; a host only lists its nodes.

        Parameters:
            nodes: As :meth:`groups` takes them.
            mode: ``"authored"`` ships each valid group as one; ``"lod0"``
                (Most Detailed Only) its most detailed level alone;
                ``"generate"`` (Generate Missing) ships the groups as authored
                (the host generates the missing ones).

        Returns:
            ``{"groups", "drop", "listing", "warnings", "notes", "lone"}``:
            the valid groups, the level paths the write leaves out (each with
            its subtree), one line per group for the export's report, why a
            group ships as plain nodes, what a reader should know, and the
            level-named nodes with no sibling level.
        """
        if mode not in cls.MODES:
            raise ValueError(f"A LOD mode is one of {', '.join(cls.MODES)}, not {mode!r}.")
        nodes = list(nodes)
        groups = cls.groups(nodes)
        valid = [g for g in groups if not g["issues"]]
        lone = cls.lone_levels(nodes, groups)
        notes = [note for g in groups for note in g["notes"]]
        if lone:
            notes.append(
                f"LOD-named node(s) with no sibling level, shipped as plain nodes: "
                f"{', '.join(cls._leaf(p) for p in lone)}."
            )
        return {
            "groups": valid,
            "drop": cls.lower_levels(valid) if mode == "lod0" else [],
            "listing": [f"{g['base']}: {sum(1 for p in g['levels'] if p)} levels" for g in valid],
            "warnings": [f"LOD group shipped as plain nodes -- {i}" for g in groups for i in g["issues"]],
            "notes": notes,
            "lone": lone,
        }

    @staticmethod
    def refine_selection(
        selected: Iterable[str],
        drop: Iterable[str],
        children: Mapping[str, Sequence[str]],
    ) -> List[str]:
        """*selected* with every *drop* path, and its subtree, left out.

        For a writer that carries each selected node's whole subtree (a DCC's
        FBX and USD export): a selected node above a dropped one is replaced by
        its children, recursively, so the write keeps everything else. The
        writer still writes each kept node's ancestors (measured on a DCC's FBX
        export, 2026-11-10: a selected leaf ships with its parents and their
        LOD group, never its siblings).

        Parameters:
            selected: The paths the write would select.
            drop: The paths to leave out (:meth:`plan`'s ``drop``).
            children: ``{path: child paths}`` for the nodes above a dropped one
                -- every child the writer would carry, shapes included.

        Returns:
            The refined paths, in order, each once.
        """
        dropped = {str(p) for p in drop}
        # Every proper ancestor of a dropped path, once: each visit is then a
        # walk up its own path, not a scan of every dropped one.
        above = {d[:i] for d in dropped for i in range(1, len(d)) if d[i] == "|" and d[:i]}
        kept: List[str] = []

        def under_dropped(path: str) -> bool:
            if path in dropped:
                return True
            cut = path.rfind("|")
            while cut > 0:
                if path[:cut] in dropped:
                    return True
                cut = path.rfind("|", 0, cut)
            return False

        def visit(path: str) -> None:
            if under_dropped(path):
                return
            if path in above:
                for child in children.get(path, ()):
                    visit(child)
                return
            kept.append(path)

        for path in selected:
            visit(str(path))
        return list(dict.fromkeys(kept))

    #: The variant set USD states a LOD group in (the convention engines'
    #: USD importers read: variants exactly ``LOD0..n``, one level each).
    USD_VARIANT_SET = "LOD"

    @classmethod
    def variant_plan(cls, groups: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """The USD variant set each group becomes, as plain data a host's USD
        writer authors (``pxr`` lives in the hosts, never here): ``{"group",
        "levels", "variants"}`` -- the group node's name, its level nodes'
        names (LOD0 first) and the variants ``LOD0..n`` that hold them, one
        each. Selected: LOD0, what a reader without LOD support composes."""
        plan = []
        for group in groups:
            levels = [p for p in group.get("levels") or [] if p]
            if group.get("issues") or not group.get("parent") or len(levels) < 2:
                continue
            plan.append(
                {
                    "group": cls._leaf(group["parent"]),
                    "levels": [cls._leaf(p) for p in levels],
                    "variants": [f"LOD{i}" for i in range(len(levels))],
                }
            )
        return plan

    @classmethod
    def record_groups(
        cls,
        groups: Iterable[Mapping[str, Any]],
        ships: Callable[[str], bool],
        heights_of: Callable[[str, int], Sequence[float]],
        note: Optional[Callable[[str], Any]] = None,
        paths_of: Callable[..., Mapping[str, Any]] = lambda **nodes: {},
    ) -> List[Dict[str, Any]]:
        """The ``lods`` record's entries for the valid *groups* a write ships
        -- the one reading both hosts' producers apply.

        Parameters:
            groups: :meth:`groups`.
            ships: Whether the write ships a level, by its name.
            heights_of: The group's switch heights, by its node's path and
                level count (the host's own store).
            note: Where a sentence for the export's report goes (a
                producer's ``ctx.note``); this module's log otherwise.
            paths_of: What an entry states beside its ``name`` and its ``levels``, of
                a group's ``node`` and ``nodes``: the host's
                ``SceneStoreBase.record_paths``. Default: nothing.

        Returns:
            ``{"name", "levels", "heights"}`` per group with at least two levels
            shipped: its node's name, those levels' names, what *paths_of* states of
            them, and their switches
            (:meth:`kept_heights`: a dropped level's range goes to the next).
            Groups sharing a name are listed and said: a reader binds an entry
            by name, so it binds none of them.

        Raises:
            ValueError: *heights_of* gave a group other than one height per
                level, falling within 0..1 (:meth:`check_heights`).
        """
        entries = []
        for group in groups:
            if group.get("issues") or not group.get("parent"):
                continue
            levels = [cls._leaf(p) for p in group["levels"] if p]
            kept = [index for index, name in enumerate(levels) if ships(name)]
            if len(kept) < 2:
                continue
            heights = heights_of(group["parent"], len(levels))
            try:
                if len(heights) != len(levels):
                    raise ValueError(f"{len(heights)} switch heights for {len(levels)} levels: {list(heights)}.")
                cls.check_heights(heights)
            except ValueError as error:
                raise ValueError(f"LOD group {cls._leaf(group['parent'])}: {error}") from None
            nodes = [node for node in group.get("nodes") or () if node] or levels
            entries.append(
                {
                    "name": cls._leaf(group["parent"]),
                    "levels": [levels[k] for k in kept],
                    **paths_of(name=group.get("node"), levels=[nodes[k] for k in kept]),
                    "heights": cls.kept_heights(heights, kept),
                }
            )
        shared = sorted(name for name, count in Counter(e["name"] for e in entries).items() if count > 1)
        if shared:
            (note or logger.warning)(
                f"LOD groups sharing a name ({', '.join(shared)}): a reader binds the record by "
                "name, so it leaves them as its own import made them; give each group its own name."
            )
        return entries

    @staticmethod
    def lower_levels(groups: Iterable[Mapping[str, Any]]) -> List[str]:
        """Every level but each group's most detailed one, group by group."""
        lower: List[str] = []
        for group in groups:
            present = [p for p in group["levels"] if p]
            lower.extend(present[1:])
        return lower

    #: The part thinning that stands for :meth:`thinnings`: each level's own.
    BY_SIGHT = "by sight"
    #: Generation's defaults: levels in all (LOD0 included), each level's
    #: share of the last's triangles (engines' generated mesh LODs halve too), and the
    #: fewest triangles a generated level may have.
    DEFAULT_LEVELS = 3
    DEFAULT_RATIO = 0.5
    MIN_TRIANGLES = 64

    @classmethod
    def ladder(
        cls,
        triangles: int,
        levels: int = DEFAULT_LEVELS,
        ratio: float = DEFAULT_RATIO,
        floor: int = MIN_TRIANGLES,
    ) -> List[int]:
        """The triangle target of each level to generate below a LOD0 of
        *triangles*: each *ratio* of the last, stopping before one would fall
        below *floor*; at most ``levels - 1`` of them (LOD0 is the source).
        Empty when the mesh is too light for a level."""
        if not 1 <= int(levels) <= cls.MAX_LEVELS:
            raise ValueError(f"A LOD group holds 1..{cls.MAX_LEVELS} levels, not {levels}.")
        if not 0.0 < float(ratio) < 1.0:
            raise ValueError(f"Each level keeps a share of the last's triangles, 0..1 exclusive, not {ratio}.")
        targets: List[int] = []
        count = float(triangles)
        for _ in range(int(levels) - 1):
            count *= float(ratio)
            if count < floor:
                break
            targets.append(int(count))
        return targets

    #: Stated in place of targets (:meth:`goals`): no count is asked, and
    #: each level is the lightest that stays within its max deviation.
    LIGHTEST = "lightest"

    @classmethod
    def check_targets(cls, values: Sequence[float], unit: str = "percent") -> List[float]:
        """*values* as the stated target of each level below LOD0, LOD1's
        first, checked: each what one reduction takes
        (``MeshReduction.check_target``: a percent of LOD0's triangles, or
        for *unit* ``"triangles"`` a whole count), each lower than the last.
        No more of them than a group holds below LOD0.

        Raises:
            ValueError: Saying what the list takes.
        """
        MeshReduction.check_unit(unit)
        try:
            stated = [float(value) for value in values]
        except (TypeError, ValueError):
            stated = [float("nan")]
        if not all(math.isfinite(value) for value in stated):
            raise ValueError(f"A level's target is a number, one per level: {list(values)}.")
        if not stated:
            raise ValueError("State one target per level below LOD0; none given.")
        if len(stated) > cls.MAX_LEVELS - 1:
            raise ValueError(
                f"A LOD group holds {cls.MAX_LEVELS - 1} levels below LOD0 at most, not {len(stated)}."
            )
        stated = [MeshReduction.check_target(value, unit) for value in stated]
        for before, after in zip(stated, stated[1:]):
            if not after < before:
                raise ValueError(
                    f"Each level's target is lower than the last: {', '.join(f'{value:g}' for value in stated)}."
                )
        return stated

    @classmethod
    def targets(
        cls,
        triangles: int,
        values: Optional[Sequence[float]] = None,
        unit: str = "percent",
        *,
        levels: int = DEFAULT_LEVELS,
        ratio: float = DEFAULT_RATIO,
        floor: int = MIN_TRIANGLES,
    ) -> List[int]:
        """The triangle target of each level to generate below a LOD0 of
        *triangles*: as stated level by level (*values*, in *unit*:
        :meth:`check_targets`), else the ladder (:meth:`ladder`: *levels*,
        *ratio*).

        A stated percent that would fall below *floor* ends the chain, as the
        ladder does: a share of a light mesh is no level. A stated count is
        taken as it is, and one LOD0 does not exceed is left out: that mesh is
        lighter than the level already, so it gets the levels below it.

        Returns:
            The targets, most detailed first; fewer than were stated for a
            light mesh, none for one too light for a level.
        """
        if not values:
            return cls.ladder(triangles, levels, ratio, floor)
        stated = cls.check_targets(values, unit)
        if unit == "triangles":
            return [int(count) for count in stated if count < triangles]
        targets: List[int] = []
        for percent in stated:
            count = float(triangles) * percent / 100.0
            if count < floor:
                break
            targets.append(int(count))
        return targets

    @classmethod
    def landed(
        cls, base: str, index: int, target: int, count: Optional[int], above: Optional[int]
    ) -> Tuple[bool, Optional[str]]:
        """Whether the level a reducer just made is kept, and whether the
        chain ends with it.

        A mesh loses no more than its pieces allow
        (``MeshReduction.landing``), so a count below that is not reached:
        the level lands over its target, and every level under it would land
        where it did, a twin of it.

        Parameters:
            base: The group's base name.
            index: The level made (LOD1 is 1).
            target: The triangles asked of it.
            count: The triangles it holds; ``None`` when not known.
            above: The triangles of the level above it; ``None`` when not known.

        Returns:
            ``(keep, sentence)``. A sentence is given exactly when the chain
            ends: at this level, which landed over its target by more than
            ``MeshReduction.TARGET_TOLERANCE`` (``keep`` True), or above it, when it is
            no lighter than the level above and so no level (``keep`` False).
            The sentence tells the user so; ``None`` for a level on target,
            after which the next is made.
        """
        landing = MeshReduction.landing(target, count, above)
        asked = f"not the {int(target):,} asked"
        why = "the mesh reduces no further."
        if landing == MeshReduction.NO_LIGHTER:
            ends = "no level made" if index == 1 else f"ends at LOD{index - 1}"
            return False, (
                f"{base}: {ends}. LOD{index} came to {count:,} triangles, {asked}, "
                f"no fewer than LOD{index - 1}: {why}"
            )
        if landing == MeshReduction.SHORT:
            return True, f"{base}: ends at LOD{index} with {count:,} triangles, {asked}: {why}"
        return True, None

    # -------------------------------------------------------------- shape
    @classmethod
    def check_deviation(cls, deviation: Any) -> Optional[List[float]]:
        """*deviation* as the max deviation levels are held to (mesh reducers'
        "max deviation"; ``MeshReduction.SHAPE_LIMIT`` is the default), checked: one
        number for every level, or one per level below LOD0, LOD1's first
        (how many levels there are is :meth:`check_goals`'s to hold),
        each a percent of LOD0's size (above 0, 100 at most) and no lower
        than the last (a lower level is seen smaller: it may stray further,
        never less).

        Returns:
            The limits as stated, or None for ``None`` or none: no level is
            held to the shape, and none is measured.

        Raises:
            ValueError: Saying what a max deviation takes.
        """
        if deviation is None:
            return None
        values = [deviation] if isinstance(deviation, numbers.Real) else list(deviation)
        if not values:
            return None
        try:
            stated = [float(value) for value in values]
        except (TypeError, ValueError):
            stated = [float("nan")]
        if not all(math.isfinite(value) for value in stated):
            raise ValueError(f"A max deviation is a number: {values}.")
        if len(stated) > cls.MAX_LEVELS - 1:
            raise ValueError(
                f"A LOD group holds {cls.MAX_LEVELS - 1} levels below LOD0 at most, not {len(stated)}."
            )
        for value in stated:
            if not 0.0 < value <= 100.0:
                raise ValueError(
                    f"A max deviation is a percent of LOD0's size, above 0 and 100 at most, not {value:g}."
                )
        for before, after in zip(stated, stated[1:]):
            if after < before:
                raise ValueError(
                    f"Each max deviation is no lower than the last: {', '.join(f'{value:g}' for value in stated)}."
                )
        return stated

    @classmethod
    def check_part_deviation(cls, part_deviation: Any) -> Optional[List[float]]:
        """*part_deviation* as how far a small part of a combined mesh may
        stray from its own form before a level is left without it, checked:
        one number for every level, or one per level below LOD0, LOD1's
        first, each a percent of the part's own size, above 0
        (``MeshReduction.check_part_deviation``). Unlike a max deviation, a
        lower level's may be stricter: a part a far level drops costs
        triangles nobody sees.

        Returns:
            The values as stated, or None for ``None`` or none: every part
            stays.

        Raises:
            ValueError: Saying what a part deviation takes.
        """
        return cls._each_level(part_deviation, MeshReduction.check_part_deviation)

    @classmethod
    def check_part_thinning(cls, part_thinning: Any) -> Optional[List[float]]:
        """*part_thinning* as how much of its silhouette any part of a
        combined mesh may lose before it is made again on its own, checked:
        one number for every level, or one per level below LOD0, LOD1's
        first, each a percent of the part's silhouette, above 0 and 100 at
        most (``MeshReduction.check_part_thinning``). 100 lets a level's parts
        go: at that level a small part past the part deviation is left out
        instead.

        Returns:
            The values as stated, or None for ``None`` or none: no silhouette
            is read.

        Raises:
            ValueError: Saying what a part thinning takes.
        """
        return cls._each_level(part_thinning, MeshReduction.check_part_thinning)

    @classmethod
    def thinnings(cls, count: int, first: int = 1) -> List[float]:
        """How much of its silhouette a part may lose at each of *count* levels
        from LOD*first*, where only sight is asked for (:attr:`BY_SIGHT`):
        ``MeshReduction.PART_THINNING`` at LOD1, twice the last at each level
        below, 75 at most.

        A level is shown at about half the size of the one above, so the
        same part covers half as many pixels, and losing twice the share of it
        moves the picture by as much. At 75 a part is still there to see. Measured
        on a ceiling of 610 pipes, collars, nuts and hangers, 27,812 triangles, a
        quarter of them asked at LOD2: with 25 there too, 13,667 were made,
        since no hex nut loses a side within it, and with 50, 9,043.
        """
        return [min(75.0, MeshReduction.PART_THINNING * 2 ** (level - 1)) for level in range(first, first + count)]

    @classmethod
    def _each_level(cls, stated: Any, check: Callable[[Any], Optional[float]]) -> Optional[List[float]]:
        """*stated*, one value or one per level, each as *check* reads it."""
        if stated is None:
            return None
        values = [stated] if isinstance(stated, (numbers.Real, str)) else list(stated)
        if not values:
            return None
        if len(values) > cls.MAX_LEVELS - 1:
            raise ValueError(
                f"A LOD group holds {cls.MAX_LEVELS - 1} levels below LOD0 at most, not {len(values)}."
            )
        return [check(value) for value in values]

    @staticmethod
    def _per_level(values: Optional[List[float]], count: int, what: str) -> List[Optional[float]]:
        """*values* as one per level of *count*: one value stands for every
        level, a list must hold one per level, none is ``None`` each.

        Raises:
            ValueError: A list of another length: out of step with the levels.
        """
        if values is None:
            return [None] * count
        if len(values) == 1:
            return values * count
        if len(values) != count:
            raise ValueError(
                f"{len(values)} {what}s for {count} level{'s' if count != 1 else ''}: "
                f"state one {what} for every level, or one per level."
            )
        return list(values)

    @classmethod
    def _asked(
        cls,
        values: Any,
        unit: str,
        deviation: Any,
        levels: int,
        part_deviation: Any = None,
        part_thinning: Any = None,
    ) -> Tuple[Optional[List[float]], List[Optional[float]], List[Optional[float]], List[Any]]:
        """What is asked of every mesh, checked: ``(targets, limits, parts, thinning)``.

        *targets* are the stated ones (:meth:`check_targets`), None for the
        ladder and for :attr:`LIGHTEST`; *limits* hold one max deviation per
        level asked, *parts* one part deviation and *thinning* one part
        thinning (``None`` each where none is stated; :attr:`BY_SIGHT` as it is). Each is stated once for every level or
        once per level: a list of another length is out of step with the
        levels, and refused."""

        def thinned(count):
            if isinstance(part_thinning, str) and part_thinning == cls.BY_SIGHT:
                return [cls.BY_SIGHT] * count
            return cls._per_level(cls.check_part_thinning(part_thinning), count, "part thinning")

        limits = cls.check_deviation(deviation)
        parts = cls.check_part_deviation(part_deviation)
        if isinstance(values, str):
            if values != cls.LIGHTEST:
                raise ValueError(f"A level's targets are numbers, or {cls.LIGHTEST!r} for none, not {values!r}.")
            if limits is None:
                raise ValueError("With no target a level is the lightest within a max deviation: state one per level.")
            for before, after in zip(limits, limits[1:]):
                if not after > before:
                    raise ValueError(
                        "With no target each max deviation makes a level, so each is higher than the last: "
                        f"{', '.join(f'{value:g}' for value in limits)}."
                    )
            count = len(limits)
            return (
                None,
                list(limits),
                cls._per_level(parts, count, "part deviation"),
                thinned(count),
            )
        stated = cls.check_targets(values, unit) if values else None
        count = len(stated) if stated is not None else max(int(levels) - 1, 0)
        return (
            stated,
            cls._per_level(limits, count, "max deviation"),
            cls._per_level(parts, count, "part deviation"),
            thinned(count),
        )

    @classmethod
    def check_goals(
        cls,
        values: Any = None,
        unit: str = "percent",
        deviation: Any = MeshReduction.SHAPE_LIMIT,
        levels: int = DEFAULT_LEVELS,
        part_deviation: Any = None,
        part_thinning: Any = None,
    ) -> None:
        """Raise ``ValueError`` unless :meth:`goals` takes *values*, *unit*,
        *deviation*, *part_deviation* and *part_thinning*: asked once, before
        any mesh is touched."""
        cls._asked(values, unit, deviation, levels, part_deviation, part_thinning)

    @classmethod
    def goals(
        cls,
        triangles: int,
        values: Any = None,
        unit: str = "percent",
        *,
        deviation: Any = MeshReduction.SHAPE_LIMIT,
        part_deviation: Any = None,
        part_thinning: Any = None,
        levels: int = DEFAULT_LEVELS,
        ratio: float = DEFAULT_RATIO,
        floor: int = MIN_TRIANGLES,
    ) -> List[tuple]:
        """What each level to generate below a LOD0 of *triangles* is asked
        to be: ``(count, limit, part)``, and its part thinning fourth where
        one is stated, most detailed first.

        Parameters:
            triangles: LOD0's triangles.
            values: Each level's target in *unit* (:meth:`targets`); the
                ladder (*levels*, *ratio*) when ``None``; or
                :attr:`LIGHTEST`: no count (``None``), each level the
                lightest that strays no further than its limit, one level
                per max deviation.
            unit: What *values* state (``MeshReduction.TARGET_UNITS``).
            deviation: The max deviation each level is held to
                (:meth:`check_deviation`): one for every level, or one per
                level. A level keeps the limit stated for its target,
                whichever levels the mesh is too light for. ``None``: no
                limit (``None`` each).
            part_deviation: How far a small part may stray before the level
                is left without it (:meth:`check_part_deviation`): one for
                every level, or one per level, kept with its target as
                *deviation* is. ``None``: every part stays (``None`` each).
            part_thinning: How much of its silhouette any part may lose
                before it is made again on its own
                (:meth:`check_part_thinning`), stated and kept the same way;
                :attr:`BY_SIGHT` for each level's own, which its number
                tells once it stands (:meth:`thinnings`).

        Returns:
            The goals :meth:`descend` makes; none for a mesh too light for a
            level.

        Raises:
            ValueError: Saying what was asked wrong (:meth:`check_goals`).
        """
        stated, limits, *of_parts = cls._asked(values, unit, deviation, levels, part_deviation, part_thinning)
        if part_thinning is None:
            of_parts = of_parts[:1]
        asked = list(zip(limits, *of_parts))
        if isinstance(values, str):
            return [(None, *each) for each in asked] if triangles > floor else []
        counts = cls.targets(triangles, stated, unit, levels=levels, ratio=ratio, floor=floor)
        # A count LOD0 does not exceed is left out from the top, a share
        # under the floor from the bottom: the limits follow their targets.
        skipped = len(stated) - len(counts) if stated is not None and unit == "triangles" else 0
        return [(count, *asked[skipped + index]) for index, count in enumerate(counts)]

    #: The fields a LOD request is typed in, by the keyword :meth:`goals`
    #: and a host's ``generate`` take: :meth:`typed_rules` reads them.
    TYPED_FIELDS = ("targets", "deviation", "part_deviation", "part_thinning")

    @classmethod
    def typed_rules(cls) -> FieldRules:
        """A LOD request as four typed fields hold it, checked alone and
        against each other (``FieldRules``), each out-of-step field blamed
        on its own:

        - ``targets``: each level's target as typed
          (``MeshReduction.typed_targets``: ``50%, 25%`` or ``5000, 1000``),
          read as ``(targets, unit)``; blank, none.
        - ``deviation``: the max deviation, one number or one per level
          (:meth:`check_deviation`); blank, none.
        - ``part_deviation``: the part deviation, one number or one per
          level (:meth:`check_part_deviation`); blank, none.
        - ``part_thinning``: the part thinning, one number or one per
          level (:meth:`check_part_thinning`); blank, :attr:`BY_SIGHT`.

        A target or a max deviation is stated (else both are blamed); a
        list of max deviations is one per target (with no target, each a
        level, rising), and a list of part deviations or thinnings one per
        level (each :meth:`check_goals`).
        """

        def targets(text):
            typed, unit = MeshReduction.typed_targets(text)
            return (cls.check_targets(typed, unit) if typed else [], unit)

        def stated(targets, deviation):
            if not targets[0] and deviation is None:
                raise ValueError("State a target or a mesh deviation; none given.")

        def in_step(targets, deviation, part_deviation=None):
            cls.check_goals(targets[0] or cls.LIGHTEST, targets[1], deviation, part_deviation=part_deviation)

        def thinning_in_step(targets, deviation, part_thinning):
            cls.check_goals(targets[0] or cls.LIGHTEST, targets[1], deviation, part_thinning=part_thinning)

        return (
            FieldRules()
            .field("targets", targets)
            .field("deviation", lambda text: cls.check_deviation(StrUtils.typed_numbers(text)))
            .field("part_deviation", lambda text: cls.check_part_deviation(StrUtils.typed_numbers(text)))
            .field(
                "part_thinning", lambda text: cls.check_part_thinning(StrUtils.typed_numbers(text)) or cls.BY_SIGHT
            )
            .rule(("targets", "deviation"), stated)
            .rule(("targets", "deviation"), in_step, blames="deviation")
            .rule(("targets", "deviation", "part_deviation"), in_step, blames="part_deviation")
            .rule(("targets", "deviation", "part_thinning"), thinning_in_step, blames="part_thinning")
        )

    @classmethod
    def typed_goals(
        cls, targets: str = "", deviation: str = "", part_deviation: str = "", part_thinning: Optional[str] = None
    ) -> Dict[str, Any]:
        """The keywords :meth:`goals` and a host's ``generate`` take, from a
        LOD request as typed (:meth:`typed_rules`): ``targets`` (the numbers
        typed, or :attr:`LIGHTEST` for none), ``unit``, ``deviation`` and
        ``part_deviation`` (each a list, or ``None`` for none), and
        ``part_thinning`` the same where a field for it is given.

        Raises:
            ValueError: The first field's problem, as :meth:`typed_rules`
                says it.
        """
        read = cls.typed_rules().read(
            {"targets": targets, "deviation": deviation, "part_deviation": part_deviation, "part_thinning": part_thinning}
        )
        stated, unit = read["targets"]
        return {
            "targets": stated or cls.LIGHTEST,
            "unit": unit,
            "deviation": read["deviation"],
            "part_deviation": read["part_deviation"],
            **({} if part_thinning is None else {"part_thinning": read["part_thinning"]}),
        }

    @staticmethod
    def left_out(base: str, dropped: Mapping[int, Tuple[int, int]]) -> Optional[str]:
        """The sentence that says which levels of *base* are without their
        broken parts (``MeshReduction.broken_parts``), or None when none is.

        Parameters:
            base: The group's base name.
            dropped: ``{level number: (parts, triangles)}`` removed from it.
        """
        levels = [
            f"{parts:,} of LOD{index} ({triangles:,} triangle{'s' if triangles != 1 else ''})"
            for index, (parts, triangles) in sorted(dropped.items())
            if parts
        ]
        if not levels:
            return None
        return f"{base}: parts that no longer held their shape are left out: {', '.join(levels)}."

    @staticmethod
    def made_again(base: str, mended: Mapping[int, Tuple[int, int]]) -> Optional[str]:
        """The sentence that says which levels of *base* had parts made
        again on their own (``MeshReduction.failing_parts``), or None when none
        had.

        Parameters:
            base: The group's base name.
            mended: ``{level number: (parts, triangles added)}``.
        """
        levels = [
            f"{parts:,} of LOD{index} "
            f"({abs(triangles):,} {'fewer' if triangles < 0 else 'more'} triangle{'s' if abs(triangles) != 1 else ''})"
            for index, (parts, triangles) in sorted(mended.items())
            if parts
        ]
        if not levels:
            return None
        return f"{base}: parts that lost their shape are made again on their own: {', '.join(levels)}."

    @classmethod
    def descend(
        cls,
        base: str,
        triangles: int,
        goals: Sequence[tuple],
        make: Callable[[int, int], Any],
        measure: Callable[[Any], Tuple[Optional[int], Optional[float]]],
        discard: Callable[[Any], Any],
        note: Optional[Callable[[str], Any]] = None,
        *,
        first: int = 1,
        above: Optional[int] = None,
        finish: Optional[Callable[..., Optional[int]]] = None,
        by_parts: Optional[Callable[..., Optional[Tuple[Any, int]]]] = None,
    ) -> List[Any]:
        """Make the levels below a LOD0 of *triangles* with a host's reducer,
        each held to its max deviation from LOD0's shape.

        No level that strays past its limit is kept. A level asked as a
        count that does is made again at the lightest count that holds; the
        lower counts asked would stray further, so the chain ends there
        unless a level below is held to a looser limit, and one held to a
        limit a heavier count already broke is not made. A level asked with
        no count is the lightest within its limit, and a limit no lighter
        level meets is passed over for the next, looser one (a mesh strays
        in steps, as its parts go: measured on a production assembly,
        nothing between 0.4 and 1.5 percent). A level with no limit is kept
        as made. A mesh also reduces no further than its pieces allow
        (:meth:`landed`). A level kept from a search is lighter than the one
        above by more than ``MeshReduction.TARGET_TOLERANCE``: a near twin is no
        level. Every level made is a trial the chain remembers: a later
        search begins from what the earlier ones showed, and a level is
        measured once (measured on production meshes in both hosts: a chain
        of three deviations takes about half the time).

        Parameters:
            base: The group's base name, for the sentence.
            triangles: LOD0's triangles.
            goals: Each level's ``(count, limit, part)``, its part thinning
                fourth where one is stated (:meth:`goals`): by sight, that of
                the number the level is kept under.
            make: ``make(index, count)``: the host's level *index* reduced
                from LOD0 to about *count* triangles, the same level each
                time it is asked the same count. One level of an index
                stands at a time, and the levels kept are numbered from
                *first* without a gap.
            measure: ``measure(level)``: its ``(triangles, deviation)``
                (``ShapeCheck.stray``), either ``None`` when not known. A level
                that cannot be measured is kept as made.
            discard: ``discard(level)``: remove a level that is not kept.
            note: Where each sentence goes that says a level is not what was
                asked, or why the chain ended short; this module's log when
                ``None``.
            first: The number of the first level made: the levels above it
                stand as they are (a group that gains levels below its own).
            above: The triangles of the level above *first*; LOD0's when
                ``None``.
            finish: ``finish(level, index, limit, part)``: a host's last
                word on each level kept, told its number, the limit it was
                held to and its part deviation, then its part thinning where
                its goal states one (it makes the parts that no longer hold
                their form again, ``MeshReduction.failing_parts``, or leaves the
                small ones out, ``MeshReduction.broken_parts``). It returns the level's
                triangles when it changed them: the next level is judged
                against that count, and a level it made heavier, to a near
                twin of the level above, is no level: the chain ends above
                it.
            by_parts: ``by_parts(index, count, limit, part, thinning)``: the
                host's level *index* with each part of LOD0 reduced alone
                (``PartReduction.level``), as ``(level, its triangles)``;
                asked where a goal has its parts judged by sight. Every part
                holds its own limits there, so the level is not measured, and
                it is over its count only where they take more. One hardly
                lighter than the level above is no level, and is said. ``None``
                for a mesh with no parts: *make* reduces that one whole.

        Returns:
            The levels kept, most detailed first.
        """
        kept: List[Any] = []
        above = triangles if above is None else above
        passed: List[Tuple[int, float]] = []  # each limit no lighter level met: the level it was to be, the limit
        seen: List[Tuple[int, Optional[int], Optional[float]]] = []  # each trial: the count asked, the count made, how far it strays
        broken: Optional[float] = None  # the loosest limit a count asked strayed past
        say = note or logger.warning
        for position, goal in enumerate(goals):
            index = first + len(kept)
            count, limit, *of_parts = cls._at(goal, index)
            over = "LOD0" if index == 1 else f"LOD{index - 1}"
            ends = "no level made" if index == 1 else f"ends at {over}"
            sentence, last = None, False
            apart = None
            if by_parts is not None and of_parts[1:] and cls._by_sight(of_parts[1]):
                apart = by_parts(index, count, limit, *of_parts)
            if apart is not None:
                level, made = apart
                twin = made * (1.0 + MeshReduction.TARGET_TOLERANCE) > above
                # What a level below is asked is weighed at the number it would have.
                below = (cls._at(later, index if twin else index + 1) for later in goals[position + 1 :])
                looser = any(cls._looser(later[1:], (limit, *of_parts)) for later in below)
                if twin:
                    discard(level)
                    level, last = None, not looser
                    lighter = "no lighter" if made >= above else "hardly lighter"
                    asked = f"at {count:,} triangles" if count is not None else f"within {limit:g}%"
                    opening = f"{ends}. LOD{index} came to" if last else f"no level {asked}: it came to"
                    sentence = (
                        f"{base}: {opening} {made:,} triangles, {lighter} than {over}: "
                        "its parts hold their forms with no fewer."
                    )
                elif count is not None and made > count * (1.0 + MeshReduction.TARGET_TOLERANCE):
                    last = not looser
                    opening = f"ends at LOD{index} with" if last else f"LOD{index} has"
                    sentence = f"{base}: {opening} {made:,} triangles, not the {count:,} asked: its parts hold their forms with no fewer."
                if level is not None:
                    finished = finish(level, index, limit, *of_parts) if finish is not None else None
                    above = made if finished is None else finished
                    kept.append(level)
                if sentence:
                    say(sentence)
                if last:
                    break
                continue
            if count is not None and broken is not None and limit is not None and limit <= broken:
                continue  # a lower count strays further than the one that broke this limit
            fit = MeshReduction.fit(
                count, limit, above, lambda asked, index=index: make(index, asked), measure, discard, seen
            )
            level, made, strays = fit.made, fit.triangles, fit.strays
            if count is None:
                if level is None:
                    passed.append((index, limit))
                    continue
            elif fit.outcome in (MeshReduction.NO_LIGHTER, MeshReduction.SHORT):
                _keep, sentence = cls.landed(base, index, count, fit.landed, above)
                last = True  # the mesh reduces no further
            elif fit.outcome in (MeshReduction.HELD, MeshReduction.NONE_HOLDS):
                broken = limit
                last = not any(later is not None and later > limit for _, later, *_ in goals[position + 1 :])
                if level is None:
                    opening = f"{ends}. LOD{index} at" if last else "no level at"
                    sentence = (
                        f"{base}: {opening} {count:,} triangles{'' if last else ': it'} strays {strays:.2g}% of "
                        f"its size from LOD0, and nothing lighter than {over} stays within {limit:g}%."
                    )
                else:
                    opening = f"ends at LOD{index} with" if last else f"LOD{index} has"
                    sentence = (
                        f"{base}: {opening} {made:,} triangles, not the {count:,} asked: "
                        f"fewer strays past {limit:g}% of its size."
                    )
            if level is not None and finish is not None:
                trimmed = finish(level, index, limit, *of_parts)
                grew = trimmed is not None and (made is None or trimmed > made)
                made = trimmed if trimmed is not None else made
                if grew and made * (1.0 + MeshReduction.TARGET_TOLERANCE) > above:
                    discard(level)
                    level, last = None, True
                    sentence = (
                        f"{base}: {ends}. LOD{index} came to {made:,} triangles with its parts made again, "
                        f"no lighter than {over}."
                    )
            if level is not None:
                kept.append(level)
                above = made if made is not None else above
            if sentence:
                say(sentence)
            if last:
                break
        if passed:
            index, limit = passed[0]
            over = "LOD0" if index == 1 else f"LOD{index - 1}"
            if first + len(kept) > index:  # a looser one after it was met
                sentence = (
                    f"{base}: {len(kept)} of {len(goals)} levels made: nothing lighter than {over} stays within "
                    f"{limit:g}% of its size."
                )
            else:  # none was: the loosest asked says how far out of reach
                ends = "no level made" if index == 1 else f"ends at {over}"
                lighter = "nothing lighter than LOD0" if index == 1 else "nothing lighter"
                sentence = f"{base}: {ends}: {lighter} stays within {passed[-1][1]:g}% of its size."
            say(sentence)
        return kept

    @classmethod
    def _at(cls, goal: Sequence[Any], index: int) -> Tuple[Any, ...]:
        """*goal* as the level LOD*index* is asked it: :attr:`BY_SIGHT` as that level's own part thinning."""
        return tuple(cls.thinnings(1, index)[0] if each == cls.BY_SIGHT else each for each in goal)

    @staticmethod
    def _by_sight(thinning: Optional[float]) -> bool:
        """Whether a goal of this part thinning has its parts judged by their silhouettes: 100 lets one go."""
        return thinning is not None and thinning < 100.0

    @staticmethod
    def _looser(goal: Sequence[Optional[float]], than: Sequence[Optional[float]]) -> bool:
        """Whether *goal* (a max deviation, a part's, a part thinning) lets a level go lighter than another does."""
        return any(b is not None and (a is None or a > b) for a, b in zip(goal, than))

    # ------------------------------------------------------------ heights
    @classmethod
    def fit_heights(cls, heights: Optional[Sequence[float]], count: int) -> List[float]:
        """What a group of *count* levels switches by once levels are made,
        remade or removed below those *heights* state: the switches of the
        levels that still stand, as they are, and the cull. A level added
        below them switches halfway between the last switch and the cull
        (half the last, where nothing is culled). The default ladder
        (:meth:`default_heights`) where *heights* state no switch."""
        stated = [float(height) for height in heights or ()]
        if len(stated) < 2:
            return cls.default_heights(count, cull=stated[-1] if stated else 0.0)
        cull = stated[-1]
        switches = stated[:-1][: max(count - 1, 0)]
        while len(switches) < count - 1:
            switches.append((switches[-1] + cull) / 2.0)
        return switches + [cull]

    @classmethod
    def goals_to_add(
        cls,
        triangles: Sequence[Optional[int]],
        count: int = 1,
        deviation: Any = None,
        *,
        part_deviation: Any = None,
        part_thinning: Any = None,
        name: str = "",
        note: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """What adds *count* levels below a group whose levels hold
        *triangles* (LOD0's first), as the keywords a host's ``rebuild``
        takes: ``targets`` (each added level at half the triangles of the
        level above it: :meth:`ladder` from the last level's count),
        ``unit`` (``"triangles"``), ``deviation``, ``part_deviation`` and,
        where one is stated, ``part_thinning`` (the lowest level's: the last
        of each, ``None`` for none) and ``keep`` (every level under LOD0
        stands as it is).

        Parameters:
            triangles: Each level's triangle count, LOD0's first.
            count: How many levels to add.
            deviation: The max deviation the group's levels are held to
                (:meth:`check_deviation`: one number, or one per level).
            part_deviation: Their part deviation
                (:meth:`check_part_deviation`: one number, or one per level).
            part_thinning: Their part thinning
                (:meth:`check_part_thinning`: one number, or one per level), or
                :attr:`BY_SIGHT`, handed on: each added level's own.
            name: The group's, leading what is said of it.
            note: Where the sentence goes that says fewer levels fit above
                :attr:`MIN_TRIANGLES` than were asked; the log when ``None``.

        Returns:
            The keywords.

        Raises:
            ValueError: *count* is below 1, the group would hold more than
                :attr:`MAX_LEVELS`, its last level has too few triangles for
                another, or *deviation* or *part_deviation* is none.
        """
        count, have = int(count), len(triangles)
        if count < 1:
            raise ValueError(f"Levels are added 1 or more at a time, not {count}.")
        if not 1 <= have or have + count > cls.MAX_LEVELS:
            raise ValueError(f"A LOD group holds 1..{cls.MAX_LEVELS} levels, not {have + count}.")
        limits = cls.check_deviation(deviation)
        parts = cls.check_part_deviation(part_deviation)
        thinning = part_thinning
        if thinning != cls.BY_SIGHT:
            thinning = (cls.check_part_thinning(thinning) or [None])[-1]
        lead = f"{name}: " if name else ""
        targets = cls.ladder(triangles[-1] or 0, count + 1)
        if not targets:
            raise ValueError(f"{lead}too few triangles for another level.")
        if len(targets) < count:
            said = (
                f"{lead}{len(targets)} of {count} levels added: "
                f"another would fall below {cls.MIN_TRIANGLES} triangles."
            )
            note(said) if note is not None else logger.info(said)
        return {
            "targets": targets,
            "unit": "triangles",
            "deviation": limits[-1] if limits else None,
            "part_deviation": parts[-1] if parts else None,
            **({} if thinning is None else {"part_thinning": thinning}),
            "keep": have - 1,
        }

    @classmethod
    def drop_levels(cls, heights: Sequence[float], levels: Sequence[int]) -> List[float]:
        """*heights* once the levels numbered *levels* (LOD1 is 1) are
        removed: each takes with it the switch it came in at, so the level
        above shows down to where the next one left takes over.

        Raises:
            ValueError: A level named is LOD0 or none of the group's, or no
                level would be left under LOD0.
        """
        gone = {int(level) for level in levels}
        count = len(heights)
        if any(not 1 <= level <= count - 1 for level in gone):
            raise ValueError(
                f"A level removed is one under LOD0 (1 to {count - 1}), not {', '.join(map(str, sorted(gone)))}."
            )
        if count - len(gone) < 2:
            raise ValueError("A LOD group keeps a level under LOD0.")
        return [float(height) for index, height in enumerate(heights) if index + 1 not in gone]

    @staticmethod
    def dropped_switches(before: Sequence[float], after: Sequence[float]) -> List[int]:
        """The levels (LOD1 is 1) whose switch is gone from *after*, a
        group's switches *before* with values taken out: a list edited to
        remove levels (:meth:`drop_levels`).

        Raises:
            ValueError: *after* is not *before* with values taken out (a
                value changed, added or moved names no level).
        """
        dropped: List[int] = []
        position = 0
        for index, value in enumerate(before):
            if position < len(after) and math.isclose(
                float(value), float(after[position]), rel_tol=1e-5, abs_tol=1e-9
            ):
                position += 1
            else:
                dropped.append(index + 1)
        if position != len(after):
            raise ValueError("The list is not the group's switches with values taken out.")
        return dropped

    @classmethod
    def default_heights(cls, count: int, first: float = 0.5, cull: float = 0.0) -> List[float]:
        """A ladder for *count* levels: each switch at half the last, then *cull*."""
        if count < 1:
            raise ValueError(f"A LOD group has at least one level, not {count}.")
        heights = [float(first) * 0.5**i for i in range(count - 1)] + [float(cull)]
        cls.check_heights(heights)
        return heights

    @staticmethod
    def check_heights(heights: Sequence[float]) -> None:
        """Raise ``ValueError`` unless *heights* fall level by level within 0..1."""
        if not heights:
            raise ValueError("A LOD group states one height per level; none given.")
        for height in heights:
            if not 0.0 <= float(height) <= 1.0:
                raise ValueError(f"A switch height is a fraction of the screen, 0..1, not {height}.")
        for before, after in zip(heights, heights[1:]):
            if not float(after) < float(before):
                raise ValueError(f"Switch heights must fall level by level: {list(heights)}.")

    @staticmethod
    def to_fbx_thresholds(heights: Sequence[float]) -> List[float]:
        """FbxLODGroup thresholds in percent: one fewer than the levels (no cull)."""
        return [round(float(h) * 100.0, 6) for h in heights[:-1]]

    @staticmethod
    def from_fbx_thresholds(thresholds: Sequence[float], cull: float = 0.0) -> List[float]:
        """Heights from FbxLODGroup percent thresholds, with *cull* for the last level."""
        return [float(t) / 100.0 for t in thresholds] + [float(cull)]

    @staticmethod
    def kept_heights(heights: Sequence[float], kept: Sequence[int]) -> List[float]:
        """The switch heights of a group a write ships only some levels of:
        each kept level (*kept*, indices into the group's levels, rising) but
        the last switches where it did, and the last kept draws down to the
        group's cull -- a dropped level's range goes to the next one kept."""
        kept = sorted(int(k) for k in kept)
        if not kept:
            return []
        return [float(heights[k]) for k in kept[:-1]] + [float(heights[-1])]

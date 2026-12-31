# !/usr/bin/python
# coding=utf-8
"""A shadow rig's planes, images, atlas and record, with no DCC.

A rig is one quad on the ground that carries a target's shadow: a silhouette
drawn from where its source stands, and a horizon map a shader marches for any
source position. What does not depend on the host is written here: which image
a plane reads and which name a new one takes, how the planes are packed into
one atlas and taken out of it, when a silhouette is stale and how it is drawn
again, which maps an export bakes, which planes it leaves out and what it says
of them, and the order a rig is built again in. Which image it may write over or
delete is :class:`~pythontk.core_utils.engines.lighting.shadow_images.ShadowImages`'
to say. The arithmetic is below it (``ShadowProjection``, ``ShadowHorizon``,
``ShadowAtlas``, ``ShadowRecord``); this stands with the engines because it makes
the ``shadows`` record.

The scene is the host's: :class:`ShadowRigBase` reaches it through
:attr:`~ShadowRigBase.HOST`, a :class:`ShadowRigHost`.
"""

import contextlib
import functools
import io
import json
import logging
import math
import os
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    Hashable,
    Iterable,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Type,
    runtime_checkable,
)

from pythontk.core_utils.engines.lighting.shadow_images import ShadowImages
from pythontk.core_utils.engines.scene_export.export_snapshot import ExportContext
from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.engines.scene_export.scene_records import RecordSpec, SceneRecords
from pythontk.core_utils.engines.scene_export.scene_store import (
    SceneStoreBase,
    _NoRecords,
)
from pythontk.core_utils.engines.scene_export.writer_record import WriterRecord
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.file_dependencies import FileDependencies
from pythontk.geo_utils.shadow_projection import ShadowProjection
from pythontk.geo_utils.shadow_record import ShadowRecord
from pythontk.img_utils.shadow_atlas import ShadowAtlas, StampReader
from pythontk.iter_utils._iter_utils import IterUtils
from pythontk.str_utils._str_utils import StrUtils


@runtime_checkable
class ShadowRigHost(Protocol):
    """What the Shadow Rig asks of the host whose scene it stands in.

    A plane, a target and a source are whatever the host holds a node by: the
    rules hand them back and never look inside. A rig is the host's own
    :class:`ShadowRigBase`.
    """

    def planes(self, nodes: Optional[Sequence[Any]] = None) -> List[Any]:
        """The scene's shadow planes, each once: every one, or with *nodes*
        those among them and under them."""

    def rig(self, plane: Any) -> "ShadowRigBase":
        """The rig of *plane*, read off its stamps. ``ValueError`` says why
        there is none: it was never linked, or what it links is gone."""

    def create(self, targets: Any, **options: Any) -> "ShadowRigBase":
        """Build a rig over *targets* (the host's ``ShadowRig.create``)."""

    def delete(self, plane: Any) -> None:
        """Take the rig of *plane* out of the scene, its images left on disk."""

    def set_aside(self, plane: Any) -> Tuple[Any, Callable[[], None]]:
        """Free the names of the rig of *plane* for the one built in its place,
        and answer the plane as it is held by now and what gives them back."""

    def rename(self, plane: Any, name: str) -> Any:
        """Call *plane* *name*, and answer it as it is held by then."""

    def name(self, plane: Any) -> str:
        """What the record calls *plane*."""

    def key(self, plane: Any) -> Hashable:
        """What tells *plane* from every other this session, one of the same
        name included."""

    def locked(self, plane: Any) -> Optional[Tuple[str, str]]:
        """How the scene holds a *plane* it does not own and the file that does
        (``("referenced", "source file")``), or ``None`` for one of its own."""

    def fixed(self, plane: Any) -> bool:
        """Whether nothing of a *plane* another file holds can be changed here:
        no edit of it would be kept."""

    def borrows(self, plane: Any) -> bool:
        """Whether the mesh or the material of *plane* is not its own to change:
        another file's, or one that draws another object too (a copied plane
        wears the material of the one it was made from, an instance shares its
        mesh as well). A plane another file holds is changed through its own."""

    def give_own(self, plane: Any) -> None:
        """Give a *plane* that :meth:`borrows` a mesh, a material and an image
        node of its own, which show what those did."""

    def other_images(self) -> Iterable[str]:
        """The path of every image the scene reads but through what draws its
        shadow planes alone: another object's textures."""

    def is_live(self, plane: Any) -> bool:
        """Whether the scene still places *plane* itself (it is not baked)."""

    def read(self, plane: Any, name: str, default: Any = None) -> Any:
        """The stamp *name* of *plane*, *default* where it has none."""

    def stamp(self, plane: Any, values: Dict[str, Any]) -> None:
        """Write *values*, by name, as stamps of *plane*, missing ones made."""

    def in_unit(self, plane: Any) -> ContextManager:
        """A block in which the scene is read in the unit of *plane*'s stamps."""

    def record(self, plane: Any, ctx: ExportContext) -> Dict[str, Any]:
        """The entry of *plane* in the record (``ShadowRecord.plane``), its
        lengths in meters as *ctx* writes them."""

    def store(self) -> Type[SceneStoreBase]:
        """The scene's records."""

    def texture_dir(self) -> str:
        """The folder the rig's images go in; ``ValueError`` while the scene has
        no project to keep one in."""

    def read_png(self, path: str) -> Optional[Any]:
        """The image at *path* as ``(h, w, 4)`` uint8, its top row first, or
        ``None`` when it is missing or cannot be read."""

    def save_png(self, path: str, pixels: Any, name: str, author: str = "") -> Any:
        """Write *pixels* (as :meth:`read_png` gives them) to *path*; *name* is
        what a host that holds images calls this one, and *author* is stated in
        the file (:meth:`ShadowImages.signed`). Answers what :meth:`show_map`
        takes. ``OSError`` when it cannot, the file there and what the scene shows
        of it left as they were."""

    def release_map(self, path: str) -> None:
        """Let go of what the scene holds of the image at *path* and nothing in
        it uses."""

    def bound_map(self, plane: Any) -> Optional[str]:
        """The path of the image the material of *plane* samples (the atlas
        while packed), or ``None``."""

    def show_map(self, plane: Any, image: Any) -> None:
        """Have the material of *plane* sample *image*, a path or what
        :meth:`save_png` answered, as it is on disk now."""

    def shown_width(self, plane: Any) -> Optional[int]:
        """The width of the image the scene still holds for *plane* when its
        file is gone, or ``None``."""

    def remap_uvs(self, plane: Any, remap: Callable[[Any], Tuple[float, float]]) -> None:
        """Put each corner's UV of *plane* through *remap*."""

    def publish(self, spec: Any, record: Any, taken_back: Sequence[str] = ()) -> Optional[str]:
        """Commit *record* (``None`` states nothing) as the scene's *spec* and answer
        the JSON it now holds. What it held of a node still there stands, unless
        *taken_back* names that node."""

    def previewed(self, plane: Any) -> bool:
        """Whether *plane* shows its horizon map in the viewport."""

    def preview(self, plane: Any) -> None:
        """Show it, bound to the map of now; ``ValueError`` when it cannot."""


class PureShadowRigHost:
    """The :class:`ShadowRigHost` with no scene: it has no plane, so nothing is
    drawn, packed or published. Its images are plain files."""

    def planes(self, nodes: Optional[Sequence[Any]] = None) -> List[Any]:
        return []

    def rig(self, plane: Any) -> "ShadowRigBase":
        raise ValueError("there is no scene to read a rig from")

    def create(self, targets: Any, **options: Any) -> "ShadowRigBase":
        raise ValueError("there is no scene to build a rig in")

    def delete(self, plane: Any) -> None:
        pass

    def set_aside(self, plane: Any) -> Tuple[Any, Callable[[], None]]:
        return plane, lambda: None

    def rename(self, plane: Any, name: str) -> Any:
        return plane

    def name(self, plane: Any) -> str:
        return str(plane)

    def key(self, plane: Any) -> Hashable:
        return plane

    def locked(self, plane: Any) -> Optional[Tuple[str, str]]:
        return None

    def fixed(self, plane: Any) -> bool:
        return False

    def borrows(self, plane: Any) -> bool:
        return False

    def give_own(self, plane: Any) -> None:
        pass

    def other_images(self) -> Iterable[str]:
        return ()

    def is_live(self, plane: Any) -> bool:
        return False

    def read(self, plane: Any, name: str, default: Any = None) -> Any:
        return default

    def stamp(self, plane: Any, values: Dict[str, Any]) -> None:
        pass

    def in_unit(self, plane: Any) -> ContextManager:
        return contextlib.nullcontext()

    def record(self, plane: Any, ctx: ExportContext) -> Dict[str, Any]:
        return {}

    def store(self) -> Type[SceneStoreBase]:
        return _NoRecords

    def texture_dir(self) -> str:
        raise ValueError("there is no scene to keep an image for")

    def read_png(self, path: str) -> Optional[Any]:
        import numpy as np
        from PIL import Image

        try:
            with Image.open(path) as image:
                return np.array(image.convert("RGBA"))
        except (OSError, SyntaxError, ValueError):  # SyntaxError: a broken chunk
            return None

    def save_png(self, path: str, pixels: Any, name: str, author: str = "") -> Any:
        from PIL import Image

        encoded = io.BytesIO()
        Image.fromarray(pixels, "RGBA").save(encoded, "PNG")
        data = ShadowImages.signed(encoded.getvalue(), author)

        def write(part: str) -> None:
            with open(part, "wb") as file:
                file.write(data)

        FileUtils.atomic_write(path, write)
        return path

    def release_map(self, path: str) -> None:
        pass

    def bound_map(self, plane: Any) -> Optional[str]:
        return None

    def show_map(self, plane: Any, image: Any) -> None:
        pass

    def shown_width(self, plane: Any) -> Optional[int]:
        return None

    def remap_uvs(self, plane: Any, remap: Callable[[Any], Tuple[float, float]]) -> None:
        pass

    def publish(self, spec: Any, record: Any, taken_back: Sequence[str] = ()) -> Optional[str]:
        return None

    def previewed(self, plane: Any) -> bool:
        return False

    def preview(self, plane: Any) -> None:
        raise ValueError("there is no viewport")


def _at_once(action: Callable[..., Any]) -> Callable[..., Any]:
    """The class method *action*, during which the scene's records, and what each
    plane shows, are read once: nothing else writes them meanwhile, and what the
    action writes of them is kept true (``WriterRecord(keep=True)``,
    :meth:`_ShadowRigInternal._show`)."""

    @functools.wraps(action)
    def run(cls: Type["_ShadowRigInternal"], *args: Any, **kwargs: Any) -> Any:
        if cls._HELD is not None:
            return action(cls, *args, **kwargs)
        cls._HELD = WriterRecord(cls.HOST.store(), cls.WRITTEN, cls.DRAWN, keep=True), {}
        try:
            return action(cls, *args, **kwargs)
        finally:
            cls._HELD = None

    return run


class _ShadowRigInternal:
    """What :class:`ShadowRigBase` is made of; see the module docstring."""

    #: The host class's own (``LoggingMixin``).
    logger: logging.Logger

    #: The host adapter (:class:`ShadowRigHost`) the scene is reached through.
    HOST: ShadowRigHost = PureShadowRigHost()

    # What this session already said of a plane, ``(kind, key)``: an authoring
    # publish runs on every dial change, so a lasting condition is told once.
    _NOTED: Set[Tuple[str, Hashable]] = set()
    # The stamps of the maps the record being made states and no plane does,
    # ``{key: {name: value}}`` (:meth:`_bake_aside`); ``None`` while none is made.
    _ASIDE: Optional[Dict[Hashable, Dict[str, Any]]] = None
    # The scene's records and ``{plane: the image it shows}``, for the length of an
    # action (:func:`_at_once`).
    _HELD: Optional[Tuple[WriterRecord, Dict[Hashable, Optional[str]]]] = None
    # What a plane states an image of holds where that is not what it should show
    # (:meth:`_note_drawn`): the digest of no file.
    _NOT_DRAWN = "not drawn"
    # The plane a rebuild replaces, by its key, with the images the new one is
    # drawn over, by their stamps. It is no longer one of the scene's to any
    # rule here.
    _REPLACED: Dict[Hashable, Dict[str, str]] = {}
    # What is said of a plane no image is found on, and what to do.
    _UNSHOWN = "its material shows no silhouette"
    _UNSHOWN_FIX = "Rebuild the rig to give it one."
    # Follow Source: whether it is on, and whether a redraw is already queued.
    _auto_on = False
    _auto_pending = False

    # ------------------------------------------------------------------ planes
    @classmethod
    def _planes(cls, planes: Optional[Sequence[Any]] = None) -> List[Any]:
        """The host's shadow planes, less one being replaced."""
        key, gone = cls.HOST.key, cls._REPLACED
        return [p for p in cls.HOST.planes(planes) if not gone or key(p) not in gone]

    @classmethod
    @contextlib.contextmanager
    def _replacing(cls, key: Hashable, images: Dict[str, str]) -> Iterator[None]:
        """While the plane of *key* is replaced, and *images* are its
        successor's to draw over (``ShadowImages.free_path``)."""
        cls._REPLACED = {key: images}
        try:
            yield
        finally:
            cls._REPLACED = {}

    @classmethod
    def _stamps(cls, plane: Any) -> StampReader:
        """The stamps of *plane* as the model reads them: ``read(name, default)``.
        A map baked aside answers for the plane's own."""
        read = functools.partial(cls.HOST.read, plane)
        aside = cls._ASIDE.get(cls.HOST.key(plane)) if cls._ASIDE else None
        if not aside:
            return read
        return lambda name, default=None: aside[name] if name in aside else read(name, default)

    @classmethod
    def _attached(cls, plane: Any, lost: str) -> Optional["ShadowRigBase"]:
        """The rig of *plane*, or ``None``, warned with the reason and what is
        *lost* by it."""
        try:
            return cls.HOST.rig(plane)
        except ValueError as error:
            cls.logger.warning(f"{cls.HOST.name(plane)}: {error}, so {lost}.")
            return None

    @classmethod
    def _refused(cls, plane: Any, done: str) -> bool:
        """Whether another file holds *plane*, so that it is not *done* here
        (``rebuilt``), which a warning says."""
        locked = cls.HOST.locked(plane)
        if locked:
            how, where = locked
            cls.logger.warning(
                f"{cls.HOST.name(plane)}: it is {how}, so it is not {done} here; do that "
                f"in its {where}."
            )
        return bool(locked)

    @classmethod
    def _asked(cls, planes: Optional[Sequence[Any]], done: str) -> List[Any]:
        """The planes an action on *planes* takes: the scene's own among them
        (:meth:`ShadowRigBase.own_planes`), any other named in a warning when it
        was asked for."""
        if not planes:
            return cls.own_planes(planes)
        return [p for p in cls.HOST.planes(planes) if not cls._refused(p, done)]

    @classmethod
    def _note_once(
        cls, ctx: Optional[ExportContext], kind: str, plane: Any, text: str
    ) -> None:
        """Say *text* for *plane* and *kind*: in the report of each file the export
        *ctx* writes; else once a session, for an authoring publish runs on every
        change, in its report or as a warning."""
        key = (kind, cls.HOST.key(plane))
        said = key in cls._NOTED and (ctx is None or ctx.mode == ctx.AUTHORING)
        cls._NOTED.add(key)
        if not said:
            (ctx.note if ctx is not None else cls.logger.warning)(text)

    @classmethod
    def _leave_out(cls, ctx: ExportContext, plane: Any, cause: Any = None) -> None:
        """Leave *plane* out of the record the export *ctx* makes, with what the
        scene has stored of it (``ExportContext.withhold``), and say why, once
        (:meth:`_left_out_note`)."""
        note, spec = cls._left_out_note(plane, cause), SceneRecords.SHADOWS
        if ctx.mode == ctx.AUTHORING:
            cls._note_once(ctx, "left_out", plane, note)
        elif cls.HOST.name(plane) not in ctx.withheld_nodes.get(spec.key, ()):
            ctx.withhold(spec, note, nodes=[cls.HOST.name(plane)])

    @classmethod
    def _delivered(cls, planes: Sequence[Any], ctx: ExportContext) -> Dict[Hashable, Dict[str, Any]]:
        """The entry the scene has stored of each of *planes* that has no rig here, by
        its key: a delivery opened again, whose rig is in the scene it came from. Each
        says where its plane stands (:attr:`RecordSpec.PATH`)."""
        host, spec, at = cls.HOST, SceneRecords.SHADOWS, "name" + RecordSpec.PATH
        bare = [(plane, entry) for plane in planes if (entry := host.record(plane, ctx)).get("source") == ""]
        payload = ctx.record(spec, host.store()) if bare else None
        stored = {place: entry for entry in (payload or {}).get("planes", ()) for place in entry.get(at, ())}
        return {host.key(p): stored[place] for p, entry in bare for place in entry.get(at, ()) if place in stored}

    @classmethod
    def _as_delivered(cls, plane: Any, record: Dict[str, Any], entry: Dict[str, Any]) -> Dict[str, Any]:
        """The stored *entry* of a *plane* without its rig here, with what *record*
        still tells of it: the dials, and the images it reads, as far as they are
        found. Its stamps do not say what its source was, and hold every length and
        axis as the host that built it does."""
        reads, tiles, held = cls._reads(plane), ShadowAtlas.KINDS, entry.get("horizon")

        def found(kind: str) -> bool:
            tile = tiles[kind]
            return os.path.isfile(reads.get(tile.atlas) or reads.get(tile.texture) or "")

        out = {**entry, "source": "", "contact": ""}  # the store links them
        out.update((dial, record[dial]) for dial in ("intensity", "follow_source", "max_stretch", "falloff_power"))
        if record["height"] and entry.get("height"):  # a length a person tunes, told by the height
            fade = record["fade_height"] * entry["height"] / record["height"]
            if not math.isclose(fade, entry.get("fade_height", 0.0), rel_tol=1e-6):
                out["fade_height"] = round(fade, 9)
        if "silhouette" in record and found("projected"):
            out["silhouette"] = record["silhouette"]
        horizon = record.get("horizon")
        if horizon and found("horizon"):
            packing = map(tiles["horizon"].is_atlas, (horizon["texture"], (held or horizon)["texture"]))
            if not held or any(packing):  # all that changes a map without its rig
                out["horizon"] = {**(held or horizon), "texture": horizon["texture"], "rect": horizon["rect"]}
        return out

    def _recursive_flag(self) -> bool:
        """Whether the targets' descendants cast (yes, for a plane never stamped)."""
        plane = self.shadow_plane
        return plane is None or bool(self.HOST.read(plane, ShadowRecord.RECURSIVE, True))

    def _layout_moved(self) -> bool:
        """Has a target moved relative to the contact since the silhouette was
        drawn -- a member of a Combined rig carried on its own (a set moved
        whole carries its contact along: nothing moved)? False for a plane
        stamped before the layout was, and while the layout is unknowable
        (the host rig's ``_layout`` answers ``""``)."""
        stamped = self.HOST.read(self.shadow_plane, ShadowRecord.LAYOUT, "")
        current = self._layout() if stamped else ""
        return bool(current) and stamped != current

    # ------------------------------------------------------------------ images
    @staticmethod
    def _spelled(path: str) -> str:
        """*path* as the filesystem tells it from another."""
        return os.path.normcase(os.path.abspath(path))

    @classmethod
    def _written(cls) -> WriterRecord:
        """The images this scene wrote, as its records stand now."""
        return cls._HELD[0] if cls._HELD else WriterRecord(cls.HOST.store(), cls.WRITTEN, cls.DRAWN)

    @classmethod
    def _shown(cls, plane: Any) -> Optional[str]:
        """The path of the image the material of *plane* samples: the scene's own
        while a write has the material on a copy (``FileDependencies.stood_for``).
        Of a project folder renamed since its path was stored whole, that is the
        file of the name this scene wrote, where the folder is now."""
        held, key = cls._HELD[1] if cls._HELD else {}, cls.HOST.key(plane)
        if key in held:
            return held[key]
        path = FileDependencies.stood_for(cls.HOST.bound_map(plane))
        if not path:  # one being built is given its material next
            return path
        if not os.path.isfile(path):
            with contextlib.suppress(ValueError):  # no project: nowhere to look
                moved = f"{cls.HOST.texture_dir()}/{os.path.basename(path)}".replace("\\", "/")
                path = moved if cls._written().wrote(moved) else path
        held[key] = path
        return path

    @classmethod
    def _show(cls, plane: Any, image: Any) -> None:
        """Have the material of *plane* sample *image*
        (:meth:`ShadowRigHost.show_map`)."""
        cls.HOST.show_map(plane, image)
        if cls._HELD:
            cls._HELD[1].pop(cls.HOST.key(plane), None)

    @classmethod
    def _reads(cls, plane: Any) -> Dict[str, str]:
        """Every image *plane* reads, ``{the stamp that names it: its path}``: its
        own, and the atlases it is packed in, all in one folder.

        While packed, its material names the atlas; its own silhouette stays
        beside that under the stamped name, which is the one Recalculate rewrites
        and the record carries. An atlas is never it, so a plane that left one and
        still shows it (its own image was gone) is not drawn over it: it has none
        where no name is stamped."""
        read, shown = cls._stamps(plane), cls._shown(plane)
        silhouette, horizon = ShadowAtlas.KINDS["projected"], ShadowAtlas.KINDS["horizon"]
        packed = ShadowAtlas.sampled(read)
        named = {horizon.texture: read(horizon.texture, "")}
        named.update((ShadowAtlas.KINDS[kind].atlas, name) for kind, name in packed.items())
        reads = {}
        if "projected" in packed or silhouette.is_atlas(shown):
            named[silhouette.texture] = read(silhouette.texture, "")
        elif shown:
            reads[silhouette.texture] = shown
        with contextlib.suppress(ValueError):  # no project: nowhere to look
            folder = os.path.dirname(shown) if shown else cls.HOST.texture_dir()
            for stamp, name in named.items():
                if name:
                    reads[stamp] = os.path.join(folder, name).replace("\\", "/")
        return reads

    @classmethod
    def _plane_texture_path(cls, plane: Any) -> Optional[str]:
        """The path of the silhouette of *plane* itself, or ``None``
        (:meth:`_reads`)."""
        return cls._reads(plane).get(ShadowAtlas.KINDS["projected"].texture)

    @classmethod
    def _plane_horizon_path(cls, plane: Any) -> Optional[str]:
        """The path of the horizon map of *plane*, beside its silhouette, or
        ``None`` when none is baked."""
        return cls._reads(plane).get(ShadowAtlas.KINDS["horizon"].texture)

    @classmethod
    def _maps(cls, plane: Any) -> List[str]:
        """The images of *plane* itself: its silhouette and its horizon map."""
        reads = cls._reads(plane)
        return [reads[t.texture] for t in ShadowAtlas.KINDS.values() if t.texture in reads]

    @classmethod
    def _doomed_maps(cls, planes: Sequence[Any]) -> List[str]:
        """The images that may go when *planes* are deleted with them, asked
        before the planes go (:meth:`ShadowRigBase.delete_orphaned_textures`)."""
        return [path for plane in cls.own_planes(planes) for path in cls._maps(plane)]

    @classmethod
    def _atlases(cls, plane: Any) -> Dict[str, str]:
        """``{kind: path}`` of the atlases *plane* samples now."""
        reads = cls._reads(plane)
        return {k: reads[t.atlas] for k, t in ShadowAtlas.KINDS.items() if t.atlas in reads}

    @classmethod
    def _aside_maps(cls) -> List[str]:
        """The names of the maps baked for the record being made alone."""
        name = ShadowAtlas.KINDS["horizon"].texture
        return [stamps[name] for stamps in (cls._ASIDE or {}).values()]

    @classmethod
    def _save_map(cls, path: str, pixels: Any, name: str, planes: Iterable[Any] = ()) -> Any:
        """Write an image of a rig, record it as this scene's, and have *planes*,
        which read it, state what was drawn (:meth:`ShadowRigHost.save_png`)."""
        written = cls._written()
        with written.writing(path):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            image = cls.HOST.save_png(path, pixels, name, written.author)
        for plane in planes:
            cls._note_drawn(plane, [path])
        return image

    @classmethod
    def _hashes(cls, plane: Any) -> Dict[str, str]:
        """``{file name: digest}`` of the images of *plane* as they were drawn."""
        with contextlib.suppress(ValueError):  # not JSON
            held = json.loads(cls._stamps(plane)(ShadowRecord.IMAGE_HASHES, "") or "{}")
            return held if isinstance(held, dict) else {}
        return {}

    @classmethod
    def _note_drawn(
        cls, plane: Any, paths: Iterable[str], drawn: Callable[[str], bool] = lambda _path: True
    ) -> None:
        """Have *plane* state what the images at *paths*, which it reads, hold now,
        or that one is not what it should show (*drawn* answers no). A plane that
        stays as it is states it for the record being made alone (:attr:`_ASIDE`)."""
        paths, digest, file_name = list(paths), cls._written().digest, FileDependencies.file_name
        names = {file_name(p).lower() for p in (*cls._reads(plane).values(), *paths)}
        held = cls._hashes(plane)
        now = {name: value for name, value in held.items() if name in names}
        for path in paths:
            state = drawn(path) and digest(path)
            now[file_name(path).lower()] = state or cls._NOT_DRAWN
        if now == held:
            return
        stamp = {ShadowRecord.IMAGE_HASHES: json.dumps(now, sort_keys=True)}
        aside = (cls._ASIDE or {}).get(cls.HOST.key(plane))
        if aside is None:
            cls.HOST.stamp(plane, stamp)
        else:
            aside.update(stamp)

    @classmethod
    def _as_drawn(cls, plane: Any, path: str) -> bool:
        """Whether the image at *path*, which *plane* reads, holds what was drawn
        for it: as the plane states, else as the scene's record does
        (``WriterRecord.is_current``: yes for one it does not know)."""
        written = cls._written()
        held = cls._hashes(plane).get(FileDependencies.file_name(path).lower())
        return written.digest(path) == held if held else written.is_current(path)

    @classmethod
    def _shows_what_was_drawn(cls, plane: Any) -> bool:
        """:meth:`_as_drawn` of the silhouette of *plane*, and of the atlas it is
        packed in."""
        reads, tile = cls._reads(plane), ShadowAtlas.KINDS["projected"]
        return all(cls._as_drawn(plane, reads[n]) for n in (tile.texture, tile.atlas) if n in reads)

    @classmethod
    def _can_write(cls, lost: str) -> bool:
        """Whether the scene has a texture folder that takes a file; what is
        *lost* is said, with the reason, where it has not."""
        try:
            ShadowImages(cls).check()
        except (ValueError, OSError) as error:
            cls.logger.warning(f"{lost}: {error}")
            return False
        return True

    @classmethod
    def _free_path(cls, file_name: str, owners: Sequence[Any] = ()) -> str:
        """``ShadowImages.free_path``, as the scene stands now."""
        return ShadowImages(cls).free_path(file_name, owners)

    def _separate(self) -> None:
        """Give the plane of this rig a mesh and a material of its own, where it
        shares them, before what drives them is made."""
        ShadowImages(type(self)).separate([self.shadow_plane])

    def _reread_maps(self) -> None:
        """The images of the rig as its plane reads them now."""
        self.texture_path = self._plane_texture_path(self.shadow_plane)
        self.horizon_path = self._plane_horizon_path(self.shadow_plane)

    @classmethod
    def _save_detached(cls, source: str, suffix: str, pixels: Any) -> Tuple[str, Any]:
        """Write the image of the plain plane a Detach leaves of the one whose
        silhouette is *source*: ``<stem><suffix>.png`` in the scene's texture folder,
        never over a file. It is not recorded as a rig's: nothing here writes over
        it later.

        Returns:
            Its path, and what :meth:`ShadowRigHost.save_png` answered.
        """
        stem = os.path.splitext(os.path.basename(source))[0]
        path = cls._free_path(f"{stem}{suffix}.png")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        name = os.path.splitext(os.path.basename(path))[0]
        return path, cls.HOST.save_png(path, pixels, name)

    @classmethod
    def _map_width(cls, rig: "ShadowRigBase") -> int:
        """The width a redraw of *rig*'s silhouette keeps: its file's, the
        width the scene holds when the file is gone, else 512."""
        from pythontk.img_utils._img_utils import ImgUtils

        size = ImgUtils.get_image_size(rig.texture_path or "")
        if size:
            return size[0]
        plane = rig.shadow_plane
        return (not cls.plane_is_atlased(plane) and cls.HOST.shown_width(plane)) or 512

    @classmethod
    def _map_layout(cls, plane: Any) -> Dict[str, int]:
        """The ``size`` and ``spans`` the horizon map of *plane* was baked at,
        as ``bake_horizon`` takes them; ``{}`` when none is baked."""
        read = cls._stamps(plane)
        if not read(ShadowAtlas.KINDS["horizon"].texture, ""):
            return {}
        names = zip(("size", "spans"), ShadowRecord.HORIZON_LAYOUT)
        return {key: int(read(name, 0) or 0) for key, name in names}

    # ------------------------------------------------------------------- atlas
    @classmethod
    def _packed_in(cls, plane: Any, kind: str) -> bool:
        """Does *plane* sample the *kind* atlas now?"""
        return kind in ShadowAtlas.sampled(cls._stamps(plane))

    @classmethod
    def _atlased_planes(cls) -> List[Any]:
        """Every plane of the scene's own that samples an atlas, of either kind."""
        return [p for p in cls.own_planes() if ShadowAtlas.sampled(cls._stamps(p))]

    @classmethod
    def _sampled_atlases(cls) -> List[str]:
        """The atlases the scene's own planes sample now."""
        paths = (path for p in cls.own_planes() for path in cls._atlases(p).values())
        return list(dict.fromkeys(paths))

    @classmethod
    def _tile_path(cls, plane: Any, kind: str) -> Optional[str]:
        """The image *plane* packs in the *kind* atlas, or ``None``: every
        plane's silhouette, and the horizon map of a rig whose type draws it."""
        if kind == "projected":
            return cls._plane_texture_path(plane)
        return cls._plane_horizon_path(plane) if cls.plane_type(plane) == kind else None

    @classmethod
    def _place_tile(cls, plane: Any, rect: Sequence[float]) -> None:
        """Remap the UVs of *plane* into *rect*, out of the rect they were last
        put in, so a viewer that knows nothing of the atlas samples the tile."""
        held = ShadowAtlas.KINDS["projected"].rect_of(cls._stamps(plane))
        cls.HOST.remap_uvs(plane, lambda uv: ShadowAtlas.remap_uv(uv, held, rect))

    @classmethod
    def _clear_atlas_stamps(cls, plane: Any, kind: str) -> None:
        """Take *plane* out of the *kind* atlas: the whole image as its rect
        and, for the silhouette, its own UVs and image back, where it shows one."""
        shows = kind == "projected" and cls.HOST.bound_map(plane)
        own = cls._plane_texture_path(plane) if shows else None
        if kind == "projected":
            cls._place_tile(plane, ShadowAtlas.WHOLE)
        cls.HOST.stamp(plane, ShadowAtlas.KINDS[kind].cleared())
        if own:
            cls._show(plane, own)

    @classmethod
    def _save_atlas(cls, kind: str, pixels: Any, path: str) -> Any:
        """Write the *kind* atlas to *path* (:meth:`_save_map`); its planes state
        it once they are packed in it."""
        stem = os.path.splitext(cls.ATLAS_BASENAMES[kind])[0]
        return cls._save_map(path, pixels, stem)

    @classmethod
    def _repack_atlased(cls, previous: Iterable[str]) -> None:
        """Write the atlases again from the planes still packed, after a rig is
        deleted or unpacked, and drop those of *previous* (the atlases sampled
        before that, :meth:`_sampled_atlases`) that nothing samples any more. With
        none of its own there is nothing to write: planes on another's atlas stay
        on it."""
        atlased = cls._atlased_planes()
        if atlased and any(map(ShadowImages(cls).mine, previous)):
            cls._pack(atlased)
        ShadowImages(cls).remove(previous)

    # ------------------------------------------------------------------ export
    @classmethod
    def _left_out_note(cls, plane: Any, cause: Any = None) -> str:
        """What an export says of *plane*, left out of the record with no
        horizon map: why none was baked (*cause*, the bake's own error) and
        what to do."""
        failed = f": {cause}" if cause else ""
        locked = cls.HOST.locked(plane)
        if locked:
            how, where = locked
            why = (
                f"(it is {how}, and none could be baked here{failed}). Bake its map "
                f"in its {where}."
            )
        else:
            why = (
                f"(none could be baked{failed}). Rebuild the rig, or Detach it into a "
                "plain plane."
            )
        return (
            "Left out of the shadows record, with no horizon map: "
            f"{cls.HOST.name(plane)} {why}"
        )

    @classmethod
    def _name_as_shipped(cls, stated: Sequence[Tuple[Any, Optional[Dict[str, Any]]]]) -> None:
        """Have the record of each plane of a write name an image by the file name it
        ships under, no two files by one (``FileDependencies.claim_path``). What a
        material shows goes first, a plane's or any other: it ships in the material,
        called what it is there, which may be a staged copy's name. One that two of them
        call differing files (a host may stage no copy of an image another file holds)
        tells neither, so no record gives it. The write ships the file named here
        (``MaterialFamilies.ship_file``), whatever a folder holds under the name.

        Parameters:
            stated: Each plane with its record, ``None`` for one left out.
        """
        named: Dict[str, Tuple[str, ...]] = {}
        stated = sorted(stated, key=lambda each: cls._shown(each[0]) or "")  # every write alike
        worn = [(cls._shown(plane), cls.HOST.bound_map(plane)) for plane, _record in stated]
        worn += [(FileDependencies.stood_for(path), path) for path in cls.HOST.other_images()]
        for file, bound in sorted((file, bound) for file, bound in worn if file):
            name = FileDependencies.file_name(bound)
            if FileDependencies.claim_path(name, [file], named) != name:
                held = os.path.abspath(name).lower()
                named[held] = (file, *named[held])
        for plane, record in stated:
            if record is not None:
                cls._name_images(plane, record, named)

    @classmethod
    def _name_images(
        cls, plane: Any, record: Dict[str, Any], named: Dict[str, Tuple[str, ...]]
    ) -> None:
        """:meth:`_name_as_shipped` of one *plane*, *named* holding the names given so far."""
        reads, shown, placed = cls._reads(plane), cls._shown(plane), cls._written().located
        silhouette, tiles = record.get("silhouette", {}), ShadowAtlas.KINDS
        projected, horizon = tiles["projected"], tiles["horizon"]
        blocks = {projected.texture: silhouette, projected.atlas: silhouette.get("atlas")}
        if cls.HOST.key(plane) not in cls._ASIDE:  # that map is kept under its name
            blocks[horizon.atlas if horizon.atlas in reads else horizon.texture] = record.get("horizon")
        for stamp, block in blocks.items():
            path = reads.get(stamp)
            if not block or not path:
                continue
            in_material = shown and placed(path) == placed(shown)
            file = cls.HOST.bound_map(plane) if in_material else path
            wanted = FileDependencies.file_name(file)
            block["texture"] = name = FileDependencies.claim_path(wanted, [path], named)
            file = file if os.path.isfile(file) else path
            MaterialFamilies.ship_file(SceneRecords.SHADOWS.key, name, file)

    # ------------------------------------------------------------------ redraw
    @classmethod
    @_at_once
    def _stale_planes(cls, planes: Optional[Sequence[Any]] = None) -> List[Any]:
        """Those of *planes* (``None`` = every plane) whose silhouette is past
        the thresholds Follow Source redraws at."""
        limits = {
            "degrees": cls.AUTO_RECALCULATE_DEG,
            "distance": cls.AUTO_RECALCULATE_DISTANCE,
        }
        return [p for p in cls._planes(planes) if cls.silhouette_is_stale(p, **limits)]

    @classmethod
    def _auto_fire(cls) -> None:
        """Follow Source's queued redraw."""
        cls._auto_pending = False
        if cls._auto_on:
            cls.recalculate_stale()

    @classmethod
    def _reattach_preview(cls, plane: Any) -> None:
        """Bind the standing horizon preview of *plane* again once its map, or
        the plane itself, was built again. A refusal (no viewport here, or the
        map gone) is a warning: the rig's own operation already succeeded, and
        display state must not undo it."""
        try:
            cls.HOST.preview(plane)
        except ValueError as error:
            cls.logger.warning(
                f"{cls.HOST.name(plane)}: the horizon preview was not restored: {error}"
            )

    @classmethod
    @_at_once
    def _rebuild(
        cls,
        plane: Any,
        texture_res: Optional[int],
        recursive: Optional[bool],
        **options: Any,
    ) -> Optional["ShadowRigBase"]:
        """The host class's ``rebuild``: create the rig of *plane* again from its
        own stamps, under its own names, with *options* the host's ``create`` has
        of its own, then delete the one it replaces. ``None``, warned, when *plane*
        leads to no rig or to one another file holds, or its images cannot be
        written. A build that fails leaves the rig and its images as they were."""
        host = cls.HOST
        if cls._refused(plane, "rebuilt"):
            return None
        with host.in_unit(plane):
            rig = cls._attached(plane, "it is not rebuilt")
            if rig is None:
                return None
            images = ShadowImages(cls)
            try:
                images.check(plane)
            except (ValueError, OSError) as error:
                cls.logger.warning(f"{host.name(plane)}: it is not rebuilt: {error}")
                return None
            options.update(
                name_base=rig._name_base,
                texture_res=cls._map_width(rig) if texture_res is None else texture_res,
                source_name=rig.light,
                recursive=rig._recursive_flag() if recursive is None else recursive,
                ground_height=rig.ground_height,
                rig_type=rig.rig_type,
                **{f"horizon_{k}": v for k, v in cls._map_layout(plane).items()},
            )
            name, previewed = host.name(plane), host.previewed(plane)
            packed = bool(ShadowAtlas.sampled(cls._stamps(plane)))
            # The images only this plane reads are held aside: the new ones take
            # their places (ShadowImages.free_path), whatever the plane is called
            # by now.
            sole = [p for p in cls._maps(plane) if not images.read_elsewhere(p, [plane])]
            replaced, entries = list(filter(images.mine, sole)), images.written.entries
            own = {n: p for n, p in cls._reads(plane).items() if images.may_write(p, [plane])}
            old, put_back = host.set_aside(plane)
            key = host.key(old)
            try:
                with cls._replacing(key, own), FileUtils.held_aside(replaced):
                    rebuilt = host.create(rig.targets, **options)
            except Exception:
                put_back()
                images.written.restore(entries)
                if previewed:
                    cls._reattach_preview(plane)
                raise
            if host.name(rebuilt.shadow_plane) != name:
                rebuilt.shadow_plane = host.rename(rebuilt.shadow_plane, name)
            for tile in ShadowAtlas.KINDS.values() if packed else ():
                host.stamp(old, tile.cleared())  # the new one is packed in its place
            host.delete(old)
            images.written.forget(p for p in replaced if not os.path.isfile(p))
            images.note_left(sole)
            if packed:
                with cls._replacing(key, own):
                    cls.pack_atlas([rebuilt.shadow_plane])
            if previewed and rebuilt.rig_type == "horizon":
                cls._reattach_preview(rebuilt.shadow_plane)
            return rebuilt


class ShadowRigBase(_ShadowRigInternal):
    """The Shadow Rig, less its host's scene.

    A host library's ``ShadowRig`` (this and ``LoggingMixin``) binds
    :attr:`HOST` and adds what reads and builds the scene, its constructor
    included. The rules here use of it, on the rig
    :meth:`ShadowRigHost.rig` answers: ``shadow_plane``, ``targets``, ``light``,
    ``texture_path``, ``horizon_path``, ``ground_height``, ``rig_type`` and
    ``_name_base`` (what its nodes and images are named after);
    ``create_silhouette_texture``; ``_gather_world_meshes`` (the targets'
    ``(points, tris)``, with or without their descendants); ``_horizon_space``
    (the ``frame``, ``contact``, ``ground`` and ``up`` a map is baked in:
    ``ShadowHorizon.bake_in_frame``); ``_layout`` (where each target stands in
    the contact's frame: ``ShadowProjection.layout_key``); ``_refit_layout``
    (the contact and the cylinder on the set as it stands); and
    ``_source_bearing`` (``ShadowProjection.source_bearing``).
    """

    DEFAULT_SOURCE_NAME = ShadowRecord.SOURCE_NAME
    #: Rig types, in the order the panel lists them. ``projected`` draws one
    #: silhouette the scene re-places; ``horizon`` adds a height-field map
    #: (``ShadowHorizon``) the engine marches per frame, so the outline follows
    #: a runtime light (``docs/reference/formats/shadow_planes.md``).
    RIG_TYPES = ShadowRecord.RIG_TYPES
    #: The engine places the quad from the source at runtime while this stamp
    #: is on; off leaves the imported keys alone.
    FOLLOW_ATTR = ShadowRecord.FOLLOW
    #: Follow Source redraws a silhouette once its source has moved this far:
    #: degrees of bearing, or this fraction of its distance.
    AUTO_RECALCULATE_DEG = ShadowProjection.FOLLOW_DEG
    AUTO_RECALCULATE_DISTANCE = ShadowProjection.FOLLOW_DISTANCE
    #: The version of the ``shadows`` record the rig writes, stamped by its
    #: declaration.
    METADATA_VERSION = SceneRecords.SHADOWS.version
    #: Which scene file wrote each of the rig's images, by its path from the
    #: scene's project in lower case: what a scene draws over and deletes, and
    #: nothing else (``ShadowImages``). The scenes of a project share its texture
    #: folder, and a Save As copy, an import and a reference all read images
    #: another scene wrote. Another scene's record is dropped where the two meet:
    #: an image it names is not this one's. DRAWN is what each of them holds as it was
    #: written, by the same names: a file that holds anything else is another scene's by
    #: now, or this one was undone.
    WRITTEN, DRAWN = WriterRecord.specs("shadow", "Shadow Rig", "shadow image")
    #: What the scene's store keeps for the rig (``SceneStoreBase.OWNERS``).
    RECORDS = (WRITTEN, DRAWN)
    #: The atlas's file name per rig type, beside the silhouettes.
    ATLAS_BASENAMES = {kind: tile.file for kind, tile in ShadowAtlas.KINDS.items()}

    # ------------------------------------------------------------------ create
    @classmethod
    def create_for_sources(cls, targets: Any, sources: Any, **kwargs: Any) -> list:
        """One shadow rig per source: N lights cast N shadows.

        Each source gets its own plane, silhouette and record (the projection
        differs per source), named ``<target>_<source>_shadow`` for any source
        but the default ``shadow_source``, which keeps the plain
        ``<target>_shadow``.

        Parameters:
            targets: The object(s) that cast the shadow.
            sources: The sources, objects (lights included) or their names; a
                name nothing has is created.
            **kwargs: Passed on to ``create``.

        Returns:
            The rigs, in the order of *sources*.
        """
        sources = [s for s in IterUtils.make_iterable(sources) if str(s).strip()]
        kwargs.pop("source_name", None)
        return [
            cls.HOST.create(targets, source_name=source, **kwargs)
            for source in sources or [cls.DEFAULT_SOURCE_NAME]
        ]

    @classmethod
    def create_horizon_for_sources(
        cls, targets: Any, sources: Any, **kwargs: Any
    ) -> list:
        """:meth:`create_for_sources` for the ``horizon`` rig type."""
        kwargs["rig_type"] = "horizon"
        return cls.create_for_sources(targets, sources, **kwargs)

    @classmethod
    def create_per_object(cls, targets: Any, sources: Any, **kwargs: Any) -> list:
        """One rig per target per source: the panel's *Per object* planes.

        Each object gets its own contact, quad, tile and record (a table with
        props on it is a *Combined* rig instead); *kwargs* pass through to
        ``create``. Returns the rigs, targets first.
        """
        return [
            rig
            for target in IterUtils.make_iterable(targets)
            for rig in cls.create_for_sources([target], sources, **kwargs)
        ]

    # ------------------------------------------------------------------ planes
    @classmethod
    def own_planes(cls, planes: Optional[Sequence[Any]] = None) -> List[Any]:
        """The shadow planes the scene owns, every one or those among and under
        *planes*. One it references or links is its own file's to rebuild, pack
        and delete."""
        return [p for p in cls._planes(planes) if not cls.HOST.locked(p)]

    @classmethod
    def plane_type(cls, plane: Any) -> str:
        """The rig type stamped on *plane* (``projected`` for a rig built before
        the stamp existed): an authoring choice, which the record states as its
        silhouette's ``draw``."""
        return ShadowRecord.rig_type(cls._stamps(plane))

    @classmethod
    def plane_is_atlased(cls, plane: Any) -> bool:
        """True while the plane samples the shared silhouette atlas."""
        return cls._packed_in(plane, "projected")

    @classmethod
    def auto_recalculate_enabled(cls) -> bool:
        """Is Follow Source on?"""
        return bool(cls._auto_on)

    @classmethod
    @_at_once
    def delete_orphaned_textures(cls, paths: Optional[Sequence[str]]) -> List[str]:
        """Delete each of *paths* -- a shadow plane's own silhouette or horizon
        PNG -- that no shadow plane in the scene uses any more: what a discarded
        preview pass, or one a later pass renamed, leaves on disk. A path a
        plane, or anything else in the scene, still uses and a missing one are
        left, and so are one another scene wrote (or none is known to have) and a
        locked one, each named in a warning.

        Returns:
            The paths removed.
        """
        paths = [path for path in paths or () if path]
        if not paths:
            return []
        images = ShadowImages(cls)
        unread = [path for path in paths if not images.read_elsewhere(path)]
        images.note_left(unread)
        return images.remove(unread)

    # -------------------------------------------------------------- silhouette
    @classmethod
    def silhouette_is_stale(
        cls,
        plane: Any,
        *,
        degrees: Optional[float] = None,
        distance: Optional[float] = None,
    ) -> bool:
        """Has the source moved past *degrees* from where the plane's silhouette
        was drawn, or in or out by more than the fraction *distance*
        (``ShadowProjection.silhouette_stale``) -- or a member of a Combined rig
        on its own? So is one whose image, or the atlas it is packed in, is gone
        or no longer holds what was drawn for it (:meth:`_as_drawn`), and one older
        than the map baked beside it since its targets changed. False when
        unknowable: a missing source, a contact scaled to nothing, or a rig built
        before the stamps whose image holds what it did."""
        read = cls._stamps(plane)
        with cls.HOST.in_unit(plane):
            try:
                rig = cls.HOST.rig(plane)
            except ValueError:
                return False
            if not cls._shows_what_was_drawn(plane):
                return True
            bearing = [read(name) for name in ShadowRecord.BEARING]
            if None in bearing:
                return False
            return rig._layout_moved() or ShadowProjection.silhouette_stale(
                (bearing, float(read(ShadowRecord.DISTANCE, 0.0) or 0.0)),
                rig._source_bearing(),
                degrees=degrees,
                distance=distance,
            )

    @classmethod
    @_at_once
    def refresh_silhouette(
        cls,
        planes: Optional[Sequence[Any]] = None,
        size: Optional[int] = None,
        refit: Optional[bool] = None,
    ) -> List[Any]:
        """Draw shadow planes' silhouettes again from where their source stands
        now: over each plane's PNG where this scene wrote it and nothing else
        reads it, else into a new one of this scene's (``ShadowImages.take_in``).
        A plane another file holds is drawn like any other, unless nothing of it
        can be changed here, which is said once a session. One that cannot be
        drawn, or its image not written, is named in a warning and stays as it is.

        The Recalculate action: a source moved after the build (or created at
        the default position and placed later) leaves a silhouette drawn from a
        position that no longer holds. Works off the stamps, so it needs no
        Python instance. A plane's horizon map, which depends on the geometry
        and not the source, is baked again only when that changed.

        Parameters:
            planes: The planes; ``None`` for every one that carries the stamps.
            size: The PNG's width; ``None`` keeps each plane's own. A packed
                plane keeps its tile's whatever this says (warned).
            refit: Fit the canvas to the new projection and stamp it on the
                plane, which the scene then re-places. ``None``: yes for a live
                rig, no for a baked one, whose keys already place the plane, so
                the PNG is drawn into the canvas those keys describe.

        Returns:
            The planes whose silhouette was drawn.
        """
        host, images, due, drawn, tiles = cls.HOST, ShadowImages(cls), [], [], []
        refused: Dict[str, List[str]] = {}
        for plane in cls._planes(planes):
            if host.fixed(plane):
                how, where = host.locked(plane)
                note = (
                    f"{host.name(plane)}: it is {how} and cannot be changed here, so its "
                    f"silhouette stays as it is. Recalculate it in its {where}."
                )
                cls._note_once(None, "fixed", plane, note)
                continue
            with host.in_unit(plane):
                rig = cls._attached(plane, "its silhouette is not recalculated")
                if rig is None:
                    continue
                if not any(rig._source_bearing()[0]):
                    cls.logger.warning(
                        f"{host.name(plane)}: its target is scaled to nothing here, so its "
                        "silhouette stays as it is. Recalculate it where the target shows."
                    )
                    continue
                if not host.bound_map(plane):
                    cls.logger.warning(
                        f"{host.name(plane)}: {cls._UNSHOWN}, so none is drawn. {cls._UNSHOWN_FIX}"
                    )
                    continue
                packed = ShadowAtlas.KINDS["projected"].size_of(cls._stamps(plane))
                if packed and size and size != packed:
                    cls.logger.warning(
                        f"{host.name(plane)}: packed in the shadow atlas at {packed} "
                        f"px, so it is drawn at {packed} px, not {size}; to change its "
                        "size, unpack it, recalculate, and pack it again."
                    )
                try:
                    images.check(plane)
                except (ValueError, OSError) as error:
                    refused.setdefault(str(error), []).append(host.name(plane))
                    continue
                due.append((plane, rig, packed or size or cls._map_width(rig)))
        try:
            images.take_in([plane for plane, *_ in due])
        except OSError as error:
            refused.setdefault(str(error), []).extend(host.name(plane) for plane, *_ in due)
            due = []
        for plane, rig, width in due:
            try:
                with host.in_unit(plane):
                    rig._redraw(width, refit)
                    drawn.append(plane)
                    tiles.append((plane, "projected"))
                    if rig._rebake(images):
                        tiles.append((plane, "horizon"))
            except (OSError, RuntimeError, ValueError) as error:
                refused.setdefault(str(error), []).append(host.name(plane))
        for reason, names in refused.items():
            cls.logger.warning(f"Not recalculated: {StrUtils.listed(names)}: {reason}")
        images.write_tiles(tiles)
        for plane in filter(host.previewed, drawn):
            cls._reattach_preview(plane)
        if drawn:
            cls.refresh_export_metadata()
        return drawn

    def _redraw(self, width: int, refit: Optional[bool]) -> None:
        """Draw the silhouette of this rig over the image its plane reads, which
        may be by now (:meth:`refresh_silhouette`)."""
        plane = self.shadow_plane
        self._reread_maps()
        fit = self.HOST.is_live(plane) if refit is None else bool(refit)
        if fit and self._layout_moved():
            # A contact placed under a flat set keeps no height for the
            # frame the set stands up in again.
            if not ShadowProjection.is_flat(self._horizon_space()["frame"]):
                self._refit_layout()
        self.create_silhouette_texture(
            size=width, recursive=self._recursive_flag(), path=self.texture_path, refit=fit
        )
        if not self.plane_is_atlased(plane):
            self._show(plane, self.texture_path)

    def _rebake(self, images: ShadowImages) -> bool:
        """Bake the map this rig has again if it is not as its targets stand now;
        answers whether it was."""
        layout = self._map_layout(self.shadow_plane)
        baked, key = self._baked_map(**layout, only_if_changed=True) if layout else (None, "")
        if baked is not None:
            self._draw_horizon(images, baked, key)
        return baked is not None

    # ------------------------------------------------------------- horizon map
    def _baked_map(
        self,
        size: Optional[int] = None,
        spans: Optional[int] = None,
        only_if_changed: bool = False,
    ) -> Tuple[Optional[Any], str]:
        """The targets' horizon map as they stand now and its key; no map with
        *only_if_changed* where the one on disk is of that key, and as it was
        written, its atlas too."""
        from pythontk.geo_utils.shadow_horizon import ShadowHorizon

        meshes = self._gather_world_meshes(self._recursive_flag())
        if not meshes:
            raise ValueError("No mesh geometry found on the target(s).")
        plane, tile = self.shadow_plane, ShadowAtlas.KINDS["horizon"]
        atlas = self._reads(plane).get(tile.atlas) if self.horizon_path else None
        has_map = bool(self.horizon_path) and all(
            self._as_drawn(plane, path) for path in (self.horizon_path, atlas) if path
        )
        stamped = self.HOST.read(plane, ShadowRecord.HORIZON_KEY, "")
        return ShadowHorizon.bake_in_frame(
            meshes,
            **self._horizon_space(),
            size=size,
            spans=spans,
            unless=stamped if only_if_changed and has_map else "",
        )

    def horizon_output_path(self) -> str:
        """``<base>_horizon.png`` in the scene's texture folder, or its first free
        ``_<k>`` spelling: never another scene's map."""
        name = ShadowAtlas.KINDS["horizon"].file_name(self._name_base)
        return self._free_path(name, owners=[self.shadow_plane])

    def bake_horizon(
        self,
        size: Optional[int] = None,
        spans: Optional[int] = None,
        path: Optional[str] = None,
        *,
        only_if_changed: bool = False,
    ) -> str:
        """Bake the targets' height-field shadow map (``ShadowHorizon``) in the
        contact's frame and write it beside the silhouette as
        ``<base>_horizon.png``, over the plane's own map where it may be
        (``ShadowImages.take_in``); stamps the record's ``horizon`` block. Every rig
        type carries one (shadows v3): the engine marches the map per frame from
        the source, so the outline follows a runtime light; the rig's type only
        says whether a reader draws the silhouette instead (``projected``) or
        keeps it as the fallback (``horizon``).

        Parameters:
            size, spans: Footprint pixels per side and solid spans per column;
                ``ShadowHorizon``'s measured defaults when ``None``.
            path: Write here instead of beside the silhouette.
            only_if_changed: Skip the bake when its key
                (``ShadowHorizon.bake_key``: the targets in the contact's frame,
                the ground, the size and spans) matches the stamped one
                (Recalculate).

        Returns:
            The PNG path.

        Raises:
            ValueError: No geometry to bake, or no project to keep the map in.
            OSError: The map cannot be written; the plane keeps the one it has.
        """
        baked, key = self._baked_map(size, spans, only_if_changed)
        if baked is None:
            return self.horizon_path
        if path:
            return self._write_horizon(baked, key, path)
        return self._draw_horizon(ShadowImages(type(self)), baked, key)

    def _draw_horizon(self, images: ShadowImages, baked: Any, key: str) -> str:
        """Write the map *baked* where the plane of this rig may have it."""
        plane, tile = self.shadow_plane, ShadowAtlas.KINDS["horizon"]
        images.check(plane, ["horizon"])
        images.take_in([plane], ["horizon"])
        self._reread_maps()
        path = self.horizon_path or images.free_path(tile.file_name(self._name_base), [plane])
        self._write_horizon(baked, key, path)
        images.reread(plane)
        return path

    def _write_horizon(self, baked: Any, key: str, path: str) -> str:
        """Write the map *baked* to *path* and stamp the plane with it."""
        path, plane = str(path).replace("\\", "/"), self.shadow_plane
        self._save_map(path, baked.to_rgba(), f"{self._name_base}_horizon", [plane])
        self.horizon_path = path
        stamps = ShadowRecord.horizon_stamps(self._stamps(plane), path, baked, key)
        self.HOST.stamp(plane, stamps)
        self.logger.info(
            f"Baked horizon map: {path} ({baked.size} px footprint, {baked.spans} spans)"
        )
        return path

    @classmethod
    def _stays_as_is(cls, plane: Any, images: ShadowImages) -> bool:
        """Whether an export leaves *plane* as it is, and a map baked for it goes
        in the file alone (:meth:`_bake_aside`): another file holds the plane, or
        the map may not be written where the plane reads it, being another scene's
        or another plane's too, or in a folder that is not this scene's."""
        images.reread(plane)
        reads, tile = images.reads[cls.HOST.key(plane)], ShadowAtlas.KINDS["horizon"]
        maps = [n for n in (tile.texture, tile.atlas) if os.path.isfile(reads.get(n, ""))]
        silhouette = reads.get(ShadowAtlas.KINDS["projected"].texture, "")
        return bool(
            cls.HOST.locked(plane)
            or not images.at_home(silhouette)
            or not all(images.writable_for(plane, name) for name in maps)
        )

    def _bake_aside(self, images: ShadowImages, baked: Any, key: str) -> None:
        """Write the map *baked* for the record being made and leave the plane as
        it is: the record states the new map, whole, in a file kept for the write
        that ships it (``MaterialFamilies.keep_file``). It is in no project, so no
        scene reads it and no file of its name there is taken for it."""
        plane, tile, pixels = self.shadow_plane, ShadowAtlas.KINDS["horizon"], baked.to_rgba()
        path = MaterialFamilies.keep_file(
            SceneRecords.SHADOWS.key,
            images.name_aside(plane),
            repr(pixels.shape).encode() + pixels.tobytes(),
            lambda path: self.HOST.save_png(path, pixels, f"{self._name_base}_horizon"),
        )
        self.HOST.release_map(path)
        stamps = ShadowRecord.horizon_stamps(self._stamps(plane), path, baked, key)
        self._ASIDE[self.HOST.key(plane)] = {**stamps, **tile.cleared()}

    @classmethod
    @_at_once
    def bake_horizon_maps(
        cls,
        planes: Optional[Sequence[Any]] = None,
        *,
        missing_only: bool = False,
        ctx: Optional[ExportContext] = None,
    ) -> List[Any]:
        """Bake the horizon map of each of *planes* that has none -- and, unless
        *missing_only*, bake again one whose inputs changed since (the stamped
        ``ShadowHorizon.bake_key``) or whose file no longer holds it. The atlases
        they are packed in are written once, at the end. A plane whose targets
        changed since has a silhouette of what they were, which is out of date
        until a Recalculate (:meth:`silhouette_is_stale`).

        Every plane carries its map (shadows v3), so :meth:`export_record` runs
        this first, where a plane that is not this scene's to change stays as it
        is and the record alone states its new map (:meth:`_stays_as_is`); a bake
        is ~0.05 s. A plane whose map cannot be baked again (its targets gone)
        keeps the map it has, said once a session in the report of *ctx*; one
        with none is named in a warning outside an export (an export names it as
        left out).

        Parameters:
            planes: The planes; ``None`` for every one.
            missing_only: Bake only the planes with no map on disk (an
                authoring-time publish), skipping the geometry hash.
            ctx: The export whose report takes the notes; ``None`` warns.

        Returns:
            The planes whose map was written.
        """
        return cls._bake_maps(planes, missing_only, ctx)[0]

    @classmethod
    @_at_once
    def _bake_maps(
        cls, planes: Optional[Sequence[Any]], missing_only: bool, ctx: Optional[ExportContext]
    ) -> Tuple[List[Any], Set[Hashable]]:
        """:meth:`bake_horizon_maps`; answers also the keys of the planes that are
        left with no map a record could name."""
        host, images, baked, tiles, without = cls.HOST, ShadowImages(cls), [], [], set()
        for plane in cls._planes(planes):
            path = cls._plane_horizon_path(plane)
            has_map = bool(path) and os.path.exists(path)
            if missing_only and has_map:
                continue
            try:
                with host.in_unit(plane):
                    rig, layout = host.rig(plane), cls._map_layout(plane)
                    was = host.read(plane, ShadowRecord.HORIZON_KEY, "")
                    fresh, key = rig._baked_map(**layout, only_if_changed=True)
                    if fresh is None:
                        continue
                    if cls._ASIDE is not None and cls._stays_as_is(plane, images):
                        rig._bake_aside(images, fresh, key)
                    else:
                        rig._draw_horizon(images, fresh, key)
                        tiles.append((plane, "horizon"))
                    baked.append(plane)
                    silhouette = cls._plane_texture_path(plane)
                    if was and was != key and silhouette:
                        cls._note_drawn(plane, [silhouette], lambda _path: False)
            except (ValueError, RuntimeError, OSError) as error:
                name = host.name(plane)
                named = cls._atlases(plane).get("horizon") or path  # by the record
                if named and os.path.isfile(named):
                    note = (
                        f"{name}: its horizon map could not be re-baked ({error}); it "
                        "ships the map of its last bake, which may not match its "
                        "targets."
                    )
                    cls._note_once(ctx, "rebake", plane, note)
                elif ctx is None:
                    cls.logger.warning(f"{name}: no horizon map baked: {error}")
                else:
                    # Said here, with its cause: the record's own could only guess.
                    cls._leave_out(ctx, plane, error)
                    without.add(host.key(plane))
                continue
        if not missing_only:
            for plane in cls._planes(planes):  # an undo took back what they were packed as
                atlases = cls._atlases(plane).items()
                tiles += [
                    (plane, kind)
                    for kind, path in atlases
                    if images.mine(path) and not cls._as_drawn(plane, path)
                ]
        images.write_tiles(tiles)
        return baked, without

    # ------------------------------------------------------------------- atlas
    @classmethod
    @_at_once
    def pack_atlas(
        cls, planes: Optional[Sequence[Any]] = None, *, gutter: Optional[int] = None
    ) -> Dict[str, str]:
        """Pack the scene's shadow tiles into one atlas per kind -- every
        plane's silhouette into ``shadow_atlas_projected.png`` and every horizon
        rig's map into ``shadow_atlas_horizon.png`` -- in the scene's texture
        folder, over its own atlas where it has one.

        A packed plane keeps its own PNG (Recalculate rewrites its tile in
        place), has its UVs remapped into its rect and its material sample the
        atlas, and carries the rect in its record (``atlas`` / ``horizon.rect``),
        so an engine batches the planes that share a type. A plane already
        packed is packed again with *planes*: the atlas is one file, and a
        partial repack would move rects out from under the others. A plane of
        another file (:meth:`own_planes`) keeps the atlas that file packed. An
        image in another folder is copied beside the atlas first
        (``ShadowImages.take_in``), and a plane that shares its mesh or its
        material gets its own. A plane with no image to pack is named in a warning.

        Parameters:
            planes: The planes to pack (every one of the scene's own when
                ``None``).
            gutter: Texels inset on every side of a published rect
                (``ShadowAtlas.GUTTER`` when ``None``).

        Returns:
            ``{kind: atlas path}`` for the kinds that packed anything.
        """
        # None = every plane; an explicit empty sequence = none of them (the
        # repack paths pass exactly the planes that must stay packed).
        pool = cls._asked(planes, "packed") if planes or planes is None else []
        out = cls._pack(pool, gutter)
        if out or pool:
            cls.refresh_export_metadata()
        return out

    @classmethod
    def _pack(cls, pool: Sequence[Any], gutter: Optional[int] = None) -> Dict[str, str]:
        """:meth:`pack_atlas` of the scene's own planes in *pool*, the record not
        published. An atlas that cannot be written is named in a warning, and its
        planes stay as they were."""
        host, images = cls.HOST, ShadowImages(cls)
        by_key = {host.key(plane): plane for plane in [*pool, *cls._atlased_planes()]}
        # In the order of their names, so the same set packs the same way.
        order = sorted(by_key, key=lambda key: (host.name(by_key[key]), str(key)))
        planes, sampled, out = list(by_key.values()), cls._sampled_atlases(), {}
        try:
            images.check()
            images.take_in(planes, kinds=())
        except (ValueError, OSError) as error:
            if planes:
                cls.logger.warning(f"The shadow planes are not packed: {error}")
            return {}
        images.separate(planes)
        for kind, tile in ShadowAtlas.KINDS.items():
            paths, tiles, lost = {}, {}, []
            for key in order:
                plane = by_key[key]
                shown = host.bound_map(plane)
                path = cls._tile_path(plane, kind) if shown else None
                pixels = host.read_png(path) if path else None
                if pixels is not None:
                    paths[key], tiles[key] = path, pixels
                    continue
                lost.append(plane)
                if not shown and kind == "projected":
                    cls.logger.warning(
                        f"{host.name(plane)}: {cls._UNSHOWN}, so it is not in the atlas. "
                        f"{cls._UNSHOWN_FIX}"
                    )
                elif shown and kind in ("projected", cls.plane_type(plane)):
                    cls.logger.warning(
                        f"{host.name(plane)}: its {tile.label} PNG is missing or "
                        "unreadable, so it is not in the atlas. Recalculate "
                        "Silhouette rewrites it, then Pack Atlas re-joins it."
                    )
            if tiles:
                atlas_path = images.free_path(tile.file, [by_key[key] for key in order])
                pixels, rects, texels = tile.pack(tiles, gutter)
                try:
                    image = cls._save_atlas(kind, pixels, atlas_path)
                except (OSError, RuntimeError) as error:
                    cls.logger.warning(f"The {tile.label} atlas was not written: {error}")
                    continue
                out[kind] = atlas_path
            for plane in lost:
                if cls._packed_in(plane, kind):
                    # Its tile is gone (deleted or unreadable): leaving the
                    # stamps would aim its UVs at a rect the repack hands to a
                    # different plane, a shadow wearing someone else's shape.
                    cls._clear_atlas_stamps(plane, kind)
            for key, path in paths.items():
                plane = by_key[key]
                if kind == "projected":
                    cls._place_tile(plane, rects[key])
                    cls._show(plane, image)
                host.stamp(plane, tile.packed(path, atlas_path, rects[key], texels[key]))
                cls._note_drawn(plane, [atlas_path])
        ShadowImages(cls).remove(sampled)
        return out

    @classmethod
    @_at_once
    def unpack_atlas(cls, planes: Optional[Sequence[Any]] = None) -> List[Any]:
        """Undo :meth:`pack_atlas` for *planes* (every one of the scene's own
        when ``None``): whole UVs, the material back on the plane's own PNG, the
        rect stamps cleared. Returns the planes that were unpacked."""
        previous = cls._sampled_atlases()
        done = [
            plane
            for plane in cls._asked(planes, "unpacked")
            if ShadowAtlas.sampled(cls._stamps(plane))
        ]
        if done:
            ShadowImages(cls).separate(done)
        for plane in done:
            for kind in ShadowAtlas.sampled(cls._stamps(plane)):
                cls._clear_atlas_stamps(plane, kind)
        if done:
            # The survivors' atlas is written again without the leavers.
            cls._repack_atlased(previous)
            cls.refresh_export_metadata()
        return done

    # ------------------------------------------------------------------ export
    @classmethod
    @_at_once
    def export_record(cls, ctx: ExportContext) -> Optional[Any]:
        """The ``shadows`` record of this scene, or ``None`` when it has no
        shadow plane -- the ``SceneRecords.SHADOWS`` producer:

        ``{"version": 5, "planes": [...]}``, every length in meters, +Y up

        with one ``ShadowRecord.plane`` each (the declaration stamps the
        ``version``). It writes one kind of file: every plane carries its
        horizon map, so a plane with none has it baked here, and an export bakes
        again one whose targets' geometry changed (:meth:`bake_horizon_maps`): in
        the record alone where the plane, or the map it reads, is not this scene's
        to change (:meth:`_stays_as_is`). A plane that still has none (its targets
        gone) is left out, and one whose map could not be baked again ships the
        map it has: each said in the report of every file written. A plane of a
        delivery opened again, its rig in another scene, ships as the scene stored
        it (:meth:`_as_delivered`). An old rig
        may keep keys of its fade beside the record: they are the scene's, and
        ship as they are.

        A plane whose silhouette is out of date is warned of
        (:meth:`silhouette_is_stale`), one with no rig left whose image changed
        included. Recalculate fixes it; a silhouette is never
        drawn again here, since an export must not redraw the project's textures
        behind the user.

        Parameters:
            ctx: The export's decisions: its ``scope`` (a scoped export names
                the planes of its set alone: one it leaves out would ship its
                silhouette with nothing to bind it to), its ``mode`` and its
                unit; its report takes the notes.

        Returns:
            The record, or ``None`` when no plane is in it (the publisher then
            clears the channel).
        """
        host, authoring = cls.HOST, ctx.mode == ctx.AUTHORING
        if not authoring:  # a write starts afresh, and a publish writes no file
            MaterialFamilies.drop_kept(SceneRecords.SHADOWS.key)
        if ctx.scope is not None and not ctx.scope:
            return None  # a host reads no nodes as the whole scene
        planes = cls._planes(ctx.scope)
        if not planes:
            return None
        stated, stale = [], []
        cls._ASIDE = {}
        try:
            delivered = cls._delivered(planes, ctx)
            rigged = [plane for plane in planes if host.key(plane) not in delivered]
            _baked, without = cls._bake_maps(rigged, authoring, ctx) if rigged else ([], set())
            for plane in planes:
                record = host.record(plane, ctx)
                if host.key(plane) not in delivered and ("horizon" not in record or host.key(plane) in without):
                    cls._leave_out(ctx, plane)
                    stated.append((plane, None))
                    continue
                stated.append((plane, record))
                if cls.silhouette_is_stale(plane) or not cls._shows_what_was_drawn(plane):
                    stale.append(host.name(plane))
            if not authoring:
                cls._name_as_shipped(stated)
            records = [
                cls._as_delivered(plane, record, delivered[host.key(plane)]) if host.key(plane) in delivered else record
                for plane, record in stated
                if record is not None
            ]
        finally:
            cls._ASIDE = None
        if not records:
            return None
        if stale:
            cls.logger.warning(
                "Shadow silhouette out of date, its source or its targets moved or "
                f"reshaped or its image changed since: {', '.join(stale)}. Press "
                "Recalculate Silhouette (or ShadowRig.refresh_silhouette) before exporting."
            )
        return SceneRecords.SHADOWS.make({"planes": records})

    @classmethod
    @_at_once
    def refresh_export_metadata(cls, detached: Sequence[str] = ()) -> Optional[str]:
        """Publish the ``shadows`` record again from the scene's shadow planes:
        the authoring-time publish of :meth:`export_record` (an export runs the
        producer itself). Clears it when the scene has no shadow plane.

        Parameters:
            detached: The names of the planes that lost their rig and stay in the
                scene: the record says no more of them, nor of one it leaves out.

        Returns:
            The published JSON string, or ``None`` when cleared.
        """
        ctx = ExportContext(mode=ExportContext.AUTHORING)
        record = cls.export_record(ctx)
        for note in ctx.notes:  # an authoring publish's report is the log
            cls.logger.warning(note)
        stated = {entry["name"] for entry in record.payload["planes"]} if record else set()
        left_out = [name for name in map(cls.HOST.name, cls._planes(None)) if name not in stated]
        return cls.HOST.publish(SceneRecords.SHADOWS, record, [*detached, *left_out])

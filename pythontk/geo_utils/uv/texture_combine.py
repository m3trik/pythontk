# !/usr/bin/python
# coding=utf-8
"""Several materials into ONE, in place: a texture combine's steps and its record.

The selected meshes keep their geometry; what changes is their texture UV set,
repacked so every source material's islands share one 0-1 layout, and the
material they wear: one copy of the dominant source material, wired to maps
painted from every source into that layout.

**The picture remembers.** Which source each spot of a combine's pictures was painted
from, and where in that source, is what the scene records
(:class:`~pythontk.geo_utils.uv._combine_map.CombineMap`), and nothing on or about any
mesh. :meth:`TextureCombineBase.combine` paints that list,
:meth:`~TextureCombineBase.recombine` paints it again from revised maps,
:meth:`~TextureCombineBase.restore` reads it backward, and
:meth:`~TextureCombineBase.update` reads it backward in memory and combines again.
One law holds: a restore never changes what a face shows. What cannot go back under it
(a mesh unwrapped or packed again since) is left as it is and named.

A mesh belongs to a combine while it wears a material the combine made, told by the
number of the layout on that material, whatever the mesh or the material is called now.
A material without a number, home from another file, is told by the picture it reads.

:class:`TextureCombineBase` holds what is the same in every host. The scene is the
host's: the class reaches it through :attr:`~TextureCombineBase.HOST`, a
:class:`TextureCombineHost`. A host library's class binds its own and adds what only its
panel asks.

Why the combined layout goes INTO the texture UV set rather than beside it: an
exporter ships every UV set, and a second one is ``TEXCOORD_1``, the lightmap
channel. A lightmap is bound per object, not per material, so a combine never breaks
one; but a baker atlases by material, so the combined objects' lightmaps are
consolidated under the new name.
"""

import contextlib
import os
import shutil
import time
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    runtime_checkable,
)

import numpy as np

from pythontk.core_utils.logging_mixin import LoggingMixin
from pythontk.core_utils.naming_convention._naming_convention import NamingConvention
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.pending_files import PendingFiles
from pythontk.file_utils.temp_artifacts import TempArtifacts
from pythontk.geo_utils.uv._combine_map import CombineMap, Look
from pythontk.geo_utils.uv._combine_released import ReleasedMap
from pythontk.geo_utils.uv.combine import CombinePlan, UvCombine
from pythontk.iter_utils._iter_utils import IterUtils
from pythontk.math_utils._math_utils import MathUtils
from pythontk.str_utils._str_utils import StrUtils

#: ``(points, the point each face corner reads)``, -1 for none.
Layout = Tuple[Any, Any]
#: A mesh as the host read it, ``{name: value}`` (:meth:`TextureCombineHost.read_mesh`).
Read = Dict[str, Any]
#: What a material shows: the combine, the layout and which of its pictures.
Shown = Tuple[str, Optional[CombineMap], int]


@dataclass
class CombineInputs:
    """What :meth:`TextureCombineBase.gather` read: the scene side of a combine.

    ``transforms`` are the objects' names; ``shapes`` maps each unique mesh, by the
    first object that shows it, to its read (:meth:`TextureCombineHost.read_mesh`) with
    the ``transforms`` that show it, and in ``own`` what those that wear other materials
    than the first wear (``{transform: (materials, faces)}``);
    ``shells`` are the islands as
    :class:`pythontk.CombineShell` (key ``(mesh, island id)``), each with
    the faces it covers in ``shell_faces`` and its UV points in
    ``shell_points``; ``sources`` maps each source material to
    ``{"maps", "resolution"}`` and what else a transfer reads of it; ``clusters`` caches
    :meth:`pythontk.UvCombine.clusters` (UV-only, so a re-plan reuses it).

    Each read has itself as the scene shows it in ``now`` (another where it was read back
    from a combine, :meth:`TextureCombineBase.inputs_for`) and in ``pieces`` the islands a
    combine takes: ``{island: (layout, piece) it lay on, or None}``.
    """

    transforms: List[str] = field(default_factory=list)
    shapes: Dict[str, Read] = field(default_factory=dict)
    shells: List[Any] = field(default_factory=list)
    shell_faces: List[Any] = field(default_factory=list)
    shell_points: List[Any] = field(default_factory=list)
    sources: Dict[Optional[str], Dict[str, Any]] = field(default_factory=dict)
    clusters: Optional[List[List[int]]] = None


@runtime_checkable
class TextureCombineHost(Protocol):
    """What a texture combine asks of the host whose scene it edits.

    A *transform* is the name of an object that shows a mesh; several may show
    the same one. A *read* is what :meth:`read_mesh` gave for it. Every edit is
    made inside one :meth:`undo_chunk`.
    """

    #: The host's words in what is refused: ``uv_set`` (a mesh's UV channel),
    #: ``group`` (what nests meshes) and ``scene`` (the open document).
    WORDS: Mapping[str, str]

    # -- meshes
    def resolve_meshes(self, objects: Any) -> List[str]:
        """The transforms under *objects* (``None``: the selection), order
        kept, with EVERY other transform that shows a mesh found: they share
        the UVs a combine moves, so each must also receive its material."""

    def sharing(self, transform: str) -> List[str]:
        """Every transform that shows *transform*'s mesh, itself included, in an order
        that is the same whichever of them is asked for; ``[]`` where it is no object
        of the scene, or shows no mesh."""

    def keyed(self, key: str) -> List[List[str]]:
        """The transforms of each mesh a released combine recorded as *key*: one,
        several where an asset came in twice with its keys, or none."""

    def locked(self, transform: str) -> str:
        """Why *transform*'s mesh cannot be edited, a sentence; ``""`` when it
        can."""

    def read_mesh(self, transform: str, uv_set: Optional[str] = None) -> Read:
        """*transform*'s layout in *uv_set* (``None``, or one it does not have: the set
        its textures read), its islands, face materials and areas:

        ``uv_set``, that set's name; ``uvs``, its ``(points, 2)`` float64
        coordinates; ``uv_ids``, the point each face corner reads (``-1``:
        none); ``shell_ids``, each point's island; ``tri_corners`` ``(n, 3)`` /
        ``tri_face`` / ``tri_area``, each triangle's corners, face and world
        area; ``materials`` with ``face_material``, each face's index into them
        (``-1``: none). Raises ``ValueError`` for a mesh with no UVs."""

    def layout(self, transform: str, uv_set: str) -> Layout:
        """``(points, the point each face corner reads)`` of *uv_set*; the points may be
        the corners themselves."""

    def leaf_name(self, node: Any) -> str:
        """*node*'s own name, for a label: no path, no face component."""

    def naming_path(self, node: Any) -> str:
        """*node* as the ``|``-joined path a common name is read from
        (:meth:`pythontk.StrUtils.common_name`)."""

    # -- faces and materials
    def read_faces(self, components: Sequence[str]) -> Dict[str, List[int]]:
        """``{transform: face ids}`` that ``<transform>.f[a:b]`` strings name,
        those of no live mesh left out."""

    def differing(self, transforms: Sequence[str]) -> Dict[str, Look]:
        """``{transform: (materials, each face's index into them)}`` of those of
        *transforms*, which show one mesh, that may wear other materials than the
        first. Hundreds may show one dense mesh: only what differs is read face by
        face."""

    def numbered(self) -> Dict[str, str]:
        """``{material: the number of the layout it shows}``
        (:meth:`TextureTransfer.run`'s ``number``) of every one in the scene that says
        it."""

    def readers(self, paths: Iterable[str]) -> Dict[str, Sequence[str]]:
        """``{path: the materials that read the file}`` of those of *paths* one does."""

    def wearing(self, materials: Iterable[str]) -> Dict[str, List[str]]:
        """``{material: the transforms with a face in it}`` of those of *materials*
        something wears."""

    def away(self, materials: Iterable[str]) -> List[str]:
        """Those of *materials* that something no run reaches wears: a part of the scene
        not loaded now, a shape that is no mesh, a node's field."""

    def source_spec(self, material: str) -> Dict[str, Any]:
        """What a transfer reads of *material*, plain values: ``name``, ``maps`` and
        the rest of a source of :meth:`pythontk.UvTransfer.transfer_materials`."""

    def has_material(self, material: str) -> bool:
        """Whether *material* can be assigned: it is still there."""

    def same_material(self, source: Mapping[str, Any]) -> bool:
        """Whether the material of a recorded *source*'s name is that one still, whatever
        it reads now, and not another that took the name; ``True`` where the scene cannot
        say."""

    def placed(self, material: str) -> List[str]:
        """The maps *material* does not read at its UVs as they are: tiled, moved or
        turned by a node, or projected."""

    def unsaved(self, paths: Iterable[str]) -> List[str]:
        """Those of *paths* whose picture was painted on in the scene since it was saved."""

    def busy(self, path: str) -> bool:
        """Whether the file at *path* is not a run's to write over though every material
        that reads it is: a light reads it too, or the scene holds a copy of its own."""

    def kept(self, material: str) -> bool:
        """Whether a person marked *material* to be kept, worn or not: a lock, a fake user."""

    def rename_material(self, material: str, name: str) -> str:
        """Call *material* *name*, or what the scene makes of it; returns that."""

    def delete_material(self, material: str) -> None:
        """Take *material* out of the scene, and what only it had."""

    def assign_faces(
        self, transforms: Sequence[str], faces: Dict[str, Any], own: bool = False
    ) -> None:
        """Give each material of *faces* (``{material: sorted face ids}``) its faces, on
        *transforms*, which show one mesh and wear the same; an object that shows it in
        materials of its own keeps them. With *own* they are what *transforms* alone
        wear: no other object's look changes."""

    def keep(self, materials: Sequence[str]) -> List[str]:
        """Keep alive, for a restore to give back, those of *materials* nothing
        uses, where the scene would drop one. Returns the ones it had to keep,
        which :meth:`release` lets go."""

    def release(self, materials: Sequence[str]) -> None:
        """Let go the *materials* that :meth:`keep` kept alive."""

    def write_layout(self, transform: str, uv_set: str, layout: Layout) -> None:
        """Move the points of *uv_set* to *layout*'s, which its corners read already."""

    # -- the run
    def editing(self, objects: Any) -> ContextManager:
        """The state the scene's meshes are read and written in, *objects*
        brought up to date, and the person's own state put back after."""

    def undo_chunk(self, name: str) -> ContextManager:
        """One undo step called *name*; one opened inside another joins it."""

    def require_packer(self) -> None:
        """Make the packer :class:`pythontk.UvPack` drives importable. Raises
        ``RuntimeError`` where it cannot be."""

    def texture_transfer(self, level: int) -> Any:
        """A texture-transfer engine logging at *level*: ``shader_types()``,
        and ``run(jobs, **options)`` returning ``{label: {"material", "maps"}}``."""

    def load_records(self, released: bool = False) -> Any:
        """What :meth:`save_records` was given last, ``None`` for nothing.
        *released*: the record of the versions that kept each mesh's originals, which
        drop from it all they cannot read."""

    def save_records(self, data: Any, released: bool = False) -> None:
        """Keep *data*, plain values, in the scene (never exported)."""

    def written(self) -> Any:
        """The scene's record of the maps it wrote: ``wrote(path)`` and ``stamp(paths)``
        (:class:`~pythontk.core_utils.engines.scene_export.writer_record.WriterRecord`)."""

    # -- lightmaps
    def lightmap_records(self) -> Any:
        """The scene's committed lightmaps: ``lightmap_info(object)``,
        ``claims()``, ``strangers(...)``, ``superseding(objects)`` and
        ``commit(...)``; ``None`` where there are none to have."""

    def pending_files(self) -> PendingFiles:
        """The session's ledger of files written for the scene, its lightmaps
        moved home when the scene is saved."""

    def lightmap_uvs(self, transform: str, uv_set: Optional[str]) -> Any:
        """The ``(points, 2)`` coordinates of *transform*'s lightmap UV set
        (*uv_set*, else the one found); ``None`` when it has none."""

    def read_lightmap(self, path: str) -> Any:
        """The ``(height, width, channels)`` image at *path*, its first row at
        the top; ``None`` when it cannot be read."""

    def write_lightmap(
        self, staging: TempArtifacts, crop: Any, source: str
    ) -> Optional[str]:
        """Write *crop*, cut from the map *source* and like it top row first,
        to a file in *staging*: its path, or ``None`` on failure."""

    def pack_lightmaps(
        self,
        crops: Dict[str, str],
        regions: Dict[str, tuple],
        output_dir: str,
        resolution: int,
    ) -> Tuple[Dict[str, Tuple[str, List[float]]], Callable[..., Any]]:
        """Pack *crops* (``{object: path}``) into one atlas a material, each
        covering its *regions* part of its object's layout.

        Returns:
            ``(packed, commit)``: ``{object: (atlas path, scale and offset)}``,
            and what publishes them: ``commit({object: path},
            scale_offsets={object: scale and offset})``."""

class PureTextureCombineHost:
    """The :class:`TextureCombineHost` with no scene: it has no meshes, keeps
    no record, and nothing needs undoing. A host adapter subclasses it and
    answers from its scene."""

    WORDS: Mapping[str, str] = {
        "uv_set": "UV set",
        "group": "group",
        "scene": "scene",
    }

    def resolve_meshes(self, objects: Any) -> List[str]:
        return []

    def sharing(self, transform: str) -> List[str]:
        return []

    def keyed(self, key: str) -> List[List[str]]:
        return []

    def locked(self, transform: str) -> str:
        return ""

    def read_mesh(self, transform: str, uv_set: Optional[str] = None) -> Read:
        raise ValueError(f"No scene to read {transform} in.")

    def layout(self, transform: str, uv_set: str) -> Layout:
        return (), ()

    def leaf_name(self, node: Any) -> str:
        return str(node)

    def naming_path(self, node: Any) -> str:
        return str(node)

    def read_faces(self, components: Sequence[str]) -> Dict[str, List[int]]:
        return {}

    def differing(self, transforms: Sequence[str]) -> Dict[str, Look]:
        return {}

    def numbered(self) -> Dict[str, str]:
        return {}

    def readers(self, paths: Iterable[str]) -> Dict[str, Sequence[str]]:
        return {}

    def wearing(self, materials: Iterable[str]) -> Dict[str, List[str]]:
        return {}

    def away(self, materials: Iterable[str]) -> List[str]:
        return []

    def source_spec(self, material: str) -> Dict[str, Any]:
        return {"name": material, "maps": {}}

    def placed(self, material: str) -> List[str]:
        return []

    def unsaved(self, paths: Iterable[str]) -> List[str]:
        return []

    def busy(self, path: str) -> bool:
        return False

    def kept(self, material: str) -> bool:
        return False

    def has_material(self, material: str) -> bool:
        return False

    def same_material(self, source: Mapping[str, Any]) -> bool:
        return True

    def rename_material(self, material: str, name: str) -> str:
        return name

    def delete_material(self, material: str) -> None:
        pass

    def assign_faces(
        self, transforms: Sequence[str], faces: Dict[str, Any], own: bool = False
    ) -> None:
        pass

    def keep(self, materials: Sequence[str]) -> List[str]:
        return []

    def release(self, materials: Sequence[str]) -> None:
        pass

    def write_layout(self, transform: str, uv_set: str, layout: Layout) -> None:
        pass

    def editing(self, objects: Any) -> ContextManager:
        return nullcontext()

    def undo_chunk(self, name: str) -> ContextManager:
        return nullcontext()

    def require_packer(self) -> None:
        pass

    def texture_transfer(self, level: int) -> Any:
        return None

    def load_records(self, released: bool = False) -> Any:
        return None

    def save_records(self, data: Any, released: bool = False) -> None:
        pass

    def written(self) -> Any:
        return None

    def lightmap_records(self) -> Any:
        return None

    def pending_files(self) -> PendingFiles:
        return PendingFiles.session()

    def lightmap_uvs(self, transform: str, uv_set: Optional[str]) -> Any:
        return None

    def read_lightmap(self, path: str) -> Any:
        return None

    def write_lightmap(
        self, staging: TempArtifacts, crop: Any, source: str
    ) -> Optional[str]:
        return None

    def pack_lightmaps(
        self,
        crops: Dict[str, str],
        regions: Dict[str, tuple],
        output_dir: str,
        resolution: int,
    ) -> Tuple[Dict[str, Tuple[str, List[float]]], Callable[..., Any]]:
        return {}, lambda maps, scale_offsets: None

class _TextureCombineInternal(LoggingMixin):
    """The record's store, what the scene shows of it, and a lightmap's cell."""

    HOST: TextureCombineHost = PureTextureCombineHost()

    #: The record entry's schema. One of 1 is as released versions wrote it, and stays
    #: where they look for it.
    SCHEMA = 3
    #: Why a mesh is left that shows a picture, and not which layout of it.
    UNSURE = "shows {}, given for another layout than the set's (before an update, or by another file)"
    #: What is said of a combined material a restore cannot take from all that wears it.
    ELSEWHERE = "{} is also worn where no combine reaches (a surface, a curve, a node, a file not loaded)"

    # ------------------------------------------------------------- record
    @staticmethod
    def _path_key(path: str) -> str:
        """*path* as the filesystem compares it."""
        return os.path.normcase(os.path.abspath(path))

    @staticmethod
    def _schema(entry: Mapping[str, Any]) -> int:
        return int(entry.get("schema", 0))

    @classmethod
    def _entries(cls) -> Dict[str, Dict[str, Any]]:
        """Every combine the scene records, by name, one a later version wrote
        included. Two scenes' of one name were brought together: the scene's own
        keeps it (it is last), the other is numbered."""
        data = dict(cls.HOST.load_records(released=True) or {})
        found: Dict[str, Dict[str, Any]] = {}
        for entry in reversed(cls.HOST.load_records() or []):
            name = given = entry["name"]
            number = 1
            while name in data or name in found:
                number += 1
                name = f"{given} {number}"
            found[name] = entry
        return {**data, **dict(reversed(found.items()))}

    @classmethod
    def _load(cls) -> Dict[str, Dict[str, Any]]:
        """The scene's combines this version reads, by name."""
        return cls._readable(cls._entries())

    @classmethod
    def _readable(cls, data: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
        return {
            name: entry
            for name, entry in data.items()
            if isinstance(entry, dict) and cls._schema(entry) <= cls.SCHEMA
        }

    @classmethod
    def _put(cls, name: str, entry: Optional[Dict[str, Any]]) -> None:
        """Record *entry* as *name* (``None``: record it no more), every other
        entry left as it is, one a later version wrote included."""
        data = cls._entries()
        gone = data.pop(name, None) or {}
        if entry is not None:
            # A new id: a scene this one was brought into keeps the entry it has.
            data[name] = {key: value for key, value in entry.items() if key != "id"}
        data.update(cls._keep(cls._readable(data), gone.get("kept") or ()))
        old, new = {}, []
        for each, held in data.items():
            if isinstance(held, dict) and cls._schema(held) > 1:
                new.append({"id": uuid.uuid4().hex[:16], **held, "name": each})
            else:
                old[each] = held
        if old != (cls.HOST.load_records(released=True) or {}):
            cls.HOST.save_records(old, released=True)
        cls.HOST.save_records(new)

    @classmethod
    def _keep(
        cls, entries: Dict[str, Dict[str, Any]], held: Sequence[str]
    ) -> Dict[str, Dict[str, Any]]:
        """Keep alive every source *entries* give back and nothing wears, and let go
        those of *held*, or kept for any of them, that none needs any more. An
        entry's ``kept`` names what is kept alive for it; of one that several
        need, the first answers."""
        stands = cls._stands(revised=True)
        needs = {
            name: {stands(spec) for layout in layouts for spec in layout.sources} - {None}
            for name, layouts in cls._layouts(entries).items()
        }
        needed = set().union(*needs.values())
        held = {*held, *(m for e in entries.values() for m in e.get("kept") or ())}
        cls.HOST.release(sorted(held - needed))
        held = (held & needed) | set(cls.HOST.keep(sorted(needed)))
        kept: Dict[str, set] = {}
        for name, entry in entries.items():
            kept[name] = held & needs[name] & set(entry.get("kept") or ())
            held -= kept[name]
        out: Dict[str, Dict[str, Any]] = {}
        for name, entry in entries.items():
            kept[name] |= held & needs[name]
            held -= kept[name]
            out[name] = {key: value for key, value in entry.items() if key != "kept"}
            if kept[name]:
                out[name]["kept"] = sorted(kept[name])
        return out

    @classmethod
    def _layouts(
        cls, entries: Mapping[str, Mapping[str, Any]]
    ) -> Dict[str, List[CombineMap]]:
        """The layouts each of *entries* records: the one it was given last, then the
        older ones something still shows."""
        return {
            name: [
                ReleasedMap(cls.HOST, name, held) if ReleasedMap.reads(held) else CombineMap(held)
                for held in entry.get("layouts") or [entry]
            ]
            for name, entry in entries.items()
        }

    @classmethod
    def _named(cls, name: str, entries: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
        """The entry *name* of *entries*; raises ``ValueError`` when there is none."""
        if name not in entries:
            raise ValueError(f"no combine named {name!r} in this {cls.HOST.WORDS['scene']}")
        return entries[name]

    @classmethod
    def _stands(cls, revised: bool = False) -> Callable[[Mapping[str, Any]], Optional[str]]:
        """Which material of the scene a recorded source is: what reads the maps the
        pictures were painted from. The one of its name, else the one other that does
        (renamed, or brought in beside another of that name); ``None`` for neither, or
        with *revised*, where nothing reads them any more, the one of its name: it was
        given others since."""
        host, found = cls.HOST, {}

        def same(path: str, now: Any, stamp: Any) -> bool:
            """A project moved has its maps elsewhere: files of their names and sizes."""
            if not now or cls._path_key(path) == cls._path_key(now):
                return bool(now)
            held = CombineMap.stamp(now)
            alike = os.path.basename(path).lower() == os.path.basename(now).lower()
            return alike and bool(held and stamp) and held[1] == stamp[1]

        def reads(material: str, spec: Mapping[str, Any]) -> bool:
            if "stamps" not in spec:  # a released combine did not record what it reads
                return True
            now = host.source_spec(material)["maps"]
            return bool(now) == bool(spec["maps"]) and all(
                same(path, now.get(channel), spec["stamps"].get(path))
                for channel, path in spec["maps"].items()
            )

        def stands(spec: Mapping[str, Any]) -> Optional[str]:
            name, maps = spec["name"], spec["maps"]
            key = name, tuple(sorted(maps.items()))
            if key not in found:
                named = [name] if host.has_material(name) and reads(name, spec) else []
                others = () if named or not maps else host.readers(maps.values()).values()
                named += [m for m in sorted({m for on in others for m in on}) if reads(m, spec)]
                if revised and not named and host.has_material(name):
                    named = [name]
                found[key] = named[0] if len(named) == 1 else None
            return found[key]

        return stands

    # ------------------------------------------------------ what is shown now
    @classmethod
    def _shows(cls, layouts: Mapping[str, Sequence[CombineMap]]) -> Dict[str, Shown]:
        """What each material of the scene shows of *layouts*: by the number on it, else
        by the pictures it reads, where it reads nothing else (else it is a person's own).
        The layout is ``None`` where neither says which: a number that is none of theirs
        (of the combine still where something wears it: home from a save the scene is ahead
        of), or none and a picture that held another layout before."""
        numbers: Dict[str, Shown] = {}
        families: Dict[str, str] = {}
        painted: Dict[str, List[Shown]] = {}
        for name, held in layouts.items():
            for layout in held:
                families[CombineMap.family(layout.number)] = name
                for k, picture in enumerate(layout.pictures):
                    numbers[f"{layout.number}.{k}"] = (name, layout, k)
                    for path in set(map(cls._path_key, picture["maps"].values())):
                        painted.setdefault(path, []).append((name, layout, k))
        if not painted:
            return {}
        said = cls.HOST.numbered()
        shows = {m: numbers[number] for m, number in said.items() if number in numbers}
        strange = {m: families.get(CombineMap.family(n)) for m, n in said.items() if m not in shows}
        worn = cls.HOST.wearing([m for m, name in strange.items() if name])
        shows.update({m: (strange[m], None, 0) for m in worn})
        for path, materials in cls.HOST.readers(painted).items():
            (name, layout, k), *others = painted[path]
            if others or layout.pictures[k].get("over"):
                layout = None
            for material in materials:
                if material in said:  # one with another number says it is no layout of these
                    shows.setdefault(material, (name, None, k))
                elif all(
                    name in {shown[0] for shown in painted.get(cls._path_key(read), ())}
                    for read in cls.HOST.source_spec(material)["maps"].values()
                ):
                    shows.setdefault(material, (name, layout, k))
        return shows

    @classmethod
    def _meshes(cls, transforms: Iterable[str]) -> List[List[str]]:
        """Every object that shows each mesh *transforms* show."""
        found: List[List[str]] = []
        seen: Set[str] = set()
        for transform in transforms:
            if transform not in seen:
                found.append(cls.HOST.sharing(transform) or [transform])
                seen.update(found[-1])
        return found

    @classmethod
    def _worn(cls, shows: Mapping[str, Shown], name: str) -> Dict[str, List[str]]:
        """``{material: the objects with a face in it}`` of what shows the combine
        *name*."""
        return cls.HOST.wearing([m for m, shown in shows.items() if shown[0] == name])

    @classmethod
    def _own(cls, name: str, shows: Mapping[str, Shown]) -> Set[str]:
        """The combine *name*'s own materials among those that show it, a picture's each:
        the one it was given, or the only one there is (renamed since), unless an update
        took the place of its own (``""``). Any other is a person's copy."""
        own = set()
        for of, layout, k in {shown for shown in shows.values() if shown[0] == name}:
            showing = [m for m, shown in shows.items() if shown == (of, layout, k)]
            given = layout.pictures[k].get("material") if layout else None
            only = {*showing[:1]} - {*showing[1:]} if given != "" else set()
            own |= {given} & {*showing} or only
        return own

    @classmethod
    def _in_use(cls, shows: Mapping[str, Shown]) -> Dict[str, Shown]:
        """Those of *shows* that something wears, a mesh or what no run reaches."""
        worn = {*cls.HOST.wearing(shows), *cls.HOST.away(shows)}
        return {material: shown for material, shown in shows.items() if material in worn}

    @classmethod
    def _still(cls, name: str, entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """*entry* with those of its layouts that something shows yet, or a part of the
        scene not loaded may; ``None`` when there is none."""
        held = cls._layouts({name: entry})[name]
        shown = {m: at[1] for m, at in cls._in_use(cls._shows({name: held})).items()}
        if not shown:
            return None
        # One with a number shows none of these where it is none of theirs.
        unsure = {m for m, layout in shown.items() if layout is None} - cls.HOST.numbered().keys()
        kept = held if unsure else [each for each in held if each in shown.values()] or held[:1]
        return {**entry, "layouts": [each.record for each in kept]} if "layouts" in entry else entry

    @classmethod
    def _back(
        cls, name: str, shows: Mapping[str, Shown]
    ) -> Tuple[List[Read], List[str], Set[str]]:
        """The meshes that show the combine *name*, as they were before it
        (:meth:`CombineMap.back`), each with itself as it is in ``now``; a sentence for
        each reason something was left; and the combine's materials worn on after."""
        host = cls.HOST
        ours = {material for material, shown in shows.items() if shown[0] == name}
        sure = {m: shows[m][1:] for m in ours if shows[m][1] is not None}
        reads: List[Read] = []
        left: List[str] = []
        stay: Set[str] = set()
        worn, stands = cls._worn(shows, name), cls._stands()
        for sharing in cls._meshes(t for objects in worn.values() for t in objects):
            on = {material for material in worn if not set(sharing).isdisjoint(worn[material])}
            label, locked = cls.leaf_name(sharing[0]), host.locked(sharing[0])
            left += [f"{label} {cls.UNSURE.format(m)}" for m in sorted(on - sure.keys())]
            if locked or on.isdisjoint(sure):
                left += [locked] * bool(locked)
                stay |= on
                continue
            now = cls._read(sharing, next(sure[m][0].uv_set for m in sorted(on) if m in sure))
            shown: Dict[str, Any] = dict(sure)
            for material in {m for look in CombineMap.looks(now).values() for m in look[0]}:
                if material not in shows and not host.source_spec(material)["maps"]:
                    shown[material] = None
            then, why = CombineMap.back(now, shown, stands)
            left += [f"{label}: {count} of its faces {each}" for each, count in why.items()]
            stay |= ours & {m for look in CombineMap.looks(then).values() for m in look[0]}
            if then["pieces"]:
                reads.append({**then, "now": now})
        left += map(cls.ELSEWHERE.format, sorted(host.away(ours)))
        return reads, left, stay

    # ------------------------------------------------------- reading a mesh
    @classmethod
    def _read(cls, sharing: Sequence[str], uv_set: Optional[str] = None) -> Read:
        """The mesh the objects *sharing* show, and what those of them wear that wear
        other materials than the first."""
        read = cls.HOST.read_mesh(sharing[0], uv_set)
        read["transforms"] = list(sharing)
        first = cls._per_face((read["materials"], read["face_material"]))
        others = cls.HOST.differing(sharing) if len(sharing) > 1 else {}
        read["own"] = {
            transform: look
            for transform, look in others.items()
            if not np.array_equal(cls._per_face(look), first)
        }
        return read

    @staticmethod
    def _per_face(look: Look) -> np.ndarray:
        """The name of the material each face of a *look* wears, ``""`` for none."""
        named = np.array([*look[0], ""], dtype=object)
        return named[np.asarray(look[1], dtype=np.int64)]  # -1 reads the last

    @classmethod
    def _inputs(cls, reads: Iterable[Read]) -> CombineInputs:
        """The inputs of a combine of *reads*: of one read back, the islands that went
        back. An island whose faces all wear nothing has nothing to paint."""
        inputs = CombineInputs()
        for read in reads:
            key = read["transforms"][0]
            inputs.shapes[key] = read
            inputs.transforms += read["transforms"]
            tri, face, island = CombineMap.triangles(read)
            looks = CombineMap.looks(read).values()
            worn = np.any([np.asarray(faces)[face] >= 0 for _materials, faces in looks], axis=0)
            pieces = read.get("pieces", dict.fromkeys(island.tolist()))
            read.setdefault("now", dict(read))
            read["pieces"] = {i: pieces[i] for i in np.unique(island[worn]).tolist() if i in pieces}
            mapped = (np.asarray(read["uv_ids"])[read["tri_corners"]] >= 0).all(axis=1)
            islands = UvCombine.island_shells(
                key,
                read["uvs"],
                read["shell_ids"],
                tri,
                face,
                np.asarray(read["tri_area"])[mapped],
                read["materials"],
                read["face_material"],
            )
            for shell, faces, points in zip(*islands):
                if shell.key[1] in read["pieces"]:
                    inputs.shells.append(shell)
                    inputs.shell_faces.append(faces)
                    inputs.shell_points.append(points)
        for group in dict.fromkeys(shell.group for shell in inputs.shells):
            inputs.sources[group] = cls._source(group)
        return inputs

    @classmethod
    def _source(cls, material: Optional[str]) -> Dict[str, Any]:
        """What a transfer reads of a source material, with the ``resolution`` of its
        largest map and the ``stamps`` that tell a map revised since."""
        from pythontk.img_utils._img_utils import ImgUtils

        spec = cls.HOST.source_spec(material) if material else {"name": None, "maps": {}}
        # Forward slashes: the record keys files by path.
        maps = {c: str(path).replace("\\", "/") for c, path in spec["maps"].items() if path}
        sizes = [ImgUtils.get_image_size(path) for path in maps.values()]
        return {
            **spec,
            "maps": maps,
            "resolution": max((max(size) for size in sizes if size), default=0),
            "stamps": {path: CombineMap.stamp(path) for path in maps.values()},
        }

    @staticmethod
    def _taken(read: Read) -> np.ndarray:
        """The faces of the islands of *read* in its ``pieces``."""
        _tri, face, island = CombineMap.triangles(read)
        return np.unique(face[np.isin(island, list(read["pieces"]))])

    @classmethod
    def _painted_from(cls, inputs: CombineInputs) -> List[Dict[str, Any]]:
        """The source of each material a face *inputs* takes wears: an island is its
        dominant one's, and what else its faces wear is painted too."""
        worn: Set[str] = set()
        for read in inputs.shapes.values():
            faces = cls._taken(read)
            for look in CombineMap.looks(read).values():
                worn.update(cls._per_face(look)[faces])
        names = [*filter(None, inputs.sources), *sorted(worn - {""} - inputs.sources.keys())]
        return [inputs.sources.get(name) or cls._source(name) for name in names]

    @classmethod
    def _unread(cls, source: Mapping[str, Any], material: Optional[str]) -> str:
        """Which maps of *source*, which *material* is, do not hold what it shows, and why;
        blank for none."""
        maps = list(source["maps"].values())
        said = {
            "not on disk": [path for path in maps if not os.path.isfile(path)],
            "painted on and not saved": cls.HOST.unsaved(maps),
            "tiled or moved by a node": cls.HOST.placed(material) if material and maps else (),
        }
        names = {why: StrUtils.listed(sorted(map(os.path.basename, on))) for why, on in said.items()}
        return "; ".join(f"{on}, {why}" for why, on in names.items() if on)

    def _refuse_unsaved(self, layouts: Iterable[CombineMap]) -> None:
        """Raise ``ValueError`` where someone painted on a picture of *layouts*: a run paints
        them anew, and what is not saved is in no file to keep."""
        pictures = [path for each in layouts for p in each.pictures for path in p["maps"].values()]
        painted = sorted(map(os.path.basename, self.HOST.unsaved(pictures)))
        if painted:
            raise ValueError(f"{StrUtils.listed(painted)}: painted on and not saved -- save it first")

    @staticmethod
    def _face_ranges(transform: str, faces: Sequence[int]) -> List[str]:
        """*faces* as compact ``<transform>.f[a:b]`` strings, the spelling a
        ``"faces"`` row names its faces in."""
        ids = np.unique(np.asarray(faces, dtype=np.int64))
        if not len(ids):
            return []
        runs = np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1)
        return [f"{transform}.f[{run[0]}:{run[-1]}]" for run in runs]

    @classmethod
    def _refuse_unfit(cls, inputs: CombineInputs) -> None:
        """Raise ``ValueError`` where a run cannot write the UVs of *inputs*, before it
        changes any."""
        locked = [why for why in map(cls.HOST.locked, inputs.shapes) if why]
        if locked:
            raise ValueError(StrUtils.listed(locked, sep="; "))
        names = sorted({read["uv_set"] for read in inputs.shapes.values()})
        if len(names) > 1:
            raise ValueError(
                f"the meshes' texture {cls.HOST.WORDS['uv_set']}s are named differently "
                f"({', '.join(names)}) -- rename them to one name first"
            )
        sources = [(cls._unread(each, each["name"]), each["name"]) for each in cls._painted_from(inputs)]
        unread = [f"{name} reads {why}" for why, name in sources if why]
        if unread:
            raise ValueError(StrUtils.listed(unread, sep="; "))

    # --------------------------------------------------------------- write
    def _rows_on(
        self, inputs: CombineInputs, rows: Sequence[Mapping[str, Any]]
    ) -> List[List[int]]:
        """The islands of *inputs* each override row sizes. A mesh or some faces are
        found by the pieces of the combine a row was recorded with, by name otherwise."""
        host, found = self.HOST, []
        for row in rows:
            kind, targets = row.get("kind"), list(IterUtils.make_iterable(row.get("target")))
            faces: Dict[str, Any] = {}
            if kind == "mesh":
                faces = {each[0]: None for each in self._meshes(self.resolve_meshes(targets))}
            elif kind == "faces":
                for transform, picked in host.read_faces(targets).items():
                    faces.setdefault((host.sharing(transform) or [transform])[0], []).extend(picked)

            def on(i: int) -> bool:
                (key, island), read = inputs.shells[i].key, inputs.shapes[inputs.shells[i].key[0]]
                if kind == "material":
                    return inputs.shells[i].group in targets
                layout, piece = read["pieces"][island] or (None, -1)
                held = (row.get("pieces") or {}).get(layout.number) if layout else None
                if held is not None:
                    return piece in held
                return key in faces and (
                    faces[key] is None or bool(np.isin(inputs.shell_faces[i], faces[key]).any())
                )

            found.append([i for i in range(len(inputs.shells)) if on(i)])
        return found

    def _map(
        self, inputs: CombineInputs, layout: Any, settings: Mapping[str, Any]
    ) -> CombineMap:
        """The list a run paints: *inputs*, packed as *layout*."""
        pieces = {
            inputs.shells[i].key: piece
            for piece, members in enumerate(layout.plan.clusters)
            for i in members
        }
        uv_set = next(iter(inputs.shapes.values()))["uv_set"]
        return CombineMap.of(
            inputs.shapes,
            pieces,
            layout.transforms,
            self._painted_from(inputs),
            {**settings, "uv_set": uv_set},
        )

    @staticmethod
    def _options(settings: Mapping[str, Any]) -> Dict[str, Any]:
        """What a run of the texture transfer takes of a combine's *settings*."""
        return {
            "size": settings["map_size"],
            "supersample": settings["supersample"],
            "padding": settings["texture_padding"],
            "output_dir": settings["output_dir"] or None,
        }

    @staticmethod
    def _gutter(settings: Mapping[str, Any]) -> int:
        """The texels between two islands of a combine of *settings*."""
        size, padding = settings["map_size"], settings["padding"]
        return int(round(MathUtils.calculate_uv_padding(size))) if padding is None else padding

    @contextlib.contextmanager
    def _changing(self, reads: Iterable[Read]) -> Iterator[None]:
        """A block that changes the meshes of *reads*: each is as it was ``now`` again where
        the block fails."""
        try:
            yield
        except BaseException:
            try:
                self._dress([{**read["now"], "pieces": read["pieces"]} for read in reads])
            except Exception as error:  # noqa: BLE001 - best effort, reported
                self.logger.error(f"Could not put the meshes back: {error}")
            raise

    @contextlib.contextmanager
    def _recording(self, name: str, entry: Optional[Dict[str, Any]]) -> Iterator[None]:
        """A block that records *name* anew: where it fails the scene records *entry* of
        it again, as before (``None``: nothing)."""
        try:
            yield
        except BaseException:
            if self._load().get(name) != entry:
                self._put(name, entry)
            raise

    @contextlib.contextmanager
    def _replacing(
        self, made: Sequence[Mapping[str, Any]]
    ) -> Iterator[Tuple[Callable[[str], None], Mapping[str, str]]]:
        """``(aside, old)``: a run calls ``aside(material)`` of each it takes the place of,
        which is one of *old* from then on, for the caller to delete once the set is the
        new one. Where the block fails each has its name back, and the material of each
        picture *made* goes."""
        host, names = self.HOST, {}

        def aside(material: str) -> None:
            names[host.rename_material(material, f"{material}_replaced")] = material

        try:
            yield aside, names
        except BaseException:
            for new in {*(picture.get("material") for picture in made), *names.values()} - {None}:
                if host.has_material(new):
                    host.delete_material(new)
            for now, name in names.items():
                host.rename_material(now, name)
            raise

    @contextlib.contextmanager
    def _painting(
        self, ours: Iterable[str], needed: Iterable[str] = ()
    ) -> Iterator[Tuple[Callable[[str], bool], Dict[str, Any]]]:
        """``(may, held)``: whether a run may write over the file at a path, one this
        scene wrote, that is not *needed* and that nothing but the materials *ours* reads;
        and what it was let write over, given back where the block fails."""
        ours = set(ours)
        wrote = self.HOST.written().wrote
        needed = {self._path_key(path) for path in needed if path}
        held: Dict[str, Tuple[str, str]] = {}
        with TempArtifacts.scoped("texture_combine") as staging:

            def may(path: str) -> bool:
                key = self._path_key(path)
                if key in needed or not wrote(path):
                    return False
                readers = self.HOST.readers([path]).values()
                if self.HOST.busy(path) or not ours.issuperset(m for on in readers for m in on):
                    return False
                if key not in held:
                    copy = staging.path(extension=os.path.splitext(path)[1])
                    held[key] = path, shutil.copy2(path, copy)
                return True

            try:
                yield may, held
            except BaseException:
                for path, copy in held.values():
                    shutil.copy2(copy, path)
                # The run may have told the scene its own of them.
                self.HOST.written().stamp(path for path, _copy in held.values())
                raise

    def _make(
        self,
        name: str,
        inputs: CombineInputs,
        rows: Sequence[Mapping[str, Any]],
        settings: Dict[str, Any],
        entries: Mapping[str, Dict[str, Any]],
        freed: Iterable[str] = (),
        back: Sequence[Read] = (),
    ) -> Dict[str, Any]:
        """Pack *inputs*, paint them and give the meshes the result, recorded as *name*:
        what :meth:`TextureCombineBase.combine` returns of it. *freed* are the materials
        of *entries* the run may replace: nothing else shows them. *back* are the meshes
        that leave the set, as they were before it."""
        host = self.HOST
        self.apply_rows(inputs, rows)
        plan = self.plan(inputs, sizing=settings["sizing"], normalize=settings["normalize"])
        host.require_packer()
        size = settings["map_size"]
        layout = UvCombine.pack(
            inputs.shells,
            plan,
            map_size=size,
            padding=self._gutter(settings),
            margin=MathUtils.uv_tile_margin(size),
            rotate=settings["rotate"],
        )
        made = self._map(inputs, layout, settings)
        pictures = made.pictures
        layouts, stands = self._layouts(entries), self._stands()
        family = [CombineMap.family(each.number) for each in layouts.get(name) or () if each.number]
        made.data["number"] = ".".join([*family[:1], made.number])
        # What the scene's combines give back, or show, is no run's to replace.
        sources = [spec for held in layouts.values() for each in held for spec in each.sources]
        shows = self._shows(layouts)
        needed = {stands(spec) or spec["name"] for spec in sources} | shows.keys()
        # What a restored combine of the name left is, once nothing wears it.
        affixes = {"prefix": settings["assign_prefix"], "suffix": settings["assign_suffix"] or ""}
        last = StrUtils.apply_affix(name, **affixes)
        if last in host.numbered().keys() - needed and not self._in_use({last: None}):
            maps = host.source_spec(last)["maps"].values()
            if not host.kept(last) and not host.unsaved(maps):
                freed = {*freed, last}
        options = {
            **self._options(settings),
            "output_name": name,
            "assign": True,
            "assign_prefix": settings["assign_prefix"],
            "assign_suffix": settings["assign_suffix"],
            "assign_from": "source",
            # A copy a person made of a combined material is theirs, whatever layout it shows.
            "keep": sorted({*needed, *host.numbered()} - {None, *freed}),
        }
        # What only some hosts take is passed only when it is asked for.
        if settings["assign_shader_type"]:
            options["assign_shader_type"] = settings["assign_shader_type"]
        # The faces are given it with their layout, below.
        shown = {
            "owners": inputs.transforms,
            "uv_sets": {t: r["uv_set"] for r in inputs.shapes.values() for t in r["transforms"]},
        }
        jobs = {p["label"]: {**job, **shown} for p, job in zip(pictures, made.jobs())}
        paths = [path for spec in sources for path in spec["maps"].values()]
        reads = [*back, *inputs.shapes.values()]
        with self._recording(name, entries.get(name)), self._painting(freed, paths) as (
            may,
            over,
        ), self._changing(reads), self._replacing(pictures) as (aside, old):
            self._dress(back)
            engine = host.texture_transfer(self.logger.level)
            results = engine.run(jobs, writable=may, replace=aside, **options)
            for picture, result in zip(pictures, results.values()):
                picture.update(result)
                if not over.keys().isdisjoint(map(self._path_key, result["maps"].values())):
                    picture["over"] = True
            self._dress(self._packed(inputs, layout, made))
            host.written().stamp(p for each in pictures for p in each["maps"].values())
            piece_of = {i: piece for piece, on in enumerate(layout.plan.clusters) for i in on}
            entry = {
                "schema": self.SCHEMA,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "rows": [
                    {**row, "pieces": {made.number: sorted({piece_of[i] for i in on})}}
                    for row, on in zip(rows, self._rows_on(inputs, rows))
                ],
                "layouts": [made.record],
                "groups": {
                    str(group): {
                        "share": round(stats.share, 5),
                        "scale": round(stats.scale, 6),
                        "shells": stats.shells,
                        "stacks": stats.stacks,
                    }
                    for group, stats in layout.plan.groups.items()
                },
                "utilization": round(layout.utilization, 4),
            }
            for _name, each, k in filter(None, map(shows.get, freed)):
                if each:  # its own is gone: what shows it still is a person's
                    each.pictures[k]["material"] = ""
            entry["layouts"] += [each.record for each in layouts.get(name) or ()]
            self._put(name, self._still(name, entry))
        # The set is the new one, whole, wherever what follows is stopped.
        for material in old:
            host.delete_material(material)
        lightmaps = settings["lightmaps"]
        return {
            **self._made_of(name, pictures),
            "meshes": len(inputs.transforms),
            "groups": layout.plan.groups,
            "utilization": layout.utilization,
            "map_size": size,
            "lightmaps": self.consolidate_lightmaps(inputs.transforms, name) if lightmaps else {},
        }

    @classmethod
    def _packed(cls, inputs: CombineInputs, layout: Any, made: CombineMap) -> List[Read]:
        """The meshes of *inputs* packed as *layout*, their faces in the materials of
        the pictures of *made*; what the combine did not take as it is now."""
        shown_in = {
            made.sources[i]["name"]: picture["material"]
            for picture in made.pictures
            for i in picture["sources"]
        }
        uvs = {key: np.array(r["now"]["uvs"], dtype=np.float64) for key, r in inputs.shapes.items()}
        for shell, points, new in zip(inputs.shells, inputs.shell_points, layout.uvs):
            uvs[shell.key[0]][points] = new
        out = []
        for key, read in inputs.shapes.items():
            now = read["now"]
            moved = np.zeros(len(read["face_material"]), dtype=bool)
            moved[cls._taken(read)] = True
            looks, worn = CombineMap.looks(read), []
            for who, (names, faces) in CombineMap.looks(now).items():
                sources, of = looks[who]
                worn.append(
                    CombineMap.worn(
                        [*names, *(shown_in.get(source, "") for source in sources)],
                        np.where(moved & (of >= 0), of + len(names), faces),
                    )
                )
            (materials, faces), *own = worn
            out.append(
                {
                    **now,
                    "uvs": uvs[key],
                    "materials": materials,
                    "face_material": faces,
                    "own": dict(zip(now["own"], own)),
                    "pieces": read["pieces"],
                }
            )
        return out

    def _dress(self, reads: Sequence[Read]) -> None:
        """Give each mesh of *reads* its UVs and, on the faces of its ``pieces``, its
        materials: the one place a combine writes to a mesh."""
        self._lay(
            [(r["transforms"][0], r["uv_set"], (r["uvs"], r["uv_ids"])) for r in reads]
        )
        for read in reads:
            faces = self._taken(read)
            for who, look in CombineMap.looks(read).items():
                own = who in read["own"]
                worn = self._per_face(look)[faces]
                self.HOST.assign_faces(
                    [who] if own else [t for t in read["transforms"] if t not in read["own"]],
                    {
                        material: faces[worn == material]
                        for material in dict.fromkeys(worn.tolist())
                        if material and self.HOST.has_material(material)
                    },
                    own=own,
                )

    @classmethod
    def _lay(cls, layouts: Sequence[Tuple[str, str, Layout]]) -> None:
        """Write *layouts*, each ``(an object of the mesh, UV set, layout)``. A mesh
        may be drawn from another's (a copy whose input is connected): what is
        written to that runs on into it, so each is looked at after the last, and
        written again until all hold what they were given."""
        left = list(layouts)
        while left:
            for first, uv_set, layout in left:
                cls.HOST.write_layout(first, uv_set, layout)
            if len(layouts) < 2:
                return
            off = [each for each in layouts if not cls._holds(*each)]
            left = off if len(off) < len(left) else []

    @classmethod
    def _holds(cls, transform: str, uv_set: str, layout: Layout) -> bool:
        def corners(uvs: Any, ids: Any) -> np.ndarray:
            uvs = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
            return np.concatenate([uvs, np.zeros((1, 2))])[np.asarray(ids, dtype=np.int64)]

        now, given = corners(*cls.HOST.layout(transform, uv_set)), corners(*layout)
        return now.shape == given.shape and bool(np.allclose(now, given, atol=1e-5))

    @staticmethod
    def _made_of(name: str, pictures: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """What a run returns of the *pictures* it painted, the one with most faces
        first."""
        results = {picture["material"]: dict(picture["maps"]) for picture in pictures}
        material, maps = next(iter(results.items()))
        return {"name": name, "material": material, "maps": maps, "results": results}

    # ----------------------------------------------------------- lightmaps
    @staticmethod
    def _map_key(map_name: Any) -> str:
        """A lightmap's identity: its lower-case file name (how markers,
        claims and folder records key a map)."""
        return os.path.basename(str(map_name or "")).lower()

    def _rename_lightmap(
        self,
        baked: Dict[str, Dict[str, Any]],
        stem: str,
        result: Dict[str, Any],
        records: Any,
        claims: Dict[str, Any],
    ) -> Dict[str, Any]:
        """The one map *baked* read, and nothing else does, as
        ``<stem>_Lightmap``: a lossless copy, re-committed."""
        info = next(iter(baked.values()))
        ext = os.path.splitext(info["map"])[1] or ".exr"
        name = f"{stem}_Lightmap"
        result["map"] = f"{name}{ext}"
        if self._map_key(result["map"]) == self._map_key(info["map"]):
            result["how"] = "kept"
            return result
        path = info.get("path")
        if not path or not os.path.isfile(path):
            self.logger.warning(
                f"{info['map']} is not on disk; lightmaps left as they are."
            )
            return result
        # Named in the map's home folder; written to the session until the
        # scene is saved.
        pending = self.HOST.pending_files()
        folder = pending.home(os.path.dirname(path))
        target = os.path.join(folder, result["map"])
        mine = set(baked)
        taken = set(claims.get(self._map_key(target), ())) - mine
        # Nor another scene's file of that name, which no claim here names.
        strangers = records.strangers(folder, name, ext, claims)
        if os.path.exists(target) and (taken or strangers):
            target = FileUtils.unique_path(
                folder, name, ext, claims=claims, owners=mine, avoid=strangers
            )
            result["map"] = os.path.basename(target)
        # Copied and re-committed, never moved: another scene file (a Save As
        # copy, one that references this) may read the old name, which this
        # scene's markers cannot see. The re-bake guard sets it aside only when
        # THIS scene wrote it, inside its project, and nothing in the scene
        # reads it any more.
        target = pending.stage(target)
        shutil.copy2(path, target)
        with records.superseding(list(baked)):
            records.commit(
                {t: target for t in baked},
                scale_offsets={t: i.get("scaleOffset") for t, i in baked.items()},
                intensity=float(info.get("intensity", 1.0)),
                written=True,
            )
        result["how"] = "renamed"
        return result

    def _repack_lightmaps(
        self,
        baked: Dict[str, Dict[str, Any]],
        result: Dict[str, Any],
        records: Any,
    ) -> Dict[str, Any]:
        """Cut every object's cell out of its atlas and pack them into one."""
        from pythontk.img_utils._img_utils import ImgUtils

        located = [info["path"] for info in baked.values() if info.get("path")]
        if not located:
            self.logger.warning("No lightmap is on disk; lightmaps left as they are.")
            return result
        sizes = [ImgUtils.get_image_size(path) for path in located]
        resolution = max((max(s) for s in sizes if s), default=1024)
        # Into the session, home at the save.
        output_dir = self.HOST.pending_files().folder(os.path.dirname(located[0]))
        with TempArtifacts.scoped("texture_combine_lm") as staging:
            crops, regions = {}, {}
            for transform, info in baked.items():
                cut = self._lightmap_crop(info, transform, staging)
                if cut is None:
                    self.logger.warning(
                        f"{transform}: its lightmap could not be read; left as it is."
                    )
                    continue
                crops[transform], regions[transform] = cut
            if not crops:
                return result
            with records.superseding(list(crops)):
                packed, commit = self.HOST.pack_lightmaps(
                    crops, regions, output_dir, int(resolution)
                )
                commit(
                    {obj: path for obj, (path, _rect) in packed.items()},
                    scale_offsets={obj: rect for obj, (_path, rect) in packed.items()},
                )
        result["how"] = "repacked"
        result["map"] = sorted({os.path.basename(p) for p, _rect in packed.values()})
        return result

    @classmethod
    def _lightmap_crop(
        cls, info: Dict[str, Any], transform: str, staging: TempArtifacts
    ) -> Optional[Tuple[str, tuple]]:
        """*transform*'s cell cut out of its atlas, pixel-exact, as
        ``(path, region)``: the region in the object's own lightmap layout
        that the crop covers (what the baker reads a partial map in)."""
        path = info.get("path")
        if not path or not os.path.isfile(path):
            return None
        image = cls.HOST.read_lightmap(path)
        if image is None:
            return None
        # A lightmap set removed since the bake: no cell to cut.
        uvs = cls.HOST.lightmap_uvs(transform, info.get("uv_set"))
        if uvs is None or not len(uvs):
            return None
        sx, sy, ox, oy = [float(v) for v in info.get("scaleOffset") or (1, 1, 0, 0)]
        h, w = image.shape[:2]
        pad = 2.0  # texels of gutter kept around the island
        u0, v0 = np.min(uvs, axis=0) * (sx, sy) + (ox, oy)
        u1, v1 = np.max(uvs, axis=0) * (sx, sy) + (ox, oy)
        col0 = max(0, int(np.floor(u0 * w - pad)))
        col1 = min(w, int(np.ceil(u1 * w + pad)))
        row0 = max(0, int(np.floor((1.0 - v1) * h - pad)))  # row 0 is V = 1
        row1 = min(h, int(np.ceil((1.0 - v0) * h + pad)))
        if col1 <= col0 or row1 <= row0:
            return None
        crop = np.ascontiguousarray(image[row0:row1, col0:col1])
        out = cls.HOST.write_lightmap(staging, crop, path)
        if not out:
            return None
        # The crop's window back in the object's layout frame.
        return out, (
            (col0 / w - ox) / sx,
            ((1.0 - row1 / h) - oy) / sy,
            (col1 / w - ox) / sx,
            ((1.0 - row0 / h) - oy) / sy,
        )


class TextureCombineBase(_TextureCombineInternal):
    """Combine the selected meshes' materials into one atlas and one material.

    Every action is one undo step in the scene (the written maps stay on disk)
    and recorded, so it can be restored or re-combined later. A host library's
    ``TextureCombine`` binds :attr:`HOST` and adds the selection its panel sets
    and reads.
    """

    SIZING = UvCombine.SIZING
    NORMALIZE = UvCombine.NORMALIZE
    #: Override row kinds, most specific last (:meth:`apply_rows`).
    ROW_KINDS = ("material", "mesh", "faces")

    def __init__(self, log_level="INFO"):
        super().__init__()
        self.logger.setLevel(log_level)

    # ------------------------------------------------------------ queries
    @classmethod
    def names(cls) -> List[str]:
        """The combines this scene holds, oldest first."""
        data = cls._load()
        return sorted(data, key=lambda n: data[n].get("created", ""))

    @classmethod
    def entry(cls, name: str) -> Optional[Dict[str, Any]]:
        """A combine's record entry (its ``settings``, ``rows`` and ``sources`` among
        it), or ``None``."""
        entry = cls._load().get(name)
        return entry and {**(entry.get("layouts") or [{}])[0], **entry}

    @classmethod
    def members(cls, name: str) -> List[str]:
        """The live objects that show a combine, every one that shows their meshes."""
        layouts = cls._layouts(cls._load())
        worn = cls._worn(cls._shows(layouts), name).values() if name in layouts else ()
        return [t for sharing in cls._meshes(t for on in worn for t in on) for t in sharing]

    @classmethod
    def skipped(cls, name: str) -> List[str]:
        """Why each mesh of the combine *name*, or a part of it, that :meth:`restore` or
        :meth:`update` would leave as the scene is now, a sentence each: after a restore,
        those it left."""
        return cls._back(name, cls._shows(cls._layouts(cls._load())))[1]

    @classmethod
    def owner(cls, objects) -> Optional[str]:
        """The combine any of *objects* belongs to, or ``None``."""
        layouts = cls._layouts(cls._load())
        shows = cls._shows(layouts)
        meshes = set(cls.resolve_meshes(objects)) if shows else set()
        for name in layouts if shows else ():
            if any(not meshes.isdisjoint(on) for on in cls._worn(shows, name).values()):
                return name
        return None

    @classmethod
    def stale(cls, name: str) -> List[str]:
        """The source maps of *name* revised (or gone) since it was combined, and those
        a source was given in their place."""
        layouts = cls._layouts(cls._load()).get(name) or ()
        sources = [spec for layout in layouts for spec in layout.sources]
        stale, stands, reads = CombineMap.stale(sources), cls._stands(), cls._stands(revised=True)
        for spec in sources:
            if stands(spec) != reads(spec):
                now = cls._source(reads(spec))["maps"].values()
                stale |= {*now} - {*spec["maps"].values()} or {*spec["maps"].values()}
        return sorted(stale)

    @classmethod
    def resolve_meshes(cls, objects=None) -> List[str]:
        """The mesh objects under *objects* (``None``: the selection), order
        kept, with every other object that shows a mesh found: they share the
        UVs a combine moves, so each must also receive the material made for
        them."""
        return cls.HOST.resolve_meshes(objects)

    @classmethod
    def leaf_name(cls, node) -> str:
        """*node*'s own name, for a label: no path, no face component."""
        return cls.HOST.leaf_name(node)

    @classmethod
    def material_faces(cls, inputs: CombineInputs, material) -> List[str]:
        """The faces of *inputs*' meshes that wear *material*, as
        ``<object>.f[a:b]`` strings on every object that shows them: what a
        Sources table row covers."""
        faces: List[str] = []
        for read in inputs.shapes.values():
            if material in read["materials"]:
                index = read["materials"].index(material)
                ids = np.flatnonzero(np.asarray(read["face_material"]) == index)
                for transform in read["transforms"]:
                    faces += cls._face_ranges(transform, ids)
        return faces

    # ------------------------------------------------------- gather + plan
    def gather(self, objects=None) -> CombineInputs:
        """Read the islands, materials and maps of *objects* (default: selection).

        Raises:
            ValueError: No meshes, one with no UVs, or meshes whose texture UV sets are
                named differently (rename them to match: the made material reads one).
        """
        transforms = self.resolve_meshes(objects)
        if not transforms:
            raise ValueError(
                "no meshes to combine -- select the meshes (or their "
                f"{self.HOST.WORDS['group']})"
            )
        inputs = self._inputs(map(self._read, self._meshes(transforms)))
        inputs.transforms = transforms
        self._refuse_unfit(inputs)
        return inputs

    def inputs_for(self, name: str) -> CombineInputs:
        """A stored combine's inputs AS THEY WERE before it ran, read back from what its
        meshes show now: what a panel re-plans an update against, and what :meth:`update`
        combines."""
        entries = self._load()
        self._named(name, entries)
        reads, left, _stay = self._back(name, self._shows(self._layouts(entries)))
        if not reads:
            raise self._none(name, "planned again", left)
        return self._inputs(reads)

    @classmethod
    def _none(cls, name: str, done: str, left: Sequence[str]) -> ValueError:
        """The error that says why no mesh of *name* can be *done*."""
        why = StrUtils.listed(left, sep="; ") or "nothing shows it"
        return ValueError(f"{name}: none of its meshes can be {done}: {why}")

    def apply_rows(
        self, inputs: CombineInputs, rows: Sequence[Dict[str, Any]] = ()
    ) -> None:
        """Set every island's scale from the override *rows*, the most specific
        winning: a ``"faces"`` row (the islands those faces lie in) over a
        ``"mesh"`` row (every island of that mesh, any object that shows it
        named) over a ``"material"`` row (every island reading it).

        A row is ``{"kind": one of ROW_KINDS, "target": str | [str], "scale":
        float}``; faces are ``<object>.f[a:b]`` strings (:meth:`material_faces`). One of a
        recorded combine has the ``pieces`` it sized too, by which an update finds them
        whatever their mesh is called now.
        """
        for shell in inputs.shells:
            shell.scale = 1.0
        found = list(zip(rows, self._rows_on(inputs, rows)))
        for kind in self.ROW_KINDS:
            for row, on in found:
                for i in on if row.get("kind") == kind else ():
                    inputs.shells[i].scale = float(row.get("scale", 1.0) or 1.0)

    def plan(
        self,
        inputs: CombineInputs,
        *,
        sizing: str = "proportional",
        normalize: str = "resolution",
    ) -> CombinePlan:
        """Estimate the atlas for *inputs* (nothing packed); cheap after the
        first call, which caches the islands' clusters on *inputs*."""
        if inputs.clusters is None:
            inputs.clusters = UvCombine.clusters(inputs.shells)
        return UvCombine.plan(
            inputs.shells,
            sizing=sizing,
            normalize=normalize,
            resolutions={g: s["resolution"] for g, s in inputs.sources.items()},
            clusters=inputs.clusters,
        )

    def default_name(self, transforms: Sequence, fallback: str = "combined") -> str:
        """What a blank name stands for: the meshes' common name, else
        *fallback* (a transfer that names its maps after its source the same
        way has its own word)."""
        name = StrUtils.common_name(
            [self.HOST.naming_path(t) for t in transforms],
            strip=NamingConvention.all_affixes(),
        )
        return name or fallback

    # ------------------------------------------------------------- actions
    def combine(
        self,
        objects=None,
        *,
        name: Optional[str] = None,
        rows: Sequence[Dict[str, Any]] = (),
        sizing: str = "proportional",
        normalize: str = "resolution",
        map_size: int = 4096,
        padding: Optional[int] = None,
        rotate: bool = True,
        supersample: int = 2,
        texture_padding: int = -1,
        output_dir: Optional[str] = None,
        assign_prefix: str = "",
        assign_suffix: Optional[str] = None,
        assign_shader_type: Optional[str] = None,
        lightmaps: bool = True,
        inputs: Optional[CombineInputs] = None,
    ) -> Dict[str, Any]:
        """Combine *objects*' materials into one atlas and one material. A face with no
        UVs, or in no material, is left alone.

        Parameters:
            objects: Meshes or what groups them; ``None`` uses the selection.
            name: The combine's name: its record key, its maps'
                (``<name>_<Channel>.png``) and its material's core. Blank:
                :meth:`default_name`.
            rows: Scale overrides (:meth:`apply_rows`).
            sizing / normalize: See :class:`pythontk.UvCombine`.
            map_size: The atlas size.
            padding: Gutter between islands in texels; default
                ``ptk.MathUtils.calculate_uv_padding(map_size)``.
            rotate: Let the packer turn islands where that packs tighter.
            supersample / texture_padding / output_dir / assign_*: As the host's
                ``TextureTransfer.transfer`` (*texture_padding* is its
                ``padding``: the maps' gutter fill, ``-1`` fills every empty
                texel). An *assign_shader_type* is refused where its
                ``shader_types()`` lists none.
            lightmaps: Consolidate the combined objects' committed lightmaps
                (:meth:`consolidate_lightmaps`).
            inputs: A :meth:`gather` already made for *objects* (a panel that
                showed the plan passes it; its rows are re-applied).

        Returns:
            ``{"name", "material", "maps": {channel: path}, "results":
            {material: maps}, "meshes": n, "groups": {material: CombineGroup},
            "utilization", "map_size", "lightmaps"}``. *results* is every
            material made, *material* and *maps* the first, the only one unless faces
            that overlap wear different materials.

        Raises:
            ValueError: Nothing to combine, a name another combine holds, a mesh
                already in another combine (restore or forget that one first), or
                one that is locked. Nothing was changed.
            RuntimeError: The packer cannot be provided.
        """
        settings = self._settings(
            sizing=sizing,
            normalize=normalize,
            map_size=map_size,
            padding=padding,
            rotate=rotate,
            supersample=supersample,
            texture_padding=texture_padding,
            output_dir=output_dir,
            assign_prefix=assign_prefix,
            assign_suffix=assign_suffix,
            assign_shader_type=assign_shader_type,
            lightmaps=lightmaps,
        )
        with self.HOST.editing(objects):
            inputs = inputs or self.gather(objects)
            name = (name or "").strip() or self.default_name(inputs.transforms)
            if name in self._entries():
                raise ValueError(
                    f"a combine named {name!r} exists -- update, restore or forget "
                    "it, or pick another name"
                )
            entries = self._load()
            self._refuse(inputs, entries)
            with self.HOST.undo_chunk(f"Texture Combine: {name}"):
                return self._make(name, inputs, rows, settings, entries)

    def _settings(
        self,
        *,
        sizing: str,
        normalize: str,
        map_size: int,
        padding: Optional[int],
        rotate: bool,
        supersample: int,
        texture_padding: int,
        output_dir: Optional[str],
        assign_prefix: str,
        assign_suffix: Optional[str],
        lightmaps: bool,
        assign_shader_type: Optional[str] = None,  # one host's released records lack it
    ) -> Dict[str, Any]:
        """What :meth:`combine` is asked for, as it is recorded. Raises ``ValueError`` for
        a shader type the host has none of."""
        engine = self.HOST.texture_transfer(self.logger.level)
        if assign_shader_type and not engine.shader_types():
            raise ValueError(
                f"no shader type {assign_shader_type!r} to rebuild on: this host's "
                "materials have no types"
            )
        return {
            "sizing": sizing,
            "normalize": normalize,
            "map_size": int(map_size),
            # As asked: Auto (None) re-derives from the atlas size on an update, where
            # the resolved count would keep the old gutter.
            "padding": None if padding is None else int(padding),
            "rotate": bool(rotate),
            "supersample": int(supersample),
            "texture_padding": int(texture_padding),
            "output_dir": output_dir or "",
            "assign_prefix": assign_prefix or "",
            "assign_suffix": assign_suffix,
            "assign_shader_type": assign_shader_type,
            "lightmaps": bool(lightmaps),
        }

    def _refuse(self, inputs: CombineInputs, entries: Mapping[str, Dict[str, Any]]) -> None:
        """Raise ``ValueError`` where *inputs* cannot be combined: a mesh is in one of
        *entries* or cannot be edited, or no map is read."""
        layouts = self._layouts(entries)
        shows = self._shows(layouts)
        for other in layouts:
            worn = {t for on in self._worn(shows, other).values() for t in on}
            taken = sum(not worn.isdisjoint(r["transforms"]) for r in inputs.shapes.values())
            if taken:
                raise ValueError(
                    f"{taken} of these meshes are already in the combine "
                    f"{other!r} -- restore or forget it first"
                )
        if not any(source["maps"] for source in self._painted_from(inputs)):
            raise ValueError("no source material carries a texture map to combine")
        self._refuse_unfit(inputs)

    def recombine(self, name: str) -> Dict[str, Any]:
        """Paint *name*'s pictures again from its source maps as they are now: a
        revision. No mesh is asked or changed; the combined materials keep the layout
        they show, their maps are written over where this scene wrote them, and the
        source stamps refreshed. What cannot be painted (a source map gone from disk, a
        mesh a released version's record does not find) stays as the pictures show it.

        Returns:
            As :meth:`combine`, of the run: ``{"name", "material", "maps",
            "results", "meshes"}``, with ``"left"``, a sentence for each not painted.
        """
        host, entries = self.HOST, self._load()
        entry = self._named(name, entries)
        layouts = self._layouts({name: entry})
        with host.editing(None), host.undo_chunk(f"Re-combine: {name}"):
            every = self._shows(layouts)
            shows = self._in_use(every)
            painted: List[Dict[str, Any]] = []
            left: List[str] = []
            self._refuse_unsaved(layouts[name])
            with self._painting(every) as (may, _over):
                for layout in layouts[name]:
                    painted += self._repaint(layout, shows, may, left)
                if not painted:
                    raise self._none(name, "re-combined", ())
                host.written().stamp(p for each in painted for p in each["maps"].values())
            held = [layout.record for layout in layouts[name]]
            self._put(name, {**entry, "layouts": held} if "layouts" in entry else held[0])
            for why in left:
                self.logger.warning(f"{name}: {why}; its part of the picture is left as it was.")
        return {**self._made_of(name, painted), "meshes": len(self.members(name)), "left": left}

    def _repaint(
        self,
        layout: CombineMap,
        shows: Mapping[str, Shown],
        may: Callable[[str], bool],
        left: List[str],
    ) -> List[Dict[str, Any]]:
        """Paint again, over what they show, the pictures of *layout* that *shows* has a
        material for: those pictures, each with the ``material`` that shows it. *left* is
        told what it has no source for."""
        host, options = self.HOST, self._options(layout.settings)
        lost = layout.lost
        if lost:  # where they lie is not known: what is painted ends short of it
            left += [f"{mesh}: not found as it was combined" for mesh in lost]
            options["padding"] = self._gutter(layout.settings) // 2
        stands, reads = self._stands(), self._stands(revised=True)
        for i, spec in enumerate(layout.sources):
            name = reads(spec)
            now = self._source(name) if name else spec
            unread = self._unread(now, name)
            if unread:
                left.append(f"{spec['name']} reads {unread}")
                continue
            layout.sources[i] = now
            if name and stands(spec) != spec["name"] and host.has_material(spec["name"]):
                why = "reads other maps than it was combined from"
                if not host.same_material(spec):
                    why = "is another material, which took the name of the one combined"
                read = StrUtils.listed(sorted(map(os.path.basename, now["maps"].values()))) or "no map"
                read = read if name == spec["name"] else name
                self.logger.warning(f"{spec['name']} {why}: painted from {read}.")
        jobs, painted = {}, []
        for k, (picture, job) in enumerate(zip(layout.pictures, layout.jobs())):
            materials = [m for m, (_n, each, i) in shows.items() if each is layout and i == k]
            if not materials:
                continue
            materials.sort(key=lambda each: (each != picture.get("material"), each))
            job["paths"] = {
                channel: [path]
                for channel, path in picture["maps"].items()
                if (may(path) if os.path.isfile(path) else os.path.isdir(os.path.dirname(path)))
            }
            jobs[materials[0]] = {**job, "in_place": materials, "base": picture["maps"]}
            painted.append(picture)
        if jobs:
            results = host.texture_transfer(self.logger.level).run(
                jobs,
                assign=True,
                assign_from="in_place",
                writable=may,
                **options,
            )
            for picture, result in zip(painted, results.values()):
                picture["maps"] = {**picture["maps"], **result["maps"]}
        # Which is the set's own is the record's to say: a person's copy may be all there is.
        return [{**picture, "material": material} for picture, material in zip(painted, jobs)]

    def restore(self, name: str, forget: bool = True) -> List[str]:
        """Give the meshes that show *name* the UVs and materials they had, read off the
        pictures they show: no face shows anything else afterward.

        The combined material and maps are left in the scene and on disk, the
        consolidated lightmaps bound as they are (lighting does not depend on
        the material). What cannot go back whole (:meth:`skipped` says why: unwrapped
        or packed again since, joined to faces that wear another material, a source
        gone) is left as it is. With *forget* the entry goes once nothing shows it, in a
        part of the scene that is not loaded either; until then a later restore can.

        Returns:
            The objects restored.
        """
        entries = self._load()
        entry = self._named(name, entries)
        with self.HOST.editing(None), self.HOST.undo_chunk(f"Restore Combine: {name}"):
            reads, left, _stay = self._back(name, self._shows(self._layouts(entries)))
            for why in left:
                self.logger.warning(f"{name}: {why}; left as it is.")
            with self._changing(reads):
                self._dress(reads)
            if forget:
                self._put(name, self._still(name, entry))
        return [transform for read in reads for transform in read["transforms"]]

    def update(self, name: str, **changes) -> Dict[str, Any]:
        """Re-pack *name* with changed settings or rows, keeping its name.

        Reads the meshes back in memory (:meth:`inputs_for`) and combines them again with
        the recorded settings overlaid by *changes* (any :meth:`combine` keyword;
        *objects*: the meshes it is of from now on). A mesh, or a part of one, that does
        not read back, or a mesh that wears a copy a person made of the material, is left
        as it is, on the layout it shows, which stays recorded beside the new one. The maps are written over where nothing left shows them and
        this scene wrote them, beside them otherwise.
        One undo step: an undo returns the layout, the materials and the record
        the combine had, not the maps the update wrote over;
        :meth:`recombine` then writes them for that layout again. Raises
        ``ValueError``, nothing changed, when no mesh of it is left to combine.

        Returns:
            As :meth:`combine`, with ``"left"``, why each part left was, a sentence each.
        """
        host, entries = self.HOST, self._load()
        entry = self._named(name, entries)
        settings = {**self.entry(name)["settings"], **changes}
        rows = settings.pop("rows", entry.get("rows") or ())
        objects = settings.pop("objects", None)
        for told in ("uv_set", "inputs"):  # what the run reads itself
            settings.pop(told, None)
        settings = self._settings(**settings)
        with host.editing(objects), host.undo_chunk(f"Update Combine: {name}"):
            shows = self._shows(self._layouts(entries))
            found, left, stay = self._back(name, shows)
            wanted = set(self.resolve_meshes(objects)) if objects else None
            ours = self._own(name, shows)
            copies = self._worn(shows, name).keys() - ours
            reads: List[Read] = []
            aside: List[Read] = []
            for read in found:
                worn = {m for look in CombineMap.looks(read["now"]).values() for m in look[0]}
                if wanted is not None and wanted.isdisjoint(read["transforms"]):
                    aside.append(read)
                elif worn.isdisjoint(copies):
                    reads.append(read)
                else:  # its look is the person's
                    label, copied = self.leaf_name(read["transforms"][0]), sorted(worn & copies)
                    left.append(f"{label}: wears {StrUtils.listed(copied)}, a copy of its material")
                    stay |= worn & ours
            if wanted:
                more = wanted.difference(self.members(name))
                reads += map(self._read, self._meshes(sorted(more)))
            if not reads:
                raise self._none(name, "updated", left)
            inputs = self._inputs(reads)
            self._refuse(inputs, {n: e for n, e in entries.items() if n != name})
            self._refuse_unsaved(self._layouts({name: entry})[name])
            for why in left:
                self.logger.warning(f"{name}: {why}; left as it is.")
            freed = ours - stay - set(host.away(ours))
            made = self._make(name, inputs, rows, settings, entries, freed, aside)
        return {**made, "left": left}

    @classmethod
    def forget(cls, name: str) -> bool:
        """Drop *name*'s record entry, leaving the scene as it is: what it kept
        alive is let go, unless another combine needs it."""
        if name not in cls._load():
            return False
        with cls.HOST.editing(None), cls.HOST.undo_chunk(f"Forget Combine: {name}"):
            cls._put(name, None)
        return True

    # ----------------------------------------------------------- lightmaps
    def consolidate_lightmaps(
        self, transforms: Sequence[str], name: str
    ) -> Dict[str, Any]:
        """Bring the combined objects' committed lightmaps under the new material.

        A lightmap is bound per object (map + atlas rect), so a combine never
        breaks one; but the baker atlases BY MATERIAL, and the combined objects
        now share one. So:

        * the objects own their one atlas outright: it becomes
          ``<name>_Lightmap`` (a lossless copy, re-committed);
        * they read several atlases, or share one with other objects: their
          cells are cut out pixel-exact and re-packed into one
          ``<name>_Lightmap`` atlas, the maps nobody reads any more set aside.

        Either way the old map is set aside only by the re-bake guard (the
        records' ``superseding``): written by THIS scene, inside its project,
        and read by nothing here, never a file another scene may still read.

        Objects with no lightmap are listed: the next bake gives them one, in
        this same atlas (it groups by the combined material).

        Returns:
            ``{"how": None | "kept" | "renamed" | "repacked", "map", "objects",
            "unbaked"}``.
        """
        records = self.HOST.lightmap_records()
        transforms = [str(t) for t in transforms]
        infos = {t: records.lightmap_info(t) for t in transforms if records}
        baked = {t: info for t, info in infos.items() if info}
        result: Dict[str, Any] = {
            "how": None,
            "map": None,
            "objects": sorted(baked),
            "unbaked": [t for t in transforms if t not in baked],
        }
        if not baked:
            return result
        maps = {self._map_key(info["map"]) for info in baked.values()}
        claims = records.claims()
        if len(maps) == 1 and set(claims.get(next(iter(maps)), ())) <= set(baked):
            stem = StrUtils.sanitize(name, preserve_case=True)
            return self._rename_lightmap(baked, stem, result, records, claims)
        return self._repack_lightmaps(baked, result, records)

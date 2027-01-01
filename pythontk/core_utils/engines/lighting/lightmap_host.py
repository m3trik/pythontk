# !/usr/bin/python
# coding=utf-8
"""What the Lightmap Baker and its records ask of the scene they are kept in.

:class:`LightmapHost` is the seam between
:class:`~pythontk.core_utils.engines.lighting.lightmap_records.LightmapRecordsBase`,
:class:`~pythontk.core_utils.engines.lighting.lightmap_baker.LightmapBakerBase`
and a host's scene, :class:`PureLightmapHost` its answers with no scene behind it.
"""

import contextlib
import os
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    Hashable,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Type,
    runtime_checkable,
)

from pythontk.core_utils.engines.scene_export.scene_store import (
    SceneStoreBase,
    _NoRecords,
)
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.file_dependencies import FileDependencies

__all__ = ["LightmapHost", "PureLightmapHost"]


@runtime_checkable
class LightmapHost(Protocol):
    """What the lightmap records, and the baker, ask of the host whose scene it is.

    A *node* is whatever the host holds an object by: the rules hand it back and
    never look inside. Its *name* is what the records call it, and tells it from
    every other. An *object* is what a caller hands in: a node, its name, or
    whatever else the host finds a node by.
    """

    #: The lightmap UV set's name where an object has none yet.
    UV_SET: str

    # ------------------------------------------------------------------ scene
    def store(self) -> Type[SceneStoreBase]:
        """The scene's records."""

    def publish(self, spec: Any, record: Any, taken_back: Optional[Sequence[str]] = ()) -> Optional[str]:
        """Commit *record* (``None`` states nothing) as the scene's *spec* and answer
        the JSON it now holds. What it held of a node still there stands, unless
        *taken_back* names that node (``None``: every node)."""

    def undo_step(self, label: str, own: bool = True) -> ContextManager[Any]:
        """A block that is one undo step, called *label*. With *own* off its edits
        stay in the undo of whoever runs it: a step only where the host undoes a
        script's edits one by one."""

    def at_rest(self) -> ContextManager[Any]:
        """A block that reads and renders the scene as it rests, whatever frame it
        stands at."""

    def framed_probe(
        self, probe: Mapping[str, Any], unit: Optional[Callable[[Callable[[], float]], float]] = None
    ) -> Tuple[Dict[str, Any], float]:
        """*probe* (:meth:`LightmapRecordsBase.probe`) with +Y up, and the meters in
        one of its units: in the file a writer makes, by its *unit*
        (``ExportContext.unit``), else in the scene (``unit_scale``, where it says)."""

    # ------------------------------------------------------------------ nodes
    def node(self, obj: Any) -> Optional[Any]:
        """The node of *obj*, or ``None`` when it is gone."""

    def name(self, node: Any) -> str:
        """What the records call *node*. Asked for every node of every read, so it
        looks nothing up."""

    def names(self) -> List[str]:
        """What they would call each object of the scene."""

    def selected(self) -> List[Any]:
        """The objects a person has selected."""

    def meshes_under(self, objects: Optional[Iterable[Any]] = None) -> List[str]:
        """The names of the meshes a bake of *objects* (``None``: the selection) could
        render, each once and in their order: a set stands for its members, and what is
        no mesh for the meshes under it."""

    def hierarchy(self, node: Any) -> List[str]:
        """The names a written file gives *node* and what it sits under, from the
        root down, its own last."""

    def beneath(self, items: Iterable[Any], objects: Iterable[Any]) -> List[Any]:
        """Those of *items*, nodes or names, that are one of *objects* or sit under
        one. An object given by its name is every one that has it."""

    def referenced(self, items: Iterable[Any]) -> Dict[Any, bool]:
        """Those of *items*, nodes or names, that come from another scene file, each
        with whether its marker can be written here."""

    # ---------------------------------------------------------------- markers
    def markers(self, objects: Optional[Iterable[Any]] = None) -> List[Tuple[Any, str]]:
        """``[(node, marker text)]`` of the nodes that carry a marker, by name:
        every one, or those of *objects* and of what sits under them (:meth:`beneath`)."""

    def marker(self, obj: Any) -> Optional[Tuple[Any, str]]:
        """What holds the marker of *obj* and its text, ``None`` where it carries
        none. The holder is its node, or the part of it an older release wrote on."""

    def write_marker(self, holder: Any, text: str) -> None:
        """Make *text* the marker *holder* holds, a node or what :meth:`marker` says
        holds a node's. Written on a node it is that node's only one. ``RuntimeError``
        when it cannot."""

    def unmark(self, node: Any) -> List[str]:
        """Take the marker of *node* away, wherever it is, and answer the names of
        what it was taken from; one that will not go is said and stays."""

    # ------------------------------------------------------------- UVs, light
    def uv_sets(self, node: Any) -> Optional[List[str]]:
        """The UV sets of *node*'s mesh in their order, ``None`` with no mesh."""

    def lightmap_set(self, node: Any) -> Optional[str]:
        """The lightmap UV set of *node*, or ``None``."""

    def scale_uvs(self, node: Any, uv_set: str, rect: Sequence[float], invert: bool = False) -> None:
        """Put *uv_set* of *node* through the rect ``[sx, sy, ox, oy]``, or back
        out of it. ``RuntimeError`` when it has no such set."""

    def excluded(self) -> Set[str]:
        """The names of the meshes in the bake's Exclude set, each a name :meth:`node`
        reads as that mesh: an object brought from another file may share its name with
        one of this file's own, which the name then is."""

    def isolated(self) -> List[Tuple[List[str], List[str]]]:
        """Each group of the bake's Isolate set and what carries it
        (``BakeBaseline.carriers``), by name (:meth:`excluded`)."""

    def moving(self, names: Sequence[str]) -> Set[str]:
        """Those of *names* the animation moves."""

    def states(self, names: Sequence[str]) -> Dict[str, Optional[Dict[str, Any]]]:
        """The state of each of *names* as a bake renders it, the scene at rest:
        what ``BakeBaseline`` compares, ``None`` for one that cannot be read."""

    # ------------------------------------------------------------------ files
    def modules(self, node: Any) -> Iterable[Hashable]:
        """The scene files *node* comes from, the nearest first."""

    def module_folders(self, module: Hashable) -> Dict[str, str]:
        """The folder record *module* keeps in its own file, every folder absolute."""

    def portable(self, folder: str, project: Optional[str]) -> str:
        """The spelling the records store the absolute *folder* in: from *project*
        wherever a relative one reaches (``FileUtils.portable_path``)."""

    def resolved(self, folder: str, name: str) -> str:
        """The stored spelling *folder* as an absolute folder on this machine;
        *name* is the file looked for in it."""

    def texture_dirs(self) -> List[str]:
        """The folders a texture tool looks for a file in by its name."""

    def output_dir(self, subdir: str) -> str:
        """Where a bake given no folder writes: *subdir* of the project's texture
        folder. ``ValueError`` when the scene has no project."""

    def walk_root(self) -> str:
        """The folder a map found nowhere else is looked for under."""

    def find_files(self, names: Sequence[str], root: str) -> List[str]:
        """The files of *names* under *root*."""

    def copy_files(
        self, sources: List[str], folder: str, mode: str, progress: Optional[Callable[..., Any]] = None
    ) -> List[Tuple[str, str]]:
        """Copy (*mode* ``"move"``: move) *sources* into *folder* as the texture
        tools do; ``[(source, where it landed)]``."""

    def saved_project(self, target: str) -> Optional[str]:
        """The project the records are spelled from in the save to *target*."""

    def keep_retiring(self, paths: Sequence[str]) -> None:
        """A save that made another file of the scene sets none of *paths* aside:
        what the host does with them when the open scene did not move to it."""

    def read_map(self, path: str) -> Any:
        """The texels of the lightmap at *path* as ``(h, w, 3)`` floats, top down."""

    def write_map(self, path: str, texels: Any) -> None:
        """Write *texels*, as :meth:`read_map` gives them, as a lightmap."""

    # --------------------------------------------------------------- transfer
    def transfer(self) -> Any:
        """The host's ``TextureTransfer``: how meshes are paired, compared and
        matched triangle by triangle, and where a transfer writes."""

    def give_layout(self, source: Any, uv_set: str, target: Any) -> Optional[str]:
        """Give *target* a lightmap UV set laid out as *uv_set* of *source*, whose
        topology it has: its name, or ``None`` when it cannot."""


class PureLightmapHost:
    """The :class:`LightmapHost` with no scene: no object, so nothing is recorded.
    What it says of files holds in any host that has no way of its own."""

    UV_SET: str = "lightmap"

    # ------------------------------------------------------------------ scene
    def store(self) -> Type[SceneStoreBase]:
        return _NoRecords

    def publish(self, spec: Any, record: Any, taken_back: Optional[Sequence[str]] = ()) -> Optional[str]:
        return None

    def undo_step(self, label: str, own: bool = True) -> ContextManager[Any]:
        return contextlib.nullcontext()

    def at_rest(self) -> ContextManager[Any]:
        return contextlib.nullcontext()

    def framed_probe(
        self, probe: Mapping[str, Any], unit: Optional[Callable[[Callable[[], float]], float]] = None
    ) -> Tuple[Dict[str, Any], float]:
        return dict(probe), unit(lambda: 1.0) if unit else 1.0

    # ------------------------------------------------------------------ nodes
    def node(self, obj: Any) -> Optional[Any]:
        return None

    def name(self, node: Any) -> str:
        return str(node)

    def names(self) -> List[str]:
        return []

    def selected(self) -> List[Any]:
        return []

    def meshes_under(self, objects: Optional[Iterable[Any]] = None) -> List[str]:
        return []

    def hierarchy(self, node: Any) -> List[str]:
        return [self.name(node)]

    def beneath(self, items: Iterable[Any], objects: Iterable[Any]) -> List[Any]:
        return []

    def referenced(self, items: Iterable[Any]) -> Dict[Any, bool]:
        return {}

    # ---------------------------------------------------------------- markers
    def markers(self, objects: Optional[Iterable[Any]] = None) -> List[Tuple[Any, str]]:
        return []

    def marker(self, obj: Any) -> Optional[Tuple[Any, str]]:
        return None

    def write_marker(self, holder: Any, text: str) -> None:
        raise RuntimeError("there is no scene to mark")

    def unmark(self, node: Any) -> List[str]:
        return []

    # ------------------------------------------------------------- UVs, light
    def uv_sets(self, node: Any) -> Optional[List[str]]:
        return None

    def lightmap_set(self, node: Any) -> Optional[str]:
        return None

    def scale_uvs(self, node: Any, uv_set: str, rect: Sequence[float], invert: bool = False) -> None:
        raise RuntimeError(f"no UV set {uv_set!r}")

    def excluded(self) -> Set[str]:
        return set()

    def isolated(self) -> List[Tuple[List[str], List[str]]]:
        return []

    def moving(self, names: Sequence[str]) -> Set[str]:
        return set()

    def states(self, names: Sequence[str]) -> Dict[str, Optional[Dict[str, Any]]]:
        return {}

    # ------------------------------------------------------------------ files
    def modules(self, node: Any) -> Iterable[Hashable]:
        return ()

    def module_folders(self, module: Hashable) -> Dict[str, str]:
        return {}

    def portable(self, folder: str, project: Optional[str]) -> str:
        return FileUtils.portable_path(folder, project)

    def resolved(self, folder: str, name: str) -> str:
        return FileUtils.resolve_portable_path(folder, self.store().project_root()) if folder else ""

    def texture_dirs(self) -> List[str]:
        return []

    def output_dir(self, subdir: str) -> str:
        raise ValueError("there is no scene, so no project to write into")

    def walk_root(self) -> str:
        return ""

    def find_files(self, names: Sequence[str], root: str) -> List[str]:
        return FileDependencies.find_files(names, root)

    def copy_files(
        self, sources: List[str], folder: str, mode: str, progress: Optional[Callable[..., Any]] = None
    ) -> List[Tuple[str, str]]:
        return FileDependencies.copy_files(sources, folder, mode, progress)

    def saved_project(self, target: str) -> Optional[str]:
        return os.path.dirname(target)

    def keep_retiring(self, paths: Sequence[str]) -> None:
        pass

    def read_map(self, path: str) -> Any:
        raise ValueError(f"cannot read lightmap {path!r}")

    def write_map(self, path: str, texels: Any) -> None:
        raise ValueError(f"cannot write lightmap {path!r}")

    # --------------------------------------------------------------- transfer
    def transfer(self) -> Any:
        raise ValueError("there is no scene to transfer in")

    def give_layout(self, source: Any, uv_set: str, target: Any) -> Optional[str]:
        return None

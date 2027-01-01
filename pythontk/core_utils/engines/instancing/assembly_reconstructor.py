# !/usr/bin/python
# coding=utf-8
"""Combined meshes taken apart, and the parts that repeat put back together, with no DCC.

An auto-instancing run instances what stands more than once. A combined mesh hides that:
its shells are one node. :class:`AssemblyReconstructorBase` has the steps that bring it
out: a mesh of several shells becomes a node a shell, the shells of each copy of a
repeated assembly get a group, and each such group becomes one mesh. Which parts belong
together is
:class:`~pythontk.core_utils.engines.instancing.assembly_sorter.AssemblySorter`'s. A mesh
that would draw or move otherwise by it (keyed, deformed, hidden) is left as it is.

The scene is the host's (:attr:`~AssemblyReconstructorBase.HOST`, an
:class:`AssemblyReconstructorHost`), and geometry is read through the matcher's. A host
library's ``AssemblyReconstructor`` binds its own.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    runtime_checkable,
)

from pythontk.core_utils.cancel_scope import CancelScope
from pythontk.core_utils.engines.instancing.assembly_sorter import AssemblySorter
from pythontk.core_utils.engines.instancing.geometry_matcher import (
    GeometryMatcherBase,
)
from pythontk.iter_utils._iter_utils import IterUtils

logger = logging.getLogger(__name__)

__all__ = [
    "AssemblyReconstructorBase",
    "AssemblyReconstructorHost",
    "PureAssemblyReconstructorHost",
]

#: What a host marks a group it made with, so that a person's own ``Assembly_1`` is never
#: taken for one.
ASSEMBLY_TAG_ATTR = "autoInstancerAssembly"

#: The bake history a host records a node's frame under before it moves it. Not a freeze's
#: own: moving the frame is the tool's bookkeeping, and the two in one history would
#: corrupt an Un-Freeze.
CANONICAL_BAKE_PREFIX = "canonical"


@runtime_checkable
class AssemblyReconstructorHost(Protocol):
    """What taking meshes apart and putting assemblies together asks of the host's scene.

    A *node* is what the host names one by: hashable, and equal to itself however often
    it is read. :meth:`identity` is what finds it again once a run has renamed or moved
    it. A *mesh* is the matcher's (:meth:`GeometryMatcherHost.mesh`).
    """

    def live(self, nodes: Iterable[Any]) -> List[Any]:
        """Those of *nodes* (nodes, or their identities) still in the scene, as the
        host names them now."""

    def identity(self, node: Any) -> Hashable:
        """What finds *node* again (:meth:`live`) under another name or parent."""

    def names(self, node: Any) -> Tuple[str, str]:
        """*node*'s name, and what tells it from another of that name (a path; the name
        again, where names are unique)."""

    def instanced(self, nodes: Sequence[Any]) -> Set[Any]:
        """Those of *nodes* whose geometry another node shares."""

    def shell_count(self, node: Any, mesh: Any) -> int:
        """How many pieces *mesh* is in."""

    def separate(self, node: Any) -> List[Any]:
        """Make each shell of *node* a node, and return them: *node* among them where it
        keeps one. ``RuntimeError`` where the host will not, *node* as it was."""

    def measure(self, node: Any, mesh: Any) -> Tuple[Sequence[float], float]:
        """*node*'s box in the world, its least corner and then its greatest, by its
        vertices (a turned local box would touch what the mesh does not), and its surface
        area there."""

    def group(self, nodes: List[Any], center: Sequence[float]) -> Any:
        """A new group of *nodes* at *center*, turned as the first of them is and marked
        :data:`ASSEMBLY_TAG_ATTR`; each keeps its place in the world."""

    def assembly_groups(self) -> List[Any]:
        """The scene's groups that carry the mark, an earlier run's included."""

    def join(self, nodes: List[Any], name: str) -> Any:
        """Make *nodes* one mesh called *name* beneath no other node, and return it."""

    def belongs(self, node: Any) -> Hashable:
        """What *node* is kept in that a mesh made of several could keep for one of them
        alone (a collection): only nodes of the same are made one. ``None``: nothing."""

    def ties(
        self, nodes: Sequence[Any], parting: bool = False, turned: bool = True
    ) -> Dict[Any, str]:
        """Those of *nodes*, which draw a mesh, whose frame cannot move beneath the mesh,
        the mesh staying where it is, and nothing else draw or move otherwise by it; each
        with the reason in words ("keyed, driven or constrained").

        Parameters:
            parting: Those too that would lose something by having their points edited, by
                being taken apart or made one with others, or by being taken from what they
                stand beneath. What the mesh itself carries is the matcher's to ask
                (:meth:`GeometryMatcherBase.bound`).
            turned: The frame may turn too. Off, it moves along its axes or changes its
                size alone, which leaves a texture placed by those axes where it is.
        """

    def center(self, node: Any, mesh: Any) -> None:
        """Move *node*'s frame to the mean of its vertices, which stay where they are,
        once its frame is recorded (:data:`CANONICAL_BAKE_PREFIX`)."""

    def turn(self, node: Any, mesh: Any, basis: Any) -> None:
        """Turn *node*'s frame to *basis*, a rotation in the world (the matcher's
        matrix); the vertices and the normals that are set by hand stay as they are."""

    def discard_empty(self, nodes: List[Any]) -> None:
        """Delete those of *nodes* that hold nothing."""


class PureAssemblyReconstructorHost:
    """The :class:`AssemblyReconstructorHost` with no scene: every node is live, one
    piece and its own, and none is moved, joined or deleted."""

    def live(self, nodes: Iterable[Any]) -> List[Any]:
        return list(nodes)

    def identity(self, node: Any) -> Hashable:
        return node

    def names(self, node: Any) -> Tuple[str, str]:
        return str(node), str(node)

    def instanced(self, nodes: Sequence[Any]) -> Set[Any]:
        return set()

    def shell_count(self, node: Any, mesh: Any) -> int:
        return 1

    def separate(self, node: Any) -> List[Any]:
        return [node]

    def measure(self, node: Any, mesh: Any) -> Tuple[Sequence[float], float]:
        return (0.0,) * 6, 0.0

    def group(self, nodes: List[Any], center: Sequence[float]) -> Any:
        return None

    def assembly_groups(self) -> List[Any]:
        return []

    def join(self, nodes: List[Any], name: str) -> Any:
        return None

    def belongs(self, node: Any) -> Hashable:
        return None

    def ties(
        self, nodes: Sequence[Any], parting: bool = False, turned: bool = True
    ) -> Dict[Any, str]:
        return {}

    def center(self, node: Any, mesh: Any) -> None:
        pass

    def turn(self, node: Any, mesh: Any, basis: Any) -> None:
        pass

    def discard_empty(self, nodes: List[Any]) -> None:
        pass


class AssemblyReconstructorBase:
    """Take combined meshes apart and put repeated assemblies together; see the module
    docstring.

    A run calls the steps in the order they are written in, the two cleanups after it has
    made its instances.

    Parameters:
        matcher: The run's matcher, whose host reads the geometry.
        combine_assemblies: Each copy of a repeated assembly becomes one mesh.
        search_radius_mult: How far, in part sizes, an assembly reaches for a part.
        verbose: Log what is done.
    """

    #: The host adapter (:class:`AssemblyReconstructorHost`) the scene is reached through.
    HOST: AssemblyReconstructorHost = PureAssemblyReconstructorHost()

    #: What a line of 3ds Max's user properties that names a UV set begins with.
    _MAP_CHANNEL = re.compile(r"\s*(MapChannel:\d+\s*(=|$)|$)")

    def __init__(
        self,
        matcher: GeometryMatcherBase,
        combine_assemblies: bool = True,
        search_radius_mult: float = 1.5,
        verbose: bool = False,
    ):
        self.matcher = matcher
        self.combine_assemblies = combine_assemblies
        self.search_radius_mult = search_radius_mult
        self.verbose = verbose
        #: The identities of the meshes this run made of whole assemblies: each is a unit,
        #: instanced or not, and never merged with what was left over.
        self.combined_assemblies: List[Hashable] = []
        #: What the last run left whole, though it is of several shells, and why.
        self.left: Dict[Any, str] = {}
        #: Whether it changed anything in the scene since a run set this to ``False``.
        self.edited = False
        self._sources: List[Hashable] = []  # what separating took the shells from
        self._groups: List[Hashable] = []  # the groups this run made

    @classmethod
    def map_channels(cls, names: Iterable[str], read: Callable[[str], Any]) -> Set[str]:
        """Which of *names*, a node's own properties, only name its UV sets, as 3ds Max's FBX
        export notes them on every mesh: no one gave it those, and nothing is lost with them.
        An importer keeps the lines in one text (``UDP3DSMAX``) or makes a property of each.

        Parameters:
            read: ``read(name)``, the property's value.
        """

        def lines(name: str) -> List[str]:
            if name != "UDP3DSMAX":
                return [name]
            return re.split(r"&cr;|&lf;|[\r\n]", str(read(name)))

        return {name for name in names if all(map(cls._MAP_CHANNEL.match, lines(name)))}

    # ------------------------------------------------------------------ apart
    def separate_combined_meshes(self, nodes: List[Any]) -> List[Any]:
        """*nodes*, a mesh of several shells replaced by its shells.

        One that is an instance already is left whole: apart, it would share nothing. So
        is one that would lose something by it (:attr:`left`).
        """
        host = self.HOST
        nodes = host.live(nodes)
        shared = host.instanced(nodes)
        combined: Dict[Any, Tuple[Any, int]] = {}
        for node in nodes:
            mesh = None if node in shared else self.matcher.mesh(node)
            shells = 1 if mesh is None else host.shell_count(node, mesh)
            if shells > 1:
                combined[node] = mesh, shells
        self.left = self._held(combined)
        self._sources, parts = [], []
        for node in nodes:
            if node not in combined or node in self.left:
                parts.append(node)
                continue
            CancelScope.check()
            mesh, shells = combined[node]
            name, source = host.names(node)[0], host.identity(node)
            if self.verbose:
                logger.info("Separating combined mesh: %s (%s shells)", name, shells)
            self.edited = True
            try:
                apart = host.separate(node)
            except RuntimeError as error:
                logger.warning("Failed to separate %s: %s", name, error)
                parts.append(node)
                continue
            self.matcher.invalidate(mesh)
            if node not in apart:
                self._sources.append(source)
            parts += apart
        return parts

    def _held(self, nodes: Iterable[Any]) -> Dict[Any, str]:
        """Those of *nodes* that would lose something by an edit of their points or their
        place in the tree, and why: by what their mesh carries, or as the host's ties."""
        nodes = list(nodes)
        ties = self.HOST.ties(nodes, parting=True) if nodes else {}
        free = [node for node in nodes if node not in ties]
        return {**ties, **self.matcher.bound(free)}

    # ------------------------------------------------------------------ together
    def reassemble_assemblies(self, nodes: List[Any]) -> List[Any]:
        """*nodes* less what has no mesh, the parts of a repeated assembly replaced by a
        group that holds them.

        An instance is no part: it is shared already, and joined it would be a copy. Nor
        is what would lose something in a group (:meth:`AssemblyReconstructorHost.ties`),
        and those kept in different places make none together
        (:meth:`~AssemblyReconstructorHost.belongs`).
        """
        host = self.HOST
        self._groups = []
        nodes = host.live(nodes)
        shared = host.instanced(nodes)
        meshes = [node for node in nodes if self.matcher.mesh(node) is not None]
        loose = [node for node in meshes if node not in shared]
        if not loose:
            return nodes
        held = shared.union(self._held(loose))
        loose = [node for node in loose if node not in held]

        found = []
        for alike in IterUtils.group_by_shared(loose, lambda node: [host.belongs(node)]):
            parts = [self._part(at, node) for at, node in enumerate(alike)]
            sorter = AssemblySorter(
                search_radius_mult=self.search_radius_mult, verbose=self.verbose
            )
            for held_together in sorter.sort(parts):
                found += self._grouped(parts, held_together)
        return found + [node for node in meshes if node in held]

    def _part(self, at: int, node: Any) -> Dict[str, Any]:
        """What :class:`AssemblySorter` reads of *node*.

        Its materials always count, whatever the matcher requires: where they change, so
        does the object. Without them, on real CAD data, bridge parts of another material
        fused clusters that had nothing to do with each other.
        """
        import numpy as np

        CancelScope.check()
        read, mesh = self.matcher.HOST, self.matcher.mesh(node)
        box, area = self.HOST.measure(node, mesh)
        least, greatest = np.array(box[:3], dtype=float), np.array(box[3:], dtype=float)
        vertices, _, faces = read.counts(mesh)
        return {
            "idx": at,
            "node": node,
            "bbox": [*least.tolist(), *greatest.tolist()],
            "topo": (vertices, faces),
            "area": area,
            "center": (least + greatest) / 2.0,
            "volume": float(np.prod(greatest - least)),
            "material": ",".join(sorted(set(read.materials(node, mesh)))) or None,
        }

    def _grouped(self, parts: List[Dict[str, Any]], held: List[int]) -> List[Any]:
        """The group of the parts *held*, in a list, or the part where it is one.

        The largest gives the group its turn, so copies are turned as their groups are.
        """
        host = self.HOST
        nodes = [parts[at]["node"] for at in held]
        if len(held) < 2:
            return nodes
        largest = parts[max(held, key=lambda at: parts[at]["volume"])]["node"]
        ordered = [largest, *(node for node in nodes if node != largest)]
        center = sum(parts[at]["center"] for at in held) / len(held)
        found = [host.identity(node) for node in nodes]
        self.edited = True
        try:
            group = host.group(ordered, center.tolist())
        except Exception as error:
            logger.error("Error creating assembly for %s: %s", largest, error)
            return host.live(found)
        self._groups.append(host.identity(group))
        return [group]

    def combine_reassembled_assemblies(self, nodes: List[Any]) -> List[Any]:
        """*nodes*, each group of a kind that repeats replaced by one mesh.

        Two groups are of one kind where they hold the same parts by count: which part is
        which the matcher finds later, over the whole meshes. A group that is the only one
        of its kind is replaced by its parts, which may still match one by one.
        """
        host, read = self.HOST, self.matcher.HOST
        nodes, groups = host.live(nodes), set(host.live(self._groups))
        found = [node for node in nodes if node not in groups]
        held: Dict[Any, List[Any]] = {}
        kinds: Dict[Any, List[Any]] = defaultdict(list)
        for group in nodes:
            if group not in groups:
                continue
            held[group] = [
                n for n in read.children(group) if self.matcher.mesh(n) is not None
            ]
            counts = Counter(self.matcher.get_mesh_signature(n)[:3] for n in held[group])
            kinds[frozenset(counts.items())].append(group)

        joined = []
        for alike in kinds.values():
            for group in alike:
                if len(alike) < 2:
                    found += held[group]
                    continue
                CancelScope.check()
                mesh = self._joined(group, held[group])
                if mesh is not None:
                    joined.append(mesh)
                found.append(group if mesh is None else mesh)
        self._canonicalize(joined)
        self.combined_assemblies = [host.identity(node) for node in joined]
        return found

    def _joined(self, group: Any, parts: List[Any]) -> Optional[Any]:
        """The mesh made of *group*'s *parts*, or ``None`` where they would not join and
        *group* stays."""
        host = self.HOST
        name, identity = host.names(group)[0], host.identity(group)
        try:
            node = host.join(parts, f"{name}_combined")
        except Exception as error:
            logger.warning("Failed to join the parts of %s: %s", name, error)
            return None
        self.matcher.invalidate(self.matcher.mesh(node))
        host.discard_empty(host.live([identity]))
        return node

    # ------------------------------------------------------------------ frames
    def canonicalize_leaf_meshes(self, nodes: List[Any]) -> List[Any]:
        """*nodes*, each mesh's frame (a group's meshes' too) moved to its geometry's own
        center and axes, so that copies turned in their points compare equal.

        For after :meth:`reassemble_assemblies`, which measures how the parts touch: a
        box about a turned frame is larger.
        """
        meshes: List[Any] = []
        for node in self.HOST.live(nodes):
            held = [node]
            if self.matcher.mesh(node) is None:
                held = self.matcher.HOST.children(node)
            meshes += [part for part in held if self.matcher.mesh(part) is not None]
        self._canonicalize(meshes)
        return nodes

    def canonicalize_transform(self, node: Any) -> None:
        """Move *node*'s frame to its geometry's center and axes, the geometry left where
        it is. The frame it had is recorded (:data:`CANONICAL_BAKE_PREFIX`), for the
        host's ``XformUtils.restore_transforms``.

        Left as it is where that would move something else: a mesh another node shares,
        what hangs beneath *node*, or what moves with its frame
        (:meth:`AssemblyReconstructorHost.ties`).
        """
        if self.matcher.mesh(node) is not None:
            self._canonicalize([node])

    def _canonicalize(self, nodes: List[Any]) -> None:
        """The body of :meth:`canonicalize_transform`, for *nodes*, which draw meshes."""
        host = self.HOST
        held = host.instanced(nodes)
        nodes = [node for node in nodes if node not in held]
        nodes = [node for node in nodes if not self.matcher.HOST.children(node)]
        held = self._held(nodes)
        for node in nodes:
            if node in held:
                continue
            CancelScope.check()
            self.edited = True
            try:
                self.center_transform_on_geometry(node)
                basis = self.matcher.get_pca_basis(node)
                if basis is not None:
                    mesh = self.matcher.mesh(node)
                    host.turn(node, mesh, basis)
                    self.matcher.invalidate(mesh)
            except Exception as error:
                if self.verbose:
                    logger.warning("Canonicalization failed for %s: %s", node, error)

    def center_transform_on_geometry(self, node: Any) -> None:
        """Move *node*'s frame to the mean of its vertices, which stay where they are."""
        mesh = self.matcher.mesh(node)
        if mesh is not None:
            self.HOST.center(node, mesh)
            self.matcher.invalidate(mesh)

    # ------------------------------------------------------------------ after
    def assembly_groups(self) -> List[Any]:
        """The scene's groups this tool made, in this run or another."""
        return self.HOST.assembly_groups()

    def cleanup_empty_sources(self) -> None:
        """Delete what separating left behind."""
        self.HOST.discard_empty(self.HOST.live(self._sources))
        self._sources = []

    def cleanup_empty_assembly_groups(self) -> None:
        """Delete the groups this run made that hold nothing now."""
        self.HOST.discard_empty(self.HOST.live(self._groups))
        self._groups = []

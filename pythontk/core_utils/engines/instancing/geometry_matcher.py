# !/usr/bin/python
# coding=utf-8
"""What makes two meshes one, and two hierarchies of them, with no DCC.

The auto-instancer has a node draw another's mesh in place of its own, so two meshes are
one only where nothing of the copy's would be lost with it. :class:`GeometryMatcherBase`
signs a mesh (what cannot match is never compared), finds the transform that lays one on
the other (:meth:`PointCloud.match_clouds`), then holds each face and corner against the
one it lies on, and what else a mesh carries. What a node keeps of its own (its name,
place, keys, modifiers, children) is no part of it.

The scene is the host's: the matcher reads it through :attr:`~GeometryMatcherBase.HOST`,
a :class:`GeometryMatcherHost`, whose meshes are plain arrays. A host library's matcher
binds its own and adds what only its scene has.

Matrices are row-major 4x4 for row vectors (``p @ M``, the translation in row 3), as
``match_clouds`` gives them; a host that keeps them otherwise turns them
(:meth:`~GeometryMatcherHost.matrix`, :meth:`~GeometryMatcherHost.rows`).
"""

from __future__ import annotations

import logging
import math
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Hashable,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

from pythontk.geo_utils.pointcloud import PointCloud
from pythontk.math_utils._math_utils import MathUtils
from pythontk.str_utils._str_utils import StrUtils

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["GeometryMatcherBase", "GeometryMatcherHost", "PureGeometryMatcherHost"]


@runtime_checkable
class GeometryMatcherHost(Protocol):
    """What the matcher reads of the host's scene.

    A *node* is what the host places in its scene; a *mesh* is its handle on the
    geometry a node draws, hashable, and the same for as long as that mesh is there (the
    matcher keeps what it read by it). Reading a mesh costs a host far more than
    comparing two, so the matcher asks for each array once.
    """

    #: What :meth:`carried` names, by how the words start, that a mesh keeps when it is
    #: taken apart or merged with others.
    KEPT_APART: Tuple[str, ...]

    def kind(self, node: Any) -> Optional[Hashable]:
        """What kind of thing *node* itself draws or does, in the host's words (a mesh, a
        light, a curve), or ``None`` for a bare group. Its settings are left out: only
        meshes are shared."""

    def mesh(self, node: Any) -> Any:
        """The mesh *node* itself draws, or ``None`` (a group, a light, a mesh with no
        points)."""

    def counts(self, mesh: Any) -> Tuple[int, int, int]:
        """How many vertices, edges and faces *mesh* has."""

    def points(self, mesh: Any) -> "np.ndarray":
        """*mesh*'s vertices, ``(n, 3)``, in object space."""

    def world_points(self, node: Any, mesh: Any) -> "np.ndarray":
        """The same in world space, as *node* places them now."""

    def corner_normals(self, mesh: Any) -> Optional["np.ndarray"]:
        """The shading normal at every face corner (custom ones honored), object space,
        ``(corners, 3)`` in the order of :meth:`faces`. ``None``: *mesh* has none."""

    def uv_sets(self, mesh: Any) -> Sequence[str]:
        """The names of *mesh*'s UV sets, first the one a texture reads unless it is told
        another."""

    def uvs(self, mesh: Any, name: str) -> "np.ndarray":
        """The UV of one set at every face corner, ``(corners, 2)``; ``nan`` where a face
        has none."""

    def materials(self, node: Any, mesh: Any) -> Iterable[str]:
        """The names of the materials *node* wears."""

    def faces(self, mesh: Any) -> Tuple["np.ndarray", "np.ndarray"]:
        """How many corners each face of *mesh* has, and the vertex each corner is of,
        face by face."""

    def face_materials(self, node: Any, mesh: Any) -> "np.ndarray":
        """The name of the material on each face of *node*'s *mesh* (``""``: none)."""

    def carried(self, node: Any, mesh: Any) -> Dict[str, Any]:
        """What else would be lost with *mesh* were *node* to draw another: what it holds
        (weights, shape keys, colors, render settings), what drives it and what reads it.

        Returns:
            Each under the words that name it, left out where there is none. Two meshes
            that match have equal ones. An array is by the mesh's own numbers, and equal
            only where the two are numbered alike; what has names of its own (attributes)
            is a dict, and a report names them; what no other mesh can have is told by
            *mesh* itself.
        """

    def signature_points(
        self, node: Any, points: "np.ndarray", any_size: bool
    ) -> Optional["np.ndarray"]:
        """The points *node*'s shape is signed by: its own *points*, or those less a
        transform the host knows was baked into them (a freeze), so that a frozen copy
        signs as its twin does. *any_size*: copies of another size are to match too.
        ``None``: its counts alone sign it."""

    def children(self, node: Any) -> Sequence[Any]:
        """The nodes directly beneath *node*."""

    def offset(self, node: Any) -> Sequence[float]:
        """*node*'s translation in its parent, ``(x, y, z)``."""

    def local_rows(self, node: Any) -> "np.ndarray":
        """*node*'s matrix in its parent, as rows."""

    def matrix(self, rows: Sequence[float]) -> Any:
        """The host's own matrix of 16 numbers, row by row."""

    def rows(self, matrix: Any) -> "np.ndarray":
        """The rows of one of the host's own matrices, ``(4, 4)``."""


class PureGeometryMatcherHost:
    """The :class:`GeometryMatcherHost` with no scene: no node draws anything, and a
    matrix is its rows."""

    KEPT_APART = ()

    def kind(self, node: Any) -> Optional[Hashable]:
        return None

    def mesh(self, node: Any) -> Any:
        return None

    def counts(self, mesh: Any) -> Tuple[int, int, int]:
        return 0, 0, 0

    def points(self, mesh: Any) -> "np.ndarray":
        import numpy as np

        return np.empty((0, 3))

    def world_points(self, node: Any, mesh: Any) -> "np.ndarray":
        return self.points(mesh)

    def corner_normals(self, mesh: Any) -> Optional["np.ndarray"]:
        return None

    def uv_sets(self, mesh: Any) -> Sequence[str]:
        return ()

    def uvs(self, mesh: Any, name: str) -> "np.ndarray":
        import numpy as np

        return np.empty((0, 2))

    def materials(self, node: Any, mesh: Any) -> Iterable[str]:
        return ()

    def faces(self, mesh: Any) -> Tuple["np.ndarray", "np.ndarray"]:
        import numpy as np

        return np.empty(0, dtype=int), np.empty(0, dtype=int)

    def face_materials(self, node: Any, mesh: Any) -> "np.ndarray":
        import numpy as np

        return np.empty(0, dtype=str)

    def carried(self, node: Any, mesh: Any) -> Dict[str, Any]:
        return {}

    def signature_points(
        self, node: Any, points: "np.ndarray", any_size: bool
    ) -> Optional["np.ndarray"]:
        return points

    def children(self, node: Any) -> Sequence[Any]:
        return ()

    def offset(self, node: Any) -> Sequence[float]:
        return 0.0, 0.0, 0.0

    def local_rows(self, node: Any) -> "np.ndarray":
        import numpy as np

        return np.eye(4)

    def matrix(self, rows: Sequence[float]) -> Any:
        return self.rows(rows)

    def rows(self, matrix: Any) -> "np.ndarray":
        import numpy as np

        return np.asarray(matrix, dtype=float).reshape(4, 4)


class _Fit(NamedTuple):
    """How one mesh lies on another.

    Attributes:
        rows: The transform that lays the first on the second (``None``: as it is).
        faces: The second's face under each of the first's (``None``: by number).
        corners: The same for the corners (``None``: by number).
        shaded: The two shade alike.
        worn: Each face wears what the one it lies on does.
    """

    rows: Optional["np.ndarray"] = None
    faces: Optional["np.ndarray"] = None
    corners: Optional["np.ndarray"] = None
    shaded: bool = True
    worn: bool = True

    @staticmethod
    def of(twins: Optional["np.ndarray"], values: "np.ndarray") -> "np.ndarray":
        """The second mesh's *values* in the order of the first's."""
        return values if twins is None else values[twins]


class GeometryMatcherBase:
    """Signs and compares meshes, and hierarchies of them; see the module docstring.

    What it reads and what it finds is kept while the scene stands still: a caller that
    edits geometry between two comparisons calls :meth:`clear_cache`, or
    :meth:`invalidate` for one mesh.

    Parameters:
        tolerance: The farthest a vertex may stand from its twin.
        scale_tolerance: Above 0, a copy of any uniform size matches too, and the
            transform carries the size.
        uv_tolerance: The farthest a UV may stand from its twin (*check_uvs*).
        require_same_material: Only nodes that wear the same materials on the same faces
            match. Off, a copy wears the prototype's.
        check_uvs: Only meshes with the same UVs match. Off, a copy has the prototype's, and
            its texture can change.
        verbose: Log why two did not match, at debug level.

    Attributes:
        differences: What of its own kept a node that lies on another from being the same,
            in words, by node; since :meth:`clear_cache`.
    """

    #: The host adapter (:class:`GeometryMatcherHost`) the scene is read through.
    HOST: GeometryMatcherHost = PureGeometryMatcherHost()

    #: The least mean dot product of two meshes' normals for a turn to be the one that lays
    #: them on each other: identical copies score about 1.0, a flipped symmetric twin
    #: about -1.0.
    NORMAL_AGREEMENT_THRESHOLD = 0.8
    #: The least dot product of the normals at any corner for two meshes to shade alike.
    CORNER_AGREEMENT_THRESHOLD = 0.99

    def __init__(
        self,
        tolerance: float = 0.001,
        scale_tolerance: float = 0.0,
        uv_tolerance: float = 0.001,
        require_same_material: Union[bool, int] = True,
        check_uvs: bool = True,
        verbose: bool = False,
    ):
        self.tolerance = tolerance
        self.scale_tolerance = scale_tolerance
        self.uv_tolerance = uv_tolerance
        self.require_same_material = require_same_material
        self.check_uvs = check_uvs
        self.verbose = verbose
        self.differences: Dict[Any, str] = {}
        self._kinds: Dict[Any, Optional[Hashable]] = {}  # by node
        self._meshes: Dict[Any, Any] = {}
        # By mesh; what a node has a say in, by mesh and node; fits, by two meshes, and by
        # the two nodes too where what their faces wear has a say.
        self._counts: Dict[Any, Tuple[int, int, int]] = {}
        self._points: Dict[Any, "np.ndarray"] = {}
        self._faces: Dict[Any, Tuple["np.ndarray", "np.ndarray"]] = {}
        self._normals: Dict[Any, Optional["np.ndarray"]] = {}
        self._reaches: Dict[Any, Tuple[float, "np.ndarray"]] = {}
        self._mapped: Dict[Any, Dict[str, Tuple["np.ndarray", "np.ndarray"]]] = {}
        self._widths: Dict[Any, "np.ndarray"] = {}
        self._worn: Dict[Tuple[Any, Any], "np.ndarray"] = {}
        self._held: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
        self._fits: Dict[Tuple[Any, ...], Optional[_Fit]] = {}
        self._overlooked: Optional[str] = None  # what is not compared (kept_apart_by)

    # ------------------------------------------------------------------ what was read
    @property
    def _by_mesh(self) -> Tuple[Dict[Any, Any], ...]:
        """What is kept of each mesh."""
        read = self._counts, self._points, self._faces, self._normals
        return *read, self._reaches, self._mapped, self._widths

    def clear_cache(self) -> None:
        """Forget every mesh read and every pair compared (after a scene edit)."""
        for kept in (self.differences, self._kinds, self._meshes, *self._by_mesh):
            kept.clear()
        for kept in (self._worn, self._held, self._fits):
            kept.clear()

    def invalidate(self, mesh: Any) -> None:
        """Forget *mesh* alone (after an edit in place)."""
        for node in [node for node, drawn in self._meshes.items() if drawn == mesh]:
            del self._meshes[node]
        for kept in self._by_mesh:
            kept.pop(mesh, None)
        for kept in (self._worn, self._held, self._fits):
            for pair in [pair for pair in kept if mesh in pair]:
                del kept[pair]

    def _kind(self, node: Any) -> Optional[Hashable]:
        """What *node* draws, read once."""
        if node not in self._kinds:
            self._kinds[node] = self.HOST.kind(node)
        return self._kinds[node]

    def mesh(self, node: Any) -> Any:
        """The mesh *node* itself draws, or ``None``, read once."""
        if node not in self._meshes:
            self._meshes[node] = self.HOST.mesh(node)
        return self._meshes[node]

    def _mesh_counts(self, mesh: Any) -> Tuple[int, int, int]:
        """*mesh*'s vertex, edge and face counts, read once."""
        if mesh not in self._counts:
            self._counts[mesh] = tuple(self.HOST.counts(mesh))
        return self._counts[mesh]

    def _object_points(self, mesh: Any) -> "np.ndarray":
        """*mesh*'s object-space points, read once."""
        if mesh not in self._points:
            self._points[mesh] = self.HOST.points(mesh)
        return self._points[mesh]

    def _mesh_faces(self, mesh: Any) -> Tuple["np.ndarray", "np.ndarray"]:
        """How many corners each face has and the vertex of each corner, read once."""
        if mesh not in self._faces:
            self._faces[mesh] = self.HOST.faces(mesh)
        return self._faces[mesh]

    def _object_normals(self, mesh: Any) -> Optional["np.ndarray"]:
        """The unit normal at each corner, read once (zero: a face with no area)."""
        import numpy as np

        if mesh not in self._normals:
            normals = self.HOST.corner_normals(mesh)
            if normals is not None:
                lengths = np.linalg.norm(normals, axis=1, keepdims=True)
                normals = normals / np.where(lengths > 1e-9, lengths, np.inf)
            self._normals[mesh] = normals
        return self._normals[mesh]

    def _vertex_normals(
        self, mesh: Any, weights: Optional["np.ndarray"] = None
    ) -> Optional["np.ndarray"]:
        """Each vertex's shading normal, the average of its corners', by their *weights*.

        They tell a symmetric shape from its flipped twin, which points cannot (a flat
        plate lies on itself after a half turn while its normals invert). A vertex of no
        face, or whose corners cancel out (a doubled face, one turned over), speaks for no
        turn: a little of the way it lies from the middle, which agrees where the points
        do, is in every normal, and all there is in that one's.
        """
        import numpy as np

        normals = self._object_normals(mesh)
        if normals is None:
            return None
        points, vertices = self._object_points(mesh), self._mesh_faces(mesh)[1]
        if weights is not None:
            normals = normals * self._least_of_one(vertices, normals, weights)[:, None]
        summed = np.stack(
            [np.bincount(vertices, normals[:, i], len(points)) for i in range(3)], axis=1
        )

        def unit(vectors: "np.ndarray") -> "np.ndarray":
            lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
            return vectors / np.where(lengths > 1e-9, lengths, np.inf)

        return unit(summed + 0.1 * unit(points - points.mean(axis=0)))

    @staticmethod
    def _next_corners(count: "np.ndarray") -> "np.ndarray":
        """The corner after each around its face, for faces of *count* corners."""
        import numpy as np

        starts, after = np.cumsum(count) - count, np.arange(count.sum()) + 1
        after[(starts + count - 1)[count > 0]] = starts[count > 0]
        return after

    def _reach(self, mesh: Any) -> Tuple[float, "np.ndarray"]:
        """How large *mesh* is, by its points (RMS), and how far each corner of its faces
        is from the middle of them all and from the next one, a row of each in order of
        size; worked out once."""
        import numpy as np

        if mesh not in self._reaches:
            points, (count, vertices) = self._object_points(mesh), self._mesh_faces(mesh)
            size, away = 0.0, np.empty((2, 0, 3))
            if len(points):
                size = np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean())
            if len(vertices):
                at = points[vertices]
                away = np.stack([at - at.mean(axis=0), at - at[self._next_corners(count)]])
            away = np.sort(np.linalg.norm(away, axis=2), axis=1)
            self._reaches[mesh] = float(size), away
        return self._reaches[mesh]

    def _corner_widths(self, mesh: Any) -> "np.ndarray":
        """How wide the face of each corner of *mesh* is, its area over its longest edge:
        a cut or a CAD export leaves some of next to no width, whose normal is what
        rounding made of it. Worked out once."""
        import numpy as np

        if mesh not in self._widths:
            points, (count, vertices) = self._object_points(mesh), self._mesh_faces(mesh)
            face, after = np.repeat(np.arange(len(count)), count), self._next_corners(count)
            held = points[vertices]
            around = held - held[(np.cumsum(count) - count)[face]]
            turned = np.cross(around, around[after])
            area = np.stack([np.bincount(face, x, len(count)) for x in turned.T], axis=1)
            longest = np.zeros(len(count))
            np.maximum.at(longest, face, np.linalg.norm(held[after] - held, axis=1))
            wide = np.linalg.norm(area, axis=1) / 2 / np.where(longest > 0, longest, np.inf)
            self._widths[mesh] = wide[face]
        return self._widths[mesh]

    @staticmethod
    def _least_of_one(
        vertices: "np.ndarray", normals: "np.ndarray", values: "np.ndarray"
    ) -> "np.ndarray":
        """The *values* (0 to 1) of corners, each the least of those that have one normal
        with it, smooth over the edges between."""
        import numpy as np

        at = np.flatnonzero(np.isin(vertices, vertices[values < 1]))
        if len(at):
            shared = np.c_[vertices[at], normals[at]]  # by the bit: it is one normal
            _, one = np.unique(shared, axis=0, return_inverse=True)
            least = np.ones(len(at))
            np.minimum.at(least, one.ravel(), values[at])
            values = values.copy()
            values[at] = least[one.ravel()]
        return values

    def _mesh_uvs(self, mesh: Any) -> Dict[str, Tuple["np.ndarray", "np.ndarray"]]:
        """The UV at each corner of *mesh* in each of its sets that maps anything, by name,
        and those Us and Vs each in order of size; read once."""
        import numpy as np

        if mesh not in self._mapped:
            self._mapped[mesh] = {}
            for name in self.HOST.uv_sets(mesh):
                uvs = np.asarray(self.HOST.uvs(mesh, name), dtype=np.float32)
                own = uvs[~np.isnan(uvs).any(axis=1)]
                if len(own):
                    self._mapped[mesh][name] = uvs, np.sort(own, axis=0)
        return self._mapped[mesh]

    def _face_materials(self, node: Any, mesh: Any) -> "np.ndarray":
        """What each face of *node*'s *mesh* wears, read once."""
        if (node, mesh) not in self._worn:
            self._worn[node, mesh] = self.HOST.face_materials(node, mesh)
        return self._worn[node, mesh]

    def _carried(self, node: Any, mesh: Any) -> Dict[str, Any]:
        """What else *node*'s *mesh* holds, read once."""
        if (node, mesh) not in self._held:
            self._held[node, mesh] = dict(self.HOST.carried(node, mesh))
        return self._held[node, mesh]

    def bound(self, nodes: Iterable[Any]) -> Dict[Any, str]:
        """Those of *nodes*, which draw a mesh, that would lose what it carries by being
        taken apart or merged, each with the reason in words."""
        found = {}
        for node in nodes:
            for word, value in self._carried(node, self.mesh(node)).items():
                if not word.startswith(self.HOST.KEPT_APART):
                    found[node] = f"own {self._said(word, value)}"
                    break
        return found

    @staticmethod
    def _said(word: str, one: Any, other: Any = None) -> str:
        """*word*, with the names of what differs between the two it was read from, where
        what they hold has any (:meth:`GeometryMatcherHost.carried`)."""
        one, other = ({} if held is None else held for held in (one, other))
        if not (isinstance(one, dict) and isinstance(other, dict)):
            return word
        both = one.keys() & other.keys()
        names = [n for n in {**one, **other} if n not in both or one[n] != other[n]]
        return f"{word}: {StrUtils.listed(sorted(names), 3)}" if names else word

    def _note(self, message: str, *args: Any) -> None:
        """Log *message* at debug level when :attr:`verbose`."""
        if self.verbose:
            logger.debug(message, *args)

    # ------------------------------------------------------------------ signatures
    def quantize(self, value: float, precision: int = 4) -> float:
        """*value* rounded, so that float noise makes no two values of one."""
        return 0.0 if value == 0.0 else round(value, precision)

    def get_pca_basis(self, node: Any) -> Any:
        """The rotation (the host's matrix) whose axes are the principal axes of
        *node*'s mesh in the world, or ``None``. The same geometry gives the same one
        (:meth:`PointCloud.pca_basis`), so copies turned by it compare cheaply."""
        mesh = self.mesh(node)
        if mesh is None:
            return None
        try:
            rows = PointCloud.pca_basis(self.HOST.world_points(node, mesh))
            return None if rows is None else self.HOST.matrix(rows)
        except Exception as error:
            self._note("No principal axes for %s: %s", node, error)
            return None

    def get_mesh_signature(self, node: Any) -> Optional[Tuple]:
        """What a node must share with *node* to be worth comparing.

        Returns:
            ``(vertices, edges, faces, shape, materials)``, the layout
            :class:`InstanceGrouping` merges by, or ``None`` where *node* has no mesh.
            The surface area is left out: it changes with the size. So are the UVs: two
            they alone keep apart are to be told (:meth:`kept_apart_by`).
        """
        mesh = self.mesh(node)
        if mesh is None:
            return None

        shape: Tuple = ()
        try:
            points = self.HOST.signature_points(
                node, self._object_points(mesh), self.scale_tolerance > 0
            )
            if points is not None:
                shape = PointCloud.pca_eigenvalue_signature(points, 3)
        except Exception as error:
            self._note("No shape signature for %s: %s", node, error)

        materials: Tuple = ()
        if self.require_same_material:
            materials = tuple(sorted(set(self.HOST.materials(node, mesh))))

        return (*self._mesh_counts(mesh), shape, materials)

    def get_hierarchy_signature(self, node: Any) -> Tuple:
        """What a hierarchy must share with *node*'s to be worth comparing.

        Returns:
            ``(kind, mesh, beneath)``: what *node* draws
            (:meth:`GeometryMatcherHost.kind`), its :meth:`get_mesh_signature`, and for
            each child its own signature and how far it stands from *node* (a distance,
            so a turned copy signs the same).
        """
        beneath = []
        for child in self.HOST.children(node):
            distance = 0.0
            if self.scale_tolerance <= 0:
                distance = self.quantize(math.hypot(*self.HOST.offset(child)), 2)
            beneath.append((self.get_hierarchy_signature(child), distance))
        beneath.sort(key=str)
        return self._kind(node), self.get_mesh_signature(node), tuple(beneath)

    # ------------------------------------------------------------------ two meshes
    def lay_on(self, a: Any, b: Any) -> Tuple[bool, Any]:
        """Whether the mesh node *a* draws lies on *b*'s: every vertex, face and corner,
        shaded alike, with the same UVs where :attr:`check_uvs`; a pair of meshes is
        compared once.

        Returns:
            ``(lies, transform)``: the host's matrix that lays *a*'s mesh on *b*'s in
            object space, or ``None`` where they lie on each other as they are.
        """
        mesh_a, mesh_b = self.mesh(a), self.mesh(b)
        if mesh_a is None or mesh_b is None:
            return False, None
        by_uvs = self.check_uvs and self._overlooked != "UVs" and mesh_a != mesh_b
        if by_uvs and not self._are_uvs_identical(mesh_a, mesh_b):  # in all but the order
            return False, None
        fit = self._fit(a, b)
        if fit is None or not (fit.shaded or self._overlooked == "shading"):
            return False, None
        if by_uvs and not self._are_uvs_identical(mesh_a, mesh_b, fit):
            return False, None
        return True, None if fit.rows is None else self.HOST.matrix(fit.rows)

    def are_meshes_identical(self, a: Any, b: Any) -> Tuple[bool, Any]:
        """Whether node *b* could draw *a*'s mesh for its own and lose nothing: the one
        lies on the other (:meth:`lay_on`), in the same materials where
        :attr:`require_same_material`, and carries nothing else of its own.

        Returns:
            ``(identical, transform)``, as :meth:`lay_on`.
        """
        lies, transform = self.lay_on(a, b)
        own = self._own(a, b) if lies else {}
        for node, word in own.items() if self._overlooked is None else ():
            self._note("%s and %s are one but for its %s: %s", a, b, word, node)
            self.differences.setdefault(node, word)
        return (False, None) if own else (lies, transform)

    def kept_apart_by(self, a: Any, b: Any, whole: bool = False) -> Optional[str]:
        """What alone keeps *a* and *b*, which are not one, from it: ``"UVs"``
        (:attr:`check_uvs`), ``"shading"``, or ``None`` where nothing alone does.

        Parameters:
            whole: Compare all they hold (:meth:`are_hierarchies_identical`, as roots).
        """
        if not whole and self._mesh_fit(self.mesh(a), self.mesh(b)) is None:
            return None
        try:
            for word in ("UVs", "shading") if self.check_uvs else ("shading",):
                self._overlooked = word
                if whole:
                    same, _ = self.are_hierarchies_identical(a, b, is_root=True)
                else:
                    same, _ = self.are_meshes_identical(a, b)
                if same:
                    return word
        finally:
            self._overlooked = None
        return None

    def _own(self, a: Any, b: Any) -> Dict[Any, str]:
        """What tells *b*, whose mesh *a*'s lies on, from *a*, in words, by which of the
        two has it."""
        import numpy as np

        mesh_a, mesh_b, fit = self.mesh(a), self.mesh(b), self._fit(a, b)
        if not fit.worn:
            return dict.fromkeys((a, b), "materials")
        if mesh_a == mesh_b:
            return {}

        def alike(one: Any, other: Any) -> bool:
            if one is None or other is None:
                return False
            if not isinstance(one, np.ndarray):
                return bool(one == other)
            return (
                fit.corners is None
                and np.shape(one) == np.shape(other)
                and np.allclose(one, other, rtol=1e-6, atol=1e-4)
            )

        held = {a: self._carried(a, mesh_a), b: self._carried(b, mesh_b)}
        for word in dict.fromkeys([*held[a], *held[b]]):
            both = held[a].get(word), held[b].get(word)
            if not alike(*both):
                return {node: self._said(word, *both) for node in held if word in held[node]}
        return {}

    def _fit(self, a: Any, b: Any) -> Optional[_Fit]:
        """How the mesh node *a* draws lies on *b*'s (:meth:`_mesh_fit`); each face on one
        that wears the same where :attr:`require_same_material`, and it lies so in any
        way."""
        import numpy as np

        meshes = self.mesh(a), self.mesh(b)
        fit = self._mesh_fit(*meshes)
        if fit is None or not self.require_same_material:
            return fit
        if (*meshes, a, b) not in self._fits:
            worn = self._face_materials(a, meshes[0]), self._face_materials(b, meshes[1])
            if not np.array_equal(worn[0], fit.of(fit.faces, worn[1])):
                found = None
                if meshes[0] != meshes[1] and np.array_equal(*map(np.sort, worn)):
                    found = self._read_alike(*meshes, worn)
                fit = found or fit._replace(worn=False)
            self._fits[(*meshes, a, b)] = fit
        return self._fits[(*meshes, a, b)]

    def _mesh_fit(self, a: Any, b: Any) -> Optional[_Fit]:
        """How mesh *a* lies on mesh *b*, or ``None`` where it does not, whatever their UVs
        and however they shade; alike in both, where it lies so in any way."""
        if a is None or b is None:
            return None
        if (a, b) not in self._fits:
            fit = _Fit() if a == b else self._compare(a, b)
            if fit and self.check_uvs and self._are_uvs_identical(a, b):
                if not (fit.shaded and self._are_uvs_identical(a, b, fit)):
                    fit = self._read_alike(a, b) or fit
            self._fits[a, b] = fit
        return self._fits[a, b]

    def _compare(self, a: Any, b: Any) -> Optional[_Fit]:
        """The body of :meth:`_mesh_fit`, for two meshes."""
        numbered = self._numbered_alike(a, b, self._object_points(a), self.tolerance)
        if numbered and self._shaded_alike(a, b, _Fit()):
            return _Fit()  # a plain copy, as most are
        if not self._reach_alike(a, b):
            self._note("%s and %s are of other shapes", a, b)
            return None
        return self._found(a, b)

    def _reach_alike(self, a: Any, b: Any) -> bool:
        """Whether as many corners of mesh *a* are as far from its middle, and from the next,
        as of mesh *b*'s, which no turn changes: so where the one lies on the other
        (:meth:`_twins`), and asked in a moment, where to look for the turn takes long."""
        (size_a, away_a), (size_b, away_b) = map(self._reach, (a, b))
        if away_a.shape != away_b.shape:
            return False
        sizes = [1.0]  # as they lie, whatever size may match
        if self.scale_tolerance > 0 and size_a > 1e-12:
            sizes.append(size_b / size_a)
        # A corner may be off by the tolerance, and so may the middle, or the next one.
        return any(
            abs(away_a * size - away_b).max(initial=0.0)
            <= 2 * self.tolerance * max(1.0, size) * (1 + 1e-6) + 1e-9
            for size in sizes
        )

    def _found(self, a: Any, b: Any) -> Optional[_Fit]:
        """How mesh *a* lies on mesh *b* once turned, or numbered otherwise."""
        import numpy as np

        def match(*normals: Optional["np.ndarray"]) -> Tuple[bool, Any]:
            return PointCloud.match_clouds(
                self._object_points(a),
                self._object_points(b),
                tolerance=self.tolerance,
                scale_tolerance=self.scale_tolerance,
                normals_a=normals[0],
                normals_b=normals[1],
                normal_threshold=self.NORMAL_AGREEMENT_THRESHOLD,
            )

        matched, flat = match(*map(self._vertex_normals, (a, b)))
        if not matched:  # what a face of next to no width says may be why
            weights = [
                np.minimum(self._corner_widths(mesh) / max(self.tolerance, 1e-12), 1.0)
                for mesh in (a, b)
            ]
            if any((weight < 1).any() for weight in weights):
                matched, flat = match(*map(self._vertex_normals, (a, b), weights))
        if not matched:
            self._note("No geometric match for %s and %s", a, b)
            return None
        rows = None if flat is None else np.reshape(flat, (4, 4))
        fit = self._twins(a, b, rows)
        if fit is None:
            self._note("%s and %s have other faces", a, b)
        elif not self._shaded_alike(a, b, fit):
            self._note("%s and %s shade otherwise", a, b)
            fit = fit._replace(shaded=False)
        return fit

    def _read_alike(
        self, a: Any, b: Any, worn: Optional[Tuple["np.ndarray", "np.ndarray"]] = None
    ) -> Optional[_Fit]:
        """How mesh *a* lies on mesh *b* with every corner on one that reads the same UV
        (:attr:`check_uvs`) and shades alike, and every face on one that has the same of
        what the two have *worn*; or ``None``. A symmetric body lies on another in many
        ways, and where the two are numbered otherwise the first one found is any of them.

        One face tells: *a*'s that the fewest others are like, by their UVs, what they
        wear, their size and distance from the middle, the largest of those, laid on each
        of *b*'s like it.
        """
        import numpy as np

        by_uvs = self.check_uvs and bool(self._mesh_uvs(a))
        if not (by_uvs or worn):
            return None
        names, marked = np.zeros((2, len(self._mesh_faces(a)[0]))), 0
        if worn:
            _, names, many = np.unique(
                np.concatenate(worn), return_inverse=True, return_counts=True
            )
            names, marked = names.reshape(2, -1), many.argmin()

        def told(mesh: Any, wears: "np.ndarray") -> Tuple["np.ndarray", ...]:
            """Where each face starts, the UV of each corner, and what each face is like: the
            middle of its UVs, what it wears, its count, its size and its distance from the
            middle and from that of the faces in what the fewest wear, those as parts of the
            mesh's size."""
            count, vertices = self._mesh_faces(mesh)
            uvs = np.zeros((len(vertices), 2))
            if by_uvs:
                uvs, _ = next(iter(self._mesh_uvs(mesh).values()))
            points = self._object_points(mesh)[vertices]
            points, face = points - points.mean(axis=0), np.repeat(np.arange(len(count)), count)

            def mean(values: "np.ndarray") -> "np.ndarray":
                columns = [np.bincount(face, column, len(count)) for column in values.T]
                return np.stack(columns, axis=1) / np.maximum(count, 1)[:, None]

            size = np.sqrt(mean((points - mean(points)[face]) ** 2).sum(axis=1))
            mark = points[(wears == marked)[face]].mean(axis=0)
            away = [np.linalg.norm(mean(points) - at, axis=1) for at in (0, mark)]
            sizes = np.c_[size, away[0], away[1]] / (self._reach(mesh)[0] or 1.0)
            return np.cumsum(count) - count, uvs, np.c_[mean(uvs), wears, count, sizes]

        (starts_a, uvs_a, like_a), (starts_b, uvs_b, like_b) = map(told, (a, b), names)
        points_a, points_b = (
            self._object_points(mesh)[self._mesh_faces(mesh)[1]] for mesh in (a, b)
        )

        def laid(corners: "np.ndarray", others: "np.ndarray") -> Optional["np.ndarray"]:
            """The transform that lays *corners* of *a* on *others* of *b*."""
            source, target = points_a[corners], points_b[others]
            found = MathUtils.fit_similarity(source, target)
            if found is None:
                return None
            rows = np.eye(4)
            rows[:3, :3] = np.transpose(found[1]) * (found[0] if self.scale_tolerance > 0 else 1)
            rows[3, :3] = target.mean(axis=0) - source.mean(axis=0) @ rows[:3, :3]
            return rows

        near = max(self.uv_tolerance, 1e-6)
        apart = 4 * self.tolerance / (self._reach(a)[0] or 1.0) + 1e-5
        kinds = np.round(like_a / (10 * near, 10 * near, 1, 1, 0.01, 0.01, 0.01))
        _, kind, many = np.unique(kinds, axis=0, return_inverse=True, return_counts=True)
        many = np.where(np.isnan(like_a).any(axis=1), len(many) + 1, many[kind.ravel()])
        first = np.lexsort((-like_a[:, 4], many))[0]
        count = int(like_a[first, 3])
        corners = starts_a[first] + np.arange(count)
        within = abs(like_b - like_a[first]) <= (near, near, 0, 0, apart, apart, apart)
        for face in np.flatnonzero(within.all(axis=1)):
            for turn in range(count):
                others = starts_b[face] + (np.arange(count) + turn) % count
                if not abs(uvs_a[corners] - uvs_b[others]).max() <= near:
                    continue
                rows = laid(corners, others)
                fit = None if rows is None else self._twins(a, b, rows)
                if fit is None:
                    continue
                every = np.arange(len(points_a))
                fit = fit._replace(rows=laid(every, fit.of(fit.corners, every)))  # by them all
                if not np.array_equal(names[0], fit.of(fit.faces, names[1])):
                    continue
                if by_uvs and not self._are_uvs_identical(a, b, fit):
                    continue
                if self._shaded_alike(a, b, fit):
                    return fit
        return None

    def _numbered_alike(self, a: Any, b: Any, points: "np.ndarray", near: float) -> bool:
        """Whether each vertex of mesh *a*, laid at *points*, is within *near* of the one
        of that number in *b*, and the same ones make each face."""
        import numpy as np

        (count_a, corners_a), (count_b, corners_b) = map(self._mesh_faces, (a, b))
        others = self._object_points(b)
        return bool(
            len(points) == len(others)
            and np.array_equal(count_a, count_b)
            and np.array_equal(corners_a, corners_b)
            and np.linalg.norm(points - others, axis=1).max() <= near
        )

    def _shaded_alike(self, a: Any, b: Any, fit: _Fit) -> bool:
        """Whether each corner of mesh *a* looks the way its twin in *b* does. One of a face
        so narrow that what the points of the two are off could turn it farther than may be
        looks no way, nor does one that has that one's normal with it."""
        import numpy as np

        normals_a, normals_b = map(self._object_normals, (a, b))
        if normals_a is None or normals_b is None:
            return True
        rows = np.eye(4) if fit.rows is None else fit.rows
        size = np.cbrt(np.linalg.det(rows[:3, :3]))
        normals_b = fit.of(fit.corners, normals_b)
        laid = normals_a if fit.rows is None else normals_a @ rows[:3, :3] / size
        dots = np.einsum("ij,ij->i", laid, normals_b)
        unlike = np.any(normals_a, axis=1) & np.any(normals_b, axis=1)
        unlike &= dots < self.CORNER_AGREEMENT_THRESHOLD
        if not unlike.any():
            return True

        (count, corners_a), (_, corners_b) = map(self._mesh_faces, (a, b))
        corners_b = fit.of(fit.corners, corners_b)
        points_a, points_b = map(self._object_points, (a, b))
        off = points_a[corners_a] @ rows[:3, :3] + rows[3, :3] - points_b[corners_b]
        rounded = np.finfo(np.float32).eps * max(abs(points_a).max(), abs(points_b).max())
        face, most = np.repeat(np.arange(len(count)), count), np.zeros(len(count))
        np.maximum.at(most, face, np.linalg.norm(off, axis=1) + rounded)
        # Each of a face's two sides may be off, the one up and the other down.
        least = self.CORNER_AGREEMENT_THRESHOLD
        needed = (2 * most / np.sqrt(1 / least**2 - 1))[face]
        wide_a = self._corner_widths(a) * size
        wide_b = fit.of(fit.corners, self._corner_widths(b))
        for wide, at, own in (
            (wide_a, corners_a, normals_a),
            (wide_b, corners_b, normals_b),
        ):
            if unlike.any():
                firm = (wide > needed).astype(float)
                unlike &= self._least_of_one(at, own, firm) > 0
        return not unlike.any()

    def _twins(self, a: Any, b: Any, rows: Optional["np.ndarray"]) -> Optional[_Fit]:
        """Mesh *a* laid on mesh *b* by *rows*: which face and corner of *b* each of *a*'s
        lies on, or ``None`` where one lies on none.

        Copies number them alike, as a rule. Where they do not, a face is found by its
        middle, its size and the way it looks, and its corners go around from the nearest.
        """
        import numpy as np

        points_a, points_b = map(self._object_points, (a, b))
        (count_a, corners_a), (count_b, corners_b) = map(self._mesh_faces, (a, b))
        if len(count_a) != len(count_b) or len(corners_a) != len(corners_b):
            return None
        near = self.tolerance
        if rows is not None:
            points_a = points_a @ rows[:3, :3] + rows[3, :3]
            near *= max(1.0, np.cbrt(abs(np.linalg.det(rows[:3, :3]))))
        near = near * (1 + 1e-6) + 1e-9
        if self._numbered_alike(a, b, points_a, near):
            return _Fit(rows)
        if not len(count_a):
            return None

        apart = float(np.ptp(points_b, axis=0).max()) + 1.0

        def told(points: "np.ndarray", count: "np.ndarray", corners: "np.ndarray"):
            """Where each face starts, and what finds it, all lengths: its middle, the way it
            looks (as long as it is large; nothing where it has no area), its size, and
            its count, *apart* for each corner."""
            held = points[corners]
            face = np.repeat(np.arange(len(count)), count)
            starts = np.cumsum(count) - count
            middle = np.stack(
                [np.bincount(face, held[:, i], len(count)) for i in range(3)], axis=1
            ) / np.maximum(count, 1)[:, None]
            around = held - middle[face]
            turned = np.cross(around, around[self._next_corners(count)])
            squares = np.bincount(face, (around**2).sum(axis=1), len(count))
            large = np.sqrt(squares / np.maximum(count, 1))
            looks = np.stack(
                [np.bincount(face, turned[:, i], len(count)) for i in range(3)], axis=1
            ) / np.maximum(large * count, 1e-30)[:, None]
            return starts, np.c_[middle, looks, large, count * apart]

        starts_a, told_a = told(points_a, count_a, corners_a)
        starts_b, told_b = told(points_b, count_b, corners_b)
        faces = PointCloud.nn_query(told_b, told_a)[1][:, 0]
        if len(np.unique(faces)) != len(faces):  # some coincide
            faces = self._in_turn(told_a, told_b, 4 * near)
            if faces is None:
                return None

        corners = np.empty(len(corners_a), dtype=int)
        for many in np.unique(count_a[count_a > 0]):  # the faces of as many corners
            at = np.flatnonzero(count_a == many)
            here = starts_a[at, None] + np.arange(many)
            there = starts_b[faces[at], None] + np.arange(many)
            laid, on = points_a[corners_a[here]], points_b[corners_b[there]]
            least = np.full(len(at), np.inf)
            for turn in range(many):
                apart = np.linalg.norm(laid - np.roll(on, -turn, axis=1), axis=2).max(axis=1)
                nearer = apart < least
                least[nearer] = apart[nearer]
                corners[here[nearer]] = np.roll(there[nearer], -turn, axis=1)
            if least.max() > near:
                return None
        return _Fit(rows, faces, corners)

    @staticmethod
    def _in_turn(
        told_a: "np.ndarray", told_b: "np.ndarray", near: float
    ) -> Optional["np.ndarray"]:
        """The row of *told_b* for each of *told_a*'s, one to one, where several of either
        are within *near* of each other: those are paired in the order they stand in.
        ``None`` where the two have not as many of each."""
        import numpy as np

        def first(told: "np.ndarray") -> "np.ndarray":
            """The first of *told_b*'s rows that each is near."""
            count = 4
            while True:
                count = min(count, len(told_b))
                away, found = PointCloud.nn_query(told_b, told, k=count)
                if count == len(told_b) or away[:, -1].min() > near:
                    return np.where(away <= near, found, len(told_b)).min(axis=1)
                count *= 4

        first_a, first_b = first(told_a), first(told_b)
        order_a, order_b = (np.argsort(at, kind="stable") for at in (first_a, first_b))
        if not np.array_equal(first_a[order_a], first_b[order_b]):
            return None
        rows = np.empty(len(told_a), dtype=int)
        rows[order_a] = order_b
        return rows

    def _are_uvs_identical(self, a: Any, b: Any, fit: Optional[_Fit] = None) -> bool:
        """Whether two meshes have the same UV sets, the same one first, with the same UV at
        each corner. With no *fit*, whether they may: as many near each U and each V, which
        is asked of two in a moment."""
        import numpy as np

        uvs_a, uvs_b = map(self._mesh_uvs, (a, b))
        if uvs_a.keys() != uvs_b.keys() or [*uvs_a][:1] != [*uvs_b][:1]:
            return False

        def alike(one: "np.ndarray", other: "np.ndarray") -> bool:
            return one.shape == other.shape and np.allclose(
                one, other, atol=self.uv_tolerance, equal_nan=True
            )

        if fit is None:
            return all(alike(uvs_a[name][1], uvs_b[name][1]) for name in uvs_a)
        return all(
            alike(uvs, fit.of(fit.corners, uvs_b[name][0])) for name, (uvs, _) in uvs_a.items()
        )

    def are_meshes_identical_with_transform(
        self, a: Any, b: Any, matrix: Any
    ) -> bool:
        """Whether *a* and *b* draw the same (:meth:`are_meshes_identical`) and *a*'s
        mesh, placed in its parent and then moved by *matrix* (the host's; ``None`` moves
        nothing), lies on *b*'s, placed in its own."""
        if not self.are_meshes_identical(a, b)[0]:
            return False

        def placed(node: Any) -> "np.ndarray":
            rows = self.HOST.local_rows(node)
            if node is a and matrix is not None:
                rows = rows @ self.HOST.rows(matrix)
            return self._object_points(self.mesh(node)) @ rows[:3, :3] + rows[3, :3]

        distances, _ = PointCloud.nn_query(placed(b), placed(a), k=1)
        return bool(distances.max() <= self.tolerance)

    # ------------------------------------------------------------------ two hierarchies
    def are_hierarchies_identical(
        self,
        a: Any,
        b: Any,
        expected_transform: Any = None,
        is_root: bool = False,
    ) -> Tuple[bool, Any]:
        """Whether *a* and *b* and everything beneath them are the same, one transform
        laying every mesh of one on its twin in the other.

        Parameters:
            expected_transform: The transform (the host's matrix) their parents matched
                under, which they must match under too.
            is_root: They are the two hierarchies' roots, which stand apart: their own
                places are not compared.

        Returns:
            ``(identical, transform)``, as :meth:`are_meshes_identical`.
        """
        mesh = self.mesh(a) is not None
        if self._kind(a) != self._kind(b) or mesh != (self.mesh(b) is not None):
            return False, None

        transform = expected_transform
        determined = transform is not None
        if mesh and not determined:
            same, transform = self.are_meshes_identical(a, b)
            if not same:
                return False, None
            determined = True
            if is_root:
                mesh = False  # placed apart
        if mesh and not self.are_meshes_identical_with_transform(a, b, transform):
            self._note("The transform does not lay %s on %s", a, b)
            return False, None

        children_a, children_b = map(self._ordered_children, (a, b))
        if len(children_a) != len(children_b):
            return False, None

        matched: List[Tuple[Any, Any]] = []
        for (child_a, offset_a), (child_b, offset_b) in zip(children_a, children_b):
            if self.scale_tolerance <= 0:
                apart = math.hypot(*offset_a) - math.hypot(*offset_b)
                if abs(apart) > self.tolerance:
                    return False, None

            same, found = self.are_hierarchies_identical(child_a, child_b, transform)
            if same and not determined:
                transform, determined = found, True
            elif same and transform is None and found is not None:
                # What came before matched as it lay; this one needs a turn. One turn
                # must fit them all.
                if not self._all_match(matched, found):
                    return False, None
                transform = found
            elif not same:
                # The transform so far may be one of several a symmetric mesh allows.
                if not determined:
                    return False, None
                same, found = self.are_hierarchies_identical(child_a, child_b)
                if not same or found is None or not self._all_match(matched, found):
                    return False, None
                transform = found
            matched.append((child_a, child_b))

        if self.scale_tolerance <= 0:  # the children stand to each other alike
            for i, (_, first_a) in enumerate(children_a):
                for j in range(i + 1, len(children_a)):
                    apart_a = math.dist(first_a, children_a[j][1])
                    apart_b = math.dist(children_b[i][1], children_b[j][1])
                    if abs(apart_a - apart_b) > self.tolerance:
                        return False, None

        return True, transform

    def _all_match(self, pairs: List[Tuple[Any, Any]], transform: Any) -> bool:
        """Whether every pair matches under *transform*."""
        return all(
            self.are_hierarchies_identical(a, b, transform)[0] for a, b in pairs
        )

    def _ordered_children(self, node: Any) -> List[Tuple[Any, Sequence[float]]]:
        """*node*'s children and where each stands in it, in the order two copies pair
        them in: by distance (unless copies may differ in size), then by counts."""

        def rank(child: Any, offset: Sequence[float]) -> Tuple:
            mesh = self.mesh(child)
            counts = (0, 0, 0) if mesh is None else self._mesh_counts(mesh)
            if self.scale_tolerance > 0:
                return 0.0, counts
            return round(math.hypot(*offset), 3), counts

        children = [(c, tuple(self.HOST.offset(c))) for c in self.HOST.children(node)]
        return sorted(children, key=lambda child: rank(*child))

    def mesh_pairs(self, a: Any, b: Any) -> Iterator[Tuple[Any, Any, Any]]:
        """Each node of *a*'s hierarchy that draws a mesh with its twin in *b*'s, two that
        :meth:`are_hierarchies_identical`, and the transform that lays the first's mesh
        on the second's (as :meth:`lay_on`)."""
        if self.mesh(a) is not None:
            yield a, b, self.lay_on(a, b)[1]
        for (child_a, _), (child_b, _) in zip(*map(self._ordered_children, (a, b))):
            yield from self.mesh_pairs(child_a, child_b)

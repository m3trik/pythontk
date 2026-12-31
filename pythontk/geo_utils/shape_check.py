# !/usr/bin/python
# coding=utf-8
"""``ShapeCheck``: whether a changed mesh still has the shape of the one it was made from.

A tool that reduces, remeshes, straightens, smooths, converts or repairs a mesh asks the same
question of its result, and an answer that is wrong makes the tool wrong. This is the one place it
is answered. The two meshes need no vertex or face in common, only the same space:

- **Stray**: the farthest any point of either surface lies from the other, both ways, and where.
  Not the farthest of some samples, which can miss a thin spike or read a sag short: each triangle
  is given a ceiling no point of it can pass, and is cut up until every ceiling is within
  *precision* of the farthest point measured. The true answer lies between the two numbers reported.
- **Turned over**: the faces that lie on the original's surface and face against it: a patch wound
  the other way, a face folded over its neighbor, a shell turned inside out. A thin wall that
  slipped, moved or was cut so coarsely that it lies nearer where its other side was is not one.
- **Collapsed**: the faces left with no width, which no renderer shows and no baker reads.
- **Parts lost**: the original's separate shells (a bolt, a wiper) of which nothing is left but
  what stands beside them, however small a share of the mesh they are.
- **Parts thinned**: the original's separate shells that lost more of their silhouette than they may
  (:class:`~pythontk.geo_utils.surface_parts.SurfaceParts`): what a small part has left to see. A rod
  squashed to a line has strayed by its own radius, nothing of a ceiling's size, and is gone from the
  picture. Read where a limit is stated.
- **Holes opened, holes filled**: the open borders one mesh has and the other does not, a tear that
  runs in from an open border among them.

Each is held to a limit of the caller's (:class:`ShapeLimits`), and what passes one is an
:class:`~pythontk.core_utils.operation_catalog.outcome.Issue`. Plain values in and out: a host
reads its meshes into it.

What it does not say: whether UVs, normals or materials survived; whether one of two shells that
lie exactly on each other was removed, since the surface is still there; and, of two open sheets
nearer each other than the mesh strayed, which one was lost or turned.

Prior art: the "max deviation" is the two-sided Hausdorff distance, its ceilings those of branch and
bound (Tang 2009, Kang 2018, Sacht and Jacobson 2024). CGAL's and ``libigl``'s are compiled, and
under licenses or in packages no host ships; PyMeshLab's (``MeshOps.compare``) samples, so it reads
short, and is a GPL extra. The other questions have no ready answer between meshes of different
topology.
"""

import math
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.core_utils.operation_catalog.outcome import Issue
from pythontk.geo_utils.polyline import Polyline
from pythontk.geo_utils.surface_parts import SurfaceParts
from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.triangle_tree import NearestTriangles, TriangleTree

Point = Tuple[float, float, float]


class ShapeLimits(NamedTuple):
    """The most of each fault a changed mesh may have and still hold its shape.

    ``None`` leaves a fault unread, which costs nothing; ``math.inf`` reads it and lets any amount
    pass.
    """

    #: How far either surface may lie from the other, in percent of the original's size (its box's
    #: diagonal). 2: a level of detail that keeps within it reads as the same object where it is shown.
    stray: Optional[float] = 2.0
    #: Faces turned over.
    turned: Optional[float] = 0
    #: Faces left with no width, past as many as the original has.
    collapsed: Optional[float] = 0
    #: Parts lost.
    lost: Optional[float] = 0
    #: Holes opened.
    opened: Optional[float] = 0
    #: Holes filled. Unread by default: a lighter mesh closes its smallest.
    filled: Optional[float] = None
    #: The most any one part may lose of its silhouette, in percent of it. Unread by default. 25: a
    #: cylinder cut to a square one passes, a triangular one of its width does not.
    thinned: Optional[float] = None


class ShapeStray(NamedTuple):
    """How far one surface lies from the other at the farthest."""

    #: The farthest point measured, in percent of the original's size.
    percent: float
    #: What no point passes, in the same percent: the true farthest is between the two.
    ceiling: float
    #: Where that point is, and the point of the other surface nearest it; ``None`` with no surface.
    at: Optional[Point]
    nearest: Optional[Point]
    #: The faces with a point past the limit.
    faces: List[int]
    #: Whether the two were brought as near each other as asked. ``False`` where so much surface runs
    #: so alike that the search was given up: the ceiling is then what a limit is held to.
    settled: bool = True


class ShapePart(NamedTuple):
    """A shell of the original's own."""

    faces: List[int]
    center: Point
    #: Its box's diagonal, in percent of the original's.
    percent: float
    #: How much of its silhouette is left, in percent of it.
    kept: float = 0.0


class ShapeHole(NamedTuple):
    """One open border."""

    #: Its edges, each two vertex numbers of the mesh it is in.
    edges: List[Tuple[int, int]]
    center: Point
    #: Its length, in the meshes' own units.
    length: float


class ShapeReport(NamedTuple):
    """What :meth:`ShapeCheck.compare` read. A fault whose limit is ``None`` is ``None``."""

    #: The original's size: its box's diagonal, which every percent is of.
    size: float
    limits: ShapeLimits
    #: The changed surface from the original's: what was added (a spike, a face across a hollow).
    #: Its faces are the changed mesh's.
    outward: Optional[ShapeStray]
    #: The original's surface from the changed one: what was lost. Its faces are the original's.
    inward: Optional[ShapeStray]
    #: Faces of the changed mesh.
    turned: Optional[List[int]]
    #: Faces of the changed mesh, and how many the original has.
    collapsed: Optional[List[int]]
    collapsed_before: int
    #: Parts of the original.
    lost: Optional[List[ShapePart]]
    #: Holes in the changed mesh.
    opened: Optional[List[ShapeHole]]
    #: Holes in the original: its open borders the changed mesh has none like. A loose sheet that lay
    #: exactly in another surface leaves one, too, when it goes.
    filled: Optional[List[ShapeHole]]
    #: Faces of the changed mesh with a corner that is no finite number: they fail any limits.
    broken: List[int]
    #: Parts of the original that lost more of their silhouette than the limit, those that are gone
    #: among them.
    thinned: Optional[List[ShapePart]] = None

    @property
    def stray(self) -> Optional[float]:
        """The farthest point measured either way, in percent of the original's size."""
        return (
            None
            if self.outward is None
            else max(self.outward.percent, self.inward.percent)
        )

    @property
    def ceiling(self) -> Optional[float]:
        """What no point of either surface passes, in the same percent."""
        return (
            None
            if self.outward is None
            else max(self.outward.ceiling, self.inward.ceiling)
        )

    @property
    def ok(self) -> bool:
        """Whether nothing passes its limit."""
        return not self.issues

    @property
    def issues(self) -> List[Issue]:
        """Each fault past its limit, its code one of ``shape.broken``, ``shape.strayed``,
        ``shape.turned``, ``shape.collapsed``, ``shape.lost``, ``shape.thinned``, ``shape.opened``,
        ``shape.filled``."""
        found = []

        def add(code: str, message: str) -> None:
            found.append(Issue(code=f"shape.{code}", message=message))

        def said(point: Optional[Point]) -> str:
            return f" at ({', '.join(f'{v:.4g}' for v in point)})" if point else ""

        def count(items: Sequence, one: str, many: str) -> str:
            return f"{len(items):,} {one if len(items) == 1 else many}"

        if self.broken:
            add(
                "broken",
                f"{count(self.broken, 'face has', 'faces have')} a corner that is no finite number.",
            )
        if self.stray is not None:
            out = self.outward.percent >= self.inward.percent
            worst, limit = self.outward if out else self.inward, self.limits.stray
            unknown = [
                way
                for way in (self.outward, self.inward)
                if not way.settled and way.ceiling > limit
            ]
            if not math.isfinite(worst.percent):
                if limit < math.inf:
                    add("strayed", "The changed mesh has no surface.")
            elif worst.percent > limit:
                what = (
                    "The changed surface lies" if out else "The original's surface lies"
                )
                add(
                    "strayed",
                    f"{what} {worst.percent:.3g}% of its size away{said(worst.at)}, past {limit:g}%.",
                )
            elif unknown:
                most = max(way.ceiling for way in unknown)
                add(
                    "strayed",
                    f"The surfaces are too dense to say they stay within {limit:g}%: up to {most:.3g}% is possible.",
                )
        if self.turned is not None and len(self.turned) > self.limits.turned:
            add("turned", f"{count(self.turned, 'face is', 'faces are')} turned over.")
        if (
            self.collapsed is not None
            and len(self.collapsed) - self.collapsed_before > self.limits.collapsed
        ):
            add(
                "collapsed",
                f"{count(self.collapsed, 'face has', 'faces have')} no width ({self.collapsed_before:,} before).",
            )
        if self.lost is not None and len(self.lost) > self.limits.lost:
            big = max(self.lost, key=lambda part: part.percent)
            add(
                "lost",
                f"{count(self.lost, 'part is', 'parts are')} gone, the largest{said(big.center)}.",
            )
        if self.thinned:
            least = min(self.thinned, key=lambda part: part.kept)
            add(
                "thinned",
                f"{count(self.thinned, 'part keeps', 'parts keep')} less than {100 - self.limits.thinned:g}% of "
                f"the silhouette it had, the least {least.kept:.0f}%{said(least.center)}.",
            )
        for name, holes, verb in (
            ("opened", self.opened, "opened"),
            ("filled", self.filled, "was filled"),
        ):
            if holes is not None and len(holes) > getattr(self.limits, name):
                big = max(holes, key=lambda hole: hole.length)
                verb = verb if len(holes) == 1 else verb.replace("was", "were")
                add(
                    name,
                    f"{count(holes, 'hole', 'holes')} {verb}, the longest{said(big.center)}.",
                )
        return found


class _Links(NamedTuple):
    """How a mesh's triangles hang together (:attr:`_Surface.links`)."""

    #: The triangles (rows) on either side of each edge.
    pairs: np.ndarray
    #: Whether both run along it the same way: wound against each other.
    along: np.ndarray
    #: The edges with one side only: ``(triangle row, first corner, second corner)``.
    border: np.ndarray
    #: The number of every vertex, those doubled along an open edge sharing one.
    welded: np.ndarray


class _Groups(NamedTuple):
    """A mesh's triangles in groups (:attr:`_Surface.groups`)."""

    #: The group each solid triangle is of.
    of: np.ndarray
    #: Each group's box, as a row: the low corner, then the high.
    boxes: np.ndarray
    #: The volume it closes in, below 0 where it faces inward; 0 for one that is open.
    volume: np.ndarray


class _Surface:
    """One mesh as the checks read it: in units of the original's size, about its middle."""

    def __init__(self, points, faces, of_face=None, like: Optional["_Surface"] = None):
        given = np.asarray(points, dtype=float)
        given = given.reshape(len(given), -1)[:, :3] if len(given) else np.empty((0, 3))
        if given.shape[1] < 3:
            raise ValueError(
                f"A vertex is three numbers (x, y, z), not {given.shape[1]}."
            )
        rows, owner = self._triangles(given, faces, of_face)
        whole = (
            np.isfinite(given[rows]).all(axis=(1, 2))
            if len(rows)
            else np.zeros(0, dtype=bool)
        )
        #: Faces with a corner that is no finite number: no part of any surface.
        self.broken = sorted(set(owner[~whole].tolist()))
        self.rows, self.owner = rows[whole], owner[whole]
        used = given[self.rows.reshape(-1)]
        if like is None:
            low, high = (
                (used.min(0), used.max(0)) if len(used) else (np.zeros(3), np.zeros(3))
            )
            self.middle, self.size = (low + high) / 2, float(np.linalg.norm(high - low))
            #: The farthest a coordinate of the original stands from the origin, in its sizes.
            self.extent = (
                float(np.abs(used).max()) / self.size if self.size > 0 else 0.0
            )
        else:
            self.middle, self.size, self.extent = like.middle, like.size, like.extent
        if not self.size > 0:
            return
        self.points = (given - self.middle) / self.size
        #: Closer than this two points are one. Applications keep a mesh in single precision, about
        #: its own origin; where it was placed in the world in single precision too (its numbers
        #: are all such), how far out it stands costs it more.
        with np.errstate(over="ignore"):
            single = bool((used == used.astype(np.float32)).all())
        self.tolerance = (
            4 * 2.0**-23 * max(1.0, self.extent if single else self.extent * 2.0**-29)
        )
        corners = self.points[self.rows]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        twice = np.linalg.norm(cross, axis=1)
        longest = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2).max(
            axis=1, initial=0.0
        )
        #: The triangles that have a width, by row: the surface.
        self.solid = np.flatnonzero(twice > self.tolerance * longest)
        self.normals = cross[self.solid] / twice[self.solid, None]
        self.areas = twice[self.solid] / 2
        self.corners = corners[self.solid]
        #: A face with one triangle of some width has one (a corner midway along an edge costs a
        #: face nothing).
        self.collapsed = sorted(
            set(self.owner.tolist()) - set(self.owner[self.solid].tolist())
        )
        self._tree = self._links = self._groups = self._seen = None

    @staticmethod
    def _triangles(points, faces, of_face) -> Tuple[np.ndarray, np.ndarray]:
        """*faces* as triangles, and the face each is of."""
        if (
            not isinstance(faces, np.ndarray)
            or (faces.ndim == 2 and faces.shape[1] != 3)
            or faces.dtype == object
        ):
            faces = list(faces)
            sides = {len(face) if hasattr(face, "__len__") else 0 for face in faces}
            if sides - {0, 3}:
                if of_face is not None:
                    raise ValueError(
                        "of_face names the face of each triangle: these faces are not triangles."
                    )
                return _Surface._cut(points, faces)
        rows = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        owner = (
            np.arange(len(rows), dtype=np.int64)
            if of_face is None
            else np.asarray(of_face, dtype=np.int64).reshape(-1)
        )
        if len(owner) != len(rows):
            raise ValueError(
                f"of_face names the face of each triangle: {len(owner)} for {len(rows)}."
            )
        if len(rows) and rows.min() < 0:
            raise IndexError(f"A face names vertex {rows.min()}.")
        return rows, owner

    @staticmethod
    def _cut(points, faces) -> Tuple[np.ndarray, np.ndarray]:
        """Polygons cut into triangles, each from its first corner where that covers it."""
        rows, owner = [], []
        for index, face in enumerate(faces):
            face = [int(v) for v in face]
            if min(face, default=0) < 0:
                raise IndexError(f"Face {index} names vertex {min(face)}.")
            face += (face or [0])[:1] * (
                3 - len(face)
            )  # fewer than three corners: a face with no width
            outline = points[face]
            if len(face) > 3 and np.isfinite(outline).all():
                cut = Polyline.triangulate(outline.tolist())
            else:
                cut = [(0, k, k + 1) for k in range(1, len(face) - 1)]
            rows += [[face[a], face[b], face[c]] for a, b, c in cut]
            owner += [index] * len(cut)
        return np.array(rows, dtype=np.int64).reshape(-1, 3), np.array(
            owner, dtype=np.int64
        )

    @property
    def tree(self) -> TriangleTree:
        """The surface, to search."""
        if self._tree is None:
            self._tree = TriangleTree(
                self.corners.reshape(-1, 3), np.arange(3 * len(self.corners))
            )
        return self._tree

    def world(self, point) -> Point:
        """A point in the meshes' own space."""
        return tuple((np.asarray(point) * self.size + self.middle).tolist())

    @property
    def links(self) -> _Links:
        """How the triangles hang together. An edge split in two where vertices are doubled (a UV
        seam, as an engine's file has it) is one edge."""
        if self._links is None:
            rows, count = self.rows, len(self.points)
            of_edge = np.repeat(np.arange(len(rows)), 3)
            edges = rows[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
            kept = edges[:, 0] != edges[:, 1]
            of_edge, edges = of_edge[kept], edges[kept]

            def sides(ends, limit):
                """Each edge's number, and how many lie there."""
                key = ends.min(axis=1) * limit + ends.max(axis=1)
                _keys, number, uses = np.unique(
                    key, return_inverse=True, return_counts=True
                )
                return number.reshape(-1), uses

            def pair(number, uses):
                """The edges that lie two and two."""
                two = np.flatnonzero(uses[number] == 2)
                return two[np.argsort(number[two], kind="stable")].reshape(-1, 2)

            number, uses = sides(edges, count)
            own = pair(number, uses)
            loose = np.flatnonzero(uses[number] == 1)
            welded = SurfaceParts.welded(self.points, np.unique(edges[loose]), self.tolerance)
            ends = welded[edges[loose]]
            number, uses = sides(ends, count)
            seam = pair(number, uses)
            along = np.r_[
                edges[own[:, 0], 0] == edges[own[:, 1], 0],
                ends[seam[:, 0], 0] == ends[seam[:, 1], 0],
            ]
            pairs = np.concatenate([own, loose[seam]])
            open_ = loose[(uses[number] == 1) & (ends[:, 0] != ends[:, 1])]
            self._links = _Links(
                of_edge[pairs], along, np.c_[of_edge[open_], edges[open_]], welded
            )
        return self._links

    def parts(self) -> np.ndarray:
        """The shell each solid triangle is of, numbered from 0: what is joined by its vertices, or
        by an edge split where they are doubled."""
        return np.unique(self.shells()[self.rows[self.solid, 0]], return_inverse=True)[
            1
        ].reshape(-1)

    #: A turn that lays no edge or face of a common mesh along the line of sight of :meth:`inside`.
    _TURN = np.linalg.qr([[0.61, 0.33, 0.72], [-0.47, 0.88, 0.05], [0.29, -0.41, 0.86]])[0]
    #: How many pairs of a point and a triangle :meth:`inside` holds at once.
    _PAIRS = 2_000_000

    def inside(
        self, points: np.ndarray, of: np.ndarray, outward: bool = False, own: bool = False
    ) -> np.ndarray:
        """Whether each point is inside a closed shell other than its own (*of*, by :meth:`parts`),
        with *outward* only one whose faces look out, with *own* its own and no other: how often a
        line from it leaves the shell more than it enters."""
        volume, inside = self.groups[1].volume[self.groups[1].of], np.zeros(len(points), dtype=bool)
        closed = np.flatnonzero(volume > 0 if outward else volume != 0)
        if not len(closed) or not len(points):
            return inside
        part = self.parts()[closed]
        same = self._first(self.links.welded)  # both sides of a seam run along one line
        corners = (self.points @ self._TURN)[same[self.rows[self.solid[closed]]]]
        order = np.argsort((points @ self._TURN)[:, 1])
        spots, of = (points @ self._TURN)[order], of[order]
        low, high = corners.min(axis=1), corners.max(axis=1)
        start = np.searchsorted(spots[:, 1], low[:, 1])
        count = np.searchsorted(spots[:, 1], high[:, 1], side="right") - start
        ends, found = np.cumsum(count), []
        cuts = np.searchsorted(ends, np.arange(self._PAIRS, ends[-1], self._PAIRS))
        for some in np.split(np.arange(len(count)), np.unique(cuts)):
            each = count[some]
            face = np.repeat(some, each)
            spot = np.arange(len(face)) + np.repeat(start[some] - (np.cumsum(each) - each), each)
            near = (
                (spots[spot, 2] >= low[face, 2])
                & (spots[spot, 2] <= high[face, 2])
                & (spots[spot, 0] < high[face, 0])
                & ((of[spot] == part[face]) == own)
            )
            face, spot = face[near], spot[near]
            at, left = spots[spot], []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                a, b = corners[face, a, 1:], corners[face, b, 1:]
                # an edge is measured one way for both its triangles, so a line passes one of them
                swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
                a, b = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
                run, to = b - a, at[:, 1:] - a
                left.append((run[:, 0] * to[:, 1] >= run[:, 1] * to[:, 0]) ^ swap)
            hit = (left[0] == left[1]) & (left[1] == left[2])
            face, spot, sign = face[hit], spot[hit], np.where(left[0][hit], 1, -1)
            a, b, c = corners[face].transpose(1, 0, 2)
            ahead = np.einsum("ij,ij->i", np.cross(b - a, c - a), a - spots[spot]) * sign > 0
            found.append(np.c_[spot[ahead], part[face[ahead]], sign[ahead]])
        spot, shell, sign = np.concatenate(found).T
        each, which = np.unique(spot * (part.max() + 1) + shell, return_inverse=True)
        turns = np.bincount(which.reshape(-1), sign, minlength=len(each))
        inside[order[each[turns != 0] // (part.max() + 1)]] = True
        return inside

    @property
    def seen(self) -> Tuple[np.ndarray, np.ndarray]:
        """The part each solid triangle is of (:meth:`parts`), and the silhouette of each part."""
        if self._seen is None:
            part = self.parts()
            self._seen = part, SurfaceParts.silhouettes(self.corners, part)
        return self._seen

    def shells(self) -> np.ndarray:
        """A label for the shell each vertex is of."""
        welded = self.links.welded
        together = [
            self.rows[:, :2],
            self.rows[:, 1:],
            np.c_[np.arange(len(welded)), self._first(welded)],
        ]
        return np.asarray(
            MathUtils.connected_components(len(self.points), np.concatenate(together))
        )

    @property
    def groups(self) -> Tuple[_Groups, _Groups]:
        """The triangles by what is wound one way throughout, and by shell: each cut at another
        kind of fault, so a shell pinched to an edge, or two that touch, is whole in one of them."""
        if self._groups is None:
            links, rows = self.links, self.rows
            one_way = np.asarray(
                MathUtils.connected_components(len(rows), links.pairs[~links.along])
            )
            self._groups = (
                self._grouped(one_way),
                self._grouped(self.shells()[rows[:, 0]]),
            )
        return self._groups

    def _grouped(self, label: np.ndarray) -> _Groups:
        """The solid triangles by their *label* (one for each row), and the volume of each group."""
        found, of = np.unique(label[self.solid], return_inverse=True)
        of, count = of.reshape(-1), len(found)
        boxes = self.boxes(of)
        low, high = boxes[:, :3], boxes[:, 3:]
        reach = np.einsum(
            "ij,ij->i", self.corners[:, 0] - ((low + high) / 2)[of], self.normals
        )
        volume = np.bincount(of, reach * self.areas / 3, minlength=count)
        # A group is closed where its triangles run along each edge as often one way as the other,
        # which holds for more than two at an edge as well.
        ends = self.links.welded[self.rows[:, [0, 1, 1, 2, 2, 0]]].reshape(-1, 2)
        key = ends.min(axis=1) * len(self.points) + ends.max(axis=1)
        _keys, edge = np.unique(key, return_inverse=True)
        number = np.full(int(label.max()) + 1, -1, dtype=np.int64)
        number[found] = np.arange(count)
        group = np.repeat(number[label], 3)
        used = (group >= 0) & (ends[:, 0] != ends[:, 1])
        key = group[used] * len(_keys) + edge.reshape(-1)[used]
        _keys, which, back = np.unique(key, return_index=True, return_inverse=True)
        uneven = (
            np.bincount(
                back.reshape(-1), np.where(ends[used, 0] < ends[used, 1], 1, -1)
            )
            != 0
        )
        volume[group[used][which[uneven]]] = 0.0
        volume[
            np.abs(volume)
            <= self.tolerance * np.bincount(of, self.areas, minlength=count)
        ] = 0.0
        return _Groups(of, boxes, volume)

    def boxes(self, of: np.ndarray) -> np.ndarray:
        """The box of each group of solid triangles (*of*, numbered from 0), as a row: its low
        corner, then its high."""
        low, high = (
            np.full((int(of.max()) + 1, 3), np.inf),
            np.full((int(of.max()) + 1, 3), -np.inf),
        )
        np.minimum.at(low, of, self.corners.min(axis=1))
        np.maximum.at(high, of, self.corners.max(axis=1))
        return np.concatenate([low, high], axis=1)

    def joined(self) -> bool:
        """Whether faces share their vertices, most of them: a vertex number then says which vertex
        it is, where of loose faces it says only the order they were written in."""
        if not len(self.rows):
            return False
        key = np.unique(self.rows * (int(self.owner.max()) + 1) + self.owner[:, None])
        uses = np.bincount(key // (int(self.owner.max()) + 1))
        return bool((uses[uses > 0] > 1).mean() > 0.5)

    @staticmethod
    def _first(labels: np.ndarray) -> np.ndarray:
        """For each entry, the first that has its label."""
        _labels, first, back = np.unique(labels, return_index=True, return_inverse=True)
        return first[back.reshape(-1)]


class _Loops:
    """A mesh's open borders, each a run of edges that hang together."""

    #: The two sides of a tear are nearer each other than this share of how deep it is there.
    _DEEP = 0.5

    def __init__(self, surface: _Surface, without: Sequence[int] = ()):
        self.surface, links = surface, surface.links
        border = links.border[~np.isin(links.border[:, 0], without)]
        self.edges = border[:, 1:]
        self.spots = surface.points[self.edges]
        #: The normal of the triangle each edge is of.
        self.normals = np.zeros((len(surface.rows), 3))
        self.normals[surface.solid] = surface.normals
        self.normals = self.normals[border[:, 0]]
        self._tree = None
        self.reach = np.linalg.norm(self.spots[:, 1] - self.spots[:, 0], axis=1)
        ends = links.welded[self.edges]
        run = np.asarray(MathUtils.connected_components(len(links.welded), ends))[
            ends[:, 0]
        ]
        # Rings that touch at a corner are rings of their own: a new hole may open beside an old one.
        crossing = (
            np.bincount(ends.reshape(-1), minlength=len(links.welded))[ends].max(
                axis=1, initial=0
            )
            > 2
        )
        for number in np.unique(run[crossing]):
            rows = np.flatnonzero(run == number)
            run[rows] = len(links.welded) + rows[self._rings(ends[rows].tolist())]
        labels, loop = np.unique(run, return_inverse=True)
        #: The loop each edge is of.
        self.loop = loop.reshape(-1)
        #: Each loop's length, and its box's diagonal.
        self.length = np.bincount(self.loop, self.reach, minlength=len(labels))
        low, high = (
            np.full((len(labels), 3), np.inf),
            np.full((len(labels), 3), -np.inf),
        )
        for end in (0, 1):
            np.minimum.at(low, self.loop, self.spots[:, end])
            np.maximum.at(high, self.loop, self.spots[:, end])
        self.size = np.linalg.norm(high - low, axis=1)

    @property
    def tree(self) -> TriangleTree:
        """The edges, to search."""
        if self._tree is None:
            ends = np.arange(2 * len(self.spots)).reshape(-1, 2)
            self._tree = TriangleTree(self.spots.reshape(-1, 3), ends[:, [0, 1, 1]])
        return self._tree

    @staticmethod
    def _rings(ends: List[List[int]]) -> List[int]:
        """The ring each edge is of, named by one of its edges: a walk along them, a ring cut off
        each time it comes back to a corner it has passed."""
        at = {}
        for edge, pair in enumerate(ends):
            for corner in pair:
                at.setdefault(corner, []).append(edge)
        ring, used = list(range(len(ends))), [False] * len(ends)
        for first in range(len(ends)):
            if used[first]:
                continue
            corner = ends[first][0]
            corners, path, place = [corner], [], {corner: 0}
            while True:
                while at[corner] and used[at[corner][-1]]:
                    at[corner].pop()
                if not at[corner]:
                    break
                edge = at[corner].pop()
                used[edge] = True
                path.append(edge)
                corner = ends[edge][1] if ends[edge][0] == corner else ends[edge][0]
                if corner in place:
                    since = place[corner]
                    for passed in path[since:]:
                        ring[passed] = edge
                    for passed in corners[since + 1 :]:
                        del place[passed]
                    del path[since:], corners[since + 1 :]
                else:
                    place[corner] = len(corners)
                    corners.append(corner)
            for passed in path:  # a run that ends without closing
                ring[passed] = path[0]
        return ring

    def nearest(
        self, other: "_Loops", share: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The loops that run beside each other, no farther apart than *share* of the smaller's
        size: ``(this one's, the other's, the length of this one that is nearest it)``."""
        along = np.array([1, 3, 5])[:, None] / 6
        points = self.spots[:, None, 0] * (1 - along) + self.spots[:, None, 1] * along
        found = other.tree.nearest(points.reshape(-1, 3))
        mine, theirs = np.repeat(self.loop, 3), other.loop[found.triangles]
        near = found.distances <= share * np.minimum(
            self.size[mine], other.size[theirs]
        )
        pairs, which = np.unique(
            mine[near] * len(other.length) + theirs[near], return_inverse=True
        )
        length = np.bincount(
            which.reshape(-1), np.repeat(self.reach / 3, 3)[near], minlength=len(pairs)
        )
        return pairs // len(other.length), pairs % len(other.length), length

    def gapes(self, number: int) -> bool:
        """Whether a loop has any width: where an edge was cut in two on one side only, its halves
        lie along it, on another face of the same shell, and nothing is open."""
        surface, rows = self.surface, np.flatnonzero(self.loop == number)
        corners = surface.links.welded[surface.rows[surface.solid]]
        shells = surface.shells()
        shell, ends = (
            shells[surface.rows[surface.solid, 0]],
            surface.links.welded[self.edges],
        )
        along = np.array([1, 3, 5])[:, None] / 6
        points = (
            self.spots[rows, None, 0] * (1 - along) + self.spots[rows, None, 1] * along
        )
        own = np.repeat(rows, 3)

        def keep(p, t):
            """The faces of the point's shell, but for its edge's own."""
            its = (
                (corners[t][:, :, None] == ends[own[p]][:, None, :])
                .any(axis=1)
                .all(axis=1)
            )
            return ~its & (shell[t] == shells[self.edges[own[p], 0]])

        beside = surface.tree.nearest(
            points.reshape(-1, 3), within=2 * surface.tolerance, keep=keep
        )
        return bool((beside.triangles < 0).any())

    def torn(
        self, other: "_Loops", onto: _Surface, new: Sequence[int]
    ) -> List[np.ndarray]:
        """The runs of these borders that are the two sides of a tear *other* has none of: a slit
        run in from an open border, or right across. (One that touches none is a loop of its own.)

        A point of one lies on the surface *onto*, far from that mesh's border; the border there is
        where it was; and across the gap, far nearer than that, the surface goes on. A border that
        moved, was cut back or was cut coarser is none of these. The loops *new* are told already."""
        tolerance = self.surface.tolerance + onto.tolerance
        along = np.array([1, 3, 5])[:, None] / 6
        points = (
            self.spots[:, None, 0] * (1 - along) + self.spots[:, None, 1] * along
        ).reshape(-1, 3)
        edge = np.repeat(np.arange(len(self.spots)), 3)
        found = other.tree.nearest(points)
        far = found.distances * self._DEEP
        rows = np.flatnonzero((far > tolerance) & ~np.isin(self.loop[edge], new))
        rows = rows[
            self.tree.nearest(found.spots[rows], within=far[rows]).triangles >= 0
        ]
        rows = rows[onto.tree.nearest(points[rows], within=far[rows]).triangles >= 0]
        if not len(rows):
            return []
        ends = self.surface.links.welded[self.edges]
        way = self.spots[:, 1] - self.spots[:, 0]
        outward = np.cross(way, self.normals)
        outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-300)

        def across(p, t):
            """Whether edge *t* is no neighbor of the point's own, and lies out from it."""
            own = edge[rows[p]]
            apart = (ends[own][:, :, None] != ends[t][:, None, :]).all(axis=(1, 2))
            to = points[rows[p]] - self.spots[t, 0]
            share = np.einsum("ij,ij->i", to, way[t]) / np.maximum(
                np.einsum("ij,ij->i", way[t], way[t]), 1e-300
            )
            gap = np.clip(share, 0, 1)[:, None] * way[t] - to
            out = np.einsum("ij,ij->i", gap, outward[own])
            return apart & (out >= 0.5 * np.linalg.norm(gap, axis=1) - tolerance)

        facing = self.tree.nearest(
            points[rows], within=far[rows], keep=across
        ).triangles
        mine, facing = edge[rows][facing >= 0], facing[facing >= 0]
        # Both sides are the tear's: an edge that faces a border as old as the mesh was cut back to it.
        met = np.isin(facing, mine)
        if not met.any():
            return []
        # One tear: edges that follow each other, and those that face each other across it.
        torn, count = np.unique(mine), len(ends)
        joins = [np.c_[torn, count + ends[torn, k]] for k in (0, 1)] + [
            np.c_[mine[met], facing[met]]
        ]
        label = np.asarray(
            MathUtils.connected_components(
                count + int(ends.max()) + 1, np.concatenate(joins)
            )
        )
        return [torn[label[torn] == number] for number in np.unique(label[mine[met]])]

    def holes(self, runs: Sequence[np.ndarray]) -> List[ShapeHole]:
        """*runs* of edges as reported, the longest first."""
        holes = []
        for rows in runs:
            center = np.average(
                self.spots[rows].mean(axis=1), axis=0, weights=self.reach[rows]
            )
            edges = [(int(a), int(b)) for a, b in self.edges[rows]]
            holes.append(
                ShapeHole(
                    edges,
                    self.surface.world(center),
                    float(self.reach[rows].sum() * self.surface.size),
                )
            )
        return sorted(holes, key=lambda hole: -hole.length)


class _ShapeCheckInternal(HelpMixin):
    """The measures behind :class:`ShapeCheck`. Lengths are shares of the original's size."""

    #: The share of the reading its ceiling may stand over it, where that is more than *precision*.
    _WITHIN = 0.02
    #: How closely a mesh held to a limit is measured, as a share of it.
    _OF_LIMIT = 0.05
    #: The triangles cut up at a time, the farthest first.
    _BATCH = 50_000
    #: The most of them shared out among their triangles in one call.
    _ROWS = 500
    #: A triangle's corners (0 to 2) and the middles of its edges (3 to 5) as its four quarters.
    _PIECES = ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5))
    #: The most points one direction is measured from; past it the ceiling is reported where it
    #: stands. Two dense surfaces that run beside each other all over take the most.
    _MOST = 1_000_000

    #: Where a face is read for its facing: its middle, and midway from there to each corner.
    _FACING_AT = np.array([[2, 2, 2], [4, 1, 1], [1, 4, 1], [1, 1, 4]]) / 6
    #: How many times as far as the surface strays about a face a wall that faces with it may stand
    #: and still be the face's own.
    _ASTRAY = 3.0
    #: A patch, wound one way throughout, is turned where its points vote more than this for the
    #: walls it faces against: 1 for a point on one, 0 for a point on a wall it faces with.
    _VOTE = 0.54
    #: How much more it takes where a closed shell's volume says it is not turned, and how much less
    #: where it says it is. Set, with the vote, by 492 shells of real meshes cut to a tenth to a
    #: hundredth of their faces, half of them moved a hundredth of their size: 2 are taken for
    #: turned, and of the same turned over 15 are missed, all left with a few faces.
    _VOLUME = (0.1, 0.25)
    #: The most rounds of trades between shells that fit each other's places.
    _TRADES = 8
    #: The share of a patch that must lie nearest a wall it faces against to be asked at all.
    _DOUBT = 0.25
    #: The most triangles of a group that are heard, taken evenly by area.
    _VOTERS = 2000

    #: The points each part is judged by, spread over it by area; and the share of those that say
    #: anything that must say it is gone. (Of 49 parts of real meshes, those taken away read 0.7 to
    #: 1 and those still there, one a remesh had eaten aside, under 0.6.)
    _PART_POINTS, _GONE = 48, 2 / 3
    #: A part is gone where what stands beside it is within this many times as near as the changed
    #: surface is, and no shell of the changed mesh fills its box.
    _BESIDE = 2.0
    #: A shell fills an old one's box where no side of the two is farther apart than this share of
    #: the old one's size.
    _SAME_BOX = 0.5
    #: The most new shells an old one is tried against, the best fit first.
    _CLOSEST = 32
    #: How far a face that kept its vertices leans from where it faced to be turned over, as a
    #: cosine: 120 degrees. A smoothed corner may lean past square.
    _OVER = -0.5

    #: How near each other the borders of one hole lie, as a share of the smaller's size.
    _SAME_HOLE = 0.5
    #: The share of a border's length that must be met by the other mesh's for it to be known.
    _MET = 0.25

    # -------------------------------------------------------------- stray
    @staticmethod
    def _to_triangles(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """How far each of a row's points ``(n, k, 3)`` is from that row's triangle ``(n, 3, 3)``."""
        weights = MathUtils._triangle_weights(
            points, *(corners[:, None, k] for k in range(3))
        )
        return np.linalg.norm(
            np.einsum("nkj,nji->nki", weights, corners) - points, axis=2
        )

    @classmethod
    def _ceilings(cls, spans, away, hits, tree, settled: float) -> np.ndarray:
        """What no point of each triangle (*spans*) passes, told from its corners alone: how far
        each is (*away*) and the triangle it is nearest (*hits*). One no higher than *settled* is
        brought no lower."""
        edges = np.linalg.norm(spans - np.roll(spans, -1, axis=1), axis=2)
        # From a corner to what is nearest it: any other point has at most its way there to add.
        ceiling = (away + np.maximum(edges, np.roll(edges, 1, axis=1))).min(axis=1)
        for k in range(3):  # and the distance to one triangle is greatest at a corner
            rows = np.flatnonzero(ceiling > settled)
            reach = cls._to_triangles(spans[rows], tree.corners[hits[rows, k]]).max(
                axis=1, initial=0.0
            )
            ceiling[rows] = np.minimum(ceiling[rows], reach)
        return ceiling

    @classmethod
    def _shared_ceilings(cls, spans, hits, tree) -> np.ndarray:
        """The same, each triangle shared out among those its corners are nearest: a third to each,
        or one corner to its own and the rest to another's. Any cut gives a true ceiling (the
        distance to one triangle is greatest at a corner of whatever is measured to it), so the two
        are cut apart where they are likeliest to meet: along either plane midway between theirs,
        and along the side of the one that faces the other, which is where two in one plane meet."""
        if len(spans) > cls._ROWS:  # the cuts of each are measured in one call: eighteen times as many
            parts = [slice(i, i + cls._ROWS) for i in range(0, len(spans), cls._ROWS)]
            return np.concatenate([cls._shared_ceilings(spans[part], hits[part], tree) for part in parts])
        halves, middle = (spans + np.roll(spans, -1, axis=1)) / 2, spans.mean(axis=1)
        faces = [tree.corners[hits[:, k]] for k in range(3)]
        normals = [
            np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0]) for face in faces
        ]
        normals = [
            n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
            for n in normals
        ]
        thirds = [np.stack([spans[:, k], halves[:, k], middle, halves[:, k - 1]], axis=1) for k in range(3)]
        ceiling = cls._reaches(thirds, faces).max(axis=0, initial=0.0)
        near, near_to, rest, rest_to = [], [], [], []
        for k in range(3):
            alone, others = spans[:, k], [spans[:, (k + 1) % 3], spans[:, (k + 2) % 3]]
            sides = np.cross(
                np.roll(faces[k], -1, axis=1) - faces[k], normals[k][:, None]
            )
            sides /= np.maximum(np.linalg.norm(sides, axis=2, keepdims=True), 1e-300)
            for m in ((k + 1) % 3, (k + 2) % 3):
                beyond = np.einsum(
                    "nkj,nkj->nk", faces[m].mean(axis=1)[:, None] - faces[k], sides
                )
                facing = np.arange(len(spans)), beyond.argmax(axis=1)
                planes = [(faces[k][facing], sides[facing])]
                for sign in (
                    1,
                    -1,
                ):  # as far from the one plane as from the other: a point of it, and its normal
                    across = normals[k] - sign * normals[m]
                    level = np.einsum("ij,ij->i", faces[k][:, 0], normals[k])
                    level -= sign * np.einsum("ij,ij->i", faces[m][:, 0], normals[m])
                    square = np.maximum(np.einsum("ij,ij->i", across, across), 1e-300)
                    planes.append((across * (level / square)[:, None], across))
                for spot, normal in planes:

                    def off(points):
                        """How far each point is on one side of the plane, to its normal's scale."""
                        return np.einsum("ij,ij->i", points - spot, normal)

                    start, cuts = off(alone), []
                    for other in others:
                        end = off(other)
                        # Where the edge crosses the plane, or its end nearer to it: an end that lies
                        # on the plane is where the edge is cut.
                        share = np.clip(
                            start / np.where(start != end, start - end, np.inf),
                            0.0,
                            1.0,
                        )
                        cuts.append(alone + share[:, None] * (other - alone))
                    near.append(np.stack([alone, *cuts], axis=1))
                    near_to.append(faces[k])
                    rest.append(np.stack([*others, *cuts], axis=1))
                    rest_to.append(faces[m])
        cut = np.maximum(cls._reaches(near, near_to), cls._reaches(rest, rest_to))
        return np.minimum(ceiling, cut.min(axis=0))

    @classmethod
    def _reaches(cls, points: Sequence[np.ndarray], corners: Sequence[np.ndarray]) -> np.ndarray:
        """How far the farthest of each row's points is from that row's triangle, for several sets of
        the same rows: ``(sets, n)``. In one call, which for a small mesh is most of the time saved."""
        away = cls._to_triangles(np.concatenate(points), np.concatenate(corners))
        return away.max(axis=1, initial=0.0).reshape(len(points), -1)

    @classmethod
    def _farthest(
        cls,
        surface: _Surface,
        onto: _Surface,
        limit: float,
        precision: float,
        held: bool = False,
    ):
        """How far *surface* lies from *onto* at the farthest: ``(distance, ceiling, the point, the
        nearest of onto, the triangles past limit, whether it was settled)``.

        Branch and bound: a triangle whose ceiling is no higher than the farthest point measured,
        within *precision*, holds nothing more to find and is laid aside; the rest are cut in four
        and measured again, the highest first. While no point past *limit* is found, what could hold
        one is searched on to a fiftieth of the precision, so whether the limit holds is known more
        closely than the distance. *held* where no more than that is asked: how far within the limit
        the surface lies, and which triangles pass it, are then not looked for."""
        tree = onto.tree
        spans, of = surface.corners, np.arange(len(surface.corners))
        past = np.zeros(len(spans), dtype=bool)
        low, at, nearest = -1.0, None, None

        def note(points, found: NearestTriangles, triangles) -> None:
            """Keep the farthest of the points measured, and which triangles are past the limit."""
            nonlocal low, at, nearest
            top = int(found.distances.argmax())
            if found.distances[top] > low:
                low, at, nearest = (
                    float(found.distances[top]),
                    points[top],
                    found.spots[top],
                )
            if not held:
                past[triangles[found.distances > limit]] = True

        def far() -> float:
            """What a ceiling must pass for its triangle to hold a farther point than any measured."""
            higher = low + max(precision, cls._WITHIN * low)
            if low <= limit:
                higher = min(higher, limit + cls._WITHIN * precision)
            return max(higher, limit) if held else higher

        def unsettled(ceiling, triangles):
            """Which could still hold a farther point, or the first past the limit."""
            open_ = ceiling > far()
            return (
                open_
                if held
                else open_ | (~past[triangles] & (ceiling > limit + precision))
            )

        used, back = np.unique(surface.rows[surface.solid], return_inverse=True)
        found = NearestTriangles(
            *(column[back.reshape(-1)] for column in tree.nearest(surface.points[used]))
        )
        note(spans.reshape(-1, 3), found, np.repeat(of, 3))
        away, hits, asked = (
            found.distances.reshape(-1, 3),
            found.triangles.reshape(-1, 3),
            0,
        )
        ceiling, settled = (
            cls._ceilings(spans, away, hits, tree, min(far(), limit + precision)),
            low,
        )
        rest = (spans, away, hits, ceiling, of)

        def sift(rest):
            """What is left of *rest* once the settled are laid aside."""
            nonlocal settled
            left = unsettled(rest[3], rest[4])
            settled = max(settled, float(rest[3][~left].max(initial=0.0)))
            return tuple(column[left] for column in rest)

        rest = sift(rest)
        while len(rest[0]) and asked < cls._MOST:
            order = np.argsort(-rest[3], kind="stable")
            later = tuple(column[order[cls._BATCH :]] for column in rest)
            spans, away, hits, ceiling, of = (
                column[order[: cls._BATCH]] for column in rest
            )
            # The triangle nearest the middle often lies under all of it, where a corner is shared
            # by many and names any one of them.
            middle = spans.mean(axis=1)
            found = tree.nearest(
                middle, start=hits[np.arange(len(hits)), away.argmin(axis=1)]
            )
            note(middle, found, of)
            asked += len(middle)
            ceiling = np.minimum(
                ceiling,
                found.distances
                + np.linalg.norm(spans - middle[:, None], axis=2).max(axis=1),
            )
            ceiling = np.minimum(
                ceiling,
                cls._to_triangles(spans, tree.corners[found.triangles]).max(axis=1),
            )
            rest = sift((spans, away, hits, ceiling, of))
            if len(rest[0]):
                spans, away, hits, ceiling, of = rest
                rest = sift(
                    (
                        spans,
                        away,
                        hits,
                        np.minimum(ceiling, cls._shared_ceilings(spans, hits, tree)),
                        of,
                    )
                )
            if len(rest[0]):
                # A corner on an edge of the other surface is on every triangle that meets there, and
                # names any of them, a wall that turns away included. The one under this triangle is
                # what a point just within it names.
                spans, away, hits, ceiling, of = rest
                within = spans + cls._WITHIN * (spans.mean(axis=1)[:, None] - spans)
                under = tree.nearest(
                    within.reshape(-1, 3), start=hits.reshape(-1)
                ).triangles
                asked += 3 * len(spans)
                as_near = (
                    cls._to_triangles(spans.reshape(-1, 1, 3), tree.corners[under])[
                        :, 0
                    ]
                    <= away.reshape(-1) + cls._WITHIN * precision
                )
                named = np.where(as_near, under, hits.reshape(-1)).reshape(-1, 3)
                again = np.flatnonzero((named != hits).any(axis=1))
                hits, ceiling = named, ceiling.copy()
                ceiling[again] = np.minimum(
                    ceiling[again],
                    cls._shared_ceilings(spans[again], hits[again], tree),
                )
                rest = sift((spans, away, hits, ceiling, of))
            if len(rest[0]):  # cut in four at the middles of the edges
                spans, away, hits, ceiling, of = rest
                halves = (spans + np.roll(spans, -1, axis=1)) / 2
                closer = np.where(
                    away <= np.roll(away, -1, axis=1), hits, np.roll(hits, -1, axis=1)
                )
                found = tree.nearest(halves.reshape(-1, 3), start=closer.reshape(-1))
                note(halves.reshape(-1, 3), found, np.repeat(of, 3))
                asked += 3 * len(halves)
                spans, away, hits = (
                    np.concatenate(
                        [
                            np.stack([both[:, k] for k in piece], axis=1)
                            for piece in cls._PIECES
                        ]
                    )
                    for both in (
                        np.concatenate([spans, halves], axis=1),
                        np.concatenate([away, found.distances.reshape(-1, 3)], axis=1),
                        np.concatenate([hits, found.triangles.reshape(-1, 3)], axis=1),
                    )
                )
                ceiling = np.minimum(
                    np.tile(ceiling, 4),
                    cls._ceilings(
                        spans, away, hits, tree, min(far(), limit + precision)
                    ),
                )
                rest = (spans, away, hits, ceiling, np.tile(of, 4))
            rest = sift(tuple(np.concatenate(columns) for columns in zip(rest, later)))
        ceiling = max(low, settled, float(rest[3].max(initial=0.0)))
        return low, ceiling, at, nearest, np.flatnonzero(past), not len(rest[0])

    @classmethod
    def _stray(
        cls,
        surface: _Surface,
        onto: _Surface,
        limit: float,
        precision: float,
        held: bool = False,
    ) -> ShapeStray:
        """:meth:`_farthest` as reported: percents, and points in the meshes' own space."""
        if not len(surface.solid) or not len(onto.solid):
            return ShapeStray(math.inf, math.inf, None, None, [])
        low, ceiling, at, nearest, past, settled = cls._farthest(
            surface, onto, limit / 100, precision / 100, held
        )
        if (
            low <= surface.tolerance + onto.tolerance
        ):  # no farther than its numbers can say
            low, past = 0.0, past[:0]
        faces = np.unique(surface.owner[surface.solid[past]]).tolist()
        return ShapeStray(
            100 * low,
            100 * ceiling,
            surface.world(at),
            surface.world(nearest),
            faces,
            settled,
        )

    # ------------------------------------------------------------- facing
    @classmethod
    def _asked(cls, corners: np.ndarray) -> np.ndarray:
        """The points a triangle's facing is judged by ``(n, k, 3)``: some within it, then its
        corners."""
        return np.einsum(
            "pk,nki->npi", np.concatenate([cls._FACING_AT, np.eye(3)]), corners
        )

    @staticmethod
    def _wall(
        original: _Surface, points, ways, sign: int, within=None, least: float = 0.0
    ) -> NearestTriangles:
        """What each of the *points* is nearest of the walls of *original* that face the way it does
        (*ways*, for a *sign* of 1; by more than *least*, a cosine) or against it (-1); ``inf`` far for
        none *within*."""

        def keep(p, t):
            return sign * np.einsum("ij,ij->i", ways[p], original.normals[t]) > least

        return original.tree.nearest(points, within=within, keep=keep)

    @classmethod
    def _turned(cls, changed: _Surface, original: _Surface) -> List[int]:
        """The faces of *changed* that lie on *original* and face against it."""
        count, inner = len(changed.solid), len(cls._FACING_AT)
        if not count or not len(original.solid):
            return []
        points = cls._asked(changed.corners)
        each = points.shape[1]
        near = original.tree.nearest(points.reshape(-1, 3))
        ways = np.repeat(changed.normals, each, axis=0)
        against = (
            np.einsum("ij,ij->i", ways, original.normals[near.triangles]) < 0
        ).reshape(count, each)
        if not against.any():
            return []
        off = near.distances.reshape(count, each)
        patch = changed.groups[0].of

        # A wall that faces with it, no farther than a few times what the surface has strayed
        # thereabouts or as a whole, leaves the matter open: a face of a thin wall may stand nearer
        # its other side and not be turned.
        welded = changed.links.welded[changed.rows[changed.solid]]
        astray = np.zeros(len(changed.points))
        np.maximum.at(
            astray, welded.reshape(-1), np.repeat(off[:, :inner].max(axis=1), 3)
        )
        whole = cls._mean(patch, changed.areas, off[:, :inner].mean(axis=1))
        about = np.maximum(astray[welded].max(axis=1), whole[patch])
        rows = np.flatnonzero(against & (np.arange(each) < inner))
        reach = (
            cls._ASTRAY * about[rows // each] + original.tolerance + changed.tolerance
        )
        marked = np.zeros(count * each, dtype=bool)
        marked[rows] = np.isinf(
            cls._wall(
                original, points.reshape(-1, 3)[rows], ways[rows], 1, reach
            ).distances
        )
        turned = marked.reshape(count, each).sum(axis=1) * 4 >= 3 * inner

        # What is wound one way throughout is turned as a whole, so the whole says it, however thin
        # the wall: by its points' vote, and a closed shell by the sign of its volume too. Neither
        # is enough alone: the walls of a shell cut to a few faces may lie anywhere, and two that
        # passed through each other close in less than nothing.
        doubted = (
            cls._mean(patch, changed.areas, against @ cls._weights()) > cls._DOUBT
        ) & (np.bincount(patch, ~turned) > 0)
        volumes = [
            cls._volumes(groups, olds)
            for groups, olds in zip(changed.groups, original.groups)
        ]
        doubts = doubted | (volumes[0] < 0), volumes[1] < 0
        asked = doubts[0][patch] | doubts[1][changed.groups[1].of]
        if asked.any():
            for groups, volume, those, vote in zip(
                changed.groups, volumes, doubts, cls._votes(changed, original, asked)
            ):
                enough = cls._VOTE + np.where(volume > 0, *cls._VOLUME) * volume
                turned |= (those & (vote > enough))[groups.of]

        # The same faces, moved: each has its own old facing to be held to.
        same = cls._same_faces(changed, original)
        if same.mean() > 0.5:
            same = same[changed.solid]
            whole_lean, lean = cls._leans(changed, original)
            moved = np.linalg.norm(changed.points - original.points, axis=1)[
                changed.rows
            ].max(axis=1)
            sides = original.points[changed.rows]
            sides = np.linalg.norm(sides - np.roll(sides, -1, axis=1), axis=2).max(
                axis=1
            )
            # One that stands about where it did is known by its number. Farther off, only where
            # faces share their vertices: of loose ones it says no more than the order they came in.
            near, joined = same & (moved < sides / 2)[changed.solid], original.joined()
            known = same if joined else near
            # Two walls that passed through each other face as they did, and their shell is inside
            # out: its volume says so.
            everted = np.zeros(count, dtype=bool)
            for groups, volume in zip(changed.groups, volumes):
                everted |= (volume < 0)[groups.of]
            # A whole face says it alone where it stands about where it did; elsewhere, and of half
            # a quad, it lies against the surface too, or its shell is inside out.
            lies = joined & (against[:, :inner].sum(axis=1) * 2 >= inner)
            over = (near & (whole_lean < cls._OVER)) | (
                known & (lean < cls._OVER) & (turned | lies | everted)
            )
            turned = over | (turned & ~(known & ~everted))
        return np.unique(changed.owner[changed.solid[turned]]).tolist()

    @staticmethod
    def _same_faces(changed: _Surface, original: _Surface) -> np.ndarray:
        """Which triangles of *changed* are of a face that has the vertices it had, whichever way it
        is cut; none where the counts differ."""
        if len(changed.rows) != len(original.rows) or len(changed.points) != len(
            original.points
        ):
            return np.zeros(1, dtype=bool)
        if not np.array_equal(changed.owner, original.owner):
            return np.zeros(len(changed.rows), dtype=bool)
        faces, of = np.unique(changed.owner, return_inverse=True)
        of, count = of.reshape(-1), len(changed.points)
        held = [
            np.unique(np.repeat(of, 3) * count + mesh.rows.reshape(-1))
            for mesh in (changed, original)
        ]
        other = np.setxor1d(*held, assume_unique=True) // count
        return ~np.isin(np.arange(len(faces)), other)[of]

    @staticmethod
    def _leans(changed: _Surface, original: _Surface) -> Tuple[np.ndarray, np.ndarray]:
        """How far each solid triangle of the same faces leans from its old facing, as a cosine: its
        whole face; and itself, from its face's old facing where that is cut another way now."""
        count = int(changed.owner.max()) + 1
        facings = []
        for mesh in (original, changed):
            own = np.zeros((len(mesh.rows), 3))
            own[mesh.solid] = mesh.normals * mesh.areas[:, None]
            whole = np.stack(
                [np.bincount(mesh.owner, own[:, k], count) for k in range(3)], axis=1
            )
            facings.append((whole[changed.owner], own))
        (whole_was, was), (whole_now, now) = facings
        cut = (np.sort(changed.rows, axis=1) == np.sort(original.rows, axis=1)).all(
            axis=1
        )
        was = np.where(cut[:, None], was, whole_was)

        def lean(before, after):
            sizes = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
            along = np.einsum("ij,ij->i", before, after)
            return (along / np.maximum(sizes, np.finfo(float).tiny))[changed.solid]

        return lean(whole_was, whole_now), lean(was, now)

    @classmethod
    def _weights(cls) -> np.ndarray:
        """What each of a triangle's points weighs in its vote. Its corners count as much as its
        middles: cut coarsely, a wall sags at its middles onto the wall behind it, and at its
        corners it stays where it was."""
        inner = len(cls._FACING_AT)
        return np.repeat([0.5 / inner, 0.5 / 3], [inner, 3])

    @classmethod
    def _votes(
        cls, changed: _Surface, original: _Surface, asked: np.ndarray
    ) -> List[np.ndarray]:
        """How the groups that hold the triangles *asked* vote, for each way of grouping them: each
        point by how much nearer it is to a wall it faces against than to one it faces with, 1 for
        turned over.

        A group that moved as a whole is judged by what is left once the move is taken out: a plate
        that moved by its own thickness has both its walls off by the same, and a turned one has
        not. That is so as far as it faces all ways: of a sheet, which faces one, nothing says
        whether it moved or is another."""
        both = np.stack([groups.of for groups in changed.groups], axis=1)
        areas = cls._heard(
            np.unique(both, axis=0, return_inverse=True)[1].reshape(-1), changed.areas
        )
        rows = np.flatnonzero(asked & (areas > 0))
        areas, weights, tolerance = (
            areas[rows],
            cls._weights(),
            original.tolerance + changed.tolerance,
        )
        points = cls._asked(changed.corners[rows])
        ways = np.repeat(changed.normals[rows], points.shape[1], axis=0)
        walls = []
        for sign in (1, -1):
            found = cls._wall(original, points.reshape(-1, 3), ways, sign)
            there = np.isfinite(found.distances).reshape(points.shape[:2])
            walls.append(
                (
                    there,
                    np.where(
                        there[:, :, None],
                        found.spots.reshape(points.shape) - points,
                        0.0,
                    ),
                )
            )
        votes = []
        for groups in changed.groups:
            of, number = groups.of[rows], len(groups.volume)
            sheet = np.linalg.norm(
                cls._mean(groups.of, changed.areas, changed.normals), axis=1
            )
            off = []
            for there, way in walls:
                far = np.linalg.norm(way, axis=2)
                # A few whose wall is somewhere else altogether say nothing of the move.
                most = cls._middling(of, far.mean(axis=1), areas, number)
                count = (
                    there & (far <= cls._ASTRAY * most[of][:, None] + tolerance)
                ) * weights
                known = np.maximum(
                    cls._mean(of, areas, count.sum(axis=1), number), 1e-300
                )
                moved = cls._mean(
                    of, areas, np.einsum("nkj,nk->nj", way, count), number
                )
                moved *= ((1 - sheet) / known)[:, None]
                off.append(
                    np.where(
                        there,
                        np.linalg.norm(way - moved[of][:, None], axis=2),
                        1 / tolerance,
                    )
                    + tolerance
                )
            votes.append(
                cls._mean(of, areas, off[0] / (off[0] + off[1]) @ weights, number)
            )
        return votes

    @classmethod
    def _heard(cls, of: np.ndarray, areas: np.ndarray) -> np.ndarray:
        """The area each triangle speaks for: its own, or, in a group (*of*) of more than
        :attr:`_VOTERS`, an even share of the group's for as many of them, taken evenly by area."""
        total = np.bincount(of, areas)
        order = np.argsort(of, kind="stable")
        share = areas[order] / total[of[order]]
        run = np.cumsum(share)
        firsts = np.searchsorted(of[order], np.arange(len(total)))
        ends = run - (run - share)[firsts][of[order]]
        marks = np.floor(cls._VOTERS * np.stack([ends - share, ends]) + 0.5)
        heard = np.empty(len(areas))
        heard[order] = (marks[1] - marks[0]) / cls._VOTERS * total[of[order]]
        return np.where(np.bincount(of)[of] > cls._VOTERS, heard, areas)

    @staticmethod
    def _mean(
        of: np.ndarray, weights: np.ndarray, told: np.ndarray, number: int = 0
    ) -> np.ndarray:
        """The mean over each group (*of*, at least *number* of them) of what is *told* of each
        member, a value or a row, by its weight."""
        total = np.maximum(np.bincount(of, weights, minlength=number), 1e-300)
        if np.ndim(told) == 1:
            return np.bincount(of, weights * told, minlength=number) / total
        return np.stack(
            [
                np.bincount(of, weights * column, minlength=number) / total
                for column in told.T
            ],
            axis=1,
        )

    @staticmethod
    def _middling(
        of: np.ndarray, told: np.ndarray, weights: np.ndarray, number: int
    ) -> np.ndarray:
        """The median over each of *number* groups (*of*) of what is *told* of each member, by its
        weight; 0 for a group that has none."""
        order = np.lexsort((told, of))
        run = np.cumsum(weights[order])
        ends = np.searchsorted(of[order], np.arange(number + 1))
        before = np.concatenate([[0.0], run])[ends]
        half = np.searchsorted(run, (before[:-1] + before[1:]) / 2)
        median = told[
            order[
                np.clip(
                    half,
                    np.minimum(ends[:-1], len(of) - 1),
                    np.maximum(ends[1:] - 1, 0),
                )
            ]
        ]
        return np.where(ends[1:] > ends[:-1], median, 0.0)

    @classmethod
    def _volumes(cls, groups: _Groups, olds: _Groups) -> np.ndarray:
        """What the volume of each of *groups* says of its facing, from the old shell it was made
        from: 1 for the same volume, -1 for the same turned inside out, nearer 0 the more it grew or
        shrank; 0 for one that is open, or was made from none of the *olds*."""
        told = np.zeros(len(groups.volume))
        news, was = np.flatnonzero(groups.volume), np.flatnonzero(olds.volume)
        if not len(news) or not len(was):
            return told
        old, new = cls._fits(olds.boxes[was], groups.boxes[news])
        off = ((olds.boxes[was[old]] - groups.boxes[news[new]]) ** 2).sum(axis=1)
        for a, b in cls._matched(old, new, off):
            share = groups.volume[news[b]] / olds.volume[was[a]]
            told[news[b]] = math.copysign(min(abs(share), 1 / abs(share)), share)
        return told

    @classmethod
    def _matched(cls, old, new, off) -> List[Tuple[int, int]]:
        """The pairs taken one to one, *old* with *new*, then traded while a trade brings them
        nearer all told (*off*, of each pair). Of a shell and its hollow, each cut so coarsely that
        it fits the other's old place best, the larger is then still the shell."""
        pairs = dict(cls._one_to_one(old, new))
        cost, choices = {}, {}
        for a, b, far in zip(old.tolist(), new.tolist(), off.tolist()):
            cost[a, b] = far
            choices.setdefault(a, []).append(b)
        holder = {b: a for a, b in pairs.items()}
        for _round in range(cls._TRADES):
            traded = False
            for a, b in list(pairs.items()):
                b = pairs[a]
                for other in choices[a]:
                    c = holder.get(other)
                    if other == b or (c is not None and (c, b) not in cost):
                        continue
                    before = cost[a, b] + (0 if c is None else cost[c, other])
                    after = cost[a, other] + (0 if c is None else cost[c, b])
                    if after < before * (1 - 1e-9):
                        holder[b], holder[other] = c, a
                        pairs[a] = other
                        if c is not None:
                            pairs[c] = b
                        b, traded = other, True
            if not traded:
                break
        return list(pairs.items())

    @classmethod
    def _fits(cls, olds: np.ndarray, news: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The pairs of an old box and a new one that fill the same space, the best fit first: no
        side of the two farther apart than :attr:`_SAME_BOX` of the old one's size."""
        size = np.linalg.norm(olds[:, 3:] - olds[:, :3], axis=1)
        axis = int(np.ptp(olds[:, :3], axis=0).argmax())
        order = np.argsort(news[:, axis], kind="stable")
        ends = [
            np.searchsorted(
                news[order, axis], olds[:, axis] + way * cls._SAME_BOX * size, side
            )
            for way, side in ((-1, "left"), (1, "right"))
        ]
        counts = ends[1] - ends[0]
        found = [(np.empty(0, dtype=np.int64),) * 2 + (np.empty(0),)]
        turns = np.cumsum(counts) // cls._MOST
        for turn in np.unique(turns[counts > 0]):
            rows = np.flatnonzero((turns == turn) & (counts > 0))
            old = np.repeat(rows, counts[rows])
            starts = np.repeat(np.cumsum(counts[rows]) - counts[rows], counts[rows])
            new = order[ends[0][old] + np.arange(len(old)) - starts]
            off = np.abs(news[new] - olds[old]).max(axis=1) / size[old]
            near = off <= cls._SAME_BOX
            found.append((old[near], new[near], off[near]))
        old, new, off = (np.concatenate(column) for column in zip(*found))
        best = np.argsort(off, kind="stable")
        # Where many share one space (hair, a cable's strands), each with its closest few.
        of_old = best[np.argsort(old[best], kind="stable")]
        starts = (
            np.flatnonzero(np.r_[True, old[of_old][1:] != old[of_old][:-1]])
            if len(best)
            else best
        )
        rank = np.empty(len(best), dtype=np.int64)
        rank[of_old] = np.arange(len(best)) - np.repeat(
            starts, np.diff(np.r_[starts, len(best)])
        )
        best = best[rank[best] < cls._CLOSEST]
        return old[best], new[best]

    @staticmethod
    def _one_to_one(old, new) -> List[Tuple[int, int]]:
        """The pairs, taken in their order, of which neither has been taken."""
        pairs, olds, news = [], set(), set()
        for a, b in zip(old.tolist(), new.tolist()):
            if a not in olds and b not in news:
                olds.add(a)
                news.add(b)
                pairs.append((a, b))
        return pairs

    # -------------------------------------------------------------- parts
    @classmethod
    def _lost(
        cls, original: _Surface, changed: _Surface
    ) -> Tuple[List[ShapePart], np.ndarray]:
        """The parts of *original* of which *changed* keeps nothing, and the triangles (solid rows)
        they are."""
        part = original.parts()
        count = int(part.max()) + 1
        if not len(changed.solid):
            gone = np.ones(count, dtype=bool)
        elif count < 2:
            gone = np.zeros(count, dtype=bool)
        else:
            gone = cls._gone(original, changed, part)
            if gone.any():
                # What is nearest a surface cannot tell a sleeve from its lining once both have
                # strayed farther than the two are apart. Two shells where there were two parts can.
                fits = cls._fits(original.boxes(part), changed.boxes(changed.parts()))
                gone[[old for old, _new in cls._one_to_one(*fits)]] = False
        lost = [cls._as_part(original, part, number) for number in np.flatnonzero(gone)]
        return sorted(lost, key=lambda p: -p.percent), np.flatnonzero(gone[part])

    @staticmethod
    def _as_part(
        original: _Surface, part: np.ndarray, number: int, kept: float = 0.0
    ) -> ShapePart:
        """Part *number* of *original*, as a report names it."""
        rows = np.flatnonzero(part == number)
        corners = original.corners[rows].reshape(-1, 3)
        low, high = corners.min(axis=0), corners.max(axis=0)
        return ShapePart(
            np.unique(original.owner[original.solid[rows]]).tolist(),
            original.world((low + high) / 2),
            100 * float(np.linalg.norm(high - low)),
            kept,
        )

    @classmethod
    def _kept(cls, original: _Surface, changed: _Surface) -> np.ndarray:
        """How much of its silhouette each part of *original* has left in *changed*, 1 for all of it.

        A shell of *changed* is what is left of the part most of its points lie nearest, so what
        stands beside a part, or in its place, does not vouch for it."""
        part, before = original.seen
        count = len(before)
        left = np.zeros(count)
        if len(changed.solid):
            of = np.zeros(len(changed.solid), dtype=np.int64)
            if count > 1:
                shell = changed.parts()
                points, faces = SurfaceParts.ends(changed.points, changed.rows[changed.solid])
                near = original.tree.nearest(points)
                away = SurfaceParts.beside(original.corners, part, points)
                play = original.tolerance + changed.tolerance
                of = SurfaceParts.owners(shell[faces], part[near.triangles], near.distances, away, play)[shell]
            left = SurfaceParts.silhouettes(changed.corners, of, count)
        return np.where(before > 0, left / np.where(before > 0, before, 1.0), 1.0)

    def _thinned(self, changed: _Surface, limit: float) -> List[ShapePart]:
        """The parts of the original with less than 100 - *limit* percent of their silhouette left."""
        kept = 100 * self._kept(self._original, changed)
        rows, part = np.flatnonzero(kept < 100 - limit), self._original.seen[0]
        found = [self._as_part(self._original, part, row, float(kept[row])) for row in rows]
        return sorted(found, key=lambda p: (p.kept, -p.percent))

    @classmethod
    def _gone(
        cls, original: _Surface, changed: _Surface, part: np.ndarray
    ) -> np.ndarray:
        """Which parts of *original* most of their points say are gone: the changed surface is far
        from there, beside what another part has there.

        A point where a part rests on another says nothing: the other is still there. Nor does one
        inside another shell, where some of the part is seen to be left: joined into one skin, the
        two have none in there."""
        count = int(part.max()) + 1

        def ask(which, each):
            """``(points, the part each is on, whether it says gone, whether it says anything)``."""
            points, of = cls._spread(original, part, each)
            rows = np.flatnonzero(np.isin(of, which))
            points, of = points[rows], of[rows]
            away, tolerance = (
                changed.tree.nearest(points).distances,
                original.tolerance + changed.tolerance,
            )
            far = away > tolerance
            beside = original.tree.nearest(
                points,
                within=np.where(far, cls._BESIDE * away, 2 * tolerance),
                keep=lambda p, t: part[t] != of[p],
            )
            beside = beside.triangles >= 0
            return points, of, far & beside, far | ~beside

        def told(of, gone, says):
            votes, heard = (
                np.bincount(of, those, minlength=count) for those in (gone, says)
            )
            return votes, heard, (heard >= 3) & (votes > cls._GONE * heard)

        points, of, gone, says = ask(np.arange(count), cls._PART_POINTS)
        votes, heard, lost = told(of, gone, says)
        few = np.flatnonzero(heard * 4 < cls._PART_POINTS)
        if len(
            few
        ):  # nearly all of it rests on others (a gasket): what is seen of it, closer
            each = cls._PART_POINTS * int(
                np.clip(cls._MOST // (count * cls._PART_POINTS), 1, 16)
            )
            seen = ask(few, each)
            lost[few] = told(*seen[1:])[2][few]
        partly = lost & (votes < heard)
        if partly.any():
            rows = np.flatnonzero(partly[of] & gone)
            says[rows[original.inside(points[rows], of[rows])]] = False
            lost[partly] = told(of, gone & says, says)[2][partly]
        return lost

    @classmethod
    def _spread(
        cls, surface: _Surface, part: np.ndarray, each: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """*each* so many points over each part, evenly by area, and the part each is on."""
        count = int(part.max()) + 1
        order = np.argsort(part, kind="stable")
        share = (surface.areas / np.bincount(part, surface.areas)[part])[order]
        # Each part takes one unit of the line: a bolt's share is not lost beside a hull's.
        starts = np.searchsorted(part[order], np.arange(count))
        run = np.cumsum(share)
        ends = part[order] + np.minimum(run - (run - share)[starts][part[order]], 1.0)
        of = np.repeat(np.arange(count), each)
        marks = of + np.tile((np.arange(each) + 0.5) / each, count)
        triangles = order[np.minimum(np.searchsorted(ends, marks), len(order) - 1)]
        # An even scatter within a triangle, for a part of a few large ones.
        step = (
            np.tile(np.arange(each), count)[:, None]
            * np.array([0.7548776662, 0.5698402910])
            % 1.0
        )
        root = np.sqrt(step[:, 0])
        weights = np.stack(
            [1 - root, root * (1 - step[:, 1]), root * step[:, 1]], axis=1
        )
        return np.einsum("ij,ijk->ik", weights, surface.corners[triangles]), of

    # -------------------------------------------------------------- holes
    @classmethod
    def _holes(
        cls, original: _Surface, changed: _Surface, gone
    ) -> Tuple[List[ShapeHole], List[ShapeHole]]:
        """The open borders of *changed* that *original* has none like, and those of *original* that
        *changed* has none like, but for those of its triangles that are *gone* (solid rows)."""
        if not len(gone) and cls._same_faces(changed, original).all():
            seams = (
                surface._first(surface.links.welded) for surface in (changed, original)
            )
            if np.array_equal(*seams):
                return (
                    [],
                    [],
                )  # the same faces, joined as they were: moved, never opened
        meshes = (
            _Loops(original, original.solid[np.asarray(gone, dtype=np.int64)]),
            _Loops(changed),
        )
        counts = [len(loops.length) for loops in meshes]
        if not any(counts):
            return [], []
        # Each border, point by point, to what is nearest it in the other mesh. A border is met
        # along the length that is nearest it: a new one beside an old one is met by nothing, since
        # the old one is nearer.
        met, links = (
            [np.zeros(count) for count in counts],
            [np.empty((0, 2), dtype=np.int64)],
        )
        for own, other in ((0, 1), (1, 0)):
            if all(counts):
                mine, theirs, length = meshes[own].nearest(
                    meshes[other], cls._SAME_HOLE
                )
                np.add.at(met[other], theirs, length)
                known = length >= cls._MET * meshes[own].length[mine]
                links.append(
                    np.c_[
                        mine[known] + own * counts[0], theirs[known] + other * counts[0]
                    ]
                )
        # Where several run close together (a collar's layers) more than one may be nearest the
        # same: among those that meet, one mesh has no more new than it has more.
        group = np.asarray(
            MathUtils.connected_components(sum(counts), np.concatenate(links))
        )
        sides = np.repeat([0, 1], counts)
        more = np.bincount(group, 2 * sides - 1, minlength=sum(counts) + 1)
        found = []
        for own, sign in ((1, 1), (0, -1)):
            # One of no length (a face collapsed to a point) is no hole.
            length = meshes[own].length
            share = np.where(length > 0, met[own] / np.maximum(length, 1e-300), 1.0)
            new = []
            for number in np.argsort(share, kind="stable"):
                there = group[number + own * counts[0]]
                if (
                    share[number] < cls._MET
                    and sign * more[there] > 0
                    and meshes[own].gapes(number)
                ):
                    more[there] -= sign
                    new.append(number)
            runs = [np.flatnonzero(meshes[own].loop == number) for number in new]
            if all(counts):
                runs += meshes[own].torn(
                    meshes[1 - own], (original, changed)[1 - own], new
                )
            found.append(meshes[own].holes(runs))
        return found[0], found[1]


class ShapeCheck(_ShapeCheckInternal):
    """A mesh's shape, to hold changed versions of it to.

    The original is read once, so many versions (a search for the lightest reduction, a chain of
    levels) are compared with one ``ShapeCheck``.

    Parameters:
        points: The original's vertices, a row each (x, y, z; further values ignored).
        faces: Its faces as vertex numbers: rows of any lengths, or triangles.
        of_face: With triangles, the face each is of, where the caller has cut its faces itself (as
            an application draws them). What is reported is told by face.

    Raises:
        ValueError: The original has no surface to hold anything to.

    Example:
        check = ShapeCheck(points, faces)
        report = check.compare(new_points, new_faces, limits=ShapeLimits(stray=0.5))
        if not report.ok:
            print("\n".join(issue.message for issue in report.issues))
    """

    #: How near the farthest point and its ceiling are brought, in percent of the original's size,
    #: where a caller states none.
    PRECISION = 0.05

    def __init__(
        self,
        points: ArrayLike,
        faces: Sequence[Sequence[int]],
        of_face: Optional[Sequence[int]] = None,
    ):
        self._original = _Surface(points, faces, of_face)
        if not self._original.size > 0 or not len(self._original.solid):
            raise ValueError("The original mesh has no surface to compare with.")

    @property
    def size(self) -> float:
        """The original's size, which every percent is of: its box's diagonal, in its own units. A
        limit known as a distance is ``100 * distance / size``."""
        return self._original.size

    def compare(
        self,
        points: ArrayLike,
        faces: Sequence[Sequence[int]],
        of_face: Optional[Sequence[int]] = None,
        *,
        limits: Optional[ShapeLimits] = None,
        precision: Optional[float] = None,
    ) -> ShapeReport:
        """Read a changed mesh against the original.

        Parameters:
            points: The changed mesh's vertices, in the original's space.
            faces: Its faces, as the class takes them.
            of_face: With triangles, the face each is of.
            limits: The most of each fault it may have (``ShapeLimits()`` when ``None``); one that is
                ``None`` is left unread.
            precision: How near the stray's two numbers are brought, in percent of the original's
                size (or to a fiftieth of the reading, where that is more). :attr:`PRECISION` when
                ``None``. Finer takes longer: seconds for thousands of triangles, about half a
                minute for a gently curved surface of 200,000, where 0.5 takes five seconds. Where only
                whether a mesh holds is asked, :meth:`stray` is quicker still.

        Returns:
            The :class:`ShapeReport`: its ``ok`` and ``issues`` say whether it holds.

        Raises:
            ValueError: *limits* is no ``ShapeLimits``, or a limit or the precision is not a number
                of 0 or more (the precision: more than 0).
        """
        limits = ShapeLimits() if limits is None else limits
        if (
            getattr(limits, "_fields", None) != ShapeLimits._fields
        ):  # a reloaded module's too
            raise ValueError(f"limits is a ShapeLimits, not {limits!r}.")
        for name, limit in limits._asdict().items():
            if limit is not None and not limit >= 0:
                raise ValueError(
                    f"The most a mesh may have of {name!r} is 0 or more, or None, not {limit!r}."
                )
        precision = self.PRECISION if precision is None else precision
        if not precision > 0:
            raise ValueError(
                f"A precision is a percent of the mesh's size, above 0, not {precision!r}."
            )
        original = self._original
        changed = _Surface(points, faces, of_face, original)
        read = {name: limit is not None for name, limit in limits._asdict().items()}
        outward = inward = lost = None
        if read["stray"]:
            outward = self._stray(changed, original, limits.stray, precision)
            inward = self._stray(original, changed, limits.stray, precision)
        gone: Sequence[int] = ()
        if read["lost"] or read["filled"]:
            parts, gone = self._lost(original, changed)
            lost = parts if read["lost"] else None
        opened = filled = None
        if read["opened"] or read["filled"]:
            opened, filled = self._holes(original, changed, gone)
        return ShapeReport(
            size=original.size,
            limits=limits,
            outward=outward,
            inward=inward,
            turned=self._turned(changed, original) if read["turned"] else None,
            collapsed=changed.collapsed if read["collapsed"] else None,
            collapsed_before=len(original.collapsed),
            lost=lost,
            opened=opened if read["opened"] else None,
            filled=filled if read["filled"] else None,
            broken=changed.broken,
            thinned=self._thinned(changed, limits.thinned)
            if read["thinned"]
            else None,
        )

    def places(self, points: ArrayLike) -> np.ndarray:
        """The place on the original nearest each of *points*, ``(n, 3)``."""
        original = self._original  # its tree is of its points as they are held: about the middle, by the size
        at = (np.asarray(points, dtype=float).reshape(-1, 3) - original.middle) / original.size
        return original.tree.nearest(at).spots * original.size + original.middle

    def leaning(
        self, points: ArrayLike, triangles: Sequence[Sequence[int]], past: float = 45.0, play: float = 1.0
    ) -> List[int]:
        """The *triangles* that lie along no wall of the original: where one's middle is, no wall about
        as near as the nearest (*play* of the triangle's own height farther at most) faces within *past*
        degrees of where it does. A reducer leaves such slivers on edge along a border it holds.

        Parameters:
            points: The changed mesh's vertices, in the original's space.
            triangles: Those to ask of, as three vertex numbers each.
            play: 0 asks of the nearest wall alone: a triangle turned over on a thin wall lies along
                its other side.

        Returns:
            Their rows. One with no width faces nowhere, and is not among them.
        """
        original, least = self._original, float(np.cos(np.radians(past)))
        changed = _Surface(points, triangles, None, original)
        if not len(changed.solid):
            return []
        middles, sides = changed.corners.mean(axis=1), changed.corners - np.roll(changed.corners, 1, axis=1)
        near = original.tree.nearest(middles)
        off = np.flatnonzero(np.einsum("ij,ij->i", changed.normals, original.normals[near.triangles]) <= least)
        heights = 2 * changed.areas[off] / np.linalg.norm(sides[off], axis=2).max(axis=1, initial=0.0)
        reach = near.distances[off] + play * heights + original.tolerance + changed.tolerance
        along = self._wall(original, middles[off], changed.normals[off], 1, reach, least)
        return sorted(changed.owner[changed.solid[off[np.isinf(along.distances)]]].tolist())

    def stray(
        self,
        points: ArrayLike,
        faces: Sequence[Sequence[int]],
        of_face: Optional[Sequence[int]] = None,
        *,
        limit: Optional[float] = None,
        precision: Optional[float] = None,
    ) -> float:
        """How far a changed mesh strays, alone: the farthest point of either surface from the other,
        in percent of the original's size (:attr:`ShapeReport.stray`). What a search for the
        lightest reduction asks of each it tries.

        Parameters:
            points: The changed mesh's vertices, in the original's space.
            faces: Its faces, as the class takes them.
            of_face: With triangles, the face each is of.
            limit: The percent it is held to, where whether it holds is what is asked: a mesh that
                surely stays within it is measured no closer (the percent returned is then the
                farthest found so far), which is many times as fast. A mesh past the limit by more
                than a thousandth of it never reads as within it.
            precision: How closely it is known, in the same percent; :attr:`PRECISION` when
                ``None``, or a twentieth of *limit*.

        Returns:
            The percent; ``math.inf`` for a mesh with no surface, or one with a corner that is no
            finite number: it holds no shape. Where so much surface runs so alike that the search is
            given up (over a million points), the most it can be, so it never reads short.

        Raises:
            ValueError: The limit or the precision is not above 0.
        """
        for name, stated in (("limit", limit), ("precision", precision)):
            if stated is not None and not stated > 0:
                raise ValueError(
                    f"A {name} is a percent of the mesh's size, above 0, not {stated!r}."
                )
        if precision is None:
            precision = self.PRECISION if limit is None else limit * self._OF_LIMIT
        original = self._original
        changed = _Surface(points, faces, of_face, original)
        if changed.broken:
            return math.inf
        ways = [
            self._stray(
                one, other, limit or math.inf, precision, held=limit is not None
            )
            for one, other in ((changed, original), (original, changed))
        ]
        return max(way.percent if way.settled else way.ceiling for way in ways)


    def strain(
        self,
        points: ArrayLike,
        faces: Sequence[Sequence[int]],
        of_face: Optional[Sequence[int]] = None,
        *,
        limits: ShapeLimits,
    ) -> float:
        """How much of its limits a changed mesh takes up, as one number: the larger of how far it
        strays over ``limits.stray`` and how much of its silhouette its worst part lost over
        ``limits.thinned``. 1 is at a limit, more is past one. What a search for the lightest mesh
        that passes both asks of each it tries; the other limits are :meth:`compare`'s.

        Parameters:
            points: The changed mesh's vertices, in the original's space.
            faces: Its faces, as the class takes them.
            of_face: With triangles, the face each is of.
            limits: Those it is held to; one that is ``None`` is left unread.

        Returns:
            The share; ``math.inf`` for a mesh with no surface, or a corner that is no finite number.
            A mesh past its silhouette limit is measured no further.

        Raises:
            ValueError: A limit is not above 0.
        """
        for name in ("stray", "thinned"):
            limit = getattr(limits, name)
            if limit is not None and not limit > 0:
                raise ValueError(f"To be a share of, the limit {name!r} is above 0, not {limit!r}.")
        changed = _Surface(points, faces, of_face, self._original)
        if changed.broken or not len(changed.solid):
            return math.inf
        share = 0.0
        if limits.thinned is not None:
            share = max(0.0, 100 * (1 - float(self._kept(self._original, changed).min())) / limits.thinned)
        if limits.stray is not None and share <= 1:
            share = max(share, self.stray(points, faces, of_face, limit=limits.stray) / limits.stray)
        return share


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

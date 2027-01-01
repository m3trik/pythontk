# !/usr/bin/python
# coding=utf-8
"""A UV layout looked up by where it stands on the surface, for a mesh whose faces were renumbered,
cut or added to: the half of :meth:`~pythontk.geo_utils.uv.check.UvCheck.compare` that has no
numbers to go by.

An edge of a changed face is held to the edge of the original's that it lies along, of the face **on
the same side**: that one runs the same way, its neighbor's the other way. So a face sewn to its
neighbor is seen, though each of its corners then has a UV the original had on that very spot. The
corners alone cannot tell; nor can the middles of the edges, where a face that was an island of its
own is sewn in all round.

Only the edges and corners of the original's faces are asked. Inside a face the UV depends on how
the face is cut into triangles, which applications do differently.
"""

from functools import partial
from typing import Callable, NamedTuple, Tuple

import numpy as np

from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.triangle_tree import TriangleTree


class FaceVerdicts(NamedTuple):
    """What is said of the faces of a changed layout, a row a face number."""

    #: Whether it has other UVs than the original there; none, where the original had some; or a
    #: corner nothing of the original says a UV for.
    moved: np.ndarray
    lost: np.ndarray
    new: np.ndarray
    #: How far the farthest of its UVs is from the one due.
    drift: np.ndarray
    #: Whether anything of the original spoke for it.
    heard: np.ndarray

    @classmethod
    def none(cls, faces: int) -> "FaceVerdicts":
        return cls(*(np.zeros(faces, dtype=kind) for kind in (bool, bool, bool, float, bool)))

    def faults(self, faces: np.ndarray) -> int:
        """How many of *faces* (booleans) are left to explain."""
        return sum(int(part[faces].sum()) for part in (self.moved, self.lost, self.new))

    def but(self, faces: np.ndarray, other: "FaceVerdicts") -> "FaceVerdicts":
        """These, with *other*'s for the *faces* that are true."""
        return FaceVerdicts(*(np.where(faces, two, one) for one, two in zip(self, other)))


class _Edges(NamedTuple):
    """The edges of a layout's faces, each running the way its face goes round."""

    face: np.ndarray
    #: The triangle each is of, and the way that and the whole face look.
    row: np.ndarray
    looks: Tuple[np.ndarray, np.ndarray]
    #: Where it starts, its direction and its length.
    start: np.ndarray
    way: np.ndarray
    long: np.ndarray
    #: How much the UVs of its triangle change over a unit of the surface, at the most.
    pull: np.ndarray
    #: The UVs of its two ends, ``(n, 2, 2)``, and which corners they are, ``(n, 2)``: a number for
    #: each corner of each face.
    uvs: np.ndarray
    corners: np.ndarray

    def share(self, rows: np.ndarray, spots: np.ndarray, near: float) -> np.ndarray:
        """How far along each of *rows* the place nearest its spot is: an end, where it is *near* one."""
        share, long = np.einsum("ij,ij->i", spots - self.start[rows], self.way[rows]), self.long[rows]
        return np.where(share <= 2 * near, 0.0, np.where(share >= long - 2 * near, long, share))

    def at(self, rows: np.ndarray, share: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The spot and the UV that far along each of *rows*."""
        uv, end = self.uvs[rows, 0], self.uvs[rows, 1]
        part = (share / np.maximum(self.long[rows], 1e-300))[:, None]
        return self.start[rows] + self.way[rows] * share[:, None], uv + (end - uv) * part

    def off(self, rows: np.ndarray, spots: np.ndarray, uvs: np.ndarray, near: float) -> Tuple[np.ndarray, np.ndarray]:
        """How far each spot is from its row, and how far its UV is from any that is due there: beside
        the row that may be another by as much as the UVs change on the way."""
        there, due = self.at(rows, self.share(rows, spots, near))
        away = np.linalg.norm(spots - there, axis=1)
        return away, np.maximum(np.abs(uvs - due).max(axis=1) - away * self.pull[rows], 0.0)


class PlacedUvs:
    """The UVs along the edges of an original's faces.

    Parameters:
        uvs: ``(n, 3, 2)`` triangles; a face with no UVs has :attr:`NONE` at each corner.
        points: ``(n, 3, 3)`` their corners on the surface.
        of_face: ``(n,)`` the face each is of.
    """

    #: Stands for the UV of a face that has none: equal to itself, and far from any other.
    NONE = 9e9
    #: How near an edge a corner must be to stand on it, as a share of the original's size.
    PLACE = 1e-5
    #: How nearly two faces must look the same way (the cosine between them) for the UVs of one to
    #: vouch for the other, and to be held against it. Between the two nothing is said: a bent
    #: quad's halves look different ways, and which it has depends on how it was cut.
    _LIKE, _LEVEL = 0.5, 0.99

    def __init__(self, uvs: np.ndarray, points: np.ndarray, of_face: np.ndarray):
        self._points, self._normal = points, self.normals(points, of_face)
        self._edges, self._own = self._outline(uvs, points, of_face)
        self._mapped = self._edges.uvs[:, 0, 0] != self.NONE
        rows = np.arange(len(self._edges.row))
        ends = np.stack([self._edges.at(rows, far)[0] for far in (0 * self._edges.long, self._edges.long)], axis=1)
        self._tree = TriangleTree(ends.reshape(-1, 3), np.stack([2 * rows, 2 * rows + 1, 2 * rows + 1], axis=1))
        self._faces = None

    @staticmethod
    def normals(points: np.ndarray, of_face: np.ndarray) -> np.ndarray:
        """Which way the whole face each triangle is of looks, however it is cut."""
        cross = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        whole = np.stack([np.bincount(of_face, cross[:, k]) for k in range(3)], axis=1)
        long = np.linalg.norm(whole, axis=1, keepdims=True)
        return (whole / np.where(long > 0, long, 1))[of_face]

    @classmethod
    def near(cls, points: np.ndarray, others: np.ndarray) -> float:
        """How far apart a spot of a surface, and the same of one made from it, may read."""
        size = np.linalg.norm(np.ptp(points.reshape(-1, 3), axis=0))
        # What the coordinates themselves can tell apart, far from the origin.
        far = max(np.abs(points).max(initial=0.0), np.abs(others).max(initial=0.0))
        return max(cls.PLACE * float(size), 5e-7 * float(far))

    @classmethod
    def _outline(cls, uvs, points, of_face) -> Tuple[_Edges, np.ndarray]:
        """The edges that are the faces' own, not a cut across one, and which of each triangle's they
        are, ``(n, 3)``. A cut has a triangle on both sides; two corners of a face on one spot are
        told apart by their UVs."""
        each = np.concatenate([np.repeat(of_face, 3)[:, None], points.reshape(-1, 3), uvs.reshape(-1, 2)], axis=1)
        _, corner = np.unique(each, axis=0, return_inverse=True)
        ends = np.stack([corner.reshape(-1, 3), np.roll(corner.reshape(-1, 3), -1, axis=1)], axis=2)
        _, back, uses = np.unique(np.sort(ends.reshape(-1, 2), axis=1), axis=0, return_inverse=True, return_counts=True)
        own = (uses[back.reshape(-1)] == 1).reshape(-1, 3)
        row, k = np.nonzero(own)
        start, along = points[row, k], points[row, (k + 1) % 3] - points[row, k]
        long = np.linalg.norm(along, axis=1)
        looks = tuple(cls.normals(points, of)[row] for of in (of_face, np.arange(len(points))))
        laid = np.stack([uvs[row, k], uvs[row, (k + 1) % 3]], axis=1)
        way = along / np.maximum(long, 1e-300)[:, None]
        return _Edges(of_face[row], row, looks, start, way, long, cls._pull(uvs, points)[row], laid, ends[row, k]), own

    @staticmethod
    def _pull(uvs: np.ndarray, points: np.ndarray) -> np.ndarray:
        """How much each triangle's UVs change over a unit of it, at the most (or up to 1.4 times that);
        0 for one with no area, which does not say."""
        (a, b), (c, d) = ((rows[:, 1] - rows[:, 0], rows[:, 2] - rows[:, 0]) for rows in (points, uvs))
        dot = partial(np.einsum, "ij,ij->i")
        area = dot(a, a) * dot(b, b) - dot(a, b) ** 2
        change = dot(b, b) * dot(c, c) - 2 * dot(a, b) * dot(c, d) + dot(a, a) * dot(d, d)
        some = area > 1e-12 * dot(a, a) * dot(b, b)
        return np.sqrt(np.where(some, np.maximum(change, 0) / np.where(some, area, 1), 0))

    def judge(
        self, uvs: np.ndarray, points: np.ndarray, of_face: np.ndarray, faces: int, tolerance: float, near: float
    ) -> FaceVerdicts:
        """Hold the faces of a changed layout to the original's edges.

        Parameters:
            uvs: ``(m, 3, 2)`` their triangles; :attr:`NONE` where the face has none.
            points: ``(m, 3, 3)`` where they stand.
            of_face: ``(m,)`` the face each is of. A connected part turned over as a whole is matched
                too.
            faces: How many face numbers there are.
            tolerance: The farthest a UV may be from the one due and still be it.
            near: How far apart one spot may read (:meth:`near`).
        """
        said = self._judge(uvs, points, of_face, faces, tolerance, near)
        rest = self._unseen(points, said.heard[of_face])
        if len(rest):  # from behind, a face goes round the other way
            back = self._judge(uvs[rest, ::-1], points[rest, ::-1], of_face[rest], faces, tolerance, near)
            said = said.but(np.bincount(of_face[rest], minlength=faces) > 0, back)
        return said

    @staticmethod
    def _unseen(points: np.ndarray, heard: np.ndarray) -> np.ndarray:
        """The triangles of the connected parts nothing spoke for: turned over, or new. A back laid on
        a front is one part with it, so it is not taken for the front turned over."""
        if heard.all():
            return np.zeros(0, dtype=np.int64)
        _, spot = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
        spot = spot.reshape(-1, 3)
        part = np.asarray(MathUtils.connected_components(int(spot.max()) + 1, spot))[spot[:, 0]]
        return np.flatnonzero(np.bincount(part, heard)[part] == 0)

    def _judge(self, uvs, points, of_face, faces, tolerance, near) -> FaceVerdicts:
        mine, said = self._outline(uvs, points, of_face)[0], FaceVerdicts.none(faces)
        said.new[of_face] = True
        said.new[mine.face] = False
        heard, known = np.zeros(int(mine.corners.max(initial=-1)) + 1, dtype=bool), []
        # Each edge is gone along from end to end: what one of the original's leaves of it is asked again.
        edge, start, end = np.arange(len(mine.row)), np.zeros(len(mine.row)), mine.long
        while len(edge):
            off = partial(self._apart, mine, edge, near)
            found = self._ask(mine.at(edge, (start + end) / 2)[0], mine.looks[0][edge], off, tolerance, near)
            q = np.flatnonzero(found >= 0)
            self._say(said, mine.face[edge[q]], mine.uvs[edge[q], 0], off(q, found[q]), tolerance)
            known.append(np.stack([mine.face[edge[q]], self._edges.face[found[q]]], axis=1))
            first, last = self._shared(mine, edge[q], found[q], near)
            edge, start, end = edge[q], start[q], end[q]
            heard[mine.corners[edge[first == 0], 0]] = heard[mine.corners[edge[last == mine.long[edge]], 1]] = True
            before, after = first - start > 8 * near, end - last > 8 * near  # less is as good as none
            edge, start, end = (
                np.r_[one[before], two[after]] for one, two in ((edge, edge), (start, last), (first, end))
            )
        # A corner that none of them reaches: there a cut, or a new edge, meets one of the original's.
        left = np.flatnonzero(~heard[mine.corners[:, 0]])
        if len(left):
            off = self._beside(mine, left, np.concatenate(known), near)
            found = self._ask(mine.start[left], mine.looks[0][left], off, tolerance, near)
            q = np.flatnonzero(found >= 0)
            self._say(said, mine.face[left[q]], mine.uvs[left[q], 0], off(q, found[q]), tolerance)
            said.new[mine.face[left[found < 0]]] = True
        return said

    def _ask(self, spots, looks, off, tolerance, near) -> np.ndarray:
        """The edge that answers for each spot, ``-1`` where none does: one it agrees with, else the
        nearest it may be held against. *off* says how far a spot's UVs are from an edge's, endlessly
        where that edge has no say."""

        def like(q, t, turn):
            return np.maximum(*(np.einsum("ij,ij->i", looks[q], way[t]) for way in self._edges.looks)) > turn

        found = self._tree.nearest(
            spots, within=near, keep=lambda q, t: like(q, t, self._LIKE) & (off(q, t) <= tolerance)
        ).triangles.copy()
        rest = np.flatnonzero(found < 0)
        if len(rest):
            found[rest] = self._tree.nearest(
                spots[rest],
                within=near,
                keep=lambda q, t: self._mapped[t] & like(rest[q], t, self._LEVEL) & np.isfinite(off(rest[q], t)),
            ).triangles
            rest = rest[found[rest] >= 0]
            # Of a doubled surface, one side's face may lie across an edge of the other's.
            found[rest[self._inside(spots[rest], looks[rest], near)]] = -1
        return found

    @classmethod
    def _say(cls, said: FaceVerdicts, faces, uvs, drift, tolerance) -> None:
        """Writes down what was found of *faces*, a row an answer."""
        off, bare = drift > tolerance, uvs[:, 0] == cls.NONE
        said.heard[faces] = True
        said.lost[faces[off & bare]] = True
        said.moved[faces[off & ~bare]] = True
        np.maximum.at(said.drift, faces[off & ~bare], drift[off & ~bare])

    def _shared(self, mine: _Edges, q, t, near) -> Tuple[np.ndarray, np.ndarray]:
        """Where the stretch that edges *q* share with the original's *t* starts and ends, along *q*."""
        ends = self._edges.at(t, np.zeros(len(t)))[0], self._edges.at(t, self._edges.long[t])[0]
        one, two = (mine.share(q, spot, near) for spot in ends)
        return np.minimum(one, two), np.maximum(one, two)

    def _apart(self, mine: _Edges, edge, near, q, t) -> np.ndarray:
        """How far the UVs of the edges *q* of *edge* are from those of the original's *t* along all they
        share; endlessly where the two do not lie along each other, or run opposite ways."""
        q = edge[q]
        most = np.where(np.einsum("ij,ij->i", mine.way[q], self._edges.way[t]) > 0, 0.0, np.inf)
        for share in self._shared(mine, q, t, near):
            away, drift = self._edges.off(t, *mine.at(q, share), near)
            most = np.where(away > 2 * near, np.inf, np.maximum(most, drift))
        return most

    def _beside(self, mine: _Edges, left: np.ndarray, known: np.ndarray, near: float) -> Callable:
        """The same, for the corners that start edges *left*, which no edge of their face answers for:
        a cut meets a face's edge there. Of the original, the faces that answered for others of the
        same face have a say, by the pairs *known*; with none known, the face on whose side of an
        edge the corner's own lies."""
        own, many = self._edges, int(self._edges.face.max()) + 1
        known, told = known @ [many, 1], np.unique(known[:, 0])
        into = np.zeros((int(mine.corners.max()) + 1, 3))
        for end in range(2):
            np.add.at(into, mine.corners[:, end], np.cross(mine.looks[0], mine.way))
        into, spots, uvs, face = into[mine.corners[left, 0]], mine.start[left], mine.uvs[left, 0], mine.face[left]

        def off(q, t):
            share = own.share(t, spots[q], near)
            inner = (share > 0) & (share < own.long[t])
            inner &= np.einsum("ij,ij->i", np.cross(own.looks[0][t], own.way[t]), into[q]) > 0
            fits = np.where(np.isin(face[q], told), np.isin(face[q] * many + own.face[t], known), inner)
            return np.where(fits, own.off(t, spots[q], uvs[q], near)[1], np.inf)

        return off

    def _inside(self, points, looks, near):
        """Which points stand inside a face that looks their way, off its edges and corners."""
        if not len(points):
            return np.zeros(0, dtype=bool)
        if self._faces is None:
            corners = self._points.reshape(-1, 3)
            self._faces = TriangleTree(corners, np.arange(len(corners)))

        def within(q, t):
            clear = (looks[q] * self._normal[t]).sum(axis=1) > self._LEVEL
            for k in range(3):
                start = self._points[t, k]
                along = self._points[t, (k + 1) % 3] - start
                share = ((points[q] - start) * along).sum(axis=1)
                share = np.clip(share / np.maximum((along**2).sum(axis=1), 1e-300), 0, 1)
                apart = np.linalg.norm(points[q] - start - along * share[:, None], axis=1)
                clear &= ~self._own[t, k] | (apart > near)
                clear &= np.linalg.norm(points[q] - start, axis=1) > near
            return clear

        return self._faces.nearest(points, within=near, keep=within).triangles >= 0

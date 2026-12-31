# !/usr/bin/python
# coding=utf-8
"""What the corners of a mesh's faces carry (normals, colors), given to another mesh: what a host's
*Transfer Normals* writes, and what a reduced mesh is given back."""

from typing import Callable, NamedTuple, Optional, Set, Tuple

import numpy as np

from pythontk.geo_utils.pointcloud import PointCloud
from pythontk.geo_utils.surface_pins import PinnedPoints, SurfacePins
from pythontk.math_utils.triangle_tree import TriangleTree


class _SharedEdges(NamedTuple):
    """Edges between two faces of a mesh, a row each; the rows of two are its two sides."""

    #: The two vertices, the lower first, and where they stand.
    ends: np.ndarray
    at: np.ndarray
    #: On either side, where the third corner of the triangle there stands, that triangle, the face it is of,
    #: and the way it looks.
    across: np.ndarray
    triangles: np.ndarray
    faces: np.ndarray
    looks: np.ndarray
    #: Whether the surface folds there.
    folds: np.ndarray

    def of(self, rows: np.ndarray) -> "_SharedEdges":
        """These *rows* of them."""
        return _SharedEdges(*(each[rows] for each in self))

    def beside(self, others: "_SharedEdges", marked: np.ndarray, along: float) -> np.ndarray:
        """Which of *others*, edges of another mesh, lie along one of these that is *marked*: at their ends and
        at two places between, no farther off than *along* times their length, or, where both fold, than their
        length, and with their two faces on either side of it."""
        start, way = self.at[:, 0], self.at[:, 1] - self.at[:, 0]
        square = np.maximum(np.einsum("ij,ij->i", way, way), 1e-300)
        into = self.across - start[:, None]
        into -= (np.einsum("nij,nj->ni", into, way) / square[:, None])[..., None] * way[:, None]
        into, turn = self._unit(into), self.looks[:, 0] - self.looks[:, 1]
        into = into[:, 0] - into[:, 1]
        tree = TriangleTree(self.at.reshape(-1, 3), np.arange(2 * len(way)).reshape(-1, 2)[:, [0, 1, 1]])
        long = np.linalg.norm(others.at[:, 1] - others.at[:, 0], axis=1)
        reach = np.where(others.folds, long, along * long)
        found, first = np.unique(others.ends, return_inverse=True)
        first = first.reshape(-1, 2)
        spots, farthest = np.zeros((len(found), 3)), np.zeros(len(found))
        spots[first] = others.at
        np.maximum.at(farthest, first, reach[:, None])
        away = tree.nearest(spots, within=farthest).distances
        found = np.flatnonzero((away[first] <= reach[:, None]).all(axis=1))
        for share in (0.25, 0.75):
            spots = others.at[found, 0] * (1 - share) + others.at[found, 1] * share
            near = tree.nearest(spots, within=reach[found])
            hit = near.triangles
            close = near.distances <= along * long[found]
            fine = (hit >= 0) & marked[hit] & (self.folds[hit] | close)
            found, spots, hit, close = found[fine], spots[fine], hit[fine], close[fine]
            place = np.clip(np.einsum("ij,ij->i", spots - start[hit], way[hit]) / square[hit], 0, 1)
            place = start[hit] + place[:, None] * way[hit]
            # Where a place inside a face lies and the way it looks tell which side it is on.
            off = self._unit(spots[:, None] + (others.across[found] - spots[:, None]) / 3 - place[:, None])
            sides = np.einsum("nij,nj->ni", off, into[hit]) + np.einsum("nij,nj->ni", others.looks[found], turn[hit])
            like = np.where(sides[:, :1] > 0, 0, 1) ^ [0, 1]  # the side of it each of the two is to be on
            like = np.einsum("nij,nij->ni", others.looks[found], self.looks[hit[:, None], like]).min(axis=1) > 0
            found = found[(sides[:, 0] * sides[:, 1] < 0) & (close | like)]
        return found

    @staticmethod
    def _unit(ways: np.ndarray) -> np.ndarray:
        """*ways* as unit vectors; zeros for one of no length."""
        return ways / np.maximum(np.linalg.norm(ways, axis=-1, keepdims=True), 1e-300)


class MeshCorners(NamedTuple):
    """A mesh by the corners of its faces, as a host reads it.

    What it carries is given beside it, a row a corner. Two that are matched (:meth:`carry`) are read
    in one space. It stands in for the hosts' own transfers, which take a corner at a hard edge for a
    point: either side is as near, and its normal came out up to 180 degrees off (measured).
    """

    #: ``(n, 3)``: its vertices.
    points: np.ndarray
    #: How many corners each face has, and the vertex each corner is of, face by face.
    counts: np.ndarray
    vertices: np.ndarray
    #: ``(m, 3)``: its triangles, each as three corners (rows of ``vertices``), going round so that
    #: they look the way the surface does.
    triangles: np.ndarray

    #: How far two meshes of the same faces may stand apart and be matched by number, and how much
    #: farther than the nearest surface one that looks the right way may be: shares of the size.
    REACH = 0.02
    #: How nearly a surface must look a corner's way (a cosine) to be the one it lies on: less than a
    #: square corner's two sides do.
    LIKE = 0.25
    #: How far off a marked edge one may run and still lie along it, as a share of its own length: the chord
    #: of a sixteenth of a circle does. Where both fold, by more than this angle (a cosine), as far as it is long.
    ALONG = 0.05
    FOLD = 0.866

    @staticmethod
    def turned(normals: np.ndarray, matrix: np.ndarray, back: bool = False) -> np.ndarray:
        """*normals* (rows of three), as unit vectors, on a mesh that *matrix* moves (``(4, 4)``, for
        column vectors); *back*, from where it put them."""
        x, y, z = turn = np.asarray(matrix, dtype=float).reshape(4, 4)[:3, :3]
        if not back:
            # The cofactors turn a normal as the inverse transpose does, and are there for a flat scale too.
            way = -1 if np.linalg.det(turn) < 0 else 1
            turn = way * np.stack([np.cross(y, z), np.cross(z, x), np.cross(x, y)]).T
        normals = np.asarray(normals, dtype=float) @ turn
        return normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-300)

    @staticmethod
    def turned_from(normals: np.ndarray, shown: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """What to give a mesh so that it shows *normals*, where something between turns each its own way (a
        skin in a pose).

        Parameters:
            normals: Unit vectors, rows of three.
            shown: What it shows of any normals it is given: asked four times, which tells how each is
                turned, stretched and sheared. One that tells nothing (flattened) is given as it is wanted.
        """
        normals = np.asarray(normals, dtype=float)
        ways = np.concatenate([np.eye(3), np.full((1, 3), 3**-0.5)])
        x, y, z, all_three = (np.asarray(shown(np.tile(way, (len(normals), 1))), dtype=float) for way in ways)
        turn = np.stack([x, y, z], axis=2)  # each way's length is lost: what the three make together tells it
        given, told = normals.copy(), np.abs(np.linalg.det(turn)) > 1e-6
        turn = turn[told] * np.linalg.solve(turn[told], all_three[told][..., None]).transpose(0, 2, 1)
        given[told] = np.linalg.solve(turn, normals[told][..., None])[..., 0]
        return given / np.maximum(np.linalg.norm(given, axis=1, keepdims=True), 1e-300)

    def placed(self, matrix: np.ndarray) -> "MeshCorners":
        """The mesh where *matrix* puts it, as :meth:`turned` takes one; a mirroring one leaves it facing
        out, as an application draws it."""
        matrix = np.asarray(matrix, dtype=float).reshape(4, 4)
        points = np.asarray(self.points, dtype=float) @ matrix[:3, :3].T + matrix[:3, 3]
        mirrored = np.linalg.det(matrix[:3, :3]) < 0
        return self._replace(points=points, triangles=self.triangles[:, ::-1] if mirrored else self.triangles)

    def joined_in_place(self, within: float) -> np.ndarray:
        """The vertices that an edge no longer than *within* joins, in order: the angle a face has there is
        rounding, and with it a soft normal that is weighed by angle, another one each time it is worked out."""
        vertices, ends = np.asarray(self.vertices, dtype=np.int64), np.cumsum(np.asarray(self.counts, dtype=np.int64))
        after = np.arange(len(vertices)) + 1
        after[ends - 1] = ends - self.counts
        pairs, points = np.stack([vertices, vertices[after]], axis=1), np.asarray(self.points, dtype=float)
        with np.errstate(invalid="ignore"):
            short = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1) <= within
        return np.unique(pairs[short])

    def same_faces(self, other: "MeshCorners") -> bool:
        """Whether the two join the same vertices, by number, into the same faces."""
        return (
            len(self.points) == len(other.points)
            and np.array_equal(self.counts, other.counts)
            and np.array_equal(self.vertices, other.vertices)
        )

    def most_like(self, *others: "MeshCorners") -> int:
        """Which of *others*, meshes of the same faces, has the shape nearest to this one's, wherever each
        stands: its place among them, the first of equals."""
        apart = [np.asarray(other.points, dtype=float) - self.points for other in others]
        return int(np.argmin([np.linalg.norm(each - each.mean(axis=0), axis=1).mean() for each in apart]))

    def carry(
        self, values: np.ndarray, other: "MeshCorners", by_place: bool = True, pins: Optional[PinnedPoints] = None
    ) -> np.ndarray:
        """What each corner of *other* takes of *values*, those of this mesh's corners: ``(k, width)``.

        By number where the two have the same faces and most vertices stand where their twins do: it is
        exact there, where a place is not (two faces meet at a hard edge, or lie on each other). Else by
        place: from the nearest surface that looks the corner's way, on the corner's own side of an
        edge; where none near does, from the nearest. So do like parts there that were joined in another
        order, each of which has the numbers of the other (``PointCloud.traded``).

        Parameters:
            values: ``(corners, width)``; ``nan`` where a corner has none.
            by_place: ``False`` matches by number wherever the two stand.
            pins: The places of *other*'s corners (:meth:`pins`), where they are found already: finding
                them is what takes the time.

        Returns:
            ``nan`` where there is no surface to take from, or it has none there.

        Raises:
            ValueError: Matched by number, without the same faces.
        """
        values = self._rows(values)
        same = self.same_faces(other)
        if not by_place and not same:
            raise ValueError("Source and target meshes do not have the same topology")
        if not same or (by_place and not self._stands_on(other)):
            return self._read(self.pins(other) if pins is None else pins, values)
        taken = values.copy()
        traded = self._traded(other) if by_place else np.zeros(0, dtype=bool)
        if traded.any():  # those parts alone, one with the other
            mine, theirs = (m._replace(triangles=m.triangles[traded[m.triangles[:, 0]]]) for m in (self, other))
            taken[traded] = mine._read(mine.pins(theirs), values)[traded]
        return taken

    def carry_normals(
        self,
        normals: np.ndarray,
        other: "MeshCorners",
        own: Optional[np.ndarray] = None,
        by_place: bool = True,
        pins: Optional[PinnedPoints] = None,
    ) -> np.ndarray:
        """:meth:`carry` for *normals*: each a unit vector again, and *own*, the normals *other* has
        (zeros when ``None``), where it takes none."""
        given = self.carry(normals, other, by_place, pins)
        long = np.linalg.norm(given, axis=1, keepdims=True)
        own = np.zeros_like(given) if own is None else np.asarray(own, dtype=float)
        fine = long > 1e-6  # no: opposite ones cancel out
        return np.where(fine, given / np.where(fine, long, 1.0), own)

    def carry_lines(self, lines: np.ndarray, other: "MeshCorners") -> np.ndarray:
        """The edges of *other*, a mesh reduced or made anew from this one, that lie along those of this mesh
        marked some way (hard): ``(k, 2)`` vertex numbers, the lower first.

        One does that runs beside a marked edge, the two faces it joins on either side of that. Where a
        marked fold has no edge left along it, the nearest that folds as it does takes the mark, unless it lies
        along an unmarked fold. Where the surface does not fold, none does: the nearest stood in pieces to
        either side of the line, and turned the shading farther off than no mark did (measured, on a ball and
        a torus). Between two faces that lie on two marked all round, as in a mesh shaded face by face,
        every edge does.

        Parameters:
            lines: The marked edges, ``(m, 2)`` vertex numbers. One that only one face has is left out, in
                *other* too: nothing is parted there.
        """
        lines = np.sort(np.asarray(lines, dtype=np.int64).reshape(-1, 2), axis=1)
        if not len(lines) or (self.same_faces(other) and self._stands_on(other)):
            return lines
        mine, theirs = self._shared_edges(), other._shared_edges()
        marked = np.isin(mine.ends @ [len(self.points), 1], lines @ [len(self.points), 1])
        if not marked.any():
            return theirs.ends[:0]
        taken, count = np.zeros(len(theirs.ends), dtype=bool), len(self.counts)
        round_about = np.bincount(mine.faces.ravel(), minlength=count)
        round_about = (round_about > 0) & (round_about == np.bincount(mine.faces[marked].ravel(), minlength=count))
        if round_about[mine.faces].all(axis=1).any():
            middles = np.asarray(other.points, dtype=float)[other.vertices[other.triangles]].mean(axis=1)
            surface = SurfacePins(np.asarray(self.points, dtype=float)[self.vertices[self.triangles]])
            under = self._of_face()[surface.pin(middles, other._looks()).triangles][theirs.triangles]
            taken = (under[:, 0] != under[:, 1]) & round_about[under].all(axis=1)
        kept, left = marked | mine.folds, np.flatnonzero(~taken)  # an unmarked fold too, for what lies along that one
        taken[left[mine.of(kept).beside(theirs.of(left), marked[kept], self.ALONG)]] = True
        return theirs.ends[taken]

    def _of_face(self) -> np.ndarray:
        """The face each triangle is of."""
        return np.repeat(np.arange(len(self.counts)), self.counts)[self.triangles[:, 0]]

    def _looks(self) -> np.ndarray:
        """Which way each triangle looks; zeros for one with no width."""
        return np.nan_to_num(SurfacePins.looks(np.asarray(self.points, dtype=float)[self.vertices[self.triangles]]))

    def _shared_edges(self) -> "_SharedEdges":
        """The edges between two faces."""
        points, corners = np.asarray(self.points, dtype=float), self.vertices[self.triangles].astype(np.int64)
        ends = np.sort(np.stack([corners, np.roll(corners, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
        across, faces = np.roll(corners, -2, axis=1).ravel(), self._of_face()
        numbers = ends @ [len(points), 1]
        order = np.argsort(numbers, kind="stable")
        pairs = np.stack([order[:-1], order[1:]], axis=1)[numbers[order[1:]] == numbers[order[:-1]]]
        pairs = pairs[faces[pairs[:, 0] // 3] != faces[pairs[:, 1] // 3]]
        pairs = pairs[np.unique(numbers[pairs[:, 0]], return_index=True)[1]]
        looks = self._looks()[pairs // 3]
        folds = np.einsum("ij,ij->i", looks[:, 0], looks[:, 1]) < self.FOLD
        ends = ends[pairs[:, 0]]
        return _SharedEdges(ends, points[ends], points[across[pairs]], pairs // 3, faces[pairs // 3], looks, folds)

    def _rows(self, values: np.ndarray) -> np.ndarray:
        """*values*, a row a corner of this mesh."""
        values = np.asarray(values, dtype=float)
        return values.reshape(len(self.vertices), values.shape[-1] if values.ndim > 1 else 1)

    def _stands_on(self, other: "MeshCorners") -> bool:
        """Whether most vertices stand where their twins, by number, do."""
        if not len(self.points):
            return True
        points = np.asarray(self.points, dtype=float)
        apart = np.linalg.norm(points - np.asarray(other.points, dtype=float), axis=1)
        return float(np.median(apart)) <= self.REACH * float(np.linalg.norm(np.ptp(points, axis=0)))

    def _traded(self, other: "MeshCorners") -> np.ndarray:
        """The corners of *other*, a mesh of the same faces, whose vertex has the number of another's."""
        points = np.asarray(self.points, dtype=float), np.asarray(other.points, dtype=float)
        within = 32 * 2.0**-23 * float(np.abs(points[0]).max(initial=0.0))  # one place, in single precision
        if not (np.abs(points[1] - points[0]) > within).any():
            return np.zeros(len(self.vertices), dtype=bool)
        return PointCloud.traded(*points, other.vertices[other.triangles], within)[other.vertices]

    def pins(self, other: "MeshCorners") -> PinnedPoints:
        """The place on this mesh each corner of *other* stands on, by :meth:`carry`'s rule of place;
        ``-1`` for a corner of no triangle, or where this mesh has no surface."""
        surface = SurfacePins(np.asarray(self.points, dtype=float)[self.vertices[self.triangles]])
        corners = np.asarray(other.points, dtype=float)[other.vertices[other.triangles]]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        largest = np.argsort(-(cross**2).sum(axis=1), kind="stable")
        corners = corners[largest]
        # Each corner once, in the largest of the triangles its face is cut into there.
        which, at = np.unique(other.triangles[largest], return_index=True)
        ways = np.repeat(SurfacePins.looks(corners), 3, axis=0)[at]
        asked, stands = SurfacePins.inside(corners).reshape(-1, 3)[at], corners.reshape(-1, 3)[at]
        found = surface.pin(asked)
        held = found.triangles >= 0
        off = np.flatnonzero(held)
        off = off[np.einsum("ij,ij->i", ways[off], surface.ways[found.triangles[off]]) <= self.LIKE]
        if len(off):
            reach = found.away[off] + self.REACH * surface.size
            again = surface.pin(asked[off], ways[off], like=self.LIKE, within=reach)
            better = again.triangles >= 0
            found.triangles[off[better]], found.away[off[better]] = again.triangles[better], again.away[better]
        count, held = len(other.vertices), np.flatnonzero(held)
        triangles, shares, away = np.full(count, -1), np.full((count, 3), np.nan), np.full(count, np.inf)
        rows = which[held]
        triangles[rows], away[rows] = found.triangles[held], found.away[held]
        shares[rows] = surface.shares(stands[held], found.triangles[held])
        return PinnedPoints(triangles, shares, away)

    def _read(self, pins: PinnedPoints, values: np.ndarray) -> np.ndarray:
        """What this mesh's corners carry, *values*, at each of the *pins*: of the corners
        round it, those that have a value; ``nan`` where the one it is nearest has none."""
        taken = np.full((len(pins.triangles), values.shape[1]), np.nan)
        rows = np.flatnonzero(pins.triangles >= 0)
        each, shares = values[self.triangles[pins.triangles[rows]]], np.maximum(pins.shares[rows], 0.0)
        none = np.isnan(each).any(axis=2)
        fine = ~none[np.arange(len(rows)), shares.argmax(axis=1)]
        rows, shares = rows[fine], np.where(none, 0.0, shares)[fine]
        shares /= shares.sum(axis=1, keepdims=True)
        taken[rows] = np.einsum("ni,nik->nk", shares, np.nan_to_num(each[fine]))
        return taken

    def parted(self, values: np.ndarray, apart: float = 0.01) -> Set[Tuple[int, int]]:
        """The edges, by their two vertices (the lower first), across which the corners carry other
        *values*, farther than *apart*: with normals, what shows as a hard edge; with colors, a border.
        One that has a value beside one that has none (``nan``) is parted from it."""
        values = self._rows(values)
        after = np.arange(1, len(self.vertices) + 1)
        faces = self.counts > 0
        after[np.cumsum(self.counts)[faces] - 1] = (np.cumsum(self.counts) - self.counts)[faces]
        corners = np.stack([np.arange(len(self.vertices)), after], axis=1)
        order = np.argsort(self.vertices[corners], axis=1, kind="stable")
        corners = np.take_along_axis(corners, order, axis=1)
        low, high = self.vertices[corners].T
        order = np.lexsort((high, low))
        corners, low, high = corners[order], low[order], high[order]
        same = (low[1:] == low[:-1]) & (high[1:] == high[:-1])
        one, two = values[corners[1:]], values[corners[:-1]]
        off = np.linalg.norm(np.nan_to_num(one - two), axis=2)
        off = np.where((np.isnan(one) != np.isnan(two)).any(axis=2), np.inf, off).max(axis=1, initial=0.0)
        found = np.flatnonzero(same & (off > apart))
        return set(zip(low[found].tolist(), high[found].tolist()))

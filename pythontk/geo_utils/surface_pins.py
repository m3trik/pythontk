# !/usr/bin/python
# coding=utf-8
"""Where on a surface each of many points stands, so that what the surface carries can be read there."""

from typing import Callable, NamedTuple, Optional, Union

import numpy as np
from numpy.typing import ArrayLike

from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.triangle_tree import TriangleTree


class PinnedPoints(NamedTuple):
    """The places :meth:`SurfacePins.pin` found, a row a point."""

    #: The triangle each point stands on, as its row in the surface; ``-1`` for none.
    triangles: np.ndarray
    #: How much each corner of it counts there, ``(n, 3)``; ``nan`` for none.
    shares: np.ndarray
    #: How far the point is from there; ``inf`` for none.
    away: np.ndarray

    def read(self, corners: ArrayLike) -> np.ndarray:
        """What the surface carries at each pin, ``(n, k)``.

        Parameters:
            corners: Its values by triangle corner, ``(m, 3, k)``: normals, colors, weights, or where
                a pose takes each corner.
        """
        corners = np.asarray(corners, dtype=float)
        if not len(corners):
            return np.full((len(self.triangles), corners.shape[-1]), np.nan)
        return np.einsum("ni,nik->nk", self.shares, corners[self.triangles])


class SurfacePins:
    """A surface, read once, to find the places of it that points stand on.

    The nearest place alone is often the wrong one: where two layers lie close, or two faces meet at a
    hard edge, the other side is as near. So a point can say which way its own surface looks.

    Parameters:
        corners: The surface's triangles, ``(m, 3, 3)``.

    Example:
        pins = SurfacePins(corners).pin(points, ways=normals)
        carried = pins.read(corner_colors)
        pins = SurfacePins(corners).pin_mesh(vertices, triangles)  # a whole mesh, made from this one
    """

    def __init__(self, corners: ArrayLike):
        self.corners = np.asarray(corners, dtype=float).reshape(-1, 3, 3)
        #: Which way each triangle looks, a unit vector; ``nan`` for one with no width, which none is
        #: pinned to.
        self.ways = self.looks(self.corners)
        spots = self.corners.reshape(-1, 3)
        spots = spots[np.isfinite(spots).all(axis=1)]
        #: Its box's diagonal.
        self.size = float(np.linalg.norm(np.ptp(spots, axis=0))) if len(spots) else 0.0
        #: How far apart two places here can read in single precision and be one.
        self.near = 4 * 2.0**-23 * max(self.size, float(np.abs(spots).max(initial=0.0)))
        self._wide = np.isfinite(self.ways).all(axis=1)
        self._tree = TriangleTree(self.corners.reshape(-1, 3), np.arange(3 * len(self.corners)))

    @staticmethod
    def looks(corners: ArrayLike) -> np.ndarray:
        """Which way each of the triangles *corners* looks, ``(m, 3)``; ``nan`` for one with no width."""
        corners = np.asarray(corners, dtype=float).reshape(-1, 3, 3)
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        with np.errstate(invalid="ignore", divide="ignore"):
            return cross / np.linalg.norm(cross, axis=1, keepdims=True)

    @staticmethod
    def inside(corners: ArrayLike, by: float = 0.05) -> np.ndarray:
        """The triangles *corners*, each corner moved a share *by* of the way to its middle: asked there,
        a corner is pinned on its own side of a hard edge or of a border between colors."""
        corners = np.asarray(corners, dtype=float).reshape(-1, 3, 3)
        return corners + by * (corners.mean(axis=1, keepdims=True) - corners)

    def shares(self, points: ArrayLike, triangles: ArrayLike) -> np.ndarray:
        """The place nearest each of *points* on a triangle given for it (its row), as shares of the
        triangle's corners, ``(n, 3)``."""
        return MathUtils._triangle_weights(
            np.asarray(points, dtype=float), *(self.corners[triangles, corner] for corner in range(3))
        )

    def pin(
        self,
        points: ArrayLike,
        ways: Optional[ArrayLike] = None,
        like: float = 0.0,
        within: Optional[Union[float, ArrayLike]] = None,
        keep: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    ) -> PinnedPoints:
        """The place nearest each of *points*, on a triangle that looks its way.

        Parameters:
            points: ``(n, 3)``.
            ways: Which way the triangle must look, ``(n, 3)``: the point's own normal, or its opposite
                for a place that faces it. A row of zeros or ``nan`` takes any, as ``None`` does for all.
            like: How nearly it must: more than this cosine of the angle between the two.
            within: How far to look, one distance or one a point; everywhere when ``None``.
            keep: ``keep(points, triangles)``: which further pairs count, as booleans, given two arrays
                of row numbers.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        reach = None if within is None else np.broadcast_to(np.asarray(within, dtype=float), len(points))
        given = None if ways is None else np.nan_to_num(np.asarray(ways, dtype=float).reshape(-1, 3))
        any_way = None if given is None else ~given.any(axis=1)

        def counts(rows: np.ndarray, triangles: np.ndarray) -> np.ndarray:
            fine = self._wide[triangles]
            if given is not None:
                fine &= any_way[rows] | (np.einsum("ij,ij->i", given[rows], self.ways[triangles]) > like)
            return fine & keep(rows, triangles) if keep else fine

        if keep is None:  # what is nearest at all looks the right way nearly everywhere, and is found sooner
            found = self._tree.nearest(points, within=reach)
            triangles, away = found.triangles.copy(), found.distances.copy()
            rest = np.flatnonzero(triangles >= 0)
            rest = rest[~counts(rest, triangles[rest])]
            if len(rest):
                again = self._tree.nearest(
                    points[rest],
                    within=None if reach is None else reach[rest],
                    keep=lambda rows, others: counts(rest[rows], others),
                )
                triangles[rest], away[rest] = again.triangles, again.distances
        else:
            found = self._tree.nearest(points, within=reach, keep=counts)
            triangles, away = found.triangles, found.distances
        shares = np.full((len(points), 3), np.nan)
        held = np.flatnonzero(triangles >= 0)
        shares[held] = self.shares(points[held], triangles[held])
        return PinnedPoints(triangles, shares, away)

    def pin_mesh(self, points: ArrayLike, triangles: ArrayLike) -> PinnedPoints:
        """The place each vertex of another mesh stands on: a reduced, smoothed or rebuilt copy of this
        surface, or a layer over it.

        Each takes the nearest place. Where a part of the mesh then faces the surface otherwise than a
        larger part it joins does, as where a few vertices of a lower lip lie nearer the upper one, its
        vertices are asked for a place that looks the other way, each no farther off than its longest
        edge; where most of them find one, they take it. A lining faces the surface all over, and stays.

        What it still gets wrong: a layer that stands off the surface takes the other's place between two
        parts that lie close (an arm and the body). Of a person's vertices that is 3% with the layer 0.07%
        of the size off, and 13% at 0.4%; by the nearest place alone, 5% and 13%.

        Parameters:
            points: The mesh's vertices, ``(n, 3)``. One that no triangle joins takes the nearest place.
            triangles: Vertex indices, three a triangle. Which way round each goes does not matter.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        rows = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        rows = self._wound_alike(rows[np.isfinite(points[rows]).all(axis=(1, 2))])
        near, count = self.pin(points), len(points)
        cross = np.cross(points[rows[:, 1]] - points[rows[:, 0]], points[rows[:, 2]] - points[rows[:, 0]])
        looks = np.stack([np.bincount(rows.ravel(), np.repeat(cross[:, k], 3), count) for k in range(3)], axis=1)
        #: Whether each looks as its place does: 1, or -1 for against it, and 0 where nothing says.
        side, held = np.zeros(count), near.triangles >= 0
        side[held] = np.sign(np.einsum("ij,ij->i", looks[held], self.ways[near.triangles[held]]))
        edges = np.unique(np.sort(np.concatenate([rows[:, :2], rows[:, 1:], rows[:, ::2]]), axis=1), axis=0)
        a, b = edges.T
        part = np.asarray(MathUtils.connected_components(count, edges[side[a] == side[b]]), dtype=np.int64)
        size, beside = np.bincount(part, minlength=count), np.zeros(count, dtype=np.int64)
        for here, there in ((a, b), (b, a)):
            other = side[here] * side[there] < 0
            np.maximum.at(beside, part[here[other]], size[part[there[other]]])
        asked = np.flatnonzero(size[part] < beside[part])
        if not len(asked):
            return near
        longest, long = np.zeros(count), np.linalg.norm(points[a] - points[b], axis=1)
        np.maximum.at(longest, a, long)
        np.maximum.at(longest, b, long)
        again = self.pin(points[asked], -side[asked, None] * looks[asked], within=longest[asked])
        found = again.triangles >= 0
        most = 2 * np.bincount(part[asked], found, count) > size
        taken = found & most[part[asked]]
        for kept, given in zip(near, again):
            kept[asked[taken]] = given[taken]
        return near

    @staticmethod
    def _wound_alike(rows: np.ndarray) -> np.ndarray:
        """The triangles *rows*, those of each part joined by its edges made to go round the same way."""
        start, end = rows.ravel(), np.roll(rows, -1, axis=1).ravel()
        order = np.lexsort((np.maximum(start, end), np.minimum(start, end)))
        low, high = np.minimum(start, end)[order], np.maximum(start, end)[order]
        shared = np.flatnonzero((low[1:] == low[:-1]) & (high[1:] == high[:-1]))
        one, other = order[shared], order[shared + 1]
        against = start[one] == start[other]  # both run along the edge the same way
        if not against.any():
            return rows
        # Each triangle stands twice, as it is and turned; what goes with what are then two parts.
        count = len(rows)
        first, second = one // 3, other // 3
        turned = np.concatenate([[first, second + count * against], [first + count, second + count * ~against]], axis=1)
        part = np.asarray(MathUtils.connected_components(2 * count, turned.T))
        return np.where((part[:count] > part[count:])[:, None], rows[:, ::-1], rows)

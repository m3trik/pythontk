# !/usr/bin/python
# coding=utf-8
"""``TriangleTree``: the point of a triangle mesh nearest each of many points, exact and fast.

``MathUtils.nearest_triangles`` tries every triangle for every point. This holds the triangles in
a tree of boxes and tries only those whose box could hold a nearer one, so the answer is the same
and a dense mesh takes a fraction of a second where trying them all takes minutes. It also answers
what an application's own search cannot be asked: the nearest triangle *of those that* pass a test
of the caller's (another part's, one that faces the same way).

Prior art: an application's own search needs its scene and takes one call a point; ``scipy``'s tree holds points, not triangles; ``libigl`` and
``trimesh`` are compiled dependencies no host ships. This is numpy alone.
"""

from typing import Callable, NamedTuple, Optional, Union

import numpy as np
from numpy.typing import ArrayLike

from pythontk.math_utils._clustering import _MathClusteringInternal


class NearestTriangles(NamedTuple):
    """What :meth:`TriangleTree.nearest` found, a row a point."""

    #: How far each point is from the surface; ``inf`` where none was found.
    distances: np.ndarray
    #: The triangle each is nearest, as its row in the triangles given; ``-1`` where none was found.
    triangles: np.ndarray
    #: The point of it that is nearest, ``(n, 3)``; ``nan`` where none was found.
    spots: np.ndarray


class TriangleTree:
    """A triangle mesh, held so that the surface nearest any point is found quickly.

    Parameters:
        points: The vertices, a row each (x, y, z; further values ignored).
        triangles: Vertex indices, three a triangle (flat, or a row each). One with a corner that is
            no finite number is nearest nothing. One whose corners repeat (``a, b, b``) is the
            segment between them, so a tree of edges is one of those.

    Example:
        tree = TriangleTree(vertices, triangles)
        distances, hits, spots = tree.nearest(points)
    """

    #: The most triangles a leaf holds.
    _LEAF = 4
    #: The points searched at a time: what a processor's cache holds is searched soonest.
    _CHUNK = 10_000
    #: The point-and-box pairs held at a time, past which the points are searched in halves.
    _PAIRS = 2_000_000

    def __init__(self, points: ArrayLike, triangles: ArrayLike):
        rows = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        vertices = np.asarray(points, dtype=float)
        vertices = (
            vertices.reshape(len(vertices), -1)[:, :3]
            if len(vertices)
            else np.empty((0, 3))
        )
        #: Each triangle's corners, ``(m, 3, 3)``, in the order given.
        self.corners = vertices[rows] if len(rows) else np.empty((0, 3, 3))
        order = np.flatnonzero(np.isfinite(self.corners).all(axis=(1, 2)))
        count, depth = len(order), 0
        while (count >> depth) > self._LEAF:
            depth += 1
        low, high = self.corners.min(axis=1), self.corners.max(axis=1)
        middle = (low + high) / 2
        for level in range(depth):  # each box cut in half across its longest side
            starts = (np.arange(1 << level, dtype=np.int64) * count) >> level
            box = np.repeat(np.arange(1 << level), np.diff(np.r_[starts, count]))
            held = middle[order]
            sides = np.maximum.reduceat(held, starts) - np.minimum.reduceat(
                held, starts
            )
            order = order[
                np.lexsort((held[np.arange(count), sides.argmax(axis=1)[box]], box))
            ]
        self._order, self._depth = order, depth
        self._place = np.full(len(rows), -1, dtype=np.int64)
        self._place[order] = np.arange(count)
        self._sorted = self.corners[order]
        self._starts = np.r_[(np.arange(1 << depth, dtype=np.int64) * count) >> depth, count]
        #: Each level's boxes, the whole mesh's first.
        self._boxes = []
        if count:
            starts = self._starts[:-1]
            self._boxes.append(
                (
                    np.minimum.reduceat(low[order], starts),
                    np.maximum.reduceat(high[order], starts),
                )
            )
            for _ in range(depth):
                low, high = self._boxes[-1]
                self._boxes.append(
                    (np.minimum(low[::2], low[1::2]), np.maximum(high[::2], high[1::2]))
                )
            self._boxes.reverse()

    def __len__(self) -> int:
        """The triangles that can be found: those whose corners are finite numbers."""
        return len(self._order)

    def nearest(
        self,
        points: ArrayLike,
        *,
        within: Optional[Union[float, ArrayLike]] = None,
        start: Optional[ArrayLike] = None,
        keep: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    ) -> NearestTriangles:
        """The surface nearest each of *points*.

        Parameters:
            points: A row each (x, y, z).
            within: How far to look, one distance or one a point: what stands at that distance or
                past it is not found. Everywhere when ``None``.
            start: A triangle a point to begin from (its row in the triangles given), where one
                near it is known: the answer is the same, and comes sooner. Not with *keep*.
            keep: ``keep(points, triangles)``: which pairs count, as booleans, given two arrays of
                row numbers. The nearest triangle of those is found.

        Returns:
            :class:`NearestTriangles`. A point that is no finite number is near nothing. Which of
            several triangles equally near is named (those that share the edge a point is nearest)
            is not said, and is the same each time.
        """
        points = np.asarray(points, dtype=float)
        points = (
            points.reshape(len(points), -1)[:, :3] if len(points) else np.empty((0, 3))
        )
        count = len(points)
        reach = np.full(count, np.inf)
        if within is not None:
            reach[:] = np.square(np.asarray(within, dtype=float))
        hits, spots = np.full(count, -1, dtype=np.int64), np.full((count, 3), np.nan)
        if len(self):
            for first in range(0, count, self._CHUNK):
                part = slice(first, first + self._CHUNK)
                allowed = (
                    None
                    if keep is None
                    else lambda p, t: keep(p + first, self._order[t])
                )
                begin = (
                    None
                    if start is None or keep
                    else self._place[np.asarray(start)[part]]
                )
                self._search(
                    points[part], reach[part], hits[part], spots[part], begin, allowed
                )
        found = hits >= 0
        return NearestTriangles(
            np.where(found, np.sqrt(reach), np.inf),
            np.where(found, self._order[hits] if len(self) else -1, -1),
            spots,
        )

    def _search(self, points, reach, hits, spots, start, allowed) -> None:
        """Fill *reach* (squared), *hits* (sorted rows) and *spots* for *points*, in place."""
        every = np.arange(len(points))
        if start is not None:
            known = every[start >= 0]
            self._measure(points, known, start[known], reach, hits, spots, None)
        else:  # down to the nearest leaf at each fork: seldom the nearest triangle, always a near one
            box = np.zeros(len(points), dtype=np.int64)
            for level in range(1, self._depth + 1):
                left = self._box_distances(level, 2 * box, points)
                box = 2 * box + (self._box_distances(level, 2 * box + 1, points) < left)
            self._measure_leaves(points, every, box, reach, hits, spots, allowed)
            if allowed is not None:
                begun = every[hits >= 0]
                self._widen(points, every[hits < 0], box, reach, hits, spots, allowed)
                every = begun
        self._descend(points, every, reach, hits, spots, allowed)

    def _widen(self, points, rows, box, reach, hits, spots, allowed) -> None:
        """Search about each of *rows*, whose nearest leaf (*box*) holds no triangle that is kept,
        ever farther out until one is found: with no distance to beat, a search opens every leaf."""
        rows = rows[np.isfinite(points[rows]).all(axis=1)]
        low, high = (side[box[rows]] for side in self._boxes[-1])
        look = ((high - low) ** 2).sum(axis=1) + self._box_distances(
            self._depth, box[rows], points[rows]
        )
        low, high = (side[0] for side in self._boxes[0])
        across = np.maximum(np.abs(points[rows] - low), np.abs(points[rows] - high))
        most = np.minimum(reach[rows], 1.001 * (across**2).sum(axis=1) + 1e-300)
        given = reach[rows].copy()
        look = np.maximum(look, 1e-12 * most)
        while len(rows):
            reach[rows] = np.minimum(look, given)
            self._descend(points, rows, reach, hits, spots, allowed)
            none = hits[rows] < 0
            over = none & (look >= most)
            reach[rows[over]] = given[over]
            left = none & ~over
            rows, look, most, given = (
                rows[left],
                8 * look[left],
                most[left],
                given[left],
            )

    def _descend(self, points, every, reach, hits, spots, allowed) -> None:
        """Measure *every* (rows of *points*) to each box that could still hold a nearer triangle."""
        rows, box = every, np.zeros(len(every), dtype=np.int64)
        away = self._box_distances(0, box, points[rows])
        for level in range(1, self._depth + 1):
            if (
                len(rows) > self._PAIRS and len(every) > 1
            ):  # too wide a search to hold at once
                for half in np.array_split(every, 2):
                    self._descend(points, half, reach, hits, spots, allowed)
                return
            rows, box = np.repeat(rows, 2), np.repeat(2 * box, 2)
            box[1::2] += 1
            away = self._box_distances(level, box, points[rows])
            near = away < reach[rows]
            rows, box, away = rows[near], box[near], away[near]
        order = np.lexsort((away, rows))
        rows, box, away = rows[order], box[order], away[order]
        most = 1
        while len(
            rows
        ):  # each point's nearest leaf, then ever more of those still near enough
            starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
            first = (
                np.arange(len(rows))
                - np.repeat(starts, np.diff(np.r_[starts, len(rows)]))
                < most
            )
            self._measure_leaves(
                points, rows[first], box[first], reach, hits, spots, allowed
            )
            near = ~first & (away < reach[rows])
            rows, box, away, most = rows[near], box[near], away[near], 2 * most

    def _box_distances(
        self, level: int, box: np.ndarray, points: np.ndarray
    ) -> np.ndarray:
        """How far, squared, each point is from its box at *level*."""
        low, high = self._boxes[level]
        off = np.maximum(np.maximum(low[box] - points, points - high[box]), 0.0)
        return np.einsum("ij,ij->i", off, off)

    def _measure_leaves(
        self, points, rows, leaves, reach, hits, spots, allowed
    ) -> None:
        """Each of *rows* measured to every triangle of its leaf."""
        first, size = self._starts[leaves], np.diff(self._starts)[leaves]
        pair = np.repeat(np.arange(len(rows)), size)
        triangles = (
            np.arange(size.sum())
            - np.repeat(np.cumsum(size) - size, size)
            + first[pair]
        )
        self._measure(points, rows[pair], triangles, reach, hits, spots, allowed)

    def _measure(self, points, rows, triangles, reach, hits, spots, allowed) -> None:
        """Each of *rows* (each point's together) measured to its triangle (a sorted row), and the
        nearest kept."""
        if allowed is not None:
            counts = np.asarray(allowed(rows, triangles), dtype=bool)
            rows, triangles = rows[counts], triangles[counts]
        if not len(rows):
            return
        corners = self._sorted[triangles]
        weights = _MathClusteringInternal._triangle_weights(
            points[rows], *corners.transpose(1, 0, 2)
        )
        found = np.einsum("ij,ijk->ik", weights, corners)
        off = found - points[rows]
        away = np.einsum("ij,ij->i", off, off)
        starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        least = np.repeat(
            np.minimum.reduceat(away, starts), np.diff(np.r_[starts, len(rows)])
        )
        best = np.flatnonzero(away == least)
        if not len(best):  # none of these points is a number
            return
        best = best[
            np.r_[True, rows[best][1:] != rows[best][:-1]]
        ]  # of two as near, the first
        best = best[away[best] < reach[rows[best]]]
        reach[rows[best]], hits[rows[best]], spots[rows[best]] = (
            away[best],
            triangles[best],
            found[best],
        )


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

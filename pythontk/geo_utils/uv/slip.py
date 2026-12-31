# !/usr/bin/python
# coding=utf-8
"""``UvSlip``: how far what is drawn on a surface slips when the surface is made anew from fewer triangles.

Weighed against what exists: the reducers' own measures (a quadric with the UVs in it) steer a reduction and tell
nothing of its result; a texture's *stretch* says how unevenly a picture lies, not whether it lies where it did; and a
render of both, compared, needs a view, a light and the picture itself.
"""

from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike

from pythontk.geo_utils.surface_pins import PinnedPoints, SurfacePins
from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.triangle_tree import TriangleTree


class UvSlip:
    """A surface and the pictures on it, to hold lighter forms of it to.

    Shape says nothing of it: a flat sheet cut to two triangles strays nowhere, and wears a picture of ten
    islands as two smears. Told as a distance on the surface, so that it is weighed as a stray is: a texel
    that lies 2 cm from where it lay is as wrong on a large sheet of the picture as on a small one.

    Parameters:
        corners: The surface's triangles, ``(m, 3, 3)``.
        uvs: Its pictures, each as the ``(u, v)`` of every corner, ``(m, 3, 2)``; ``nan`` where it has none.

    Example:
        >>> UvSlip(corners, [uvs]).of(points, triangles, [lighter_uvs])
    """

    #: The points a form is read at, spread over it by area: so many for each triangle the surface has, between
    #: the fewest that tell its :attr:`SPECKS` and the most that tell more.
    EACH, SAMPLES = 4, (300, 4000)
    #: How much of the surface may have slipped further than is told, in percent: a reducer leaves a few specks
    #: that read from anywhere, and they are no more to be seen than their own size.
    SPECKS = 1.0

    def __init__(self, corners: ArrayLike, uvs: Sequence[ArrayLike]):
        self._pins = pins = SurfacePins(corners)
        self._pictures = [self._Picture(pins.corners, np.asarray(each, dtype=float), pins.size) for each in uvs]

    def of(self, points: ArrayLike, triangles: ArrayLike, uvs: Sequence[ArrayLike]) -> float:
        """How far the picture that slips most does, on the mesh *points* and *triangles* that wears them as *uvs*
        (as many as the surface has, in their order), in the surface's own unit: 0 where there is none, and its
        whole size at the most."""
        if len(uvs) != len(self._pictures):
            raise ValueError(f"the surface has {len(self._pictures)} pictures, and the mesh made from it {len(uvs)}")
        points, rows = np.asarray(points, dtype=float), np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        count = int(np.clip(self.EACH * len(self._pins.corners), *self.SAMPLES))
        spots, on = MathUtils.sample_triangles(points, rows, count, faces=True)
        if not self._pictures or not len(spots):
            return 0.0
        corners = points[rows]
        shares = MathUtils._triangle_weights(spots, *(corners[on, corner] for corner in range(3)))
        stands = self._pins.pin(spots, SurfacePins.looks(corners)[on])
        worst = 0.0
        for picture, values in zip(self._pictures, uvs):
            reads = np.einsum("ni,nik->nk", shares, np.asarray(values, dtype=float)[on])
            off = picture.off(spots, reads, stands)
            worst = max(worst, float(np.quantile(off, 1.0 - self.SPECKS / 100.0)))
        return worst

    class _Picture:
        """One picture, looked up both ways: what lies at a place, and where a spot of it lies."""

        #: Off by less than this share of the surface's size, a place is not looked up the other way too.
        _SURE = 1e-3
        #: Two spots of a picture this near each other, in shares of the sheet, are one: half a texel of 1,024.
        _SPOT = 5e-4

        def __init__(self, corners: np.ndarray, uvs: np.ndarray, size: float):
            self._corners, self._uvs, self._size = corners, uvs, size
            sides, runs = corners[:, 1:] - corners[:, :1], np.nan_to_num(uvs[:, 1:] - uvs[:, :1])
            wide = runs[:, 0, 0] * runs[:, 1, 1] - runs[:, 0, 1] * runs[:, 1, 0]
            some = np.abs(wide) > 1e-14
            back = np.stack([runs[:, 1, 1], -runs[:, 0, 1], -runs[:, 1, 0], runs[:, 0, 0]], axis=1).reshape(-1, 2, 2)
            #: The way over the surface that a step across the picture is, by triangle; none where it has no width.
            self._steps = back @ sides * (some / np.where(some, wide, 1.0))[:, None, None]
            self._flat = SurfacePins(self._level(uvs))
            areas = np.linalg.norm(np.cross(sides[:, 0], sides[:, 1]), axis=1)
            self._scale = float(np.sqrt(areas.sum() / max(np.abs(wide).sum(), 1e-300)))
            #: The triangles with no width on the picture (a palette's), which one spot or line of it covers;
            #: none where they are no more of the surface than may slip unsaid.
            self._thin = ~some & np.isfinite(uvs).all(axis=(1, 2))
            self._thin &= areas[self._thin].sum() > UvSlip.SPECKS / 100.0 * areas.sum()
            self._bare = np.flatnonzero(self._thin)

        @staticmethod
        def _level(uvs: np.ndarray) -> np.ndarray:
            return np.concatenate([uvs, np.zeros((*uvs.shape[:-1], 1))], axis=-1)

        def off(self, spots: np.ndarray, reads: np.ndarray, stands: PinnedPoints) -> np.ndarray:
            """How far each of *spots* is from where the picture has what it *reads*: told by the place it
            *stands* on, and where that says it is off, by the picture too, and the lesser counts. At a seam that
            place may be another island's, and one spot of a picture may lie on the surface in several places."""
            due = stands.read(self._uvs)
            steps = np.einsum("ni,nik->nk", reads - due, self._steps[stands.triangles])
            off = np.linalg.norm(steps + stands.read(self._corners) - spots, axis=1)
            # Over one with no width no step is any way: what reads otherwise there is off, however near.
            off[self._thin[stands.triangles] & (np.linalg.norm(reads - due, axis=1) > self._SPOT)] = np.inf
            asked = np.flatnonzero(~(off <= self._SURE * self._size))
            if not self._thin.all():
                found = self._flat.pin(self._level(reads[asked]))
                lies = np.linalg.norm(found.read(self._corners) - spots[asked], axis=1) + found.away * self._scale
                off[asked] = np.fmin(off[asked], lies)
            if len(self._bare) and len(asked):
                off[asked] = np.fmin(off[asked], self._spread(spots[asked], reads[asked]))
            off[np.isnan(due).any(axis=1) & (stands.triangles >= 0)] = 0.0  # nothing is drawn there
            return np.minimum(np.where(np.isnan(off), np.inf, off), self._size)

        def _spread(self, spots: np.ndarray, reads: np.ndarray) -> np.ndarray:
            """How far each of *spots* is from the nearest triangle with no width on the picture that shows what it
            *reads*; ``inf`` where none does."""
            low, high = self._uvs[self._bare].min(axis=1) - self._SPOT, self._uvs[self._bare].max(axis=1) + self._SPOT
            away = np.full(len(spots), np.inf)
            cells = np.round(np.nan_to_num(reads, nan=np.inf) / self._SPOT)
            of = np.unique(cells, axis=0, return_inverse=True)[1].reshape(-1)
            for own in np.split(np.argsort(of, kind="stable"), np.cumsum(np.bincount(of))[:-1]):
                shows = self._bare[((low <= reads[own[0]]) & (reads[own[0]] <= high)).all(axis=1)]
                if len(shows):
                    points = self._corners[shows].reshape(-1, 3)
                    away[own] = TriangleTree(points, np.arange(len(points))).nearest(spots[own]).distances
            return away

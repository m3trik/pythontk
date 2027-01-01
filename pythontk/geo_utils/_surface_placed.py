# !/usr/bin/python
# coding=utf-8
"""A changed mesh's surface held to the original's by the place each corner stands at, for a ``SurfaceCheck``."""

from typing import Dict, Tuple

import numpy as np

from pythontk.geo_utils._surface_carried import Key, SurfaceCarried
from pythontk.geo_utils.surface_report import SurfaceLimits
from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.triangle_tree import TriangleTree


class SurfacePlaced:
    """The faces of *new* whose numbers say nothing of the original's.

    Parameters:
        old: The original.
        new: The changed mesh.
        limits: What is read, and how far off a place may be.
        same: Whether *new* is known to have the original's vertices; told by their places when not.
    """

    #: How far inside its own face a corner is looked up, as a share of its way to the middle.
    INSIDE = 0.05
    #: Of a patch of faces that are off, how many corners are asked again before the rest are; and the share
    #: of those that must have been excused.
    ASKED, EXCUSED = 200, 0.05

    def __init__(self, old: SurfaceCarried, new: SurfaceCarried, limits: SurfaceLimits, same: bool):
        self.old, self.new, self.limits = old, new, limits
        self._spots, meets = self._meets()
        #: Whether the two have the same vertices, however numbered.
        self.same = same or meets

    def _meets(self) -> Tuple[np.ndarray, bool]:
        """The original's place (its row there) each vertex of the changed mesh stands at, ``-1`` for none,
        and whether the two have their vertices at the same places."""
        (places, _), used = self.old.places, self.new.used
        near, spots = 8 * self.old.near, np.full(self.new.wide, -1)
        spots[used] = self._nearest(self.new.at[used], places, near)
        if (spots[used] < 0).any():
            return spots, False
        alone = np.setdiff1d(np.arange(len(places)), spots[used])
        return spots, not len(alone) or bool((self._nearest(places[alone], self.new.at[used], near) >= 0).all())

    @staticmethod
    def _nearest(points: np.ndarray, others: np.ndarray, within: float) -> np.ndarray:
        """Which of *others* stands nearest each of *points*, ``-1`` where none is as near as that."""
        return TriangleTree(others, np.repeat(np.arange(len(others)), 3)).nearest(points, within=within).triangles

    def hold(self, asked: np.ndarray, off: Dict[Key, np.ndarray]) -> np.ndarray:
        """Fill *off*, how far each corner is off what the original carries where it stands, for the triangles
        *asked*; and those of them that stand where it has nothing.

        Where the vertices are the same, a triangle is held to the original's face that has a corner at each
        of its three; one no face has (two faces made one), and all of a mesh made anew, is looked up."""
        met = np.zeros(len(asked), dtype=bool)
        if self.same:
            mine, theirs = self.old.faces_on(self._spots[self.new.vertices[asked]])
            met[mine] = True
            corners = 3 * asked[mine, None] + np.arange(3)
            for key, far in off.items():
                before, after = self.old.corner(key), self.new.corner(key)
                far[corners] = np.inf
                np.minimum.at(far, corners, SurfaceCarried.apart(key, before[theirs], after[corners]))
        rest = asked[~met]
        return self._looked_up(rest, off) if len(rest) else rest

    def _looked_up(self, asked: np.ndarray, off: Dict[Key, np.ndarray]) -> np.ndarray:
        """The same, by the place on the original's surface each corner stands at."""
        old, new, limits, pins, near = self.old, self.new, self.limits, self.old.pins, 4 * self.old.near
        points, ways = new.points[asked], pins.looks(new.points[asked])
        corners, inside = points.reshape(-1, 3), pins.inside(points, self.INSIDE).reshape(-1, 3)
        reach = limits.reach / 100 * pins.size
        # Where the faces are cut as they were, a corner stands on the triangle that the middle of its own
        # does, and about as near: a third of the searches.
        middle = pins.pin(points.mean(axis=1), ways, within=reach)
        on, most = np.repeat(middle.triangles, 3), 1.1 * np.repeat(middle.away, 3) + near
        ways, away, some = np.repeat(ways, 3, axis=0), np.full(len(on), np.inf), np.flatnonzero(on >= 0)
        away[some] = self._away(inside[some], on[some])
        rest = np.flatnonzero(~(away <= most) | (on < 0))
        found = pins.pin(inside[rest], ways[rest], within=reach)
        on[rest], away[rest] = found.triangles, found.away
        held, every = np.flatnonzero(on >= 0), (3 * asked[:, None] + np.arange(3)).reshape(-1)
        shares = pins.shares(corners[held], on[held])
        # Of faces that lie on each other any may be the one it was; and a border moves when a mesh is made
        # anew. So where the nearest does not agree, the least gap to any as near that looks its way counts.
        far = 2 * away + near
        if not self.same:
            far = np.maximum(far, limits.moved / 100 * pins.size)
        for key in off:
            limit, best, has = SurfaceCarried.limit(limits, key, self.same), np.zeros(len(on)), new.corner(key)[every]
            best[held] = SurfaceCarried.apart(key, old.read(key, on[held], shares), has[held])

            def again(doubted: np.ndarray) -> None:
                def carries(rows: np.ndarray, triangles: np.ndarray) -> np.ndarray:
                    """Asked of all that a search comes by, so of some too far off, or that look elsewhere."""
                    rows, gap = doubted[rows], np.full(len(rows), np.inf)
                    fits = np.einsum("ij,ij->i", ways[rows], pins.ways[triangles]) > 0
                    fits[fits] = self._away(inside[rows[fits]], triangles[fits]) <= far[rows[fits]]
                    mine, theirs = rows[fits], triangles[fits]
                    there = old.read(key, theirs, pins.shares(corners[mine], theirs))
                    gap[fits] = SurfaceCarried.apart(key, there, has[mine])
                    np.minimum.at(best, rows, gap)
                    return gap <= limit

                if len(doubted):
                    pins.pin(inside[doubted], within=far[doubted], keep=carries)

            # A search that excuses nothing goes through all that is near. So a few of each patch of doubted
            # faces are asked, spread over it, and the rest of it only where that excused more than hardly any.
            doubted = held[best[held] > limit]
            patch = self._patches(new.vertices[asked[doubted // 3]])
            order = np.argsort(patch, kind="stable")
            doubted, patch = doubted[order], patch[order]
            nth, size = np.arange(len(patch)) - np.searchsorted(patch, patch), np.bincount(patch)[patch]
            few = nth % np.maximum(size // self.ASKED, 1) == 0
            again(doubted[few])
            excused = np.bincount(patch[few], best[doubted[few]] <= limit) / np.maximum(np.bincount(patch[few]), 1)
            again(doubted[~few & (excused[patch] > self.EXCUSED)])
            off[key][every] = best
        return asked[(on.reshape(-1, 3) < 0).any(axis=1)]

    def _patches(self, triangles: np.ndarray) -> np.ndarray:
        """Which patch each of *triangles*, rows of vertices, is of: those that join by their vertices."""
        if not len(triangles):
            return np.zeros(0, dtype=np.int64)
        return np.asarray(MathUtils.connected_components(self.new.wide, triangles), dtype=np.int64)[triangles[:, 0]]

    def _away(self, points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
        """How far each of *points* is from the original's triangle given for it."""
        pins = self.old.pins
        there = np.einsum("ni,nik->nk", pins.shares(points, triangles), pins.corners[triangles])
        return np.linalg.norm(there - points, axis=1)

# !/usr/bin/python
# coding=utf-8
"""``SurfaceParts``: the separate parts of a mesh, and what of each a change left to see.

A combined mesh (a truck, a ceiling's pipes) is many shells in one. How far its surface moved says
little of a thin one: a rod squashed to a line has moved by its own radius, a hundredth of its
length, and nothing of it is left to see. What tells is its **silhouette**: the area it covers, looked at
from all around. A cylinder cut to a square one keeps nine tenths of it, a plate that loses its
thickness nearly all, a rod drawn to a line none.

- :meth:`SurfaceParts.silhouettes`: the silhouette of each group of triangles;
- :meth:`SurfaceParts.owners`: which part of the original each shell of the changed mesh is what is
  left of;
- :meth:`SurfaceParts.places`: how a part stands among the others, and what of it a changed form of it
  would still show there: a band round a pipe, made coarse, sinks its flats into the pipe, and flecks of
  it are left though its silhouette alone is nearly whole.

Under ``ShapeCheck`` (``ShapeLimits.thinned``), and under the part-by-part reading a reduction and a
chain of levels are held to (``MeshReduction``). Plain arrays in and out.
"""

import math
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.geo_utils.pointcloud import PointCloud
from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.triangle_tree import TriangleTree


class SurfaceParts(HelpMixin):
    """The parts of a mesh, by what each covers and by whose remains they are."""

    #: The ways a part is looked at, evenly about half a sphere (the other half sees the same outlines),
    #: along a spiral. Both meshes are seen from the same ones; how a part is turned among them moves what is
    #: left of a square rod by 2 percent at most, where a cube's own 13 ways moved it by 6.
    WAYS = np.array(
        [
            (math.cos(turn) * math.sqrt(1 - up * up), math.sin(turn) * math.sqrt(1 - up * up), up)
            for up, turn in ((1 - (k + 0.5) / 21, math.pi * (1 + math.sqrt(5)) * (k + 0.5)) for k in range(21))
        ]
    )
    #: The points a silhouette is read at, from each way. A closed convex part reads exactly at any
    #: count; the others within about a percent.
    SAMPLES = 64
    #: The most points times triangles held at once.
    _CHUNK = 4_000_000

    @classmethod
    def silhouettes(
        cls, corners: np.ndarray, of: Optional[np.ndarray] = None, count: Optional[int] = None, samples: int = SAMPLES
    ) -> np.ndarray:
        """The area each group of triangles covers, averaged over :attr:`WAYS`.

        Points are spread over each triangle's own shadow by area, and each counts for one over the
        triangles it lies under, so what is covered twice (a front and its back) counts once.

        Parameters:
            corners: The triangles, ``(n, 3, 3)``.
            of: The group each is of, numbered from 0; all one group when ``None``.
            count: How many groups there are (one with no triangle covers nothing).
            samples: Points for each way.

        Returns:
            An area for each group, in the corners' own units squared.
        """
        corners = np.asarray(corners, dtype=float).reshape(-1, 3, 3)
        of = np.zeros(len(corners), dtype=np.int64) if of is None else np.asarray(of, dtype=np.int64).reshape(-1)
        count = (int(of.max()) + 1 if len(of) else 1) if count is None else int(count)
        areas = np.zeros(count)
        if not len(corners):
            return areas
        order = np.argsort(of, kind="stable")
        starts = np.searchsorted(of[order], np.arange(count + 1))
        marks, weights = cls._scatter(samples)
        aside = np.where(np.abs(cls.WAYS[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
        across = np.cross(cls.WAYS, aside)
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        frames = np.stack([across, np.cross(cls.WAYS, across)], axis=2)  # (ways, xyz, uv)
        for number in np.flatnonzero(np.diff(starts)):
            group = corners[order[starts[number] : starts[number + 1]]]
            group = group - group.mean(axis=(0, 1))
            reach = np.abs(group).max()
            if not reach > 0:
                continue
            at_once = max(1, cls._CHUNK // (samples * len(group)))
            total = 0.0
            for first in range(0, len(frames), at_once):
                total += cls._covered(group / reach, frames[first : first + at_once], marks, weights)
            areas[number] = total / len(frames) * reach * reach
        return areas

    @staticmethod
    def _scatter(samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """An even scatter of points over triangles: how far along their summed areas each lies, from
        0 to 1, and its weights at the corners of the triangle there. The same at every call, and nearer
        the truth at a few hundred points than a random draw is at ten times as many."""
        step = np.arange(1, samples + 1)[:, None] * np.array([0.7548776662, 0.5698402910]) % 1.0
        root = np.sqrt(step[:, 0])
        weights = np.stack([1 - root, root * (1 - step[:, 1]), root * step[:, 1]], axis=1)
        return (np.arange(samples) + 0.5) / samples, weights

    @staticmethod
    def _covered(corners: np.ndarray, frames: np.ndarray, marks: np.ndarray, weights: np.ndarray) -> float:
        """The areas *corners* (within 1 of the middle) cover in the planes *frames*, added up."""
        flat = np.einsum("tcx,wxu->wtcu", corners, frames)  # (ways, triangles, corners, uv)
        ahead = np.roll(flat, -1, axis=2)
        # Each side as a line, a*u + b*v + c: above 0 on the triangle's own side of it.
        lines = np.stack(
            [
                flat[..., 1] - ahead[..., 1],
                ahead[..., 0] - flat[..., 0],
                flat[..., 0] * ahead[..., 1] - ahead[..., 0] * flat[..., 1],
            ],
            axis=2,
        )  # (ways, triangles, abc, sides)
        twice = lines[:, :, 2].sum(axis=2)
        run = np.cumsum(np.abs(twice) / 2, axis=1)
        total = run[:, -1]
        ways, count = np.arange(len(total))[:, None], len(corners)
        drawn = np.stack([np.searchsorted(row, marks * row[-1]) for row in run]).clip(max=count - 1)
        points = np.einsum("sc,wscu->wsu", weights, flat[ways, drawn])
        # A triangle seen edge on covers nothing: its lines say so of every point.
        edge_on = np.abs(twice) <= 1e-9 * total[:, None]
        lines *= np.sign(twice)[:, :, None, None]
        lines[edge_on] = [[0.0], [0.0], [-1.0]]
        lines, points = lines.astype(np.float32)[:, None], points.astype(np.float32)[:, :, None]
        # Written out: a stack of small products goes to a threaded library, which on a machine at
        # work waits a hundred times as long for its threads as the sums take.
        under = np.ones((len(total), len(marks), count), dtype=bool)
        for side in range(3):
            above = points[..., 0] * lines[:, :, :, 0, side]
            above += points[..., 1] * lines[:, :, :, 1, side]
            above += lines[:, :, :, 2, side]
            under &= above >= -1e-6
        np.put_along_axis(under, drawn[:, :, None], True, axis=2)  # its own, whatever rounding says
        return float((total * (1.0 / under.sum(axis=2, dtype=np.int32)).mean(axis=1)).sum())

    @staticmethod
    def welded(points: np.ndarray, which: np.ndarray, tolerance: float) -> np.ndarray:
        """The number of every one of *points*, those of *which* that stand together, within *tolerance*, sharing one."""
        count, joined = len(points), []
        for shift in np.ndindex(2, 2, 2):  # two that near share a cell of one of eight grids
            cells = np.floor(points[which] / (2 * tolerance) + np.array(shift) / 2).astype(np.int64)
            order = np.lexsort(cells.T)
            same = (cells[order][1:] == cells[order][:-1]).all(axis=1)
            joined.append(np.c_[which[order][1:][same], which[order][:-1][same]])
        joined = np.concatenate(joined) if len(which) else np.empty((0, 2), dtype=np.int64)
        # 64 bits throughout: an edge's key is a product of two of these, and numpy 1 counts in 32 on
        # Windows.
        if not len(joined):
            return np.arange(count, dtype=np.int64)
        return np.asarray(MathUtils.connected_components(count, joined), dtype=np.int64)

    @staticmethod
    def form(corners: np.ndarray) -> Tuple:
        """What tells one part's form from another's, whatever its size, place and turn: how it
        spreads along its own axes, and how much surface it has for its size. The same for copies
        and for mirrored ones; two that differ by a detail may share it."""
        corners = np.asarray(corners, dtype=float).reshape(-1, 3, 3)
        points = corners.reshape(-1, 3)
        points = points - points.mean(axis=0)
        reach = float(np.sqrt((points**2).sum(axis=1).mean())) if len(points) else 0.0
        if not reach > 0:
            return ()
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2
        return PointCloud.pca_eigenvalue_signature(points / reach) + (round(float(area) / reach**2, 2),)

    class Place(NamedTuple):
        """How a part stands among the others of its mesh (:meth:`SurfaceParts.places`)."""

        #: How far it stands out from them at the most, in its own units: what leaving it out
        #: would move of what is seen there.
        proud: float
        #: ``lost(corners, among=None)``: how much less of its surface a changed form of it, ``(n, 3, 3)`` in
        #: the same place, would show, in percent of the share that did (below 0: more). Only what is hidden
        #: counts: with fewer sides a band has less surface, all of which may show. *among* is what the
        #: parts *beside* it are now, their triangles too: a band made of eight sides shows on a pipe of
        #: eight, where on the round one it stood on it would not. ``None``: as they were.
        lost: Callable[..., float]
        #: The parts it stands on, by number.
        beside: Tuple[int, ...] = ()

    #: How near another part is one beside it, in percent of the part's own size; the points a part's
    #: surface is read at there; and how much of its surface shows at the least, in percent, for what
    #: is lost of it to be told.
    BESIDE, SPOTS, SHOWS = 10.0, 384, 10.0

    @classmethod
    def places(
        cls,
        corners: np.ndarray,
        of: np.ndarray,
        asked: Sequence[int],
    ) -> List[Optional["SurfaceParts.Place"]]:
        """How each of the parts *asked* stands among the larger ones beside it (by surface: of two
        that lean on each other one is the ground).

        A point of a part shows where it stands outside the nearest of their surfaces, by the way
        that one faces.

        Parameters:
            corners: The mesh's triangles, ``(n, 3, 3)``.
            of: The part each is of, numbered from 0.
            asked: The parts asked of.

        Returns:
            One for each; ``None`` for a part that stands on no larger one (it reaches further
            out than :attr:`BESIDE`, or has none that near), or shows too little for a loss to be
            told: it is judged alone.
        """
        corners, of = np.asarray(corners, dtype=float).reshape(-1, 3, 3), np.asarray(of, dtype=np.int64)
        facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        surface = np.linalg.norm(facing, axis=1) / 2
        lows, highs = corners.min(axis=1), corners.max(axis=1)
        areas = np.bincount(of, surface)
        ranks = np.empty(len(areas), dtype=np.int64)
        ranks[np.lexsort((np.arange(len(areas)), -areas))] = np.arange(len(areas))
        found = []
        for part in asked:
            mine = of == part
            low, high = lows[mine].min(axis=0, initial=np.inf), highs[mine].max(axis=0, initial=-np.inf)
            margin = np.linalg.norm(high - low) * cls.BESIDE / 100.0
            near = (ranks[of] < ranks[part]) & (surface > 0) if mine.any() else mine & False
            near &= (lows <= high + margin).all(axis=1) & (highs >= low - margin).all(axis=1)
            place = cls._place(corners[mine], corners[near], margin) if near.any() else None
            found.append(place and place._replace(beside=tuple(np.unique(of[near]).tolist())))
        return found

    @classmethod
    def _place(cls, own, others, margin) -> Optional["SurfaceParts.Place"]:
        """:meth:`places` for one part, its triangles *own*, on *others*, those near it."""
        marks, weights = cls._scatter(cls.SPOTS)
        low, high = own.min(axis=(0, 1)) - margin, own.max(axis=(0, 1)) + margin

        def standing(corners) -> Tuple[Optional[TriangleTree], np.ndarray]:
            facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            near = facing.any(axis=1) & (corners.min(axis=1) <= high).all(axis=1) & (corners.max(axis=1) >= low).all(axis=1)
            corners = corners[near]
            return TriangleTree(corners.reshape(-1, 3), np.arange(3 * len(corners))) if len(corners) else None, facing[near]

        def shows(form, on) -> Tuple[float, float]:
            """The share of *form*'s surface that shows, and how far out it stands."""
            tree, facing = on
            form = np.asarray(form, dtype=float).reshape(-1, 3, 3)
            run = np.cumsum(np.linalg.norm(np.cross(form[:, 1] - form[:, 0], form[:, 2] - form[:, 0]), axis=1) / 2)
            area = float(run[-1]) if len(run) else 0.0
            if not area > 0:
                return 0.0, 0.0
            drawn = np.searchsorted(run, marks * area).clip(max=len(form) - 1)
            if tree is None:
                return 1.0, 0.0
            points = np.einsum("pc,pcx->px", weights, form[drawn])
            hit = tree.nearest(points)
            out = np.einsum("px,px->p", points - hit.spots, facing[hit.triangles]) > 0
            return float(out.mean()), float(hit.distances[out].max(initial=0.0))

        was = standing(others)
        showing, proud = shows(own, was)
        if showing <= cls.SHOWS / 100.0 or proud > margin:
            return None

        def lost(form, among=None) -> float:
            now = was if among is None else standing(np.asarray(among, dtype=float).reshape(-1, 3, 3))
            return 100.0 * (1.0 - shows(form, now)[0] / showing)

        return cls.Place(proud, lost)

    @staticmethod
    def ends(points: np.ndarray, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Where a changed mesh is read to tell whose remains its shells are (:meth:`owners`): its
        corners. They stand where the part stood when the flats between them sank into what it was
        round.

        Each is taken a hundredth of the way into a triangle it is a corner of: parts that touch
        (cards of one sheet, a skin split along its hard edges) share their corners' places, and on
        the place itself a search names any of them.

        Parameters:
            points: The mesh's points, ``(n, 3)``.
            rows: Its triangles, ``(m, 3)``.

        Returns:
            The places, and the triangle each is in.
        """
        used, first = np.unique(rows, return_index=True)
        faces = first // 3
        return 0.99 * points[used] + 0.01 * points[rows[faces]].mean(axis=1), faces

    @staticmethod
    def owners(
        of: np.ndarray, hits: np.ndarray, distances: np.ndarray, away: Callable[[int, np.ndarray], np.ndarray], play: float
    ) -> np.ndarray:
        """The part of the original each shell of a changed mesh is what is left of: the one most of
        its points lie nearest.

        Where one part stands flush on another a point is as near the one as the other, and counts
        for both: a search names either.

        Parameters:
            of: The shell each point is on, numbered from 0, each with a point at least.
            hits: The part of the original each point lies nearest.
            distances: How far from it.
            away: ``away(part, points)``: how far the points, by number, are from that part alone.
            play: Two distances nearer each other than this are the same.

        Returns:
            A part for each shell.
        """
        of, hits, distances = (np.asarray(each) for each in (of, hits, distances))
        parts = int(hits.max(initial=0)) + 1
        pairs, tally = np.unique(of * parts + hits, return_counts=True)
        shell, candidate = pairs // parts, pairs % parts
        several = np.bincount(shell)[shell] > 1
        for part in np.unique(candidate[several]):
            asked = several & (candidate == part)
            others = np.flatnonzero(np.isin(of, shell[asked]) & (hits != part))
            as_near = others[away(int(part), others) <= distances[others] + play]
            tally[asked] += np.bincount(of[as_near], minlength=int(of.max()) + 1)[shell[asked]]
        order = np.lexsort((tally, shell))
        last = np.flatnonzero(np.r_[np.diff(shell[order]) != 0, True])
        owner = np.zeros(int(of.max(initial=0)) + 1, dtype=np.int64)
        owner[shell[order][last]] = candidate[order][last]
        return owner

    @staticmethod
    def beside(corners: np.ndarray, of: np.ndarray, points: np.ndarray) -> Callable[[int, np.ndarray], np.ndarray]:
        """The *away* :meth:`owners` asks: how far *points* are from the triangles of one group."""

        def away(part: int, rows: np.ndarray) -> np.ndarray:
            own = corners[of == part].reshape(-1, 3)
            return TriangleTree(own, np.arange(len(own))).nearest(points[rows]).distances

        return away


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

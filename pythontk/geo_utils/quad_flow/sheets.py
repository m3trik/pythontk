# !/usr/bin/python
# coding=utf-8
"""The rules for a panel, whose rows and columns run straight over it, and for the crossings of any
other mesh, each vertex slid along the surface."""

import math
from typing import Iterable, List, Set

import numpy as np

from pythontk.geo_utils.quad_flow.loops import LoopGeometry
from pythontk.geo_utils.quad_flow.mesh import QuadMesh, QuadPanel, QuadTube


class SheetRule(LoopGeometry):
    """Straightens the panels of *mesh*, and the lines through its crossings."""

    def __init__(self, mesh: QuadMesh):
        self.mesh = mesh

    #: Panel passes: each runs the rows, then the columns, straight.
    _PASSES = 4
    #: How far a line inside a panel may head outside what its outline does and still be in order,
    #: in degrees.
    _ASTRAY = 5.0
    #: Crossing passes, how far of the way each goes, and how far a vertex goes in all, in edges.
    _STEPS, _STEP, _REACH = 4, 0.7, 0.5
    #: How far a line may turn against its neighbors and still be in order, in degrees.
    _SLACK = 2.0

    @classmethod
    def _smoothed(cls, x: np.ndarray, pinned: np.ndarray) -> np.ndarray:
        """The grid *x* with its rows and columns run straight, its outline and *pinned* vertices
        where they are; as it is where none is out of order. A pass that makes the edges no shorter
        in all, or turns a face over, is taken part of the way, or not at all."""

        def length(x):
            return sum(np.linalg.norm(np.diff(x, axis=k), axis=2).sum() for k in (0, 1))

        base = cls._base(x)
        # Looked at square to its surface, or from the one side it faces as a whole: lines drawn
        # straight in plan over a curved panel are in order too.
        whole = np.broadcast_to(cls._unit(base.sum((0, 1))), base.shape)
        if (
            min(
                max(
                    cls._astray(x, off),
                    cls._astray(x.transpose(1, 0, 2), off.transpose(1, 0, 2)),
                )
                for off in (base, whole)
            )
            < cls._ASTRAY
        ):
            return x
        start, over, best = x, cls._flipped(x, base), length(x)
        for _ in range(cls._PASSES):
            for amount in (1.0, 0.5, 0.25):
                y = cls._run_straight(x, base, amount)
                y = cls._run_straight(
                    y.transpose(1, 0, 2), base.transpose(1, 0, 2), amount
                )
                y = np.where(pinned[..., None], start, y.transpose(1, 0, 2))
                now = length(y)
                if (
                    now < best * (1 - 1e-6)
                    and not (cls._flipped(y, base) & ~over).any()
                ):
                    x, best = y, now
                    break
            else:
                break
        return x

    @classmethod
    def _base(cls, x: np.ndarray) -> np.ndarray:
        """The unit normals, at the vertices of the grid *x*, of the plain surface its outline
        spans: what a relief inside it stands on."""
        rows, columns, _ = x.shape
        u = np.linspace(0, 1, rows)[:, None, None]
        v = np.linspace(0, 1, columns)[None, :, None]
        surface = (
            (1 - u) * x[:1]
            + u * x[-1:]
            + (1 - v) * x[:, :1]
            + v * x[:, -1:]
            - (1 - u) * ((1 - v) * x[0, 0] + v * x[0, -1])
            - u * ((1 - v) * x[-1, 0] + v * x[-1, -1])
        )
        off = cls._crosses(np.gradient(surface, axis=0), np.gradient(surface, axis=1))
        return off / np.maximum(np.linalg.norm(off, axis=2), 1e-12)[..., None]

    @staticmethod
    def _strides(x: np.ndarray, base: np.ndarray) -> np.ndarray:
        """The length of each edge along the rows of the grid *x*, as seen square to *base*: a
        row over a relief is no longer than one beside it."""
        steps = np.diff(x, axis=1)
        off = base[:, 1:] + base[:, :-1]
        off = off / np.maximum(np.linalg.norm(off, axis=2), 1e-12)[..., None]
        flat = steps - np.einsum("ijk,ijk->ij", steps, off)[..., None] * off
        return np.maximum(
            np.linalg.norm(flat, axis=2), 1e-3 * np.linalg.norm(steps, axis=2)
        )

    @classmethod
    def _creases(cls, x: np.ndarray) -> np.ndarray:
        """Which vertices of the grid *x* stand on a fold that crosses their row (a corner, a
        character line, the rim of a relief): one slid along the row would cut it. Told by how far
        the surface turns there beside the rest, so a coarse curved panel has none."""
        normals = cls._crosses(x[1:, 1:] - x[:-1, :-1], x[1:, :-1] - x[:-1, 1:])
        a, b = normals[:, :-1], normals[:, 1:]
        turns = np.degrees(
            np.arctan2(np.linalg.norm(cls._crosses(a, b), axis=2), (a * b).sum(2))
        )
        usual = np.median(turns) if turns.shape[1] > 2 else 0.0
        folds = (turns > 60) | (turns > max(15.0, 3 * usual))
        out = np.zeros(x.shape[:2], dtype=bool)
        out[1:, 1:-1] |= folds
        out[:-1, 1:-1] |= folds
        return out

    @classmethod
    def _run_straight(
        cls, x: np.ndarray, base: np.ndarray, amount: float
    ) -> np.ndarray:
        """The grid *x* with each row's vertices slid along that row, *amount* of the way to where
        every column runs from its first vertex to its last without a kink. The outline and the
        creases stay."""
        rows, columns, _ = x.shape
        gaps = cls._strides(x.transpose(1, 0, 2), base.transpose(1, 0, 2)).mean(0)
        along = np.r_[0.0, np.cumsum(gaps)] / max(gaps.sum(), 1e-12)
        places = np.concatenate(
            [np.zeros((rows, 1)), np.cumsum(cls._strides(x, base), axis=1)], 1
        )
        if places[:, -1].min() < 1e-12:
            return x
        places = places / places[:, -1:]
        creased = cls._creases(x)
        out = x.copy()
        for i in range(1, rows - 1):
            stops = np.r_[0, np.flatnonzero(creased[i]), columns - 1]
            aims = (1 - along[i]) * places[0] + along[i] * places[-1]
            # What a crease holds back, the vertices beside it share.
            aims = aims + np.interp(aims, aims[stops], places[i, stops] - aims[stops])
            aims = places[i] + amount * (aims - places[i])
            for a, b in zip(stops, stops[1:]):
                if b - a > 1:
                    at = cls._curve(x[i, a : b + 1], knots=places[i, a : b + 1])[1]
                    if at is not None:
                        out[i, a + 1 : b] = at(aims[a + 1 : b])
        return out

    @staticmethod
    def _flipped(x: np.ndarray, base: np.ndarray) -> np.ndarray:
        """Which corners of the cells of the grid *x* are turned over, seen square to *base*."""
        a, b, c, d = x[:-1, :-1], x[:-1, 1:], x[1:, 1:], x[1:, :-1]
        off = base[:-1, :-1] + base[:-1, 1:] + base[1:, 1:] + base[1:, :-1]
        corners = ((a, d, b), (b, a, c), (c, b, d), (d, c, a))
        return np.array(
            [
                np.einsum("ijk,ijk->ij", LoopGeometry._crosses(p - o, q - o), off) <= 0
                for o, p, q in corners
            ]
        )

    @classmethod
    def _astray(cls, x: np.ndarray, base: np.ndarray) -> float:
        """How far a row inside the grid *x* heads outside what the first and last row do, as seen
        square to *base*, in degrees: a bow or a wave does, an arc between two arcs does not."""
        steps, off = np.diff(x, axis=1), base[:, 1:-1]
        before, after = (
            e - (e * off).sum(2)[..., None] * off for e in (steps[:, :-1], steps[:, 1:])
        )
        turns = np.arctan2(
            (cls._crosses(before, after) * off).sum(2), (before * after).sum(2)
        )
        ways = np.degrees(np.cumsum(turns, axis=1))
        least = np.minimum(0, np.minimum(ways[0], ways[-1]))
        most = np.maximum(0, np.maximum(ways[0], ways[-1]))
        return float(max((ways - most).max(), (least - ways).max()))

    def _is_gap(self, panel: QuadPanel) -> bool:
        """Whether *panel* is only a gap between the lines of a mesh's poles, most of its rim shared
        with other faces, and no panel of its own (or picked out): its crossings, run straight one
        by one, are all of it."""
        grid = panel.grid
        rim = [*grid[0], *grid[1:, -1], *grid[-1, -2::-1], *grid[-2:0:-1, 0]]
        beside = [
            self.mesh._at_edge[self.mesh._edge(a, b)]
            for a, b in zip(rim, rim[1:] + rim[:1])
        ]
        within = sum(
            len(cells) == 2 and self.mesh._asked.issuperset(cells) for cells in beside
        )
        return 2 * within > len(rim)

    def run_panel(self, out: np.ndarray, panel: QuadPanel) -> None:
        """Write *panel*, its rows and columns run straight inside its outline, into *out*."""
        grid = panel.grid
        if min(grid.shape) < 3 or self._is_gap(panel):
            return
        pinned = np.ones(grid.shape, dtype=bool)
        pinned[1:-1, 1:-1] = [
            [self.mesh._stays(v, panel.faces) for v in row]
            for row in grid[1:-1, 1:-1].tolist()
        ]
        out[grid] = self._smoothed(out[grid], pinned)

    def _in_order(self, x: np.ndarray, tubes: Iterable[QuadTube]) -> Set[int]:
        """The vertices of each loop of *tubes* that lies flat in *x*: it is placed as a whole, and
        none of them is out of place beside the rest."""
        return {
            v
            for tube in tubes
            for v in tube.rings[self._off_flat(x[tube.rings]) <= self._FLAT]
            .ravel()
            .tolist()
        }

    def run_crossings(self, out: np.ndarray, tubes: Iterable[QuadTube]) -> List[int]:
        """Run both edge lines straight through each vertex of *out* where four edges meet, but for
        those of the flat loops of *tubes*, already placed; returns those vertices.

        A line is out of order where it turns one way and then back: a vertex goes sideways to its
        line as far as the line's own neighbors turn against it, and no further than straight. So
        a line that curves one way (round a limb, along an arch) stays, and a pole, which no line
        runs through, holds none but itself. Every step ends on the surface the mesh had, and what
        stands on a hard fold stays."""
        placed = self._in_order(out, tubes)
        lines = self.mesh._lines()
        met = [
            v
            for v in lines
            if v not in placed and self.mesh._asked.issuperset(self.mesh._at_vertex[v])
        ]
        if not met:
            return []
        start = out.copy()
        normals = self.mesh._facing(start, self.mesh._cells)
        reach, slack = math.cos(math.radians(self._HARD)), math.radians(self._SLACK)
        folded = {
            v
            for edge, cells in self.mesh._at_edge.items()
            if len(cells) != 2 or float(normals[cells[0]] @ normals[cells[1]]) < reach
            for v in edge
        }
        movers = [
            v
            for v in met
            if v not in folded and (self.mesh.free is None or v in self.mesh.free)
        ]
        if not movers:
            return met
        # What a line turns by as it goes over a fold is the fold's: it ends there.
        rows = [line for v, own in lines.items() if v not in folded for line in own]
        through = {(v, w): i for i, (a, v, c) in enumerate(rows) for w in (a, c)}
        every, moving = np.array(rows), np.array(movers)
        own = np.array([lines[v] for v in movers])  # (movers, 2, 3)
        # The same line at the vertex before and the one after; -1 where it ends there.
        beside = np.array(
            [
                [[through.get((w, v), -1) for w in (a, c)] for a, v, c in lines[v]]
                for v in movers
            ]
        )
        off = self.mesh._views(start, normals)
        near = self.mesh._surface_near(start, movers)
        edges = np.linalg.norm(
            start[own[:, :, [0, 2]]] - start[moving][:, None, None], axis=3
        )
        limits = self._REACH * edges.min((1, 2))
        corners = self.mesh._corners_at(movers)
        for _ in range(self._STEPS):
            side, turn, _arm = self._turns(out, off, every)
            step = np.zeros((len(movers), 3))
            for k in (0, 1):
                way, bend, arm = self._turns(out, off, own[:, k])
                against = np.full((len(movers), 2), np.nan)
                for j in (0, 1):
                    there = beside[:, k, j]
                    on = there >= 0
                    same = np.sign((side[there[on]] * way[on]).sum(1))
                    against[on, j] = -turn[there[on]] * same * np.sign(bend[on])
                # Where a line ends it says nothing: the other side speaks for it, or none does.
                ends = np.isnan(against)
                against = np.where(ends, against[:, ::-1], against)
                most = (
                    np.where(
                        ends.all(1), np.abs(bend), 2 * np.nan_to_num(against).max(1)
                    )
                    - slack
                )
                size = np.clip(most, 0, np.abs(bend))
                step += (self._STEP * np.sign(bend) * size * arm)[:, None] * way
            asked = out[moving] + step
            gone = asked - start[moving]
            far = np.linalg.norm(gone, axis=1)
            asked = (
                start[moving]
                + gone * np.minimum(1, limits / np.maximum(far, 1e-300))[:, None]
            )
            before = out[moving].copy()
            stands = np.linalg.norm(step, axis=1) > 1e-6 * limits
            if not stands.any():
                break
            out[moving[stands]] = self.mesh._nearest_on(asked[stands], near[stands])
            self.mesh._hold_faces(out, start, normals, corners, moving, before)
        return met

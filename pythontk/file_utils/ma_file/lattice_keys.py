# !/usr/bin/python
# coding=utf-8
"""A lattice that moves points by keyed weights, as the lattice deformer (``ffd``) of a ``.ma``.

Such a lattice moves a point by the moves of its own points, ``x + sum(w(x) * move)``: along
each axis, the weights of one key type over the four points about its cell, the last one
again past an end. So a point beyond the lattice moves with the nearest face. An ``ffd``
(:class:`~pythontk.file_utils.ma_file.ma_lattice.MaLattice`) puts a point at a blend of its
points, and leaves one beyond its rest alone. It bends alike by other points of its own:

- A linear axis, by the same points.
- A cubic axis of two points, one cubic, by the four points of Bernstein's.
- A cubic axis of more, a cubic a cell, by points on its curve, joined by straight steps.
- Past the lattice, by cells added on each side, its rest wider by as many.

What the lattice says of itself (its keys, how many points it has) goes beside them on the
``lattice`` shape, by its own names (:attr:`KINDS`, :attr:`COUNTS`), and its points are read
back out of the ``ffd``'s.
"""

import math
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_lattice import MaLattice


class LatticeKeys:
    """A keyed lattice: the key type of each axis, how many points it has along each, and
    where they stand in a unit cube (a row a point, the first axis counted first).

    Example:
        >>> keys = LatticeKeys(["KEY_BSPLINE"] * 3, (2, 2, 2), points)
        >>> told = keys.told()
        >>> told.divisions, told.reach
        ((4, 4, 4), (4, 4, 4))
    """

    LINEAR = "KEY_LINEAR"
    #: How round each cardinal key is; a key of any other name is a B-spline's.
    ROUND = {"KEY_CARDINAL": 0.71, "KEY_CATMULL_ROM": 0.5}
    #: What such a lattice calls the key type and the number of points of each axis.
    KINDS = ("interpolation_type_u", "interpolation_type_v", "interpolation_type_w")
    COUNTS = ("points_u", "points_v", "points_w")
    #: How many steps a cell of a cubic key may be told in: the fewest near enough (:attr:`NEAR`).
    STEPS = (1, 2, 4, 8, 16)
    #: How far the steps may stand from the curve, of the lattice's size.
    NEAR = 1e-3
    #: The most points an ``ffd`` is told in.
    MOST = 40_000
    #: A point that moved no more than this, of the lattice's size, stands.
    STILL = 1e-6

    class Told(NamedTuple):
        """An ``ffd`` that bends as a keyed lattice does."""

        divisions: Tuple[int, ...]
        #: Its points, in the keyed lattice's unit cube.
        points: Any
        #: How many of them bend a point along each axis.
        reach: Tuple[int, ...]
        #: How much wider its rest is than that cube, along each axis.
        spread: Tuple[float, ...]
        #: How far its bend stands from the keyed lattice's, at most, in that cube.
        off: float = 0.0
        #: How far each of its points is moved by each of the keyed lattice's, a matrix an axis.
        axes: Tuple[Any, ...] = ()

        def follows(self, rows: Any) -> Any:
            """What *rows*, one a point of the keyed lattice, come to at each of its points."""
            return LatticeKeys._along(self.axes, rows)

        @property
        def alike(self) -> bool:
            """Whether its points are the keyed lattice's own."""
            return LatticeKeys._same(self.axes)

    def __init__(self, kinds: Sequence[str], count: Sequence[int], points: Any):
        self.kinds, self.count = tuple(kinds), tuple(int(n) for n in count)
        self.points = np.asarray(points, "f8").reshape(-1, 3)
        self.moves = self.points - self._even(self.count)
        #: What it was told through, where it was read back (:meth:`read`); ``None``: its own points.
        self.axes: Optional[List[Any]] = None

    @property
    def linear(self) -> bool:
        """Whether every axis is."""
        return set(self.kinds) == {self.LINEAR}

    @property
    def alike(self) -> bool:
        """Whether its points are those of the ``ffd`` it was read from (:meth:`read`), if of one."""
        return self._same(self.axes or ())

    @staticmethod
    def _same(axes: Sequence[Any]) -> bool:
        return all(m.shape[0] == m.shape[1] and np.allclose(m, np.eye(len(m)), rtol=0.0, atol=1e-12) for m in axes)

    # ------------------------------------------------------------------ the blend
    @staticmethod
    def _even(divisions: Sequence[int], spread: Sequence[float] = (1.0, 1.0, 1.0)) -> Any:
        return np.array(MaLattice.even(divisions)) * spread

    @classmethod
    def weights(cls, kind: str, points: int, at: Any) -> Any:
        """How much each of an axis's *points* moves a point at each of *at* (counted in
        points from the first): a row a point, by the key type *kind*."""
        at = np.asarray(at, "f8")
        cell = np.floor(at).astype(int)
        t = at - cell
        if kind == cls.LINEAR:
            four = [0 * t, 1 - t, t, 0 * t]
        elif kind in cls.ROUND:
            c = cls.ROUND[kind]
            four = [((2 - t) * t - 1) * c * t, ((2 - c) * t + c - 3) * t * t + 1, (((c - 2) * t + 3 - 2 * c) * t + c) * t, (t - 1) * c * t * t]
        else:
            four = [(1 - t) ** 3 / 6, (0.5 * t - 1) * t * t + 2 / 3, ((0.5 - 0.5 * t) * t + 0.5) * t + 1 / 6, t**3 / 6]
        rows = np.zeros((len(t), points))
        for i, weight in enumerate(four):
            np.add.at(rows, (np.arange(len(t)), np.clip(cell + i - 1, 0, points - 1)), weight)
        return rows

    @staticmethod
    def _bernstein(at: Any) -> Any:
        """The weights of four points of Bernstein's at each of *at* (0 to 1)."""
        at = np.asarray(at, "f8")
        return np.stack([math.comb(3, i) * at**i * (1 - at) ** (3 - i) for i in range(4)], 1)

    @staticmethod
    def _along(axes: Sequence[Any], moves: Any) -> Any:
        """*moves* (a row a point) through a matrix an axis."""
        rows = np.asarray(moves, "f8")
        grid = rows.reshape(*(m.shape[1] for m in reversed(axes)), rows.shape[-1])
        return np.einsum("ai,bj,ck,kjid->cbad", *axes, grid, optimize=True).reshape(-1, rows.shape[-1])

    @staticmethod
    def _cells(points: int, margin: int = 0) -> int:
        """How many cells an axis of *points* has, *margin* more on each side: one where its one point
        stands in the middle, which bends all along it alike."""
        return max(points - 1, 1) + 2 * margin

    @classmethod
    def _axis(cls, kind: str, points: int, steps: int, margin: int) -> Tuple[Any, int]:
        """``(how far each point of the ffd's axis is moved by each of the lattice's, how
        many of them bend a point)``, a cell in *steps*, *margin* cells added on each side."""
        if points == 1:
            return np.ones((2, 1)), 2  # the fewest an ffd has
        if kind == cls.LINEAR:
            return cls.weights(kind, points, np.arange(-margin, points + margin)), 2
        if points == 2 and not margin:
            at = np.arange(4) / 3
            return np.linalg.solve(cls._bernstein(at), cls.weights(kind, points, at)), 4
        return cls.weights(kind, points, np.arange(steps * cls._cells(points, margin) + 1) / steps - margin), 2

    # ------------------------------------------------------------------ told
    def told(self, reach: Sequence[float] = (0.5, 0.5, 0.5), near: Optional[float] = None, also: Sequence[Any] = ()) -> Optional["LatticeKeys.Told"]:
        """The ``ffd`` that bends as this does whatever stands within *reach* of its middle
        along each axis, in its own size (0.5: within it); ``None`` where that takes too
        many points (:attr:`MOST`). *near*: :attr:`NEAR`. *also*: how far each thing that moves
        its points besides takes each, a row a point."""
        wide = [max(0, math.ceil((r - 0.5) * self._cells(n) - 1e-9)) for r, n in zip(reach, self.count)]
        if any(wide):  # none past it moves where its faces stand: a cubic key's, a cell farther out
            margin = [0 if kind == self.LINEAR else 1 for kind in self.kinds]
            if self._faces_stand(margin, also):
                wide = margin
        held: Optional[LatticeKeys.Told] = None
        for steps in self.STEPS:
            divisions = [self._points_of(kind, n, steps, m) for kind, n, m in zip(self.kinds, self.count, wide)]
            if math.prod(divisions) > self.MOST:
                return held
            held = self._told(steps, wide)
            held = held._replace(off=self._off(wide, held, also))
            if held.off <= (self.NEAR if near is None else near):
                break
        return held

    @classmethod
    def _points_of(cls, kind: str, points: int, steps: int, margin: int) -> int:
        """How many points :meth:`_axis` tells an axis in."""
        if points == 1:
            return 2
        if kind == cls.LINEAR:
            return points + 2 * margin
        return 4 if points == 2 and not margin else steps * cls._cells(points, margin) + 1

    def _axes(self, steps: int, margin: Sequence[int]) -> Tuple[Any, Any]:
        return tuple(zip(*(self._axis(kind, n, steps, m) for kind, n, m in zip(self.kinds, self.count, margin))))

    def _told(self, steps: int, margin: Sequence[int]) -> "LatticeKeys.Told":
        axes, reach = self._axes(steps, margin)
        divisions = tuple(len(m) for m in axes)
        spread = tuple(self._cells(n, m) / self._cells(n) for n, m in zip(self.count, margin))
        return self.Told(divisions, self._even(divisions, spread) + self._along(axes, self.moves), reach, spread, axes=axes)

    def _faces_stand(self, margin: Sequence[int], also: Sequence[Any] = ()) -> bool:
        """Whether no point on a face of this lattice, *margin* cells wider, moves."""
        axes, _reach = self._axes(1, margin)
        moves = np.max([np.abs(self._along(axes, moves)).max(axis=1) for moves in (self.moves, *also)], axis=0)
        grid = moves.reshape([len(m) for m in reversed(axes)])
        return all(np.take(grid, at, axis=axis).max() <= self.STILL for axis in range(3) for at in (0, -1))

    def _off(self, margin: Sequence[int], told: "LatticeKeys.Told", also: Sequence[Any] = ()) -> float:
        """How far a point halfway along each step stands from its curve, at most."""
        true, by = [], []
        for kind, n, m, d, reach in zip(self.kinds, self.count, margin, told.divisions, told.reach):
            curved = kind != self.LINEAR and reach == 2
            at = np.arange(d - 1) + 0.5 if curved else np.arange(d, dtype="f8")
            along = at / (d - 1) * self._cells(n, m) - m
            true.append(self.weights(kind, n, along))
            by.append(self._bernstein(at / (d - 1)) if reach == 4 else self.weights(self.LINEAR, d, at))
        return sum(float(np.abs(self._along(by, told.follows(moves)) - self._along(true, moves)).max()) for moves in (self.moves, *also))

    def said(self, told: "LatticeKeys.Told") -> Dict[str, Any]:
        """What this says of itself beside *told*, by its own names."""
        counts = {name: n for name, n, d in zip(self.COUNTS, self.count, told.divisions) if n != d}
        return {**dict(zip(self.KINDS, self.kinds)), **counts}

    # ------------------------------------------------------------------ read back
    @classmethod
    def read(cls, said: Mapping[str, Any], held: MaLattice, spread: Sequence[float] = (1.0, 1.0, 1.0)) -> Optional["LatticeKeys"]:
        """The lattice *held* (its rest *spread* wider than its lattice's own cube) was told
        from by what is *said* beside it; ``None`` where nothing is, or its points or its
        reach are no longer such a lattice's."""
        if not any(said.get(name) for name in cls.KINDS):
            return None
        kinds = [str(said.get(name) or cls.LINEAR) for name in cls.KINDS]
        count = [int(said.get(name) or d) for name, d in zip(cls.COUNTS, held.divisions)]
        if min(count) < 1:
            return None
        wide = [(s - 1.0) * cls._cells(n) / 2.0 for s, n in zip(spread, count)]
        margin = [int(round(m)) for m in wide]
        if any(m < 0 or abs(m - w) > 1e-3 for m, w in zip(margin, wide)):
            return None
        steps = {(d - 1) / cls._cells(n, m) for kind, n, m, d in zip(kinds, count, margin, held.divisions) if kind != cls.LINEAR and n > 1 and (n > 2 or m)}
        if len(steps) > 1 or any(step < 1 or not step.is_integer() for step in steps):
            return None
        step = int(next(iter(steps), 1))
        axes, reach = zip(*(cls._axis(kind, n, step, m) for kind, n, m in zip(kinds, count, margin)))
        bends = held.node is not None  # one that bends nothing says no reach
        if tuple(len(m) for m in axes) != held.divisions or bends and held.window != tuple(min(r, d) for r, d in zip(reach, held.divisions)):
            return None
        points = np.array(held.first, "f8")  # as they come to what moves them
        exact = [cls._cells(n, m) / cls._cells(n) for n, m in zip(count, margin)]
        moves = cls._along([np.linalg.pinv(m) for m in axes], points - cls._even(held.divisions, exact))
        found = cls(kinds, count, cls._even(count) + moves)
        found.axes = list(axes)
        off = np.abs(found._told(step, margin).points - points).max()
        return found if off <= 10 * held.EVEN * max(float(np.ptp(points, axis=0).max()), 1.0) else None

    def back(self, rows: Any) -> Optional[Any]:
        """What each of its points holds that comes to *rows*, one a point of the ``ffd`` it was
        read from (:class:`Told`'s ``follows``); ``None`` where nothing does."""
        rows = np.asarray(rows, "f8")
        if self.axes is None:
            return rows
        found = self._along([np.linalg.pinv(m) for m in self.axes], rows)
        off = np.abs(self._along(self.axes, found) - rows).max()
        return found if off <= 10 * MaLattice.EVEN * max(float(np.abs(rows).max()), 1.0) else None

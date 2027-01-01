# !/usr/bin/python
# coding=utf-8
"""Where one object stood and stands now, held to each other frame by frame: the places' half of a
:class:`~pythontk.math_utils.motion_check.MotionCheck`."""

import math
from typing import List, Optional, Tuple

import numpy as np

from pythontk.math_utils.motion_report import MotionLimits, MotionStray


class MotionPlaces:
    """The places of the object *name*: *was*, and *now*, a matrix a frame.

    Parameters:
        name: What a report calls the object.
        was, now: ``(frames, 4, 4)`` of each side.
        points: Those of its own space it is held at; ``None`` for its origin alone.
        frames: Those the matrices were read at.
        rounding: What a number of either may be off by, as a share of it.
        from_first: Whether its own space at the first frame is taken as the original's.
    """

    def __init__(
        self,
        name: str,
        was: np.ndarray,
        now: np.ndarray,
        points: Optional[np.ndarray],
        frames: List[float],
        rounding: float = 0.0,
        from_first: bool = False,
    ):
        self.name, self.was, self.now, self.points = name, was, now, points
        self.frames, self.rounding, self.from_first = frames, rounding, from_first
        #: At which frames both are numbers.
        self.whole = np.isfinite(was).all((1, 2)) & np.isfinite(now).all((1, 2))
        #: The row its own space is taken from; ``None`` where that is not asked, or it never has one.
        self.first = self._first_space(now, was) if from_first else None

    def stray(self, limits: MotionLimits) -> MotionStray:
        """How far it is from where it was, at the farthest."""
        points = self._held_at(limits.reach)
        was, now = (np.where(self.whole[:, None, None], m, 0) for m in (self.was, self._from(self.first, self.now, self.was)))
        # Far from the origin rounding alone moves things: 0.05 cm at a kilometer in 32 bits.
        off = self._apart(now, was, points, self._forgiven(self.rounding, was, points), self.first)
        far = off.max(axis=1)
        i = int(np.argmax(far >= far.max() * (1 - 1e-9)))
        p = int(off[i].argmax())
        past = np.flatnonzero(far > limits.stray)
        parts = self._parts(was[i, :3, :3], now[i, :3, :3]) if len(past) else (0.0, 0.0, 0.0, False)
        at = was[i, :3, :3] @ points[p] + was[i, :3, 3]
        own = p < len(points) - (6 if limits.reach else 0)
        first = self.frames[past[0]] if len(past) else None
        moved = float(np.linalg.norm((now - was)[i, :3, 3]))
        return MotionStray(self.name, float(far[i]), self.frames[i], tuple(at.tolist()), first, len(past), moved, *parts, own)

    def follows(self, above: "MotionPlaces", limits: MotionLimits) -> bool:
        """Whether it stands within the limit of where it would had it only been carried along by the one
        *above*. From the first frame on a fixed change of its own is allowed, and one of the space above:
        no number says which of the two a drift there from the start is, so either will do."""
        whole = self.whole & above.whole
        if not whole.any():
            return False
        points = self._held_at(limits.reach)
        was, now, top, top_now = (m[whole] for m in (self.was, self.now, above.was, above.now))
        # What is left of a space above that is flat: by its scales against one another, whatever their size.
        turned, local = np.linalg.pinv(top[:, :3, :3], 1e-6), np.zeros_like(was)
        local[:, :3, :3] = turned @ was[:, :3, :3]
        local[:, :3, 3:] = turned @ (was[:, :3, 3:] - top[:, :3, 3:])
        local[:, 3, 3] = 1
        # It is worked out from four places, each with a rounding of its own.
        rounding, origin = 2 * max(self.rounding, above.rounding), np.zeros((1, 3))
        forgiven = sum(self._forgiven(rounding, m, at) for m, at in ((was, points), (top, origin), (top_now, origin)))
        spaces = [top_now]
        if self.from_first:
            spaces.append(self._from(self._first_space(top_now, top), top_now, top))
        for space in spaces:
            carried = space @ local
            first = self._first_space(now, carried) if self.from_first else None
            if self._apart(self._from(first, now, carried), carried, points, forgiven, first).max() <= limits.stray:
                return True
        return False

    def _held_at(self, reach: float) -> np.ndarray:
        """The points of its own space it is held at: its box, and *reach* centimeters out along each axis.
        What a point is off by grows evenly along any line, so no point inside is farther."""
        own = self.points if self.points is not None and len(self.points) else np.zeros((1, 3))
        if not reach:
            return own
        size = np.linalg.norm(self.was[:, :3, :3], axis=1)
        size = np.max(np.where(np.isfinite(size), size, 0), axis=0)
        tips = np.where(size > 0, reach / np.where(size > 0, size, 1), reach) * np.eye(3)
        return np.vstack([own, tips, -tips])

    @staticmethod
    def _apart(
        now: np.ndarray, was: np.ndarray, points: np.ndarray, forgiven: np.ndarray, first: Optional[int]
    ) -> np.ndarray:
        """How far each of *points* is from where it was, ``(frames, points)``; where that is no more than is
        *forgiven* there, not at all. The rounding of the row *first* is in all that was taken from it."""
        delta = now - was
        off = np.linalg.norm(delta[:, :3, :3] @ points.T + delta[:, :3, 3:], axis=1)
        return np.where(off <= (forgiven if first is None else forgiven + forgiven[first]), 0, off)

    @staticmethod
    def _forgiven(rounding: float, matrices: np.ndarray, points: np.ndarray) -> np.ndarray:
        """What rounding alone may move each of *points* by, ``(frames, points)``: a share of the largest
        number its place is added up from, however near the origin it ends up."""
        if not rounding:
            return np.zeros((len(matrices), 1))
        return rounding * (np.abs(matrices[:, :3, :3]) @ np.abs(points.T) + np.abs(matrices[:, :3, 3:])).max(axis=1)

    @staticmethod
    def _first_space(now: np.ndarray, was: np.ndarray) -> Optional[int]:
        """The first row at which both have a space, being no point, line or plane. That is a matter of
        shape, not of size, so it is asked of their scales against one another."""
        solid = np.ones(len(was), bool)
        for matrices in (now, was):
            whole = np.isfinite(matrices).all((1, 2))
            scales = np.linalg.svd(np.where(whole[:, None, None], matrices, 0)[:, :3, :3], compute_uv=False)
            solid &= whole & (scales[:, -1] > 1e-6 * scales[:, 0])
        return int(solid.argmax()) if solid.any() else None

    @staticmethod
    def _from(first: Optional[int], now: np.ndarray, was: np.ndarray) -> np.ndarray:
        """*now*, its own space at the row *first* taken as that of *was* there."""
        return now if first is None else now @ np.linalg.solve(now[first], was[first])

    @staticmethod
    def _parts(a: np.ndarray, b: np.ndarray) -> Tuple[Optional[float], float, float, bool]:
        """How the 3x3 *b* is not *a*: turned (degrees; ``None`` where that has no meaning), scaled (%),
        sheared (degrees), mirrored."""

        def axes(m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            size = np.linalg.norm(m, axis=0)
            flat = size <= size.max(initial=0) * 1e-9 + 1e-300
            return size, flat, m / np.where(flat, 1, size)

        def turn(m: np.ndarray) -> np.ndarray:
            u, _, v = np.linalg.svd(m)  # the nearest rotation, so that no axis comes first
            return u @ v

        def lean(m: np.ndarray) -> np.ndarray:
            return np.degrees(np.arcsin(np.clip([m[:, i] @ m[:, j] for i, j in ((0, 1), (1, 2), (2, 0))], -1, 1)))

        (size_a, flat_a, a), (size_b, flat_b, b) = axes(a), axes(b)
        share = np.where(size_a > 0, np.abs(size_b - size_a) / np.where(size_a > 0, size_a, 1), np.where(size_b > 0, np.inf, 0))
        scaled = 100 * float(share.max())
        if flat_a.any() or flat_b.any():
            return None, scaled, 0.0, False
        if (np.linalg.det(a) < 0) != (np.linalg.det(b) < 0):
            return None, scaled, 0.0, True
        r = turn(b) @ turn(a).T
        skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
        # By its tangent: an arc cosine reads a small turn as none.
        turned = math.degrees(math.atan2(np.linalg.norm(skew), np.trace(r) - 1))
        return turned, scaled, float(np.abs(lean(b) - lean(a)).max()), False

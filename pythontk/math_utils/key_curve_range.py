# !/usr/bin/python
# coding=utf-8
"""How far a curve reaches, and one held in a range of values.
Called as ``KeyCurve.reach`` and ``KeyCurve.within``."""

import math
from dataclasses import replace
from typing import Iterator, List, Sequence, Tuple

from pythontk.math_utils.key_curve import CurveKey, KeyCurve, Vec


class CurveRange:
    """What *curve* gives, held to the values an application keeps it between."""

    #: Two values this near are one.
    NEAR = 1e-7

    def __init__(self, curve: KeyCurve):
        self.curve = curve

    def reach(self) -> Tuple[float, float]:
        """``KeyCurve.reach``."""
        low, high = self.curve.value_bounds()
        for pre, way in ((True, -1.0), (False, 1.0)):
            mode = self.curve.pre_infinity if pre else self.curve.post_infinity
            slope = 0.0
            if mode == "linear":
                slope = way * self.curve._end_slope(pre)
            elif mode == "cycle_offset" and self.curve.keys:
                slope = way * (self.curve.keys[-1].value - self.curve.keys[0].value)
            if abs(slope) > self.NEAR:
                low, high = (low, math.inf) if slope > 0.0 else (-math.inf, high)
        return low, high

    def within(self, low: float, high: float) -> KeyCurve:
        """``KeyCurve.within``."""
        curve, (least, most) = self.curve, self.reach()
        if not curve.keys or (least >= low - self.NEAR and most <= high + self.NEAR):
            return curve
        modes = [curve.pre_infinity, curve.post_infinity]
        past = [self._beyond(pre, low, high) if mode == "linear" else [] for pre, mode in zip((True, False), modes)]
        if "cycle_offset" in modes or any(past) and not set(modes) <= {"constant", "linear"}:
            raise ValueError("a curve that climbs with each repeat, or repeats and goes on along a slope, is held in no range")
        modes = ["constant" if mode == "linear" and not self._goes_on(pre, low, high) else mode for pre, mode in zip((True, False), modes)]
        held = lambda value: min(max(value, low), high)  # noqa: E731
        keys = [replace(curve.keys[0], value=held(curve.keys[0].value))]
        for index, key in enumerate(curve.keys[1:]):
            for out, into, shape, samples, (time, value) in self._pieces(index, low, high):
                keys[-1] = replace(keys[-1], out_handle=out, interpolation=shape, samples=samples)
                keys.append(CurveKey(time, value, into, broken=True))
            keys[-1] = replace(key, value=held(key.value), in_handle=keys[-1].in_handle)
        for (x, y), (time, value) in self._pairs(keys[-1], past[1]):
            third = (time - x) / 3.0, (value - y) / 3.0
            keys[-1] = replace(keys[-1], out_handle=third, interpolation="linear", samples=None)
            keys.append(CurveKey(time, value, (-third[0], -third[1]), third if modes[1] == "linear" else (1.0, 0.0), broken=True))
        for (x, y), (time, value) in self._pairs(keys[0], past[0]):
            third = (x - time) / 3.0, (y - value) / 3.0
            keys[0] = replace(keys[0], in_handle=(-third[0], -third[1]))
            keys.insert(0, CurveKey(time, value, (-third[0], -third[1]) if modes[0] == "linear" else (-1.0, 0.0), third, "linear", broken=True))
        # What is cut beside an end key does not turn its line.
        return replace(curve, keys=keys, pre_infinity=modes[0], post_infinity=modes[1])._with_ends_of(curve)

    @staticmethod
    def _pairs(key: CurveKey, ends: Sequence[Vec]) -> List[Tuple[Vec, Vec]]:
        """Each step from *key* on through *ends*."""
        way = [(key.time, key.value), *ends]
        return list(zip(way, way[1:]))

    def _goes_on(self, pre: bool, low: float, high: float) -> bool:
        """Whether the line the curve goes on along past an end leaves *low* to *high* nowhere,
        however far on: nothing bounds the way it goes."""
        slope = self.curve._end_slope(pre)
        return abs(slope) > self.NEAR and math.isinf(high if (slope > 0.0) != pre else low)

    def _beyond(self, pre: bool, low: float, high: float) -> List[Vec]:
        """Where the line the curve goes on along past an end meets *low* and *high*, from that
        end on: what it holds from the last of them, a frame past which is one more where it
        holds nothing (:meth:`_goes_on`)."""
        key, slope = self.curve.keys[0 if pre else -1], self.curve._end_slope(pre)
        if abs(slope) <= self.NEAR:
            return []
        met = sorted(((to - key.value) / slope, to) for to in (low, high) if math.isfinite(to))
        met = [(key.time + by, to) for by, to in met if (by < -self.NEAR if pre else by > self.NEAR)]
        met = met[::-1] if pre else met
        way = -1.0 if pre else 1.0
        return [*met, (met[-1][0] + way, met[-1][1] + way * slope)] if met and self._goes_on(pre, low, high) else met

    def _pieces(self, index: int, low: float, high: float) -> Iterator[Tuple[Vec, Vec, str, List[Vec], Vec]]:
        """The span after key *index*, cut where it leaves the range and where it is back:
        ``(the handle out of a piece's start, the one into its end, its shape, its samples, its
        end)``, one past the range a hold at that end of it."""
        curve = self.curve
        a, b = curve.keys[index], curve.keys[index + 1]
        held = lambda value: min(max(value, low), high)  # noqa: E731
        if a.interpolation in ("step", "stepnext"):
            yield a.out_handle, b.in_handle, a.interpolation, a.samples, (b.time, held(b.value))
            return
        if a.samples:
            way = [(a.time, a.value), *a.samples, (b.time, b.value)]
            told = [(t + (u - t) * s, v + (w - v) * s) for (t, v), (u, w) in zip(way, way[1:]) for s in (0.0, *self._cuts((v, v + (w - v) / 3.0, w - (w - v) / 3.0, w), low, high))]
            yield a.out_handle, b.in_handle, a.interpolation, [(t, held(v)) for t, v in told[1:]], (b.time, held(b.value))
            return
        if a.interpolation == "linear":
            part = (b.time - a.time) / 3.0, (b.value - a.value) / 3.0
            points = (a.time, a.value), (a.time + part[0], a.value + part[1]), (b.time - part[0], b.value - part[1]), (b.time, b.value)
        else:
            points = curve.control_points(index)
        cuts = [0.0, *self._cuts([y for _x, y in points], low, high), 1.0]
        cuts = cuts if len(cuts) == 2 else self._plain(points, cuts)
        for start, end in zip(cuts, cuts[1:]):
            (t, v), one, two, (u, w) = points if len(cuts) == 2 else KeyCurve.bezier_piece(points, start, end)
            middle = KeyCurve._bez(v, one[1], two[1], w, 0.5)
            if not low - self.NEAR <= middle <= high + self.NEAR:
                third = (u - t) / 3.0
                yield (third, 0.0), (-third, 0.0), a.interpolation, None, (u, held(w))
            elif len(cuts) == 2:
                yield a.out_handle, b.in_handle, a.interpolation, None, (u, held(w))
            else:
                yield (one[0] - t, one[1] - v), (two[0] - u, two[1] - w), a.interpolation, None, (u, held(w))

    def _cuts(self, values: Sequence[float], low: float, high: float) -> List[float]:
        """Where along a cubic of control *values* it passes *low* or *high*, in order."""
        at = lambda s: KeyCurve._bez(*values, s)  # noqa: E731
        turns = [0.0, *sorted(KeyCurve._extrema_params(*values)), 1.0]
        out = []
        for start, end in zip(turns, turns[1:]):  # it only rises, or only falls, from one to the next
            least, most = sorted((at(start), at(end)))
            for limit in (low, high):
                if least < limit - self.NEAR and most > limit + self.NEAR:
                    one, two, rises = start, end, at(end) > at(start)
                    for _halving in range(60):
                        middle = 0.5 * (one + two)
                        one, two = (middle, two) if (at(middle) < limit) == rises else (one, middle)
                    out.append(0.5 * (one + two))
        return sorted(out)

    def _plain(self, points: Sequence[Vec], cuts: Sequence[float]) -> List[float]:
        """*cuts*, and one more in each piece whose handle would reach past its other end: no
        curve's does (``KeyCurve.control_points``)."""
        out = [cuts[0]]
        for start, end in zip(cuts, cuts[1:]):
            (t, _v), one, two, (u, _w) = KeyCurve.bezier_piece(points, start, end)
            if one[0] - u > self.NEAR or t - two[0] > self.NEAR:
                out += self._plain(points, (start, 0.5 * (start + end), end))[1:]
            else:
                out.append(end)
        return out


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

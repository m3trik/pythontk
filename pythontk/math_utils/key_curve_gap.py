# !/usr/bin/python
# coding=utf-8
"""The farthest one curve plays from another, at any time, and which key or tangent takes it there.
Called as ``KeyCurve.gap_from``.

Every time is compared, not samples: each curve is laid out as cubic pieces over the window (holds,
lines, repeats past its ends and all), and between two of their times the pieces are cut alike. Where
both run through time alike, as all do but a pair with a weighted handle of another length, their
difference is itself one cubic, whose farthest point is a root. Where they do not, the stretch is halved
until no part of it can hold more than was measured.
"""

import math
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from pythontk.math_utils.key_curve import TIME_EPS, CurveKey, KeyCurve
from pythontk.math_utils.key_curve_changes import KeyChange, KeyChanges


class CurveGap(NamedTuple):
    """The farthest one curve plays from another."""

    distance: float
    #: When, in the original's frames, and what each plays there.
    time: float
    was: float
    now: float
    #: What of the curve is at fault, in words: "the out tangent of key 8". Empty where nothing differs.
    cause: str = ""

    def __str__(self) -> str:
        return f"{self.distance:.3g} off at frame {self.time:.4g}: {self.cause}"


class CurveGapSearch:
    """An original curve, *was*, and the one it became, *now*, on the same frames."""

    #: The most times a stretch of two weighted spans is halved.
    _DEEPEST = 60

    def __init__(self, was: KeyCurve, now: KeyCurve):
        self.was, self.now = was, now

    def farthest(self, start: Optional[float] = None, end: Optional[float] = None, limit: float = 0.0) -> CurveGap:
        """The farthest the two are apart at any time from *start* to *end* (``KeyCurve.gap_from``)."""
        was, now = self.was, self.now
        times = [k.time for k in (*was.keys, *now.keys)]
        run = max([1.0, *(c.keys[-1].time - c.keys[0].time for c in (was, now) if c.keys)])
        start, end = (
            float(given) if given is not None
            # Where either goes on past its keys, what it does there is read over a run of them.
            else outermost(times, default=0.0) + (0 if {getattr(was, side), getattr(now, side)} == {"constant"} else by)
            for given, outermost, side, by in ((start, min, "pre_infinity", -run), (end, max, "post_infinity", run))
        )
        if all(getattr(was, side) == getattr(now, side) for side in ("keys", "weighted", "pre_infinity", "post_infinity")):
            held = was.evaluate(start)
            return CurveGap(0.0, start, held, held)
        for curve, whose in ((was, "the original's"), (now, "its")):
            for k in curve.keys:
                drawn = (k.time, k.value, *k.in_handle, *k.out_handle, *(v for at in k.samples or () for v in at))
                if not all(map(math.isfinite, drawn)):
                    said = f"{whose} key at {k.time:g} holds no finite number"
                    return CurveGap(math.inf, k.time, was.evaluate(k.time), now.evaluate(k.time), said)
        best = self._at_keys(np.unique(np.clip([start, end, *times], start, end)))
        pieces = self._pieces(was, start, end), self._pieces(now, start, end)
        cuts = np.unique(np.clip(np.concatenate([[start, end], *(p[0][:, [0, 3]].ravel() for p in pieces)]), start, end))
        # A stretch shorter than what two keys of one time may be apart is no stretch.
        wide = np.flatnonzero(np.diff(cuts) > TIME_EPS)
        if len(wide):
            best = self._farther(best, self._between(*pieces, cuts[wide], cuts[wide + 1], limit))
        return best._replace(cause=self._cause(self._beside(best))) if best.distance > 0 else best

    def _beside(self, gap: CurveGap) -> float:
        """A time in the span *gap* was read in: at a key, that may be the one that ends there."""
        times = (gap.time, gap.time - 3 * TIME_EPS, gap.time + 3 * TIME_EPS)
        apart = np.abs(self.now.values_at(times) - self.was.values_at(times))
        return times[int(np.argmin(np.abs(apart - gap.distance) - [1e-6 * gap.distance, 0, 0]))]

    def _at_keys(self, at: np.ndarray) -> CurveGap:
        """The farthest apart at the keys themselves, where a step may show a value for that instant
        alone. A key within ``TIME_EPS`` of a time is on it; just beside a key of one curve alone, which
        may jump there, nothing is told."""
        sides, told = [], np.ones(len(at), bool)
        for curve in (self.was, self.now):
            values = curve.values_at(at)
            if curve.keys:
                times = np.array(curve.times())
                after = np.clip(np.searchsorted(times, at), 1, max(len(times) - 1, 1))
                pair = np.stack([after - 1, np.minimum(after, len(times) - 1)])
                off = np.abs(times[pair] - at)
                nearest, off = np.where(off[0] <= off[1], pair[0], pair[1]), off.min(axis=0)
                on = off <= TIME_EPS
                values[on] = np.array([k.value for k in curve.keys])[nearest[on]]
                told &= on | (off > 2 * TIME_EPS)
            sides.append(values)
        if not told.any():
            return CurveGap(0.0, float(at[0]), float(sides[0][0]), float(sides[1][0]))
        return self._most(at[told], sides[0][told], sides[1][told])

    @staticmethod
    def _most(times: np.ndarray, was: np.ndarray, now: np.ndarray) -> CurveGap:
        """The farthest of some readings; of equals, the first."""
        off = np.abs(now - was)
        i = int(np.lexsort((times, off < off.max() * (1 - 1e-9)))[0])
        return CurveGap(float(off[i]), float(times[i]), float(was[i]), float(now[i]))

    @staticmethod
    def _farther(a: CurveGap, b: CurveGap) -> CurveGap:
        return b if b.distance > a.distance * (1 + 1e-9) else a

    def _between(self, was, now, t0: np.ndarray, t1: np.ndarray, limit: float) -> CurveGap:
        """The farthest apart two sets of pieces are over the stretches *t0* to *t1*, in none of which
        either has an end."""
        middle = (t0 + t1) / 2
        ax, ay = self._cut(*(part[self._piece_at(was[0], middle)] for part in was), t0, t1)
        bx, by = self._cut(*(part[self._piece_at(now[0], middle)] for part in now), t0, t1)
        ends = [(x[:, end], y[:, end], other[:, end]) for end in (0, 3) for x, y, other in ((ax, ay, by),)]
        best = self._most(*(np.concatenate(part) for part in zip(*ends)))
        alike = (np.abs(ax - bx) <= 1e-9 * (t1 - t0)[:, None]).all(axis=1)
        if alike.any():
            x, y, other = ax[alike], ay[alike], by[alike]
            at = self._turns(other - y)
            read = [self._at(c[:, None, :], at) for c in (x, y, other)]
            best = self._farther(best, self._most(*(r.ravel() for r in read)))
        ax, ay, bx, by = (c[~alike] for c in (ax, ay, bx, by))
        spread = max((float(np.ptp(np.concatenate([ay.ravel(), by.ravel()]))) if len(ay) else 0.0), 1e-300)
        for _ in range(self._DEEPEST):
            if not len(ax):
                break
            # No point of a cubic is farther from the line between its ends than 3/4 of its control points are.
            bow_a, bow_b = self._bow(ax, ay), self._bow(bx, by)
            ceiling = np.maximum(np.abs(ay[:, 0] - by[:, 0]), np.abs(ay[:, 3] - by[:, 3])) + bow_a + bow_b
            left = ceiling > max(best.distance + 1e-6 * spread, limit)
            ax, ay, bx, by = (c[left] for c in (ax, ay, bx, by))
            if not len(ax):
                break
            # Halved in the middle of the more bent one, so that even an upright tangent gets nearer.
            more = (bow_a >= bow_b)[left]
            t = self._at(np.where(more[:, None], ax, bx), np.full(len(ax), 0.5))
            (ax, ay), (bx, by) = (
                self._halved(x, y, np.where(own, 0.5, self._when(x, t)), t) for x, y, own in ((ax, ay, more), (bx, by, ~more))
            )
            first = slice(0, len(t))
            best = self._farther(best, self._most(ax[first, 3], ay[first, 3], by[first, 3]))
            wide = ax[:, 3] - ax[:, 0] > 1e-12 * np.maximum(1.0, np.abs(ax[:, 0]))
            ax, ay, bx, by = (c[wide] for c in (ax, ay, bx, by))
        return best

    # --- cubic pieces: rows of four control points, in time and in value ------------------------------
    @staticmethod
    def _pieces(curve: KeyCurve, start: float, end: float) -> Tuple[np.ndarray, np.ndarray]:
        """*curve* from *start* to *end*, its infinity laid out, as ``(times, values)`` of cubic pieces."""
        keys = curve.keys
        rows: List[Tuple[KeyCurve, ...]] = []

        def line(t0, v0, t1, v1):
            dt, dv = (t1 - t0) / 3, (v1 - v0) / 3
            return (t0, t0 + dt, t1 - dt, t1), (v0, v0 + dv, v1 - dv, v1)

        if not keys:
            rows = [line(start, 0.0, max(end, start + 1), 0.0)]
        for i, (a, b) in enumerate(zip(keys, keys[1:])):
            if b.time <= a.time:
                continue
            if a.interpolation == "step":
                rows.append(line(a.time, a.value, b.time, a.value))
            elif a.interpolation == "stepnext":
                rows.append(line(a.time, b.value, b.time, b.value))
            elif a.samples:
                run = [(a.time, a.value), *a.samples, (b.time, b.value)]
                rows += [line(*p, *q) for p, q in zip(run, run[1:]) if q[0] > p[0]]
            elif a.interpolation == "linear":
                rows.append(line(a.time, a.value, b.time, b.value))
            else:
                rows.append(tuple(zip(*curve.control_points(i))))
        inside = np.array(rows, float).reshape(-1, 2, 4)
        if not keys:
            return inside[:, 0], inside[:, 1]
        first, last = keys[0], keys[-1]
        period = last.time - first.time
        out = [inside]
        for pre, far, mode, key in ((True, start, curve.pre_infinity, first), (False, end, curve.post_infinity, last)):
            if (far >= key.time) if pre else (far <= key.time):
                continue
            if mode in ("constant", "linear") or len(keys) < 2 or period <= TIME_EPS:
                far_value = curve.evaluate(far)
                out.append(np.array([line(far, far_value, key.time, key.value) if pre else line(key.time, key.value, far, far_value)]))
                continue
            turns = range(math.floor((far - first.time) / period), 0) if pre else range(1, math.ceil((far - first.time) / period))
            for n in turns:
                piece = inside.copy()
                if mode == "oscillate" and n % 2:
                    piece = piece[:, :, ::-1]
                    piece[:, 0] = first.time + last.time - piece[:, 0]
                piece[:, 0] += n * period
                if mode == "cycle_offset":
                    piece[:, 1] += n * (last.value - first.value)
                out.append(piece)
        laid = np.concatenate(out)
        laid = laid[np.argsort(laid[:, 0, 0], kind="stable")]
        return laid[:, 0], laid[:, 1]

    @staticmethod
    def _piece_at(times: np.ndarray, at: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(times[:, 0], at, side="right") - 1, 0, len(times) - 1)

    @staticmethod
    def _at(c: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Cubics *c* (their control points on the last axis) at the parameters *s*."""
        return KeyCurve._bez(c[..., 0], c[..., 1], c[..., 2], c[..., 3], s)

    @staticmethod
    def _when(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The parameter at which each piece's time is *t*, exact at its ends."""
        s = np.where(t >= x[:, 3], 1.0, 0.0)
        some = np.flatnonzero((t > x[:, 0]) & (t < x[:, 3]))
        if len(some):
            s[some] = KeyCurve._parameters(t[some], *(x[some, i] for i in range(4)))
        return s

    @classmethod
    def _cut(cls, x: np.ndarray, y: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The part of each piece between two of its times, as a piece."""
        s0, s1 = cls._when(x, t0), cls._when(x, t1)

        def part(c: np.ndarray) -> np.ndarray:
            def blend(*at: np.ndarray) -> np.ndarray:
                p = c
                for s in at:
                    p = p[:, :-1] * (1 - s)[:, None] + p[:, 1:] * s[:, None]
                return p[:, 0]

            return np.stack([blend(s0, s0, s0), blend(s0, s0, s1), blend(s0, s1, s1), blend(s1, s1, s1)], axis=1)

        times = part(x)
        times[:, 0], times[:, 3] = t0, t1
        return times, part(y)

    @staticmethod
    def _halved(x: np.ndarray, y: np.ndarray, s: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Each piece parted at the parameter *s*, where its time is *t*: all the first parts, then the second."""

        def parted(c: np.ndarray) -> np.ndarray:
            rows, at = [c], s[:, None]
            for _ in range(3):
                rows.append(rows[-1][:, :-1] * (1 - at) + rows[-1][:, 1:] * at)
            return np.concatenate([np.stack([r[:, 0] for r in rows], axis=1), np.stack([r[:, -1] for r in rows[::-1]], axis=1)])

        times = parted(x)
        times[: len(t), 3] = times[len(t) :, 0] = t
        return times, parted(y)

    @staticmethod
    def _bow(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """How far each piece can lie from the straight line between its ends."""
        slope = (y[:, 3] - y[:, 0]) / (x[:, 3] - x[:, 0])
        line = y[:, :1] + (x[:, 1:3] - x[:, :1]) * slope[:, None]
        return 0.75 * np.abs(y[:, 1:3] - line).max(axis=1)

    @staticmethod
    def _turns(c: np.ndarray) -> np.ndarray:
        """The parameters inside each cubic where it turns, two to a row (an end where it does not)."""
        a = -c[:, 0] + 3 * c[:, 1] - 3 * c[:, 2] + c[:, 3]
        b = 2 * (c[:, 0] - 2 * c[:, 1] + c[:, 2])
        k = c[:, 1] - c[:, 0]
        with np.errstate(all="ignore"):
            q = -0.5 * (b + np.copysign(np.sqrt(b * b - 4 * a * k), b))
            roots = np.stack([q / a, k / q], axis=1)
        return np.where((roots > 0) & (roots < 1), roots, 0.0)

    # --- what of the curve is at fault ------------------------------------------------------------
    def _cause(self, t: float) -> str:
        """Which key, or side of one, takes the curves apart at *t*, in words."""
        was, now = self.was.keys, self.now.keys
        if not was or not now:
            return "it has no keys" if was else "it had no keys"
        first, last = was[0], was[-1]
        for beyond, key, mine, side, words in (
            (t < first.time - TIME_EPS, first, now[0], "pre_infinity", "before its first key"),
            (t > last.time + TIME_EPS, last, now[-1], "post_infinity", "after its last key"),
        ):
            if not beyond:
                continue
            old, new = getattr(self.was, side), getattr(self.now, side)
            if old != new:
                return f"{words} it is {new}, where it was {old}"
            if abs(key.time - mine.time) > TIME_EPS:
                if self.now.index_at(key.time) < 0:
                    return self._key_said(key, t)
                return f"the key added at {min(now, key=lambda k: abs(k.time - t)).time:g}"
            period = last.time - first.time
            if old in ("constant", "linear") or period <= TIME_EPS:
                pre = side == "pre_infinity"
                turned = abs(self.now._end_slope(pre) - self.was._end_slope(pre)) * abs(t - key.time)
                if old == "constant" or abs(key.value - mine.value) >= turned:
                    return f"the value of key {key.time:g}"
                return f"the {'in' if pre else 'out'} tangent of key {key.time:g}"
            turns, over = divmod(t - first.time, period)
            t = last.time - over if old == "oscillate" and turns % 2 else first.time + over
            break
        i = min(max(self.was._key_before(t), 0), max(len(was) - 2, 0))
        around = was[i : i + 2]
        lost = [k for k in around if self.now.index_at(k.time) < 0]
        if lost:
            return self._key_said(min(lost, key=lambda k: abs(k.time - t)), t)
        j = self.now._key_before(t + TIME_EPS)
        for k in sorted(now[max(j, 0) : j + 2], key=lambda k: abs(k.time - t)):
            if self.was.index_at(k.time) < 0:
                return f"the key added at {k.time:g}"
        if len(around) < 2:
            return f"the value of key {around[0].time:g}"
        a, b = around
        c, d = (now[self.now.index_at(k.time)] for k in around)
        if a.interpolation != c.interpolation:
            return str(KeyChange("interpolation", a.time, a.interpolation, c.interpolation))
        if a.interpolation != "bezier" or a.samples or c.samples:
            if (a.value, b.value) == (c.value, d.value):
                return f"what plays between key {a.time:g} and key {b.time:g}"
            return f"the value of key {(a if abs(a.value - c.value) >= abs(b.value - d.value) else b).time:g}"
        return self._part_at(i, self.now.index_at(a.time), t)

    def _key_said(self, key: CurveKey, t: float) -> str:
        """What became of a *key* of the original that the curve has none like."""
        moved = next((c for c in KeyChanges(self.was, self.now).past(TIME_EPS) if c.what == "moved" and c.time == key.time), None)
        return str(moved) if moved else f"key {key.time:g} is gone"

    def _part_at(self, i: int, j: int, t: float) -> str:
        """Which of a span's two values and two tangents moves it most at *t*, each changed alone."""
        a, b = self.was.keys[i : i + 2]
        p, q = (np.array(curve.control_points(n), float) for curve, n in ((self.was, i), (self.now, j)))
        shift = q - p

        def plays(*parts: Tuple[int, np.ndarray]) -> float:
            points = p.copy()
            for n, by in parts:
                points[n] += by
            return KeyCurve._bez(*points[:, 1].tolist(), KeyCurve.bezier_parameter(t, *points[:, 0].tolist()))

        def moved(*parts: Tuple[int, np.ndarray]) -> float:
            return abs(plays(*parts) - level)

        level = plays()
        by = {
            f"the value of key {a.time:g}": moved((0, shift[0]), (1, shift[0])),
            f"the out tangent of key {a.time:g}": moved((1, shift[1] - shift[0])),
            f"the in tangent of key {b.time:g}": moved((2, shift[2] - shift[3])),
            f"the value of key {b.time:g}": moved((2, shift[3]), (3, shift[3])),
        }
        return max(by, key=by.get)

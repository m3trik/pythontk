# !/usr/bin/python
# coding=utf-8
"""What was authored in a curve, held to what was: its keys, their tangents and types, its infinity.
Called as ``KeyCurve.changes_from``; whether the two still *play* the same is ``KeyCurve.gap_from``."""

from typing import Any, List, NamedTuple, Optional, Tuple

import numpy as np

from pythontk.math_utils.key_curve import TIME_EPS, KeyCurve


class KeyChange(NamedTuple):
    """One thing a curve's keys no longer say as they did."""

    #: ``lost``, ``added``, ``moved``, ``value``, ``in tangent``, ``out tangent``, ``in type``, ``out type``,
    #: ``interpolation``, ``span`` (what no handle draws), ``broken``, ``breakdown``, ``weighted``,
    #: ``before`` or ``after`` (its infinity).
    what: str
    #: The original's key it is about; ``None`` where it is the whole curve.
    time: Optional[float] = None
    was: Any = None
    now: Any = None

    def __str__(self) -> str:
        at, was, now = (f"{v:.6g}" if isinstance(v, float) else v for v in (self.time, self.was, self.now))
        return {
            "lost": "its keys are gone" if at is None else f"key {at} is gone",
            "added": "it has keys, where it had none" if at is None else f"a key was added at {at}",
            "moved": f"key {at} is at {now}",
            "value": f"key {at} is {now}, where it was {was}",
            "in tangent": f"the in tangent of key {at} changed",
            "out tangent": f"the out tangent of key {at} changed",
            "in type": f"the in tangent of key {at} is {now}, where it was {was}",
            "out type": f"the out tangent of key {at} is {now}, where it was {was}",
            "interpolation": f"the span after key {at} is {now}, where it was {was}",
            "span": f"the span after key {at} plays otherwise",
            "broken": f"the tangents of key {at} are {'broken' if self.now else 'unified'}",
            "breakdown": f"key {at} is {'a' if self.now else 'no'} breakdown",
            "weighted": f"its tangents are {'weighted' if self.now else 'not weighted'} now",
            "before": f"before its first key it is {now}, where it was {was}",
            "after": f"after its last key it is {now}, where it was {was}",
        }[self.what]


class KeyChanges:
    """An original curve, *was*, and the one it became, *now*, key by key."""

    def __init__(self, was: KeyCurve, now: KeyCurve):
        self.was, self.now = was, now

    def past(self, tolerance: float, rounding: float = 0.0) -> List[KeyChange]:
        """All that is off by more than *tolerance*, and *rounding* as a share of it, in the original's order."""
        was, now = self.was, self.now

        def apart(a: float, b: float) -> bool:
            return not abs(a - b) <= tolerance + rounding * max(abs(a), abs(b))

        if bool(was.keys) != bool(now.keys):
            return [KeyChange("lost" if was.keys else "added")]
        out = []
        if was.weighted != now.weighted:
            out.append(KeyChange("weighted", None, was.weighted, now.weighted))
        if was.pre_infinity != now.pre_infinity:
            out.append(KeyChange("before", None, was.pre_infinity, now.pre_infinity))
        pairs = self._aligned(max(tolerance, TIME_EPS))
        for i, j in pairs:
            if j is None:
                out.append(KeyChange("lost", was.keys[i].time, was.keys[i].value))
                continue
            b = now.keys[j]
            if i is None:
                out.append(KeyChange("added", b.time, None, b.value))
                continue
            a = was.keys[i]
            if apart(a.time, b.time):
                out.append(KeyChange("moved", a.time, a.time, b.time))
            if apart(a.value, b.value):
                out.append(KeyChange("value", a.time, a.value, b.value))
            for side, index in (("in", i - 1), ("out", i)):
                ends = self._handle_end(was, i, side, index), self._handle_end(now, j, side, index)
                if any(apart(*pair) for pair in zip(*ends)):
                    out.append(KeyChange(f"{side} tangent", a.time, *ends))
                kinds = getattr(a, f"{side}_type"), getattr(b, f"{side}_type")
                if all(kinds) and kinds[0] != kinds[1]:  # one an application did not name tells nothing
                    out.append(KeyChange(f"{side} type", a.time, *kinds))
            for what in ("interpolation", "broken", "breakdown"):
                old, new = getattr(a, what), getattr(b, what)
                if old != new:
                    out.append(KeyChange(what, a.time, old, new))
        told = {change.time for change in out}
        for (i, j), after in zip(pairs, pairs[1:]):
            # Samples follow the keys they lie between, so one of those that changed has told it.
            if None in (i, j, *after) or told & {was.keys[i].time, was.keys[after[0]].time}:
                continue
            runs = [np.reshape(curve.keys[n].samples or [], (-1, 2)) for curve, n in ((was, i), (now, j))]
            if len(runs[0]) != len(runs[1]) or not np.allclose(*runs, rtol=rounding, atol=tolerance):
                out.append(KeyChange("span", was.keys[i].time))
        if was.post_infinity != now.post_infinity:
            out.append(KeyChange("after", None, was.post_infinity, now.post_infinity))
        return out

    def _handle_end(self, curve: KeyCurve, i: int, side: str, span: int) -> Tuple[float, float]:
        """Where a handle ends, from its key: its own vector, or, of a curve that keeps its slope alone,
        that slope a third of the original's span out."""
        vector = getattr(curve.keys[i], f"{side}_handle")
        if curve.weighted:
            return vector
        keys = self.was.keys
        third = (keys[span + 1].time - keys[span].time) / 3 if 0 <= span < len(keys) - 1 else 1.0
        third = -third if side == "in" else third
        return third, KeyCurve._slope(vector) * third

    def _aligned(self, near: float) -> List[Tuple[Optional[int], Optional[int]]]:
        """Which key of each is the other's: those of one time, then, between two such, those left over
        in their order, where as many are left on both sides."""
        was, now = (curve.keys for curve in (self.was, self.now))
        pairs, i, j = [], 0, 0
        while i < len(was) and j < len(now):
            by = now[j].time - was[i].time
            if abs(by) <= near:
                pairs.append((i, j))
            i, j = i + (by >= -near), j + (by <= near)
        out: List[Tuple[Optional[int], Optional[int]]] = []
        i = j = 0
        for a, b in [*pairs, (len(was), len(now))]:
            if a - i == b - j:
                out += zip(range(i, a), range(j, b))
            else:
                loose: List[Tuple[float, Tuple[Optional[int], Optional[int]]]] = [(was[n].time, (n, None)) for n in range(i, a)]
                loose += [(now[n].time, (None, n)) for n in range(j, b)]
                out += [pair for _time, pair in sorted(loose, key=lambda row: row[0])]
            if a < len(was):
                out.append((a, b))
            i, j = a + 1, b + 1
        return out

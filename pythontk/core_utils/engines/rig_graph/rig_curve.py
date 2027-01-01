# !/usr/bin/python
# coding=utf-8
"""The numbers of a ``channel/curve`` record: how far it reaches, and one held in a range."""

import math
from typing import Any, Dict, Mapping, Tuple

from pythontk.math_utils.key_curve import CurveKey, KeyCurve


class RigCurve:
    """A driven key's curve as a record's ``params`` tell it: ``points``, each ``[driver, value]``
    and, in a ``bezier`` one, the angles in degrees into it and out of it over seconds at *fps*;
    ``interp``; ``pre`` and ``post``, what it does past its ends.

    Example:
        >>> ramp = {"points": [[0.0, 0.0], [2.0, 1.0]], "interp": "linear", "post": "linear"}
        >>> RigCurve.reach(ramp)
        (0.0, inf)
        >>> RigCurve.within(ramp, 0.0, 1.0)
        {'points': [[0.0, 0.0], [2.0, 1.0]], 'interp': 'linear'}
    """

    @staticmethod
    def curve(params: Mapping[str, Any], fps: float = 24.0) -> KeyCurve:
        """The curve *params* tell, over its driver for a time. A straight one's spans are cubics
        too: past its ends it goes on along the angle it states there."""
        points = [list(map(float, point)) for point in params.get("points") or ()]
        slopes = [(b[1] - a[1]) / (b[0] - a[0]) if b[0] != a[0] else 0.0 for a, b in zip(points, points[1:])] or [0.0]
        straight = params.get("interp") == "linear" or any(len(point) < 4 for point in points)
        angled = lambda angle: fps * math.tan(math.radians(angle))  # noqa: E731
        keys = []
        for at, point in enumerate(points):
            into, away = slopes[max(at - 1, 0)], slopes[min(at, len(slopes) - 1)]
            if not straight or len(point) >= 4 and at == 0:
                into = angled(point[2])
            if not straight or len(point) >= 4 and at == len(points) - 1:
                away = angled(point[3])
            keys.append(CurveKey(point[0], point[1], (-1.0, -into), (1.0, away)))
        ends = {f"{side}_infinity": params.get(side, "constant") for side in ("pre", "post")}
        return KeyCurve(keys, weighted=False, **ends)

    @classmethod
    def reach(cls, params: Mapping[str, Any], fps: float = 24.0) -> Tuple[float, float]:
        """``(the least, the most)`` the curve gives, whatever drives it (``KeyCurve.reach``)."""
        return cls.curve(params, fps).reach()

    @classmethod
    def within(cls, params: Mapping[str, Any], low: float, high: float, fps: float = 24.0) -> Dict[str, Any]:
        """*params* of the curve that gives what this one does, held from *low* to *high*
        (``KeyCurve.within``): itself where it reaches past neither.

        Raises:
            ValueError: No curve is that one held so (``KeyCurve.within`` says which).
        """
        curve = cls.curve(params, fps)
        held = curve.within(low, high)
        if held is curve:
            return dict(params)
        angle = lambda handle: math.degrees(math.atan(handle[1] / handle[0] / fps))  # noqa: E731
        straight = params.get("interp") == "linear"
        bends = [at for at, pre in ((0, True), (len(held.keys) - 1, False)) if cls._bends(held, pre)]
        angled = bends if straight else range(len(held.keys))  # a straight one says an angle only where its span does not
        points = [[key.time, key.value, *((angle(key.in_handle), angle(key.out_handle)) if at in angled else ())] for at, key in enumerate(held.keys)]
        said = {key: value for key, value in params.items() if key not in ("pre", "post")}
        ends = {side: mode for side, mode in (("pre", held.pre_infinity), ("post", held.post_infinity)) if mode != "constant"}
        return {**said, "points": points, **ends}

    @staticmethod
    def _bends(curve: KeyCurve, pre: bool) -> bool:
        """Whether *curve* goes on past that end along another line than that of its span there."""
        if (curve.pre_infinity if pre else curve.post_infinity) != "linear" or len(curve.keys) < 2:
            return False
        a, b = curve.keys[:2] if pre else curve.keys[-2:]
        return not math.isclose(curve._end_slope(pre), (b.value - a.value) / (b.time - a.time), rel_tol=1e-6, abs_tol=1e-9)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

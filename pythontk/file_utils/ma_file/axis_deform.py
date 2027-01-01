# !/usr/bin/python
# coding=utf-8
"""A twist, bend or taper along an axis of an object, as the deformer (``nonLinear``) of a
``.ma``.

Another application states such a deform by its method, one of an object's axes, a factor
(an angle for a twist or a bend) and the part of the mesh's own reach along the axis it works
over. A ``nonLinear`` (:class:`~pythontk.file_utils.ma_file.ma_nonlinear.MaNonLinear`) works
along its handle's Y, between two bounds: it moves every point alike where the handle hangs
under that object, turned to the axis and by nothing else, and its bounds are where that part
of the reach ends. So the handle's own place says that a ``nonLinear`` is one, and its bounds
and the mesh say the rest (:meth:`AxisDeform.read`): nothing is noted on it.
"""

from typing import Any, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_math import MaMatrix


class AxisDeform(NamedTuple):
    """One such deform. Its factor may be one number or one a frame.

    Example:
        >>> held = AxisDeform("TWIST", "Z", 1.57)
        >>> held.kind, held.turned, held.told(-1.0, 1.0)
        ('twist', (90, 0, 0), {'startAngle': 0.785, 'endAngle': -0.785, 'lowBound': -1.0, 'highBound': 1.0})
    """

    method: str
    axis: str
    factor: Any
    #: The part of the mesh's reach along the axis (:attr:`along`) it works over.
    limits: Tuple[float, float] = (0.0, 1.0)

    #: Which ``nonLinear`` each method is.
    KINDS = {"TWIST": "twist", "BEND": "bend", "TAPER": "flare"}
    #: ``{(kind, axis): (how the handle is turned from the object, the axis it works along)}``.
    TURNS = {
        **{(kind, axis): turned for kind in ("twist", "flare") for axis, turned in (("X", ((0, 0, -90), 0)), ("Y", ((0, 0, 0), 1)), ("Z", ((90, 0, 0), 2)))},
        ("bend", "X"): ((90, 0, 90), 2),
        ("bend", "Y"): ((90, 0, 0), 2),
        ("bend", "Z"): ((180, 0, 90), 0),
    }
    #: How near two numbers of single precision are one.
    NEAR = 1e-5

    @property
    def kind(self) -> str:
        """Which ``nonLinear`` it is."""
        return self.KINDS[self.method]

    @property
    def turned(self) -> Tuple[int, int, int]:
        """How the handle is turned from the object it hangs under, in degrees."""
        return self.TURNS[self.kind, self.axis][0]

    @property
    def along(self) -> int:
        """The object's axis it works along: a bend's is not the one it is named by."""
        return self.TURNS[self.kind, self.axis][1]

    def told(self, low: Any, high: Any) -> Dict[str, Any]:
        """The settings of the ``nonLinear`` that moves a mesh alike that reaches from *low*
        to *high* along the axis, angles in radians; each one number, or one a frame."""
        low, high, factor = np.asarray(low, "f8"), np.asarray(high, "f8"), np.asarray(self.factor, "f8")
        first, last = (low + (high - low) * limit for limit in self.limits)
        by = factor / np.where(last > first, last - first, 1.0)
        out = {"lowBound": first, "highBound": last}
        if self.kind == "bend":
            return {"curvature": by, **out}
        if self.kind == "twist":  # its angle is counted the other way about the axis
            return {"startAngle": -by * first, "endAngle": -by * last, **out}
        ends = {f"{end}Flare{side}": 1.0 + by * at for end, at in (("start", first), ("end", last)) for side in "XZ"}
        return {**ends, **out}

    @classmethod
    def axis_of(cls, kind: str, place: Sequence[float], center: Sequence[float] = (0.0, 0.0, 0.0)) -> Optional[Tuple[str, str]]:
        """``(method, axis)`` of the deform a handle of *kind* that stands at *place* (its own
        matrix) under an object may be; ``None`` where it is turned, moved or sized otherwise.
        *center*: where the object's own point stands in its space."""
        for (own, axis), (turned, _along) in cls.TURNS.items():
            stands = MaMatrix.product(MaMatrix.rotation(np.radians(turned)), MaMatrix.translation(center))
            if own == kind and max(abs(a - b) for a, b in zip(stands, place)) <= cls.NEAR * max(1.0, *map(abs, center)):
                return next(method for method, of in cls.KINDS.items() if of == kind), axis
        return None

    @classmethod
    def read(cls, method: str, axis: str, settings: Mapping[str, Any], low: Any, high: Any) -> Optional["AxisDeform"]:
        """The deform a ``nonLinear`` along *axis* is, by its *settings* (one number each, or
        one a frame) and how far from *low* to *high* the mesh reaches along it; ``None``
        where none moves the mesh alike: a twist of some angle at the object's own point, a
        flare of a bulge, bounds past the mesh or that move against it."""
        held = {name: np.asarray(value, "f8") for name, value in settings.items()}
        low, high = np.asarray(low, "f8"), np.asarray(high, "f8")
        first, last = held["lowBound"], held["highBound"]
        if not ((high - low > cls.NEAR).all() and (last - first > cls.NEAR).all()):
            return None
        limits = []
        for bound in (first, last):
            part = (bound - low) / (high - low)
            if np.ptp(part) > 2 * cls.NEAR or part.min() < -cls.NEAR or part.max() > 1.0 + cls.NEAR:
                return None
            limits.append(float(np.clip(np.round(part.mean(), 7), 0.0, 1.0)))
        kind = cls.KINDS[method]
        if kind == "bend":
            return cls(method, axis, held["curvature"] * (last - first), tuple(limits))
        if kind == "twist":
            start, end = -held["startAngle"], -held["endAngle"]
        else:
            start, end = held["startFlareX"] - 1.0, held["endFlareX"] - 1.0
            apart = (np.abs(held[f"{part}FlareX"] - held[f"{part}FlareZ"]).max() for part in ("start", "end"))
            if max(*apart, np.abs(held["curve"]).max()) > cls.NEAR:
                return None
        off = np.abs(start * last - end * first) / (last - first)  # what it gives at the object's own point
        if (off > cls.NEAR * np.maximum(1.0, np.maximum(np.abs(start), np.abs(end)))).any():
            return None
        return cls(method, axis, end - start, tuple(limits))

    @staticmethod
    def played(kind: str, low: float, high: float) -> Tuple[str, float, float]:
        """``(a setting, by, more)``: the factor is that setting times *by* and *more*, at
        every frame, in a ``nonLinear`` of the bounds *low* and *high* that is such a deform."""
        if kind == "bend":
            return "curvature", high - low, 0.0
        end = abs(high) >= abs(low)
        by = (high - low) / (high if end else low)
        if kind == "twist":
            return ("endAngle" if end else "startAngle"), -by, 0.0
        return ("endFlareX" if end else "startFlareX"), by, -by

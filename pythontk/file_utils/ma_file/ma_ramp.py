# !/usr/bin/python
# coding=utf-8
"""Maya's ramps with no Maya: the texture a spline IK's handle reads for its twist, and the
one a ``remapValue`` takes a number through."""

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_text import MaNode
from pythontk.math_utils.key_curve import CurveKey, KeyCurve


class MaRamp:
    """How light a ramp is along its V, from 0 to 1.

    Measured in Maya 2025, on a spline handle whose *Twist Type* is Ramp: the solver reads the
    texture's colors itself, so their gain and offset play no part, and turns each joint by
    their luminance.
    """

    #: What red, green and blue each add to it.
    LUMINANCE = (0.3, 0.59, 0.11)

    @staticmethod
    def _bump(share: float, rises: bool) -> float:
        return math.sin(share * math.pi / 2.0) if rises else 1.0 - math.cos(share * math.pi / 2.0)

    #: How far from one color to the next each *Interpolation* is at a share of the way there,
    #: which some go by whether the next is the lighter.
    EASES: Dict[int, Callable[[float, bool], float]] = {
        0: lambda share, rises: 0.0,
        1: lambda share, rises: share,
        2: lambda share, rises: share * share,
        3: lambda share, rises: 1.0 - (1.0 - share) ** 2,
        4: lambda share, rises: (1.0 - math.cos(share * math.pi)) / 2.0,
        5: lambda share, rises: MaRamp._bump(share, rises),
        6: lambda share, rises: MaRamp._bump(share, not rises),
    }
    #: What says it runs along V and nothing disturbs it, each at none.
    PLAIN = ("type", "uWave", "vWave", "noise", "hueNoise", "satNoise", "valNoise")

    def __init__(self, stops: Sequence[Tuple[float, float]], ease: int = 1, inverted: bool = False) -> None:
        """
        Parameters:
            stops: ``(place, luminance)`` of each color.
            ease: Its *Interpolation*, a key of :attr:`EASES`.
            inverted: Whether it gives what is left to one.
        """
        self.stops, self.ease, self.inverted = sorted(stops), self.EASES[ease], inverted

    @classmethod
    def of(cls, values, node: MaNode) -> Optional["MaRamp"]:
        """The ramp *node* as *values* (a ``MaEval``) has it; None for another texture, and for
        one that something sets, runs another way, is disturbed, or is placed otherwise
        than whole."""
        if node.type != "ramp" or any(values.number(node, name) for name in cls.PLAIN):
            return None
        nodes = values.scene.nodes
        for plug, (uid, _out) in node.sources.items():
            if not plug.startswith(("uv", "uCoord", "vCoord")) or nodes[uid].type != "place2dTexture" or nodes[uid].values or nodes[uid].sources:
                return None
        stops = []
        for index in values.indices(node, "colorEntryList"):
            color = values.three(node, f"colorEntryList[{index}].color")
            stops.append((values.number(node, f"colorEntryList[{index}].position"), MaMatrix.dot(color, cls.LUMINANCE)))
        ease = int(values.number(node, "interpolation", 1.0))
        return cls(stops, ease, bool(values.number(node, "invert"))) if stops and ease in cls.EASES else None

    def at(self, place: float) -> float:
        """How light it is at *place*."""
        before = [stop for stop in self.stops if stop[0] <= place]
        after = [stop for stop in self.stops if stop[0] > place]
        if not before or not after:
            light = (before[-1] if before else after[0])[1]
        else:
            (start, low), (end, high) = before[-1], after[0]
            light = low + (high - low) * self.ease((place - start) / (end - start), high > low)
        return 1.0 - light if self.inverted else light

    def turns(self, count: int) -> List[float]:
        """What share of its handle's *Twist Ramp Multiplier* each of a chain's *count* turned
        joints takes: the first none, the last the ramp's end."""
        return [0.0, *(self.at(at / (count - 1)) for at in range(1, count))][:count]


class MaStops:
    """The ramp a ``remapValue`` takes its input's share of a range through.

    Measured in Maya 2025: past its ends it holds them; a stop of no interpolation holds up to
    the next one's place, that one included; a spline's slope at a stop is that between the two
    beside it, at an end half that of its span; of two stops at one place the first counts.

    Parameters:
        stops: ``(place, value, how it goes on to the next)`` of each.

    Example:
        >>> MaStops([(0.0, 1.0, MaStops.LINEAR), (1.0, 3.0, MaStops.LINEAR)]).at(0.25)
        1.5
    """

    NONE, LINEAR, SMOOTH, SPLINE = range(4)
    #: ``{what the node gives: its ramp's array, and the part of a stop that is its value}``.
    GIVES = {"outValue": ("value", "FloatValue"), **{f"outColor{part}": ("color", f"Color{part}") for part in "RGB"}}
    NEAR = 1e-5  #: how near a handle is one a spline has, of its curve's reach

    def __init__(self, stops: Sequence[Tuple[float, float, float]]) -> None:
        held: Dict[float, Tuple[float, int]] = {}
        for place, value, how in stops:
            held.setdefault(float(place), (float(value), int(how)))
        self.stops = [(place, *held[place]) for place in sorted(held)]
        if len(self.stops) > 1:  # the last goes on to none, whatever it says
            self.stops[-1] = (*self.stops[-1][:2], self.stops[-2][2])

    @classmethod
    def of(cls, held: Any, node: MaNode, array: str = "value", part: str = "FloatValue") -> "MaStops":
        """That of *node* as *held* (a ``MaEval``, or a scene read by one) has it: its *array*'s,
        its values each stop's *part*."""
        names = [f"{array}[{{}}].{array}_{name}" for name in ("Position", part, "Interp")]
        return cls([tuple(float(held.get(node, name.format(at)) or 0.0) for name in names) for at in held.indices(node, array)])

    def said(self, plug: str) -> str:
        """The statement that sets the array *plug*, by its short name, to these stops."""
        words = " ".join(f"{part:.9g}" for stop in self.stops for part in stop)
        return f'setAttr -s {len(self.stops)} ".{plug}[0:{len(self.stops) - 1}]"  {words}'

    def _slope(self, at: int) -> float:
        low, high = max(at - 1, 0), min(at + 1, len(self.stops) - 1)
        if low == high:
            return 0.0
        (x0, y0, _how), (x1, y1, _next) = self.stops[low], self.stops[high]
        return (y1 - y0) / (x1 - x0) * (1.0 if high - low == 2 else 0.5)

    def at(self, place: float) -> float:
        """Its value at *place*; none where it has no stop."""
        if not self.stops:
            return 0.0
        if place <= self.stops[0][0]:
            return self.stops[0][1]
        for at, ((x0, y0, how), (x1, y1, _next)) in enumerate(zip(self.stops, self.stops[1:])):
            if place <= x1:
                u, span = (place - x0) / (x1 - x0), x1 - x0
                if how == self.SPLINE:
                    a, b = self._slope(at) * span, self._slope(at + 1) * span
                    return y0 + u * (a + u * (3.0 * (y1 - y0) - 2.0 * a - b + u * (a + b - 2.0 * (y1 - y0))))
                return y0 + (y1 - y0) * (0.0 if how == self.NONE else (1.0 - math.cos(math.pi * u)) / 2.0 if how == self.SMOOTH else u)
        return self.stops[-1][1]

    def curve(self) -> Optional[KeyCurve]:
        """It as keys, exactly; ``None`` where a span is none a cubic draws (one of a cosine), or
        holds the stop it comes to."""
        if not self.stops or any(how in (self.NONE, self.SMOOTH) for _place, _value, how in self.stops[:-1]):
            return None
        keys = [CurveKey(place, value) for place, value, _how in self.stops]
        for at, ((x0, y0, how), (x1, y1, _next)) in enumerate(zip(self.stops, self.stops[1:])):
            third, straight = (x1 - x0) / 3.0, (y1 - y0) / (x1 - x0)
            slopes = (self._slope(at), self._slope(at + 1)) if how == self.SPLINE else (straight, straight)
            keys[at].out_handle, keys[at + 1].in_handle = (third, slopes[0] * third), (-third, -slopes[1] * third)
            keys[at].interpolation = "bezier" if how == self.SPLINE else "linear"
        for key in keys:
            slopes = [y / x if x else 0.0 for x, y in (key.in_handle, key.out_handle)]
            key.broken = abs(slopes[0] - slopes[1]) > 1e-9
        return KeyCurve(keys, weighted=False)

    @classmethod
    def drawn(cls, curve: KeyCurve) -> Optional["MaStops"]:
        """The ramp that *curve*, over a share from 0 to 1, is; ``None`` where none is."""
        keys = curve.keys
        if not keys or keys[0].time < 0.0 or keys[-1].time > 1.0 or {curve.pre_infinity, curve.post_infinity} != {"constant"}:
            return None
        kinds = {"linear": cls.LINEAR, "bezier": cls.SPLINE}
        if any(key.interpolation not in kinds for key in keys[:-1]):
            return None
        made = cls([(key.time, key.value, kinds.get(key.interpolation, cls.LINEAR)) for key in keys])
        like, reach = made.curve(), max(1.0, *(abs(key.value) for key in keys))
        for at, (one, other) in enumerate(zip(keys, like.keys)):
            sides = [(one.out_handle, other.out_handle)] if at < len(keys) - 1 and one.interpolation == "bezier" else []
            sides += [(one.in_handle, other.in_handle)] if at and keys[at - 1].interpolation == "bezier" else []
            if any(math.dist(a, b) > cls.NEAR * reach for a, b in sides):
                return None
        return made

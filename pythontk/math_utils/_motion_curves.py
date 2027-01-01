# !/usr/bin/python
# coding=utf-8
"""What the channels of one object played and play now, held to each other: the curves' half of a
:class:`~pythontk.math_utils.motion_check.MotionCheck`."""

import math
from typing import Dict, List, Mapping, Optional, Tuple, Union

from pythontk.math_utils.key_curve import CurveKey, KeyCurve
from pythontk.math_utils.key_curve_gap import CurveGap
from pythontk.math_utils.motion_report import (
    MotionCurve,
    MotionKeys,
    MotionLimits,
    MotionStray,
    MotionValue,
)

#: By name, what each channel plays: a curve, or the number one without keys holds (NaN: what drives it is no key).
Channels = Mapping[str, Union[KeyCurve, float]]


class MotionCurves:
    """The channels of the object *name*: *had*, and *has* now.

    Parameters:
        name: What a report calls the object.
        had, has: Its channels on each side.
        frames: Those the objects were read at.
        rounding: What a number of either may be off by, as a share of it.
    """

    def __init__(self, name: str, had: Channels, has: Channels, frames: List[float], rounding: float = 0.0):
        self.name, self.had, self.has, self.frames, self.rounding = name, had, has, frames, rounding

    def _keyed_names(self) -> List[str]:
        """The channels that play a curve on either side."""
        return list(dict.fromkeys(n for side in (self.had, self.has) for n, own in side.items() if isinstance(own, KeyCurve)))

    @staticmethod
    def _unknown(held: Union[KeyCurve, float, None]) -> bool:
        return held is None or not isinstance(held, KeyCurve) and math.isnan(held)

    def gone(self, limits: MotionLimits) -> List[str]:
        """The channels that played a curve, are held to a limit and are there no more."""
        return [
            name
            for name, had in self.had.items()
            if isinstance(had, KeyCurve) and self._unknown(self.has.get(name)) and limits.of("curve", name) is not None
        ]

    def _sides(self, name: str) -> Optional[Tuple[KeyCurve, KeyCurve, str]]:
        """A channel's two curves, and what to say of them where one side has a number alone; ``None`` where
        either side is not known. One that the original does not name, and has keys now, is taken to have
        held what it plays at the first frame; not a part of a channel (``tx (sway)``) that played a curve
        alone, which :meth:`gone` tells."""
        had, has = self.had.get(name), self.has.get(name)
        whole = self.had.get(name.partition(" (")[0])
        if name not in self.had and isinstance(has, KeyCurve) and not isinstance(whole, KeyCurve):
            had = has.evaluate(self.frames[0])
        if self._unknown(had) or self._unknown(has):
            return None
        curves = [held if isinstance(held, KeyCurve) else None for held in (had, has)]
        said = ""
        if curves[0] is None:
            now_said = f"it holds {has:.6g}" if curves[1] is None else "it has keys"
            said = f"{now_said}, where it held {had:.6g}"
        elif curves[1] is None:
            said = f"it has no keys and holds {has:.6g}"
        # A number is one key, where the other side has its first.
        at = next((curve.keys[0].time for curve in curves if curve), self.frames[0])
        was, now = (KeyCurve([CurveKey(at, float(held))]) if curve is None else curve for held, curve in zip((had, has), curves))
        return was, now, said

    def _gap(self, sides: Tuple[KeyCurve, KeyCurve, str], *window: float, limit: float = 0.0) -> CurveGap:
        was, now, said = sides
        gap = now.gap_from(was, *window, limit=limit)
        return gap._replace(cause=said) if said and gap.cause else gap

    def played(self, limits: MotionLimits) -> List[MotionCurve]:
        """Every channel keyed on either side that plays otherwise at any time."""
        out = []
        for name in self._keyed_names():
            limit = limits.of("curve", name)
            sides = self._sides(name) if limit is not None else None
            if sides is None:
                continue
            gap = self._gap(sides, limit=limit if math.isfinite(limit) else 0.0)
            if gap.distance > self.rounding * abs(gap.was):
                out.append(MotionCurve(self.name, name, gap))
        return out

    def keyed(self, limits: MotionLimits) -> List[MotionKeys]:
        """What was authored: every channel keyed on either side, one keyed on one side alone too."""
        if limits.keys is None:
            return []
        out = []
        for name in self._keyed_names():
            was, now = (c if isinstance(c, KeyCurve) else KeyCurve() for c in (self.had.get(name), self.has.get(name)))
            changes = now.changes_from(was, limits.keys, self.rounding)
            if changes:
                out.append(MotionKeys(self.name, name, changes))
        return out

    def explained(
        self, row: Union[MotionStray, MotionValue], first: Optional[float] = None
    ) -> Union[MotionStray, MotionValue]:
        """*row* with the channel that is farthest off at its frame, and the key at fault. *first*: the frame
        what a channel is off by at is allowed."""
        own = isinstance(row, MotionValue)
        off: Dict[str, Tuple[float, Tuple[KeyCurve, KeyCurve, str]]] = {}
        for name in [row.value] if own else dict.fromkeys([*self.had, *self.has]):
            sides = self._sides(name)
            if sides is None:
                continue
            was, now, _said = sides
            level = was.evaluate(row.frame)
            apart = now.evaluate(row.frame) - level
            if first is not None:
                apart -= now.evaluate(first) - was.evaluate(first)
            if abs(apart) > self.rounding * abs(level) + 1e-9:
                off[name] = abs(apart), sides
        if not off:
            return row
        name = max(off, key=lambda n: off[n][0])
        gap = self._gap(off[name][1], min(self.frames), max(self.frames))
        said = f" {'Its curve' if own else f'Its {name}'} is {gap}."
        others = len(off) - 1
        if others:
            said += f" {others} more of its channels {'is' if others == 1 else 'are'} off."
        return row._replace(why=said) if own else row._replace(channel=name, why=said)

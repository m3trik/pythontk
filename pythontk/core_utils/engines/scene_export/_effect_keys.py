# !/usr/bin/python
# coding=utf-8
"""How one curve of the ``render_effects`` record reads: the arithmetic every
format's writer states it by, below all of them.

A curve is ``[(seconds, value, interpolation), ...]`` from its take's start,
the interpolation the segment after the key (``"step"``, else a straight
line), two keys at one time a jump. It holds its first key's value before it
and its last's after.
"""

from typing import Any, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.engines.scene_export.scene_records import RecordSpec

#: A curve as the record (or a host) states it.
Curve = Sequence[Sequence[Any]]
#: A key, read: ``(seconds, value, interpolation)``.
Key = Tuple[float, float, str]
#: When something is on: ``[(seconds, 0 or 1), ...]``, each from its instant.
Runs = List[Tuple[float, int]]


class EffectKeys:
    """One curve's target, its value, its extent and when it is on."""

    @staticmethod
    def target(entry: Mapping[str, Any], field: str = "target") -> str:
        """What *entry*'s *field* names, in one word a reader keys its curves by: the id
        its node carries, where the node stands for an entry of a scene (a panel's
        preview), else its name (a material)."""
        stands = entry.get(field + RecordSpec.PATH) or ()
        return str(entry.get(field + RecordSpec.ID) or next(iter(stands), None) or entry.get(field) or "")

    @staticmethod
    def read(curve: Optional[Curve]) -> List[Key]:
        """*curve* as keys, time-ordered (ties keep their order: the later key
        is the state from that instant)."""
        keys = []
        for key in curve or ():
            try:
                time, value = float(key[0]), float(key[1])
            except (TypeError, ValueError, IndexError):
                continue
            keys.append((time, value, str(key[2]) if len(key) > 2 else "linear"))
        return sorted(keys, key=lambda k: k[0])

    @staticmethod
    def increasing(samples: Sequence[Tuple[float, Any]]) -> List[Tuple[float, Any]]:
        """*samples* on strictly increasing times, the LAST value at a repeated
        time winning."""
        merged: List[Tuple[float, Any]] = []
        for time, value in samples:
            if merged and merged[-1][0] >= time:
                merged[-1] = (merged[-1][0], value)
            else:
                merged.append((time, value))
        return merged

    @staticmethod
    def at(keys: Sequence[Key], time: float) -> Tuple[float, str]:
        """``(value, interpolation)`` the time-ordered *keys* hold at *time*:
        the last key at or before it (ties: the later), its segment's
        interpolation carried; a step's value held, else interpolated toward
        the next key; the first key's value before it, the last's after."""
        prev = None
        for key in keys:
            if key[0] <= time:
                prev = key
                continue
            if prev is None:
                return key[1], "linear"
            if prev[2] == "step":
                return prev[1], prev[2]
            span = key[0] - prev[0]
            return prev[1] + (key[1] - prev[1]) * (time - prev[0]) / span, prev[2]
        return prev[1], prev[2]

    @staticmethod
    def jumps(keys: Sequence[Key]) -> List[Tuple[float, float]]:
        """Where the time-ordered *keys* jump, as ``(seconds, the value up to
        it)``: at the end of each stepped segment, and at each time two keys
        share."""
        out = []
        for key, following in zip(keys, keys[1:]):
            if (key[2] == "step" or following[0] == key[0]) and following[1] != key[1] and following[0] > keys[0][0]:
                out.append((following[0], key[1]))
        return out

    @classmethod
    def cut(cls, keys: Sequence[Key], end: Optional[float] = None) -> List[Key]:
        """*keys* (seconds, from the window's start) cut to ``[0, end]``.

        A key before 0 gives way to one at 0 holding the curve's value there
        (a file has no time before its take's start). With an *end* -- a take
        of a shot, which spans its shot -- both ends are pinned at the value
        the curve holds there, so the curve covers the take whatever it keys
        inside it; with none the curve keeps its own extent after 0, as an
        animated write's one take carries it."""
        keys = sorted(keys, key=lambda k: k[0])
        if not keys:
            return []
        out = [k for k in keys if k[0] >= 0.0 and (end is None or k[0] <= end)]
        pin = end is not None or keys[0][0] < 0.0
        if pin and not (out and out[0][0] == 0.0):
            out.insert(0, (0.0, *cls.at(keys, 0.0)))
        if end is not None and out[-1][0] < end:
            out.append((float(end), cls.at(keys, end)[0], "linear"))
        return out

    # --------------------------------------------------------- when it is on
    @classmethod
    def collapsed(cls, runs: Sequence[Tuple[float, int]]) -> Runs:
        """*runs* on strictly increasing times, then with each run that changes
        nothing dropped."""
        out: Runs = []
        for time, value in cls.increasing(runs):
            if not out or out[-1][1] != value:
                out.append((time, value))
        return out

    @classmethod
    def above_zero(cls, curve: Optional[Curve], start: float = 0.0) -> Runs:
        """Where *curve* is above 0, from *start* (the take's t=0) on.

        A ramping segment is above 0 wherever either end is -- it leaves 0 the
        instant it starts rising and reaches it only at its end -- and a
        stepped one where its own key is."""
        keys = cls.read(curve)
        if not keys:
            return []
        runs: Runs = [(start, 1 if keys[0][1] > 0.0 else 0)]
        for index, (time, value, interpolation) in enumerate(keys):
            on = value > 0.0
            if index + 1 < len(keys) and interpolation != "step":
                on = on or keys[index + 1][1] > 0.0
            runs.append((time, 1 if on else 0))
        return cls.collapsed(runs)

    @classmethod
    def switched(cls, curve: Optional[Curve], start: float = 0.0) -> Runs:
        """A switch (``visibility``) from *start* on: on at 0.5 and above, each
        key the state from its instant, whatever its interpolation (a host
        that bakes a step writes a one-frame ramp)."""
        keys = cls.read(curve)
        if not keys:
            return []
        runs: Runs = [(start, 1 if keys[0][1] >= 0.5 else 0)]
        runs.extend((time, 1 if value >= 0.5 else 0) for time, value, _i in keys)
        return cls.collapsed(runs)

    @classmethod
    def both(cls, *runs: Sequence[Tuple[float, int]]) -> Runs:
        """On where every one of *runs* is (each held at its ends); one with
        no run is not asked."""
        present = [r for r in runs if r]

        def on(run: Sequence[Tuple[float, int]], time: float) -> int:
            value = run[0][1]
            for at, state in run:
                if at > time:
                    break
                value = state
            return value

        times = sorted({t for r in present for t, _v in r})
        return cls.collapsed([(time, 1 if all(on(r, time) for r in present) else 0) for time in times])

    @classmethod
    def presence(cls, visibility: Optional[Curve], opacity: Optional[Curve]) -> Runs:
        """When an object is shown in a take, from its t=0: while its
        *visibility* is on and its *opacity* above 0. The one rule each
        format's writer states presence by; ``[]`` when the take keys
        neither."""
        return cls.both(cls.switched(visibility), cls.above_zero(opacity))

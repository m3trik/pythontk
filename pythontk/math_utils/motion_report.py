# !/usr/bin/python
# coding=utf-8
"""What a :class:`~pythontk.math_utils.motion_check.MotionCheck` may find, the limits it is held to,
and how it is told."""

from collections import Counter
from typing import Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

from pythontk.core_utils.hierarchy_utils.hierarchy_path import HierarchyPath
from pythontk.core_utils.operation_catalog.outcome import Issue
from pythontk.math_utils.key_curve_changes import KeyChange
from pythontk.math_utils.key_curve_gap import CurveGap

Point = Tuple[float, float, float]
#: One limit for every name, or a limit by name, where a name left out keeps the field's default.
Limit = Union[None, float, Mapping[str, Optional[float]]]


class MotionLimits(NamedTuple):
    """The most of each fault an animation may have and still be the one it was.

    ``None`` leaves a fault unread; ``math.inf`` reads it and lets any amount pass. These defaults read the
    frames given and no others: a change between or outside them is asked for by *curve*.
    """

    #: The farthest any point of an object may be from where it was, in centimeters, at the frames read.
    stray: Optional[float] = 0.01
    #: How far a value beside its place may be off (visibility, whatever else was read), in its own unit.
    value: Limit = 1e-3
    #: How far what a channel's curve plays may be off at any time, in the channel's own unit: between
    #: the frames and outside them too, past its ends for as long as its keys last. Unread by default: a
    #: bake keys the frames alone.
    curve: Limit = None
    #: How far a key, or the end of its tangent, may be from where it was authored: in frames along, in
    #: the channel's own unit up. Keys lost or added, tangent types, interpolation and infinity are held
    #: too. Unread by default: 1e-4 is as good as untouched.
    keys: Optional[float] = None
    #: Objects the changed side has no more, and values and curves of one that it has none of.
    missing: Optional[float] = 0
    #: Objects only the changed side has.
    added: Optional[float] = None
    #: How far out along each of its axes an object is held too, in centimeters, so that the turn of a
    #: small object, or a joint, counts as a large one's does. 0: its own box, or its origin, alone.
    reach: float = 100.0

    def of(self, kind: str, name: str) -> Optional[float]:
        """The limit *name* is held to: *kind* is ``value`` or ``curve``."""
        given = getattr(self, kind)
        return given.get(name, self._field_defaults[kind]) if isinstance(given, Mapping) else given


class MotionStray(NamedTuple):
    """How far one object is from where it was, at the farthest."""

    name: str
    #: In centimeters, at which frame, and where in the world that point stood.
    distance: float
    frame: float
    at: Point
    #: The first frame past the limit, and how many are.
    first: Optional[float]
    frames: int
    #: What the object did there: its origin's move in centimeters; its turn in degrees, ``None`` where
    #: it is flat or mirrored; its scale, in percent; its shear, in degrees.
    moved: float
    turned: Optional[float]
    scaled: float
    sheared: float
    mirrored: bool
    #: Whether the point is of its own box, or one out along its axes.
    own: bool
    #: The object above it whose drift is all it has: in that one's space it stands within the limit.
    follows: str = ""
    #: The channel whose curve takes it there, and how, where both sides' curves were read.
    channel: str = ""
    why: str = ""


class MotionValue(NamedTuple):
    """How far one value read beside an object's place is off, at the farthest."""

    name: str
    value: str
    was: float
    now: float
    frame: float
    first: Optional[float]
    frames: int
    why: str = ""


class MotionCurve(NamedTuple):
    """How far what one channel's curve plays is off, at any time."""

    name: str
    channel: str
    gap: CurveGap


class MotionKeys(NamedTuple):
    """What one channel's keys no longer say as they did."""

    name: str
    channel: str
    changes: List[KeyChange]


class MotionReport(NamedTuple):
    """What :meth:`MotionCheck.compare` read. ``str()`` of it is a few lines to print."""

    frames: List[float]
    limits: MotionLimits
    #: Every object, the farthest first.
    strays: List[MotionStray]
    values: List[MotionValue]
    #: Every channel that plays otherwise, the farthest first; every one whose keys changed.
    curves: List[MotionCurve]
    keys: List[MotionKeys]
    missing: List[str]
    added: List[str]
    #: Objects with a place that is no finite number, and the first frame of it: they fail any limits.
    broken: List[Tuple[str, float]]
    #: How many objects were held to the original's: with none, an ``ok`` says nothing.
    judged: int

    @property
    def stray(self) -> float:
        """The farthest any object is from where it was, in centimeters."""
        return self.strays[0].distance if self.strays else 0.0

    @property
    def ok(self) -> bool:
        """Whether nothing passes its limit."""
        return not self.issues

    @property
    def issues(self) -> List[Issue]:
        """Each fault past its limit, one to a cause, its code one of ``motion.broken``,
        ``motion.strayed``, ``motion.value``, ``motion.curve``, ``motion.keys``, ``motion.missing``,
        ``motion.added``. What only follows an object above it is counted there."""
        short = HierarchyPath.shortest(
            [row.name for rows in (self.strays, self.values, self.curves, self.keys) for row in rows]
            + [*self.missing, *self.added, *(name for name, _frame in self.broken)]
        )
        limits, found = self.limits, []

        def add(code: str, where: str, message: str) -> None:
            found.append(Issue(code=f"motion.{code}", message=message, location=where))

        for name, frame in self.broken:
            add("broken", short[name], f"It stands at no finite number at frame {frame:g}.")
        led = Counter(s.follows for s in self.strays if s.follows)
        told = set()
        for s in self.strays:
            if limits.stray is None or s.distance <= limits.stray or s.follows:
                continue
            told.add((s.name, s.channel))
            add("strayed", short[s.name], self._strayed(s) + self._under(led[s.name]))
        alike: Dict[tuple, Dict[str, MotionValue]] = {}
        for v in self.values:
            if v.frames:
                alike.setdefault((v.value, v.first, v.frames, f"{v.was:.6g}", f"{v.now:.6g}"), {})[v.name] = v
        for rows in alike.values():
            for name, count in self._topmost(rows).items():
                v = rows[name]
                told.update((row.name, row.value) for row in rows.values() if row.why)
                said = f"{v.now:.4g} at frame {v.frame:g}, where it was {v.was:.4g}. {self._often(v)}{v.why}"
                add("value", f"{short[name]}.{v.value}", said + self._under(count))
        for c in self.curves:
            limit = limits.of("curve", c.channel)
            # A fault told above that this curve makes has said so, but for what it does at other times.
            known = (c.name, c.channel) in told and self.frames[0] <= c.gap.time <= self.frames[-1]
            if limit is not None and c.gap.distance > limit and not known:
                add("curve", f"{short[c.name]}.{c.channel}", f"{c.gap}; the limit is {limit:g}.")
        for name, rows in self._by_name(self.keys).items():
            more = sum(len(row.changes) for row in rows) - 1
            said = f"{rows[0].channel}: {rows[0].changes[0]}"
            tail = f", and {more} more in {len(rows)} of its channels" if more else ""
            add("keys", short[name], f"{said}{tail}.")
        for code, names, limit, said in (
            ("missing", self.missing, limits.missing, "The changed side does not have it."),
            ("added", self.added, limits.added, "It was not there before."),
        ):
            if limit is not None and len(names) > limit:
                for name, count in self._topmost(names).items():
                    add(code, short[name], said + self._under(count))
        return found

    def _strayed(self, s: MotionStray) -> str:
        least = min(self.limits.stray, 0.01) / 10
        how = [f"moved {s.moved:.3g} cm"] if s.moved > least else []
        if s.mirrored:
            how.append("turned inside out")
        elif s.turned is None:
            how.append("flat on one side")
        elif s.turned > 1e-3:
            how.append(f"turned {s.turned:.3g} degrees")
        if s.scaled > 1e-3:
            how.append(f"scaled {s.scaled:.3g}%")
        if s.sheared > 1e-3:
            how.append(f"sheared {s.sheared:.3g} degrees")
        out = "" if s.own else f", {self.limits.reach:g} cm out from it,"
        how_said = f" ({', '.join(how)})" if how else ""
        return (
            f"{s.distance:.3g} cm off{out} at frame {s.frame:g}{how_said}; the limit is {self.limits.stray:g} cm. "
            f"{self._often(s)}{s.why}"
        )

    def _often(self, row: Union[MotionStray, MotionValue]) -> str:
        return f"In {row.frames} of {len(self.frames)} frames, from {row.first:g}."

    @staticmethod
    def _under(count: int) -> str:
        return f" {count} under it follow{'s' if count == 1 else ''}." if count else ""

    @staticmethod
    def _by_name(rows: Sequence[MotionKeys]) -> Dict[str, List[MotionKeys]]:
        out: Dict[str, List[MotionKeys]] = {}
        for row in rows:
            out.setdefault(row.name, []).append(row)
        return out

    @staticmethod
    def _topmost(names: Iterable[str]) -> Dict[str, int]:
        """Those of *names* no other stands over, each with how many it stands over."""
        tops: Dict[str, int] = {}
        for name in sorted(names, key=lambda n: n.count("|")):
            parts = name.split("|")
            over = next((up for up in ("|".join(parts[:n]) for n in range(1, len(parts))) if up in tops), name)
            tops[over] = tops.get(over, -1) + 1
        return tops

    def __str__(self) -> str:
        issues, most = self.issues, 10
        over = f"{len(self.frames)} frames ({self.frames[0]:g} to {self.frames[-1]:g})"
        verdict = f"{len(issues)} fault{'s' if len(issues) > 1 else ''}" if issues else "ok"
        held = f"{self.judged} object{'s' if self.judged > 1 else ''}" if self.judged else "nothing to compare"
        worst = f", worst {self.stray:.3g} cm" if self.strays else ""
        lines = [f"motion: {held}{worst}, over {over}: {verdict}"]
        lines += [f"  {i.code:15} {i.location}: {i.message}" for i in issues[:most]]
        return "\n".join(lines + [f"  and {len(issues) - most} more"] * (len(issues) > most))

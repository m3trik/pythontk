# !/usr/bin/python
# coding=utf-8
"""``MotionCheck``: whether objects still move as they did.

A tool that bakes, retimes, flattens, reparents, reduces keys or sends an animation through a file asks
the same question of its result, and this is the one place it is answered:

- **Strayed**: the farthest any point of an object's box is from where it was, in centimeters, at any of
  the frames read, and where, when and how (moved, turned, scaled, sheared). Points one meter out along
  its axes count too, or the turn of a joint would not show. A number of a matrix mixes all of these, so
  one limit on it means as many things.
- **Values**: whatever else was read a frame at a time: visibility, a light's intensity, a weight.
- **Curves**: the farthest what a channel's keys play is off at *any* time, between the frames too, and
  which key or tangent is at fault. **Keys**: what was authored: keys, tangents, types, infinity.
- **Missing**, and **added**, objects.

The first three and the last are read at the frames given and at no others; the curves alone tell of other
times. Each is held to a limit of the caller's (:class:`MotionLimits`), and what passes one is an
:class:`~pythontk.core_utils.operation_catalog.outcome.Issue`, one to a cause: what only follows an
object above it is counted there. Plain values in and out, from any application or file. A new thing to
compare is one more row of a track's ``values``, not a change here.

What it does not say: what happens between the frames read, but for what a curve plays. A lone key at
frame 12.5 shows in no whole frame, so read more of them (``frames``) where that matters: of a drift that
is one smooth curve within a frame, four readings a frame show 77% of the peak or more, two promise
nothing. Nor whether a mesh deforms alike (its points), or which of two still objects was swapped.

Weighed, and kept beside it: ``ShapeCheck`` holds two surfaces to each other at one moment, whatever their
points are; ``RigVerify`` a rig to the numbers of the application it came from, its units, axes and free
chains, and names no object; ``GlbKeyReduction.deviation`` the channels of one file to its own keys, each to
a tolerance of its kind.
"""

from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.core_utils.hierarchy_utils.hierarchy_matching import HierarchyMatching
from pythontk.math_utils._motion_curves import MotionCurves
from pythontk.math_utils._motion_places import MotionPlaces
from pythontk.math_utils.key_curve import ROUNDING, KeyCurve
from pythontk.math_utils.motion_report import MotionLimits, MotionReport, MotionStray, MotionValue


class MotionTrack(NamedTuple):
    """One object as it was read, a row to each frame."""

    #: Its path, ``|`` between its parts: what a report calls it, and what pairs it where no id does.
    name: str
    #: Where its own space stands in the world: ``(frames, 4, 4)``, for column vectors, in centimeters.
    matrices: Any
    #: Points of its own space it is held at (its box's corners); ``None`` for one with no surface.
    points: Any = None
    #: Whatever else it plays, by name: a number a frame, or as many numbers each frame; ``None`` at one
    #: where there was nothing to read.
    values: Mapping[str, Any] = {}
    #: What names it through a rename or a new parent, the same on both sides; empty for none.
    id: str = ""
    #: What its channels play, by name: each one's curve, or the number a channel without one holds, for
    #: every channel that could be keyed; NaN for one that something else than keys drives, a layer or a
    #: blend of several curves too, each of which is a row of its own: ``channel (which)``. One left out
    #: and keyed since is taken to have held what it plays at the first frame. ``None``: not read.
    curves: Optional[Mapping[str, Union[KeyCurve, float]]] = None
    #: What each of these numbers may be off by, as a share of it, because of how whoever gave them holds
    #: them: ``MotionCheck.SINGLE`` for 32 bits, nothing for 64. Drift no larger is none.
    rounding: float = 0.0


class MotionCheck(HelpMixin):
    """An animation, read once, to hold any number of changed ones to (:meth:`compare`).

    Parameters:
        frames: The frames it was read at, in order.
        tracks: Its objects.
        asked: How they were read, for whoever reads the changed side alike. Nothing here reads it.

    Raises:
        ValueError: No frame, or a track with another number of rows.

    Example:
        >>> still = np.tile(np.eye(4), (3, 1, 1))
        >>> check = MotionCheck([1, 2, 3], [MotionTrack("|arm", still)])
        >>> moved = still.copy(); moved[1, 0, 3] = 2.0
        >>> print(check.compare([MotionTrack("|arm", moved)]).issues[0].message)
        2 cm off at frame 2 (moved 2 cm); the limit is 0.01 cm. In 1 of 3 frames, from 2.
    """

    #: The ``rounding`` of a track whose application keeps its numbers in 32 bits.
    SINGLE = ROUNDING

    class NothingPlaced(ValueError):
        """None of the objects given has a place, so there is no motion to read."""

    def __init__(self, frames: Sequence[float], tracks: Iterable[MotionTrack], asked: Any = None):
        self.frames = [float(f) for f in frames]
        if not self.frames:
            raise ValueError("A motion is read at one frame at least.")
        self.tracks = [self._read(track) for track in tracks]
        self.asked = asked
        # What a report calls each: a file may hold two of one path.
        same: Counter = Counter()
        self._names = []
        for track in self.tracks:
            same[track.name] += 1
            self._names.append(f"{track.name} ({same[track.name]})" if same[track.name] > 1 else track.name)

    def compare(
        self,
        tracks: Iterable[MotionTrack],
        limits: Optional[MotionLimits] = None,
        from_first: bool = False,
        frames: Optional[Sequence[float]] = None,
    ) -> MotionReport:
        """Whether *tracks* move as the original does.

        Parameters:
            tracks: The changed objects, read at as many frames. Each is the original's by its id, else
                by the most of its path that names one on both sides; the last one left on each side are
                a pair too.
            limits: What may be off by how much; :class:`MotionLimits` by default.
            from_first: Take each object's own space at the first frame (that it has one at: scaled to
                nothing it has none) as the original's, so that a fixed change of it cancels: a freeze,
                another application's bone axes. An object off by the same amount at every frame then
                goes unseen.
            frames: The frames *tracks* were read at, where they are others (moved in time, another
                rate): rows are compared in order, and curves are laid over the original's.

        Raises:
            ValueError: Another number of rows; or curves are asked for that were not read, or that no
                one shift and rate lays over the original's.
        """
        limits = MotionLimits() if limits is None else limits
        after = [self._read(track) for track in tracks]
        curves = self._curves_onto(after, frames, asked=limits.curve is not None or limits.keys is not None)
        pairs = self._pairs(self.tracks, after)
        before = [track._replace(name=name) for track, name in zip(self.tracks, self._names)]
        paired = [set(side) for side in zip(*pairs)] if pairs else [set(), set()]
        missing = [t.name for i, t in enumerate(before) if i not in paired[0]]
        added = [t.name for i, t in enumerate(after) if i not in paired[1]]
        places: Dict[str, MotionPlaces] = {}
        channels: Dict[str, MotionCurves] = {}
        values, broken = [], []
        for a, b in pairs:
            was, now, rounding = before[a], after[b], max(before[a].rounding, after[b].rounding)
            here = (was.name, was.matrices, now.matrices, was.points, self.frames, rounding, from_first)
            places[was.name] = place = MotionPlaces(*here)
            if not place.whole.all():
                broken.append((was.name, self.frames[int(np.argmin(place.whole))]))
            held = {name: limits.of("value", name) for name in was.values}
            held = {name: limit for name, limit in held.items() if limit is not None}
            gone = [name for name in held if name not in now.values]
            values += [self._value(was, name, now.values[name], held[name], rounding) for name in held if name not in gone]
            if curves and was.curves is not None and curves[b] is not None:
                channels[was.name] = MotionCurves(was.name, was.curves, curves[b], self.frames, rounding)
                gone += channels[was.name].gone(limits)
            missing += [f"{was.name}.{name}" for name in dict.fromkeys(gone)]
        strays = []
        if limits.stray is not None:
            strays = self._led([place.stray(limits) for place in places.values()], places, limits)
        for rows in (strays, values):
            for i, row in enumerate(rows):
                if row.frames and not getattr(row, "follows", "") and row.name in channels:
                    first = places[row.name].first if rows is strays else None
                    rows[i] = channels[row.name].explained(row, None if first is None else self.frames[first])
        played = [row for own in channels.values() for row in own.played(limits)]
        keyed = [row for own in channels.values() for row in own.keyed(limits)]
        strays.sort(key=lambda s: -s.distance)
        played.sort(key=lambda c: -c.gap.distance)
        return MotionReport(self.frames, limits, strays, values, played, keyed, missing, added, broken, len(pairs))

    # --- reading ---------------------------------------------------------------------------------
    def _read(self, track: MotionTrack) -> MotionTrack:
        rows, matrices = len(self.frames), np.asarray(track.matrices, dtype=float)
        if matrices.shape != (rows, 4, 4):
            raise ValueError(f"{track.name!r} has matrices of {matrices.shape}, for {rows} frames.")
        values = {name: self._numbers(run) for name, run in track.values.items()}
        for name, run in values.items():
            if len(run) != rows:
                raise ValueError(f"{track.name}.{name} has {len(run)} rows, for {rows} frames.")
        values = {name: run.reshape(rows, -1) for name, run in values.items() if run.size}
        points = None if track.points is None else np.asarray(track.points, dtype=float).reshape(-1, 3)
        return track._replace(matrices=matrices, values=values, points=points)

    @staticmethod
    def _numbers(run: Any) -> np.ndarray:
        """The rows of a value as numbers: NaN where there was nothing to read, no column where there never was."""
        if not isinstance(run, np.ndarray):
            run = list(run)
            nothing = np.full(np.shape(next((row for row in run if row is not None), ())), np.nan)
            run = np.empty((len(run), 0)) if all(row is None for row in run) else [nothing if r is None else r for r in run]
        return np.asarray(run, dtype=float)

    def _curves_onto(
        self, after: Sequence[MotionTrack], frames: Optional[Sequence[float]], asked: bool
    ) -> List[Optional[Dict[str, Union[KeyCurve, float]]]]:
        """Each changed track's curves on the original's frames; none where nobody read or asked."""
        read = [any(t.curves is not None for t in side) for side in (self.tracks, after)]
        if not all(read):
            if asked and (self.tracks if not read[0] else after):
                raise ValueError("Curves are held to a limit, and the objects were read without them.")
            return []
        rate, start = 1.0, 0.0
        if frames is not None and list(map(float, frames)) != self.frames:
            theirs, ours = np.asarray(frames, float), np.asarray(self.frames)
            if len(theirs) != len(ours):
                raise ValueError(f"{len(theirs)} frames, for {len(ours)} of the original's.")
            rate = float((ours[-1] - ours[0]) / (theirs[-1] - theirs[0])) if theirs[-1] != theirs[0] else 1.0
            start = float(ours[0] - rate * theirs[0])
            if rate <= 0 or np.abs(rate * theirs + start - ours).max() > 1e-6 * max(1.0, np.abs(ours).max()):
                if asked:
                    raise ValueError("Curves are compared only where one shift and rate lays the frames over the original's.")
                return []
        onto = (lambda c: c.with_times_mapped(rate, start)) if (rate, start) != (1.0, 0.0) else (lambda c: c)
        return [
            None if t.curves is None else {n: onto(c) if isinstance(c, KeyCurve) else c for n, c in t.curves.items()}
            for t in after
        ]

    @staticmethod
    def _pairs(before: Sequence[MotionTrack], after: Sequence[MotionTrack]) -> List[Tuple[int, int]]:
        """Which of *after* is each of *before*: by id, by the most of its path that names one on both
        sides, and as the last one left on each."""
        ids = [Counter(track.id for track in tracks if track.id) for tracks in (before, after)]
        where = {track.id: i for i, track in enumerate(after)}
        pairs = [(i, where[t.id]) for i, t in enumerate(before) if ids[0][t.id] == ids[1][t.id] == 1]

        def left() -> List[List[int]]:
            paired = [set(side) for side in zip(*pairs)] or [set(), set()]
            return [[i for i in range(len(side)) if i not in own] for side, own in zip((before, after), paired)]

        a, b = left()
        named = HierarchyMatching.pair_by_tail([before[i].name for i in a], [after[i].name for i in b])
        pairs += [(a[one], b[other]) for one, other in named]
        a, b = left()
        if len(a) == len(b) == 1:
            pairs.append((a[0], b[0]))
        return sorted(pairs)

    # --- measuring ---------------------------------------------------------------------------------
    @staticmethod
    def _led(strays: List[MotionStray], places: Mapping[str, MotionPlaces], limits: MotionLimits) -> List[MotionStray]:
        """*strays*, each that stands within the limit in the space of a stray above it named so."""
        off = {s.name: s for s in strays if s.distance > limits.stray}
        out = []
        for s in sorted(strays, key=lambda s: s.name.count("|")):
            above = s.name.rpartition("|")[0] if s.name in off else ""
            while above and above not in off:
                above = above.rpartition("|")[0]
            if above and places[s.name].follows(places[above], limits):
                s = off[s.name] = s._replace(follows=off[above].follows or above)
            out.append(s)
        return out

    def _value(self, track: MotionTrack, name: str, now: np.ndarray, limit: float, rounding: float) -> MotionValue:
        was, first = track.values[name], self.frames[0]
        if was.shape != now.shape:
            return MotionValue(track.name, f"{name}: how many", was.shape[1], now.shape[1], first, first, len(was))
        with np.errstate(invalid="ignore"):
            gap = np.where((was == now) | np.isnan(was) & np.isnan(now), 0, np.abs(now - was))
            gap = np.where(gap <= rounding * np.abs(was), 0, gap)
        gap = np.where(np.isnan(gap), np.inf, gap)
        i, part = np.unravel_index(int(gap.argmax()), gap.shape)
        past = np.flatnonzero(gap.max(axis=1) > limit)
        said = f"{name}[{part}]" if was.shape[1] > 1 else name
        first = self.frames[past[0]] if len(past) else None
        return MotionValue(track.name, said, float(was[i, part]), float(now[i, part]), self.frames[i], first, len(past))

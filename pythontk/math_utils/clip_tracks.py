# !/usr/bin/python
# coding=utf-8
"""Clips laid on tracks, by the two ways an app plays them together (:class:`ClipTracks`)."""

import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Collection, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple, Union

from pythontk.math_utils.key_curve import CurveKey, KeyCurve

#: How much something counts: a number, or keys on the scene's frames.
Weight = Union[float, KeyCurve]


@dataclass
class LaidClip:
    """One clip on a track: what it plays, when, and how much it counts.

    Parameters:
        clip: The name of what it plays.
        start: The scene's frame it starts at.
        first, last: The frames of the clip it plays.
        scale: How many frames of the scene one of the clip's lasts.
        repeat: How many times it plays them.
        name: What it is called where it lies.
        track: The name of its track.
        before, after: How long it holds its ends (averaged tracks).
        weight: How much it counts beside another track (averaged tracks).
        fade: How it gives way to the next on its track (averaged tracks): :attr:`ClipTracks.LINEAR`,
            ``STEP``, ``LEFT``, ``RIGHT``, or a curve of its share, 0 to 1 over the time both play.
        lane: Which track it is on, from the lowest up (stacked tracks).
        end: Where it stops short of its last frame (stacked tracks).
        holds: What it plays past its ends (stacked tracks): ``ClipTracks.HOLDS``.
        blend_in, blend_out: How long it takes to count in full, and to count no more (stacked tracks).
        influence: How much it counts over what is under it, in place of those (stacked tracks).
    """

    clip: str
    start: float
    first: float
    last: float
    scale: float = 1.0
    repeat: float = 1.0
    name: str = ""
    track: str = ""
    before: float = 0.0
    after: float = 0.0
    weight: Weight = 1.0
    fade: Union[str, KeyCurve] = "linear"
    lane: int = 0
    end: Optional[float] = None
    holds: str = "HOLD"
    blend_in: float = 0.0
    blend_out: float = 0.0
    influence: Optional[Weight] = None

    @property
    def full(self) -> float:
        """Where its last frame is."""
        return self.start + (self.last - self.first) * self.scale * self.repeat

    @property
    def stop(self) -> float:
        return self.full if self.end is None else self.end

    @property
    def low(self) -> float:
        return self.start - self.before

    @property
    def high(self) -> float:
        return self.full + self.after


class ClipTracks:
    """Two ways to play clips on tracks, and each said as the other.

    **Averaged** (:meth:`averaged`): tracks that play at one time are a mean by their weights,
    two clips on one track a crossfade, and what was last played stands until another plays. A
    clip plays up to its end, not on it. **Stacked** (:meth:`stacked`): each track goes over
    those under it as much as its influence says, a clip plays on its end too, and what stands
    past one is what the clip itself is told.

    A clip is known by its place in a list, a channel by which of them have it. What a list plays is
    then a share of each clip at each frame, and two lists play alike where their shares do, which
    :meth:`stack` holds what it gives to. Both laws are measured, each in an app that plays by it.

    Example:
        >>> walk, run = LaidClip("Walk", 1, 1, 11), LaidClip("Run", 6, 1, 11)
        >>> [strip.blend_in for strip in ClipTracks.stack([walk, run], [{0, 1}])[0]]
        [0.0, 5.0]
    """

    LINEAR, STEP, LEFT, RIGHT = "linear", "step", "left", "right"
    #: What a stacked clip plays past its ends: both, what comes after, nothing.
    BOTH, FORWARD, NOTHING = HOLDS = ("HOLD", "HOLD_FORWARD", "NOTHING")
    #: By so much, which no frame tells from none, a stacked clip that ends as another starts
    #: stops short of it (:attr:`SHORT`), and an averaged one goes on over it (:attr:`PAST`).
    SHORT, PAST = 1e-3, 1e-4
    #: What is one frame, or one share.
    NEAR, ALIKE = 4e-3, 1e-5
    #: What tells a track of averaged clips from another called as it is, in ``LaidClip.track``.
    OWN = "\n"

    # ------------------------------------------------------------------ how they play
    @staticmethod
    def _at(weight: Weight, frame: float) -> float:
        return float(weight.evaluate(frame)) if isinstance(weight, KeyCurve) else float(weight)

    @classmethod
    def _given(cls, fade: Union[str, KeyCurve], u: float) -> float:
        """What of the two is still the first's, *u* of the way through the time both play."""
        if isinstance(fade, KeyCurve):
            return float(fade.evaluate(u))
        return {cls.LINEAR: 1.0 - u, cls.STEP: float(u < 0.5), cls.LEFT: 1.0, cls.RIGHT: 0.0}[fade]

    @classmethod
    def averaged(cls, clips: Sequence[LaidClip], frame: float, among: Optional[Collection[int]] = None) -> Optional[Dict[int, float]]:
        """``{a clip: its share}`` at *frame* of a channel the clips *among* have (all of them),
        each on averaged tracks; ``None`` where what they play there is not known."""
        held = [(i, clips[i]) for i in (range(len(clips)) if among is None else sorted(among))]
        plays, now = [(i, clip) for i, clip in held if clip.low <= frame < clip.high], frame
        if not plays:
            over = [clip.high for _i, clip in held if clip.high <= frame]
            if over:
                frame = max(over)
                plays = [(i, clip) for i, clip in held if clip.low < frame <= clip.high]
            elif held:
                frame = min(clip.low for _i, clip in held)
                plays = [(i, clip) for i, clip in held if clip.low <= frame]
        tracks: Dict[str, List[Tuple[int, LaidClip]]] = {}
        for i, clip in sorted(plays, key=lambda row: row[1].low):
            tracks.setdefault(clip.track, []).append((i, clip))
        for even in (False, True):  # tracks that all count for nothing count alike
            out: Dict[int, float] = {}
            for (i, first), *rest in tracks.values():
                # the first of two gives the track its weight; one that has not the channel leaves it whole
                leads = any(clip.track == first.track and clip.low < first.low and frame < clip.high for clip in clips)
                weight = 1.0 if even or leads else max(cls._at(first.weight, now), 0.0)
                if not rest:
                    out[i] = weight
                    continue
                (j, then), *more = rest
                if more or then.high < first.high or then.low == first.low:
                    return None
                share = cls._given(first.fade, (frame - then.low) / (first.high - then.low))
                out[i], out[j] = weight * share, weight * (1.0 - share)
            whole = sum(out.values())
            if whole > 1e-9:
                return {i: share / whole for i, share in out.items()}
        return {}

    @classmethod
    def _counts(cls, strip: LaidClip, frame: float) -> float:
        """How much the stacked *strip* counts at *frame*, one of its own."""
        if strip.influence is not None:
            return min(max(cls._at(strip.influence, frame), 0.0), 1.0)
        if strip.blend_in and frame <= strip.start + strip.blend_in:
            return (frame - strip.start) / strip.blend_in
        if strip.blend_out and frame >= strip.stop - strip.blend_out:
            return (strip.stop - frame) / strip.blend_out
        return 1.0

    @classmethod
    def stacked(cls, strips: Sequence[LaidClip], frame: float, among: Optional[Collection[int]] = None) -> Dict[Optional[int], float]:
        """As :meth:`averaged`, on stacked tracks, *strips* from the lowest up and in time;
        ``None`` is the share of what a channel is made with, under them all."""
        lanes: Dict[int, List[int]] = {}
        for i, strip in enumerate(strips):
            lanes.setdefault(strip.lane, []).append(i)
        out: Dict[Optional[int], float] = {None: 1.0}
        for lane in sorted(lanes):
            row, found = lanes[lane], None
            for place, i in enumerate(row):
                if strips[i].start <= frame <= strips[i].stop:
                    found = i
                elif frame < strips[i].start:
                    before = strips[row[place - 1]] if place else strips[i]
                    if before.holds == cls.BOTH or place and before.holds == cls.FORWARD:
                        found = row[place - 1] if place else i
                elif place == len(row) - 1 and strips[i].holds != cls.NOTHING:
                    found = i
                else:
                    continue
                break
            if found is None or among is not None and found not in among:
                continue
            strip = strips[found]
            counts = cls._counts(strip, min(max(frame, strip.start), strip.stop))
            out = {i: share * (1.0 - counts) for i, share in out.items()}
            out[found] = out.get(found, 0.0) + counts
        return out

    # ------------------------------------------------------------------ where they change
    @classmethod
    def times(cls, clips: Sequence[LaidClip]) -> List[float]:
        """The frames at which what *clips* play may change its way, on either kind of track."""
        times = set()
        for i, clip in enumerate(clips):
            times.update((clip.low, clip.start, clip.stop, clip.high, clip.start + clip.blend_in, clip.stop - clip.blend_out))
            for weight in (clip.weight, clip.influence):
                times.update(weight.times() if isinstance(weight, KeyCurve) else ())
            for then in clips:
                if then is not clip and then.track == clip.track and clip.low < then.low < clip.high:
                    span = clip.high - then.low
                    times.update(then.low + u * span for u in ((0.5,) if clip.fade == cls.STEP else clip.fade.times() if isinstance(clip.fade, KeyCurve) else ()))
        out: List[float] = []
        for time in sorted(times):
            if not out or time - out[-1] > cls.NEAR:
                out.append(time)
        return out

    @classmethod
    def _alike(cls, averaged: Sequence[LaidClip], stacked: Sequence[LaidClip], order: Sequence[int], kind: Collection[int], times: Sequence[float], span: Tuple[float, float] = (-math.inf, math.inf)) -> bool:
        """Whether the two play a channel of *kind* alike within *span*: at *times*, between them
        and past them. ``order[i]`` is the averaged clip the strip *i* is."""
        frames = [times[0] - 7.0, *times, times[-1] + 7.0]
        frames += [a + (b - a) * u for a, b in zip(times, times[1:]) for u in (0.13, 0.5, 0.81)]
        among = {at for at, i in enumerate(order) if i in kind}
        for frame in (frame for frame in frames if span[0] <= frame <= span[1]):
            one, two = cls.averaged(averaged, frame, kind), cls.stacked(stacked, frame, among)
            if one is None or two.get(None, 0.0) > cls.ALIKE:
                return False
            if any(abs(one.get(order[i], 0.0) - share) > cls.ALIKE for i, share in two.items() if i is not None):
                return False
        return True

    # ------------------------------------------------------------------ a weight, from what it is on the way
    @classmethod
    def _pieces(cls, low: float, high: float, times: Sequence[float], share: Any, curves: Sequence[KeyCurve]) -> Optional[List[Tuple[float, float, float, float, Optional[KeyCurve]]]]:
        """What *share* (of a frame; ``None`` where it does not matter) is between *low* and
        *high*, ``(from, to, its value there, and there, the curve it is)`` a piece: straight,
        or one of *curves*."""
        ends = [low, *(time for time in times if low + cls.NEAR < time < high - cls.NEAR), high]
        out: List[Any] = []
        for a, b in zip(ends, ends[1:]):
            values = [share(a + (b - a) * u) for u in (0.25, 0.5, 0.75)]
            if None in values:
                out.append((a, b, None, None, None))
                continue
            one, half, two = values
            v0, v1 = one - (two - one) / 2, two + (two - one) / 2
            if abs(half - (one + two) / 2) > 1e-6 or max(v0, v1) > 1.0 + 1e-6 or min(v0, v1) < -1e-6:
                near = [a + (b - a) * u for u in (0.05, 0.25, 0.4, 0.5, 0.75, 0.9)]
                curve = next((part for part in (cls._cut(held, a, b) for held in curves) if part and all(abs(cls._at(part, t) - (share(t) or 0.0)) < 1e-5 for t in near)), None)
                if curve is None:
                    return None
                out.append((a, b, cls._at(curve, a), cls._at(curve, b), curve))
                continue
            out.append((a, b, round(v0, 9), round(v1, 9), None))
        known = [piece for piece in out if piece[2] is not None]
        if not known:
            return [(low, high, 1.0, 1.0, None)]
        for at, piece in enumerate(out):
            if piece[2] is None:  # as what is before it leaves it, or else what is after finds it
                stands = out[at - 1][3] if at else known[0][2]
                out[at] = (*piece[:2], stands, stands, None)
        return out

    @classmethod
    def _cut(cls, curve: KeyCurve, low: float, high: float) -> Optional[KeyCurve]:
        """The keys of *curve* from *low* to *high*, where it has one at each."""
        keys = [replace(key) for key in curve.keys if low - cls.NEAR < key.time < high + cls.NEAR]
        if len(keys) < 2 or keys[0].time > low + cls.NEAR or keys[-1].time < high - cls.NEAR:
            return None
        return KeyCurve(keys, weighted=curve.weighted)

    @classmethod
    def _curve(cls, pieces: Sequence[Tuple[float, float, float, float, Optional[KeyCurve]]], ends: Optional[float] = None) -> Weight:
        """*pieces* as one curve, or the number they all are; *ends*: what it is at its very end."""
        values = {round(v, 7) for _a, _b, v0, v1, _is in pieces for v in (v0, v1)}
        if len(values) == 1 and not any(piece[4] for piece in pieces) and (ends is None or abs(ends - pieces[0][2]) < 1e-7):
            return round(pieces[0][2], 7)
        keys: List[CurveKey] = []

        def put(key: CurveKey) -> None:
            if keys and abs(keys[-1].time - key.time) < 1e-9:
                was = keys.pop()
                if abs(was.value - key.value) > 1e-7 and keys and keys[-1].interpolation != "step":  # a jump, after a slope
                    keys.append(replace(was, time=was.time - cls.NEAR, interpolation="step"))
                elif keys and keys[-1].interpolation == "bezier":
                    key = replace(key, in_handle=was.in_handle)
            keys.append(key)

        for a, b, v0, v1, curve in pieces:
            if curve is not None:
                for key in curve.keys:
                    put(key)
                continue
            put(CurveKey(a, v0, interpolation="step" if abs(v0 - v1) < 1e-7 else "linear"))
            put(CurveKey(b, v1, interpolation="step"))
        if ends is not None:
            put(CurveKey(pieces[-1][1], ends, interpolation="step"))
        return KeyCurve([key for at, key in enumerate(keys) if not (0 < at < len(keys) - 1 and key.interpolation == keys[at - 1].interpolation == "step" and abs(key.value - keys[at - 1].value) < 1e-7)])

    # ------------------------------------------------------------------ one as the other
    @classmethod
    def stack(cls, clips: Sequence[LaidClip], kinds: Iterable[Collection[int]]) -> Tuple[List[LaidClip], Set[FrozenSet[int]]]:
        """The averaged *clips* on stacked tracks, from the lowest up, and those of *kinds* that
        play so. Each keeps the name of its track, which more than one may then have.

        Parameters:
            kinds: Which of *clips* each channel is in, one for each channel: what most of them
                play by is taken."""
        kinds = Counter(sorted((frozenset(kind) for kind in kinds if kind), key=lambda kind: (-len(kind), sorted(kind))))
        exact, many = list(clips), range(len(clips))
        clips = [replace(clip, start=cls._whole(clip.start), last=clip.first + cls._whole(clip.last - clip.first)) for clip in clips]
        if not clips or not kinds:
            return [], set()
        times, size = cls.times(clips), {i: sum(i in kind for kind in kinds) for i in many}
        tracks = list(dict.fromkeys(clip.track for clip in clips))
        orders = (
            sorted(many, key=lambda i: (tracks.index(clips[i].track), clips[i].start)),
            sorted(many, key=lambda i: (clips[i].start, tracks.index(clips[i].track))),
            sorted(many, key=lambda i: (-size[i], tracks.index(clips[i].track), clips[i].start)),
            sorted(many, key=lambda i: (-size[i], clips[i].start)),
        )
        best: Tuple[List[LaidClip], Set[FrozenSet[int]]] = [], set()
        for most in dict.fromkeys((len(kinds), 1)):  # past its ends a clip stands as they all want, or as the most of them do
            wanted = [kind for kind, _count in kinds.most_common(most)]
            for order in dict.fromkeys(map(tuple, orders)):
                for way in range(3):
                    strips = cls._over(clips, order, wanted, times, way) or []
                    plays = {kind for kind in kinds if strips and cls._alike(exact, strips, order, kind, times)}
                    if len(plays) == len(kinds):
                        return strips, plays
                    if sum(map(kinds.get, plays)) > sum(map(kinds.get, best[1])):
                        best = strips, plays
        return best

    @classmethod
    def _over(cls, clips: Sequence[LaidClip], order: Sequence[int], kinds: Collection[FrozenSet[int]], times: Sequence[float], way: int) -> Optional[List[LaidClip]]:
        """The averaged *clips* as strips in *order*, from the lowest up. *way*: 0, each stands past
        its ends as an app's own do; 1, each that gives way as it ends stops short of that; 2, each
        stands past its ends only where it is played there."""
        out: List[LaidClip] = []
        for at, i in enumerate(order):
            clip, under = clips[i], set(order[: at + 1])
            among = max((kind for kind in kinds if i in kind), key=len, default=frozenset((i,)))

            def share(frame: float) -> Optional[float]:
                held = cls.averaged(clips, frame, among) or {}
                whole = sum(part for j, part in held.items() if j in under)
                return held.get(i, 0.0) / whole if whole > 1e-9 else None

            curves = [clip.weight] if isinstance(clip.weight, KeyCurve) else []
            for first, then in (pair for other in clips for pair in ((clip, other), (other, clip))):
                if first.track == then.track and first.low < then.low < first.high and isinstance(first.fade, KeyCurve):
                    curve = first.fade.with_times_mapped(first.high - then.low, then.low)
                    curves.append(curve if first is clip else curve.with_values_mapped(-1.0, 1.0))
            pieces = cls._pieces(clip.start, clip.full, times, share, curves)
            if pieces is None:
                return None
            stands = [kind for kind in kinds if i in kind and (cls.averaged(clips, clip.full, kind) or {}).get(i)]
            leads = [kind for kind in kinds if i in kind and (cls.averaged(clips, times[0] - 7.0, kind) or {}).get(i)]
            strip = LaidClip(clip.clip, clip.start, clip.first, clip.last, clip.scale, clip.repeat, clip.name, clip.track)
            last = out[-1] if out else None
            strip.lane = 0 if last is None else last.lane if last.track == strip.track and last.stop <= strip.start + cls.SHORT else last.lane + 1
            ends = None
            if way == 2:
                strip.holds = cls.BOTH if leads else cls.FORWARD if stands else cls.NOTHING
                ends = 0.0 if leads and not stands else None
            elif last is not None and last.lane == strip.lane:
                strip.holds = cls.FORWARD
            if way and not stands and ends is None:
                strip.end = clip.full - cls.SHORT
            ramps, slope = [piece for piece in pieces if abs(piece[2] - 1.0) > 1e-7 or abs(piece[3] - 1.0) > 1e-7], [piece[2:] for piece in pieces]
            if slope[0] == (0.0, 1.0, None) and pieces[0] in ramps:
                strip.blend_in = ramps.pop(0)[1] - clip.start
            if ramps and slope[-1] == (1.0, 0.0, None) and ramps[-1] is pieces[-1]:
                strip.blend_out, ends, strip.end = clip.full - ramps.pop()[0], None, None
            if ramps or ends is not None:
                strip.blend_in = strip.blend_out = 0.0
                strip.influence = cls._curve(pieces, ends)
            out.append(strip)
        return out

    @classmethod
    def _whole(cls, time: float) -> float:
        """*time*, or the one it is past by no more than :attr:`PAST`."""
        near = round(time, 3)
        return near if 0.0 < abs(time - near) <= 2 * cls.PAST else time

    @classmethod
    def average(cls, strips: Sequence[LaidClip], kinds: Iterable[Collection[int]], span: Tuple[float, float]) -> Optional[List[LaidClip]]:
        """:meth:`stack` the other way: the stacked *strips* on averaged tracks, in the same order, as
        they play on the frames of *span*; ``None`` where none play so.

        Parameters:
            strips: From the lowest up, and in time.
            kinds: As :meth:`stack`'s."""
        kinds, times = {frozenset(kind) for kind in kinds if kind}, cls.times(strips)
        if not strips or not kinds or any(abs(strip.full - strip.stop) > cls.NEAR for strip in strips):
            return None
        for apart, whole in ((False, True), (False, False), (True, True), (True, False)):
            clips = cls._beside(strips, kinds, times, apart, whole)
            if clips is not None and all(cls._alike(clips, strips, range(len(strips)), kind, cls.times([*strips, *clips]), span) for kind in kinds):
                return clips
        return None

    @classmethod
    def _beside(cls, strips: Sequence[LaidClip], kinds: Collection[FrozenSet[int]], times: Sequence[float], apart: bool, whole: bool) -> Optional[List[LaidClip]]:
        """*strips* as averaged clips: those of tracks called alike on one, unless they play there as
        no two do, or all *apart*. A track weighs by its share of what plays, or by that of the one
        that has most (*whole*), which is 1 then."""

        def among(*held: int) -> FrozenSet[int]:
            return max((kind for kind in kinds if set(held) <= kind), key=len, default=frozenset(held))

        clips = [LaidClip(s.clip, s.start, s.first, s.last, s.scale, s.repeat, s.name, s.track) for s in strips]
        for i, strip in enumerate(strips):
            if strip.stop < strip.full - cls.SHORT / 4 or not cls.stacked(strips, strip.full, among(i)).get(i, 0.0) > cls.ALIKE:
                continue
            # on its very end it plays, and one that starts there does not yet
            meets = [clip for j, clip in enumerate(clips) if j != i and abs(clip.start - strip.full) < cls.SHORT and strips[j].lane == strip.lane]
            for clip in meets:
                clip.start += cls.PAST
            if not meets and any(clip.start <= strip.full < clip.full for j, clip in enumerate(clips) if j != i):
                clips[i].last += cls.PAST / strip.scale / strip.repeat
        for i, clip in enumerate(clips):  # what stands past its ends while another plays holds them there
            held = [(a, b, cls.stacked(strips, (a + b) / 2.0, among(i))) for a, b in zip(times, times[1:])]
            beside = [(a, b) for a, b, parts in held if parts.get(i, 0.0) > cls.ALIKE and 1.0 - parts[i] > cls.ALIKE]
            clip.before = max((clip.start - a for a, b in beside if b < clip.start + cls.NEAR), default=0.0)
            clip.after = max((b - clip.full for a, b in beside if a > clip.full - cls.NEAR and clip.repeat == 1.0), default=0.0)
        curves = [curve for strip in strips if isinstance(strip.influence, KeyCurve) for curve in (strip.influence, strip.influence.with_values_mapped(-1.0, 1.0))]
        for i in sorted(range(len(strips)), key=lambda i: (strips[i].start, i)):
            laid = [j for j in range(len(strips)) if (strips[j].start, j) < (strips[i].start, i) and clips[j].high > clips[i].low]
            held = [j for j in laid if clips[j].track == strips[i].track]
            fade = cls._faded(strips, clips[held[0]], clips[i], held[0], i, among(held[0], i), times, curves) if len(held) == 1 and not apart else None
            if fade is not None:
                clips[held[0]].fade = fade
            elif held:
                clips[i].track += f"{cls.OWN}{i}"
        for i, clip in enumerate(clips):

            def counts(frame: float) -> Optional[float]:
                each = dict.fromkeys((clips[j].track for j in among(i) if clips[j].low <= frame < clips[j].high), 0.0)
                for j, part in cls.stacked(strips, frame, among(i)).items():
                    if j is not None and clips[j].track in each:
                        each[clips[j].track] += part
                return each[clip.track] / (max(each.values()) or 1.0 if whole else 1.0) if len(each) > 1 else None

            pieces = cls._pieces(clip.low, clip.high, times, counts, curves)
            if pieces is None:
                return None
            clip.weight = cls._curve(pieces)
        return clips

    @classmethod
    def _faded(cls, strips: Sequence[LaidClip], first: LaidClip, then: LaidClip, one: int, two: int, kind: FrozenSet[int], times: Sequence[float], curves: Sequence[KeyCurve]) -> Optional[Union[str, KeyCurve]]:
        """How *first*, the strip *one*, gives way to *then*, the strip *two*, which starts while it
        plays (``LaidClip.fade``); ``None`` where no fade does so."""
        low, high = then.low, first.high
        if then.high < high or first.low >= low or {one, two} - kind:
            return None

        def given(frame: float) -> Optional[float]:
            held = cls.stacked(strips, frame, kind)
            both = held.get(one, 0.0) + held.get(two, 0.0)
            return held.get(one, 0.0) / both if both > 1e-9 else None

        pieces = cls._pieces(low, high, times, given, curves)
        curve = 0.5 if pieces is None else cls._curve(pieces)
        for fade in (cls.LINEAR, cls.STEP, cls.LEFT, cls.RIGHT):
            if all(abs(cls._given(fade, u) - cls._at(curve, low + u * (high - low))) < 1e-4 for u in (0.03, 0.21, 0.4, 0.49, 0.51, 0.7, 0.96)):
                return fade
        return curve.with_times_mapped(1.0 / (high - low), -low / (high - low)) if isinstance(curve, KeyCurve) else None


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

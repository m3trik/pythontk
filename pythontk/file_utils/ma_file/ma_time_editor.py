# !/usr/bin/python
# coding=utf-8
"""What Maya's Time Editor plays: the clips it lays on tracks, read and worked out (:class:`MaTimeEditor`)."""

import functools
import math
from dataclasses import dataclass, field, replace
from typing import Any, Collection, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Union

from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.math_utils.clip_tracks import ClipTracks, LaidClip
from pythontk.math_utils.key_curve import KeyCurve

#: One channel of the scene: the id of its node, and its plug.
Channel = Tuple[int, str]


@dataclass
class MaTimeClip:
    """One clip of the Time Editor's: its ``node``, how it is ``laid``, the animation ``source`` it
    plays, and what it gives each channel (``gives``): a key curve's node, or a number."""

    node: MaNode
    laid: LaidClip
    source: Optional[MaNode]
    mute: bool = False
    #: What of it is played otherwise than is known here; nothing where all of it is.
    unknown: str = ""
    #: The frame it starts at, the passes before that aside.
    start: float = 0.0
    gives: Dict[Channel, Union[MaNode, float]] = field(default_factory=dict)


class MaTimeEditor:
    """The composition a scene's Time Editor plays. Each clip (``timeEditorClip``) lies on a track
    of the composition's node (``timeEditorTracks``), and gives each node it moves by a
    ``timeEditorClipEvaluator`` what a ``timeEditorInterpolator`` then plays there.

    The laws are Maya 2025's, measured: ``ClipTracks.averaged`` says how much each clip counts, and
    what several give one turn is on the way between them as turns (slerp), any other channel's a
    mean. At the frame ``t`` a clip plays its source ``(t - clipStart) / clipScale - curveStart``
    frames in, and its weight's keys are told in that.

    Example:
        >>> editor = MaTimeEditor(MaEval(scene))
        >>> [clip.laid.start for clip in editor.clips]
    """

    TRACKS, CLIP, GIVES, PLAYS = "timeEditorTracks", "timeEditorClip", "timeEditorClipEvaluator", "timeEditorInterpolator"
    #: What holds the curves of a clip that waits in the editor's bin.
    WAITS = "timeEditorAnimSource"
    #: How one clip gives way to the next (``crossfadeMode``), as ``LaidClip.fade`` says it; the
    #: next is by a curve.
    FADES = (ClipTracks.LINEAR, ClipTracks.STEP, ClipTracks.LEFT, ClipTracks.RIGHT)
    #: What a clip does past an end (``clipLoopAfterMode``): this one holds it, any other repeats.
    HOLDS = 2
    TURNS = ("rotateX", "rotateY", "rotateZ")

    def __init__(self, values: Any, clips: Optional[Sequence[MaTimeClip]] = None):
        """
        Parameters:
            values: What the scene's plugs hold (``MaEval``).
            clips: Those of a composition to be written (:meth:`write`); by default the scene's own."""
        self.values, self.scene = values, values.scene
        self._why: Dict[FrozenSet[int], str] = {}
        self._at: Optional[float] = None  # the frame :attr:`_counted` is of
        self._turned: Tuple[Any, Sequence[float]] = (None, ())  # the last node and frame, and its angles
        self._counted: Dict[FrozenSet[int], Dict[int, float]] = {}
        self.tracks: Optional[MaNode] = self._active() if clips is None else None
        #: The clips of the composition that plays, by their tracks and in time.
        self.clips: List[MaTimeClip] = list(clips or ())
        if self.tracks is not None:
            held = (self._clip(node) for node in self.scene.nodes.values() if node.type == self.CLIP and not node.default)
            self.clips = sorted((clip for clip in held if clip is not None), key=lambda clip: (self._order.index(clip.laid.track), clip.laid.start))
            self._fade()

    # ------------------------------------------------------------------ what lies there
    def _active(self) -> Optional[MaNode]:
        """The tracks of the composition that plays."""
        for editor in (node for node in self.scene.nodes.values() if node.type == "timeEditor"):
            ends = editor.outs.get(f"composition[{int(self.values.number(editor, 'activeComposition'))}]", ())
            return next((self.scene.nodes[uid] for uid, _plug in ends if self.scene.nodes[uid].type == self.TRACKS), None)
        return None

    @functools.cached_property
    def _order(self) -> List[str]:
        """The names of the tracks, from the first; a track of no name is called as Maya shows it.
        Two called alike are told apart by ``ClipTracks.OWN``."""
        rows = sorted(self.values.indices(self.tracks, "track"), key=lambda i: self.values.number(self.tracks, f"track[{i}].index"))
        out: List[str] = []
        for at, i in enumerate(rows):
            name = str(self.values.stored(self.tracks, f"track[{i}].trackName") or f"track{at + 1}")
            out.append(name if name not in out else f"{name}{ClipTracks.OWN}{at}")
        self._rows = dict(zip(rows, out))
        return out

    def _frames(self, node: MaNode, plug: str) -> float:
        return self.values.number(node, plug) / self.values.TICKS * self.values.fps

    def _clip(self, node: MaNode) -> Optional[MaTimeClip]:
        """The clip *node* is; ``None`` of a sound, and of one that lies in another composition."""
        values, at = self.values, "clip[0]."
        over = values.source(node, f"{at}parentTime")
        group = None
        while over is not None and over[0] is not self.tracks:  # the tracks of a group lie on others
            group = values.source(over[0], "parentTime")
            over = values.source(group[0], f"{at}parentTime") if group is not None else None
        if over is None or int(values.number(node, f"{at}clipType")):
            return None
        put = node if group is None else group[0]
        told = values.source(put, "track")
        row = values.ELEMENT.match(told[1]) if told is not None else None
        track = int(row.group(2)) if row is not None else next(iter(values.indices(self.tracks, "track")), 0)
        order = self._order
        source = values.source(node, "animSource")
        scale, length = values.number(node, f"{at}clipScale") or 1.0, self._frames(node, f"{at}clipDuration")
        start, into = self._frames(node, f"{at}clipStart"), self._frames(node, f"{at}curveStart")
        modes = [int(values.number(node, f"{at}clipLoop{side}Mode")) for side in ("Before", "After")]
        loops = [0.0 if mode == self.HOLDS else values.number(node, f"{at}clipLoop{side}") for mode, side in zip(modes, ("Before", "After"))]
        holds = [self._frames(node, f"{at}clipHold{side}") if mode == self.HOLDS else 0.0 for mode, side in zip(modes, ("Before", "After"))]
        first = (self._frames(source[0], "start") if source is not None else 0.0) - into
        laid = LaidClip(
            MaText.given(source[0]) if source is not None else node.name, start - loops[0] * length * scale, first, first + length, scale, 1.0 + sum(loops),
            str(values.stored(node, f"{at}clipName") or node.name), self._rows.get(track, order[0]), holds[0], holds[1],
        )  # fmt: skip
        muted = values.number(node, f"{at}clipMuted") or any(values.number(self.tracks, f"track[{track}].track{what}") for what in ("Muted", "SoloMute"))
        clip = MaTimeClip(node, laid, source[0] if source is not None else None, bool(muted), self._unknown(node, length, group), start)
        weight = values.source(node, "clipWeight")
        if weight is None:
            laid.weight = values.number(node, "clipWeight", 1.0)
        elif weight[0].is_time_curve:
            laid.weight = values.key_curve(weight[0], values.fps).with_times_mapped(scale, start + into * scale)
        else:
            clip.unknown = clip.unknown or "a weight that something drives"
        self._given(clip)
        return clip

    def _unknown(self, node: MaNode, length: float, group: Any) -> str:
        values, at = self.values, "clip[0]."
        if group is not None:
            return "a group"
        if length <= 0.0 or values.number(node, f"{at}clipScale") < 0.0:
            return "no length"
        if values.number(node, f"{at}timeWarped"):
            return "a speed curve or a time warp"
        if values.number(node, f"{at}clipBlendMode"):
            return "a clip that adds"
        if values.indices(node, "layer"):
            return "layers of its own"
        if values.source(node, "offsetMtx") is not None or int(values.number(node, "matchclip", -1.0)) >= 0:
            return "a clip moved as a whole"
        return ""

    def _given(self, clip: MaTimeClip) -> None:
        """Read what *clip* gives each channel, as its evaluators say."""
        for uid, _plug in clip.node.outs.get("state", ()):
            gives = self.scene.nodes[uid]
            for i in self.values.indices(gives, "rosterItems") if gives.type == self.GIVES else ():
                end, fed = self.values.source(gives, f"rosterItems[{i}]"), self.values.source(gives, f"attribute[{i}].input")
                if end is None:
                    continue
                keyed = fed is not None and fed[0].is_time_curve
                if fed is not None and not keyed:
                    clip.unknown = clip.unknown or "what something but keys gives"
                keyed = keyed and bool(self.values.curve(fed[0]).xs)
                clip.gives[end[0].id, end[1]] = fed[0] if keyed else 0.0 if fed is not None else self.values.number(gives, f"attribute[{i}].value")

    def _fade(self) -> None:
        """Tell how each clip gives way to the next on its track."""
        by = {clip.node.id: clip for clip in self.clips}
        for i in self.values.indices(self.tracks, "crossfade"):
            ends = [self.values.source(self.tracks, f"crossfade[{i}].crossfadeClipId{at}") for at in (1, 2)]
            held = [by.get(end[0].id) for end in ends if end is not None]
            if len(held) != 2 or None in held:
                continue
            first, then = sorted(held, key=lambda clip: clip.laid.low)
            mode, fed = int(self.values.number(self.tracks, f"crossfade[{i}].crossfadeMode")), self.values.source(self.tracks, f"crossfade[{i}].crossfadeCurve")
            if mode < len(self.FADES):
                first.laid.fade = self.FADES[mode]
            elif fed is not None and fed[0].type.startswith("animCurve") and held[0] is first:
                first.laid.fade = self.values.key_curve(fed[0], self.values.fps / self.values.pace)
            elif fed is not None:
                then.unknown = then.unknown or "a crossfade that something drives"

    # ------------------------------------------------------------------ what plays
    @functools.cached_property
    def plays(self) -> List[MaTimeClip]:
        """Its clips but those that are muted."""
        return [clip for clip in self.clips if not clip.mute]

    @functools.cached_property
    def _laid(self) -> List[LaidClip]:
        return [clip.laid for clip in self.plays]

    @functools.cached_property
    def _kinds(self) -> Dict[Channel, FrozenSet[int]]:
        found: Dict[Channel, List[int]] = {}
        for at, clip in enumerate(self.plays):
            for channel in clip.gives:
                found.setdefault(channel, []).append(at)
        return {channel: frozenset(held) for channel, held in found.items()}

    def among(self, channel: Channel) -> FrozenSet[int]:
        """Which of :attr:`plays` give *channel* something."""
        return self._kinds.get(channel, frozenset())

    @functools.cached_property
    def _times(self) -> List[float]:
        return ClipTracks.times(self._laid) if self.plays else []

    def why(self, kind: FrozenSet[int]) -> str:
        """Why what the clips *kind* play together is not known here; nothing where it is."""
        if kind not in self._why:
            said = [self.plays[at].unknown for at in sorted(kind) if self.plays[at].unknown]
            times = [*self._times, *((a + b) / 2 for a, b in zip(self._times, self._times[1:]))] if kind else ()
            if not said and not all(ClipTracks.averaged(self._laid, time, kind) for time in times):
                said = ["clips that lie one within another"]
            self._why[kind] = said[0] if said else ""
        return self._why[kind]

    def _shares(self, kind: FrozenSet[int], frame: float) -> Dict[int, float]:
        """How much each of the clips *kind* counts at *frame*, worked out once for all the channels
        they play."""
        if self._at != frame:
            self._at, self._counted = frame, {}
        if kind not in self._counted:
            self._counted[kind] = ClipTracks.averaged(self._laid, frame, kind) or {}
        return self._counted[kind]

    def curves(self, channel: Channel) -> List[Optional[MaNode]]:
        """The keys each clip that plays *channel* gives it; ``None`` for one that gives a number."""
        held = [self.plays[at].gives[channel] for at in sorted(self.among(channel))]
        return [given if isinstance(given, MaNode) else None for given in held]

    def known(self, channel: Channel) -> bool:
        """Whether its clips play *channel*, as is known here."""
        kind = self.among(channel)
        return bool(kind) and not self.why(kind)

    def moves(self) -> range:
        """The frames at which what it plays may change."""
        return range(math.floor(self._times[0]) - 1, math.ceil(self._times[-1]) + 2) if self._times else range(0)

    def _frame(self, clip: MaTimeClip, frame: float) -> float:
        """The frame of its source *clip* plays at *frame*, or stands at."""
        laid, length = clip.laid, clip.laid.last - clip.laid.first
        frame = min(max(frame, laid.start), laid.full)
        passes = (frame - clip.start) / laid.scale / length
        if abs(passes - round(passes)) < 1e-9:  # one pass ends as the next begins
            return laid.last if frame >= laid.full - 1e-9 else laid.first
        return laid.first + passes % 1.0 * length

    def value(self, channel: Channel, frame: float, turned: bool = True) -> Optional[float]:
        """What it plays on *channel* at *frame*, as Maya holds it; ``None`` where that is not known.
        *turned*: what is between two turns is on the way from one to the other, as Maya has it;
        else each angle is a mean, as another app may."""
        uid, plug = channel
        node, kind = self.scene.nodes[uid], self.among(channel)
        if not self.known(channel):
            return None
        if turned and plug in self.TURNS and self.scene.is_a(node, "transform"):
            whole = [(uid, axis) for axis in self.TURNS]
            if all(self.among(one) == kind for one in whole):
                if self._turned[0] != (uid, frame):  # once for its three angles
                    self._turned = (uid, frame), self._turn(whole, kind, frame)
                return self._turned[1][self.TURNS.index(plug)]
        return sum(share * self._gives(at, channel, frame) for at, share in self._shares(kind, frame).items())

    def _gives(self, at: int, channel: Channel, frame: float) -> float:
        clip = self.plays[at]
        held = clip.gives[channel]
        return self.values.curve(held).at(self._frame(clip, frame) / self.values.fps) if isinstance(held, MaNode) else held

    def _turn(self, whole: Sequence[Channel], kind: FrozenSet[int], frame: float) -> List[float]:
        """The three angles the clips *kind* turn a node by."""
        shares = {at: share for at, share in self._shares(kind, frame).items() if share > 1e-9}
        turns = [(share, [self._gives(at, one, frame) for one in whole]) for at, share in shares.items()]
        if len(turns) == 1:
            return turns[0][1]
        order = int(self.values.number(self.scene.nodes[whole[0][0]], "rotateOrder"))
        done, held = 0.0, None
        for share, angles in turns:
            done, turn = done + share, MaMatrix.spun(angles, order)
            held = turn if held is None else MaMatrix.slerp(held, turn, share / done)
        return list(MaMatrix.euler(MaMatrix.from_quaternion(held), order))

    # ------------------------------------------------------------------ what plays alike elsewhere
    def left(self) -> Dict[str, str]:
        """``{a clip that does not play as it does in Maya: why}``: what of it is not known here, or
        that it lies in a composition that does not play. A sound is none of these."""
        mine = {clip.node.id: clip.unknown for clip in self.clips}
        clips = [node for node in self.scene.nodes.values() if node.type == self.CLIP and not node.default and not int(self.values.number(node, "clip[0].clipType"))]
        said = {node: mine.get(node.id, "" if node.outs.get("content") else "a composition that does not play") for node in clips}
        return {str(self.values.stored(node, "clip[0].clipName") or node.name): why for node, why in said.items() if why}

    def alone(self, node: MaNode) -> bool:
        """Whether all it gives *node* is known, and is played there with nothing over it: no
        layer, no constraint, no clip that gives it what its source does not."""
        found = False
        for at, clip in enumerate(self.plays):
            held = {plug: given for (uid, plug), given in clip.gives.items() if uid == node.id}
            if not held:
                continue
            found, told = True, self._said(clip.source, node)
            for plug, given in held.items():
                source = self.values.source(node, plug)
                if source is None or source[0].type != self.PLAYS or self.why(self.among((node.id, plug))) or self._late(clip):
                    return False
                if plug not in told or told[plug] is not (given if isinstance(given, MaNode) else None):
                    return False
            if set(told) - set(held):
                return False
        return found

    def gives(self, node: MaNode) -> Dict[int, bool]:
        """``{the place in :attr:`clips` of each whose source has keys of *node*: whether it gives it any}``."""
        has = {at: any(uid == node.id for uid, _plug in clip.gives) for at, clip in enumerate(self.clips)}
        return {at: given for at, given in has.items() if given or self._said(self.clips[at].source, node)}

    @staticmethod
    def _late(clip: MaTimeClip) -> bool:
        """Whether *clip* starts part of the way through one of its passes, which no strip does."""
        passes = (clip.start - clip.laid.start) / clip.laid.scale / (clip.laid.last - clip.laid.first)
        return abs(passes - round(passes)) > 1e-6

    def _said(self, source: Optional[MaNode], node: MaNode) -> Dict[str, Optional[MaNode]]:
        """``{a plug of *node*: the keys the animation *source* has of it, or none}``."""
        return self._sources.get(source.id, {}).get(node.id, {}) if source is not None else {}

    @functools.cached_property
    def _sources(self) -> Dict[int, Dict[int, Dict[str, Optional[MaNode]]]]:
        from pythontk.file_utils.ma_file.ma_clips import MaClips

        out: Dict[int, Dict[int, Dict[str, Optional[MaNode]]]] = {}
        for source in {clip.source.id: clip.source for clip in self.clips if clip.source is not None}.values():
            for node, plug, curve in MaClips.rows(self.values, source):
                keyed = isinstance(curve, MaNode) and bool(self.values.curve(curve).xs)
                out.setdefault(source.id, {}).setdefault(node.id, {})[plug] = curve if keyed else None
        return out

    def bends(self, node: MaNode, fours: bool = False) -> float:
        """How far, in degrees, *node* turns at most from where it would, were each angle of it a
        mean of what its clips give, or each of the *fours* that make its turn: only while two that
        turn it otherwise play."""
        whole = [(node.id, axis) for axis in self.TURNS]
        kind = self.among(whole[0])
        if len(kind) < 2 or self.why(kind) or any(self.among(one) != kind for one in whole):
            return 0.0
        order, most = int(self.values.number(node, "rotateOrder")), 0.0

        for frame in self.moves():
            shares = {at: share for at, share in self._shares(kind, frame).items() if share > 1e-9}
            if len(shares) < 2:
                continue
            one, two = (MaMatrix.spun(angles, order) for angles in (self._turn(whole, kind, frame), [self.value(axis, frame, False) for axis in whole]))
            if fours:
                parts = [(share, MaMatrix.spun([self._gives(at, axis, frame) for axis in whole], order)) for at, share in shares.items()]
                two = [sum(math.copysign(share, MaMatrix.dot(q, parts[0][1])) * q[i] for share, q in parts) for i in range(4)]
            most = max(most, math.degrees(2.0 * math.acos(min(abs(MaMatrix.dot(one, two)) / math.hypot(*two), 1.0))))
        return most

    # ------------------------------------------------------------------ writing
    @classmethod
    def play(cls, values: Any, held: Mapping[Any, Sequence[Tuple[LaidClip, MaNode, bool, Collection[int]]]], span: Tuple[int, int], name: str) -> Dict[Any, float]:
        """Have the composition *name* play what the scene's keys do, as far as its clips play alike
        over the frames of *span*. Returns ``{each of *held* it plays: how far, in degrees, that
        turns at most from where its keys turned it}``: between two clips Maya turns by the shortest way.

        Parameters:
            values: What the scene's plugs hold (``MaEval``).
            held: ``{what is moved: its clips, averaged}``, each with the animation source it plays,
                whether it is muted, and the ids of the nodes it moves."""
        from pythontk.file_utils.ma_file.ma_clips import MaClips

        clips: List[MaTimeClip] = []
        for rows in held.values():
            gives = [{(node.id, plug): given for node, plug, given in MaClips.rows(values, source) if node.id in nodes} for _laid, source, _mute, nodes in rows]
            cls._share(clips, [MaTimeClip(None, replace(laid), source, mute, start=laid.start, gives=own) for (laid, source, mute, _nodes), own in zip(rows, gives)])
        editor = cls(values, clips)
        moved = {key: {uid for *_clip, nodes in rows for uid in nodes} for key, rows in held.items()}
        given: Dict[int, Set[str]] = {}
        for clip in clips:
            for uid, plug in clip.gives:
                given.setdefault(uid, set()).add(plug)
        off = {key: far for key, nodes in moved.items() if (far := editor._off({uid: given.get(uid, set()) for uid in nodes}, span)) is not None}
        played = {uid for key in off for uid in moved[key]}
        for clip in clips:
            clip.gives = {channel: value for channel, value in clip.gives.items() if channel[0] in played}
        if off:
            cls(values, [clip for clip in clips if clip.gives]).write(name)
        return off

    @classmethod
    def _share(cls, clips: List[MaTimeClip], mine: Sequence[MaTimeClip]) -> None:
        """Lay the clips *mine* of one thing among *clips*: one laid as another is the same clip, and a
        track is that of the same name where there is room, else one of its own."""

        def same(one: MaTimeClip, two: MaTimeClip) -> bool:
            plain = {"weight": 1.0, "fade": ClipTracks.LINEAR, "track": ""}  # as of one that plays with no other
            a, b = (replace(clip.laid, track="") for clip in (one, two))
            return one.mute == two.mute and (a == b or replace(a, **plain) == replace(b, **plain) in (a, b))

        for track in dict.fromkeys(clip.laid.track for clip in mine):
            own, at = [clip for clip in mine if clip.laid.track == track], 0
            name = stem = track.partition(ClipTracks.OWN)[0]
            while True:
                there = [clip for clip in clips if clip.laid.track == name]
                pairs = [(clip, next((other for other in there if same(clip, other)), None)) for clip in own]
                rest = [other.laid for other in there if not any(other is two for _one, two in pairs)]
                if all(two or all(min(one.laid.high, other.high) - max(one.laid.low, other.low) < ClipTracks.SHORT for other in rest) for one, two in pairs):
                    break
                name, at = f"{stem}{ClipTracks.OWN}{at}", at + 1
            for one, two in pairs:
                one.laid.track = name
                if two is None:
                    clips.append(one)
                else:
                    two.gives.update(one.gives)
                    two.laid = two.laid if two.laid.weight != 1.0 or two.laid.fade != ClipTracks.LINEAR else one.laid

    def _off(self, given: Mapping[int, Set[str]], span: Tuple[int, int]) -> Optional[float]:
        """How far, in degrees, the clips turn nodes at most from where the scene's keys do, *given* the
        plugs of each that they play, on the frames of *span*; ``None`` where they play one otherwise, or more than keys does."""
        most, seconds = 0.0, 1.0 / self.values.fps
        for uid, plugs in given.items():
            node = self.scene.nodes[uid]
            played, turns = {plug for plug in plugs if self.known((node.id, plug))}, self.TURNS if plugs & {*self.TURNS} else ()
            keys = {plug: fed[0] for plug in {*plugs, *turns} if (fed := self.values.source(node, plug)) is not None}
            if any(not fed.is_time_curve for fed in keys.values()) or any(plug in keys or self.among((node.id, plug)) for plug in plugs - played):
                return None  # what a muted clip alone gives stands
            stands = {plug: self.values.number(node, plug) for plug in {*plugs, *turns} - {*keys}}
            order, bends = int(self.values.number(node, "rotateOrder")) if turns else 0, max(self.bends(node), self.bends(node, True)) if turns else 0.0
            for frame in range(span[0], span[1] + 1):
                was = {**stands, **{plug: self.values.curve(curve).at(frame * seconds) for plug, curve in keys.items()}}
                now = {**was, **{plug: self.value((node.id, plug), frame) for plug in played}}
                if any(abs(was[plug] - now[plug]) > 1e-3 + 1e-4 * abs(was[plug]) for plug in played.difference(turns)):
                    return None
                if turns:
                    a, b = (MaMatrix.quaternion(MaMatrix.rotation([held[axis] for axis in turns], order)) for held in (was, now))
                    most = max(most, math.degrees(2.0 * math.acos(min(abs(MaMatrix.dot(a, b)), 1.0))))
                    if most > bends + 0.02:
                        return None
        return most

    def write(self, name: str) -> None:
        """Make :attr:`clips` the composition *name* of the scene, which then plays each channel
        they give: a clip a node, what it gives each node it moves by a node of its own, and one
        for each node that is moved, as Maya makes them. A curve that keyed such a channel alone goes."""
        from pythontk.file_utils.ma_file.ma_parts import MaParts

        text, parts = self.scene, MaParts(self.scene)
        editor = next((node for node in text.nodes.values() if node.type == "timeEditor"), None) or text.make("timeEditor", "timeEditor")
        editor.shared, tracks = True, text.make(self.TRACKS, text.spelled(name))
        text.put(editor, "ac", 0)
        text.wire(editor, "cmp[0]", tracks, "cmp")
        rows = {track: at for at, track in enumerate(dict.fromkeys(clip.laid.track for clip in self.clips))}
        for track, at in rows.items():
            text.put(tracks, f"t[{at}].idx", at)
            text.put(tracks, f"t[{at}].n", track.partition(ClipTracks.OWN)[0], kind="string")
            if all(clip.mute for clip in self.clips if clip.laid.track == track):
                text.put(tracks, f"t[{at}].tm", 1)
        moved: Dict[int, Dict[str, None]] = {}  # {a node's id: its plugs that are played}
        for clip in self.clips:
            for uid, plug in clip.gives:
                moved.setdefault(uid, {})[plug] = None
        plays = {uid: text.make(self.PLAYS, "Interpolator") for uid in moved}
        for number, clip in enumerate(self.clips):
            laid, at = clip.laid, rows[clip.laid.track]
            node = clip.node = text.make(self.CLIP, text.spelled(laid.name or laid.clip))
            into = self._frames(clip.source, "start") - laid.first
            text.put(node, "clp[0].cn", laid.name or laid.clip, kind="string")
            for plug, value in (("cid", number + 1), ("cst", laid.start), ("cpd", laid.last - laid.first), ("cscl", laid.scale), ("cla", laid.repeat - 1.0), ("cvst", into)):
                text.put(node, f"clp[0].{plug}", value)
            for plug, value in (("cm", clip.mute), ("clbm", laid.before and self.HOLDS), ("chb", laid.before), ("clam", laid.after and self.HOLDS), ("cha", laid.after)):
                if value:
                    text.put(node, f"clp[0].{plug}", value)
            text.wire(tracks, f"ct[{number}]", node, "clp[0].cpt")
            text.wire(tracks, f"t[{at}].idx", node, "tr")
            text.wire(tracks, f"t[{at}].tm", node, "tm")
            text.wire(clip.source, "rs", node, "as")
            if isinstance(laid.weight, KeyCurve):
                weight = text.make("animCurveTU", f"{node.name}_weightCurve")
                parts.key(weight, laid.weight.with_times_mapped(1.0 / laid.scale, -laid.start / laid.scale - into))
                text.wire(weight, "o", node, "cwt")
            elif laid.weight != 1.0:
                text.put(node, "cwt", laid.weight)
            for uid, plugs in moved.items():
                own = [plug for plug in plugs if (uid, plug) in clip.gives]
                if not own:
                    continue
                gives = text.make(self.GIVES, f"{node.name}_ClipEvaluator")
                text.wire(node, "s", gives, "pcs")
                text.wire(gives, "o", plays[uid], f"in[{number}]")
                for i, plug in enumerate(own):
                    held = clip.gives[uid, plug]
                    text.wire(text.nodes[uid], plug, gives, f"tas[{i}]")
                    text.put(gives, f"a[{i}].as", -1)  # else Maya plays it a frame late
                    if isinstance(held, MaNode):
                        text.wire(held, "o", gives, f"a[{i}].ai")
                    else:
                        text.put(gives, f"a[{i}].av", held)
        for uid, plugs in moved.items():
            node = text.nodes[uid]
            text.wire(tracks, "st", plays[uid], "pts")
            for i, plug in enumerate(plugs):
                was = self.values.source(node, plug)
                text.put(plays[uid], f"o[{i}]", self.values.number(node, plug))  # none plays that is not stated; what no clip plays stands there
                text.wire(node, plug, plays[uid], f"ta[{i}]")
                text.wire(plays[uid], f"o[{i}]", node, plug)
                if was is not None and not any(was[0].outs.values()):
                    text.drop(was[0].id)
        fades = [(clip, then) for clip in self.clips for then in self.clips if clip.laid.track == then.laid.track and clip.laid.low < then.laid.low < clip.laid.high and clip.laid.fade != ClipTracks.LINEAR]
        for at, (clip, then) in enumerate(fades):
            for number, one in enumerate((clip, then), 1):
                text.wire(one.node, "clp[0].cid", tracks, f"cr[{at}].cid{number}")
            fade = clip.laid.fade
            text.put(tracks, f"cr[{at}].cm", self.FADES.index(fade) if isinstance(fade, str) else len(self.FADES))
            if isinstance(fade, KeyCurve):
                curve = text.make("animCurveTU", text.named_after("crossfade_{}_{}", clip.node.name, then.node.name))
                parts.key(curve, fade)
                text.wire(curve, "o", tracks, f"cr[{at}].cc")


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

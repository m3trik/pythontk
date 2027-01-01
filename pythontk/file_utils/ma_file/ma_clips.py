# !/usr/bin/python
# coding=utf-8
"""The clips of animation a ``.ma`` keeps by name, those that play and those that wait (:class:`MaClips`)."""

import re
from typing import Any, Collection, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_layers import MaLayers
from pythontk.file_utils.ma_file.ma_parts import MaParts
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_shape_weights import MaShapeWeights
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.ma_file.ma_time_editor import MaTimeEditor
from pythontk.math_utils.key_curve import KeyCurve


class MaClip:
    """One clip: keys under a name, whether they play or not.

    Parameters:
        name: What a person calls it.
        curves: What it gives, a row a channel: the ``node``, its ``plug``, and the ``curve``.
            That is a curve's node, to be written as a ``ptk.KeyCurve`` in the file's units, or
            the number the channel holds. Of one to write, the three angles that Maya's own
            quaternion curves turn a node by say how: ``turns``, their *rotationInterpolation*
            (:meth:`TurnFit.own`). Of one read, a row whose curve the scene plays says so:
            ``plays``, the layer's node it plays through, ``None`` under them all.
        span: The first and the last of its frames; those of its keys by default.
        placed: Where it is first laid on a track: its frame there, and how many it lasts.
        source: The node that keeps it, of one read, with what a person gave that
            (``MaNodes.clip_notes``).
    """

    def __init__(self, name: str, curves: Sequence[Mapping[str, Any]], span: Optional[Tuple[float, float]] = None, placed: Optional[Tuple[float, float]] = None, source: Optional[MaNode] = None):
        self.name, self.curves, self.source = name, list(curves), source
        self.span: Tuple[float, float] = span or self.reach() or (0.0, 0.0)
        self.placed: Tuple[float, float] = placed or (self.span[0], self.span[1] - self.span[0])

    def reach(self) -> Optional[Tuple[float, float]]:
        """The first and the last frame its curves key; ``None`` where it holds numbers alone."""
        times = [time for row in self.curves if isinstance(row["curve"], KeyCurve) for time in row["curve"].times()]
        return (min(times), max(times)) if times else None


class MaClips:
    """A clip in Maya is an animation source of its Time Editor, a node that holds curves by the
    channel each is for and plays nothing by itself: *Time Editor > Animation Sources* lists
    every one the scene has, to lay on a track or to apply. Its curves may be those that play:
    the scene's own animation is then one of the list.

    Chosen over the Key Stash's record, which only our tools show, and over Trax, whose clips
    need a character set, which takes over how its channels are keyed. Maya 2025's laws,
    measured: a channel is named by its shortest path with no ``|`` before it (*Create Clip*
    finds no other), a blend shape's weight by its alias, and a number is held as Maya holds it
    (centimeters, radians).

    Example:
        >>> clips = MaClips.read(MaEval(text))
        >>> MaClips.write(text, MaEval(text), MaClip("Walk", rows))
    """

    NODE = MaTimeEditor.WAITS
    #: What a node keeps of the NLA tracks another app plays it from, where more is to be said
    #: than its layers do: JSON, a row a track from the lowest up, of its ``name``, its ``strips``
    #: and whether it only waits (``mute``). A strip is the name of its ``clip`` and, of one that
    #: waits, all it is set to. A row that is a ``clip`` alone plays over the tracks, from none.
    #: Chosen over marks on the clip, which had one place each: one clip lies on many tracks, of
    #: many things, many times.
    TRACKS = "nlaTracks"
    #: The slot of its actions another app's object plays, where that is not called as the object.
    SLOT = "lastSlotIdentifier"

    # ------------------------------------------------------------------ reading
    @classmethod
    def read(cls, values: MaEval, silent: Collection[int] = (), notices: Optional[List[str]] = None) -> List[MaClip]:
        """The clips of the scene *values* works out. *silent*: the ids of the curves that are
        muted where they play. A channel the scene has no more is said in *notices*."""
        text, out, lost = values.scene, [], {}
        held: Dict[int, None] = {}  # each curve that plays, of the first clip that has it: another's is a copy
        for node in [node for node in text.nodes.values() if node.type == cls.NODE and not node.default]:
            rows = []
            for index, said, found, fed in cls._targets(values, node):
                if found is None:
                    lost[f"{node.name}: {said}"] = None
                    continue
                row = {"node": found[0], "plug": found[1], "curve": values.number(node, f"animation[{index}].sourceValue")}
                if fed is not None and not values.curve(fed).xs:
                    row["curve"] = 0.0  # what a curve with no keys plays
                elif fed is not None:
                    row["curve"], by = fed, cls.playing(values, *found)
                    if fed.id not in held and (fed.id in by or fed.id in silent):
                        held[fed.id], row["plays"] = None, by.get(fed.id)
                rows.append(row)
            if rows:
                first, lasts, start, length = (cls._frames(values, node, plug) for plug in ("start", "duration", "initialClipStart", "initialClipDuration"))
                out.append(MaClip(MaText.given(node), rows, (first, first + lasts), (start, length), node))
        if lost and notices is not None:
            notices.append(f"Animation sources: what the scene has no more stays behind: {', '.join(lost)}.")
        return out

    @classmethod
    def _targets(cls, values: MaEval, source: MaNode) -> Iterator[Tuple[int, str, Optional[Tuple[MaNode, str]], Optional[MaNode]]]:
        """``(its index, the path it is named by, the node and plug that is, the key curve it has)``
        of each channel the animation *source* holds."""
        for index in values.indices(source, "animation"):
            said, fed = values.stored(source, f"animation[{index}].target"), values.source(source, f"animation[{index}].source")
            found = cls._found(values, said, source) if isinstance(said, str) else None
            yield index, said, found, fed[0] if fed is not None and fed[0].is_time_curve else None

    @classmethod
    def rows(cls, values: MaEval, source: MaNode) -> Iterator[Tuple[MaNode, str, Union[MaNode, float]]]:
        """``(node, plug, its key curve, or the number it is)`` of each channel of the scene the
        animation *source* holds."""
        for index, _said, found, curve in cls._targets(values, source):
            if found is not None:
                yield (*found, curve or values.number(source, f"animation[{index}].sourceValue"))

    @staticmethod
    def holds(values: MaEval, clip: MaClip) -> bool:
        """Whether *clip*, one read, has numbers, and no curve of one key a reader could take
        for one of them."""
        curves = [row["curve"] for row in clip.curves]
        keyed = [curve for curve in curves if isinstance(curve, MaNode)]
        return len(keyed) < len(curves) and all(len(values.curve(curve).xs) > 1 for curve in keyed)

    @staticmethod
    def _frames(values: MaEval, node: MaNode, plug: str) -> float:
        return values.number(node, plug) / MaEval.TICKS * values.fps

    @classmethod
    def _found(cls, values: MaEval, said: str, source: MaNode) -> Optional[Tuple[MaNode, str]]:
        """The node and the plug the path *said* by *source* names: a file referenced under a namespace, as
        *source* is then, says each name without it."""
        path, _dot, plug = said.partition(".")
        beside = "|".join(name and MaText.named_after(name, source.name) for name in path.split("|"))
        node = next(iter(values.scene.find(beside) or values.scene.find(path)), None)
        if node is None:
            return None
        if node.type == "blendShape":
            plug = next((held for held, alias in cls._words(values, node).items() if alias == plug), plug)
        plug = values.scene.canon(node, plug)
        return (node, plug) if plug else None

    @staticmethod
    def _words(values: MaEval, blend: MaNode) -> Dict[str, str]:
        """``{the plug of a weight of the ``blendShape`` *blend*: what a person calls it}``."""
        return MaShapeWeights.aliases(values.stored(blend, "attributeAliasList"))

    @classmethod
    def playing(cls, values: MaEval, node: MaNode, plug: str) -> Dict[int, Optional[int]]:
        """``{the id of each curve that plays plug of node: the id of the layer it does through}``,
        from the highest layer down; ``None`` for what is under them all."""
        return {curve: layer for curve, layer in cls.stacked(values, node, plug) if curve is not None}

    @staticmethod
    def stacked(values: MaEval, node: MaNode, plug: str) -> List[Tuple[Optional[int], Optional[int]]]:
        """``(the id of the curve that plays there, that of the layer)`` of each layer *plug* of
        *node* is in, from the highest down, then of what is under them all, beneath what a
        constraint takes a part of; ``None`` for a curve where none plays."""
        out: List[Tuple[Optional[int], Optional[int]]] = []

        def keys(at: MaNode, into: str) -> Optional[int]:
            curve = values.keyed(at, into)
            return None if curve is None else curve.id

        while True:
            node, plug = values.mixed(node, plug) or (node, plug)
            source = values.source(node, plug)
            if source is None or not source[0].type.startswith(MaLayers.BLEND):
                return [*out, (keys(node, plug), None)]
            tail, layer = source[1][len("output") :], values.source(source[0], "weightB")
            out.append((keys(source[0], f"inputB{tail}"), None if layer is None else layer[0].id))
            node, plug = source[0], f"inputA{tail}"

    # ------------------------------------------------------------------ writing
    @classmethod
    def write(cls, text: MaText, values: MaEval, clip: MaClip) -> Optional[MaNode]:
        """Keep *clip* in the scene *text*, which *values* works out; ``None``, with nothing
        changed, where it holds nothing."""
        rows = [row for row in clip.curves if not isinstance(row["curve"], KeyCurve) or row["curve"].keys]
        if not rows:
            return None
        parts, scene = MaParts(text), MaTextScene(text, values)
        source = text.make(cls.NODE, MaText.spelled(clip.name))
        if source.name != clip.name:
            text.give(source, MaText.GIVEN_NAME, clip.name)
        for index, row in enumerate(rows):
            node, plug, curve = row["node"], row["plug"], row["curve"]
            called = cls._words(values, node).get(plug, plug) if node.type == "blendShape" else plug
            text.put(source, f"an[{index}].at", f"{scene.name(node)}.{called}", kind="string")
            if isinstance(curve, KeyCurve):
                keys = text.make(parts.curves_as(node, MaText.leaf(plug)), MaText.named_after("_".join(("{}_{}", *re.findall(r"\w+", called))), source.name, node.name))
                parts.key(keys, curve)
                if row.get("turns"):
                    text.put(keys, "roti", row["turns"])
                if row.get("axes"):
                    text.give(keys, MaEval.KEYED_AXES, row["axes"])
                curve = keys
            if isinstance(curve, MaNode):
                text.wire(curve, "o", source, f"an[{index}].as")
            else:
                text.put(source, f"an[{index}].asv", float(curve) * values.unit(node, MaText.leaf(plug)))
        (first, last), (start, length) = clip.span, clip.placed
        for plug, frames in (("s", first), ("d", last - first), ("ics", start), ("icd", length), ("iad", length)):
            text.put(source, plug, frames)
        return source


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

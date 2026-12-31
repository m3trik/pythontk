# !/usr/bin/python
# coding=utf-8
"""A mesh's blend shapes as both apps hold them (:class:`MaShapeWeights`)."""

import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pythontk.core_utils.engines.rig_graph.rig_model import RigNode
from pythontk.file_utils.ma_file.ma_blend_shape import MaBlendShape
from pythontk.file_utils.ma_file.ma_text import MaNodeTypes
from pythontk.file_utils.usd.layers import UsdLayers

#: How far a target moves each point it moves.
Moves = Mapping[int, Sequence[float]]


class MaShapeWeights:
    """What a rig graph calls a mesh's weights, and a target's in-betweens as shapes that add.

    A Maya target is one weight and any number of shapes along it, each whole at its own
    weight, straight between two and on past the last at each end (measured in Maya 2025).
    A shape key is one shape times one number. So a target with in-betweens is the shape at
    1 (:meth:`whole`), its number the weight, and beside it one shape for each in-between:
    what that adds there (:meth:`apart`), as much of it as its :meth:`hat` gives of the weight.

    Example:
        >>> MaShapeWeights.plug("smile_L")
        'stated.blendShapeWeights:smile_L'
        >>> MaShapeWeights.plug("smile_L", "nodeState")
        'stated.blendShapeWeights:smile_L:nodeState'
        >>> MaShapeWeights.hat([0.5, 1.0], 0.5)
        [(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)]
    """

    #: USD's word for the weights of a mesh (``UsdSkelAnimation``).
    WEIGHTS = "blendShapeWeights"
    #: Two places along a weight this near are one: Maya numbers them by the thousandth.
    NEAR = 1e-6

    # ------------------------------------------------------------------ names
    @classmethod
    def plug(cls, word: str, setting: str = "") -> str:
        """The channel of the node that draws the mesh (``RigNode.STATED``) the weight *word* is; with a
        *setting*, that of the blend shape whose weight it is."""
        return f"{RigNode.STATED}.{cls.WEIGHTS}:{word}" + (f":{setting}" if setting else "")

    @classmethod
    def word(cls, channel: str) -> str:
        """The weight a *channel* (:meth:`plug`) names, its setting after it where it has one
        (``smile_L:nodeState``); empty for any other."""
        stem = cls.plug("")
        return channel[len(stem) :] if channel.startswith(stem) else ""

    @staticmethod
    def words(names: Iterable[str]) -> List[str]:
        """What each weight of a mesh is called, of their *names* in order, by both apps and the
        graph alike: as an alias spells it, none one another's or an attribute's of the node.

        Example:
            >>> MaShapeWeights.words(["smile.L", "smile L", "envelope"])
            ['smile_L', 'smile_L_', 'envelope_']
        """
        taken, out = set(MaNodeTypes.get().long("blendShape")), []
        for name in names:
            word = UsdLayers.spelled(name)
            while word in taken:
                word += "_"
            taken.add(word)
            out.append(word)
        return out

    # ------------------------------------------------------------------ along a weight
    @staticmethod
    def item(full: float) -> int:
        """The number Maya keeps the shape whole at *full* under."""
        return int(round(5000.0 + 1000.0 * full))

    @classmethod
    def whole(cls, fulls: Iterable[float]) -> float:
        """The one of *fulls* the weight's own shape is told from: at 1, else the farthest on."""
        fulls = list(fulls)
        return next((full for full in fulls if abs(full - 1.0) <= cls.NEAR), max(fulls))

    @classmethod
    def apart(cls, steps: Iterable[Tuple[float, Moves]]) -> Tuple[Dict[int, Tuple[float, ...]], List[Tuple[float, Dict[int, Tuple[float, ...]]]]]:
        """``(how far the weight's own shape moves each point at 1, [(where an in-between is
        whole, what it adds there)])`` of a target's *steps*, each what it moves in all."""
        held = dict(steps)
        last = cls.whole(held)
        own = {point: tuple(v / last for v in move[:3]) if last != 1.0 else tuple(move[:3]) for point, move in held.pop(last).items()}
        still = (0.0, 0.0, 0.0)
        beside = []
        for full, moves in sorted(held.items()):
            points = sorted({*moves, *own})
            beside.append((full, {point: tuple(a - full * b for a, b in zip(moves.get(point, still), own.get(point, still))) for point in points}))
        return own, beside

    @classmethod
    def together(cls, last: float, own: Any, beside: Iterable[Tuple[float, Any]]) -> List[Tuple[float, Any]]:
        """:meth:`apart` the other way, on rows of points: each step of a target, in order, of
        what the weight's own shape moves at 1 (*own*), *last* the place it is told from."""
        own = np.asarray(own, "f8")
        steps = [(last, own * last), *((full, np.asarray(adds, "f8") + own * full) for full, adds in beside)]
        return sorted(steps, key=lambda step: step[0])

    @staticmethod
    def hat(fulls: Iterable[float], full: float) -> List[Tuple[float, float]]:
        """``(the weight, how much of the shape whole at *full* it shows)`` at each place of a
        target whole at *fulls*, straight between two and on past both ends."""
        return [(at, 1.0 if at == full else 0.0) for at in sorted({0.0, *fulls})]

    @staticmethod
    def shown(fulls: Iterable[float], full: float, weight: float) -> float:
        """How much of the shape whole at *full* of a target whole at *fulls* a *weight* shows."""
        fulls = list(fulls)
        return float(MaBlendShape.along(fulls, fulls.index(full), weight))

    @classmethod
    def steps_of(
        cls, plays: Mapping[Any, Tuple[Callable[[float], float], Sequence[float]]], within: Tuple[float, float]
    ) -> Optional[Tuple[float, Dict[Any, float]]]:
        """``(the place the weight's own shape is told from, {shape: where it is whole})`` where
        *plays*, each shape a weight plays beside its own as ``(how much of it a weight shows,
        the places that turns at)``, are the in-betweens of one target: each its :meth:`hat`
        wherever the weight stands (*within*). ``None`` where one is not."""
        fulls: Dict[Any, float] = {}
        places = {0.0}
        for shape, (shows, turns) in plays.items():
            places.update(turns)
            tops = [turn for turn in turns if abs(shows(turn) - 1.0) <= cls.NEAR]
            if len(tops) != 1 or abs(cls.item(tops[0]) - 5000.0 - 1000.0 * tops[0]) > cls.NEAR * 1000.0:
                return None
            fulls[shape] = (cls.item(tops[0]) - 5000) / 1000.0

        def among(place: float, held: Iterable[float]) -> bool:
            return any(abs(place - other) <= cls.NEAR for other in held)

        left: List[float] = []
        for place in sorted(places):
            if abs(place) > cls.NEAR and not among(place, (*fulls.values(), *left)):
                left.append(place)
        if len(left) != 1 or len({cls.item(full) for full in fulls.values()} - {5000}) != len(fulls):
            return None
        last = (cls.item(left[0]) - 5000) / 1000.0
        every = [last, *fulls.values()]
        if abs(last - left[0]) > cls.NEAR or cls.whole(every) != last:
            return None
        low, high = within
        looks = sorted({low, high, *(at for at in (0.0, *every) if low <= at <= high)})
        looks += [a + (b - a) * part for a, b in zip(looks, looks[1:]) for part in (0.25, 0.5, 0.75)]
        same = all(abs(plays[shape][0](at) - cls.shown(every, full, at)) <= 1e-5 for shape, full in fulls.items() for at in looks)
        return (last, fulls) if same else None

    # ------------------------------------------------------------------ in the file
    @staticmethod
    def aliases(stored: Any) -> Dict[str, str]:
        """``{a plug: what it is called}`` of a node's ``attributeAliasList`` as *stored*."""
        words = list(stored[1]) if isinstance(stored, tuple) else []
        words = words[1:] if words and re.fullmatch(r"\d+", str(words[0])) else words
        return {words[i + 1]: words[i] for i in range(0, len(words) - 1, 2)}

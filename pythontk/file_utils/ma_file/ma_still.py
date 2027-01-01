# !/usr/bin/python
# coding=utf-8
"""What the math of a ``.ma`` gives that nothing moves (:class:`MaStill`): numbers, by way of nodes; and
what a node only passes on."""

import math
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Optional, Tuple

from pythontk.core_utils.containment import Containment
from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr
from pythontk.file_utils.ma_file.ma_functions import MaFunctions
from pythontk.file_utils.ma_file.ma_parts import MaParts
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText

End = Tuple[MaNode, str]


class MaStill:
    """The wires of a scene's math that carry a number nothing moves: what gives it reads, however
    far back, only what is set on such nodes themselves, no node of the tree, no clock, no key.

    Whatever it is wired into (a channel, a switch, a constraint's weight, a place along a path, a
    setting) stands at that number, so a reading takes the wire for the number before anything else
    is read (:meth:`fold`): what asks what drives a plug hears that nothing does, whichever
    reader asks. An ``expression`` is no such node: one that gives a number is a person's own
    words, which the other app has a word for, a driver.

    What a person turns may be on such a node too: an attribute they gave it, or a node made to
    hold some (:attr:`HOLDERS`). The other app has neither node, so what is turned there stands at
    its number like any, and is told of (:attr:`dials`); one on a node that arrives drives there.

    Of a number that may move, a plug of such a node that is itself fed only passes it on, whatever
    limits it was given (measured in Maya 2025): the wire out of it comes from what feeds it
    instead, however many such plugs lie between, so whoever asks hears the control's channel, or
    the keys. A setting passed by so is told of too (:attr:`passed`). Where Maya rounds the number on
    the way and its end would not, the wire stays. Keys that go on through a ``unitConversion``, which
    Maya puts wherever a plain number is to turn something, are keys of what they end in, each value
    and its tangents as many times as large: the same curve, exactly.

    Example:
        >>> still = MaStill(MaTextScene(text))
        >>> still.fold(), still.dials   # [(the constraint, "w0"), ...], {"settings.follow": "network"}
    """

    #: The nodes that only work a number, or a matrix, out: a landing holds none of them.
    KINDS = frozenset((*MaRigReading.MATH, *MaRigReading.MATRICES, *MaRigReading.CONVERSIONS, *MaRigReading.DRIVEN_KEYS))
    #: The nodes that hold what a person gives them, and work nothing out.
    HOLDERS = frozenset(("network",))

    def __init__(self, scene: MaTextScene, faults: Optional[Containment] = None):
        """
        Parameters:
            faults: Where a fault goes: it costs the wire it was met at, which stays; alone by
                default, where a fault raises.
        """
        self.faults = faults or Containment(strict=True)
        self.scene, self.text, self.values = scene, scene.scene, scene.values
        #: Each setting of a person's that what it moves is folded with, and the type of the node it is on.
        self.dials: Dict[str, str] = {}
        #: Each setting of a person's that only passed on what feeds it, and the type of the node it is on.
        self.passed: Dict[str, str] = {}
        #: What each plug asked about goes by: such settings, or ``None`` where it may move.
        self._known: Dict[Tuple[int, str], Optional[FrozenSet[End]]] = {}
        #: What feeds each plug a fold walked by, to an end that takes numbers so (:meth:`_behind`); ``None`` where it feeds itself.
        self._led: Dict[Tuple[Any, ...], Optional[End]] = {}

    def fold(self) -> List[End]:
        """Have each plug a still number is wired into hold it, and its wire go. Of three one wire
        gives, those that move keep theirs, each by itself. A wire that moves comes from what feeds
        the plugs that only pass it on. Returns the plugs that hold a number."""
        self._led.clear()
        held = [(end, *found) for end, found in self._wires()]
        self.text.unwire([end for end, _numbers, _moving in held])
        for (there, _into), numbers, moving in held:
            for start, part in moving:
                self.text.wire(*start, there, part)
            for part, number in numbers.items():
                self._put(there, part, number)
        if held:
            self.values.forget(wires=True)
        if self._rekey():
            self.values.forget(wires=True)
        return [(there, part) for (there, _into), numbers, _moving in held for part in numbers]

    def _rekey(self) -> int:
        """Have each plug that keys play by way of conversions be played by keys of its own unit. Returns
        how many are."""
        ends = [(self.text.nodes[uid], into) for node in self.text.nodes.values() if node.type == "unitConversion" for to in node.outs.values() for uid, into in to]
        made: Dict[Tuple[int, float, str], Optional[MaNode]] = {}  # one for all that a curve gives alike
        return sum(bool(self.faults.step(("rekeyed", there.id, into), f"The keys of {there.name}.{into} could not be told in its unit: it is keyed at each frame", self._rekeyed, (there, into), made)) for there, into in ends if not self._folds(there))

    def _rekeyed(self, end: End, made: Dict[Tuple[int, float, str], Optional[MaNode]]) -> bool:
        curve, _plug, by = self.values.driver(*end) or (None, "", 1.0)
        kind = (self.text.row(end[0], MaText.leaf(end[1])) or ("", ""))[1]
        if curve is None or by == 1.0 or not self.values.in_time(curve) or self.values.warped(curve) or kind not in self.values.NUMBERS - self.values.COUNTED:
            return False
        letter = next((letter for letter, gives in self.values.GIVES.items() if gives == kind), "U")
        key = curve.id, by, letter
        if key not in made:
            node = made[key] = self.text.make(f"animCurveT{letter}", f"{end[0].name}_{MaText.leaf(end[1])}")
            if not MaParts(self.text).key(node, self.values.key_curve(curve, self.values.fps, by / self.values.scales(node.units).get(kind, 1.0))):
                self.text.drop(node.id)
                made[key] = None
        if made[key] is None:
            return False
        self.text.unwire([end])
        self.text.wire(made[key], "output", *end)
        return True

    def hold(self, ends: Iterable[End]) -> None:
        """Have each of the plugs *ends*, a number's or a matrix's, hold what it is now, and nothing
        set it any more: of three one wire gives, all three."""
        held = {(node.id, plug): (node, plug, self.values.get(node, plug)) for node, plug in ends}
        wired = {(node.id, name): (node, name) for node, plug, _number in held.values() for name in node.sources if name == plug or plug in self.values.parts(node, name)}
        self.text.unwire(wired.values())
        for node, plug, number in held.values():
            self._put(node, plug, number)
        self.values.forget(wires=True)

    def _wires(self) -> Iterator[Tuple[End, Tuple[Dict[str, Any], List[Tuple[End, str]]]]]:
        """``((a node, the plug of it a wire goes into), ({part: the number it gives}, [(what gives
        a part that moves, the part)]))`` of each wire that gives a still number, or one another
        plug feeds."""
        for node in [node for node in self.text.nodes.values() if self._folds(node)]:
            for plug, ends in node.outs.items():
                for uid, into in ends:
                    end = there, _into = self.text.nodes[uid], into
                    said = f"What {node.name}.{plug} gives {there.name}.{into} could not be worked out: it stays wired"
                    numbers, moving = self.faults.step(("still", uid, into), said, self._given, (node, plug), end) or ({}, [])
                    if numbers or moving:
                        yield end, (numbers, moving)

    def _folds(self, node: MaNode) -> bool:
        """Whether the other app has nothing for *node*, which gives numbers: but one that keeps
        another app's constraints (``MaEval.constraints_of``), whose strengths return with them."""
        return node.type in self.KINDS or node.type in self.HOLDERS and self.values.constraints_of(node) is None

    def _given(self, start: End, into: End) -> Tuple[Dict[str, Any], List[Tuple[End, str]]]:
        """What the wire from *start* into *into* gives each part of it, as :meth:`_wires` says it;
        nothing where that is what it does."""
        numbers: Dict[str, Any] = {}
        moves: List[Tuple[End, str]] = []
        for plug, part in self.scene.pairs(*start, *into):
            number = self._number((start[0], plug), (into[0], part))
            if number is None:
                moves.append(((start[0], plug), part))
            else:
                numbers[part] = number
        whole = [(start, into[1])] if not numbers else []
        for wires in filter(None, (whole, moves)):  # a vector goes on as one where one feeds it
            fed = [(self._behind(end, (into[0], part)), part) for end, part in wires]
            if numbers or fed != wires:
                return numbers, fed
            if into[0].type == "unitConversion":  # which takes a vector on one wire alone
                break
        return numbers, []

    def _behind(self, start: End, into: End) -> End:
        """What feeds the plug *start* where that, and each before it, only passes a number on to
        *into*; *start* itself where it does more, as one a rig's record names (``MaEval.DIALS``) does."""
        takes = (self.text.row(into[0], MaText.leaf(into[1])) or ("", ""))[1], len(self.values.parts(*into)), into[0].type == "unitConversion"  # all that :meth:`_passes` asks of it
        end, named, been = start, {}, {}  # type: Optional[End], Dict[str, str], Dict[Tuple[Any, ...], None]
        while end is not None and self._folds(end[0]):
            key = (end[0].id, end[1], *takes)
            if key in self._led or key in been:  # walked before; or one that feeds itself
                end = self._led.get(key)
                break
            fed = self.values.source(*end)
            if fed is None or MaText.leaf(end[1]) in self.values.DIALS.get(end[0].type, ()) or not self._passes(fed, end, into):
                break
            been[key] = None
            if MaText.leaf(end[1]) in end[0].added:
                named[f"{end[0].name}.{MaText.leaf(end[1])}"] = end[0].type
            end = fed
        self._led.update(dict.fromkeys(been, end))
        if end is None:
            return start
        self.passed.update(named)
        return end

    def _passes(self, fed: End, plug: End, into: End) -> bool:
        """Whether *into* would hold what *fed* gives as it holds it by way of *plug*: numbers, or
        a matrix, that *plug* does not round, or that are as round before it, or after."""
        given, kind, taken = ((self.text.row(node, MaText.leaf(name)) or ("", ""))[1] for node, name in (fed, plug, into))
        parts = self.values.parts(*plug)
        if parts:  # a vector: a conversion names no parts of what it carries
            alike = all(len(self.values.parts(*end)) == len(parts) or end[0].type == "unitConversion" for end in (fed, into))
            return alike and all(self.text.row(plug[0], MaText.leaf(part))[1] in self.values.NUMBERS - self.values.COUNTED for part in parts)
        if kind not in self.values.COUNTED:
            return kind in self.values.NUMBERS or kind == "matrix"
        return kind in (given, taken) or kind not in ("Boolean", "Byte", "Char") and not self.values.COUNTED.isdisjoint((given, taken))

    def _number(self, start: End, into: End) -> Any:
        """What the wire from *start* gives *into*, as Maya holds it; ``None`` where that may move,
        is no number or one past all bounds, or nobody works it out."""
        kind = (self.text.row(into[0], MaText.leaf(into[1])) or ("", ""))[1]
        dials = self._dials(start) if kind in self.values.NUMBERS or kind == "matrix" else None
        if dials is None or not self.values.works_out(*start):
            return None
        value = self.values.get(*start)
        whole = list(value) if isinstance(value, (list, tuple)) else [value]
        fits = len(whole) == (16 if kind == "matrix" else 1) and all(isinstance(number, (bool, int, float)) and math.isfinite(number) for number in whole)
        if not fits:
            return None
        self.dials.update({f"{node.name}.{MaText.leaf(plug)}": node.type for node, plug in dials})
        return value

    def _put(self, node: MaNode, plug: str, number: Any) -> None:
        """Have *plug* hold *number*, said only where the file does not say so by itself."""
        attr = MaText.leaf(plug)
        kind = (self.text.row(node, attr) or ("", ""))[1]
        if kind in self.values.COUNTED:
            number = int(RigExpr.MEANS["round"](number))
        if not self._holds(self.values.stored(node, plug), number):
            self.values.store(node, plug, number)

    @staticmethod
    def _holds(held: Any, number: Any) -> bool:
        ours, theirs = (list(value) if isinstance(value, (list, tuple)) else [value] for value in (held, number))
        return len(ours) == len(theirs) and all(isinstance(a, (bool, int, float)) and math.isclose(a, b, rel_tol=1e-12) for a, b in zip(ours, theirs))

    # ------------------------------------------------------------------ what moves
    def _dials(self, end: End) -> Optional[FrozenSet[End]]:
        """The settings of a person's (:attr:`dials`) that what the plug *end* gives goes by, as
        ``{(the node, the plug)}``; ``None`` where something moves it."""
        going, opened = [end], set()  # type: List[End], Set[Tuple[int, str]]
        while going:  # no recursion: a network may be thousands deep
            node, plug = going[-1]
            key = node.id, plug
            reads = None if key in self._known else self._reads(node, plug)
            missing = [read for read in reads or () if (read[0].id, read[1]) not in self._known]
            if missing and key not in opened:
                opened.add(key)
                going += missing
                continue
            going.pop()
            if key not in self._known:  # one that reads itself does not stand
                found = [self._known.get((read[0].id, read[1])) for read in reads or ()]
                stands = reads is not None and None not in found
                own = {(node, plug)} if stands and not reads and MaText.leaf(plug) in node.added else ()
                self._known[key] = frozenset(own).union(*found) if stands else None
        return self._known[end[0].id, end[1]]

    def _reads(self, node: MaNode, plug: str) -> Optional[List[End]]:
        """The plugs wired into what *node* gives *plug* from; ``None`` where that may move."""
        if not self._folds(node) or self.values.in_time(node):
            return None
        inputs = self._inputs(node, plug)
        if inputs is None and self.values.makes(node, plug):  # all its type reads: an attribute it was given is none of it
            return [fed for into, fed in self.scene.ins(node).items() if MaText.leaf(into) not in node.added]
        return [fed for fed in (self.values.source(node, read) for read in inputs or (plug, *self.values.parts(node, plug))) if fed is not None]

    def _inputs(self, node: MaNode, plug: str) -> Optional[List[str]]:
        """The plugs of *node* that the number *plug* it works out follows from, where that is not
        all of them."""
        kind = node.type
        if kind in MaRigReading.CONVERSIONS and MaText.leaf(plug) == "output":
            return [plug.replace("output", "input"), "conversionFactor"]
        if not self.values.by_rule(node):
            return None
        names, array = MaFunctions.SETTINGS.get(kind, ()), MaFunctions.places(kind, plug)
        settings = tuple(int(self.values.number(node, name)) for name in names)
        rule = MaFunctions.given(kind, plug, settings, tuple(sorted(self.values.indices(node, array))) if array else ())
        return None if rule is None else [*names, *(read if isinstance(read, str) else read[0] for read in rule[1].values())]


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

# !/usr/bin/python
# coding=utf-8
"""A HumanIK limb's solve as a rig program (:class:`MaHumanIkLimb`).

Every effector that turns a limb's joints is solved here, together: its end's (a wrist, an
ankle) and its middle's (an elbow, a knee), by place and by turn, its upper's (a shoulder, a
hip) by turn, and a leg's toe by place. The solve (HumanIK's aim, bend and aim again, the
give near full extension, the knee's roll, and how the poses its effectors ask for blend)
is stated once here as a ``program`` (``RigProgram``): ``MaHumanIk`` runs it to solve a limb,
and a builder with no HumanIK builds it as it builds any program record, so the limb moves
live in either app.
"""

from __future__ import annotations

import math
from typing import Any, Collection, Dict, Iterable, List, Mapping, NamedTuple, Optional, Tuple

from pythontk.core_utils.engines.rig_graph.rig_program_writer import Turn
from pythontk.file_utils.ma_file.ma_humanik_program import MaHumanIkProgram
from pythontk.file_utils.ma_file.ma_math import MaMatrix


class _MaHumanIkLimbInternal(MaHumanIkProgram):
    """How a limb's middle joint bends, and where that stands its end: written once, read by
    every pose of :class:`MaHumanIkLimb`. Each place is told from the upper joint."""

    #: How many times the bend is halved toward the length the limb reaches: past a
    #: billionth of a turn, finer than a node tree's single precision holds.
    HALVINGS = 32
    #: How far (degrees) a bone leaves the line a limb swings about before the swing takes
    #: hold, and by where it takes whole (:meth:`_swung`): a straight limb has no side.
    SWUNG_FROM, SWUNG_BY = 2.0, 20.0

    def _hinge(self, own: Turn, upper: Turn, asked: Optional[Tuple[str, Turn]]) -> None:
        """State how the middle joint bends, its control's turn *own* on *upper*, turned
        toward its effector's where it has one that reaches by turn (*asked*, its reach and
        that turn). It bends one way only (HumanIK's hinge: :meth:`_one_way`), keeps its FK
        twist (its turn's X angle; what its effector twists it by turns what hangs on it alone:
        :meth:`_hung`) and turns its bone about an axis across it, from straight: the hinge
        (Z) up to a bend of ``HINGE_KEPT_TO``, the normal of the bend's plane from
        ``PLANE_KEPT_FROM``, and between, an axis whose lean's half tangent is the weight's
        share of the bend direction's (measured on HumanIK's own solve to 0.005 deg)."""
        c, w = self.character, self._w
        angles = self._one_way(self.limb.middle, own)
        self._twist = w.let("float", angles[0])
        if asked is not None:
            angles = self._one_way(self.limb.middle, w.mul(self._toward(w.mul(own, upper), *asked), w.transposed(upper)))
        self._ends = c._frame(c.controls[self.limb.middle])
        self._bend = w.rotation(angles)
        self._bone = w.let("Vec", self._bend.row(0))
        hinge, plane = (math.cos(math.radians(v)) for v in (c.HINGE_KEPT_TO, c.PLANE_KEPT_FROM))
        share = w.let("float", f"clamp(({hinge!r} - {self._bone}.x) / {hinge - plane!r}, 0.0, 1.0)")
        half = w.let("float", f"0.5 * atan2({self._bone}.z, {self._bone}.y)")
        lean = w.let("float", f"2.0 * atan2({share} * {share} * (3.0 - 2.0 * {share}) * sin({half}), cos({half}))")
        self._axis = w.let("Vec", f"Vec(0.0, -sin({lean}), cos({lean}))")
        across = w.let("Vec", f"{self._axis} ^ {self._bone}")
        self._straight = w.let("float", f"atan2({across}.x, {self._bone}.x)")
        # what stands still as it bends: the bones as the middle's rotate meets them (:meth:`_spans`)
        ra, jo = (w.constant(m) for m in self._ends)
        self._bones = w.let("Vec", w.apply(self._tmid, w.transposed(jo))), w.let("Vec", w.apply(self._tend, ra))
        # what every pose starts from: the FK bend, the end there, and the limb's length straight
        self._bent = w.let("float", f"-{self._straight}")
        self._bent_end = self._end_at(self._bent)
        self._length = self._spans("0.0")

    def _rotate(self, angle: str) -> Turn:
        """The middle's own rotate, *angle* past straight about its axis, its twist kept."""
        w = self._w
        e = w.let("Vec", w.apply(self._bone, w.about(self._axis, f"{self._straight} + {angle}")))
        return w.rotation([self._twist, f"-asin(clamp({e}.z, -1.0, 1.0))", f"atan2({e}.y, {e}.x)"], 0)

    def _own(self, angle: str) -> Turn:
        """The middle's turn on the upper, *angle* past straight."""
        return self._framed(self._ends[0], self._rotate(angle), self._ends[1])

    def _spans(self, angle: str) -> str:
        """How far the end stands from the upper joint, the middle *angle* past straight: told
        this one way wherever a length is, so two that are one compare as one in a node
        tree's single precision (:meth:`_two_bones`)."""
        w = self._w
        upper, lower = self._bones
        return w.let("float", f"mag({upper} + {w.apply(lower, self._rotate(angle))})")

    def _hung(self, upper: Turn, angle: str) -> Turn:
        """What the end hangs on: the middle's swing alone, its turn as set turned about the
        axis (measured on HumanIK's solve to 0.005 deg)."""
        w = self._w
        swing = w.mul(self._bend, w.about(self._axis, f"{self._straight} + {angle}"))
        return w.mul(self._framed(self._ends[0], swing, self._ends[1]), upper)

    def _end_at(self, angle: str) -> str:
        """The end from the upper joint, in the upper limb's own frame."""
        w = self._w
        return w.let("Vec", f"{self._tmid} + {w.apply(self._tend, self._own(angle))}")

    def _bend_to(self, distance: str) -> str:
        """The angle past straight, from 0 to pi, at which the end is *distance* from the
        upper joint (it nears as the middle bends): halved :attr:`HALVINGS` times, so a
        distance out of reach lands folded. A distance at or past
        the straight limb's length is straight, exactly: near straight the length hardly
        changes with the angle, so halving told apart lengths a node tree's single precision
        does not hold (measured: a leg reached straight bent 2.7e-4 rad, its foot 0.3 mm
        off)."""
        w = self._w
        low, high = w.let("float", "0.0"), w.let("float", repr(math.pi))
        with w.when(f"{self._length} > {distance}"):
            with w.turns(self.HALVINGS):
                mid = w.let("float", f"0.5 * ({low} + {high})")
                with w.when(f"{self._spans(mid)} > {distance}"):
                    w.set(low, mid)
                with w.otherwise():
                    w.set(high, mid)
        with w.otherwise():
            w.set(high, "0.0")
        return w.let("float", f"0.5 * ({low} + {high})")

    def _lands(self, distance: str) -> str:
        """How far from the upper joint the end lands, asked for *distance*: the give near
        full extension (``MaHumanIk.landed``), its bends the middle's angles past
        straight about its axis: the middle lands between its FK bend and the bend its
        reach alone needs, and the end as far from the root as that bend leaves it (on the
        hinge the bends between the bones; off it measured on HumanIK's to 0.04 cm)."""
        w = self._w
        lands = w.let("float", f"min({distance}, {self._length})")
        with w.when(f"{self._gives} > 0.0"):
            ik = w.let("float", f"degrees({self._bend_to(distance)})")
            fk = w.let("float", f"degrees({self._bent})")
            angle = w.let("float", f"radians({ik} + ({fk} - {ik}) * exp(-lookup(0, {self._gives}, {fk} + {ik})))")
            w.set(lands, self._spans(angle))
        return lands

    def _aimed(self, at: str, goal: str, reach: str = "1.0") -> Turn:
        """The least turn that takes *at* toward where it stands *reach* of the way to *goal*."""
        w = self._w
        return w.between(at, w.let("Vec", f"{at} + ({goal} - {at}) * {reach}"))

    def _swung(self, line: str, at: str, goal: str) -> Turn:
        """The turn about *line* that takes *at* to the side of it *goal* is on, its half
        tangent faded in as *at* leaves the line (:attr:`SWUNG_FROM` to :attr:`SWUNG_BY`)."""
        w = self._w
        axis = w.let("Vec", f"{line} / max(mag({line}), 1e-12)")
        near, by = (math.cos(math.radians(v)) for v in (self.SWUNG_FROM, self.SWUNG_BY))
        share = w.let("float", f"clamp(({near!r} - {at} * {axis} / max(mag({at}), 1e-12)) / {near - by!r}, 0.0, 1.0)")
        across = w.let("Vec", f"{at} ^ {goal}")
        half = w.let("float", f"0.5 * atan2({across} * {axis}, {at} * {goal} - ({at} * {axis}) * ({goal} * {axis}))")
        return w.about(axis, f"2.0 * atan2({share} * {share} * (3.0 - 2.0 * {share}) * sin({half}), cos({half}))")


class MaHumanIkLimb(_MaHumanIkLimbInternal):
    """One limb of a character (``MaHumanIk``), its solve written as a program.

    HumanIK's limb is a pose of three parts (:class:`Pose`): its upper joint's turn, its
    middle's bend, and its end's turn on what it hangs on. First the turns: the upper blends
    toward its effector's, then the middle toward its own (:meth:`_hinge`), and in each pose the
    end toward its own. Then each effector that reaches by place leads a pose of its
    own from there: the end's (:meth:`_end_led`), the middle's (:meth:`_middle_led`), the tip's
    (:meth:`_tip_led`); and each blends into the ones before it by the share
    ``r / (r + held (1 - r))`` of its reach *r* and what they hold it by, the turns by
    normalized quaternions, the bend evenly (measured on HumanIK's own solve, every effector
    at once). One pair is not stated (:meth:`Limb.stated`).

    Its inputs, in order (:attr:`inputs`): the world turn of what its upper joint hangs
    under; the world of the joint of the control its upper control hangs under; its
    upper, middle and end controls, each in the frame of the control it hangs under; the
    size of the first of those; the stiffness of its middle joint's effector (where it has
    one); and of each effector that
    reaches its reaches, its world and its pivot (where something drives it). Its outputs
    are its upper, middle and end joints' ``rotateX/Y/Z``, in degrees (:attr:`writes`); the
    knee's roll is written into the text with the rest the scene holds still.
    """

    class Limb(NamedTuple):
        """A limb by the roles HumanIK names its joints with, and the effectors that turn them."""

        upper: str
        middle: str
        end: str
        #: The effector its end reaches with.
        effector: str
        #: Its middle joint's, whose stiffness sets the limb's give too.
        bends: str
        #: Its upper joint's.
        turns: str
        #: The effector of the joint under its end, and that joint, where it moves the limb.
        tips: str = ""
        tip: str = ""

        @property
        def joints(self) -> Tuple[str, str, str]:
            """The joints the limb's program turns."""
            return self.upper, self.middle, self.end

        @property
        def effectors(self) -> Tuple[str, ...]:
            """The effectors that turn its joints."""
            return tuple(name for name in (self.effector, self.bends, self.turns, self.tips) if name)

        def reads(self, reached: Collection[str]) -> List[str]:
            """The roles whose controls its solve reads, the effectors *reached* names reaching,
            each under the one before."""
            return [*self.joints, *([self.tip] if self.tips in reached else [])]

        def reached(self, reaches: Mapping[str, Tuple[bool, bool]]) -> Dict[str, Tuple[bool, bool]]:
            """Of *reaches* (``{effector: (by place, by turn)}``), those that turn the limb's
            joints: its end's and its middle's by both, its upper's by turn alone (a hip's
            place moves nothing, a shoulder's its clavicle), its tip's by place alone (its
            turn is the tip's own); an effector that reaches by neither left out."""
            moves = {self.effector: (True, True), self.bends: (True, True), self.turns: (False, True), self.tips: (True, False)}
            held = {name: tuple(bool(a and b) for a, b in zip(reaches.get(name, (False, False)), by)) for name, by in moves.items() if name}
            return {name: by for name, by in held.items() if any(by)}

        def stated(self, places: Mapping[str, Iterable[float]]) -> bool:
            """Whether the limb's solve is stated with each effector's reach by place as
            *places* says (each it takes over the frames): not where its middle reaches
            and its tip does part way, whose bend no rule was found for (the nearest misses
            by up to 3 cm)."""
            return not (any(places.get(self.bends, ())) and any(0.0 < reach < 1.0 for reach in places.get(self.tips, ())))

    class Pose(NamedTuple):
        """A limb as an effector leads it."""

        #: Its upper control's world turn.
        upper: Turn
        #: Its middle's angle past straight.
        angle: str
        #: Its end control's world turn.
        end: Turn

    def __init__(self, character: Any, limb: "MaHumanIkLimb.Limb", reaches: Mapping[str, Tuple[bool, bool]]):
        super().__init__(character, limb.upper)
        self.limb, self.reaches = limb, dict(reaches)
        #: What each effector that reaches asks: ``{effector: (its reach, the turn)}`` by
        #: turn, ``{effector: (its reach, the place)}`` by place.
        self._turns: Dict[str, Tuple[str, Turn]] = {}
        self._places: Dict[str, Tuple[str, str]] = {}

    @classmethod
    def of(cls, character: Any, limb: "MaHumanIkLimb.Limb", reaches: Mapping[str, Tuple[bool, bool]]) -> Optional["MaHumanIkLimb"]:
        """*limb* of *character* (a ``MaHumanIk``), its effectors reaching as *reaches* says
        (:meth:`Limb.reached`: on a frame, or on any of a file's), written; ``None`` where it
        is not one this solve is stated for: a role no control or joint, its
        controls or joints are not each under the one before, or its upper control hangs
        under none."""
        roles = limb.reads(reaches)
        if any(name not in character.effectors for name in reaches) or any(r not in character.controls or r not in character.joints for r in roles):
            return None
        above = character._control_above(limb.upper)
        if above is None or above not in character.joints or any(character._control_above(b) != a for a, b in zip(roles, roles[1:])):
            return None
        joints = [character.joints[r] for r in roles]
        if not joints[0].parents or any(b.parents[:1] != [a.id] for a, b in zip(joints, joints[1:])):
            return None
        return cls(character, limb, reaches)._write(above)

    # ------------------------------------------------------------------ the text
    def _write(self, above: str) -> "MaHumanIkLimb":
        c, w, limb = self.character, self._w, self.limb
        held, _ = self._place(c.scene.nodes[c.joints[limb.upper].parents[0]], whole=False)
        ca, ca_at = self._place(c.joints[above])
        lup, tup = self._place(c.controls[limb.upper], c.controls[above])
        lmid, self._tmid = self._place(c.controls[limb.middle], c.controls[limb.upper])
        self._lend, self._tend = self._place(c.controls[limb.end], c.controls[limb.middle])
        stiffness = self._read({"node": c.effectors[limb.bends], "plug": "stiffness"}) if limb.bends in c.effectors else "0.5"
        self._gives = w.let("float", f"{float(c._resist(limb.bends))!r} * {stiffness}")
        # The FK limb: each control's local turn on what it hangs from as solved.
        solved_above = w.mul(w.constant(MaMatrix.inverse(self._offset(above))), ca)
        start = w.let("Vec", f"{ca_at} + {w.apply(tup, solved_above)} * {self._size(above)}")
        for name, role in ((limb.turns, limb.upper), (limb.bends, limb.middle), (limb.effector, limb.end), (limb.tips, limb.tip)):
            if name in self.reaches:
                self._ask(name, role, start)
        upper = w.mul(lup, solved_above)
        if limb.turns in self._turns:
            upper = self._toward(upper, *self._turns[limb.turns])
        self._hinge(lmid, upper, self._turns.get(limb.bends))
        pose = self._led(upper)
        middle = w.mul(self._own(pose.angle), pose.upper)
        if limb.middle in c.KNEE_ROLL:
            middle = self._rolled(middle, pose.end)
        # Out: each joint's turn on the joint it hangs under, by its own frames.
        on = held
        for role, solved in zip(limb.joints, (pose.upper, middle, pose.end)):
            world = w.mul(w.constant(self._offset(role)), solved)
            self._turn_out(c.joints[role], world, on)
            on = world
        self.text = w.text()
        self.tables = [c.give_table()]
        return self

    def _ask(self, name: str, role: str, start: str) -> None:
        """Read what the effector *name* asks of *role*'s control, as it reaches: a turn, a
        place from *start*."""
        w, node = self._w, self.character.effectors[name]
        by_place, by_turn = self.reaches[name]
        turn, at = self._place(node)
        if by_turn:
            self._turns[name] = self._read({"node": node, "plug": "reachRotation"}), self._turn_asked(node, role, turn)
        if by_place:
            place = self._place_asked(node, turn, at)
            self._places[name] = self._read({"node": node, "plug": "reachTranslation"}), w.let("Vec", f"{place} - {start}")

    # ------------------------------------------------------------------ the poses
    def _led(self, upper: Turn) -> "MaHumanIkLimb.Pose":
        """The limb's pose, its upper control turned to *upper*: as its controls put it, then as
        each effector that reaches by place leads it, blended into the ones before."""
        w, limb = self._w, self.limb
        pose = self._posed(w.copy(upper), w.let("float", self._bent))
        ends = self._places[limb.effector][0] if limb.effector in self._places else ""
        if ends:
            with w.when(f"{ends} > 0.0"):
                self._take(pose, self._end_led(upper))
        if limb.bends in self._places:
            reach = self._places[limb.bends][0]
            with w.when(f"{reach} > 0.0"):
                led = self._middle_led(upper)
                self._take(pose, self._between(led, pose, self._share(ends, reach)) if ends else led)
        if limb.tips in self._places:
            reach, place = self._places[limb.tips]
            self._tip = self._stands(self.character.controls[limb.tip], self.character.controls[limb.end])
            with w.when(f"{reach} > 0.0"):
                led = self._tip_led(upper)
                self._take(pose, self._between(self._tip_aimed(pose, place), led, self._share(reach, ends)) if ends else led)
        return pose

    def _end_led(self, upper: Turn) -> "MaHumanIkLimb.Pose":
        """The limb as its end's effector leads it: aimed, bent and aimed again
        (:meth:`_two_bones`) at as far toward its place as the limb gives, its middle to
        the side its own effector's place is on (:meth:`_poled`)."""
        w = self._w
        reach, place = self._places[self.limb.effector]
        far = w.let("float", f"mag({place})")
        lands = self._lands(far)
        target = w.let("Vec", f"{place} * ({lands} / max({far}, 1e-12))")
        turned, angle = self._two_bones(upper, target, lands, reach)
        return self._posed(self._poled(turned, angle), angle)

    def _two_bones(self, upper: Turn, target: str, far: str, reach: str) -> Tuple[Turn, str]:
        """``(the upper limb's world turn, the middle's angle)``: the limb aimed at
        *target*, *far* from the upper joint, its middle bent until its end is as far
        (within what it can reach), then aimed at it again. Part way
        (*reach* below 1, measured on HumanIK's own solve to 0.001 cm),
        each aim is at the point *reach* of the way from where the end stands to *target*,
        and the bend to the length *reach* of the way from the FK limb's to the whole
        reach's. Each length is told on one path, the limb's own frame (a turn keeps a
        length, but a node tree's single precision does not: the FK end turned into the
        parent's frame read a straight leg one step short of straight, and the bend it
        found from there was 2.7e-4 rad, its foot 0.3 mm off), and a whole reach's is *far*
        itself, not one worked out near it: a limb straight at its full length is bent by
        the square root of what that is off."""
        w = self._w
        aimed = w.mul(upper, self._aimed(w.let("Vec", w.apply(self._bent_end, upper)), target, reach))
        whole, bent = w.let("float", f"max(min({far}, {self._length}), {self._spans(repr(math.pi))})"), self._spans(self._bent)
        angle = self._bend_to(w.let("float", f"{whole} * {reach} + {bent} * (1.0 - {reach})"))
        stands = w.let("Vec", w.apply(self._end_at(angle), aimed))
        return w.mul(aimed, self._aimed(stands, target, reach)), angle

    def _middle_led(self, upper: Turn) -> "MaHumanIkLimb.Pose":
        """The limb as its middle's effector leads it: the upper joint aims the middle at
        where its place blends to, and the middle its end, from where that carries it, at
        where the end's own reach blends to, as near as its bone comes: bent to that length,
        then swung about the upper bone (:meth:`_swung`)."""
        w, limb = self._w, self.limb
        reach, place = self._places[limb.bends]
        turned = w.mul(upper, self._aimed(w.let("Vec", w.apply(self._tmid, upper)), place, reach))
        angle = w.let("float", self._bent)
        if limb.effector in self._places:
            ends, goal = self._places[limb.effector]
            with w.when(f"{ends} > 0.0"):
                middle = w.let("Vec", w.apply(self._tmid, turned))
                end = w.let("Vec", w.apply(self._bent_end, turned))
                bone = w.let("Vec", f"{end} + ({goal} - {end}) * {ends} - {middle}")
                w.set(bone, f"{bone} * (mag({self._tend}) / max(mag({bone}), 1e-12))")
                w.set(angle, self._bend_to(w.let("float", f"mag({middle} + {bone})")))
                stands = w.let("Vec", f"{w.apply(self._end_at(angle), turned)} - {middle}")
                w.put(turned, w.mul(turned, self._swung(middle, stands, bone)))
        return self._posed(turned, angle)

    def _tip_led(self, upper: Turn) -> "MaHumanIkLimb.Pose":
        """The limb as its tip's effector leads it: the whole limb aimed so its tip stands
        toward the tip's place, its end drawn in with the tip (:meth:`_drawn`) and blended
        toward the end's own place; from there the tip's bone aims at its goal, which says
        where the end is asked to stand. The limb bends to that length, given as its end's
        reach gives, and stands its end that far from the upper joint and a bone's length from
        the goal; then the end aims its tip."""
        w, limb = self._w, self.limb
        reach, place = self._places[limb.tips]
        fk = self._posed(upper, self._bent)
        end = w.let("Vec", w.apply(self._bent_end, upper))
        tip = w.let("Vec", f"{end} + {w.apply(self._tip, fk.end)}")
        swing = self._aimed(tip, place, reach)
        goal = w.let("Vec", w.apply(tip, swing))
        w.set(goal, f"{goal} + ({place} - {goal}) * {reach}")
        drawn = w.let("Vec", f"{w.apply(end, swing)} * {self._drawn(f'mag({goal}) / max(mag({tip}), 1e-12)')}")
        if limb.effector in self._places:
            ends, asked = self._places[limb.effector]
            w.set(drawn, f"{drawn} + ({asked} - {drawn}) * {ends}")
        bone, length = w.let("Vec", f"{goal} - {drawn}"), w.let("float", f"mag({self._tip})")
        asks = w.let("Vec", f"{goal} - {bone} * ({length} / max(mag({bone}), 1e-12))")
        far = self._lands(w.let("float", f"mag({asks})"))
        angle = self._bend_to(far)
        turned = w.mul(upper, swing)
        turned = w.mul(turned, w.between(w.let("Vec", w.apply(self._end_at(angle), turned)), self._met(far, length, goal, asks)))
        turned = self._poled(turned, angle)
        held = w.mul(fk.end, w.transposed(self._hung(upper, fk.angle)))
        return self._tip_aimed(self.Pose(turned, angle, self._ended(w.mul(held, self._hung(turned, angle)))), goal)

    def _drawn(self, ratio: str) -> str:
        """The share of its FK length a limb's end is drawn in to as its tip is asked *ratio*
        as far away as it stood; whole at 1 and past it."""
        w = self._w
        near = w.let("float", f"min({ratio}, 1.0)")
        return w.let("float", f"{near} * ({near} * {near} - 1.2 * {near} + 1.2)")

    def _met(self, far: str, length: str, goal: str, side: str) -> str:
        """Where the end stands *far* from the upper joint and *length* from *goal*, on the
        side of the line to *goal* that *side* is on; on that line where it cannot be both."""
        w = self._w
        apart = w.let("float", f"max(mag({goal}), 1e-12)")
        line = w.let("Vec", f"{goal} / {apart}")
        along = w.let("float", f"clamp(({apart} * {apart} + {far} * {far} - {length} * {length}) / (2.0 * {apart}), -{far}, {far})")
        off = w.let("Vec", f"{side} - {line} * ({side} * {line})")
        return w.let("Vec", f"{line} * {along} + {off} * (sqrt(max({far} * {far} - {along} * {along}, 0.0)) / max(mag({off}), 1e-12))")

    def _tip_aimed(self, pose: "MaHumanIkLimb.Pose", goal: str) -> "MaHumanIkLimb.Pose":
        """*pose*, its end turned to aim its tip at *goal* as far as the tip reaches."""
        w = self._w
        tip = w.let("Vec", w.apply(self._tip, pose.end))
        left = w.let("Vec", f"{goal} - {w.apply(self._end_at(pose.angle), pose.upper)}")
        return pose._replace(end=w.mul(pose.end, self._aimed(tip, left, self._places[self.limb.tips][0])))

    def _poled(self, upper: Turn, angle: str) -> Turn:
        """*upper* swung about the line to the limb's end, its middle toward its own
        effector's place as far as that reaches."""
        if self.limb.bends not in self._places:
            return upper
        w = self._w
        reach, place = self._places[self.limb.bends]
        middle, end = w.let("Vec", w.apply(self._tmid, upper)), w.let("Vec", w.apply(self._end_at(angle), upper))
        return w.mul(upper, self._swung(end, middle, w.let("Vec", f"{middle} + ({place} - {middle}) * {reach}")))

    def _posed(self, upper: Turn, angle: str) -> "MaHumanIkLimb.Pose":
        """The limb's pose with its end as its control turns it on what it hangs on."""
        return self.Pose(upper, angle, self._ended(self._w.mul(self._lend, self._hung(upper, angle))))

    def _ended(self, end: Turn) -> Turn:
        """*end* turned toward its effector's turn as far as that reaches by turn."""
        asked = self._turns.get(self.limb.effector)
        return self._toward(end, *asked) if asked is not None else end

    def _share(self, reach: str, held: str) -> str:
        """The share a pose led by a *reach* takes of one another reach holds by *held*:
        whole at whole reach, or where nothing holds it."""
        return self._w.let("float", f"{reach} / ({reach} + {held} * (1.0 - {reach}))")

    def _between(self, one: "MaHumanIkLimb.Pose", other: "MaHumanIkLimb.Pose", share: str) -> "MaHumanIkLimb.Pose":
        """The pose *share* of the way from *one* to *other*: the upper's turn, the bend and
        the end's turn on what it hangs on, each blended."""
        w = self._w
        on = lambda pose: w.mul(pose.end, w.transposed(self._hung(pose.upper, pose.angle)))  # noqa: E731
        held = self._toward(on(one), share, on(other))
        upper, angle = self._toward(one.upper, share, other.upper), w.let("float", f"{one.angle} + ({other.angle} - {one.angle}) * {share}")
        return self.Pose(upper, angle, w.mul(held, self._hung(upper, angle)))

    def _take(self, into: "MaHumanIkLimb.Pose", pose: "MaHumanIkLimb.Pose") -> None:
        self._w.put(into.upper, pose.upper)
        self._w.set(into.angle, pose.angle)
        self._w.put(into.end, pose.end)

    def _rolled(self, middle: Turn, end: Turn) -> Turn:
        """The knee's turn *middle* with the share it takes of how far the foot's (*end*) twist
        about the shin, from the knee's, moved off its FK twist (measured on HumanIK's solve to
        0.013 deg over held-out partial reach)."""
        c, w = self.character, self._w
        shin = w.let("Vec", w.apply(self._tend, middle))
        w.set(shin, f"{shin} / max(mag({shin}), 1e-12)")

        def twist(foot: Turn) -> str:
            """The twist of *foot* from the knee's turn, about the shin."""
            v, s = w.quaternion(w.mul(w.transposed(middle), foot))
            return f"2.0 * atan2({v} * {shin}, {s})"

        roll = w.let("float", f"{twist(end)} - ({twist(w.mul(self._lend, middle))})")
        with w.when(f"{roll} >= {math.pi!r}"):
            w.set(roll, f"{roll} - {2.0 * math.pi!r}")
        with w.when(f"{roll} < {-math.pi!r}"):
            w.set(roll, f"{roll} + {2.0 * math.pi!r}")
        return w.mul(middle, w.about(shin, f"{float(c._knee_roll(self.limb.middle))!r} * {roll}"))

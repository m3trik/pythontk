# !/usr/bin/python
# coding=utf-8
"""What a HumanIK character's solve gives its skeleton, worked out from the file alone.

A character in a ``.ma`` is a network of the plug-in's nodes: where its controls stand
(``HIKFK2State``) and what its effectors reach for (``HIKEffector2State``) are solved
(``HIKSolverNode``) and written to each joint as its own channels (``HIKState2SK``). Maya
alone runs that solve. :class:`MaHumanIk` works out what it gives by the parts measured
against it: each joint where its control stands, by their rest offset; the knee and elbow
hinge, and each digit's (``MaHumanIkHinges``); the hips reaching toward their effector
(``MaHumanIkHips``); the spine turned by the chest's (``MaHumanIkSpine``); a chain's end
turning toward its own, the joints above it carrying a share (the head on its neck; a
clavicle aiming its shoulder; a toe's own turn: ``MaHumanIkEnd``); and each limb reaching for
every effector that turns it (its hand or foot, its elbow or knee, its shoulder or hip, a
leg's toe), with the knee's roll and the give near full extension (``MaHumanIkLimb``). What no
formula states is measured in Maya (``ma_humanik_measured.json.gz``). Each part turns joints
of its own; they solve one after another, top down. A character that asks for what was not
measured (a pull, a finger's effector reaching, the chest's end's by place or part way, a toe
part way while its knee reaches, floor contact or another setting no part reads, a joint no
control stands for) is not worked out, and the file's saved values stand.
"""

from __future__ import annotations

import gzip
import json
import math
import re
from pathlib import Path
from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from pythontk.core_utils.engines.rig_graph.rig_program import RigProgram
from pythontk.file_utils.ma_file.ma_math import Matrix, MaMatrix
from pythontk.file_utils.ma_file.ma_humanik_end import MaHumanIkEnd
from pythontk.file_utils.ma_file.ma_humanik_hinges import MaHumanIkHinges
from pythontk.file_utils.ma_file.ma_humanik_hips import MaHumanIkHips
from pythontk.file_utils.ma_file.ma_humanik_limb import MaHumanIkLimb
from pythontk.file_utils.ma_file.ma_humanik_program import MaHumanIkProgram
from pythontk.file_utils.ma_file.ma_humanik_spine import MaHumanIkSpine
from pythontk.file_utils.ma_file.ma_text import MaNodeTypes


class _MaHumanIkInternal:
    """What :class:`MaHumanIk` reads its network by, and the sum of two places."""

    @staticmethod
    def _add(a: Sequence[float], b: Sequence[float]) -> List[float]:
        return [x + y for x, y in zip(a, b)]

    #: The nodes whose own values the record states (``MaRigReading``: its definition, its
    #: settings).
    OWN_BY_RECORD: Tuple[str, ...] = ("HIKCharacterNode", "HIKProperty2State")
    #: The groups HumanIK keys a character's controls by, when Maya's option makes them
    #: (``hikCreateKeyingGroups``): wired to its members, never to its solver.
    KEYING = "keyingGroup"
    #: The node HumanIK links each member to by its ``ch`` plug, and the member's kind.
    LINKS = {"HIKCharacterNode": "joint", "HIKControlSetNode": "control"}
    #: The channels a lock of which crosses as the other app's own: HumanIK's locks on
    #: them are the scene's, never the network's.
    CHANNELS = frozenset(f"{what}{axis}" for what in "trs" for axis in ("", "x", "y", "z"))
    FLAGS_ONLY = re.compile(r'^setAttr(?: -(?:l|k|cb) (?:on|off|yes|no|true|false))+ "\.(\w+)"$')
    SIZE = re.compile(r"^setAttr -s \d+ ")
    LISTED = re.compile(r"\[\d+\]$")


    @staticmethod
    def _said(node: Any) -> List[str]:
        """What the file says of *node*, each statement as written, less its id."""
        return [line.strip().rstrip(";").strip() for line in node.text if not line.strip().startswith("rename -uid")]

    @classmethod
    def _cached(cls, statement: str, end: str, wired_out: Set[Tuple[str, str]]) -> bool:
        """Whether *statement* only sizes a list, sets a matrix (a HumanIK node takes one only
        by a wire, so one it holds it worked out), or sets a plug the network wires out of:
        what HumanIK works out and the file caches."""
        if cls.SIZE.match(statement) or ' -type "matrix" ' in statement:
            return True
        plug = re.search(r'"\.([^"\[]+)', statement)
        return bool(plug) and (end, plug.group(1)) in wired_out

    @classmethod
    def _member_said(cls, node: Any, member: str) -> List[str]:
        """What HumanIK says of a member: the attribute it links it by, and, of a control or
        an effector (what it makes), the flags it sets on what no other app has a channel
        for. A joint is the scene's own: characterizing one adds its link and nothing else
        (measured), so what a skeleton's maker or a skin set on it is not HumanIK's."""
        out = []
        joint = member.startswith("joint:")
        for statement in cls._said(node):
            if statement.startswith("addAttr"):
                if not joint or ' -sn "ch" ' in statement:
                    out.append(statement)
            elif not joint:
                flags = cls.FLAGS_ONLY.match(statement)
                if flags and not (" -l " in f" {statement} " and flags.group(1) in cls.CHANNELS):
                    out.append(statement)
        return out


class MaHumanIk(_MaHumanIkInternal):
    """One character's solve, at the frame *values* (``MaEval``) stands at."""

    #: The node that solves a character.
    SOLVER = "HIKSolverNode"
    #: Each limb (``MaHumanIkLimb.Limb``): its joints' roles, and the effectors that turn
    #: them.
    LIMBS: Tuple[MaHumanIkLimb.Limb, ...] = (
        MaHumanIkLimb.Limb("LeftArm", "LeftForeArm", "LeftHand", "LeftWristEffector", "LeftElbowEffector", "LeftShoulderEffector"),
        MaHumanIkLimb.Limb("RightArm", "RightForeArm", "RightHand", "RightWristEffector", "RightElbowEffector", "RightShoulderEffector"),
        MaHumanIkLimb.Limb("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftAnkleEffector", "LeftKneeEffector", "LeftHipEffector", "LeftFootEffector", "LeftToeBase"),
        MaHumanIkLimb.Limb("RightUpLeg", "RightLeg", "RightFoot", "RightAnkleEffector", "RightKneeEffector", "RightHipEffector", "RightFootEffector", "RightToeBase"),
    )
    #: The node types HumanIK makes every control and effector of, each resting aligned
    #: with what holds it and turning about its own orient: its rotate axis undoes its joint
    #: orient (measured, 2026-12-20: every one of three characters', a skeleton re-oriented
    #: and posed before its control rig was made among them). A format with no rotate axis
    #: states it from this.
    ALIGNED: Tuple[str, ...] = ("hikFKJoint", "hikIKEffector")
    #: The effector that carries the hips, which rests between the two up-legs.
    HIPS = "HipsEffector"
    #: Each chain's end that turns toward its effector (``MaHumanIkEnd.End``), as measured on
    #: HumanIK's own solve: the head, each neck joint a share of its turn,
    #: aimed by place over one; a shoulder aimed by its clavicle (its turn its arm's); a toe
    #: turned (its place its leg's).
    ENDS: Tuple[MaHumanIkEnd.End, ...] = (
        MaHumanIkEnd.End("HeadEffector", ("Neck",) + tuple(f"Neck{i}" for i in range(1, 10)), "Neck", "Head"),
    ) + tuple(
        end
        for side in ("Left", "Right")
        for end in (
            MaHumanIkEnd.End(f"{side}ShoulderEffector", (), f"{side}Shoulder", f"{side}Arm", turns=False),
            MaHumanIkEnd.End(f"{side}FootEffector", (), "", f"{side}ToeBase"),
        )
    )
    #: The joint that takes the hips' place alone, its turn its parent's.
    HIPS_PLACE = "HipsTranslation"
    #: The role whose control hangs under the hips' and carries the body above them: as
    #: the hips reach, it turns by a weight of its own (``MaHumanIkHips``).
    BODY = "Spine"
    #: The properties that move where the hips sit on their effector, and that set how
    #: many times the solver iterates (each a ``HIKProperty2State`` plug, ``X/Y/Z`` after
    #: the first).
    HIPS_OFFSET, PULLS = "HipsTOffset", "PullIterationCount"
    #: The share of the foot's roll about the shin each knee takes, by the property that
    #: sets it, and its value where the character has none.
    KNEE_ROLL = {"LeftLeg": "leftKneeRoll", "RightLeg": "rightKneeRoll"}
    KNEE_ROLL_DEFAULT = 0.6
    #: The settings that turn a character's joints and that no part reads: each must stand as
    #: HumanIK makes it (:meth:`unread`). Measured: each number, switch and choice of the
    #: node (``HIKProperty2State``) set otherwise, one at a time, on four characters.
    UNREAD: Tuple[str, ...] = (
        "FloorContact", "HandFloorContact", "FootFingerContact", "HandFingerContact", "FingerSolving",
        "Mirror", "HipsTranslationMode", "RollExtractionMode", "ShoulderCorrection",
        "CollarStiffnessX", "CollarStiffnessY", "CollarStiffnessZ",
        "RealisticLeftKneeSolving", "RealisticRightKneeSolving",
        "LeftKneeKillPitch", "RightKneeKillPitch", "LeftElbowKillPitch", "RightElbowKillPitch",
        "LeftLegMaxExtensionAngle", "RightLegMaxExtensionAngle", "LeftArmMaxExtensionAngle", "RightArmMaxExtensionAngle",
        "leftHipRoll", "rightHipRoll", "leftShoulderRoll", "rightShoulderRoll", "leftElbowRoll", "rightElbowRoll",
    )  # fmt: skip
    #: The property that sets how far a middle joint resists full extension, before the
    #: joint it names (``LeftKnee``): its give is by its product with that joint's
    #: effector's stiffness (:meth:`landed`).
    RESIST = "CtrlResistMaximumExtension"
    #: The limbs' middle joints (knees, elbows), each bent one way only: its control's own
    #: turn, the last of its angles in xyz, whatever the control's rotate order, kept at 0 or
    #: more (measured exact).
    MIDDLES = frozenset(limb[1] for limb in LIMBS)
    #: The cosine of a middle joint's middle angle at or under which HumanIK splits its turn
    #: as locked (the last angle 0: nothing to keep from bending back). Measured: past 89.82
    #: degrees on an elbow, 89.84 on a knee; between, its own float noise splits it either way.
    GIMBAL = 0.0029
    #: The FK bend of a middle joint (degrees) up to which it bends on about its hinge as
    #: it reaches, and from which about the normal of its FK bend's plane; between, its
    #: axis leans from the one to the other by a smoothstep over the bend's cosine
    #: (``MaHumanIkLimb._reach``).
    HINGE_KEPT_TO, PLANE_KEPT_FROM = 15.0, 30.0

    #: HumanIK's network as Maya's own commands build it, each node by the role it plays
    #: (harvested in Maya, from what its own commands make): what a file that states a character holds.
    NETWORK_PATH = str(Path(__file__).with_name("ma_humanik_network.json.gz"))
    #: What HumanIK's solve was measured to where no formula states it, harvested in Maya
    #: with the network: the give near full extension (:meth:`give_table`), the hips'
    #: reach (:meth:`hips_tables`) and the digits' hinges (:meth:`hinges`); and the version
    #: of its shape.
    MEASURED_PATH = str(Path(__file__).with_name("ma_humanik_measured.json.gz"))
    MEASURED_VERSION = 5

    _measured: Optional[Dict[str, Any]] = None
    _network: Optional[Dict[str, Any]] = None

    def __init__(self, values: Any, node: Any):
        """
        Parameters:
            values: The file's ``MaEval``.
            node: The character's ``HIKState2SK``.
        """
        self.values, self.scene, self.node = values, values.scene, node
        nodes = self.scene.nodes
        def ends(at, tail):
            return {plug[: -len(tail)]: nodes[end] for plug, (end, _out) in at.sources.items() if plug.endswith(tail)}
        self.joints = ends(node, "PGX")
        self.solver = self._source(node, "InputCharacterState")
        fk = self._source(self.solver, "InputCharacterState") if self._is(self.solver, self.SOLVER) else None
        self.controls = ends(fk, "GX") if fk is not None else {}
        state = self._source(self.solver, "InputEffectorState") if self.solver is not None else None
        if state is not None and state.type == "HIKPinning2State":
            state = self._source(state, "InputEffectorState")
        self.state = state
        self.effectors = ends(state, "GX[0]") if state is not None else {}
        self.definition = self._source(node, "InputCharacterDefinition")
        self.properties = self._source(self.solver, "InputPropertySetState") if self.solver is not None else None
        self._order: Optional[List[str]] = None
        self._parents: Optional[Dict[str, Optional[str]]] = None

    # ------------------------------------------------------------------ the whole
    @classmethod
    def of(cls, values: Any, node: Any) -> Dict[str, Any]:
        """What *node*, a character's ``HIKState2SK``, gives each joint at the frame
        *values* stands at: ``{"<Role>Tx": value, ...}``, its compounds too; ``{}`` where
        its solve is one not worked out here."""
        character = cls(values, node)
        return character.outputs() if character.solves() else {}

    #: The plug of a joint that ties it to the role its character's definition gives it.
    TIED = ("ch", "Character")

    @classmethod
    def stances(cls, values: Any, definition: Any) -> Dict[int, Matrix]:
        """``{joint id: its world at the stance}`` of each joint a character's definition
        (``HIKCharacterNode``) gives a role: where the skeleton stood when it was
        characterized, as a skin's bind pose states where one stood when it was bound."""
        nodes = values.scene.nodes
        return {
            end: cls._stood(values, definition, role)
            for role, (end, out) in definition.sources.items()
            if out in cls.TIED and end in nodes and values.scene.is_a(nodes[end], "joint")
        }

    #: How a joint of a character moves (:meth:`driven_by`): by its control's own turn, by
    #: the program of the part it is in (a limb's, ``MaHumanIkLimb``; the hips',
    #: ``MaHumanIkHips``; the spine's, ``MaHumanIkSpine``; a chain's end and its carriers',
    #: ``MaHumanIkEnd``; a hand's or a foot's hinges, ``MaHumanIkHinges``), or as the solve
    #: plays it.
    CONTROL, PROGRAM, SOLVE = "control", "program", "solve"

    @classmethod
    def driven_by(cls, roles: Iterable[str], controlled: Collection[str], reaching: Mapping[str, Iterable[Sequence[float]]], settings: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
        """How each of *roles* (a character's joints, by the words HumanIK names them with)
        moves, where *controlled* are the roles a control stands for, *reaching* is
        ``{effector: each (reach, turn reach, pull) it takes over the frames}`` (one it does
        not name reaches nothing) and *settings* the solver's, by their plugs (one it does not
        name stands as HumanIK makes it): :attr:`CONTROL` where no effector moves it (HumanIK's FK:
        the joint turns as its control does, on what it hangs from as solved; the joint
        that takes the hips' place stands where their control does); :attr:`PROGRAM` for
        the hips, that joint and the body (:attr:`BODY`) where the hips' effector reaches on
        a frame, for the spine where the chest's do while the hips hold (``MaHumanIkSpine``),
        for a limb where an effector that turns it does, by place or by turn, whole or part way
        (:attr:`LIMBS`, ``MaHumanIkLimb.Limb.reached``), for the joints a chain's end's effector
        turns (:attr:`ENDS`, ``MaHumanIkEnd.writes_of``), and for each hinged joint
        (:meth:`hinged`) a control stands for that no other part turns (their solves stated:
        ``MaHumanIkHips``, ``MaHumanIkSpine``, ``MaHumanIkLimb``, ``MaHumanIkEnd``,
        ``MaHumanIkHinges``); else :attr:`SOLVE`: a part whose joints a control does not each
        stand for; one a reach of which is not stated (the head by place over several neck
        joints; a toe's place part way with its knee's, ``MaHumanIkLimb.Limb.stated``; the
        chest's end by place or part way, ``MaHumanIkSpine.stated``); a joint no control stands
        for; and every joint where an effector pulls (:meth:`pulls`), one with no measured rule
        reaches, a chest's does while the hips give way (``MaHumanIkSpine.holds``) or a setting
        no part reads is set (:meth:`unread`).
        """
        taken = {name: [tuple(float(v) for v in step) for step in steps] for name, steps in reaching.items()}
        by = {name: (any(step[0] for step in steps), any(step[1] for step in steps)) for name, steps in taken.items()}
        by = {name: moves for name, moves in by.items() if any(moves)}
        if cls.unread(settings or {}) or not cls.measured_effectors().issuperset(by):
            return dict.fromkeys(roles, cls.SOLVE)
        if any(cls.pulls(name, reach, pull) for name, steps in taken.items() for reach, _turn, pull in steps):
            return dict.fromkeys(roles, cls.SOLVE)
        how = {role: cls.CONTROL if role in controlled else cls.SOLVE for role in roles}
        if cls.HIPS_PLACE in how:
            how[cls.HIPS_PLACE] = how.get("Hips", cls.SOLVE)
        # each part's joints, and the roles whose controls its solve reads (``None``: not stated)
        parts: List[Tuple[Sequence[str], Optional[Sequence[str]]]] = []
        if cls.HIPS in by:
            parts.append((("Hips", cls.HIPS_PLACE, cls.BODY), ("Hips", cls.BODY)))
        chest = MaHumanIkSpine.reached(by)
        if chest:
            if not MaHumanIkSpine.holds(chest, taken.get(cls.HIPS, ())):
                return dict.fromkeys(roles, cls.SOLVE)
            spine = MaHumanIkSpine.turned(how, chest)
            parts.append((spine, ["Hips", *spine] if MaHumanIkSpine.stated(taken.get(MaHumanIkSpine.END, ())) else None))
        for end in cls.ENDS:
            if end.effector not in by:
                continue
            chain = MaHumanIkEnd.chain_of(how, end)
            if chain is None:  # reaching with no chain its solve is stated for
                return dict.fromkeys(roles, cls.SOLVE)
            writes = MaHumanIkEnd.writes_of(chain, end, *by[end.effector])
            parts.append((chain, None) if writes is None else (writes, chain))
        for limb in cls.LIMBS:
            reached = limb.reached(by)
            if reached:
                stated = limb.stated({name: [step[0] for step in taken[name]] for name in reached})
                parts.append((limb.joints, limb.reads(reached) if stated else None))
        stand = {role for role in how if role in controlled}
        for writes, needs in parts:
            word = cls.PROGRAM if needs is not None and stand.issuperset(needs) else cls.SOLVE
            how.update((role, word) for role in writes if role in how)
        for hinged in cls.hinged(list(how), controlled).values():  # a hinge reads its controls alone
            how.update((role, cls.PROGRAM) for role in hinged if how.get(role) == cls.CONTROL)
        # a middle joint whose upper turns otherwise: no hinge stated on it, its keys play
        how.update((role, cls.SOLVE) for role in cls.MIDDLES if how.get(role) == cls.CONTROL)
        return how

    @classmethod
    def pulls(cls, effector: str, reach: float, pull: float) -> bool:
        """Whether *effector* drags the body toward it, a solve no measured rule states: one
        that *pull*s and reaches by place. Measured (Maya 2025, a character's every
        effector): the pull of one that does not reach, or by turn alone, moves nothing, and
        the hips' only holds them against the others'."""
        return pull > 0.0 and reach > 0.0 and effector != cls.HIPS

    @classmethod
    def ends(cls) -> Dict[str, MaHumanIkEnd.End]:
        """``{effector: its entry of :attr:`ENDS`}``."""
        return {end.effector: end for end in cls.ENDS}

    @classmethod
    def measured_effectors(cls) -> Set[str]:
        """The effectors whose reach is worked out here: the hips', the chest's
        (``MaHumanIkSpine``), each chain's end's (:attr:`ENDS`), and those that turn a limb
        (:attr:`LIMBS`)."""
        chest = (MaHumanIkSpine.ORIGIN, MaHumanIkSpine.END)
        return {cls.HIPS, *chest, *cls.ends(), *(name for limb in cls.LIMBS for name in limb.effectors)}

    @classmethod
    def unread(cls, settings: Mapping[str, Any]) -> List[str]:
        """Those of *settings*, a solver's by their plugs, that turn its character's joints as
        no part here does (:attr:`UNREAD`): set otherwise than HumanIK makes them."""
        return [plug for plug in cls.UNREAD if plug in settings and float(settings[plug]) != cls.property_default(plug)]

    @classmethod
    def hinged(cls, roles: Iterable[str], controlled: Iterable[str]) -> Dict[str, List[str]]:
        """``{part: its roles}``: each joint of a character of *roles* that bends one way
        (``MaHumanIkHinges``) where *controlled* stand for a control, by the part whose
        program writes it: a limb's middle joint (:attr:`MIDDLES`) whose upper's control
        stands too, its own part; and a digit's (:meth:`hinges`) whose parent's control
        stands too and whose child the character defines (measured: with either role
        undefined, the joint turns freely), its hand's or foot's."""
        roles, controlled = set(roles), set(controlled)
        out: Dict[str, List[str]] = {}
        for upper, middle, *_rest in cls.LIMBS:
            if middle in controlled and upper in controlled:
                out[middle] = [middle]
        for role, hinge in cls.hinges().items():
            if role in controlled and hinge["parent"] in controlled and hinge["child"] in roles:
                out.setdefault(hinge["part"], []).append(role)
        return out

    @classmethod
    def hinge_parent(cls, role: str) -> str:
        """The role whose joint the hinged joint *role* bends on (:meth:`hinged`)."""
        upper = next((limb[0] for limb in cls.LIMBS if limb[1] == role), None)
        return upper or cls.hinges()[role]["parent"]

    def solves(self) -> bool:
        """Whether this character's solve is one worked out here."""
        if not self._is(self.solver, self.SOLVER) or not self.controls or self.definition is None:
            return False
        if any(role not in self.controls and role != self.HIPS_PLACE for role in self.joints):
            return False  # a joint no control stands for (a roll joint): not measured
        if self.unread({plug: self._property(plug) for plug in self.UNREAD}):
            return False  # floor contact, or another setting no part reads: not measured
        reaches = self._reaching()
        if not self.measured_effectors().issuperset(reaches):
            return False  # another effector reaching: not measured
        if any(self.pulls(name, self._reach(name)[0], self._number(self.state, f"{name}Pull")) for name in reaches):
            return False
        if not all(limb.stated({name: [self._reach(name)[0]] for name in reaches}) for limb in self.LIMBS):
            return False
        chest = MaHumanIkSpine.reached(reaches)
        if chest and not (MaHumanIkSpine.holds(chest, [self._reach(self.HIPS)]) and MaHumanIkSpine.stated([self._reach(MaHumanIkSpine.END)])):
            return False
        return all(program is not None for program in self._programs(reaches) + self._hinge_programs())  # each as its solve is stated for

    def _reaching(self) -> Dict[str, Tuple[bool, bool]]:
        """``{effector: (by place, by turn)}`` of each that reaches at this frame."""
        by = {name: tuple(reach > 0.0 for reach in self._reach(name)) for name in self.effectors}
        return {name: moves for name, moves in by.items() if any(moves)}

    def _programs(self, reaches: Mapping[str, Tuple[bool, bool]]) -> List[Optional[MaHumanIkProgram]]:
        """Each part an effector turns, where they reach as *reaches* says (:meth:`_reaching`: at
        a frame, or at any of a file's), written; ``None`` for one that is not as its solve is
        stated for."""
        chest = MaHumanIkSpine.reached(reaches)
        out: List[Optional[MaHumanIkProgram]] = [MaHumanIkHips.of(self, body_too=not chest)] if self.HIPS in reaches else []
        if chest:
            out.append(MaHumanIkSpine.of(self, chest))
        for limb in self.LIMBS:
            reached = limb.reached(reaches)
            if reached:
                out.append(MaHumanIkLimb.of(self, limb, reached))
        return out + [MaHumanIkEnd.of(self, end, reaches[end.effector]) for end in self.ENDS if end.effector in reaches]

    def _hinge_programs(self) -> List[Optional[MaHumanIkHinges]]:
        """Each part's hinged digits (:meth:`hinges`), written; ``None`` for a part whose
        digits are not as their solve is stated for."""
        parts = self.hinged(list(self.joints), list(self.controls))
        return [MaHumanIkHinges.of(self, part, roles) for part, roles in parts.items()]

    def outputs(self) -> Dict[str, Any]:
        """``{"<Role>Tx": ..., "<Role>R": (x, y, z), ...}``: each joint's own channels, its
        turn in radians, by its joint orient, rotate axis and rotate order. A joint whose
        place no part writes stands where its bone puts it (``_bone``), exactly: only
        the joint that takes the hips' place moves (each other's place worked back from the
        solved worlds would carry their products' rounding as motion). Its scale is what it has
        of its size (:meth:`_sized_as`) beyond what it takes of what it hangs under."""
        worlds, out = self.pose(), {}
        roles, scales = {joint.id: role for role, joint in self.joints.items()}, {}

        def scale(role: str) -> float:
            if role not in scales:
                joint, own = self.joints[role], self._size(worlds[role])
                over = roles.get(joint.parents[0]) if joint.parents else None
                if joint.parents:
                    own /= self._size(self._above(joint, worlds))
                if over in worlds and self.values.keeps_scale(joint):
                    own *= scale(over)
                scales[role] = 1.0 if abs(own - 1.0) < 1e-9 else own  # no more than rounding
            return scales[role]

        placed = self.HIPS_PLACE if self.HIPS_PLACE in self.joints else "Hips"
        for role, joint in self.joints.items():
            world = worlds.get(role)
            if world is None:
                continue
            above = self._above(joint, worlds)
            local = MaMatrix.mul(world, MaMatrix.inverse(above)) if above is not None else world
            if role != placed:
                local = self._at(local, self._bone(joint))
            values = self.values
            ra, jo = MaMatrix.rotation(values.three(joint, "rotateAxis")), MaMatrix.rotation(values.three(joint, "jointOrient"))
            turn = MaMatrix.euler(MaMatrix.product(MaMatrix.inverse(ra), self._turn(local), MaMatrix.inverse(jo)), int(values.number(joint, "rotateOrder")))
            for word, three in (("T", local[12:15]), ("R", turn), ("S", (scale(role),) * 3)):
                out[f"{role}{word}"] = tuple(three)
                out.update((f"{role}{word}{axis}", float(v)) for axis, v in zip("xyz", three))
        return out

    # ------------------------------------------------------------------ the solve
    def pose(self) -> Dict[str, Matrix]:
        """``{role: its joint's world matrix}``, solved."""
        values = self.values
        order = self._ordered()
        held = {role: values.world(control) for role, control in self.controls.items()}
        rest: Dict[str, Matrix] = {}
        local: Dict[str, Matrix] = {}
        for role in order:
            above = self._control_above(role)
            ra, jo = self._frame(self.controls[role])
            rest[role] = MaMatrix.product(ra, jo, rest[above]) if above else MaMatrix.product(ra, jo)
            own = MaMatrix.mul(held[role], MaMatrix.inverse(held[above])) if above else held[role]
            if role in self.MIDDLES:  # a knee or an elbow bends one way only
                a, b, c = MaMatrix.euler(MaMatrix.product(MaMatrix.inverse(ra), self._turn(own), MaMatrix.inverse(jo)), 0, self.GIMBAL)
                own = self._at(MaMatrix.product(ra, MaMatrix.rotation([a, b, max(c, 0.0)], 0), jo), own[12:15])
            local[role] = own
        solved: Dict[str, Matrix] = {}
        self._ride(order, local, solved)
        stance = {role: self._stance(role) for role in self.joints}
        def offset(role):
            return MaMatrix.mul(self._turn(stance[role]), MaMatrix.inverse(rest[role]))
        programs = [program for program in self._programs(self._reaching()) + self._hinge_programs() if program is not None and program.part not in self.MIDDLES]  # a middle: bent one way above
        for program in self._in_order(programs, order):
            self._solve(program, order, local, offset, solved)
        worlds = {}
        for role in self.joints:
            if role in solved:
                worlds[role] = MaMatrix.mul(offset(role), solved[role])
        if self.HIPS_PLACE in self.joints and "Hips" in worlds:
            above = self._above(self.joints[self.HIPS_PLACE], worlds)
            worlds[self.HIPS_PLACE] = self._at(self._sized_as("Hips", above or MaMatrix.IDENTITY), worlds["Hips"][12:15])
        return worlds

    def _in_order(self, programs: List[Any], order: Sequence[str]) -> List[Any]:
        """*programs* in the order they solve: top down, by the highest joint each turns
        (the hips first, a clavicle before its arm, a hand before its digits, a foot before
        its toe: each reaches from where the parts above put it, and rides what hangs under
        it on)."""
        rank = {role: k for k, role in enumerate(order)}
        roles = {id(joint): role for role, joint in self.joints.items()}
        return sorted(programs, key=lambda program: min((rank.get(roles.get(id(joint), ""), len(rank)) for joint, _plug in program.writes), default=len(rank)))

    def _solve(self, program: Any, order: Sequence[str], local: Dict[str, Matrix], offset: Any, solved: Dict[str, Matrix]) -> None:
        """Solve a part by its program (``MaHumanIkProgram``): each input read off the
        scene as solved so far, each joint it writes set as it gives on what the joint
        hangs under, and what hangs under those ridden on. A channel it does not write is
        stated, never read back off the joint: the solve is what moves the joint, so the
        scene's value is this solve's own, still being worked out."""
        values, roles = self.values, {id(joint): role for role, joint in self.joints.items()}
        placed: Dict[int, Matrix] = {}  # a joint it writes that no control stands for

        def world(node: Any) -> Matrix:
            if id(node) in placed:
                return placed[id(node)]
            role = roles.get(id(node))
            return MaMatrix.mul(offset(role), solved[role]) if role in solved else values.world(node)

        feed: Dict[int, float] = {}
        places: Dict[Tuple[int, int], Tuple[List[float], Matrix]] = {}
        for k, read in enumerate(program.inputs):
            if read.get("measure") != "place":
                feed[k] = values.number(read["node"], read["plug"])
                continue
            key = (id(read["node"]), id(read["space"]))
            if key not in places:
                m = world(read["node"])
                if read["space"] is not None:
                    m = MaMatrix.mul(m, MaMatrix.inverse(world(read["space"])))
                places[key] = (MaMatrix.quaternion(self._whole(m)), m)
            q, m = places[key]
            part = read["part"]
            feed[k] = q["xyzw".index(part[1])] if part[0] == "q" else self._size(m) if part == "sx" else m[12 + "xyz".index(part[1])]
        got = RigProgram.run(program.text, feed, tables=program.tables)
        written: Dict[int, Dict[str, List[Optional[float]]]] = {}
        for k, (joint, plug) in enumerate(program.writes):
            written.setdefault(id(joint), {}).setdefault(plug[:-1], [None] * 3)["XYZ".index(plug[-1])] = got[k]
        nodes = {id(joint): joint for joint, _plug in program.writes}
        for key, channels in written.items():  # in the order written: each after what it hangs under
            joint = nodes[key]
            above_world = world(self.scene.nodes[joint.parents[0]]) if joint.parents else MaMatrix.IDENTITY
            on = self._turn(above_world)
            if "rotate" in channels:
                ra, jo = self._frame(joint)
                angles = [math.radians(v) for v in channels["rotate"]]
                turn = MaMatrix.product(ra, MaMatrix.rotation(angles, int(values.number(joint, "rotateOrder"))), jo, on)
            else:  # placed, not turned (the hips' holder): it turns as what it hangs under (:meth:`pose`)
                turn = on
            role = roles.get(key)
            turn = self._sized_as(role, turn)
            under_written = bool(joint.parents) and id(self.scene.nodes[joint.parents[0]]) in written
            if "translate" in channels:
                place = self._add(MaMatrix.vector(channels["translate"], above_world), above_world[12:15])
            elif self._control_above(role) and not under_written:  # where its control's place rides the control above, as solved
                above = self._control_above(role)
                place = self._add(MaMatrix.vector(local[role][12:15], self._turn(solved[above])), solved[above][12:15])
            else:  # where its stance holds it on what it hangs under, as solved (or as written): a bone keeps its length
                place = self._add(MaMatrix.vector(self._bone(joint), on), above_world[12:15])
            if role in self.controls:
                solved[role] = self._at(MaMatrix.mul(MaMatrix.inverse(offset(role)), turn), place)
            else:
                placed[key] = self._at(turn, place)
        done = {roles[key] for key in written if roles.get(key) in self.controls}
        under = {role for top in done for role in self._below(top, order)} - done
        self._ride([role for role in order if role in under], local, solved)

    def _sized_as(self, role: Optional[str], turn: Matrix) -> Matrix:
        """*turn* at the size *role*'s joint stands at: its control's, the hips' for one that has
        none and stands where they do. Maya holds each of a character's joints so (measured)."""
        by = self._size(self.values.world(self.controls.get(role) or self.controls["Hips"])) / self._size(turn)
        return self._turn(turn) if abs(by - 1.0) < 1e-9 else [*(v * by for v in self._turn(turn)[:12]), 0.0, 0.0, 0.0, 1.0]

    @staticmethod
    def _size(m: Sequence[float]) -> float:
        return math.sqrt(sum(v * v for v in m[:3]))

    @staticmethod
    def _whole(m: Sequence[float]) -> Matrix:
        """*m*'s turn, each row made whole (a scale undone)."""
        rows = [m[4 * r : 4 * r + 3] for r in range(3)]
        rows = [[v / (math.sqrt(sum(x * x for x in row)) or 1.0) for v in row] for row in rows]
        return [*rows[0], 0.0, *rows[1], 0.0, *rows[2], 0.0, 0.0, 0.0, 0.0, 1.0]

    @classmethod
    def landed(cls, fk: float, ik: float, product: float, table: Optional[Mapping[str, Any]] = None) -> float:
        """The bend (degrees) a middle joint lands at as its limb reaches in full: its FK
        bend *fk* (0 or more) given up for the bend *ik* its reach alone needs (0 at or
        past full reach) as HumanIK gives near full extension, by the *product* of the
        joint's resist to full extension and its effector's stiffness (none at 0). Measured
        in Maya: the give is ``W = exp(-G)``, ``G`` a table of the product and ``fk + ik``
        (:meth:`give_table`; the leg's and the arm's alike); it lands at
        ``ik + (fk - ik) W``."""
        if product <= 0.0:
            return ik
        return ik + (fk - ik) * math.exp(-RigProgram.lookup(table or cls.give_table(), product, fk + ik))

    @classmethod
    def give_table(cls) -> Dict[str, Any]:
        """The measured give (:meth:`landed`) as a table a program reads
        (:meth:`RigProgram.lookup`): its axes, named in ``named``, are the product and the
        sum of the bends."""
        return cls._measured_data()["give"]

    @classmethod
    def hips_tables(cls, pulls: int) -> List[Dict[str, Any]]:
        """The hips' reach as measured with the solver iterating *pulls* times (0 to 30;
        HumanIK rounds a count between, ties to even): three series a program reads
        (:meth:`RigProgram.lookup`), each the share ``g`` of a weight ``w = x + x (1 - x) g``
        that is 0 at no reach and 1 at whole reach ``x``: the hips' turn and the body's
        (axes, in ``named``: the hips' effector's stiffness, the angle between the hips' FK
        turn and the turn the effector gives them in degrees, the turn reach) and the
        effector's frame's place (the reach)."""
        hips = cls._measured_data()["hips"]
        held = hips["pulls"][min(max(int(pulls), 0), len(hips["pulls"]) - 1)]
        return [dict(held[part], named=list(hips["named"][part])) for part in ("turn", "body", "place")]

    @classmethod
    def hinges(cls) -> Dict[str, Dict[str, Any]]:
        """``{role: {"axis", "parent", "child", "part"}}``: each joint HumanIK's FK bends
        one way (``MaHumanIkHinges``), measured in Maya: the axis it turns back about, one
        of the character's own at its stance (``[x, y, z]``); the roles of its parent and
        its child, which the character must define for it to bend one way; and the part
        whose program writes it (the hand or foot it is on)."""
        return cls._measured_data()["hinges"]["roles"]

    @classmethod
    def _measured_data(cls) -> Dict[str, Any]:
        if cls._measured is None:
            with gzip.open(cls.MEASURED_PATH, "rt", encoding="utf-8") as fh:
                cls._measured = json.load(fh)
        return cls._measured

    def seat(self) -> Matrix:
        """Where the hips sit in their effector's frame, in their control's terms: the hips
        at their stance in the frame the effector rests in, between the up-legs (HumanIK
        holds this as the effector carries them: measured exact)."""
        between = [0.5 * (p + q) for p, q in zip(self._stance("LeftUpLeg")[12:15], self._stance("RightUpLeg")[12:15])]
        hips = self._at(self._rest("Hips"), self._stance("Hips")[12:15])
        return MaMatrix.mul(hips, MaMatrix.inverse(self._rested(self.HIPS, between)))

    def _property(self, plug: str) -> float:
        """The character's property *plug*: its properties node's, else its default."""
        return self._number(self.properties, plug, self.property_default(plug))

    @staticmethod
    def property_default(plug: str) -> float:
        """A character's property *plug* where it has none (``HIKProperty2State``'s own)."""
        return float(MaNodeTypes.get().rows("HIKProperty2State")[plug][4])

    @classmethod
    def resist_plug(cls, stiff: str) -> str:
        """The property of a character's properties node that sets how far the middle joint
        whose effector is *stiff* (``LeftKneeEffector``) resists full extension."""
        return cls.RESIST + stiff[: -len("Effector")]

    @classmethod
    def network(cls, roles: Optional[Collection[str]] = None, keying: bool = True) -> Dict[str, Any]:
        """HumanIK's network for a character it solves from its control rig, harvested
        from Maya's own commands (:attr:`NETWORK_PATH`), as :meth:`network_of` states one:
        ``nodes`` (each ``{"key", "type", "said"}``, ``{c}`` its character's
        name), ``members`` (what HumanIK says of each ``"<joint|control|effector>:<role>"``)
        and ``wires`` (``[from, plug, to, plug, words]``, an end ``net:<key>`` or a member;
        ``name[#]`` the next place of a list). With *roles*, a character of only those
        members: wired as this one, restricted to its own; without *keying*, one with no
        keying groups (``maya``: the Maya it was harvested in)."""
        if cls._network is None:
            with gzip.open(cls.NETWORK_PATH, "rt", encoding="utf-8") as fh:
                cls._network = json.load(fh)
        whole = cls._network
        if roles is None and keying:
            return whole
        kept = set(whole["members"] if roles is None else roles)
        nodes = [node for node in whole["nodes"] if keying or node["type"] != cls.KEYING]
        ends = {f"net:{node['key']}" for node in nodes} | kept
        return {
            **whole,
            "nodes": nodes,
            "members": {member: said for member, said in whole["members"].items() if member in kept},
            "wires": [wire for wire in whole["wires"] if wire[0] in ends and wire[2] in ends],
        }

    @classmethod
    def network_of(cls, scene: Any) -> Dict[str, Any]:
        """The network of the first character *scene* (a ``MaText``) holds, in
        :meth:`network`'s terms: its nodes are HumanIK's wired to it, and the
        keying groups of its members; its members, what each links to it by a ``ch`` plug.

        Raises:
            ValueError: *scene* holds no character.
        """
        nodes = scene.nodes
        top = next((n for n in nodes.values() if n.type == "HIKCharacterNode"), None)
        if top is None:
            raise ValueError(f"no HumanIK character in {scene.path}")
        wires = scene.wires
        joined: Dict[int, Set[int]] = {}
        for wire in wires:
            a, b = wire.source[-1], wire.target[-1]
            joined.setdefault(a, set()).add(b)
            joined.setdefault(b, set()).add(a)

        def reach(start: Set[int], through: Any) -> Set[int]:
            found, edge = set(start), list(start)
            while edge:
                for other in joined.get(edge.pop(), ()):
                    if other not in found and through(nodes[other]):
                        found.add(other)
                        edge.append(other)
            return found

        net = reach({top.id}, lambda node: node.type.startswith("HIK"))
        members: Dict[int, str] = {}
        for wire in wires:
            source, target = nodes[wire.source[-1]], nodes[wire.target[-1]]
            if wire.out == "ch" and target.id in net and target.type in cls.LINKS and source.id not in net:
                kind = "effector" if source.type == "hikIKEffector" else cls.LINKS[target.type]
                members[source.id] = f"{kind}:{cls.LISTED.sub('', wire.into)}"
        keying = {other for uid in members for other in joined.get(uid, ()) if nodes[other].type == cls.KEYING}
        net |= reach(keying, lambda node: node.type == cls.KEYING)
        own = re.compile(rf"^{re.escape(top.name)}(?=_|$)")
        keys = {uid: own.sub("{c}", nodes[uid].name) for uid in net}

        def end(uid: int) -> Optional[str]:
            return f"net:{keys[uid]}" if uid in net else members.get(uid)

        found = [(end(w.source[-1]), w.out, end(w.target[-1]), w.into, w.words) for w in wires]
        found = [w for w in found if w[0] and w[2] and (w[0].startswith("net:") or w[2].startswith("net:"))]
        sources: Dict[Tuple[str, str], int] = {}
        for _from, _out, to, into, _words in found:
            if "[" in into:
                list_plug = (to, into.split("[", 1)[0])
                sources[list_plug] = sources.get(list_plug, 0) + 1
        listed = [
            [a, out, b, cls.LISTED.sub("[#]", into) if sources.get((b, into.split("[", 1)[0]), 0) > 1 else into, words]
            for a, out, b, into, words in found
        ]
        wired_out = {(a, out.split("[", 1)[0]) for a, out, *_rest in listed}
        return {
            "maya": next((m.group(1) for line in scene.head for m in [re.match(r'requires maya "([^"]+)"', line)] if m), ""),
            "nodes": [
                {
                    "key": keys[uid],
                    "type": nodes[uid].type,
                    "said": [] if nodes[uid].type in cls.OWN_BY_RECORD else [
                        s for s in cls._said(nodes[uid]) if not cls._cached(s, f"net:{keys[uid]}", wired_out)
                    ],
                }
                for uid in sorted(net)
            ],
            "members": {member: cls._member_said(nodes[uid], member) for uid, member in sorted(members.items(), key=lambda item: item[1])},
            "wires": listed,
        }

    # ------------------------------------------------------------------ parts
    def _ordered(self) -> List[str]:
        """The controls' roles, each after the one it hangs under."""
        if self._order is None:
            order: List[str] = []

            def visit(role: str) -> None:
                if role in order:
                    return
                above = self._control_above(role)
                if above:
                    visit(above)
                order.append(role)

            for role in self.controls:
                visit(role)
            self._order = order
        return self._order

    def _control_above(self, role: str) -> Optional[str]:
        """The role of the control *role*'s control hangs under, nearest first."""
        if self._parents is None:
            roles, self._parents = {control.id: name for name, control in self.controls.items()}, {}
            for name, node in self.controls.items():
                while node.parents and self.scene.nodes[node.parents[0]].id not in roles:
                    node = self.scene.nodes[node.parents[0]]
                self._parents[name] = roles.get(node.parents[0]) if node.parents else None
        return self._parents.get(role)

    def _rest(self, role: str) -> Matrix:
        """How *role*'s control rests: its frames on those of the controls above it."""
        above = self._control_above(role)
        ra, jo = self._frame(self.controls[role])
        return MaMatrix.product(ra, jo, self._rest(above)) if above else MaMatrix.product(ra, jo)

    def _below(self, top: str, order: Sequence[str]) -> List[str]:
        """The roles under *top*'s control, in order."""
        out = []
        for role in order:
            above = self._control_above(role)
            while above and above != top:
                above = self._control_above(above)
            if above == top:
                out.append(role)
        return out

    def _ride(self, roles: Sequence[str], local: Dict[str, Matrix], solved: Dict[str, Matrix]) -> None:
        for role in roles:
            above = self._control_above(role)
            solved[role] = MaMatrix.mul(local[role], solved[above]) if above else list(local[role])

    def _above(self, joint: Any, worlds: Dict[str, Matrix]) -> Optional[Matrix]:
        """The world of what *joint* hangs under: solved where it is a joint of the
        character, else as the file has it; ``None`` at the scene's root."""
        if not joint.parents:
            return None
        parent = self.scene.nodes[joint.parents[0]]
        role = next((name for name, other in self.joints.items() if other is parent), None)
        return worlds[role] if role in worlds else self.values.world(parent)

    def _bone(self, joint: Any) -> List[float]:
        """Where *joint* stands on the joint it hangs under, in that joint's frame: their
        places at the character's stance, as HumanIK keeps a bone's length whatever turns.
        A joint the definition gives no role, or that hangs under none, stands at its own
        translate as the file has it."""
        parent = self.scene.nodes[joint.parents[0]] if joint.parents else None
        role = next((name for name, other in self.joints.items() if other is joint), None)
        above = next((name for name, other in self.joints.items() if other is parent), None)
        if role is None or above is None:
            return [float(v or 0.0) for v in self.values.stored(joint, "translate") or (0.0, 0.0, 0.0)]
        own, under = self._stance(role), self._stance(above)
        return list(MaMatrix.vector([a - b for a, b in zip(own[12:15], under[12:15])], MaMatrix.inverse(self._turn(under))))

    def _stance(self, role: str) -> Matrix:
        """The joint's world at the character's stance (its definition's ``T``, ``R``)."""
        return self._stood(self.values, self.definition, role)

    @classmethod
    def _stood(cls, values: Any, definition: Any, role: str) -> Matrix:
        return cls._at(MaMatrix.rotation([values.number(definition, f"{role}R{axis}") for axis in "xyz"]), [values.number(definition, f"{role}T{axis}") for axis in "xyz"])

    def _rested(self, effector: str, place: Sequence[float]) -> Matrix:
        """Where *effector* rests: its frame at *place*."""
        ra, jo = self._frame(self.effectors[effector])
        return self._at(MaMatrix.product(ra, jo), place)

    def _frame(self, node: Any) -> Tuple[Matrix, Matrix]:
        """``(rotate axis, joint orient)`` of *node*: a joint's, or an effector's (a transform
        whose type holds one, ``MaEval.oriented``); another transform has no orient."""
        values = self.values
        oriented = self.scene.is_a(node, "joint") or values.oriented(node)
        jo = MaMatrix.rotation(values.three(node, "jointOrient")) if oriented else MaMatrix.IDENTITY
        return MaMatrix.rotation(values.three(node, "rotateAxis")), jo

    def _reach(self, effector: str) -> Tuple[float, float]:
        if effector not in self.effectors or self.state is None:
            return 0.0, 0.0
        return self._number(self.state, f"{effector}ReachT[0]"), self._number(self.state, f"{effector}ReachR[0]")

    def _resist(self, stiff: str) -> float:
        """How far the middle joint whose effector is *stiff* resists full extension: its
        property's value, or the property's own default where the character has none."""
        return self._property(self.resist_plug(stiff))

    def _knee_roll(self, middle: str) -> float:
        if self.properties is None:
            return self.KNEE_ROLL_DEFAULT
        return self._number(self.properties, self.KNEE_ROLL[middle], self.KNEE_ROLL_DEFAULT)

    def _number(self, node: Any, plug: str, default: float = 0.0) -> float:
        return self.values.number(node, plug, default) if node is not None else default

    def _source(self, node: Any, plug: str) -> Any:
        held = node.sources.get(plug) if node is not None else None
        return self.scene.nodes[held[0]] if held else None

    @staticmethod
    def _is(node: Any, kind: str) -> bool:
        return node is not None and node.type == kind

    @staticmethod
    def _turn(m: Sequence[float]) -> Matrix:
        return [*m[0:3], 0.0, *m[4:7], 0.0, *m[8:11], 0.0, 0.0, 0.0, 0.0, 1.0]

    @staticmethod
    def _at(m: Sequence[float], place: Sequence[float]) -> Matrix:
        return [*m[:12], float(place[0]), float(place[1]), float(place[2]), 1.0]

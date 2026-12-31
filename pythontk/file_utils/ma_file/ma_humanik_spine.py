# !/usr/bin/python
# coding=utf-8
"""A HumanIK character's spine turned by its chest's effectors, as a rig program (:class:`MaHumanIkSpine`).

Measured against HumanIK's own solve, its hips held by
their effector's turn, as HumanIK makes every control rig. The chest's origin turns the
spine's first joint toward the turn its effector gives it, blended by the reach twice over
(by normalized quaternions: exact to 0.0001 deg), and what hangs on the joint rides along;
this on the hips' FK, the hips then carrying the spine as far as their own effector moved
them. Its place moves nothing. The chest's end, reaching whole by turn, then turns the
spine's last joint to the turn its effector gives it, and each joint below by its share of
that turn, about the same axis: each of the *n* bends alike, but the first, which bends
``1/2 + 2 (n - 1) s`` times as much, *s* the stiffness of the chest's origin's effector.
HumanIK stops within 0.16 % of it, a rest the end's own stiffness hands from the spine to the
hips (some 0.01 cm, and up to 0.2 cm at a foot that does not reach). What is not stated: the
end part way by turn, which HumanIK nears step by step, and the end by place; each turns the
spine alone while the hips hold.
"""

from __future__ import annotations

from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pythontk.file_utils.ma_file.ma_humanik_program import MaHumanIkProgram
from pythontk.file_utils.ma_file.ma_math import MaMatrix


class MaHumanIkSpine(MaHumanIkProgram):
    """The spine of a character (``MaHumanIk``), its turn toward the chest's effectors written
    as a program.

    Its inputs, in order (:attr:`inputs`): the world turn of the hips' joint and of the hips'
    control; each spine control's turn in the frame of the control it hangs under; of each
    effector that reaches, the origin's first, its world turn and its turn reach; and where
    the end's does, the origin's stiffness. Its outputs (:attr:`writes`): the
    ``rotateX/Y/Z``, in degrees, of each joint they turn (:meth:`turned`).
    """

    #: The spine's joints, by the words HumanIK names them with, from the hips up.
    ROLES: Tuple[str, ...] = ("Spine",) + tuple(f"Spine{i}" for i in range(1, 10))
    #: The effectors that turn it: the chest's origin's, then its end's.
    ORIGIN, END = "ChestOriginEffector", "ChestEndEffector"

    def __init__(self, character: Any, roles: Sequence[str], reaches: Collection[str]):
        super().__init__(character, roles[0])
        self.roles, self.reaches = list(roles), reaches

    @classmethod
    def reached(cls, reaches: Mapping[str, Tuple[bool, bool]]) -> Dict[str, Tuple[bool, bool]]:
        """Of *reaches* (``{effector: (by place, by turn)}``), those that turn the spine: the
        end's by both, the origin's by turn alone; an effector that reaches by neither left
        out."""
        held = {cls.ORIGIN: (False, reaches.get(cls.ORIGIN, (False, False))[1]), cls.END: tuple(reaches.get(cls.END, (False, False)))}
        return {name: by for name, by in held.items() if any(by)}

    @classmethod
    def holds(cls, reaches: Mapping[str, Tuple[bool, bool]], hips: Iterable[Sequence[float]]) -> bool:
        """Whether the hips hold where the chest's effectors reach as *reaches* says
        (:meth:`reached`), so that they turn the spine alone: *hips*, each ``(reach, turn
        reach, ...)`` theirs takes, whole by turn on each, and by place where the end's
        reaches by place. Otherwise the hips give way, and the body with them."""
        by_place = reaches.get(cls.END, (False, False))[0]
        steps = [(step[0], step[1]) for step in hips]
        return bool(steps) and all(turn >= 1.0 and (place >= 1.0 or not by_place) for place, turn in steps)

    @classmethod
    def stated(cls, end: Iterable[Sequence[float]]) -> bool:
        """Whether the spine's turn is stated where the chest's end takes each ``(reach, turn
        reach, ...)`` of *end*: by turn alone, whole or not at all."""
        return all(step[0] <= 0.0 and (step[1] <= 0.0 or step[1] >= 1.0) for step in end)

    @classmethod
    def turned(cls, roles: Collection[str], reaches: Collection[str]) -> List[str]:
        """Those of *roles* the chest's effectors *reaches* turn: the spine's first where the
        origin's alone does, else each."""
        held = [role for role in cls.ROLES if role in roles]
        return held if cls.END in reaches else held[:1]

    @classmethod
    def of(cls, character: Any, reaches: Mapping[str, Tuple[bool, bool]]) -> Optional["MaHumanIkSpine"]:
        """The spine of *character* (a ``MaHumanIk``), the chest's effectors reaching as
        *reaches* says (:meth:`reached`: on a frame, or on any of a file's), written; ``None``
        where it is not one this solve is stated for: a role no control or joint, or its
        controls or joints not each under the one before, the first under the hips'."""
        roles = cls.turned(character.joints, reaches)
        chain = ["Hips", *roles]
        if not roles or any(role not in character.controls or role not in character.joints for role in chain):
            return None
        if any(character._control_above(b) != a or character.joints[b].parents[:1] != [character.joints[a].id] for a, b in zip(chain, chain[1:])):
            return None
        return cls(character, roles, reaches)._write()

    def _write(self) -> "MaHumanIkSpine":
        c, w = self.character, self._w
        held, _ = self._place(c.joints["Hips"], whole=False)
        fk, _ = self._place(c.controls["Hips"], whole=False)
        turns, on, space = [], fk, c.controls["Hips"]
        for role in self.roles:
            own, _ = self._place(c.controls[role], space, whole=False)
            on, space = w.mul(own, on), c.controls[role]
            turns.append(on)
        carried = w.mul(w.transposed(fk), w.mul(w.constant(MaMatrix.inverse(self._offset("Hips"))), held))
        if self.ORIGIN in self.reaches:
            reach, asked = self._asked(self.ORIGIN, self.roles[0])
            toward = self._toward(turns[0], reach, self._toward(turns[0], reach, asked))
            carried = w.mul(w.mul(w.transposed(turns[0]), toward), carried)
        turns = [w.mul(turn, carried) for turn in turns]
        if self.END in self.reaches:
            reach, asked = self._asked(self.END, self.roles[-1])
            whole = w.mul(w.transposed(turns[-1]), self._toward(turns[-1], reach, asked))
            turns = [w.mul(turn, share) for turn, share in zip(turns, self._shares(whole, len(turns)))]
        # Out: each joint's turn on the joint it hangs under, by its own frames.
        on = held
        for role, turn in zip(self.roles, turns):
            world = w.mul(w.constant(self._offset(role)), turn)
            self._turn_out(c.joints[role], world, on)
            on = world
        self.text = w.text()
        return self

    def _shares(self, whole: Any, count: int) -> List[Any]:
        """The share of the turn *whole* that each of the spine's *count* joints takes where the
        chest's end asks it of the last: each bending alike, the first by how stiff its own
        effector is."""
        w, origin, above = self._w, self.character.effectors.get(self.ORIGIN), count - 1
        if not above:
            return [whole]
        stiffness = self._read({"node": origin, "plug": "stiffness"}) if origin is not None else "0.0"
        first, none = w.let("float", f"0.5 + {2.0 * above!r} * {stiffness}"), w.constant(MaMatrix.IDENTITY)
        return [w.slerp(none, whole, w.let("float", f"({first} + {float(k)!r}) / ({first} + {float(above)!r})")) for k in range(above)] + [whole]

    def _asked(self, name: str, role: str) -> Tuple[str, Any]:
        """``(its turn reach, the world turn it gives *role*'s control)`` of the effector *name*."""
        node = self.character.effectors[name]
        turn, _ = self._place(node, whole=False)
        return self._read({"node": node, "plug": "reachRotation"}), self._turn_asked(node, role, turn)

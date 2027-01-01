# !/usr/bin/python
# coding=utf-8
"""A HumanIK chain's end reaching toward its effector, carried by the joints above it, as a
rig program (:class:`MaHumanIkEnd`): the head on its neck, a clavicle aiming its shoulder, a
toe's own turn (``MaHumanIk.ENDS``).

Measured against HumanIK's own solve: as the
effector reaches by turn, the end's turn blends from its FK turn toward the turn the
effector gives it (by normalized quaternions, as a limb's end does), and the joints that
share its turn (:attr:`End.shares`) each turn by an equal part of it, carrying all they
hold, the part ``(1 - stiffness) ** 4`` over one more than the end has sharers (the
effector's stiffness; measured exact to 0.00002 on one and three neck joints; a toe has
none). By place, the joint that aims the end (:attr:`End.aim`, the end's parent) turns the
least way that puts the end where its place blends to, from where it was carried toward the
effector's pivot. Last, the end's own turn blends toward the effector's again, from where it
was carried. Each reach writes only the joints it turns: the sharers and the end by turn, the
aimer by place. What an effector's reach moves of a limb is the limb's own
(``MaHumanIkLimb``): a shoulder's turn, a toe's place.
"""

from __future__ import annotations

from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

from pythontk.file_utils.ma_file.ma_humanik_program import MaHumanIkProgram
from pythontk.file_utils.ma_file.ma_math import MaMatrix


class MaHumanIkEnd(MaHumanIkProgram):
    """A chain's end of a character (``MaHumanIk``) and the joints that carry it, their
    reach toward the end's effector written as a program.

    Its inputs, in order (:attr:`inputs`): the world turn of what the first joint of the
    chain hangs under; the world of the joint of the control the first control hangs
    under; each control of the chain, in the frame of the control it hangs under; the
    effector; its turn reach and its stiffness (where it may reach by turn), its reach and
    its pivot (each part of ``pivotOffset``; where it may by place), each setting where
    something drives it. Its outputs (:attr:`writes`): the ``rotateX/Y/Z``, in degrees, of each
    joint a reach of the effector turns (:meth:`writes_of`).
    """

    class End(NamedTuple):
        """A chain's end that turns toward its effector, as measured off HumanIK's solve."""

        #: The effector it reaches toward.
        effector: str
        #: The roles above the end, top down, each turning a share of its turn by turn.
        shares: Tuple[str, ...]
        #: The role that aims the end by place, the end's parent; ``""`` where its place is
        #: a limb's to solve.
        aim: str
        #: The role that turns toward the effector.
        end: str
        #: Whether it turns here; ``False`` where its turn is a limb's to solve.
        turns: bool = True

    def __init__(self, character: Any, end: "MaHumanIkEnd.End", chain: List[str], reaches: Tuple[bool, bool]):
        super().__init__(character, end.effector)  # one end per effector: no part shares its name
        self.end, self.chain, self.effector, self.reaches = end, chain, end.effector, reaches

    @classmethod
    def of(cls, character: Any, end: "MaHumanIkEnd.End", reaches: Tuple[bool, bool]) -> Optional["MaHumanIkEnd"]:
        """The chain of *end* (an entry of ``MaHumanIk.ENDS``) of *character* (a
        ``MaHumanIk``), its effector reaching by place and by turn as *reaches* says (on a
        frame, or on any of a file's), written; ``None`` where this solve is not stated for
        it: no such effector, a reach of it that is not (:meth:`writes_of`), a role of the
        chain no control or joint, its controls or joints not each under the one before, or
        its first control under none."""
        chain = cls.chain_of(character.joints, end)
        if chain is None or cls.writes_of(chain, end, *reaches) is None:
            return None
        if end.effector not in character.effectors or any(r not in character.controls for r in chain):
            return None
        above = character._control_above(chain[0])
        if above is None or above not in character.joints:
            return None
        joints = [character.joints[r] for r in chain]
        if not joints[0].parents or any(character._control_above(b) != a for a, b in zip(chain, chain[1:])):
            return None
        if any(b.parents[:1] != [a.id] for a, b in zip(joints, joints[1:])):
            return None
        return cls(character, end, chain, reaches)._write(above)

    @staticmethod
    def chain_of(roles: Any, end: "MaHumanIkEnd.End") -> Optional[List[str]]:
        """The roles of *end* (an entry of ``MaHumanIk.ENDS``) among *roles*, top down: its
        sharers, its aimer, then its end; ``None`` without its end, or without a sharer
        where it names some."""
        held = [role for role in end.shares if role in roles]
        if end.end not in roles or (end.shares and not held):
            return None
        aim = [end.aim] if end.aim and end.aim in roles and end.aim not in held else []
        return held + aim + [end.end]

    @staticmethod
    def aim_of(chain: Sequence[str], end: "MaHumanIkEnd.End") -> Optional[str]:
        """The role of *chain* that aims *end* by place; ``""`` where its place moves
        nothing here; ``None`` where that is not stated (the one named is not the end's
        parent in *chain*: the head over several neck joints)."""
        if end.aim == "":
            return ""
        return end.aim if len(chain) > 1 and chain[-2] == end.aim else None

    @classmethod
    def writes_of(cls, chain: Sequence[str], end: "MaHumanIkEnd.End", place: bool, turn: bool) -> Optional[List[str]]:
        """The roles of *chain* that *end*'s effector turns, reaching by *place* and by
        *turn*, top down; ``None`` where a reach it takes is not stated."""
        written = set()
        if turn and end.turns:
            written.update(role for role in chain if role in end.shares)
            written.add(end.end)
        if place:
            aim = cls.aim_of(chain, end)
            if aim is None:
                return None
            if aim:
                written.add(aim)
        return [role for role in chain if role in written]

    def _write(self, above: str) -> "MaHumanIkEnd":
        c, w, end = self.character, self._w, self.end
        chain, n = self.chain, len(self.chain) - 1
        effector = c.effectors[self.effector]
        aim = self.aim_of(chain, end)
        place, turn = bool(aim) and self.reaches[0], end.turns and self.reaches[1]
        written = self.writes_of(chain, end, place, turn) or []
        held, _ = self._place(c.scene.nodes[c.joints[chain[0]].parents[0]], whole=False)
        ca, ca_at = self._place(c.joints[above])
        # The FK chain: each control's own turn and place on the one it hangs under, as solved.
        on = w.mul(w.constant(MaMatrix.inverse(self._offset(above))), ca)
        at = ca_at
        turns, places, space = [], [], c.controls[above]
        for role in chain:
            own, own_at = self._place(c.controls[role], space)
            at = w.let("Vec", f"{at} + {w.apply(own_at, on)}")
            on = w.copy(w.mul(own, on))
            turns.append(on)
            places.append(at)
            space = c.controls[role]
        at_turn, eff_at = self._place(effector)

        def turn_about(k: int, by: Any) -> None:
            """Turn the chain from its *k* th joint by the world turn *by*, about that joint."""
            pivot = places[k]
            for i in range(k, n + 1):
                w.put(turns[i], w.mul(turns[i], by))
                if i > k:
                    w.set(places[i], f"{pivot} + {w.apply(w.let('Vec', f'{places[i]} - {pivot}'), by)}")

        if turn:  # each sharer an equal share of the end's turn toward the effector's
            r = w.let("float", f"clamp({self._read({'node': effector, 'plug': 'reachRotation'})}, 0.0, 1.0)")
            want = self._turn_asked(effector, chain[-1], at_turn)
            shares = [k for k, role in enumerate(chain) if role in end.shares]
            if shares:
                toward = w.blend([(f"1.0 - {r}", turns[-1]), (r, want)])
                stiffness = w.let("float", f"clamp({self._setting(effector, 'stiffness')}, 0.0, 1.0)")
                part = w.let("float", f"(1.0 - {stiffness}) * (1.0 - {stiffness}) * (1.0 - {stiffness}) * (1.0 - {stiffness}) / {len(shares) + 1.0!r}")
                share = w.slerp(w.constant(MaMatrix.IDENTITY), w.mul(w.transposed(turns[-1]), toward), part)
                for k in shares:
                    turn_about(k, share)
        if place:  # the aimer turns the end where its place blends to
            t = w.let("float", f"clamp({self._read({'node': effector, 'plug': 'reachTranslation'})}, 0.0, 1.0)")
            k = chain.index(aim)
            goal_at = self._place_asked(effector, at_turn, eff_at)
            goal = w.let("Vec", f"{places[-1]} + ({goal_at} - {places[-1]}) * {t}")
            turn_about(k, w.between(w.let("Vec", f"{places[-1]} - {places[k]}"), w.let("Vec", f"{goal} - {places[k]}")))
        if turn:
            w.put(turns[-1], w.blend([(f"1.0 - {r}", turns[-1]), (r, want)]))
        # Out: each joint it turns, its turn on the joint it hangs under, by its own frames.
        on = held
        for role, solved in zip(chain, turns):
            world = w.mul(w.constant(self._offset(role)), solved)
            if role in written:
                self._turn_out(c.joints[role], world, on)
            on = world
        self.text = w.text()
        return self

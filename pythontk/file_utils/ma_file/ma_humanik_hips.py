# !/usr/bin/python
# coding=utf-8
"""A HumanIK character's hips reaching toward their effector, as a rig program (:class:`MaHumanIkHips`).

Measured against HumanIK's own solve: as the hips' effector reaches by
turn, the hips turn the short way from their FK turn toward the turn the effector gives
them, and the body above them (the spine and all it carries) the same way toward its own,
each by a weight of the turn reach, the angle between and the effector's stiffness that no
published formula states (measured as a series, ``MaHumanIk.hips_tables``). By place, the
effector's frame moves from where the FK hips put it toward the effector's pivot by a
weight of the reach alone, and the hips sit in it where they sit at rest (as far off as
their control is sized, moved by the character's ``HipsTOffset``, which that leaves). The
legs ride the hips; what reaches on them solves after.
"""

from __future__ import annotations

from typing import Any, Optional

from pythontk.core_utils.engines.rig_graph.rig_program import RigProgram
from pythontk.file_utils.ma_file.ma_humanik_program import MaHumanIkProgram
from pythontk.file_utils.ma_file.ma_math import MaMatrix


class MaHumanIkHips(MaHumanIkProgram):
    """The hips of a character (``MaHumanIk``) and the body above them, their reach toward
    the hips' effector written as a program.

    Its inputs, in order (:attr:`inputs`): the hips' control; the body's control in the
    hips control's frame; the hips' effector; its reach and turn reach; its pivot (each
    part of ``pivotOffset``) and the character's ``HipsTOffset`` where something drives
    them; the hips' control's size; the effector's stiffness where something drives it; what
    the joint that takes the hips' place hangs under, its size too. Its outputs
    (:attr:`writes`): that joint's ``translateX/Y/Z``
    (the hips' own where no such joint carries them), the hips' and the body's
    ``rotateX/Y/Z``, in degrees; the body's left out where the chest's effectors turn it too
    (``MaHumanIkSpine``: the hips' effector reaching whole by turn, it rides them).
    """

    @classmethod
    def of(cls, character: Any, body_too: bool = True) -> Optional["MaHumanIkHips"]:
        """The hips of *character* (a ``MaHumanIk``), the body's turn with them (*body_too*),
        written; ``None`` where this solve is not stated for them: no hips' effector, the
        hips or the body (``MaHumanIk.BODY``) no control or joint, the hips' control under
        another than the character's reference (what every place is read in), the
        body's not under the hips', its joint not under the hips', or the solver's pull
        iterations driven."""
        hips, body = "Hips", character.BODY
        if character.HIPS not in character.effectors or any(r not in character.controls or r not in character.joints for r in (hips, body)):
            return None
        if character._control_above(hips) not in (None, "Reference") or character._control_above(body) != hips:
            return None
        if character.joints[body].parents[:1] != [character.joints[hips].id] or any(r not in character.joints for r in ("LeftUpLeg", "RightUpLeg")):
            return None
        program = cls(character, hips)
        if program._held(character.properties, character.PULLS, character.property_default(character.PULLS)) is None:  # no series between counts
            return None
        return program._write(body_too)

    def _write(self, body_too: bool) -> "MaHumanIkHips":
        c, w = self.character, self._w
        hips, body = "Hips", c.BODY
        effector = c.effectors[c.HIPS]
        fk, fk_at = self._place(c.controls[hips])
        lb, lb_at = self._place(c.controls[body], c.controls[hips])
        at_turn, at = self._place(effector)
        reach = self._read({"node": effector, "plug": "reachTranslation"})
        turn_reach = self._read({"node": effector, "plug": "reachRotation"})
        t, r = (w.let("float", f"clamp({v}, 0.0, 1.0)") for v in (reach, turn_reach))
        pivot = w.let("Vec", "Vec({}, {}, {})".format(*(self._setting(effector, f"pivotOffset{a}") for a in "XYZ")))
        shift = w.let("Vec", "Vec({}, {}, {})".format(*(self._setting(c.properties, f"{c.HIPS_OFFSET}{a}", c.property_default(f"{c.HIPS_OFFSET}{a}")) for a in "XYZ")))
        # Where the hips sit in their effector's frame (MaHumanIk.seat), moved by HipsTOffset.
        seat = c.seat()
        k = w.constant(seat)
        back = w.constant(MaMatrix.inverse(c._turn(seat)))
        sits = w.let("Vec", f"Vec({seat[12]!r}, {seat[13]!r}, {seat[14]!r}) * {self._size(hips)} - {shift}")
        whole = w.mul(k, at_turn)  # the hips' turn where the effector reaches whole
        # The weights: series of the angle between (degrees), the turn reach and the
        # effector's stiffness (MaHumanIk.hips_tables), end-exact (0 at no reach, 1 whole).
        between = w.copy(w.mul(w.transposed(fk), whole)).turn
        angle = w.let("float", f"degrees(2.0 * atan2(mag(Vec({between}.x, {between}.y, {between}.z)), abs({between}.w)))")
        stiffness = self._held(effector, "stiffness")
        tables = c.hips_tables(round(self._held(c.properties, c.PULLS, c.property_default(c.PULLS))))
        if stiffness is not None:
            tables = [RigProgram.sliced(table, {0: stiffness}) if "stiffness" in table.get("named", ()) else table for table in tables]
            at_axes = [angle, r]
        else:
            at_axes = [self._read({"node": effector, "plug": "stiffness"}), angle, r]
        self.tables = [{key: value for key, value in table.items() if key != "named"} for table in tables]
        ws = [w.let("float", f"{r} + {r} * (1.0 - {r}) * lookup({k}, {', '.join(at_axes)})") for k in (0, 1)]
        s = w.let("float", f"{t} + {t} * (1.0 - {t}) * lookup(2, {t})")
        turn = w.slerp(fk, whole, ws[0])
        # The effector's frame, from where the FK hips put it toward the effector's pivot.
        frame = w.mul(back, turn)
        fk_frame = w.let("Vec", f"{fk_at} - {w.apply(sits, w.mul(back, fk))}")
        aim = w.let("Vec", f"{at} + {w.apply(pivot, at_turn)}")
        place = w.let("Vec", f"{w.apply(sits, frame)} + {fk_frame} + ({aim} - {fk_frame}) * {s}")
        body_turn = w.slerp(w.mul(lb, fk), w.mul(lb, whole), ws[1])
        # Out: the joint that takes the hips' place stands where they do, its turn its
        # parent's (MaHumanIk.pose); the hips and the body turn on what they hang under.
        hips_joint = c.joints[hips]
        holder = c.joints.get(c.HIPS_PLACE)
        if holder is not None and hips_joint.parents[:1] != [holder.id]:
            holder = None
        hung = holder if holder is not None else hips_joint
        on, on_at, size = self._under(hung)
        self._place_out(hung, place, on, on_at, size)
        hips_world = w.mul(w.constant(self._offset(hips)), turn)
        self._turn_out(hips_joint, hips_world, on)
        if body_too:
            self._turn_out(c.joints[body], w.mul(w.constant(self._offset(body)), body_turn), hips_world)
        self.text = w.text()
        return self

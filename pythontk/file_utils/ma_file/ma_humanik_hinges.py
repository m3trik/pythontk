# !/usr/bin/python
# coding=utf-8
"""The joints of a HumanIK character that bend one way, as a rig program (:class:`MaHumanIkHinges`).

Measured against HumanIK's own solve. A knee or an
elbow turns as its control does, the last of its turn's angles in xyz, whatever the
control's rotate order, kept at 0 or more (split as HumanIK splits it,
``MaHumanIk.GIMBAL``). A finger's or a toe's
joint whose parent's and child's roles the character defines (each digit's second) turns as
its control does until its child's bone crosses the line of its parent's; past it, it
turns back about a hinge axis, fixed in it, until the child's bone lies on that line, seen
down the axis. The axis is one of the character's own (in its stance, Y up, facing Z) seen
across the child's bone; which, for each role, is measured off HumanIK's own solve (``MaHumanIk.hinges``).
It lands within 0.08 degrees, HumanIK's own noise, on every digit of both hands and both
feet, the big toes' own axes included.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence

from pythontk.core_utils.engines.rig_graph.rig_program_writer import Turn
from pythontk.file_utils.ma_file.ma_humanik_program import MaHumanIkProgram
from pythontk.file_utils.ma_file.ma_math import MaMatrix


class MaHumanIkHinges(MaHumanIkProgram):
    """The hinged joints of one part of a character (``MaHumanIk.hinged``): a knee or an
    elbow, or a hand's or a foot's digits, their one-way bend written as a program.

    Its inputs, in order (:attr:`inputs`): each hinged joint's control's turn in the frame
    of its parent's control. Its outputs (:attr:`writes`): each hinged joint's
    ``rotateX/Y/Z``, in degrees.
    """

    @classmethod
    def of(cls, character: Any, part: str, roles: Sequence[str]) -> Optional["MaHumanIkHinges"]:
        """*roles* of *character* (a ``MaHumanIk``), hinged roles of its *part*, written;
        ``None`` where none is given, or one is not as this solve is stated for: its control
        not under its parent's, or its joint not under its parent's."""
        if not roles:
            return None
        for role in roles:
            parent = character.hinge_parent(role)
            if character._control_above(role) != parent or character.joints[role].parents[:1] != [character.joints[parent].id]:
                return None
        return cls(character, part)._write(roles)

    def _write(self, roles: Sequence[str]) -> "MaHumanIkHinges":
        c, w = self.character, self._w
        for role in roles:
            parent = c.hinge_parent(role)
            own, _at = self._place(c.controls[role], c.controls[parent], whole=False)
            if role in c.MIDDLES:
                ra, jo = c._frame(c.controls[role])
                own = self._framed(ra, w.rotation(self._one_way(role, own)), jo)
            # The joint's turn on its parent's: its control's, each by its rest offset.
            local = w.mul(w.mul(w.constant(self._offset(role)), own), w.constant(MaMatrix.inverse(self._offset(parent))))
            if role not in c.MIDDLES:
                local = self._lined(role, parent, local)
            self._turn_out(c.joints[role], local, w.constant(MaMatrix.IDENTITY))
        self.text = w.text()
        return self

    def _lined(self, role: str, parent: str, local: Turn) -> Turn:
        """*local*, a digit's turn on its parent's, turned back onto its parent's line where
        its child's bone has crossed it (``MaHumanIk.hinges``)."""
        c, w = self.character, self._w

        def unit(v: Sequence[float]) -> List[float]:
            size = math.sqrt(sum(x * x for x in v)) or 1.0
            return [x / size for x in v]

        def vec(v: Sequence[float]) -> str:
            return w.let("Vec", "Vec({!r}, {!r}, {!r})".format(*(float(x) for x in v)))

        stance, above = c._stance(role), c._stance(parent)
        into = MaMatrix.inverse(c._turn(stance))  # the world at the stance, into the joint's frame
        # Fixed in the joint: its child's bone, and the hinge axis seen across it.
        cb = unit(MaMatrix.vector([a - b for a, b in zip(c._stance(c.hinges()[role]["child"])[12:15], stance[12:15])], into))
        axis = MaMatrix.vector(c.hinges()[role]["axis"], into)
        along = sum(a * b for a, b in zip(axis, cb))
        h = unit([a - along * b for a, b in zip(axis, cb)])
        # Fixed in the parent: its own bone, the line the child's may not cross.
        pb = unit(MaMatrix.vector([a - b for a, b in zip(stance[12:15], above[12:15])], MaMatrix.inverse(c._turn(above))))
        across = MaMatrix.cross(h, cb)
        hv, cbv, line = vec(h), vec(cb), w.let("Vec", w.apply(vec(pb), w.transposed(local)))
        back = w.let("float", "0.0")
        with w.when(f"{line} * {vec(across)} > 0.0"):  # the child's bone past the line: turned back onto it
            onto = w.let("Vec", f"{line} - {hv} * ({line} * {hv})")
            w.set(back, f"atan2({hv} * ({cbv} ^ {onto}), {cbv} * {onto})")
        return w.mul(w.about(hv, back), local)

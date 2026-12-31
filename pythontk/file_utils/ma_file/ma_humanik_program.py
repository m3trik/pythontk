# !/usr/bin/python
# coding=utf-8
"""A part of a HumanIK character whose solve is written as a rig program (:class:`MaHumanIkProgram`).

HumanIK solves a character in parts a builder with no HumanIK has no constraint for: a
limb (``MaHumanIkLimb``), the hips reaching (``MaHumanIkHips``). Each is stated once as a
``program`` (``RigProgram``) that ``MaHumanIk`` runs to solve that part and a builder
builds as it builds any program record, so the part moves live in either app. This is
what every such part shares: how it reads the scene in and writes its joints out.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from pythontk.core_utils.engines.rig_graph.rig_program_writer import RigProgramWriter, Turn
from pythontk.file_utils.ma_file.ma_math import MaMatrix


class MaHumanIkProgram:
    """A part of a character (``MaHumanIk``), its solve written as a program.

    Its inputs, in order (:attr:`inputs`): each a place, read whole (``qw qx qy qz tx ty
    tz``) or its turn alone, or a plug. Its outputs set its joints' channels (:attr:`writes`):
    a turn in degrees, a place in the scene's units. What the scene holds still (each
    control's and joint's frames, the stance, the character's settings that nothing
    drives) is written into the text.
    """

    #: A place's parts, in the order the program reads them.
    PLACE = ("qw", "qx", "qy", "qz", "tx", "ty", "tz")

    def __init__(self, character: Any, part: str):
        self.character, self.part = character, part
        #: What the character is solved in: its control rig's reference (``None``: the world). Maya
        #: solves one whole however that stands and is sized, by it alone (measured), where a
        #: world's places held to its bones' lengths are those of the size it was written at.
        self.rig = character.controls.get("Reference")
        #: Each input, in order: ``{"measure": "place", "node", "space", "part"}`` (``space``
        #: ``None``: the world) or ``{"node", "plug"}``.
        self.inputs: List[Dict[str, Any]] = []
        #: Each output, in order: ``(joint node, "rotateX" | ... | "translateZ")``.
        self.writes: List[Tuple[Any, str]] = []
        self.text = ""
        self.tables: List[Dict[str, Any]] = []
        self._w = RigProgramWriter()

    # ------------------------------------------------------------------ reading in
    def _read(self, declared: Dict[str, Any]) -> str:
        k = len(self.inputs)
        self.inputs.append(declared)
        return self._w.let("float", f"I[{k}]")

    def _place(self, node: Any, space: Any = None, whole: bool = True) -> Tuple[Turn, Optional[str]]:
        """``(its turn, its place)``: *node*'s in the character (:attr:`rig`), or in the frame of
        *space*."""
        space = self.rig if space is None else space
        parts = [self._read({"measure": "place", "node": node, "space": space, "part": part}) for part in self.PLACE[: 7 if whole else 4]]
        w = self._w
        turn = Turn(turn=w.let("Rot", f"Rot({parts[1]}, {parts[2]}, {parts[3]}, {parts[0]})"))
        return turn, (w.let("Vec", f"Vec({parts[4]}, {parts[5]}, {parts[6]})") if whole else None)

    def _under(self, joint: Any) -> Tuple[Turn, str, str]:
        """``(its turn, its place, its size)``: of what *joint* hangs under, in the character
        (:attr:`rig`); of the world, for one at the top."""
        w = self._w
        held = self.character.scene.nodes[joint.parents[0]] if joint.parents else None
        if held is None and self.rig is None:
            return w.constant(MaMatrix.IDENTITY), "Vec(0.0, 0.0, 0.0)", "1.0"
        node, space = (held, self.rig) if held is not None else (self.rig, None)
        qw, qx, qy, qz, x, y, z, size = (self._read({"measure": "place", "node": node, "space": space, "part": part}) for part in (*self.PLACE, "sx"))
        turn, at = Turn(turn=w.let("Rot", f"Rot({qx}, {qy}, {qz}, {qw})")), w.let("Vec", f"Vec({x}, {y}, {z})")
        if held is not None:
            return turn, at, size
        return w.transposed(turn), w.let("Vec", f"{w.apply(at, w.transposed(turn))} * (-1.0 / {size})"), w.let("float", f"1.0 / {size}")  # the world's, in the character

    def _stands(self, node: Any, space: Any) -> str:
        """*node*'s place in the frame of *space*."""
        x, y, z = (self._read({"measure": "place", "node": node, "space": space, "part": part}) for part in self.PLACE[4:])
        return self._w.let("Vec", f"Vec({x}, {y}, {z})")

    def _size(self, role: str) -> str:
        """The size of *role*'s control in the character, which what sits on it stands off by."""
        return self._read({"measure": "place", "node": self.character.controls[role], "space": self.rig, "part": "sx"})

    def _setting(self, node: Any, plug: str, default: float = 0.0) -> str:
        """*node*'s *plug*: read where something drives it, else the number the file holds
        (*default* where *node* is none), written in."""
        if node is not None and node.sources.get(plug):
            return self._read({"node": node, "plug": plug})
        return repr(float(self.character._number(node, plug, default)))

    def _held(self, node: Any, plug: str, default: float = 0.0) -> Optional[float]:
        """*node*'s *plug* where nothing drives it (the number the file holds, *default*
        where *node* is none), else ``None``."""
        if node is not None and node.sources.get(plug):
            return None
        return float(self.character._number(node, plug, default))

    # ------------------------------------------------------------------ what an effector asks
    def _turn_asked(self, effector: Any, role: str, turn: Turn) -> Turn:
        """The world turn *role*'s control takes where *effector*, standing at *turn*, reaches
        whole: its own at rest, turned as the effector has from its rest."""
        c, w = self.character, self._w
        ea, ej = c._frame(effector)
        return w.mul(w.constant(MaMatrix.mul(c._rest(role), MaMatrix.inverse(MaMatrix.product(ea, ej)))), turn)

    def _toward(self, turn: Turn, reach: str, want: Turn) -> Turn:
        """*turn* blended toward *want* as far as *reach*: exactly the one at none, the other
        at whole."""
        w = self._w
        out = w.copy(turn)
        with w.when(f"{reach} >= 1.0"):
            w.put(out, want)
        with w.otherwise():
            with w.when(f"{reach} > 0.0"):
                w.put(out, w.blend([(f"1.0 - {reach}", turn), (reach, want)]))
        return out

    def _place_asked(self, effector: Any, turn: Turn, at: str) -> str:
        """Where *effector*, standing at *at* turned to *turn*, asks what it moves to: its
        pivot's place (``pivotOffset``)."""
        w = self._w
        pivot = w.let("Vec", "Vec({}, {}, {})".format(*(self._setting(effector, f"pivotOffset{a}") for a in "XYZ")))
        return w.let("Vec", f"{at} + {w.apply(pivot, turn)}")

    # ------------------------------------------------------------------ helpers
    def _one_way(self, role: str, own: Turn) -> List[str]:
        """The angles of *role*'s control, a knee or an elbow that turns *own* on the one above:
        in xyz whatever its rotate order, split as HumanIK splits them (``MaHumanIk.GIMBAL``),
        the last kept at 0 or more (``MaHumanIk.MIDDLES``)."""
        c, w = self.character, self._w
        ra, jo = c._frame(c.controls[role])
        a, b, bend = w.euler(self._framed(MaMatrix.inverse(ra), own, MaMatrix.inverse(jo)), 0, c.GIMBAL)
        return [a, b, w.let("float", f"max({bend}, 0.0)")]

    def _framed(self, ra: Sequence[float], turn: Turn, jo: Sequence[float]) -> Turn:
        """*ra* then *turn* then *jo*: a joint's own turn of its rotate's."""
        w = self._w
        return w.mul(w.mul(w.constant(ra), turn), w.constant(jo))

    def _offset(self, role: str) -> List[float]:
        """Where *role*'s joint turns from its control's solve: its stance's turn, its
        control's rest undone (``MaHumanIk.pose``)."""
        c = self.character
        return MaMatrix.mul(c._turn(c._stance(role)), MaMatrix.inverse(c._rest(role)))

    # ------------------------------------------------------------------ writing out
    def _turn_out(self, joint: Any, world: Turn, on: Turn) -> None:
        """Write *joint*'s ``rotateX/Y/Z`` that turn it to *world* on *on* (the world turn
        of what it hangs under), by its own frames, in degrees."""
        c, w = self.character, self._w
        jra, jjo = c._frame(joint)
        local = w.mul(world, w.transposed(on))
        angles = w.euler(self._framed(MaMatrix.inverse(jra), local, MaMatrix.inverse(jjo)), int(c.values.number(joint, "rotateOrder")))
        for axis, angle in zip("XYZ", angles):
            w.out(len(self.writes), f"degrees({angle})")
            self.writes.append((joint, f"rotate{axis}"))

    def _place_out(self, joint: Any, place: str, on: Turn, on_at: str, size: str) -> None:
        """Write *joint*'s ``translateX/Y/Z`` that stand it at *place* on what it hangs
        under (*on*, its turn, at *on_at*, of *size*: :meth:`_under`)."""
        w = self._w
        local = w.let("Vec", w.apply(w.let("Vec", f"({place} - {on_at}) * (1.0 / {size})"), w.transposed(on)))
        for axis in "XYZ":
            w.out(len(self.writes), f"{local}.{axis.lower()}")
            self.writes.append((joint, f"translate{axis}"))

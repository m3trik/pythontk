# !/usr/bin/python
# coding=utf-8
"""A bone that bends along its length (another app's *Bendy Bone*), in Maya's nodes.

Such a bone is a curve from its head to its tail that follows the bones it is joined to, and
moves a skin by the places along it. Maya has no like of it: here each of those places is a
joint under the bone's, and one ``expression`` a bone works them out live, by the law measured
in that app (:meth:`MaBendyBone.program`). Nothing is baked, Maya's own skin bends by them as
that app's does, and any reader of joints finds joints.

An IK spline, or a motion path with what aims along it, was weighed: neither divides the curve
as that app does (by the length of 32 straight steps) or rolls it from end to end alike, so
each stands off it. The places are marked (:attr:`MaBendyBone.MARK`), and a reader for an app with
bones that bend takes them for the one bone they are (:meth:`MaBendyBone.fold`).
"""

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Set, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_expression import MaExpression
from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_shapes import MaSkin
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText


class MaBendyBone:
    """The bones of one scene that bend: the law of one, its nodes, and how they are read back.

    Example:
        >>> bends = MaBendyBone(scene)
        >>> reads = []  # what the law of one bone reads: the plug of each of its inputs
        >>> bone, start = bends.stand(reads, joint, rig), bends.stand(reads, above, rig)
        >>> places = bends.build(joint, reads, 8, 1.0, bone, MaBendyBone.Handle("place", start), None, {})
        >>> MaBendyBone.fold(scene, values)  # a reader's: one joint each again
    """

    #: The attribute that says which place along its parent joint a joint is, from 0 at the head.
    MARK = "boneBend"
    #: How many straight steps the curve is measured by.
    STEPS = 32
    #: The order the places turn in, the roll about the bone first: near no lock but where the
    #: curve runs square to its bone.
    ORDER = "yzx"
    #: What may be set of a bend, by end: how far each end's handle reaches (``ease``), the turn
    #: about the bone, the handle moved aside, the size of the skin there (``scale``, its
    #: ``y`` how much of the length lies there), and what the ease and the curve are both times
    #: (``swell``). ``{word: what a bone nobody set has}``.
    SETTINGS: Dict[str, float] = {
        f"{word}_{end}{axis}": still
        for end in ("in", "out")
        for word, axes, still in (("ease", ("",), 1.0), ("roll", ("",), 0.0), ("curve", ("_x", "_z"), 0.0), ("scale", ("_x", "_y", "_z"), 1.0), ("swell", ("",), 1.0))
        for axis in axes
    }

    class Stand(NamedTuple):
        """Where a joint stands in what its skeleton hangs under, each as a program's text: its
        place, its turn (a quaternion's vector and its *w*), its size."""

        place: str
        turn: str
        w: str
        size: str

    class Handle(NamedTuple):
        """A joint one end of the curve follows (:class:`MaBendyBone.Stand` as *at*).

        ``way``: what of it the end heads by: where it stands (``place``), how it has moved from
        its *rest* (``move``), which way it points (``aim``). ``bends``: it is a bone that bends
        too, and one that is followed by where it stands. ``length``: how long it is."""

        way: str
        at: "MaBendyBone.Stand"
        bends: bool = False
        length: float = 0.0
        rest: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    #: What a plug of the file is, as an input of a program's: ``[(the node, its attribute)]``.
    Reads = List[Tuple[MaNode, str]]

    def __init__(self, scene: MaText):
        self.scene = scene
        self._stood: Dict[int, Tuple[MaNode, Optional[MaNode]]] = {}  # {a joint: what tells where it stands, and in what}

    # ------------------------------------------------------------------ its nodes
    @staticmethod
    def axes(turn: Any) -> Tuple[Any, Any]:
        """*turn*, a joint's axes in its bone's own, a column each, as ``(3 x 3 of unit axes, how
        long each was)``: what the joint was bound at, its Z below zero where it was mirrored, as
        Maya's ``decomposeMatrix`` parts it. None for none, and one that lies along another to
        single precision just that one."""
        held = np.eye(3) if turn is None else np.asarray(turn, "f8")[:3, :3]
        size = np.linalg.norm(held, axis=0) * (1.0, 1.0, -1.0 if np.linalg.det(held) < 0.0 else 1.0)
        size = np.where(np.abs(size - 1.0) < 1e-6, 1.0, size)
        held = held / size
        return np.where(np.abs(held) < 1e-6, 0.0, np.where(np.abs(held) > 1.0 - 1e-12, np.sign(held), held)) + 0.0, size

    @staticmethod
    def _frame(axes: Any) -> List[float]:
        """The 3 x 3 *axes* as a file has a matrix."""
        return [*(float(v) for row in axes for v in (*row, 0.0)), 0.0, 0.0, 0.0, 1.0]

    def _parts(self, name: str, joint: MaNode, over: Optional[MaNode], turned: Any = None) -> MaNode:
        """What parts where *joint* stands in *over* (the world for none), *turned* first, into
        its place, turn and size."""
        made = self.scene.make("multMatrix", f"{name}_multMatrix1")
        if turned is not None:
            self.scene.put(made, "i[0]", *self._frame(turned), kind="matrix")
        self.scene.wire(joint, "wm", made, "i[1]")
        if over is not None:
            self.scene.wire(over, "wim", made, "i[2]")
        parts = self.scene.make("decomposeMatrix", f"{name}_decomposeMatrix1")
        self.scene.wire(made, "o", parts, "imat")
        return parts

    @staticmethod
    def read(reads: "MaBendyBone.Reads", node: MaNode, attr: str) -> str:
        """The input of a program, one of *reads* from here on, that is *attr* of *node*."""
        if (node, attr) not in reads:
            reads.append((node, attr))
        return f"I[{reads.index((node, attr))}]"

    def stand(self, reads: "MaBendyBone.Reads", joint: MaNode, over: Optional[MaNode], turn: Any = None) -> "MaBendyBone.Stand":
        """Where the bone of *joint* stands in *over*, what its skeleton hangs under (the world
        for none), for a program of those *reads* go into. *turn*: the axes of the joint in the
        bone's own, a column each, where they are not those."""
        if joint.id not in self._stood:
            axes, size = self.axes(turn)
            self._stood[joint.id] = self._parts(f"{joint.name}_bend", joint, over, axes / size), over
        parts, _over = self._stood[joint.id]
        place, axis, size = (f"Vec({', '.join(self.read(reads, parts, f'o{word}{x}') for x in 'xyz')})" for word in "tqs")
        return self.Stand(place, axis, self.read(reads, parts, "oqw"), size)

    def build(
        self, joint: MaNode, reads: "MaBendyBone.Reads", count: int, length: float, bone: "MaBendyBone.Stand", start: Optional["MaBendyBone.Handle"], end: Optional["MaBendyBone.Handle"], said: Mapping[str, str], turn: Any = None
    ) -> List[MaNode]:
        """The joints that stand along the bone of *joint*, from its head on, each worked out by
        one expression of :meth:`program`, which takes the rest. *reads*: what its inputs are,
        of the :meth:`stand` of *joint* first."""
        scene, (axes, bound) = self.scene, self.axes(turn)
        text, outs = self.program(count, length, bone, start, end, said, turn)
        by = scene.make("expression", f"{joint.name}_bend_expression1", None, 'setAttr -k on ".nds"', f'setAttr -s {len(reads)} ".in"')
        scene.put(by, "ixp", MaExpression.mel(text, told=scene.number).rstrip("\n"), kind="string")
        for index, end_at in enumerate(reads):
            scene.wire(*end_at, by, f"in[{index}]")
        (parts, over), orient = self._stood[joint.id], np.degrees(MaMatrix.euler(self._frame(axes)))
        tip = ((0.0, length, 0.0) @ axes / bound).tolist()
        # The size the joint stands at along its own axes, which are the bone's but where it was
        # bound at a size, or lies along none of them.
        alike = (bound == 1.0).all() and np.abs(axes).max(0).min() == 1.0
        stood = parts if alike else self._parts(f"{joint.name}_bend_size", joint, over)
        along = ["xyz"[int(np.abs(axes[:, axis]).argmax())] if alike else x for axis, x in enumerate("xyz")]
        places, sized = [], {place for place, attr in outs if attr.startswith("scale")}
        for place in range(count + 1):
            made = scene.make("joint", f"{joint.name}_bend{place + 1}", joint)
            scene.say(made, f'addAttr -ci true -h true -sn "{self.MARK}" -ln "{self.MARK}" -at "short"')
            scene.put(made, self.MARK, place)
            scene.put(made, "hio", True)  # one bone's, as whoever looks through the scene knows it
            scene.put(made, "ds", 2)
            scene.put(made, "ro", MaMatrix.ORDERS.index(self.ORDER))
            if np.any(orient):
                scene.put(made, "jo", *map(float, orient), kind="double3")
            if place == count:
                scene.put(made, "t", *tip, kind="double3")
            for x, held in zip("xyz", along):
                scene.wire(stood, f"os{held}", made, f"is{x}")
            if place not in sized:
                scene.wire(parts, "os", made, "s")
            places.append(made)
        for index, (place, attr) in enumerate(outs):
            scene.wire(by, f"out[{index}]", places[place], attr)
        return places

    @classmethod
    def fold(cls, scene: MaText, values: MaEval) -> Set[int]:
        """Take the places along each bone that bends out of *scene*, with what works them out:
        what each moves of a skin its bone's joint moves. Returns the joints that bent. For a
        reader whose app has such bones: what a skin's own text states stays as written."""
        bent = {node.id: node.parents[0] for node in scene.nodes.values() if cls.MARK in node.added and node.parents and scene.is_a(node, "joint")}
        for skin in [node for node in scene.nodes.values() if node.type == "skinCluster"] if bent else ():
            ends = {index: values.source(skin, f"matrix[{index}]") for index in values.indices(skin, "matrix")}
            at = {held[0].id: index for index, held in ends.items() if held is not None}
            for place, joint in bent.items():
                if place in at and joint not in at:  # the bone, which weighed nothing, was left out of it
                    at[joint] = at[place]
                    cls._bound_for(values, skin, at[place], scene.nodes[place], scene.nodes[joint])
            MaSkin.merge(values, skin, {at[place]: at[joint] for place, joint in bent.items() if place in at and at[place] != at[joint]})
        going = {uid for place in bent for uid, _plug in scene.nodes[place].sources.values()}
        scene.drop(*bent)
        while going:  # what worked them out, and nothing else
            node = scene.nodes.get(going.pop())
            if node is not None and node.type in ("expression", "decomposeMatrix", "multMatrix") and not any(node.outs.values()):
                going |= {uid for uid, _plug in node.sources.values()}
                scene.drop(node.id)
        if bent:
            values.forget(wires=True)
        return set(bent.values())

    @staticmethod
    def _bound_for(values: MaEval, skin: MaNode, index: int, place: MaNode, joint: MaNode) -> None:
        """Bind *skin* to *joint* where it is to *place*, at *index*: as far from that as the two's own bind
        poses are, or, where either states none, as they stand."""
        stated = all("bindPose" in node.values for node in (place, joint))
        there, own = (values.matrix(node, "bindPose") if stated else values.world(node) for node in (place, joint))
        bind = MaMatrix.product(values.matrix(skin, f"bindPreMatrix[{index}]"), there, MaMatrix.inverse(own))
        values.scene.put(skin, f"pm[{index}]", *bind, kind="matrix")
        values.scene.wire(joint, "wm", skin, f"ma[{index}]")

    # ------------------------------------------------------------------ the law
    @classmethod
    def program(
        cls, count: int, length: float, bone: "MaBendyBone.Stand", start: Optional["MaBendyBone.Handle"], end: Optional["MaBendyBone.Handle"], said: Mapping[str, str], turn: Any = None
    ) -> Tuple[str, List[Tuple[int, str]]]:
        """``(the law of one bone as a program (RigProgram), [(place, attribute) of each output])``.

        *count* pieces lie between *count* + 1 places. *start* and *end* are what the curve's
        ends follow, and *said* what is set of it (:attr:`SETTINGS`), as text, where that is not
        as nobody set it. Worked out in the space of the bone's own axes at the size it stands
        in the rig, which the joint of each place undoes (*Segment Scale Compensate*); a place
        is told along the axes of the bone's joint (*turn*, :meth:`stand`), a turn in radians,
        as Maya holds one.
        """
        axes, bound = cls.axes(turn)
        put = {**{word: repr(still) for word, still in cls.SETTINGS.items()}, **said}
        lines = [
            f"o: Vec = {bone.place}",
            f"u: Vec = {bone.turn}",
            f"w: float = {bone.w}",
            f"size: Vec = {bone.size}",
            f"long: float = {length!r} * size.y",
        ]

        def back(name: str, vector: str) -> None:  # turned back by the bone's own turn
            lines.extend((f"{name}_v: Vec = {vector}", f"{name}: Vec = {name}_v + cross(cross({name}_v, u) + {name}_v * w, u) * 2.0"))

        def heads(name: str, handle: "MaBendyBone.Handle", first: bool) -> None:
            """The way the curve heads at one end, and the turn of its handle about it."""
            at = handle.at
            along = f"cross(cross(Vec(0.0, 1.0, 0.0), {name}_u * -1.0) + Vec(0.0, 1.0, 0.0) * {name}_w, {name}_u * -1.0) * 2.0 + Vec(0.0, 1.0, 0.0)"
            lines.extend((f"{name}_u: Vec = {at.turn}", f"{name}_w: float = {at.w}"))
            less = ""  # what the far end is seen from
            if handle.way == "aim":
                back(f"{name}_a", along)
            elif handle.way == "move":
                back(f"{name}_a", f"{at.place} - Vec({', '.join(map(repr, map(float, handle.rest)))})")
            elif first:
                back(f"{name}_a", f"o - {at.place}")
                less = " + Vec(0.0, long, 0.0)" if handle.bends else ""
            else:
                lines.append(f"{name}_s: Vec = {at.size}")
                back(f"{name}_a", f"{at.place} + ({along}) * ({handle.length!r} * {name}_s.y) - o")
                less = "" if handle.bends else " - Vec(0.0, long, 0.0)"
            lines.append(f"{name}_h: Vec = {name}_a{less}")
            lines.append(f"{name}: Vec = unit({name}_h) if mag({name}_h) >= 1e-05 * long else Vec(0.0, 1.0, 0.0)")
            if first and handle.bends:
                lines.append(f"{name}_r: float = 0.0")
                return
            lines.append(f"{name}_t: Vec = {name}_u * w - u * {name}_w - cross(u, {name}_u)")
            lines.append(f"{name}_n: float = w * {name}_w + u * {name}_u")
            lines.append(f"{name}_c: float = (1.0 + {name}.y) * {name}_n + {name}.z * {name}_t.x - {name}.x * {name}_t.z")
            lines.append(f"{name}_d: float = (1.0 + {name}.y) * {name}_t.y + {name}.x * {name}_t.x + {name}.z * {name}_t.z")
            lines.append(f"{name}_r: float = 2.0 * (atan2({name}_d, {name}_c) if {name}_c >= 0.0 else atan2(-{name}_d, -{name}_c))")

        for name, handle, first in (("p", start, True), ("q", end, False)):
            if handle is None:
                lines += [f"{name}: Vec = Vec(0.0, 1.0, 0.0)", f"{name}_r: float = 0.0"]
            else:
                heads(name, handle, first)
        lines += [
            # Both handles reach as far as a circle that leaves by one and comes in by the other asks.
            "reach: float = long * (2.0 / 3.0) / (1.0 + sqrt(max(1.0 + p * q, 0.0) / 2.0))",
            f"p_e: float = {put['swell_in']}",
            f"q_e: float = {put['swell_out']}",
            f"a: Vec = p * (({put['ease_in']}) * p_e * reach) + Vec(({put['curve_in_x']}) * p_e * size.x, 0.0, ({put['curve_in_z']}) * p_e * size.z)",
            f"e: Vec = Vec(({put['curve_out_x']}) * q_e * size.x, 0.0, ({put['curve_out_z']}) * q_e * size.z) - q * (({put['ease_out']}) * q_e * reach)",
            "tip: Vec = Vec(0.0, long, 0.0)",
            "b: Vec = tip + e",  # the curve's four points: none, a, b, tip
            f"r_in: float = p_r + {put['roll_in']}",
            f"r_out: float = q_r + {put['roll_out']}",
            "c3: Vec = tip - b * 3.0 + a * 3.0",
            "c2: Vec = b * 3.0 - a * 6.0",
            "c1: Vec = a * 3.0",
        ]
        outs: List[Tuple[int, str]] = []

        def give(place: int, attr: str, value: str) -> None:
            lines.append(f"O[{len(outs)}] = {value}")
            outs.append((place, attr))

        sized = any(f"scale_{end}_{axis}" in said for end in ("in", "out") for axis in "xz")

        def place(k: int, way: str, share: str) -> None:
            lines.append(f"d{k}: Vec = unit({way})")
            give(k, "rotateX", f"atan2(d{k}.z, d{k}.y)")
            give(k, "rotateY", f"r_in + (r_out - r_in) * {share} - atan2(d{k}.x * d{k}.z, 1.0 + d{k}.y - d{k}.x * d{k}.x)")
            give(k, "rotateZ", f"-asin(clamp(d{k}.x, -1.0, 1.0))")
            for axis in "xyz" if sized else ():
                ends = (put[f"scale_{end}_{axis}"] for end in ("in", "out"))
                give(k, f"scale{axis.upper()}", f"size.{axis}" + ("" if axis == "y" else " * (({}) * (1.0 - {share}) + ({}) * {share})".format(*ends, share=share)))

        # A handle of next to no length says no way: the curve past it does.
        for name, near, then in (("first", "a", "b - a * 2.0"), ("last", "tip - b", "b * 2.0 - tip - a")):
            lines += [
                f"{name}_n: Vec = {near}",
                f"{name}_m: Vec = {then}",
                f"{name}: Vec = {name}_n + {name}_m * max(0.1 - mag({name}_n) / mag({name}_m), 0.0) if mag({name}_m) > 0.0 else {name}_n",
            ]
        place(0, "first", "0.0")
        if count > 1:
            even = not any(f"scale_{end}_y" in said for end in ("in", "out"))
            if not even:  # each piece is as long as the one before it, times one number
                lines += [
                    f"near: float = max({put['scale_in_y']}, 0.0001)",
                    f"step: float = pow(max({put['scale_out_y']}, 0.0001) / near, 1.0 / {count - 1}.0)",
                    "piece: float = 1.0",
                    "pieces: float = 0.0",
                    "n: int = 0",
                    f"while n < {count}:",
                    "    pieces = pieces + piece",
                    "    piece = piece * step",
                    "    n = n + 1",
                    "piece = 1.0",
                    "gone: float = 0.0",
                ]
            at = "((c3 * t + c2) * t + c1) * t"
            lines += [
                "i: int = 1",
                "t: float = 0.0",
                "whole: float = 0.0",
                "was: Vec = Vec(0.0)",
                "now: Vec = Vec(0.0)",
                f"while i <= {cls.STEPS}:",
                f"    t = i / {cls.STEPS}.0",
                f"    now = {at}",
                "    whole = whole + mag(now - was)",
                "    was = now",
                "    i = i + 1",
                "i = 1",
                f"t = 1.0 / {cls.STEPS}.0",
                f"was = {at}",
                "past: float = 0.0",
                "leg: float = mag(was)",
                "goal: float = 0.0",
            ]
            for k in range(1, count):
                if even:
                    lines.append(f"goal = whole * {k}.0 / {count}.0")
                else:
                    lines += ["gone = gone + piece", "piece = piece * step", "goal = whole * gone / pieces"]
                lines += [
                    f"while i < {cls.STEPS} and goal >= past + leg:",
                    "    past = past + leg",
                    "    i = i + 1",
                    f"    t = i / {cls.STEPS}.0",
                    f"    now = {at}",
                    "    leg = mag(now - was)",
                    "    was = now",
                    f"t = (i - (past + leg - goal) / (leg if leg > 0.0 else 1.0)) / {cls.STEPS}.0",
                    f"s{k}: Vec = {at}",
                ]
                for axis, x in enumerate("XYZ"):
                    parts = [(float(axes[along, axis] / bound[axis]), f"s{k}.{y} / size.{y}") for along, y in enumerate("xyz") if axes[along, axis]]
                    give(k, f"translate{x}", " + ".join(part if by == 1.0 else f"{by!r} * {part}" for by, part in parts))
                place(k, "(c3 * (3.0 * t) + c2 * 2.0) * t + c1", f"{k / count!r}")
        place(count, "last", "1.0")
        return "\n".join(lines) + "\n", outs


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

# !/usr/bin/python
# coding=utf-8
"""The joints an IK handle of a ``.ma`` moves, posed with no Maya.

A file states what its solvers gave at the frame it was saved on, where the scene had
drawn it; any other frame is solved here: a rotate plane or single chain handle
as Maya bends its joints, a spline handle by the joints' places along the curve. So is
where Maya stands the handle itself, where its solver moves that.
"""

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from pythontk.core_utils.engines.rig_graph.rig_model import RigRefusal
from pythontk.file_utils.ma_file.ma_bend import MaBend
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_ramp import MaRamp
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape
from pythontk.file_utils.ma_file.ma_text import MaNode


class MaIk:
    """One handle's joints, posed at the frame *values* stands at."""

    #: The solvers worked out here.
    SOLVERS = ("ikRPsolver", "ikSCsolver", "ik2Bsolver", "ikSpringSolver", "ikSplineSolver")
    #: Those that leave a joint an axis it keeps from them (``MaEval.kept``).
    KEEPS = ("ikRPsolver", "ikSCsolver")
    #: What a rig graph calls a solver (an ``ik`` record's ``solver``), and the one written for
    #: each: the two-bone one is a plug-in's, and the rotate plane bends two bones as it does.
    WORDS = {"ikRPsolver": "rotate_plane", "ikSCsolver": "single_chain", "ik2Bsolver": "two_bone"}
    WRITTEN = {"rotate_plane": "ikRPsolver", "single_chain": "ikSCsolver", "two_bone": "ikRPsolver"}
    #: The joint's axis each ``dForwardAxis`` is, and each ``dWorldUpAxis`` with whether the
    #: nearer of its two signs is taken (*Closest*).
    FRONTS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    TOPS = (
        ((0, 1, 0), False), ((0, -1, 0), False), ((0, 1, 0), True), ((0, 0, 1), False), ((0, 0, -1), False),
        ((0, 0, 1), True), ((1, 0, 0), False), ((-1, 0, 0), False), ((1, 0, 0), True),
    )  # fmt: skip
    #: What each ``dWorldUpType`` turns a spline chain's up toward (``MaEval.UPWARD``), and
    #: whether its end has one of its own; the last, Relative, is past them.
    UP_TYPES = ((0, False), (1, False), (1, True), (2, False), (2, True), (3, False), (3, True))
    #: What a rig graph calls each of ``MaEval.UPWARD`` (an ``up_ref``'s ``kind``).
    UP_KINDS = ("axis", "object", "object_axis", "axis")

    def __init__(self, values, handle: MaNode, joints: List[MaNode], end: Optional[MaNode]):
        self.values, self.handle, self.joints, self.end = values, handle, joints, end
        self._before: Optional[MaIk] = None  # the chain set up before it on the same solver
        self.beneath: Dict[int, MaIk] = {}  # {id of a joint of its: the handle that turns it where this one lets go}
        self.rank = 1  # which it is of those that share its joints, as Maya solves them (:meth:`chains`)
        self._scale: Optional[float] = None
        self._bends: Dict[Tuple, MaBend] = {}  # {what its chain is as it bends: how it does}

    @classmethod
    def chains(cls, values) -> Dict[int, "MaIk"]:
        """``{joint id: the handle that turns it}``: of two over one joint the one Maya solves last.

        Measured in Maya 2025, by each way a file can tell two handles that share joints: the one whose
        chain starts lower, whatever the priorities; of two that start at one joint, the one of the
        higher ``priority``; then the one whose solver stands later in ``ikSystem``; then the one
        whose last wire stands later in the file. Asked for a joint at the tip first, Maya can solve two of
        those last anew the other way round: this is how it plays a chain read from its first joint down."""
        out: Dict[int, MaIk] = {}
        made: List[Tuple[int, int, MaIk]] = []  # (where its last wire stands in the file, its solver's id, the chain)
        nodes = values.scene.nodes
        slots = {source[0]: place for system in values.scene.find("ikSystem") for place, (_wire, source, _into) in values.scene.wires_into(system).items()}
        for handle in list(nodes.values()):
            if handle.type != "ikHandle":
                continue
            start, effector = handle.sources.get("startJoint"), handle.sources.get("endEffector")
            if not start or not effector or not nodes[effector[0]].parents:
                continue
            effector = nodes[effector[0]]
            tip = effector.sources.get("translateX")
            at, joints = nodes[effector.parents[0]], []
            while at is not None:
                if values.scene.is_a(at, "joint"):  # a group between them it turns none of
                    joints.append(at)
                if at.id == start[0] or not at.parents:
                    break
                at = nodes[at.parents[0]]
            if at is None or at.id != start[0]:
                continue
            solve = cls(values, handle, joints[::-1], nodes[tip[0]] if tip else None)
            into = values.scene.wires_into(handle).items()
            wired = max(place for place, (_wire, _source, (_uid, plug)) in into if plug in ("startJoint", "endEffector", "ikSolver"))
            made.append((wired, handle.sources.get("ikSolver", (0,))[0], solve))

        def solved(row: Tuple[int, int, MaIk]) -> Tuple[float, ...]:
            wired, solver, solve = row
            return len(values.scene.chains(solve.joints[0].id)[0]), values.number(solve.handle, "priority", 1.0), slots.get(solver, -1), wired

        for _wired, _solver, solve in sorted(made, key=solved):
            solve.beneath = {joint.id: out[joint.id] for joint in solve.joints if joint.id in out}
            solve.rank += max((under.rank for under in solve.beneath.values()), default=0)
            out.update({joint.id: solve for joint in solve.joints})
        last: Dict[int, MaIk] = {}  # {a solver's id: the chain set up last on it}
        for _place, solver, solve in sorted(made, key=lambda row: row[0]):
            solve._before = last.get(solver)
            last[solver] = solve
        return out

    #: What places a node under what it hangs from, by its plugs' long names; and the plugs
    #: that say where a node stands: with all it hangs under, by itself, or by that alone.
    PLACES = ("translate", "rotate", "scale", "shear", "jointOrient", "inverseScale", "offsetParentMatrix", "inheritsTransform")
    STANDS = {"worldMatrix": (True, True), "worldInverseMatrix": (True, True), "matrix": (True, False), "inverseMatrix": (True, False), "xformMatrix": (True, False), "parentMatrix": (False, True), "parentInverseMatrix": (False, True)}

    @classmethod
    def loops(cls, scene) -> List[str]:
        """What each IK of the file *scene* (``MaText``) reads that stands on a joint it turns,
        ``["the handle: the node < what reads it < ... "]``: nothing in a file that plays alike
        however Maya works it out. A solve that reads its own joints is one loop with all
        between, which Maya's parallel evaluation plays from what the frame before left (a leg
        144 degrees off, right by its other two)."""
        nodes, found = scene.nodes, []

        def over(node: MaNode) -> List[MaNode]:
            return [nodes[uid] for way in scene.chains(node.id) for uid in way[:-1]]

        for handle in [node for node in nodes.values() if node.type == "ikHandle"]:
            start, effector = handle.sources.get("startJoint"), handle.sources.get("endEffector")
            if not start or not effector or not nodes[effector[0]].parents:
                continue
            end, chain = nodes[effector[0]], []
            for uid in reversed(scene.chains(nodes[effector[0]].parents[0])[0]):
                chain.append(nodes[uid])
                if uid == start[0]:
                    break
            turned, seen = {joint.id for joint in chain}, set()
            going: List[Tuple[MaNode, str, Tuple[str, ...]]] = []

            def reads(node: MaNode, way: Tuple[str, ...], plugs: Optional[Sequence[str]] = None, but: Sequence[str] = ()) -> None:
                """Follow what is wired into *node*, into those of *plugs* where any are named."""
                for plug, (uid, out) in node.sources.items():
                    if (plugs is None or plug.startswith(tuple(plugs))) and not plug.startswith(tuple(but) or ("\0",)):
                        going.append((nodes[uid], out, (node.name, *way)))

            reads(handle, (), but=("startJoint", "endEffector", "ikSolver"))
            reads(end, (), cls.PLACES)
            for joint in chain:  # the solve sets how each turns, and reads the rest of its place
                reads(joint, (), cls.PLACES, but=("rotate",))
            for held in {node.id: node for node in (*over(handle), *over(chain[-1]))}.values():
                reads(held, (), cls.PLACES)
            while going:
                node, plug, way = going.pop()
                if (node.id, plug) in seen:
                    continue
                seen.add((node.id, plug))
                shape, name = scene.is_a(node, "shape"), plug.partition("[")[0].partition(".")[0]
                if not scene.is_a(node, "transform") and not shape or scene.is_a(node, "constraint"):
                    reads(node, way)
                    continue
                itself, above = cls.STANDS.get(name, (shape, shape and name.startswith("world")))
                if itself and shape:
                    reads(node, way)
                held = [*(over(node) if above else ()), *([node] if itself and not shape else ())]
                if not held:
                    if node.id in turned and name.startswith("rotate") and name[6:7] in ("", "X", "Y", "Z", "Q"):
                        held = [node]
                    else:
                        reads(node, way, (name,))
                for one in held:
                    if one.id not in turned:
                        reads(one, way, cls.PLACES)
                nearest = next((one.name for one in reversed(held) if one.id in turned), None)
                if nearest:
                    found.append(f"{handle.name}: {' < '.join((nearest, *way))}")
        return found

    @classmethod
    def up_type(cls, kind: str, ends: bool) -> int:
        """The ``dWorldUpType`` of an ``up_ref`` of *kind*, of one direction or one for each of
        the chain's *ends*."""
        return cls.value([(cls.UP_KINDS[by], both) for by, both in cls.UP_TYPES[1:]], (kind, ends)) + 1

    @staticmethod
    def value(row: Sequence, what) -> int:
        """Which value of a handle's setting *what* is, *row* what each is; a refusal where none."""
        if what not in row:
            raise RigRefusal(f"an IK handle has no {what}")
        return row.index(what)

    @property
    def kind(self) -> str:
        """The solver that turns the chain."""
        solver = self.values.source(self.handle, "ikSolver")
        return solver[0].type if solver else "ikRPsolver"

    @property
    def in_part(self) -> bool:
        """Whether its joints can take less than the whole of its solve (``ikBlend``)."""
        return self.values.source(self.handle, "ikBlend") is not None or self.values.number(self.handle, "ikBlend", 1.0) < 1.0

    def gives(self, node: MaNode) -> Tuple[str, ...]:
        """What the solver sets of *node*, one of the joints it leads, as Maya's does: its
        turn, and the place of the first where a spline handle stands it on its curve (Root
        on curve). No joint is moved along its parent, and the one the chain ends at is
        left as it is: :meth:`pose` tells where each stands, which is where it stood."""
        on_curve = self.kind == "ikSplineSolver" and node.id == self.joints[0].id and bool(self.values.get(self.handle, "rootOnCurve"))
        return ("rotate", "translate") if on_curve else ("rotate",)

    @property
    def snaps(self) -> bool:
        """Whether Maya stands the handle itself (:meth:`_snapped`): a spline's. Any other's stands
        by its own numbers, one that takes none of its solve too, whatever its Snap Enable says
        (measured in Maya 2025, in serial and in parallel, as Maya plays; its older evaluation,
        DG, stands such a one at its chain's end, a frame after it lets go)."""
        return self.kind == "ikSplineSolver"

    def pose(self) -> Dict[int, Dict[str, float]]:
        """``{node id: {channel: value}}`` of the joints and of the handle (:meth:`_snapped`);
        no joints where the handle lets go or its solver is none of these. A handle that
        takes part of its solve (``ikBlend``) mixes it with what each joint holds of its own
        (:meth:`_mixed`)."""
        share, solved = min(max(self.values.number(self.handle, "ikBlend", 1.0), 0.0), 1.0), {}
        if share > 0.0:
            if self.kind == "ikSplineSolver":
                solved = self._spline()
            elif self.kind in self.SOLVERS:
                solved = self._bend(self.kind == "ikSCsolver")
        snapped = self._snapped(solved) if self.snaps else {}
        return {**(solved if share >= 1.0 else self._mixed(solved, share)), **snapped}

    def _snapped(self, solved: Dict[int, Dict[str, float]]) -> Dict[int, Dict[str, float]]:
        """Where Maya stands a spline's handle, whatever else sets it (measured in Maya 2025): at
        the end of its chain as the whole of its solve stands that (*solved*, however much of it
        the joints take), turned as what it hangs in sees its effector there, a mirror its z's."""
        values, handle = self.values, self.handle

        def held(node: MaNode, channel: str) -> List[float]:
            said = solved.get(node.id, {})
            return [float(said[plug] if plug in said else values.own(node, plug) or 0.0) for plug in (f"{channel}{a}" for a in "XYZ")]

        turns = [MaMatrix.rotation(held(joint, "rotate"), int(values.number(joint, "rotateOrder"))) for joint in self.joints]
        last = self._worlds(turns, [held(joint, "translate") for joint in self.joints])[-1]
        effector = values.scene.nodes[handle.sources["endEffector"][0]]
        move = [float(values.own(self.end or effector, f"translate{a}") or 0.0) for a in "XYZ"]  # no solve moves the end
        end = MaMatrix.product(values.local(effector, {"translate": move}), last, MaMatrix.inverse(values.under(handle)))
        _size, _shear, turn, place = MaMatrix.upright(end)  # its place: where the point it turns about goes
        pivot, off = values.three(handle, "rotatePivot"), values.three(handle, "rotatePivotTranslate")
        out = {f"translate{a}": p - v - o for a, p, v, o in zip("XYZ", place, pivot, off)}
        out.update(self._channels(handle, self._own_turn(handle, turn)))
        return {handle.id: out}

    def astray(self) -> float:
        """How far, a share of the chain's length, a joint of it stands as solved at the frame its
        file was saved at (where *values* stand) off where the turns the file says leave it, which
        are Maya's own answer: none where those bring the chain's end elsewhere, or are none, for
        they are then older than the pose. A chain changed since its file was opened was solved
        by its own longest bone (:attr:`scale`): the nearer of the two is told."""
        values = self.values
        said = [[float(values.stored(joint, f"rotate{axis}") or 0.0) for axis in "XYZ"] for joint in self.joints]
        if self.kind not in self.KEEPS or self.in_part or not any(map(any, said)) or any(values.source(joint, f"rotate{axis}") for joint in self.joints for axis in "XYZ"):
            return 0.0
        tip = self._tip(values.scene.nodes[self.handle.sources["endEffector"][0]])

        def stands(turns: Sequence[Sequence[float]]) -> List[List[float]]:
            worlds = self._worlds([MaMatrix.rotation(turn, int(values.number(joint, "rotateOrder"))) for joint, turn in zip(self.joints, turns)], [values.three(joint, "translate") for joint in self.joints])
            return [*(world[12:15] for world in worlds), MaMatrix.point(tip, worlds[-1])]

        def off(scale: float) -> float:
            solved = self._bend(self.kind == "ikSCsolver", scale)
            now, was = stands([[solved[joint.id][f"rotate{axis}"] if solved else 0.0 for axis in "XYZ"] for joint in self.joints]), stands(said)
            length = sum(map(math.dist, now, now[1:])) or 1.0
            apart = [math.dist(a, b) / length for a, b in zip(was, now)]
            return max(apart) if apart[-1] < self.NEAR else 0.0

        return min(map(off, {self.scale, 1.0}))

    def _mixed(self, solved: Dict[int, Dict[str, float]], share: float) -> Dict[int, Dict[str, float]]:
        """*solved* taken by *share*, as Maya's ``ikBlend`` takes it: each joint's own turn
        slerped toward the solve's; the place of a spline's first joint, which its solver
        stands on the curve, whole however little of the solve is taken (measured).
        A channel nothing else sets is the solver's own, and holds what that gives it: a
        joint no key or wire turns takes the whole solve (measured exact at a quarter, a
        half and three quarters, of a joint turned wholly, in part and not at all)."""
        values, out = self.values, {}
        for joint in self.joints:
            said = solved.get(joint.id)
            if not said:
                continue
            own = {plug: value if values.source(joint, plug) is None else values.own(joint, plug) for plug, value in said.items()}
            mixed = {plug: value for plug, value in said.items() if plug.startswith("translate")}
            if any(plug.startswith("rotate") for plug in said):
                order = int(values.number(joint, "rotateOrder"))
                was, now = ([held[f"rotate{a}"] for a in "XYZ"] for held in (own, said))
                turn = MaMatrix.from_quaternion(MaMatrix.slerp(MaMatrix.spun(was, order), MaMatrix.spun(now, order), share))
                mixed.update({f"rotate{a}": v for a, v in zip("XYZ", MaMatrix.nearest(MaMatrix.euler(turn, order), now, order))})
            out[joint.id] = mixed
        return out

    # ------------------------------------------------------------- the pieces
    def _above(self) -> Matrix:
        return self.values.under(self.joints[0])

    def _aside(self, joint: MaNode) -> Matrix:
        """The size of what *joint* hangs in that it sets aside (*Segment Scale Compensate*), between
        its own turn and its place: what takes that to the frame it turns in."""
        kept = self.values.get(joint, "segmentScaleCompensate")
        return MaMatrix.scaling(self.values.three(joint, "inverseScale")) if kept else MaMatrix.IDENTITY

    def _offset(self, node: MaNode) -> Matrix:
        """What the chain's *node* stands by in the joint before it: its offset parent matrix, then
        each group between the two, which no solve turns. None of the first joint's nor
        the handle's, which are part of what each hangs in (``MaEval.under``), nor one a network
        sets, which may read the chain; the effector's is its end joint's, wired as Maya's own
        command wires it."""
        if node in (self.joints[0], self.handle):
            return MaMatrix.IDENTITY
        plug = "offsetParentMatrix"
        fed = self.values.source(node, plug)
        still = fed is None or fed[1] == plug and self.values.source(*fed) is None
        return MaMatrix.product(self.values.matrix(node, plug) if still else MaMatrix.IDENTITY, self.values.past_groups(node))

    def _stood(self, joint: MaNode, turn: Matrix, move: Sequence[float]) -> Matrix:
        """What *joint* turned by *turn* at *move* takes to what it hangs under."""
        return MaMatrix.mul(self.values.jointed(joint, turn, move), self._offset(joint))

    def _tip(self, node: MaNode) -> List[float]:
        """Where *node* of the chain stands in what it hangs under."""
        return list(MaMatrix.point(self.values.three(node, "translate"), self._offset(node)))

    def _worlds(self, turns: Sequence[Matrix], moves: Sequence[Sequence[float]]) -> List[Matrix]:
        at, out = self._above(), []
        for joint, turn, move in zip(self.joints, turns, moves):
            at = MaMatrix.mul(self._stood(joint, turn, move), at)
            out.append(at)
        return out

    def _turn_of(self, joint: MaNode, world: Matrix, above: Matrix) -> Matrix:
        """The ``rotate`` that gives *joint* the world rotation *world* under *above*."""
        under = MaMatrix.parts(MaMatrix.mul(self._offset(joint), above))[2]
        return self._own_turn(joint, MaMatrix.mul(world, MaMatrix.inverse(under)))

    def _own_turn(self, joint: MaNode, inside: Matrix) -> Matrix:
        """The ``rotate`` that gives *joint* the turn *inside* in what it hangs in."""
        axis, orient = (MaMatrix.inverse(MaMatrix.rotation(self.values.three(joint, plug))) for plug in ("rotateAxis", "jointOrient"))
        return MaMatrix.product(axis, inside, orient)

    def _channels(self, joint: MaNode, turn: Matrix, near: Sequence[float] = ()) -> Dict[str, float]:
        """*turn* as *joint*'s channels, spelled as near as can be to the angles *near*: what the
        joint's limits hold is a spelling, not a turn."""
        order = int(self.values.number(joint, "rotateOrder"))
        angles = MaMatrix.euler(turn, order)
        return {f"rotate{a}": v for a, v in zip("XYZ", MaMatrix.nearest(angles, near, order) if near else angles)}

    #: How near to minus one the cosine of the turn from the way a chain points to its goal is where that
    #: is half a turn about an axis of the chain's own: to a sine of 2.5e-7 (measured in Maya 2025).
    BEHIND = 3e-14

    @staticmethod
    def swing(a: Sequence[float], b: Sequence[float], behind: float = BEHIND) -> Matrix:
        """The shortest turn from direction *a* to *b*: where they oppose, as near as *behind*
        (``MaMatrix.opposed``), the one Maya's solvers take (``MaMatrix.aside``; measured in Maya 2025)."""
        axis = MaMatrix.cross(a, b)
        size = math.sqrt(MaMatrix.dot(axis, axis))
        if MaMatrix.dot(a, b) < 0.0 and MaMatrix.opposed(a, b, behind):
            return MaMatrix.about(MaMatrix.aside(a), math.pi)
        if size < 1e-12:
            return list(MaMatrix.IDENTITY)
        return MaMatrix.about(axis, math.atan2(size, MaMatrix.dot(a, b)))

    # ------------------------------------------------------------ bent chains
    #: How near straight a joint stands and is (radians).
    STRAIGHT = 1e-6
    #: How little of what one angle of a chain bends another does, a share, to bend nothing; and
    #: how near, a share of its length, two places are one (:meth:`astray`).
    ALONE, NEAR = 1e-3, 1e-3
    #: How near, a share of it, two joints stand as far off the line of a chain to Maya, which
    #: bends it by the first of them (measured in Maya 2025: a gap of 1.5e-12 tells, one of 1.5e-13 does not).
    EVEN = 1e-12

    @staticmethod
    def _long(way: Sequence[float]) -> float:
        return math.sqrt(MaMatrix.dot(way, way))

    @classmethod
    def hinge(cls, ways: Sequence[Sequence[float]], near: float = EVEN) -> Optional[List[float]]:
        """What a chain of the bones *ways* bends about, as they lie at the angles its joints
        prefer: the normal of the line from its start to its end and the joint that stands
        farthest off that (measured in Maya 2025, three joints to six, either side of the line
        and off any one plane), the first of those as far; ``None`` for a chain that runs
        straight, which bends about none. Two are as far within *near*, a share of it:
        Maya's own is :attr:`EVEN`, and whoever holds *ways* less finely than the file says how much."""
        found = cls.farthest(ways, near)
        return found[0] if found else None

    @classmethod
    def farthest(cls, ways: Sequence[Sequence[float]], near: float = EVEN) -> List[List[float]]:
        """What each joint that stands farthest off the line of a chain would have it bend about
        (:meth:`hinge`), in their order: more than one where they stand as far, within *near*."""
        reach, at, normals = [sum(v) for v in zip(*ways)], [0.0, 0.0, 0.0], []
        for way in ways[:-1]:
            at = [a + b for a, b in zip(at, way)]
            normals.append(MaMatrix.cross(at, reach))
        most, whole = max(map(cls._long, normals), default=0.0), sum(map(cls._long, ways))
        if most <= cls.STRAIGHT * whole * cls._long(reach):
            return []
        return [[v / cls._long(normal) for v in normal] for normal in normals if cls._long(normal) >= most * (1.0 - near)]

    #: How near, a share of its bone, two axes of a lone joint run as little along that, for
    #: whoever holds the bone in single precision: far finer than any two a person sets apart.
    LONE = 1e-5

    @classmethod
    def lone_hinge(cls, tip: Sequence[float], near: float = 0.0) -> List[float]:
        """What a rotate plane's one joint holds its pole's plane by, as it bends about nothing:
        the axis of its own its bone (*tip*) runs least along, the last of those as little
        (measured in Maya 2025, whatever angles the joint prefers). Two are as little within
        *near*, a share of the bone: Maya's own is none, down to a file's own rounding."""
        most = min(abs(v) for v in tip) + near * cls._long(tip)
        held = max(axis for axis in range(3) if abs(tip[axis]) <= most)
        return [float(axis == held) for axis in range(3)]

    @classmethod
    def lone_twist(cls, tip: Sequence[float]) -> float:
        """How far, in degrees about its bone *tip*, the axis a lone joint's plane is said to be held
        by (:meth:`lone_hinge` within :attr:`LONE`) stands past the one Maya's solver takes: what
        a handle's own twist is short of the one said."""
        ours, said = (MaMatrix.cross(tip, cls.lone_hinge(tip, near)) for near in (0.0, cls.LONE))
        return math.degrees(math.atan2(MaMatrix.dot(MaMatrix.cross(ours, said), tip) / cls._long(tip), MaMatrix.dot(ours, said)))

    @property
    def scale(self) -> float:
        """How many times its own longest bone the length is that Maya's solver tells how far by as
        it bends this chain: the longest bone of the chain set up before it on that solver as the
        file is opened, each as the last of its wires is made; its own once a bone of it moves or grows
        (measured in Maya 2025; a person who changes one there has its own from then on). 1.0
        where one angle alone bends the chain, which goes the one way by any."""
        if self._scale is None:
            before, self._scale = self._before, 1.0
            if before is not None and not self._stretches and not before._stretches:
                _worlds, bones, rest, _limits = self._chained()
                bent = sorted(map(abs, MaBend.slope(lambda angles: sum(sum(v) ** 2 for v in zip(*bones([*rest[:3], *angles]))), rest[3:])))
                if len(bent) > 1 and bent[-2] > self.ALONE * bent[-1]:
                    self._scale = before._longest() / self._longest()
        return self._scale

    #: How many centimeters what a chain carries may stand off as it bends off its hinge (:meth:`off_hinge`),
    #: and the chain be one that bends about it; and how long that is at the least.
    HINGED, CARRIED = 0.01, 10.0

    @classmethod
    def off_hinge(cls, bend: MaBend, carried: Callable[[Sequence[float]], Sequence[float]], size: float) -> Tuple[float, float]:
        """``(centimeters, degrees)``: how far off the one hinge it rests by *bend* has the end of its longest
        bone, or of what hangs on a short one, by *carried* (``MaBend.leans``); *size*: how many
        centimeters a length of its is."""
        turn = bend.leans(carried)
        return turn * max(size * bend.longest, cls.CARRIED), math.degrees(turn)

    @property
    def hinged(self) -> bool:
        """Whether its solver bends the chain about the one hinge it rests by."""
        return self.leans[0] <= self.HINGED

    @property
    def leans(self) -> Tuple[float, float]:
        """How far off the one hinge it rests by its solver bends the chain (:meth:`off_hinge`): none for a lone joint, or a chain that rests straight and does not bend."""
        worlds, bones, rest, limits = self._chained()
        hinge = self.hinge(bones(rest)) if len(self.joints) > 1 else None
        if hinge is None:
            return 0.0, 0.0

        def turned(angles: Sequence[float]) -> Matrix:
            return MaMatrix.parts(worlds(angles)[-1])[2]

        own = MaMatrix.vector(hinge, MaMatrix.inverse(turned(rest)))
        above = self._above()
        size = max(self._long(above[4 * row : 4 * row + 3]) for row in range(3))
        return self.off_hinge(MaBend(bones, rest, limits, self.scale), lambda angles: MaMatrix.vector(own, turned(angles)), size)

    def turns_about(self, joint: MaNode) -> str:
        """The axes of its own, by their letters, its solver turns *joint* about: all of the chain's first, those
        the bend goes by of another."""
        at = self.joints.index(joint)
        if not at:
            return "XYZ"
        _worlds, bones, rest, limits = self._chained()
        bend = MaBend(bones, rest, limits, self.scale)
        far = [abs(a - b) for a, b in zip(bend.reached(0.7 * bend.length), bend.rest)][3 * at : 3 * at + 3]
        return "".join(axis for axis, turn in zip("XYZ", far) if turn > 1e-3)

    @property
    def _stretches(self) -> bool:
        """Whether anything moves a joint of the chain along its bone, or sizes one."""
        moved = [*self.joints[1:], *([self.end] if self.end else [])]
        wired = (*((joint, "translate") for joint in moved), *((joint, "scale") for joint in self.joints))
        return any(self.values.source(joint, f"{what}{axis}") is not None for joint, what in wired for axis in "XYZ")

    def _longest(self) -> float:
        _worlds, bones, rest, _limits = self._chained()
        return max(map(self._long, bones(rest)))

    def _chained(self) -> Tuple[Callable[[Sequence[float]], List[Matrix]], Callable[[Sequence[float]], List[List[float]]], List[float], List[MaBend.Sides]]:
        """``(worlds, bones, rest, limits)`` of the chain, in the frame its first joint turns in, from that joint: each
        joint's matrix, and each bone, at the angles of every joint; those they prefer; what they
        are held within. How far off that joint stands costs none of them a digit. Of two bones that run
        straight under a rotate plane, with nothing said of the second joint, Maya has that prefer
        a right angle about its Y axis (measured in Maya 2025: its solver writes it there)."""
        values, joints = self.values, self.joints
        effector = values.scene.nodes[self.handle.sources["endEffector"][0]]
        moves = [[0.0, 0.0, 0.0], *(values.three(j, "translate") for j in joints[1:])]
        tip, orders = self._tip(effector), [int(values.number(j, "rotateOrder")) for j in joints]
        still = [self._stood(joint, MaMatrix.IDENTITY, move) for joint, move in zip(joints, moves)]
        axes = [MaMatrix.rotation(values.three(joint, "rotateAxis")) for joint in joints]
        sizes = [MaMatrix.mul(MaMatrix.scaling(values.three(j, "scale")), MaMatrix.shearing(values.three(j, "shear"))) for j in joints]
        # What stands on either side of each joint's own turn, which alone moves.
        inner = [MaMatrix.mul(size, axis) for size, axis in zip(sizes, axes)]
        outer = [MaMatrix.mul(MaMatrix.inverse(side), local) for side, local in zip(inner, still)]

        aside = self._aside(joints[0])
        limits = [values.limits(joint).get(f"rotate{axis}") for joint in joints for axis in "XYZ"]

        def worlds(angles: Sequence[float]) -> List[Matrix]:
            above, out = aside, []
            for at, (side, other) in enumerate(zip(inner, outer)):
                above = MaMatrix.product(side, MaMatrix.rotation(angles[3 * at : 3 * at + 3], orders[at]), other, above)
                out.append(above)
            return out

        def bones(angles: Sequence[float]) -> List[List[float]]:
            held = worlds(angles)
            stands = [m[12:15] for m in held] + [MaMatrix.point(tip, held[-1])]
            return [[b - a for a, b in zip(p, q)] for p, q in zip(stands, stands[1:])]

        rest = [float(v) for joint in joints for v in values.three(joint, "preferredAngle")]
        if self.kind == "ikRPsolver" and len(joints) == 2 and max(map(abs, (*rest[3:], *values.three(joints[1], "jointOrient")))) < self.STRAIGHT and self.hinge(bones(rest)) is None:
            rest[4] = math.pi / 2.0
        rest = [values.between(angle, sides) for angle, sides in zip(rest, limits)]
        return worlds, bones, rest, limits

    def _aimed(self) -> Tuple[Matrix, Matrix, List[float]]:
        """``(inward, goal, aim)``: what brings what the handle hangs in into the frame the chain's first
        joint turns in, which that stands in the middle of; where the handle stands there, by its own
        channels, not where a solve leaves it; and the way to it from the first joint."""
        values, said, place = self.values, {}, [-v for v in self.values.three(self.joints[0], "translate")]
        for what in ("translate", "rotate"):
            said[what] = [float(values.own(self.handle, f"{what}{a}") or 0.0) for a in "XYZ"]
        inward = MaMatrix.product(values.under(self.handle), MaMatrix.inverse(self._above()), MaMatrix.translation(place), self._aside(self.joints[0]))
        goal = MaMatrix.mul(values.local(self.handle, said), inward)
        return inward, goal, goal[12:15]

    @property
    def far(self) -> float:
        """How far its goal stands from the first joint, in the frame that turns in."""
        return self._long(self._aimed()[2])

    @property
    def over(self) -> float:
        """How far the bone that crosses the end of a spline's curve ends from the way its joint
        has to that end, for it goes on along the curve's: 0 where none crosses it."""
        crossed: List[float] = []
        self._spline(crossed)
        return max(crossed, default=0.0)

    def _bend(self, single: bool, scale: Optional[float] = None) -> Dict[int, Dict[str, float]]:
        """The joints bent from their preferred angles until they reach (``MaBend``), which leaves a chain
        that rests straight as it is,
        then swung to the goal, the side the chain bends to at those angles toward the pole:
        all of it in the frame the chain's first joint turns in, as Maya works it out (measured in
        Maya 2025: under an uneven parent the world gives another bend, and so does that parent under
        a joint that sets its size aside); by *scale* in place of its own."""
        values, joints = self.values, self.joints
        effector = values.scene.nodes[self.handle.sources["endEffector"][0]]
        tip = self._tip(effector)
        worlds, bones, rest, limits = self._chained()
        ways = bones(rest)
        inward, goal, aim = self._aimed()
        far = self._long(aim)
        pole = MaMatrix.vector(values.three(self.handle, "poleVector"), inward)
        if far < 1e-9:
            return {}

        hinge = self.hinge(ways)  # the plane it rests in
        angles = rest
        if hinge is not None:
            chain = (self.scale if scale is None else scale, *rest, *(sides and tuple(sides) for sides in limits), *map(tuple, ways))
            angles = self._bends.setdefault(chain, MaBend(bones, rest, limits, chain[0])).reached(far)
        bent = [MaMatrix.parts(m)[2] for m in worlds(angles)]
        now = [sum(v) for v in zip(*bones(angles))]
        if single:
            # As near the handle's own rotation as the reach lets it be: that as the quaternion
            # of its numbers as they stand, the size of what it hangs in with them and none of its own
            # (Maya shears one a person parents under an uneven node), read in the axes the first
            # joint's orient gives (measured: under none and even parents its turn).
            orient, size = MaMatrix.rotation(values.three(joints[0], "jointOrient")), [v or 1.0 for v in values.three(self.handle, "scale")]
            small = MaMatrix.inverse(MaMatrix.mul(MaMatrix.scaling(size), MaMatrix.shearing(values.three(self.handle, "shear"))))
            read = MaMatrix.from_quaternion(MaMatrix.quaternion(MaMatrix.product(small, goal, MaMatrix.inverse(orient))))
            last = MaMatrix.parts(MaMatrix.mul(self._offset(effector), bent[-1]))[2]  # as the effector is turned
            turn = MaMatrix.product(MaMatrix.inverse(last), read, orient)
            turn = MaMatrix.mul(turn, self.swing(MaMatrix.vector(now, turn), aim))
        else:
            turn = self.swing(now, aim)
            if hinge is None:  # it turns whole, as a lone joint does
                along = tip if len(joints) == 1 else MaMatrix.vector(now, MaMatrix.inverse(bent[0]))
                hinge = MaMatrix.vector(self.lone_hinge(along), bent[0])
            line = [v / far for v in aim]
            knee = MaMatrix.vector(MaMatrix.cross(hinge, now), turn)  # square to the reach, in its plane
            knee = [-v for v in knee]
            side = MaMatrix.dot(pole, line)
            wanted = [a - side * b for a, b in zip(pole, line)]
            if MaMatrix.dot(wanted, wanted) > 1e-12:
                angle = math.atan2(MaMatrix.dot(MaMatrix.cross(knee, wanted), line), MaMatrix.dot(knee, wanted))
                turn = MaMatrix.mul(turn, MaMatrix.about(line, angle + values.number(self.handle, "twist")))
        out = {}
        for at, (joint, world) in enumerate(zip(joints, bent)):
            if at:  # as it bends: the swing to the goal is the first's alone
                out[joint.id] = {f"rotate{a}": v for a, v in zip("XYZ", angles[3 * at : 3 * at + 3])}
                continue
            out[joint.id] = self._channels(joint, self._turn_of(joint, MaMatrix.mul(world, turn), list(MaMatrix.IDENTITY)))
        return out

    # --------------------------------------------------------------- splines
    def _spline(self, crossed: Optional[List[float]] = None) -> Dict[int, Dict[str, float]]:
        """The chain stood along its curve. Maya works each joint out in the frame it turns in:
        what it hangs in, less the size it sets aside (measured in Maya 2025, exact however that is
        sized, turned or mirrored). Its bone is as long there as its own scale draws it, and
        ends where the curve, seen from there, is that far from it. *crossed* is given how far one
        that crosses the curve's end ends from the way to that (:attr:`over`)."""
        values, joints = self.values, self.joints
        source = values.source(self.handle, "inCurve")
        curve = MaCurveShape.of(values, *source) if source else None
        if curve is None:
            return {}
        chain = [*joints, self.end or values.scene.nodes[self.handle.sources["endEffector"][0]]]
        above, rolled = self._above(), self._rolled(len(joints))
        at: Optional[float] = curve.domain[0]
        on = bool(values.get(self.handle, "rootOnCurve"))  # else the first stays where it is
        place = curve.at(at) if on else MaMatrix.mul(values.jointed(joints[0], MaMatrix.IDENTITY, values.three(joints[0], "translate")), above)[12:15]
        out: Dict[int, Dict[str, float]] = {}
        for i, (joint, after) in enumerate(zip(joints, chain[1:])):
            frame = self._turns_in(joint, above)
            back = MaMatrix.inverse(frame)
            here, run = MaMatrix.point(place, back), curve.through(back)
            lies = MaMatrix.vector(self._tip(after), MaMatrix.mul(MaMatrix.scaling(values.three(joint, "scale")), MaMatrix.shearing(values.three(joint, "shear"))))
            was, (at, on, there) = at, self._stride(run, at, on, here, self._long(lies))
            if crossed is not None and at is None and was is not None:
                way = [a - b for a, b in zip(run.at(run.domain[1]), here)]
                share = self._long(lies) / (self._long(way) or 1.0)
                crossed.append(math.dist(there, [a + b * share for a, b in zip(here, way)]))
            own = self._own_turn(joint, rolled(i, lies, [b - a for a, b in zip(here, there)], place, back))
            move = MaMatrix.point(place, MaMatrix.inverse(MaMatrix.mul(self._offset(joint), above)))
            out[joint.id] = {**self._channels(joint, own), **{f"translate{a}": v for a, v in zip("XYZ", move)}}
            above, place = MaMatrix.mul(self._stood(joint, own, move), above), MaMatrix.point(there, frame)
        if self.end:
            move = MaMatrix.point(place, MaMatrix.inverse(MaMatrix.mul(self._offset(self.end), above)))
            out[self.end.id] = {f"translate{a}": v for a, v in zip("XYZ", move)}
        return out

    def _turns_in(self, joint: MaNode, above: Matrix) -> Matrix:
        """The frame *joint* turns in under *above*, about no place: less the size it sets aside
        (:meth:`_aside`)."""
        return [*MaMatrix.product(MaMatrix.inverse(self._aside(joint)), self._offset(joint), above)[:12], 0.0, 0.0, 0.0, 1.0]

    @staticmethod
    def _stride(curve, at: Optional[float], on: bool, here: Sequence[float], length: float) -> Tuple[Optional[float], bool, Sequence[float]]:
        """``(the parameter, whether it is on it, the point)`` a bone of *length* ends at on *curve*
        from *here*: a straight stride from *at*, where it is there; past the curve's end
        (``None``), straight on. One that is not *on* it strides onto it, or toward its nearest
        point while that is out of reach."""
        if on and at is not None:
            at, place = curve.stride(at, length)
            return at, True, place
        if on:
            slope = curve.at(curve.domain[1], slope=True)
            size = math.sqrt(MaMatrix.dot(slope, slope)) or 1.0
            return None, True, tuple(p + s / size * length for p, s in zip(here, slope))
        near = curve.nearest(here)
        goal = curve.at(near)
        gap = math.dist(goal, here)
        if gap >= length:
            return at, False, tuple(p + (c - p) / gap * length for p, c in zip(here, goal))
        at, place = curve.stride(near, length, here)
        return at, True, place

    def unrolled(self) -> str:
        """What sets a spline chain's twist where that is not worked out here (:meth:`_rolled`):
        a ramp that is no plain one (``MaRamp.of``), the way its joints lay when the control was
        set, or a Forward and an Up along one axis, which Maya turns by what its rounding leaves;
        nothing for any other."""
        values, handle = self.values, self.handle
        if self.kind != "ikSplineSolver" or not values.get(handle, "dTwistControlEnable"):
            return ""
        if values.number(handle, "dTwistValueType") == 2 and self._ramped(2) is None:
            return "a ramp"
        if any(a and b for a, b in zip(self.FRONTS[int(values.number(handle, "dForwardAxis"))], self.TOPS[int(values.number(handle, "dWorldUpAxis"))][0])):
            return "a Forward and an Up along one axis"
        return "" if values.number(handle, "dWorldUpType") < len(self.UP_TYPES) else "the Relative up"

    def _ramped(self, count: int) -> Optional[List[float]]:
        """How far its ramp turns each of its *count* turned joints, in radians; None where it is
        not worked out. One nothing is plugged in for turns none (measured)."""
        fed = self.values.source(self.handle, "dTwistRamp")
        if fed is None:
            return [0.0] * count
        ramp, most = MaRamp.of(self.values, fed[0]), math.radians(self.values.number(self.handle, "dTwistRampMult"))
        return None if ramp is None else [most * share for share in ramp.turns(count)]

    def _rolled(self, count: int) -> Callable[[int, Sequence[float], Sequence[float], Sequence[float], Matrix], Matrix]:
        """What turns each of its *count* bones in the frame its joint turns in (:meth:`_turns_in`),
        by which it is, the way it *lies* unturned, the *way* it goes, the *place* in the world it
        begins and what takes the world *back* into that frame. Each swings onto its way from no turn
        of its own, and rolls about it (measured exact): with no twist control on, the first by
        the roll, each after it by an even part of the twist; else by the angle that takes its own
        up to where those controls say up is, swept in the world evenly from the start's to
        the end's, and its twist, of which the first takes no part of a Start/End one. That angle
        is told about the axis the handle calls forward, wherever the bone runs, by the axes the
        joint has under its Rotate Axis; *Closest* has the up at whichever end of its own is less
        than a right angle from it, by no frame before."""
        values, handle, last = self.values, self.handle, max(count - 1, 1)
        roll, twist = values.number(handle, "roll"), values.number(handle, "twist")

        def rolled(turned: Callable[..., float]) -> Callable[..., Matrix]:
            def one(i: int, lies: Sequence[float], way: Sequence[float], place: Sequence[float], back: Matrix) -> Matrix:
                axis, orient = (MaMatrix.rotation(values.three(self.joints[i], plug)) for plug in ("rotateAxis", "jointOrient"))
                rest = MaMatrix.mul(axis, orient)
                swing = self.swing(MaMatrix.vector(lies, rest), way, values.STRAIGHT_BACK)
                return MaMatrix.product(rest, swing, MaMatrix.about(way, turned(i, MaMatrix.mul(orient, swing), place, back)))

            return one

        if not values.get(handle, "dTwistControlEnable"):
            return rolled(lambda i, *_stands: twist / last if i else roll)
        kind = int(values.number(handle, "dWorldUpType"))
        by, ends = self.UP_TYPES[kind] if kind < len(self.UP_TYPES) else (0, False)
        start, valued = 0.0, values.number(handle, "dTwistValueType")
        if valued == 1:  # Start/End, which hold degrees
            start, twist = (math.radians(values.number(handle, f"dTwist{at}")) for at in ("Start", "End"))
        ramped = (self._ramped(count) or [0.0] * count) if valued == 2 else None
        forward, (own_up, nearer) = self.FRONTS[int(values.number(handle, "dForwardAxis"))], self.TOPS[int(values.number(handle, "dWorldUpAxis"))]

        def faced(at: Sequence[float], end: str = "") -> List[float]:
            return values.upward(by, at, values.three(handle, f"dWorldUpVector{end}"), values.matrix(handle, f"dWorldUpMatrix{end}"))

        def upright(i: int, stands: Matrix, place: Sequence[float], back: Matrix) -> float:
            up = MaMatrix.vector(MaMatrix.swept(faced(place), faced(place, "End"), i / last) if ends else faced(place), back)
            front, own = MaMatrix.vector(forward, stands), MaMatrix.vector(own_up, stands)
            along, across = MaMatrix.dot(own, up), MaMatrix.dot(front, MaMatrix.cross(own, up))
            if nearer and along < 0.0:
                along, across = -along, -across
            return math.atan2(across, along) + roll + (ramped[i] if ramped else start + (twist - start) * i / last if i else 0.0)

        return rolled(upright)

# !/usr/bin/python
# coding=utf-8
"""The joints an IK handle of a ``.ma`` moves, posed with no Maya.

A file states what its solvers gave at the frame it was saved on, where the scene had
drawn it; any other frame is solved here: a rotate plane or single chain handle
exactly for two bones, a spline handle by the joints' places along the curve.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_text import MaNode


class MaIk:
    """One handle's joints, posed at the frame *values* stands at."""

    #: The solvers worked out here.
    SOLVERS = ("ikRPsolver", "ikSCsolver", "ik2Bsolver", "ikSpringSolver", "ikSplineSolver")

    def __init__(self, values, handle: MaNode, joints: List[MaNode], end: Optional[MaNode]):
        self.values, self.handle, self.joints, self.end = values, handle, joints, end

    @classmethod
    def chains(cls, values) -> Dict[int, "MaIk"]:
        """``{joint id: the handle that turns it}``."""
        out: Dict[int, MaIk] = {}
        nodes = values.scene.nodes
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
                joints.append(at)
                if at.id == start[0] or not at.parents:
                    break
                at = nodes[at.parents[0]]
            if at is None or at.id != start[0]:
                continue
            solve = cls(values, handle, joints[::-1], nodes[tip[0]] if tip else None)
            out.update({joint.id: solve for joint in joints})
        return out

    @property
    def kind(self) -> str:
        """The solver that turns the chain."""
        solver = self.values.source(self.handle, "ikSolver")
        return solver[0].type if solver else "ikRPsolver"

    def stated(self) -> bool:
        """Whether the file says how the solver left the joints."""
        return any(f"rotate{a}" in joint.values for joint in self.joints for a in "XYZ")

    def pose(self) -> Dict[int, Dict[str, float]]:
        """``{joint id: {channel: value}}``; empty where the handle lets go or its solver
        is none of these."""
        if self.values.number(self.handle, "ikBlend", 1.0) < 0.5:
            return {}
        if self.kind == "ikSplineSolver":
            return self._spline()
        return self._bend(self.kind == "ikSCsolver") if self.kind in self.SOLVERS else {}

    # ------------------------------------------------------------- the pieces
    def _above(self) -> Matrix:
        return self.values.above(self.joints[0])

    def _own(self, joint: MaNode, turn: Matrix, move: Sequence[float]) -> Matrix:
        """*joint*'s local matrix turned by *turn*, as :meth:`MaEval.local` composes it."""
        values = self.values
        steps = [
            MaMatrix.scaling(values.three(joint, "scale")), MaMatrix.shearing(values.three(joint, "shear")),
            MaMatrix.rotation(values.three(joint, "rotateAxis")), turn, MaMatrix.rotation(values.three(joint, "jointOrient")),
        ]  # fmt: skip
        if values.get(joint, "segmentScaleCompensate"):
            steps.append(MaMatrix.scaling([1.0 / (v or 1.0) for v in values.three(joint, "inverseScale")]))
        return MaMatrix.product(*steps, MaMatrix.translation(move))

    def _worlds(self, turns: Sequence[Matrix], moves: Sequence[Sequence[float]]) -> List[Matrix]:
        at, out = self._above(), []
        for joint, turn, move in zip(self.joints, turns, moves):
            at = MaMatrix.mul(self._own(joint, turn, move), at)
            out.append(at)
        return out

    def _turn_of(self, joint: MaNode, world: Matrix, above: Matrix) -> Matrix:
        """The ``rotate`` that gives *joint* the world rotation *world* under *above*."""
        values = self.values
        under = MaMatrix.parts(above)[2]
        inside = MaMatrix.mul(MaMatrix.mul(world, MaMatrix.inverse(under)), MaMatrix.inverse(MaMatrix.rotation(values.three(joint, "jointOrient"))))
        return MaMatrix.mul(MaMatrix.inverse(MaMatrix.rotation(values.three(joint, "rotateAxis"))), inside)

    def _channels(self, joint: MaNode, turn: Matrix) -> Dict[str, float]:
        order = int(self.values.number(joint, "rotateOrder"))
        return {f"rotate{a}": v for a, v in zip("XYZ", MaMatrix.euler(turn, order))}

    @staticmethod
    def _about(axis: Sequence[float], angle: float) -> Matrix:
        size = math.sqrt(MaMatrix.dot(axis, axis)) or 1.0
        s = math.sin(angle / 2) / size
        return MaMatrix.from_quaternion((axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2)))

    @staticmethod
    def _swing(a: Sequence[float], b: Sequence[float]) -> Matrix:
        """The shortest turn from direction *a* to *b*."""
        axis = MaMatrix.cross(a, b)
        size = math.sqrt(MaMatrix.dot(axis, axis))
        if size < 1e-12:
            return list(MaMatrix.IDENTITY)
        return MaIk._about(axis, math.atan2(size, MaMatrix.dot(a, b)))

    # ------------------------------------------------------------ bent chains
    def _bend(self, single: bool) -> Dict[int, Dict[str, float]]:
        """The joints bent in the plane their preferred angles bend them in, alike, until
        they reach; then swung to the goal, the knee toward the pole."""
        values, joints = self.values, self.joints
        turns = [MaMatrix.rotation(values.three(j, "preferredAngle"), int(values.number(j, "rotateOrder"))) for j in joints]
        worlds = self._worlds(turns, [values.three(j, "translate") for j in joints])
        effector = values.scene.nodes[self.handle.sources["endEffector"][0]]
        stands = [m[12:15] for m in worlds] + [MaMatrix.point(values.three(effector, "translate"), worlds[-1])]
        bones = [[b - a for a, b in zip(p, q)] for p, q in zip(stands, stands[1:])]
        goal = values.world(self.handle)
        aim = [a - b for a, b in zip(goal[12:15], stands[0])]
        far = math.sqrt(MaMatrix.dot(aim, aim))
        pole = MaMatrix.vector(values.three(self.handle, "poleVector"), values.above(self.handle))
        if far < 1e-9:
            return {}

        hinge, most = MaMatrix.cross(aim, pole), 1e-6
        for a, b in zip(bones, bones[1:]):
            normal = MaMatrix.cross(a, b)
            size = math.sqrt(MaMatrix.dot(normal, normal))
            if size > most * math.sqrt(MaMatrix.dot(a, a) * MaMatrix.dot(b, b)):
                hinge, most = normal, size / math.sqrt(MaMatrix.dot(a, a) * MaMatrix.dot(b, b))
        size = math.sqrt(MaMatrix.dot(hinge, hinge)) or 1.0
        hinge = [v / size for v in hinge]
        bends = [math.atan2(MaMatrix.dot(MaMatrix.cross(a, b), hinge), MaMatrix.dot(a, b)) for a, b in zip(bones, bones[1:])]
        if bends and not any(abs(v) > 1e-6 for v in bends):
            bends = [1e-3] * len(bends)  # straight at rest: it folds toward the pole

        def stood(share: float) -> List[Matrix]:
            """How far each bone is turned about the hinge, bent by *share* of its rest."""
            out, angle = [list(MaMatrix.IDENTITY)], 0.0
            for bend in bends:
                angle += (share - 1) * bend
                out.append(self._about(hinge, angle))
            return out

        def end(share: float) -> List[float]:
            return [sum(v) for v in zip(*(MaMatrix.vector(b, t) for b, t in zip(bones, stood(share))))]

        share = 1.0
        if bends:
            low, high = 0.0, math.pi / max(abs(v) for v in bends)
            for _ in range(60):
                share = (low + high) / 2
                reach = end(share)
                low, high = (share, high) if math.sqrt(MaMatrix.dot(reach, reach)) > far else (low, share)
        bent = [MaMatrix.mul(MaMatrix.parts(m)[2], t) for m, t in zip(worlds, stood(share))]
        now = end(share)
        if single:
            # As near the handle's own rotation as the reach lets it be.
            turn = MaMatrix.mul(MaMatrix.inverse(bent[-1]), MaMatrix.parts(goal)[2])
            turn = MaMatrix.mul(turn, self._swing(MaMatrix.vector(now, turn), aim))
        else:
            turn = self._swing(now, aim)
            if bends:
                line = [v / far for v in aim]
                knee = MaMatrix.vector(MaMatrix.cross(hinge, now), turn)  # square to the reach, in its plane
                knee = [-v for v in knee]
                side = MaMatrix.dot(pole, line)
                wanted = [a - side * b for a, b in zip(pole, line)]
                if MaMatrix.dot(wanted, wanted) > 1e-12:
                    angle = math.atan2(MaMatrix.dot(MaMatrix.cross(knee, wanted), line), MaMatrix.dot(knee, wanted))
                    turn = MaMatrix.mul(turn, self._about(line, angle + values.number(self.handle, "twist")))
        above, out = self._above(), {}
        for joint, world in zip(joints, bent):
            own = self._turn_of(joint, MaMatrix.mul(world, turn), above)
            out[joint.id] = self._channels(joint, own)
            above = MaMatrix.mul(self._own(joint, own, values.three(joint, "translate")), above)
        return out

    # --------------------------------------------------------------- splines
    def _spline(self) -> Dict[int, Dict[str, float]]:
        from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape

        values, joints = self.values, self.joints
        source = values.source(self.handle, "inCurve")
        curve = MaCurveShape.of(values, *source) if source else None
        if curve is None:
            return {}
        chain = [*joints, self.end or values.scene.nodes[self.handle.sources["endEffector"][0]]]
        above = self._above()
        scale = MaMatrix.parts(above)[0][0]
        lengths = []
        for joint, after in zip(chain, chain[1:]):
            own = values.number(joint, "scaleX", 1.0)
            lengths.append(math.sqrt(sum(v * v for v in values.three(after, "translate"))) * abs(own) * scale)
            if not values.get(after, "segmentScaleCompensate"):
                scale *= own
        places = self._strides(curve, lengths)
        if not values.get(self.handle, "rootOnCurve"):
            own = MaMatrix.mul(self._own(joints[0], MaMatrix.IDENTITY, values.three(joints[0], "translate")), above)[12:15]
            shift = [a - b for a, b in zip(own, places[0])]
            places = [tuple(a + b for a, b in zip(p, shift)) for p in places]
        ways = [[b - a for a, b in zip(p, q)] for p, q in zip(places, places[1:])]
        turns = self._rolled(chain, ways, lengths)
        out: Dict[int, Dict[str, float]] = {}
        for i, (joint, turn) in enumerate(zip(joints, turns)):
            move = MaMatrix.point(places[i], MaMatrix.inverse(above))
            own = self._turn_of(joint, turn, above)
            out[joint.id] = {**self._channels(joint, own), **{f"translate{a}": v for a, v in zip("XYZ", move)}}
            above = MaMatrix.mul(self._own(joint, own, move), above)
        if self.end:
            move = MaMatrix.point(places[-1], MaMatrix.inverse(above))
            out[self.end.id] = {f"translate{a}": v for a, v in zip("XYZ", move)}
        return out

    @staticmethod
    def _strides(curve, lengths: Sequence[float]) -> List[Tuple[float, ...]]:
        """Where a chain of bones of *lengths* stands with every joint on *curve*: each a
        straight stride from the last; past the curve's end, straight on."""
        at: Optional[float] = curve.domain[0]
        places = [curve.at(at)]
        for length in lengths:
            if at is None:  # off the end already: straight on
                slope = curve.at(curve.domain[1], slope=True)
                size = math.sqrt(MaMatrix.dot(slope, slope)) or 1.0
                places.append(tuple(p + s / size * length for p, s in zip(places[-1], slope)))
                continue
            at, place = curve.stride(at, length)
            places.append(place)
        return places

    def _rolled(self, chain, ways, lengths) -> List[Matrix]:
        """Each bone's world rotation: down to the next of *chain*, rolled from the start's up to the
        end's, as the handle's twist controls say."""
        values, handle = self.values, self.handle
        roll, twist = values.number(handle, "roll"), values.number(handle, "twist")
        shared = [sum(lengths[:i]) / (sum(lengths) or 1.0) for i in range(len(ways))]
        if not values.get(handle, "dTwistControlEnable"):
            first = MaMatrix.parts(MaMatrix.mul(self._own(self.joints[0], MaMatrix.rotation(values.three(self.joints[0], "preferredAngle")), (0, 0, 0)), self._above()))[2]
            turns, turn = [], first
            for after, w, share in zip(chain[1:], ways, shared):
                way = values.three(after, "translate")  # a bone lies along its child's place
                turn = MaMatrix.mul(turn, self._swing(MaMatrix.vector(way, turn), w))
                turns.append(MaMatrix.mul(turn, self._about(w, roll + twist * share)))
            return turns
        kind = int(values.number(handle, "dWorldUpType"))
        ups = []
        for matrix, vector in (("dWorldUpMatrix", "dWorldUpVector"), ("dWorldUpMatrixEnd", "dWorldUpVectorEnd")):
            m, v = values.matrix(handle, matrix), values.three(handle, vector)
            ups.append(list(MaMatrix.vector(v, m)) if kind in (3, 4, 6) else v if kind == 5 else [0.0, 1.0, 0.0])
        if kind in (3, 5, 0):  # one up for the whole chain
            ups[1] = ups[0]
        side = int(values.number(handle, "dWorldUpAxis"))
        own_up = ((0, 1, 0), (0, -1, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (1, 0, 0))[side]
        front, sign = divmod(int(values.number(handle, "dForwardAxis")), 2)
        forward = tuple((1.0 - 2.0 * sign) * (i == front) for i in range(3))
        turns, last = [], max(len(ways) - 1, 1)
        for i, way in enumerate(ways):
            up = [a + (b - a) * i / last for a, b in zip(*ups)]
            turns.append(MaMatrix.mul(MaMatrix.aimed(forward, own_up, way, up), self._about(way, roll + twist * i / last)))
        return turns

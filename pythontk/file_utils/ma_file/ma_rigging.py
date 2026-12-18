# !/usr/bin/python
# coding=utf-8
"""A rig built in the text of a ``.ma``: constraints, IK handles, drivers (``MaRigBuilder``)."""

import contextlib
import math
import re
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from pythontk.core_utils.engines.rig_graph.rig_capability import RigCapability
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph
from pythontk.core_utils.engines.rig_graph.rig_plan import RigPlanner
from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText, MaWire
from pythontk.file_utils.usd.layers import UsdLayers


class _MaRigBuilderInternal:
    """Which node an id names, and each kind of record as Maya's nodes."""

    CHANNELS = {f"{what}.{axis}": f"{what}{axis.upper()}" for what in ("translate", "rotate", "scale") for axis in "xyz"}
    CHANNELS["visibility"] = "visibility"
    #: The plugs of a transform as a constraint reads them of a target: ``{its: the target's}``.
    READ = {
        "t": "tt", "rp": "trp", "rpt": "trt", "r": "tr", "ro": "tro", "s": "ts", "pm": "tpm",
        "jo": "tjo", "ssc": "tsc", "is": "tis",
    }  # fmt: skip
    #: Each constraint: what it reads of a target, what of the node it drives, and what it gives.
    CONSTRAINTS = {
        "parentConstraint": (("t", "rp", "rpt", "r", "ro", "s", "pm", "jo", "ssc", "is"), {"ro": "cro", "pim": "cpim", "rp": "crp", "rpt": "crt", "jo": "cjo"}, "tr"),
        "pointConstraint": (("t", "rp", "rpt", "pm"), {"pim": "cpim", "rp": "crp", "rpt": "crt"}, "t"),
        "orientConstraint": (("r", "ro", "pm", "jo"), {"ro": "cro", "pim": "cpim", "jo": "cjo"}, "r"),
        "scaleConstraint": (("s", "pm"), {"pim": "cpim"}, "s"),
        "aimConstraint": (("t", "rp", "rpt", "pm"), {"pim": "cpim", "t": "ct", "rp": "crp", "rpt": "crt", "ro": "cro", "jo": "cjo"}, "r"),
    }  # fmt: skip
    JOINTS = frozenset(("jo", "ssc", "is"))  # what only a joint has to be read
    SOLVERS = {"rotate_plane": "ikRPsolver", "single_chain": "ikSCsolver", "two_bone": "ikRPsolver"}
    #: ``(up_ref.kind, has an end)`` -> ``dWorldUpType``.
    SPLINE_UP = {("object", False): 1, ("object", True): 2, ("object_axis", False): 3, ("object_axis", True): 4, ("axis", False): 5, ("axis", True): 6}
    #: A local axis -> ``dForwardAxis`` / ``dWorldUpAxis``.
    SPLINE_FRONT = {(1, 0, 0): 0, (-1, 0, 0): 1, (0, 1, 0): 2, (0, -1, 0): 3, (0, 0, 1): 4, (0, 0, -1): 5}
    SPLINE_TOP = {(0, 1, 0): 0, (0, -1, 0): 1, (0, 0, 1): 3, (0, 0, -1): 4, (1, 0, 0): 6, (-1, 0, 0): 7}

    def __init__(self, scene: MaText, values: Optional[MaEval] = None, known: Optional[Mapping[int, str]] = None):
        """
        Parameters:
            scene: The file to build in.
            values: What works its nodes out; one of its own by default.
            known: ``{a node's id: what the graph's sender calls it}``, where the file
                names it otherwise: a file keeps one name for two nodes under two parents.
        """
        self.scene, self.values, self.known = scene, values or MaEval(scene), dict(known or {})
        # A joint's own turn in the file is how it was drawn, never what a solver built here left.
        self.values.saved_frame = math.nan
        self._paths: Dict[str, MaNode] = {}
        self._leaves: Dict[str, List[Tuple[List[str], MaNode]]] = {}
        #: By record: the nodes made for it, and the keys it took the place of.
        self._made: Dict[str, List[MaNode]] = {}
        self._taken: Dict[str, List[MaWire]] = {}
        self._current = ""
        #: The source's up axis, what one of its angles is in radians, and its frames a second.
        self._up, self._angle, self._fps = "y", math.radians(1.0), 24.0
        self._spent: Set[int] = set()

    # ------------------------------------------------------------------ names
    def _index(self, nodes: Iterable[MaNode]) -> None:
        """Find *nodes* by the ids a graph names them by: its path, each step what the
        sender calls it (:attr:`known`, else the file's own name) as ``UsdLayers.spelled``
        writes it (a namespace's ``:`` is no part of one)."""
        self._paths, self._leaves = {}, {}
        for node in nodes:
            chain = self.scene.chains(node.id)[0]
            path = [UsdLayers.spelled(self.known.get(uid) or self.scene.nodes[uid].name) for uid in chain]
            self._paths.setdefault("/" + "/".join(path), node)
            self._leaves.setdefault(path[-1], []).append((path[:-1], node))

    def _node(self, node_id: str) -> Optional[MaNode]:
        """The node an id of the graph names: by its whole path, else by its leaf, the one
        of several that hangs under the most of the id's own (a bone's id has its armature
        alone before it, the node every bone above it too)."""
        found = self._paths.get(node_id)
        if found is not None:
            return found
        *above, leaf = [part for part in node_id.split("/") if part] or [""]

        def shared(held: Tuple[List[str], MaNode]) -> int:
            at, count = len(held[0]), 0
            for want in reversed(above):
                if want in held[0][:at]:
                    at, count = held[0].index(want), count + 1
            return count

        named = self._leaves.get(leaf)
        return max(named, key=shared)[1] if named else None

    def _require(self, node_id: str) -> MaNode:
        node = self._node(node_id)
        if node is None:
            raise LookupError(f"no node for {node_id!r}")
        return node

    def _plug(self, plug: str) -> Tuple[MaNode, str]:
        node_id, channel = RigGraph.split_plug(plug)
        node, attr = self._require(node_id), self.CHANNELS.get(channel, channel)
        if not self.scene.long(node, attr):
            self.scene.say(node, f'addAttr -ci true -k true -sn "{attr}" -ln "{attr}" -at "double"')
        return node, attr

    @staticmethod
    def _source(record: Any, role: str) -> Optional[Mapping[str, Any]]:
        return next((source for source in record.sources if source.get("role") == role), None)

    def _world(self, vector: Sequence[float]) -> Sequence[float]:
        """A world direction of the source's, as this world holds it."""
        return RigVerify.convert_point(vector, "m", self._up, "m", "y")

    @staticmethod
    def _literal(value: Any, default: float = 1.0) -> float:
        return default if isinstance(value, dict) else float(value)

    # ------------------------------------------------------------------ nodes
    def _make(self, node_type: str, name: str, parent: Optional[MaNode] = None, *said: str) -> MaNode:
        node = self.scene.make(node_type, name, parent, *said)
        self._made.setdefault(self._current, []).append(node)
        return node

    def _free(self, *ends: Tuple[MaNode, str]) -> None:
        """Take the keys off *ends*, to be given back where the record does not hold."""
        self._taken.setdefault(self._current, []).extend(self.scene.unwire(ends))
        self.values.forget(wires=True)

    def _keyed(self, node: MaNode, *what: str) -> List[Tuple[MaNode, str]]:
        """The channels of *node* only its keys drive."""
        ends = [(node, f"{name}{axis}") for name in what for axis in "XYZ"]
        return [end for end in ends if self._timed(*end)]

    def _timed(self, node: MaNode, attr: str) -> bool:
        held = self.values.source(node, attr)
        return bool(held) and held[0].type.startswith("animCurveT")

    def _constraint(self, kind: str, driven: MaNode, targets: Sequence[Tuple[MaNode, float]], skip: str = "") -> MaNode:
        """A constraint of *driven* to *targets*, each with its weight, wired as Maya wires
        one. *skip* names what of the two it does not drive."""
        ma = self.scene
        reads, knows, gives = self.CONSTRAINTS[kind]
        made = self._make(kind, f"{driven.name}_{kind}1", driven, 'setAttr -k on ".nds"', 'setAttr -k off ".v"')
        ma.say(made, *(f'setAttr -k off ".{what}{axis}"' for what in "trs" for axis in "xyz"), 'setAttr ".erp" yes')
        for index, (target, weight) in enumerate(targets):
            self._target(made, index, target, weight, reads)
        for plug, into in knows.items():
            if plug not in self.JOINTS or ma.is_a(driven, "joint"):
                ma.wire(driven, plug, made, into)
        for what in gives:
            if what not in skip:
                for axis in "xyz":
                    ma.wire(made, f"c{what}{axis}", driven, f"{what}{axis}")
        return made

    def _target(self, made: MaNode, index: int, target: MaNode, weight: float, reads: Iterable[str]) -> None:
        ma = self.scene
        ma.say(made, f'addAttr -ci true -k true -sn "w{index}" -ln "{target.name}W{index}" -dv 1 -min 0 -at "double"')
        ma.put(made, f"w{index}", weight, flags="-k on")
        for plug in reads:
            if plug not in self.JOINTS or ma.is_a(target, "joint"):
                ma.wire(target, plug, made, f"tg[{index}].{self.READ[plug]}")
        ma.wire(made, f"w{index}", made, f"tg[{index}].tw")

    #: How far, in centimeters, a record may leave what it drives from where that stood,
    #: a meter out along its axes too: what :class:`RigVerify` lets one play off by.
    AWAY = 1.0

    @staticmethod
    def apart(a: Matrix, b: Matrix) -> float:
        """How far *b* stands from *a*, in centimeters: a meter out along its axes too, so a
        turn or a size counts."""
        sizes = [math.sqrt(MaMatrix.dot(a[at : at + 3], a[at : at + 3])) or 1.0 for at in (0, 4, 8)]
        tips = [math.dist(a[at : at + 3], b[at : at + 3]) * 100.0 / size for at, size in zip((0, 4, 8), sizes)]
        return max(math.dist(a[12:15], b[12:15]), *tips)

    # ------------------------------------------------------------------ what drives a transform
    def _stood(self, node: MaNode) -> Tuple[Matrix, List[List[float]]]:
        """Where *node* stands in the world, and its own translate, rotate and scale."""
        return self.values.world(node), [self.values.three(node, what) for what in ("translate", "rotate", "scale")]

    def _build_blend(self, record: Any, params: Mapping[str, Any]) -> None:
        driven = self._require(record.target["id"])
        channels = set(record.target.get("channels") or ("translate", "rotate"))
        alone = {"translate": "pointConstraint", "rotate": "orientConstraint", "scale": "scaleConstraint"}
        kind = alone[next(iter(channels))] if len(channels) == 1 else "parentConstraint"
        if kind == "parentConstraint":  # a scale of its own is none of its
            channels -= {"scale"}
        offset, skip = bool(params.get("maintain_offset", True)), ""
        if kind == "pointConstraint" and offset and params.get("compose") == "matrix":
            kind, skip = "parentConstraint", "r"  # the offset turns with the space; a point constraint's holds still
        targets = [(self._require(source["id"]), self._literal(source.get("weight", 1.0))) for source in record.sources]
        stood = self._stood(driven)
        self._free(*self._keyed(driven, *channels))
        made = self._constraint(kind, driven, targets, skip)
        if offset:
            self._offset(made, driven, *stood)
        interp = params.get("interp")
        if interp and self.scene.long(made, "int"):
            self.scene.put(made, "int", RigGraph.BLEND_INTERPS.index(interp))

    def _offset(self, made: MaNode, driven: MaNode, world: Matrix, own: Sequence[Sequence[float]]) -> None:
        """Give the constraint *made* the offset that leaves *driven* at *world*, its own
        translate, rotate and scale as they were."""
        ma, values = self.scene, self.values
        values.forget(wires=True)
        turn, turned = MaMatrix.parts(world)[2], list(map(math.degrees, own[1]))

        def away(frame: Matrix) -> Iterable[float]:
            return map(math.degrees, MaMatrix.euler(MaMatrix.mul(turn, MaMatrix.inverse(frame)), 0))

        def given(what: str, rest: float) -> List[float]:
            return [values.number(made, f"constraint{what}{axis}", rest) for axis in "XYZ"]

        if made.type == "parentConstraint":
            at = MaMatrix.point(values.three(driven, "rotatePivot"), world)
            for index in values.indices(made, "target"):
                frame = values.target_frame(made, f"target[{index}].")
                self._three(made, f"tg[{index}].tot", MaMatrix.point(at, MaMatrix.inverse(frame)))
                self._three(made, f"tg[{index}].tor", away(MaMatrix.parts(frame)[2]))
        elif made.type == "pointConstraint":
            self._three(made, "o", (a - b for a, b in zip(own[0], given("Translate", 0.0))))
        elif made.type == "orientConstraint":
            self._three(made, "o", away(values.targets_turn(made)))
        else:
            self._three(made, "o", (a / (b or 1.0) for a, b in zip(own[2], given("Scale", 1.0))))
        for plug, numbers in (("rst", own[0]), ("rsrr", turned), ("lr", turned)):
            if ma.long(made, plug) and made.type != "scaleConstraint":
                self._three(made, plug, numbers)
        values.forget()

    def _three(self, node: MaNode, plug: str, numbers: Iterable[float]) -> None:
        self.scene.put(node, plug, *numbers, kind="double3")

    def _build_aim(self, record: Any, params: Mapping[str, Any]) -> None:
        ma, driven, at = self.scene, self._require(record.target["id"]), self._source(record, "target")
        if at is None:
            raise LookupError("an aim needs a 'target' source")
        up_ref, up = params.get("up_ref") or {}, self._source(record, "up")
        kind, target = up_ref.get("kind"), self._require(at["id"])
        above = self._require(up["id"]) if up is not None and kind in ("object", "object_axis") else None
        turned = map(math.degrees, self.values.three(driven, "rotate"))
        self._free(*self._keyed(driven, "rotate"))
        made = self._constraint("aimConstraint", driven, [(target, self._literal(at.get("weight", 1.0)))])
        self._three(made, "a", params.get("aim_axis") or (1.0, 0.0, 0.0))
        self._three(made, "u", params.get("up_axis") or (0.0, 1.0, 0.0))
        vector = up_ref.get("axis")
        if above is not None:
            ma.put(made, "wut", 1 if kind == "object" else 2)
            ma.wire(above, "wm", made, "wum")
        elif kind == "axis":
            ma.put(made, "wut", 3)
            vector = self._world(up_ref.get("vector") or (0.0, 0.0, 1.0))
        else:
            ma.put(made, "wut", 4)
        if vector:
            self._three(made, "wu", vector)
        self._three(made, "rsrr", turned)

    # ------------------------------------------------------------------ chains
    def _handle(self, record: Any, solver: str) -> Tuple[MaNode, List[MaNode]]:
        """An IK handle over *record*'s chain, standing at its end, and the chain's joints."""
        ma = self.scene
        chain = [self._require(node_id) for node_id in record.target.get("chain") or ()]
        tip = record.params.get("tip")  # the end, in the last joint's own axes, where no joint is it
        if len(chain) < (1 if tip else 2):
            raise LookupError("an IK record needs a chain, and where it ends")
        path = [ma.nodes[uid] for uid in ma.chains(chain[-1].id)[0]]
        path = path[path.index(chain[0]) :] if chain[0] in path else []
        if not path or any(not ma.is_a(node, "joint") for node in path):
            raise LookupError(f"{chain[-1].name} hangs under {chain[0].name} by no chain of joints")
        world, _own = self._stood(path[-1])
        turned = path if tip else path[:-1]
        if solver != "ikSplineSolver":
            for joint in turned:  # the way it bends now is the way it bends
                self._three(joint, "pa", map(math.degrees, self.values.three(joint, "rotate")))
        self._free(*(end for joint in turned for end in self._keyed(joint, "rotate")))
        effector = self._make("ikEffector", "effector1", turned[-1], 'setAttr ".v" no', 'setAttr ".hd" yes')
        if tip:
            world = [*world[:12], *MaMatrix.point(tip, world), 1.0]
            self._three(effector, "t", tip)
        for plug in () if tip else ("tx", "ty", "tz", "opm"):
            ma.wire(path[-1], plug, effector, plug)
        handle = self._make("ikHandle", "ikHandle1", None, 'setAttr ".roc" yes')
        self._three(handle, "t", world[12:15])
        self._three(handle, "r", map(math.degrees, MaMatrix.euler(MaMatrix.parts(world)[2], 0)))
        ma.wire(path[0], "msg", handle, "hsj")
        ma.wire(effector, "hp", handle, "hee")
        ma.wire(self._solver(solver), "msg", handle, "hsv")
        self.values.forget(wires=True)
        return handle, path

    def _solver(self, kind: str) -> MaNode:
        """The scene's one solver of *kind*."""
        held = next((node for node in self.scene.nodes.values() if node.type == kind), None)
        if held is None:
            held = self.scene.make(kind, kind)
            self.scene.wire(held, "msg", self.scene.find("ikSystem")[0], "sol", "-na")
        return held

    def _build_ik(self, record: Any, params: Mapping[str, Any]) -> None:
        ma, values = self.scene, self.values
        goal, pole = self._source(record, "goal"), self._source(record, "pole")
        goal = self._require(goal["id"]) if goal else None
        pole = self._require(pole["id"]) if pole else None
        worlds = [values.world(self._require(node_id)) for node_id in record.target.get("chain") or ()]
        stands = [world[12:15] for world in worlds] + [MaMatrix.point(params["tip"], worlds[-1]) for _ in "1" if params.get("tip")]
        handle, path = self._handle(record, self.SOLVERS.get(str(params.get("solver")), "ikRPsolver"))
        if goal is not None:
            stood = self._stood(handle)
            self._offset(self._constraint("parentConstraint", handle, [(goal, 1.0)]), handle, *stood)
        if pole is None:  # the way its bend points, or it would turn to Maya's own
            self._three(handle, "pv", self._bend(stands))
            return
        made = self._make("poleVectorConstraint", f"{handle.name}_poleVectorConstraint1", handle, 'setAttr ".erp" yes')
        self._target(made, 0, pole, 1.0, self.CONSTRAINTS["pointConstraint"][0])
        ma.wire(handle, "pim", made, "cpim")
        ma.wire(path[0], "pm", made, "ps")
        ma.wire(path[0], "t", made, "crp")
        for axis in "xyz":
            ma.wire(made, f"ct{axis}", handle, f"pv{axis}")

    @staticmethod
    def _bend(points: Sequence[Sequence[float]]) -> List[float]:
        """The way the middle of a chain through *points* stands off the line of its ends."""
        start, end = points[0], points[-1]
        line = [a - b for a, b in zip(end, start)]
        size, most = MaMatrix.dot(line, line) or 1.0, [0.0, 0.0, 0.0]
        for point in points[1:-1]:
            way = [a - b for a, b in zip(point, start)]
            share = MaMatrix.dot(way, line) / size
            off = [a - share * b for a, b in zip(way, line)]
            most = max(most, off, key=lambda way: MaMatrix.dot(way, way))
        length = math.sqrt(MaMatrix.dot(most, most))
        return [v / length for v in most] if length > 1e-9 else [0.0, 1.0, 0.0]

    def _build_spline_ik(self, record: Any, params: Mapping[str, Any]) -> None:
        ma, curve = self.scene, self._source(record, "curve")
        if curve is None:
            raise LookupError("a spline_ik needs a 'curve' source")
        shape = self._curve(curve["id"])
        handle, _path = self._handle(record, "ikSplineSolver")
        ma.wire(shape, "ws", handle, "ic")
        twist = params.get("twist") or {}
        ma.put(handle, "roll", float(twist.get("roll", 0.0)))
        ma.put(handle, "twist", float(twist.get("end", 0.0)))
        up_ref = params.get("up_ref")
        if not up_ref:
            return
        end = up_ref.get("end")
        ma.put(handle, "dtce", True)
        ma.put(handle, "dwut", self.SPLINE_UP[up_ref["kind"], bool(end)])
        for plug, table, axis in (
            ("dForwardAxis", self.SPLINE_FRONT, params.get("aim_axis") or (1, 0, 0)),
            ("dWorldUpAxis", self.SPLINE_TOP, params.get("up_axis") or (0, 1, 0)),
        ):
            ma.put(handle, plug, table[tuple(int(round(v)) for v in axis)])
        for suffix, ref in (("", up_ref), ("End", end)):
            if ref and (ref.get("vector") or ref.get("axis")):
                self._three(handle, f"dWorldUpVector{suffix}", ref.get("axis") or self._world(ref["vector"]))
            if ref and ref.get("role"):
                ma.wire(self._require(self._source(record, ref["role"])["id"]), "wm", handle, f"dWorldUpMatrix{suffix}")

    def _curve(self, node_id: str) -> MaNode:
        held = self._require(node_id)
        shape = next((self.scene.nodes[uid] for uid in held.children if self.scene.nodes[uid].type == "nurbsCurve"), None)
        if shape is None:
            raise LookupError(f"{held.name} carries no NURBS curve")
        return shape

    def _build_path(self, record: Any, params: Mapping[str, Any]) -> None:
        ma, driven, curve = self.scene, self._require(record.target["id"]), self._source(record, "curve")
        if curve is None:
            raise LookupError("a path needs a 'curve' source")
        shape, follow = self._curve(curve["id"]), bool(params.get("follow", True))
        self._free(*self._keyed(driven, "translate", *(["rotate"] if follow else [])))
        made = self._make("motionPath", "motionPath1")
        ma.put(made, "fm", True)
        ma.put(made, "u", self._literal(params.get("u", 0.0), 0.0))
        ma.put(made, "f", follow)
        for plug, name in (("fa", str(params.get("front_axis", "x"))), ("ua", str(params.get("up_axis", "y")))):
            ma.put(made, plug, "xyz".index(name[-1].lower()))
        ma.wire(shape, "ws", made, "gp")
        ma.wire(made, "msg", driven, "sml")
        for axis in "xyz":
            ma.wire(made, f"{axis}c", driven, f"t{axis}")
            if follow:
                ma.wire(made, f"r{axis}", driven, f"r{axis}")
        if follow:
            ma.wire(made, "ro", driven, "ro")

    # ------------------------------------------------------------------ what drives a channel
    def _kind(self, node: MaNode, attr: str) -> str:
        return (self.scene.row(node, attr) or ("", ""))[1]

    def _driver(self, record: Any) -> Tuple[MaNode, str]:
        """The output that feeds *record*; an angle's in what the source has them in."""
        node, attr = self._plug(record.sources[0]["plug"])
        given = self._kind(node, attr) == "angle" and self._angle != 1.0
        return self._converted(node, attr, 1.0 / self._angle) if given else (node, attr)

    def _converted(self, node: MaNode, attr: str, factor: float) -> Tuple[MaNode, str]:
        made = self._make("unitConversion", "unitConversion1")
        self.scene.put(made, "cf", factor)
        self.scene.wire(node, attr, made, "i")
        return made, "o"

    def _drive(self, source: Tuple[MaNode, str], node: MaNode, attr: str) -> None:
        if self._timed(node, attr):
            self._free((node, attr))
        self.scene.wire(*source, node, attr)

    def _build_linear(self, record: Any, params: Mapping[str, Any]) -> None:
        node, attr = self._plug(record.target)
        source = self._driver(record)
        for kind, word, number in (("multDoubleLinear", "mult", params.get("scale", 1.0)), ("addDoubleLinear", "add", params.get("offset", 0.0))):
            made = self._make(kind, f"{node.name}_{attr}_{word}1")
            self.scene.put(made, "i2", float(number))
            self.scene.wire(*source, made, "i1")
            source = made, "o"
        if self._kind(node, attr) == "angle" and self._angle != 1.0:
            source = self._converted(*source, self._angle)
        self._drive(source, node, attr)

    def _build_curve(self, record: Any, params: Mapping[str, Any]) -> None:
        node, attr = self._plug(record.target)
        source, kind = self._driver(record), self._kind(node, attr)
        curve = self._make({"angle": "animCurveUA", "distance": "animCurveUL"}.get(kind, "animCurveUU"), f"{node.name}_{attr}")
        points = [list(map(float, point)) for point in params.get("points") or ()]
        unit = self._angle if kind == "angle" else 1.0
        shown = math.degrees(unit) if kind == "angle" else 1.0  # the file's angles are degrees
        smooth = params.get("interp") != "linear"
        stated = smooth and all(len(point) >= 4 for point in points)
        self.scene.say(curve, f'setAttr ".tan" {1 if stated else 18 if smooth else 2}', 'setAttr ".wgt" no')
        self.scene.run(curve, "ktv[]", [repr(v) for x, y, *_tangents in points for v in (x, y * shown)], 2)
        for side, at in (("i", 2), ("o", 3)) if stated else ():
            slopes = [self._fps * math.tan(math.radians(point[at])) * unit for point in points]
            self.scene.run(curve, f"k{side}x[]", [repr(1.0 / math.hypot(1.0, slope)) for slope in slopes])
            self.scene.run(curve, f"k{side}y[]", [repr(slope / math.hypot(1.0, slope)) for slope in slopes])
        self.scene.wire(*source, curve, "i")
        self._drive((curve, "o"), node, attr)

    def _build_skin(self, record: Any, params: Mapping[str, Any]) -> None:
        """Nothing: the file states a mesh's skin with the mesh. But it must be there, or
        its rig is the rig of nothing."""
        ma, node = self.scene, self._require(record.target["id"])
        wanted = {held.id for held in (self._node(s["id"]) for s in record.sources if s.get("id")) if held}
        for shape in (ma.nodes[uid] for uid in node.children if ma.is_a(ma.nodes[uid], "mesh")):
            at = shape.sources.get("inMesh")
            while at:
                step = ma.nodes[at[0]]
                joints = {uid for plug, (uid, _out) in step.sources.items() if plug.startswith("matrix[")}
                if wanted and step.type == "skinCluster" and wanted <= joints:
                    return
                at = next((source for plug, source in step.sources.items() if re.match(r"input\[\d+\]\.inputGeometry", plug)), None)
        raise LookupError(f"{node.name} has no skinCluster over {len(wanted)} joint(s)")


class MaRigBuilder(_MaRigBuilderInternal):
    """A RigGraph planned against Maya and built in the text of a ``.ma``, with no Maya:
    the builder ``RigTransfer.apply`` asks for, measured by what the file's nodes work out
    (``MaEval``).

    Example:
        >>> MaRigBuilder(scene).build(graph, nodes)["built"]
        ['rec_001']
    """

    REGISTRY = {
        "transform/blend": "_build_blend",
        "transform/aim": "_build_aim",
        "transform/ik": "_build_ik",
        "transform/spline_ik": "_build_spline_ik",
        "transform/path": "_build_path",
        "channel/linear": "_build_linear",
        "channel/curve": "_build_curve",
        "points/skin": "_build_skin",
    }

    @classmethod
    def capability(cls) -> Dict[str, Any]:
        """What Maya holds of a rig, as the data a planner reads. Every op is
        ``approximate``: each record built is measured."""
        up_ref = {"up_ref.kind": ["axis", "object", "object_axis"], "up_ref.role": True, "up_ref.vector": True, "up_ref.axis": True}
        axes = {"aim_axis": True, "up_axis": True}
        # Maya's Start/End ramp leaves the first joint out: only one from zero is its Total twist.
        twist = {"twist.distribution": ["linear"], "twist.roll": True, "twist.start": [0.0], "twist.end": True}
        ends = {f"up_ref.end.{what}": True for what in ("role", "axis", "vector")}
        blend = {"compose": ["matrix", "independent"], "maintain_offset": True, "skip": True, "interp": list(RigGraph.BLEND_INTERPS)}
        path = {"u": True, "follow": True, "front_axis": True, "up_axis": True, "bank": True, "up_ref.kind": ["object"], "up_ref.role": True}
        ops: Dict[str, Tuple[Optional[List[str]], Optional[List[str]], Dict[str, Any]]] = {
            "transform/blend": (["translate", "rotate", "scale"], ["space"], blend),
            "transform/aim": (["rotate"], ["target", "up"], {**axes, **up_ref}),
            "transform/ik": (["rotate"], ["goal", "pole"], {"solver": list(cls.SOLVERS), "twist": True, "tip": True}),
            "transform/spline_ik": (["rotate"], ["curve", "up_start", "up_end"], {**twist, **axes, **up_ref, **ends, "tip": True}),
            "transform/path": (["translate", "rotate"], ["curve", "up"], path),
            "channel/linear": (None, None, {"scale": True, "offset": True}),
            # A mesh's skin is the file's; a curve's, a surface's or a lattice's is not.
            "points/skin": ([], ["influence"], {"geometry": ["mesh"]}),
            "channel/curve": (None, None, {"points": True, "interp": ["linear", "bezier"]}),
        }
        return {
            "target": "maya",
            "target_version": "",
            "schema_version": 1,
            "shapes": ["transform", "channel", "points"],
            "ops": {
                op: {
                    "fidelity": "approximate",
                    **({} if channels is None else {"channels": channels, "roles": roles}),
                    "params": params,
                    "plugs": [],  # a driven weight is baked, not guessed at
                }
                for op, (channels, roles, params) in ops.items()
            },
        }

    def build(self, graph: Mapping[str, Any], nodes: Iterable[MaNode], landing: Any = None) -> Dict[str, Any]:
        """Plan *graph* and build what the plan allows over *nodes*: ``built``, ``baked``,
        ``verify``, ``report``, ``plan`` and ``edits``, as every host's builder says them.
        *landing* is not asked: a joint stands in the file as its source has it."""
        rig = RigGraph.from_dict(graph)
        plan = RigPlanner.plan(rig, RigCapability.from_dict(self.capability()))
        self._index(nodes)
        self._up = str(rig.source.get("up_axis") or "y").lower()
        self._angle = 1.0 if str(rig.source.get("angular_unit") or "deg").startswith("rad") else math.radians(1.0)
        self._fps = float(rig.source.get("fps") or 24.0)
        self._made, self._taken, self._spent = {}, {}, set()
        built: List[str] = []
        baked, report = list(plan.bake), [entry.to_dict() for entry in plan.report]
        for record_id in plan.build:
            record = rig.record(record_id)
            if record is None:
                continue
            self._current, kind = record_id, f"{record.shape}/{record.op}"
            moved = [node for node in map(self._node, record.target_ids()) if node]
            stood = [self.values.world(node) for node in moved]
            try:
                if kind not in self.REGISTRY:
                    raise LookupError(f"nothing builds a {kind}")
                getattr(self, self.REGISTRY[kind])(record, dict(record.params))
                self.values.forget(wires=True)
                off = max((self.apart(was, self.values.world(node)) for was, node in zip(stood, moved)), default=0.0)
                if off > self.AWAY:  # a turn that never changes is none `RigVerify` sees
                    raise ValueError(f"it would stand {off:.3g} cm from where it stood")
            except Exception as error:  # noqa: BLE001 -- a build that fails is data
                self.remove(record_id)
                named = list(record.target_ids())
                baked.extend(name for name in named if name not in baked)
                report.append(
                    {
                        "kind": "failed",
                        "severity": "error",
                        "record": record_id,
                        "nodes": named,
                        "reason": "builder_raised",
                        "detail": {"error": f"{type(error).__name__}: {error}"},
                        "recoverable": False,
                    }
                )
                continue
            built.append(record_id)
        verify = {record_id: plan.verify[record_id] for record_id in built if record_id in plan.verify}
        return {"built": built, "baked": baked, "verify": verify, "report": report, "plan": plan.to_dict(), "edits": []}

    # ------------------------------------------------------------------ measured, kept, taken back
    @staticmethod
    def linear_unit() -> str:
        return "cm"  # what MaEval works in

    def up_axis(self) -> str:
        return self.values.up

    @contextlib.contextmanager
    def scope(self) -> Iterator[None]:
        """Yield, and stand at the same frame after."""
        here = self.values.frame
        try:
            yield
        finally:
            self.values.go(here)

    def sample_world(self, node_id: str, frame: float) -> Optional[Tuple[float, float, float]]:
        """Where the node *node_id* names stands at *frame*, or ``None``."""
        world = self._at(node_id, frame)
        return world and (world[12], world[13], world[14])

    def sample_axes(self, node_id: str, frame: float) -> Optional[List[List[float]]]:
        """Its world axes there, or ``None``."""
        world = self._at(node_id, frame)
        return world and [list(world[at : at + 3]) for at in (0, 4, 8)]

    def _at(self, node_id: str, frame: float) -> Optional[Matrix]:
        node = self._node(node_id)
        if node is None:
            return None
        self.values.go(frame)
        return self.values.world(node)

    def commit(self, record_id: str) -> int:
        """The record holds: the keys it took the place of go (:meth:`settle`)."""
        curves = {wire.source[-1] for wire in self._taken.pop(record_id, ())}
        self._spent |= curves
        return len(curves)

    def remove(self, record_id: str) -> int:
        """Take back what was built for *record_id*, and give its channels their keys again."""
        made = [node.id for node in self._made.pop(record_id, ())]
        self.scene.drop(*made)
        for wire in self._taken.pop(record_id, ()):
            self.scene.join(wire)
        self.values.forget(wires=True)
        return len(made)

    def settle(self, result: Mapping[str, Any]) -> int:
        """Drop the keys no channel plays any more."""
        idle = [uid for uid in self._spent if not any(self.scene.nodes[uid].outs.values())]
        self.scene.drop(*idle)
        self._spent = set()
        return len(idle)

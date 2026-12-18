# !/usr/bin/python
# coding=utf-8
"""A Maya rig read into a RigGraph (``MaRigReading``).

The graph says what a rigger MEANT, not Maya's nodes: a target takes a value an operator
works out from some sources. A constraint, an IK handle and a driven key are read by one
method each, single-node math by a table, and whatever else DRIVES the scene is stated
``opaque``, never skipped: a driver left out reads as a node that is free, so a consumer
would leave what it moves standing still and call the result whole. The census is taken
first, every record names what it was read from, and ``RigGraph.coverage()`` with nothing
unaccounted is what the reading is held to.

A node's id is its path, each step as ``UsdLayers.spelled`` writes it
(``|rig|ns:ctrl`` -> ``/rig/ns_ctrl``).
"""

import ast
import math
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from pythontk.core_utils.engines.rig_graph.rig_machinery import RigMachinery
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph
from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_scene import End, MaScene, Node
from pythontk.file_utils.usd.layers import UsdLayers


class _Composition:
    """One composed record's operands while a network is read: its sources, each named by a
    role (``a``, ``b``, ...), its constant matrices (``k0``, ...) and the nodes it was read from."""

    IDENTITY = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]

    def __init__(self) -> None:
        self.sources: List[Dict[str, Any]] = []
        self.constants: List[List[float]] = []
        self.provenance: List[str] = []
        self._roles: Dict[str, str] = {}

    def _role(self, key: str, source: Dict[str, Any]) -> str:
        if key not in self._roles:
            count = len(self._roles)
            role = "abcdefghijlmnopqrstuvwxyz"[count] if count < 25 else f"v{count}"
            self._roles[key] = role
            self.sources.append({**source, "role": role})
        return self._roles[key]

    def plug(self, plug: str) -> str:
        return self._role(f"plug:{plug}", {"plug": plug})

    def node(self, node_id: str) -> str:
        return self._role(f"id:{node_id}", {"id": node_id})

    def measure(self, **source: Any) -> str:
        return self._role(f"measure:{sorted(source.items())}", source)

    def constant(self, values: Sequence[float]) -> str:
        """A constant matrix's name, or ``""`` for identity (a product drops it)."""
        if all(abs(a - b) < 1e-12 for a, b in zip(values, self.IDENTITY)):
            return ""
        return self.identity(values)

    def identity(self, values: Optional[Sequence[float]] = None) -> str:
        """A constant's name even when it is identity (a blend's operand)."""
        self.constants.append([float(v) for v in (values or self.IDENTITY)])
        return f"k{len(self.constants) - 1}"

    def touched(self, entry: str) -> None:
        if entry not in self.provenance:
            self.provenance.append(entry)

    @staticmethod
    def number(value: float) -> str:
        text = f"{float(value):.10g}"
        return f"({text})" if text.startswith("-") else text


class _MaRigReadingInternal:
    """Readers, one for each way a thing is driven, and what they share."""

    #: The constraints a ``blend`` states, and the channels each writes.
    BLENDS: Dict[str, Tuple[str, ...]] = {
        "parentConstraint": ("translate", "rotate"),
        "pointConstraint": ("translate",),
        "orientConstraint": ("rotate",),
        "scaleConstraint": ("scale",),
    }
    #: Those the graph has no operator for yet.
    OPAQUE_CONSTRAINTS = ("geometryConstraint", "normalConstraint", "tangentConstraint")
    #: A network of the composable ones (:attr:`MATRIX_OUT`) that ends in an
    #: ``offsetParentMatrix`` is one ``transform/matrix``; the rest are opaque.
    MATRICES = (
        "multMatrix", "blendMatrix", "decomposeMatrix", "composeMatrix", "aimMatrix", "wtAddMatrix", "pickMatrix", "inverseMatrix",
    )  # fmt: skip
    MATRIX_OUT = {"multMatrix": "matrixSum", "inverseMatrix": "outputMatrix", "blendMatrix": "outputMatrix"}
    #: The math nodes, the two that measure (a distance, a curve's length) among them.
    MATH = (
        "multiplyDivide", "plusMinusAverage", "addDoubleLinear", "multDoubleLinear", "reverse", "condition", "clamp",
        "remapValue", "blendTwoAttr", "setRange", "blendColors", "distanceBetween", "curveInfo",
    )  # fmt: skip
    #: Maya's own plumbing and every driver with another before it: looked through.
    THROUGH = frozenset(MATRICES + MATH) | {
        "unitConversion", "pairBlend", "blendWeighted", "unitToTimeConversion", "timeToUnitConversion", "animBlendNodeBase",
        "animBlendNodeAdditive", "animBlendNodeAdditiveDA", "animBlendNodeAdditiveDL", "animBlendNodeAdditiveRotation", "animBlendNodeAdditiveScale",
    }  # fmt: skip
    DRIVEN_KEYS = ("animCurveUL", "animCurveUA", "animCurveUU", "animCurveUT")
    #: Solver networks that move a skeleton with no constraint in it (HumanIK, 567 plugs
    #: of a stock character): opaque until a target can build one.
    SOLVERS = (
        "HIKState2SK", "HIKState2FK", "HIKState2Effector", "HIKSolverNode", "HIKEffector2State", "HIKFK2State",
        "HIKPinning2State", "HIKProperty2State", "HIKEffectorFromCharacter",
    )  # fmt: skip
    GEOMETRY = {"mesh": "mesh", "nurbsCurve": "curve", "nurbsSurface": "surface", "lattice": "lattice"}
    IK_SOLVERS = {"ikRPsolver": "rotate_plane", "ikSCsolver": "single_chain", "ik2Bsolver": "two_bone"}
    CHANNELS = {
        **{f"{name}{axis}": f"{name}.{axis.lower()}" for name in ("translate", "rotate", "scale") for axis in "XYZ"},
        **{name: name for name in ("translate", "rotate", "scale", "visibility")},
    }
    #: What a plain wire joins (constraints and IK handles are transforms too, and are read as what they are).
    WIRED = ("transform", "joint")
    #: The types a scalar wire or expression reads and writes.
    SCALARS = frozenset(("double", "float", "doubleLinear", "doubleAngle", "long", "short", "byte", "bool", "enum"))
    #: What a ``unitConversion`` multiplies by where the number shown stays as it is.
    SAME = (1.0, math.pi / 180.0, 180.0 / math.pi)

    def __init__(self, scene: MaScene):
        self.scene = scene
        self._nodes: Dict[str, Dict[str, Any]] = {}
        self._held: Dict[str, Node] = {}  # each id's node of the scene
        self._records: List[Dict[str, Any]] = []
        self._inert: Dict[str, List[str]] = {}

    # ------------------------------------------------------------------ identity
    def _id(self, node: Node) -> str:
        return "/" + "/".join(UsdLayers.spelled(step) for step in self.scene.path(node).split("|") if step)

    def _plug(self, node: Node, attr: str) -> str:
        """A plug as the graph names it: ``<id>.<channel>``."""
        attr = attr.split("[")[0]
        return f"{self._id(node)}.{self.CHANNELS.get(attr, attr)}"

    def _from(self, node: Node) -> str:
        return f"{self.scene.type(node)}:{self.scene.name(node)}"

    def _driven_by(self, constraint: Node) -> Optional[Node]:
        """The transform a constraint drives: the one whose ``parentInverseMatrix`` it reads,
        else what it hangs under."""
        read = self.scene.source(constraint, "constraintParentInverseMatrix")
        return read[0] if read else self.scene.above(constraint)

    # ------------------------------------------------------------------ nodes
    def _add(self, node: Node) -> str:
        """Take *node* and all it hangs under into the graph. Returns its id."""
        node_id = self._id(node)
        if node_id not in self._nodes:
            above = self.scene.above(node)
            if above is not None:
                self._add(above)
            self._nodes[node_id] = self._stated(node, node_id)
            self._held[node_id] = node
        return node_id

    def _stated(self, node: Node, node_id: str) -> Dict[str, Any]:
        scene, kind = self.scene, "transform"
        if scene.is_a(node, "joint"):
            kind = "joint"
        elif scene.is_a(node, "ikHandle"):
            kind = "ik_handle"
        else:
            shapes = scene.below(node, "shape")
            if shapes:
                kinds = {"locator": "locator", "nurbsCurve": "curve", "mesh": "mesh", "lattice": "lattice"}
                kind = kinds.get(scene.type(shapes[0]), "transform")
        rest: Dict[str, Any] = {}
        if scene.is_a(node, "transform"):
            rest = {name: [float(v) for v in scene.get(node, name)] for name in ("translate", "rotate", "scale")}
            rest["rotate_order"] = MaMatrix.ORDERS[scene.get(node, "rotateOrder")]
            if kind == "joint":
                rest["joint_orient"] = [float(v) for v in scene.get(node, "jointOrient")]
        out = {"id": node_id, "path": scene.path(node), "kind": kind, "rest": rest}
        shape = self._curve(node) if kind == "curve" else None
        if shape:
            out["shape"] = shape
        return out

    def _curve(self, node: Node, before: bool = False) -> Dict[str, Any]:
        """What a consumer makes a curve from; *before* reads what its deformers read."""
        for shape in self.scene.below(node, "nurbsCurve"):
            if bool(self.scene.get(shape, "intermediateObject")) == before:
                held = self.scene.curve(shape)
                return {"type": "nurbsCurve", **held} if held else {}
        return {}

    def _declare(self, node: Node, attr: str) -> None:
        """Record an attribute a person, or a tool, gave a node: its kind, its range, its value
        now (a carrier may write an enum as its NAME, and math needs the number back)."""
        node_id, attr = self._add(node), attr.split("[")[0]
        held = None if attr in self.CHANNELS else self.scene.declared(node, attr)
        if not held:
            return
        entry = {name: held[name] for name in ("type", "keyable", "min", "max", "default") if name in held}
        value = self.scene.get(node, attr)
        if isinstance(value, (bool, int, float)):
            entry["value"] = float(value)
        if held.get("enum"):
            entry["enum"] = dict(held["enum"])
        self._nodes[node_id].setdefault("attrs", {})[attr] = entry

    # ------------------------------------------------------------------ records
    def _emit(self, shape: str, op: str, target: Any, sources: List[Dict[str, Any]], params: Dict[str, Any], provenance: List[str]) -> None:
        self._records.append(
            {
                "id": f"rec_{len(self._records) + 1:03d}", "shape": shape, "op": op, "target": target,
                "sources": sources, "params": params, "provenance": provenance,
            }  # fmt: skip
        )

    def _opaque(self, node: Node, targets: Iterable[Optional[Node]]) -> None:
        """State that *node* moves *targets* some way the graph has no word for."""
        ids = list(dict.fromkeys(self._add(target) for target in targets if target is not None))
        kind = self.scene.type(node)
        if not ids:  # it moves nothing: no driver, and said to be none
            self._inert.setdefault(kind, []).append(self.scene.name(node))
            return
        origin = {"app": "maya", "node_type": kind, "node": self.scene.name(node)}
        self._emit("opaque", "opaque", {"ids": ids}, [], {"origin": origin}, [self._from(node)])

    # ------------------------------------------------------------------ wires
    def _dag(self, end: Optional[End]) -> Optional[End]:
        """*end* where it is a node of the scene's tree."""
        return end if end and self.scene.is_a(end[0], "dagNode") else None

    def _value(self, node: Node, attr: str) -> Any:
        """A number, or ``{"plug": ...}`` where something drives it, read past the conversion
        between a plain number and an angle. What a network drives names the plug itself,
        which the network's own record sets. A key on it is motion, no rig: its value."""
        fed = self.scene.source(node, attr)
        if fed and self.scene.type(fed[0]) == "unitConversion":
            factor = self.scene.get(fed[0], "conversionFactor")
            if any(abs(factor - same) < 1e-12 for same in self.SAME):
                fed = self.scene.source(fed[0], "input")
        if fed:
            if self._dag(fed):
                self._declare(*fed)
                return {"plug": self._plug(*fed)}
            if not self.scene.type(fed[0]).startswith("animCurveT"):
                self._declare(node, attr)
                return {"plug": self._plug(node, attr)}
        return self.scene.get(node, attr)

    def _ends_at(self, node: Node, attr: str) -> Optional[End]:
        """The ONE plug of the tree *attr* feeds, unit conversions alone between; ``None``
        where it shares it with another driver (a ``pairBlend``)."""
        for _hop in range(64):
            ends = self.scene.outs(node).get(attr)
            if not ends:
                return None
            if self.scene.type(ends[0][0]) != "unitConversion":
                return self._dag(ends[0])
            node, attr = ends[0][0], "output"
        return None

    def _moves(self, node: Node) -> List[Node]:
        """Every node of the tree *node* reaches through other drivers, however many."""
        out: Dict[str, Node] = {}
        going, seen = [node], set()
        while going:
            one = going.pop()
            name = self.scene.path(one)
            if name in seen:
                continue
            seen.add(name)
            for there, _attr in (end for ends in self.scene.outs(one).values() for end in ends):
                if self.scene.is_a(there, "dagNode"):
                    there = self.scene.above(there) if self.scene.is_a(there, "shape") else there
                    out.setdefault(self.scene.path(there), there)
                elif self.scene.type(there) in self.THROUGH:
                    going.append(there)
        return list(out.values())

    def _reaches(self, node: Node, attr: str) -> List[Tuple[End, float]]:
        """Every plug of the tree *attr* feeds through unit conversions alone, each with what
        they multiply by, an angle counted in degrees."""
        out = []
        going = [(node, attr, 1.0)]
        while going:
            one, plug, factor = going.pop()
            for there, into in self.scene.outs(one).get(plug, ()):
                if self.scene.type(there) == "unitConversion":
                    going.append((there, "output", factor * float(self.scene.get(there, "conversionFactor"))))
                elif self.scene.is_a(there, "dagNode"):
                    turned = factor != 1.0 and self._angular(there, into)
                    out.append(((there, into), factor * 180.0 / math.pi if turned else factor))
        return out

    def _kind(self, node: Node, attr: str) -> str:
        return (self.scene.declared(node, attr) or {}).get("type", "")

    def _angular(self, node: Node, attr: str) -> bool:
        return self._kind(node, attr) == "doubleAngle"

    # ------------------------------------------------------------------ constraints
    def _targets(self, constraint: Node) -> List[Tuple[int, Node]]:
        """``(its place in the list, the node)`` of each target."""
        out = []
        for index in self.scene.indices(constraint, "target"):
            reads = (self.scene.source(constraint, f"target[{index}].{name}") for name in ("targetParentMatrix", "targetTranslate"))
            end = next((end for end in reads if end), None)
            if end:
                out.append((index, end[0]))
        return out

    def _weight(self, constraint: Node, index: int) -> Any:
        """A target's weight: it is wired from an attribute of the constraint's own, which
        is what a person keys and drives."""
        own = self.scene.source(constraint, f"target[{index}].targetWeight")
        return self._value(*own) if own and own[0] == constraint else self._value(constraint, f"target[{index}].targetWeight")

    def _read_blend(self, constraint: Node) -> None:
        scene, kind = self.scene, self.scene.type(constraint)
        driven, targets = self._driven_by(constraint), self._targets(constraint)
        if driven is None or not targets:
            self._opaque(constraint, [driven])
            return
        sources, offsets = [], False
        for index, target in targets:
            source: Dict[str, Any] = {"id": self._add(target), "role": "space", "weight": self._weight(constraint, index)}
            offset = self._offset(constraint, kind, index)
            if offset:
                source["offset"], offsets = offset, True
            sources.append(source)
        # An output cut moves nothing; all of them cut may be wired again.
        wired = {attr: {scene.path(there) for there, _into in ends} for attr, ends in scene.outs(constraint).items()}
        writes = {name: [axis for axis in "XYZ" if wired.get(f"constraint{name.capitalize()}{axis}")] for name in self.BLENDS[kind]}
        channels = [name for name in self.BLENDS[kind] if writes[name]] or list(self.BLENDS[kind])
        own = scene.path(driven)
        skip = {}
        for name in self.BLENDS[kind]:
            off = [axis.lower() for axis in "XYZ" if own not in wired.get(f"constraint{name.capitalize()}{axis}", ())]
            if 0 < len(off) < 3:
                skip[name] = off
        params: Dict[str, Any] = {"compose": "matrix" if kind == "parentConstraint" else "independent", "maintain_offset": offsets}
        if skip:
            params["skip"] = skip
        if "rotate" in channels and len(sources) > 1 and scene.declared(constraint, "interpType"):  # how turns mix
            params["interp"] = RigGraph.BLEND_INTERPS[int(scene.get(constraint, "interpType"))]
        self._emit("transform", "blend", {"id": self._add(driven), "channels": channels}, sources, params, [self._from(constraint)])

    def _offset(self, constraint: Node, kind: str, index: int) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for attr, name in (("targetOffsetTranslate", "translate"), ("targetOffsetRotate", "rotate")):
            if self.scene.declared(constraint, attr):
                values = [float(v) for v in self.scene.get(constraint, f"target[{index}].{attr}")]
                if any(abs(v) > 1e-9 for v in values):
                    out[name] = values
        none = {"pointConstraint": 0.0, "orientConstraint": 0.0, "scaleConstraint": 1.0}.get(kind)
        if none is not None and self.scene.declared(constraint, "offset"):
            values = [float(v) for v in self.scene.get(constraint, "offset")]
            if any(abs(v - none) > 1e-9 for v in values):
                out[self.BLENDS[kind][0]] = values
        return out

    def _read_aim(self, constraint: Node) -> None:
        scene = self.scene
        driven, targets = self._driven_by(constraint), self._targets(constraint)
        # An offset turns it after the aim: no consumer builds one, and a check of places
        # would not see it missing.
        turned = any(abs(v) > 1e-6 for v in scene.get(constraint, "offset")) or any(
            scene.source(constraint, name) for name in ("offset", "offsetX", "offsetY", "offsetZ")
        )
        if driven is None or not targets or turned:
            self._opaque(constraint, [driven])
            return
        sources = [{"id": self._add(target), "role": "target", "weight": self._weight(constraint, index)} for index, target in targets]
        params = {name: [float(v) for v in scene.get(constraint, attr)] for name, attr in (("aim_axis", "aimVector"), ("up_axis", "upVector"))}
        mode = scene.get(constraint, "worldUpType")  # 0 the scene's, 1 an object, 2 its turn, 3 a vector, 4 none
        up, by = [float(v) for v in scene.get(constraint, "worldUpVector")], scene.source(constraint, "worldUpMatrix")
        if mode in (1, 2) and by:
            sources.append({"id": self._add(by[0]), "role": "up"})
            params["up_ref"] = {"kind": "object", "role": "up"} if mode == 1 else {"kind": "object_axis", "role": "up", "axis": up}
        elif mode in (0, 3):
            params["up_ref"] = {"kind": "axis", "vector": up if mode else self._up()}
        self._emit("transform", "aim", {"id": self._add(driven), "channels": ["rotate"]}, sources, params, [self._from(constraint)])

    def _up(self) -> List[float]:
        return [0.0, 0.0, 1.0] if self.scene.clock()["up_axis"] == "z" else [0.0, 1.0, 0.0]

    # ------------------------------------------------------------------ IK
    def _read_ik(self, handle: Node) -> None:
        scene = self.scene
        solver, start, effector = (scene.source(handle, name) for name in ("ikSolver", "startJoint", "endEffector"))
        end = scene.source(effector[0], "translateX") if effector else None
        if not start or not end:
            self._opaque(handle, [handle])
            return
        chain = [end[0]]
        while chain[0] != start[0]:
            above = scene.above(chain[0])
            if above is None or not scene.is_a(above, "joint"):
                break
            chain.insert(0, above)
        provenance, kind = [self._from(handle)], scene.type(solver[0]) if solver else ""
        sources: List[Dict[str, Any]] = []
        params: Dict[str, Any] = {}
        if kind == "ikSplineSolver":  # its handle's own place moves nothing: the curve is what drives
            curve = scene.source(handle, "inCurve")
            if not curve:
                self._opaque(handle, chain)
                return
            owner = scene.above(curve[0]) if scene.is_a(curve[0], "shape") else curve[0]
            sources.append({"id": self._add(owner), "role": "curve"})
            params.update(self._twist(handle, sources))
        else:
            sources.append({"id": self._add(handle), "role": "goal"})
            params["solver"] = self.IK_SOLVERS.get(kind, kind or "unknown")
            params["twist"] = self._value(handle, "twist")
            for pole in scene.below(handle, "poleVectorConstraint"):
                sources += [{"id": self._add(target), "role": "pole"} for _index, target in self._targets(pole)]
                provenance.append(self._from(pole))
        target = {"chain": [self._add(joint) for joint in chain], "channels": ["rotate"]}
        self._emit("transform", "spline_ik" if kind == "ikSplineSolver" else "ik", target, sources, params, provenance)

    #: ``dForwardAxis``, ``dWorldUpAxis`` (2, 5 and 8 take the nearer sign) and
    #: ``dWorldUpType`` (a Start/End type adds ``end``) as the graph says them.
    FORWARD = ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0])
    UP = (
        [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
    )  # fmt: skip
    UP_KINDS = {1: "object", 2: "object", 3: "object_axis", 4: "object_axis", 5: "axis", 6: "axis"}

    def _twist(self, handle: Node, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """A spline handle's twist and, where its advanced twist is on, what its up faces
        (``up_ref``, its objects added to *sources*).

        Measured: joint ``i`` of ``n`` turns its ``up_axis`` onto the up vector slerped from
        the start to the end at ``i / (n - 1)``, then rolls about its ``aim_axis`` by ``roll +
        start + (end - start) * i / (n - 1)``. Maya's Total twist is ``start`` 0; its Start/End
        leaves the FIRST joint out of that ramp, so a start that is not 0 is ``start_end``."""
        scene = self.scene
        twist = {"distribution": "linear", "roll": self._value(handle, "roll"), "start": 0.0, "end": self._value(handle, "twist")}
        params: Dict[str, Any] = {"twist": twist}
        if not scene.get(handle, "dTwistControlEnable"):
            return params
        by = scene.get(handle, "dTwistValueType")
        if by == 1:
            twist["start"], twist["end"] = self._value(handle, "dTwistStart"), self._value(handle, "dTwistEnd")
            if twist["start"] != 0.0:
                twist["distribution"] = "start_end"
        elif by == 2:
            twist["distribution"] = "ramp"
        up = scene.get(handle, "dWorldUpAxis")
        params["aim_axis"], params["up_axis"] = list(self.FORWARD[scene.get(handle, "dForwardAxis")]), list(self.UP[up])
        if up in (2, 5, 8):
            params["up_axis_closest"] = True
        params["up_ref"] = self._up_ref(handle, sources)
        return params

    def _up_ref(self, handle: Node, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """What a handle's up faces. A matrix that is no object's world is ``matrix``, a kind
        no target builds: the chain bakes, where it would turn wrong."""
        scene = self.scene
        mode = scene.get(handle, "dWorldUpType")
        if mode == 0:
            return {"kind": "axis", "vector": self._up()}
        kind = self.UP_KINDS.get(mode)
        if kind is None:
            return {"kind": "relative"}
        refs: List[Dict[str, Any]] = []
        found: List[Dict[str, Any]] = []
        for suffix, role in (("", "up_start"), ("End", "up_end"))[: 2 if mode in (2, 4, 6) else 1]:
            vector = [float(v) for v in scene.get(handle, f"dWorldUpVector{suffix}")]
            if kind == "axis":
                refs.append({"vector": vector})
                continue
            by = self._dag(scene.source(handle, f"dWorldUpMatrix{suffix}"))
            if not by or not by[1].startswith("worldMatrix"):
                return {"kind": "matrix"}
            found.append({"id": self._add(by[0]), "role": role})
            refs.append({"role": role, "axis": vector} if kind == "object_axis" else {"role": role})
        sources.extend(found)
        return {"kind": kind, **refs[0], **({"end": refs[1]} if len(refs) > 1 else {})}

    # ------------------------------------------------------------------ driven keys
    def _read_driven_key(self, curve: Node) -> None:
        provenance, driver = [self._from(curve)], self._dag(self.scene.source(curve, "input"))
        dest = self._ends_at(curve, "output")
        if driver and dest:
            self._declare(*driver)
            source = {"plug": self._plug(*driver), "role": "a"}
        else:  # a driver no plug carries straight: a measure, stated as an expression's is
            comp = _Composition()
            if not dest or self._scalar(curve, "input", comp) != "a" or len(comp.sources) != 1:
                self._opaque(curve, self._moves(curve))
                return
            source = comp.sources[0]
            provenance += comp.provenance
        self._add(dest[0])
        points = [[float(v) for v in key] for key in self.scene.keys(curve)]
        self._emit("channel", "curve", self._plug(*dest), [source], {"points": points, "interp": "bezier"}, provenance)

    # ------------------------------------------------------------------ math
    MATH_OUT = {
        "multiplyDivide": "outputX", "addDoubleLinear": "output", "multDoubleLinear": "output", "reverse": "outputX",
        "plusMinusAverage": "output1D",
    }  # fmt: skip

    def _read_math(self, node: Node) -> None:
        """The SIMPLEST operator that states a math node: one that is ``a * scale + offset`` is
        a ``linear``; a network that ends in the tree is ONE ``expr`` for each plug it sets. One
        that feeds only others is read as their operand, and one nothing composes is opaque."""
        out = self.MATH_OUT.get(self.scene.type(node))
        dest, params = self._ends_at(node, out) if out else None, self._linear(node)
        if dest and (len(self._reaches(node, out)) != 1 or len(self.scene.outs(node)) != 1):
            dest = None  # more than one plug to state: a record each
        if dest is None or params is None:
            if not self._read_composed(node):
                self._opaque(node, self._moves(node))
            return
        source, scale, offset = params
        self._declare(*source)
        self._add(dest[0])
        self._emit(
            "channel", "linear", self._plug(*dest), [{"plug": self._plug(*source), "role": "a"}],
            {"scale": scale, "offset": offset}, [self._from(node)],
        )  # fmt: skip

    def _linear(self, node: Node) -> Optional[Tuple[End, float, float]]:
        """``(what drives it, scale, offset)`` where *node* is ``a * scale + offset`` with one
        plug of the tree going in."""
        scene, kind = self.scene, self.scene.type(node)
        if kind == "reverse":
            a = self._dag(scene.source(node, "inputX"))
            return (a, -1.0, 1.0) if a else None
        first, second = {"multiplyDivide": ("input1X", "input2X")}.get(kind, ("input1", "input2"))
        if kind not in ("multiplyDivide", "multDoubleLinear", "addDoubleLinear") or kind == "multiplyDivide" and scene.get(node, "operation") != 1:
            return None
        for driven, constant in ((first, second), (second, first)):
            a = self._dag(scene.source(node, driven))
            if a and not scene.source(node, constant):
                by = float(scene.get(node, constant))
                return (a, 1.0, by) if kind == "addDoubleLinear" else (a, by, 0.0)
        return None

    def _read_composed(self, node: Node) -> bool:
        """One ``expr`` for each plug of the tree *node* reaches; False where one does not
        compose."""
        for out in list(self.scene.outs(node)):
            ends = self._reaches(node, out)
            if not ends:
                continue
            comp = _Composition()
            expr = self._gives(node, out, comp)
            if expr is None:
                return False
            for dest, factor in ends:
                self._declare(*dest)
                scaled = expr if abs(factor - 1.0) < 1e-12 else f"({expr}) * {comp.number(factor)}"
                self._emit("channel", "expr", self._plug(*dest), [dict(s) for s in comp.sources], {"expr": scaled}, list(comp.provenance))
        return True

    # ------------------------------------------------------------------ composed networks
    CONDITIONS = ("==", "!=", ">", ">=", "<", "<=")

    def _scalar(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """What *attr* holds, as an expression: what is wired in, else its number."""
        fed = self.scene.source(node, attr)
        if fed:
            return self._gives(*fed, comp)
        value = self.scene.get(node, attr)
        return comp.number(value) if isinstance(value, (bool, int, float)) else None

    def _scalars(self, node: Node, attrs: Iterable[str], comp: _Composition) -> Optional[List[str]]:
        out = [self._scalar(node, attr, comp) for attr in attrs]
        return None if None in out else out

    def _gives(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """What *node* gives at *attr*, back to plugs of the tree, numbers and measures;
        ``None`` where something on the way does not compose."""
        kind, attr = self.scene.type(node), attr.rsplit(".", 1)[-1].split("[")[0]
        if self.scene.is_a(node, "dagNode"):
            self._declare(node, attr)
            return comp.plug(self._plug(node, attr))
        if kind == "unitConversion":
            fed = self.scene.source(node, "input")
            inner = self._gives(*fed, comp) if fed else None
            if inner is None:
                return None
            factor = float(self.scene.get(node, "conversionFactor"))
            if self._angular(*fed):  # it counts degrees, and the factor is of a radian
                factor *= math.pi / 180.0
            return inner if abs(factor - 1.0) < 1e-12 else f"({inner}) * {comp.number(factor)}"
        reader = getattr(self, f"_of_{kind}", None)
        expr = reader(node, attr, comp) if reader else None
        if expr is not None:
            comp.touched(self._from(node))
        return expr

    def _of_multiplyDivide(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        by = self.scene.get(node, "operation")
        if by == 0:
            return self._scalar(node, f"input1{attr[-1]}", comp)
        sides = self._scalars(node, (f"input1{attr[-1]}", f"input2{attr[-1]}"), comp) if by in (1, 2, 3) else None
        return sides and f"({sides[0]}) {('*', '/', '**')[by - 1]} ({sides[1]})"

    def _of_plusMinusAverage(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        by = self.scene.get(node, "operation")
        if attr == "output1D":
            array, child = "input1D", ""
        elif attr[:-1] in ("output2D", "output3D"):
            array = "input" + attr[6:8]
            child = f".{array}{attr[-1]}"
        else:
            return None
        held = self._scalars(node, [f"{array}[{index}]{child}" for index in self.scene.indices(node, array)], comp)
        if not held or by not in (1, 2, 3):
            return None
        total = (" - " if by == 2 else " + ").join(f"({term})" for term in held)
        return f"({total}) / {len(held)}" if by == 3 else total

    def _of_addDoubleLinear(self, node: Node, _attr: str, comp: _Composition) -> Optional[str]:
        sides = self._scalars(node, ("input1", "input2"), comp)
        return sides and "({}) + ({})".format(*sides)

    def _of_multDoubleLinear(self, node: Node, _attr: str, comp: _Composition) -> Optional[str]:
        sides = self._scalars(node, ("input1", "input2"), comp)
        return sides and "({}) * ({})".format(*sides)

    def _of_reverse(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        held = self._scalar(node, f"input{attr[-1]}", comp)
        return None if held is None else f"1 - ({held})"

    def _of_condition(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        by = self.scene.get(node, "operation")
        held = self._scalars(node, ("firstTerm", "secondTerm", f"colorIfTrue{attr[-1]}", f"colorIfFalse{attr[-1]}"), comp)
        if not held or not 0 <= by < len(self.CONDITIONS):
            return None
        return f"select(({held[0]}) {self.CONDITIONS[by]} ({held[1]}), {held[2]}, {held[3]})"

    def _of_clamp(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        held = self._scalars(node, [f"{name}{attr[-1]}" for name in ("input", "min", "max")], comp)
        return held and "clamp({}, {}, {})".format(*held)

    def _of_blendColors(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        held = self._scalars(node, (f"color2{attr[-1]}", f"color1{attr[-1]}", "blender"), comp)
        return held and "lerp({}, {}, {})".format(*held)

    def _of_blendTwoAttr(self, node: Node, _attr: str, comp: _Composition) -> Optional[str]:
        both = self.scene.indices(node, "input")
        held = self._scalars(node, [*(f"input[{i}]" for i in both), "attributesBlender"], comp) if len(both) == 2 else None
        return held and "lerp({}, {}, {})".format(*held)

    def _of_distanceBetween(self, node: Node, _attr: str, comp: _Composition) -> Optional[str]:
        """A measure: how far two points are, each carried through a matrix."""
        ends = []
        for side in "12":
            if any(self.scene.source(node, f"point{side}{axis}") for axis in ("", *"XYZ")):
                return None
            end = self._carried(node, f"inMatrix{side}", [float(v) for v in self.scene.get(node, f"point{side}")])
            if end is None:
                return None
            ends.append(end)
        return comp.measure(measure="distance", id=ends[0], to=ends[1])

    def _of_curveInfo(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """A measure: a curve's length, in the world, in its own space, or in a node's
        (through a ``transformGeometry``)."""
        scene, fed, space = self.scene, self.scene.source(node, "inputCurve"), None
        if attr != "arcLength" or not fed:
            return None
        if scene.type(fed[0]) == "transformGeometry":
            through = fed[0]
            by, fed = scene.source(through, "transform"), scene.source(through, "inputGeometry")
            if scene.get(through, "invertTransform") or not by or not fed or by[1].split("[")[0] != "worldInverseMatrix":
                return None
            space = self._add(by[0])
        shape, plug = fed
        if scene.type(shape) != "nurbsCurve" or not plug.startswith(("worldSpace", "local")):
            return None
        curve = self._add(scene.above(shape))
        if plug.startswith("local"):
            if space is not None:
                return None
            space = curve
        return comp.measure(measure="arc_length", id=curve, **({"space": space} if space is not None else {}))

    # ------------------------------------------------------------------ matrices
    def _matrix(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """*attr*'s matrix as an expression: what is wired in, else a constant (``""`` for
        identity, which a product drops)."""
        fed = self.scene.source(node, attr)
        if fed:
            return self._matrix_of(*fed, comp)
        values = self.scene.get(node, attr)
        return comp.constant([float(v) for v in values]) if isinstance(values, (list, tuple)) and len(values) == 16 else None

    def _matrix_of(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """The matrix *node* gives at *attr*, in Maya's order (``a * b`` applies ``a`` first)."""
        leaf, kind = attr.split("[")[0], self.scene.type(node)
        if self.scene.is_a(node, "dagNode"):
            if leaf in ("parentMatrix", "parentInverseMatrix"):
                node = self.scene.above(node)
                if node is None:
                    return ""
            elif leaf not in ("worldMatrix", "worldInverseMatrix"):
                return None
            ref = comp.node(self._add(node))
            return f"inverse({ref})" if "Inverse" in leaf else ref
        if self.MATRIX_OUT.get(kind) != leaf:
            return None
        if kind == "multMatrix":
            held = [self._matrix(node, f"matrixIn[{index}]", comp) for index in self.scene.indices(node, "matrixIn")]
            expr = None if None in held else " * ".join(filter(None, held))
        elif kind == "inverseMatrix":
            inner = self._matrix(node, "inputMatrix", comp)
            expr = inner and f"inverse({inner})"
        else:
            expr = self._blended(node, comp)
        if expr is not None:
            comp.touched(self._from(node))
        return expr

    def _blended(self, node: Node, comp: _Composition) -> Optional[str]:
        """A ``blendMatrix``: from its input toward each target by its weight, where every
        channel's own weight is whole (a blend of some has no matrix form)."""
        if abs(float(self.scene.get(node, "envelope")) - 1.0) > 1e-9:
            return None
        out = self._matrix(node, "inputMatrix", comp)
        for index in self.scene.indices(node, "target") if out is not None else ():
            at = f"target[{index}]."
            for whole in ("useMatrix", "translateWeight", "rotateWeight", "scaleWeight", "shearWeight"):
                if self.scene.source(node, at + whole) or abs(float(self.scene.get(node, at + whole)) - 1.0) > 1e-9:
                    return None
            matrix, weight = self._matrix(node, f"{at}targetMatrix", comp), self._scalar(node, f"{at}weight", comp)
            if matrix is None or weight is None:
                return None
            out = f"blend({out or comp.identity()}, {matrix or comp.identity()}, {weight})"
        return out

    def _carried(self, node: Node, attr: str, point: Sequence[float]) -> Optional[str]:
        """The id of what stands where *point* is, carried through the matrix wired into
        *attr*: a node of the tree at its origin, else a ``derived`` one (``#<node>``) whose
        place a ``transform/matrix`` record states."""
        fed, away = self.scene.source(node, attr), any(abs(v) > 1e-12 for v in point)
        if not fed:
            return None
        if not away and fed[1].startswith("worldMatrix") and self._dag(fed):
            return self._add(fed[0])
        derived = "#" + self.scene.name(fed[0]).rsplit("|", 1)[-1] + (f"_{attr}" if away else "")
        if derived not in self._nodes:
            comp = _Composition()
            expr = self._matrix_of(*fed, comp)
            if expr is None:
                return None
            if away:
                moved = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, *point, 1.0]
                expr = " * ".join(filter(None, (comp.constant(moved), expr)))
            self._nodes[derived] = {"id": derived, "kind": "derived"}
            self._emit_matrix(derived, "world", expr, comp)
        return derived

    def _emit_matrix(self, node_id: str, channel: str, expr: str, comp: _Composition) -> None:
        params: Dict[str, Any] = {"expr": expr or comp.identity()}
        if comp.constants:
            params["constants"] = comp.constants
        self._emit("transform", "matrix", {"id": node_id, "channels": [channel]}, comp.sources, params, comp.provenance)

    def _read_matrix(self, node: Node) -> None:
        """One ``transform/matrix`` for each ``offsetParentMatrix`` the network ends in; a node
        that ends elsewhere is read by what takes it, else opaque."""
        out = self.MATRIX_OUT.get(self.scene.type(node))
        if out is None:
            self._opaque(node, self._moves(node))
            return
        for there, attr in self.scene.outs(node).get(out, ()):
            if attr != "offsetParentMatrix":
                continue
            comp = _Composition()
            expr = self._matrix_of(node, out, comp)
            if expr is None:
                self._opaque(node, self._moves(node))
                return
            self._emit_matrix(self._add(there), "offset_parent", expr, comp)

    # ------------------------------------------------------------------ expressions
    #: What Maya calls what the graph's grammar has too (its ``clamp`` takes the bounds first).
    CALLS = frozenset(("abs", "min", "max", "floor", "ceil", "sqrt", "sin", "cos", "tan", "atan2", "clamp"))
    #: ``node.attr`` in an expression (never a number's point, a ``$v.x``).
    REF = re.compile(r"(?<![\w.$])([A-Za-z_][\w:|]*)\.([A-Za-z_]\w*)")
    #: ``float $v = ...``: written out where it is read.
    LOCAL = re.compile(r"^(?:float\s+)?\$(\w+)\s*=(?!=)(.*)$", re.S)

    def _read_expression(self, node: Node) -> None:
        """One ``expr`` for each plug of the tree it sets. A statement that is no plain
        assignment (a branch, ``time``, a vector, a word the grammar lacks, a plug another
        sets) keeps the whole of it opaque."""
        stated = self._statements(node)
        if stated is None:
            self._opaque(node, self._moves(node))
            return
        for target, expr, comp in stated:
            self._declare(*target)
            self._emit("channel", "expr", self._plug(*target), [dict(s) for s in comp.sources], {"expr": expr}, [self._from(node)])

    def _statements(self, node: Node) -> Optional[List[Tuple[End, str, _Composition]]]:
        """``(what it sets, the expression, its operands)`` of each statement."""
        text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", self.scene.expression(node), flags=re.S)
        variables: Dict[str, str] = {}

        def inline(text: str) -> str:
            return re.sub(r"\$(\w+)", lambda m: variables.get(m.group(1), m.group(0)), text)

        written: List[Tuple[End, str]] = []
        for statement in filter(None, (part.strip() for part in text.split(";"))):
            local = self.LOCAL.match(statement)
            if local:
                variables[local.group(1)] = f"({inline(local.group(2))})"
                continue
            left, equals, right = statement.partition("=")
            ref = self.REF.fullmatch(left.strip())
            target = self._spoken(ref) if ref and equals and not right.startswith("=") else None
            if target is None:
                return None
            written.append((target, inline(right)))
        sets = {self._plug(*target) for target, _body in written}
        if not written or len(sets) != len(written):
            return None
        out = [(target, *self._worked(body, sets)) for target, body in written]
        return None if any(expr is None for _target, expr, _comp in out) else out

    def _worked(self, body: str, sets: Iterable[str]) -> Tuple[Optional[str], _Composition]:
        """The right side of a statement in the graph's grammar; ``None`` where it has no
        words for it."""
        comp = _Composition()

        def operand(match: "re.Match") -> str:
            end = self._spoken(match)
            if end is None or self._plug(*end) in sets:
                raise LookupError(match.group(0))
            self._declare(*end)
            return comp.plug(self._plug(*end))

        try:
            tree = ast.parse(self.REF.sub(operand, body).strip(), mode="eval")
        except (LookupError, SyntaxError):
            return None, comp
        for part in ast.walk(tree):
            if isinstance(part, ast.Call):
                name = getattr(part.func, "id", None)
                if name not in self.CALLS or name == "clamp" and len(part.args) != 3:
                    return None, comp
                if name == "clamp":
                    part.args = [part.args[2], part.args[0], part.args[1]]
            elif isinstance(part, ast.BinOp) and isinstance(part.op, ast.Div):
                if all(isinstance(side, ast.Constant) and type(side.value) is int for side in (part.left, part.right)):
                    return None, comp  # MEL divides two whole numbers as whole numbers
        expr = ast.unparse(tree)
        return (None if RigGraph.validate_expression(expr, [s["role"] for s in comp.sources]) else expr), comp

    def _spoken(self, match: "re.Match") -> Optional[End]:
        """The plug of the tree an expression's ``node.attr`` names; ``None`` for a utility
        node's, a name two nodes share, a value that is no number."""
        found = self.scene.named(match.group(1))
        if len(found) != 1 or not self.scene.is_a(found[0], "dagNode"):
            return None
        return (found[0], match.group(2)) if self._kind(found[0], match.group(2)) in self.SCALARS else None

    # ------------------------------------------------------------------ plain wires
    def _wires(self) -> List[Tuple[End, End, float]]:
        """``(what it sets, what it reads, times what)`` of each plain wire: a channel or an
        attribute of a person's on a transform, read from another's number with no more than
        a unit conversion between. No driver node sits on one, so no census finds it."""
        out = []
        for node in (node for kind in self.WIRED for node in self.scene.every(kind)):
            for attr in self.scene.outs(node):
                for (there, into), factor in self._reaches(node, attr):
                    if self.scene.type(there) not in self.WIRED:
                        continue
                    if "." in self.CHANNELS.get(into, "") or (self.scene.declared(there, into) or {}).get("own"):
                        if self._kind(node, attr) in self.SCALARS:
                            out.append(((there, into), (node, attr), factor))
        return out

    def _read_wire(self, dest: End, source: End, factor: float) -> None:
        self._declare(*source)
        self._declare(*dest)
        self._emit(
            "channel", "linear", self._plug(*dest), [{"plug": self._plug(*source), "role": "a"}],
            {"scale": factor, "offset": 0.0}, [f"wire:{self.scene.name(dest[0])}.{dest[1]}"],
        )  # fmt: skip

    def _read_motion_path(self, node: Node) -> None:
        scene, moved, curve = self.scene, self._moves(node), self.scene.source(node, "geometryPath")
        if not moved or not curve:
            self._opaque(node, moved)
            return
        owner = scene.above(curve[0]) if scene.is_a(curve[0], "shape") else curve[0]
        sources = [{"id": self._add(owner), "role": "curve"}]
        params: Dict[str, Any] = {
            "u": self._value(node, "uValue"), "follow": bool(scene.get(node, "follow")), "front_axis": "xyz"[scene.get(node, "frontAxis")],
            "up_axis": "xyz"[scene.get(node, "upAxis")], "bank": bool(scene.get(node, "bank")),
        }  # fmt: skip
        by = scene.source(node, "worldUpMatrix")
        if scene.get(node, "worldUpType") in (1, 2) and by:
            sources.append({"id": self._add(by[0]), "role": "up"})
            params["up_ref"] = {"kind": "object", "role": "up"}
        self._emit("transform", "path", {"id": self._add(moved[0]), "channels": ["translate", "rotate"]}, sources, params, [self._from(node)])

    # ------------------------------------------------------------------ skins
    SKINNING = ("classicLinear", "dualQuaternion", "weightBlended")

    def _read_skin(self, node: Node) -> None:
        """One ``points/skin`` for each shape it ends in: which joints move it, never how much
        of each (a mesh's skin travels with the mesh). It makes the tie between joints and
        what they move one the graph has: a hose's drivers reach its chain only through the
        skin on its curve."""
        held = self.scene.skin(node)
        owners = [(self.scene.above(shape), shape) for shape in held["geometry"]]
        if not owners or not held["joints"]:
            self._opaque(node, [owner for owner, _shape in owners])
            return
        sources = [{"id": self._add(joint), "role": "influence"} for joint in held["joints"]]
        for owner, shape in owners:
            kind = self.scene.type(shape)
            params: Dict[str, Any] = {"geometry": self.GEOMETRY.get(kind, kind)}
            if kind == "nurbsCurve":
                params.update(self._binding(held, owner, shape))
            self._emit("points", "skin", {"id": self._add(owner), "points": "all"}, [dict(s) for s in sources], params, [self._from(node)])

    def _binding(self, held: Dict[str, Any], owner: Node, shape: Node) -> Dict[str, Any]:
        """What a skinned CURVE's motion is made of, which no carrier ships: ``cv = sum(w *
        rest * geom * bind * the joint's world)``, or the same blended as dual quaternions."""
        rest = self._curve(owner, before=True) or self._curve(owner)
        joints = range(len(held["joints"]))
        points = range(len(self.scene.curve(shape).get("cvs") or ()))
        return {
            "weights": [[float(held["weights"].get(point, {}).get(which, 0.0)) for which in joints] for point in points],
            "bind": held["binds"],
            "rest_points": rest.get("cvs") or [],
            "geom_matrix": held["geom"],
            "method": self.SKINNING[held["method"]],
        }


class MaRigReading(_MaRigReadingInternal):
    """A Maya scene's rig as a ``RigGraph`` document (plain data).

    Example:
        >>> data = MaRigReading(MaTextScene(MaText.load("O:/rig.ma"))).graph()
        >>> RigGraph.from_dict(data).coverage()["unaccounted"]
        0
    """

    #: The shapes a rig draws itself with: a transform that holds any other is content.
    DRAWN = frozenset(("nurbsCurve", "bezierCurve", "locator"))

    def census(self) -> Dict[str, List[Any]]:
        """``{type: its nodes}`` of every driver the scene has. A key curve is one only where
        something is wired into it; ``wire`` holds each plain wire, a driver with no node."""
        kinds = (*self.BLENDS, "aimConstraint", "poleVectorConstraint", *self.OPAQUE_CONSTRAINTS, "ikHandle", "motionPath", "expression")
        out: Dict[str, List[Any]] = {}
        for kind in (*kinds, *self.DRIVEN_KEYS, *self.MATH, *self.MATRICES, "skinCluster", *self.SOLVERS):
            nodes = self.scene.every(kind)
            out[kind] = [n for n in nodes if self.scene.source(n, "input")] if kind in self.DRIVEN_KEYS else nodes
        out["wire"] = self._wires()
        return {kind: nodes for kind, nodes in out.items() if nodes}

    def graph(self) -> Dict[str, Any]:
        """The document: ``version``, ``source`` (with its ``census``, and the drivers that
        move nothing, ``inert``), ``nodes`` and ``records``. Every driver counted is in some
        record's ``provenance``."""
        for held in (self._nodes, self._held, self._records, self._inert):
            held.clear()
        census = self.census()
        readers = {
            **dict.fromkeys(self.BLENDS, self._read_blend),
            "aimConstraint": self._read_aim,
            "ikHandle": self._read_ik,
            "motionPath": self._read_motion_path,
            "expression": self._read_expression,
            "skinCluster": self._read_skin,
            **dict.fromkeys(self.DRIVEN_KEYS, self._read_driven_key),
            **dict.fromkeys(self.MATH, self._read_math),
            **dict.fromkeys(self.MATRICES, self._read_matrix),
            **dict.fromkeys(self.OPAQUE_CONSTRAINTS, lambda node: self._opaque(node, [self._driven_by(node)])),
            **dict.fromkeys(self.SOLVERS, lambda node: self._opaque(node, self._moves(node))),
        }
        for kind, nodes in census.items():
            if kind == "wire":
                for wire in nodes:
                    self._read_wire(*wire)
            elif kind != "poleVectorConstraint":  # read by the handle it serves
                for node in nodes:
                    readers[kind](node)
        # What is in no record by now drives something nobody read: a pole with no handle, a
        # math or matrix node whose network did not compose.
        told = {entry for record in self._records for entry in record["provenance"]}
        for kind in ("poleVectorConstraint", *self.MATH, *self.MATRICES):
            for node in census.get(kind, ()):
                if self._from(node) not in told and self.scene.name(node) not in self._inert.get(kind, ()):
                    self._opaque(node, [self._driven_by(node)] if kind == "poleVectorConstraint" else self._moves(node))
        clock = self.scene.clock()
        counts = {kind: len(nodes) - len(self._inert.get(kind, ())) for kind, nodes in census.items()}
        return {
            "version": 1,
            "source": {
                "app": "maya",
                **{name: clock[name] for name in ("app_version", "up_axis", "linear_unit", "time_unit", "fps", "frame_range")},
                "angular_unit": "deg",
                "rest_frame": clock["now"],
                "census": {kind: count for kind, count in counts.items() if count > 0},
                "inert": dict(self._inert),
            },
            "nodes": list(self._nodes.values()),
            "records": list(self._records),
        }

    def section(self, frames: Sequence[float]) -> Dict[str, Any]:
        """The ``rig`` section of a hand-off that samples *frames*: the ``graph``, its
        ``coverage``, and what a consumer holds its own build against: ``verify_samples``,
        where each node a record moves stands at each frame, and ``verify_axes``, its world
        axes there, with those of every node a record reads at the first."""
        data = self.graph()
        graph = RigGraph.from_dict(data)
        moved = sorted({node_id for record in graph.records for node_id in record.target_ids()})
        read = sorted({node_id for record in graph.records for node_id in record.node_ids()}.difference(moved))
        samples: Dict[str, Dict[str, List[float]]] = {}
        axes: Dict[str, Dict[str, List[List[float]]]] = {}
        now = self.scene.clock()["now"]
        try:
            for index, frame in enumerate(frames):
                self.scene.go(frame)
                for node_id in moved + (read if index == 0 else []):
                    node = self._held.get(node_id)
                    if node is None or not self.scene.is_a(node, "transform"):
                        continue
                    world = [float(v) for v in self.scene.world(node)]
                    if node_id not in read:
                        samples.setdefault(node_id, {})[str(frame)] = world[12:15]
                    axes.setdefault(node_id, {})[str(frame)] = [world[0:3], world[4:7], world[8:11]]
        finally:
            self.scene.go(now)
        return {"graph": data, "coverage": graph.coverage(), "verify_samples": samples, "verify_axes": axes}

    def machinery(self, roots: Iterable[Node], graph: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, str], Tuple[str, ...]]:
        """The apparatus a rig is worked with, which a bake leaves with nothing to do:
        ``({path: kind}, kept)``, ``kept`` the paths of apparatus that shares its short name
        with a node that must stay (``RigMachinery``, which decides).

        What holds any other shape than a rig draws itself with is content, and so is what a
        skin of content hangs on. The rig is what *graph* names, every constraint and IK node,
        and every control a ``controller`` tag names.

        Parameters:
            roots: The nodes to tell of, with what hangs under them.
            graph: The scene's rig, where it was read already (:meth:`graph`).
        """
        scene = self.scene
        held = dict(self._under(roots))
        nodes = {path: self._kind_of(node) for path, node in held.items() if scene.is_a(node, "transform")}
        stays: List[Node] = []
        for cluster in scene.every("skinCluster"):
            skin = scene.skin(cluster)
            if any(scene.type(shape) not in self.DRAWN for shape in skin["geometry"]):
                stays += skin["joints"]
        rig: List[Node] = [node for kind in self._apparatus() for node in scene.every(kind)]
        for tag in scene.every("controller"):
            control = scene.source(tag, "controllerObject")
            rig += [control[0]] if control else []
        named = {node["path"] for node in (graph or self.graph())["nodes"] if node.get("path")}
        seeds = {path for path, node in held.items() if node in rig or scene.path(node) in named}
        kinds = RigMachinery.classify(nodes, seeds=seeds, protected=[path for path, node in held.items() if node in stays])
        return RigMachinery.unambiguous(kinds, held)

    def _apparatus(self) -> Tuple[str, ...]:
        return (*self.BLENDS, "aimConstraint", "poleVectorConstraint", *self.OPAQUE_CONSTRAINTS, "ikHandle", "ikEffector")

    def _under(self, roots: Iterable[Node]) -> Iterator[Tuple[str, Node]]:
        """``(path, node)`` of *roots* and all that hangs under them."""
        going = [(self.scene.path(node), node) for node in roots]
        while going:
            path, node = going.pop()
            yield path, node
            going += [(f"{path}|{self.scene.name(kid).rpartition('|')[2]}", kid) for kid in self.scene.below(node)]

    def _kind_of(self, node: Node) -> str:
        """What a transform is, of ``RigMachinery.KINDS``, or content."""
        scene, kind = self.scene, self.scene.type(node)
        shapes = {scene.type(s) for s in scene.below(node, "shape") if not scene.get(s, "intermediateObject")}
        if shapes - self.DRAWN:
            return RigMachinery.CONTENT
        if scene.is_a(node, "constraint"):
            return "constraint"
        if kind in ("ikHandle", "ikEffector", "joint"):
            return "joint" if kind == "joint" else "ik"
        return "group" if not shapes else "locator" if shapes == {"locator"} else "control"

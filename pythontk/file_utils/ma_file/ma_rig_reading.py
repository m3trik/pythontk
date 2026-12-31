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
(``|rig|ns:ctrl`` -> ``/rig/ns_ctrl``), apart from what stands beside it (``MaTextScene.step``).
"""

import ast
import functools
import itertools
import math
import re
from types import MappingProxyType
from typing import Any, Callable, Collection, Container, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from pythontk.core_utils.containment import Containment
from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr
from pythontk.core_utils.engines.rig_graph.rig_landing import RigLanding
from pythontk.core_utils.engines.rig_graph.rig_matrix import RigMatrix
from pythontk.core_utils.engines.rig_graph.rig_machinery import RigMachinery
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph, RigNode, RigRecord, RigRefusal
from pythontk.core_utils.engines.rig_graph.rig_ops import RigOp
from pythontk.core_utils.engines.rig_graph.rig_program import RigProgram
from pythontk.math_utils.key_curve import KeyCurve
from pythontk.file_utils.ma_file.ma_deform_numbers import MaDeformNumbers
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_expression import MaExpression
from pythontk.file_utils.ma_file.ma_functions import MaFunctions
from pythontk.file_utils.ma_file.ma_ik import MaIk
from pythontk.file_utils.ma_file.ma_layers import MaLayers
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_quaternions import MaQuaternions
from pythontk.file_utils.ma_file.ma_ramp import MaStops
from pythontk.file_utils.ma_file.ma_reach import MaReach
from pythontk.file_utils.ma_file.ma_rivets import MaRivet
from pythontk.file_utils.ma_file.ma_scene import End, MaTextScene, Node
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape
from pythontk.file_utils.ma_file.ma_text import MaText
from pythontk.file_utils.usd.layers import UsdLayers


class _Composition:
    """One composed record's operands while a network is read: its sources, each named by a
    role (``a``, ``b``, ...), its constant matrices (``k0``, ...) and the nodes it was read from."""

    def __init__(self, sources: Iterable[Mapping[str, Any]] = ()) -> None:
        self.sources: List[Dict[str, Any]] = [dict(source) for source in sources]
        self.constants: List[List[float]] = []
        self.provenance: List[str] = []
        self.within: List[Tuple[str, str]] = []  # each plug the reading is inside of now
        self.told: Dict[Tuple[str, str], str] = {}  # what each plug read already gives
        self.goes_on: Dict[str, "_Steps"] = {}  # each role that is a step of a network told so
        self.apart = False  # whether each expression it comes to is a program of its own, however short
        self._roles: Dict[str, str] = {f"given:{source.get('role')}": str(source.get("role")) for source in self.sources}

    #: How many nodes deep a network is read: five calls a node, so half of Python's own stack.
    DEEPEST = 100

    @classmethod
    def inward(cls, read: Callable[..., Optional[str]]) -> Callable[..., Optional[str]]:
        """*read*, a reader of what a node gives at a plug (``read(reading, node, attr,
        comp)``), as one a network may come back to: ``None`` where it comes round to a plug
        it is inside of, or goes deeper than :attr:`DEEPEST`, as for all that does not compose."""

        @functools.wraps(read)
        def held(reading: Any, node: Node, attr: str, comp: "_Composition") -> Optional[str]:
            plug = (reading.scene.path(node), attr)
            if plug in comp.within or len(comp.within) >= cls.DEEPEST:
                return None
            comp.within.append(plug)
            try:
                return read(reading, node, attr, comp)
            finally:
                comp.within.pop()

        return held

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

    def weight(self, keys: Mapping[str, Any]) -> str:
        """A number keyed in time (``RigGraph.is_keyed``): a weight, or one that math reads."""
        return self._role(f"weight:{keys}", {"weight": keys})

    def keys(self, keys: Mapping[str, Any]) -> str:
        """A key curve (``KeyCurve.to_dict``) a word reads a number through (``keyed``)."""
        return self._role(f"keys:{keys}", {"keys": keys})

    def clock(self) -> str:
        """The frame the scene stands at (``RigGraph.CLOCK``)."""
        return self.measure(**RigGraph.CLOCK)

    def constant(self, values: Sequence[float]) -> str:
        """A constant matrix's name, or ``""`` for identity (a product drops it)."""
        if all(abs(a - b) < 1e-12 for a, b in zip(values, MaMatrix.IDENTITY)):
            return ""
        return self.identity(values)

    def identity(self, values: Optional[Sequence[float]] = None) -> str:
        """A constant's name even when it is identity (a blend's operand)."""
        self.constants.append([float(v) for v in (values or MaMatrix.IDENTITY)])
        return f"k{len(self.constants) - 1}"

    def touched(self, entry: str) -> None:
        if entry not in self.provenance:
            self.provenance.append(entry)

    def says(self, plug: Tuple[str, str], expr: str) -> str:
        """*expr*, what a node gives at *plug*, as what reads that says it: whole."""
        self.told[plug] = expr
        return expr

    def mark(self) -> Tuple[int, ...]:
        """Where the reading stands, to come :meth:`back` to."""
        return len(self._roles), len(self.told), len(self.sources), len(self.provenance)

    def back(self, mark: Tuple[int, ...]) -> None:
        """Forget what was read since *mark*: it is told elsewhere."""
        roles, told, sources, provenance = mark
        self._roles, self.told = dict(list(self._roles.items())[:roles]), dict(list(self.told.items())[:told])
        del self.sources[sources:], self.provenance[provenance:]

    @staticmethod
    def number(value: float) -> str:
        """*value* as an expression says it: in ten digits where they are all it has, else
        whole, so a factor of a unit (57.29577951308232) folds back out of it."""
        value = float(value)
        text = f"{value:.10g}"
        text = text if float(text) == value else repr(value)
        return f"({text})" if text.startswith("-") else text


class _Steps(_Composition):
    """A network told a step at a time: each number one of its nodes gives is a local of a
    ``program``, worked out once, so nothing is said twice and nothing grows. What reads one
    goes on in it (:meth:`MaRigReading._stepped`). No program reads a number through a key
    curve: one ends there, and the next takes what the curve makes of it (:meth:`programs`)."""

    def __init__(self) -> None:
        super().__init__()
        self.steps: Dict[str, str] = {}  # each local's expression, in the order they run
        self.gives: Dict[str, Tuple[str, str]] = {}  # the plug each is what is given at
        #: Each number read through a key curve: the curve's role, and what it is read at, a step or a source.
        self.curves: Dict[str, Tuple[str, str, float, float]] = {}

    def says(self, plug: Tuple[str, str], expr: str) -> str:
        expr, lifted = RigExpr.lifted(expr)
        named: Dict[str, str] = {}
        for word, (keys, over) in lifted.items():
            fit = RigExpr.affine(over := RigExpr.inlined(over, named))
            if fit is None or not fit[0] or fit[1] <= 0.0 or fit[0] in self.curves:
                fit = self._step(plug, over), 1.0, 0.0
            named[word] = self._free(f"{keys}_{fit[0]}")
            self.curves[named[word]] = keys, *fit
        return super().says(plug, self._step(plug, RigExpr.inlined(expr, named) if named else expr))

    def _free(self, name: str) -> str:
        while name in self.steps or name in self.curves:
            name += "_"
        return name

    def _step(self, plug: Tuple[str, str], expr: str) -> str:
        name = self._free(re.sub(r"\W", "_", f"{MaText.own_name(plug[0])}_{plug[1]}").strip("_"))
        self.steps[name], self.gives[name] = expr, plug
        return name

    def programs(self, outputs: Sequence[str], named: Callable[[str], str]) -> Tuple[List[Tuple[str, str, List[Dict[str, Any]]]], Dict[str, str]]:
        """``([(its node, its text, its sources)], {step: the plug it is read by})`` of the programs that
        give the steps *outputs*, of the steps they take alone: one, and one more past each key curve
        in a row, each on the node *named* of its first output's step."""
        reads, late = {}, {}  # what each step reads, a curve as itself; how many curves in a row stand before it
        for name, expr in self.steps.items():
            reads[name] = RigExpr.names(expr)
            before = [late[at] if at in late else late.get(self.curves[at][1], -1) + 1 if at in self.curves else 0 for at in reads[name]]
            late[name] = max(before, default=0)
        taken, going, passed = set(), list(outputs), list(outputs)
        while going:
            name = going.pop()
            if name in taken or name not in self.steps:
                continue
            taken.add(name)
            for at in reads[name]:
                step = self.curves[at][1] if at in self.curves else at
                going.append(step)
                if late.get(step, late[name]) < late[name]:
                    passed.append(step)
        given = {str(source["role"]): source for source in self.sources}
        out, places = [], {}
        for stage in sorted({late[name] for name in taken}):
            mine = [name for name in self.steps if name in taken and late[name] == stage]
            outs = [name for name in dict.fromkeys((*outputs, *(name for name in mine if name in passed))) if name in self.steps and late[name] == stage]
            read, fed, said = {at for name in mine for at in reads[name]}, [], {}
            for at in (*given, *self.curves, *self.steps):
                if at not in read or late.get(at, -1) == stage:
                    continue
                if at in given and given[at].get("measure") == RigGraph.CLOCK["measure"]:
                    said[at] = "frame"
                    continue
                keys, on, scale, offset = self.curves.get(at, ("", at, 1.0, 0.0))
                source = {"plug": places[on]} if on in places else given[on]
                if keys:
                    source = {**source, "keyed": KeyCurve.from_dict(given[keys]["keys"]).with_times_mapped(1.0 / scale, -offset / scale).to_dict()}
                said[at] = f"I[{len(fed)}]"
                fed.append({**source, "role": f"I{len(fed)}"})
            node = named(outs[0])
            places.update({name: f"{node}.O[{k}]" for k, name in enumerate(outs)})
            lines = [f"{name}: float = {RigExpr.to_python(RigExpr.restated(self.steps[name], RigExpr.RESTATED), said)}" for name in mine]
            out.append((node, "\n".join([*lines, *(f"O[{k}] = {name}" for k, name in enumerate(outs))]), fed))
        return out, places


class _MaRigReadingInternal:
    """Readers, one for each way a thing is driven, and what they share."""

    #: The constraints a ``blend`` states, and the channels each writes.
    BLENDS: Dict[str, Tuple[str, ...]] = {
        "parentConstraint": ("translate", "rotate"),
        "pointConstraint": ("translate",),
        "orientConstraint": ("rotate",),
        "scaleConstraint": ("scale",),
    }
    #: A network of the composable ones (:attr:`MATRIX_OUT`) that ends in an
    #: ``offsetParentMatrix`` is one ``transform/matrix``; the rest are opaque.
    MATRICES = (
        "multMatrix", "blendMatrix", "decomposeMatrix", "composeMatrix", "aimMatrix", "wtAddMatrix", "pickMatrix", "inverseMatrix",
        "parentMatrix", "fourByFourMatrix", "holdMatrix", "passMatrix", "addMatrix", "transposeMatrix", "uvPin", "proximityPin",
    )  # fmt: skip
    #: Each that composes: the plug that gives its matrix, and what tells it (:meth:`_matrix_of`).
    MATRIX_OUT = {
        "multMatrix": ("matrixSum", "_multiplied"), "inverseMatrix": ("outputMatrix", "_whole_word"), "blendMatrix": ("outputMatrix", "_blended"),
        "transposeMatrix": ("outputMatrix", "_whole_word"),
        "aimMatrix": ("outputMatrix", "_aimed"), "pickMatrix": ("outputMatrix", "_some_parts"), "parentMatrix": ("outputMatrix", "_parented"),
        "composeMatrix": ("outputMatrix", "_composed"), "fourByFourMatrix": ("output", "_rowed"), "holdMatrix": ("outMatrix", "_passed"),
        "uvPin": ("outputMatrix", "_pinned"), "proximityPin": ("outputMatrix", "_pinned"), "passMatrix": ("outMatrix", "_passed"), "choice": ("output", "_chosen"), "addMatrix": ("matrixSum", "_summed"), "wtAddMatrix": ("matrixSum", "_summed"),
    }  # fmt: skip
    #: What :class:`MaRigBuilder` calls a network no record named, after the node it places: on its
    #: offset parent matrix, and by its own channels.
    OFFSET_NAMED, PLACE_NAMED = "{}_offsetMatrix", "{}_decomposeMatrix"
    #: The math nodes, the two that measure (a distance, a curve's length) among them.
    MATH = ("remapValue", "distanceBetween", "curveInfo", "pointOnCurveInfo", "nearestPointOnCurve", "rotationFromMatrix", "scaleFromMatrix", *MaFunctions.KINDS, *MaQuaternions.INPUTS)
    #: Those that tell a place of a curve, by what its ``transform/path`` says of it (``kind``).
    CURVE_PLACES = {"pointOnCurveInfo": "point", "nearestPointOnCurve": "nearest"}
    #: One that measures a curve up to a place of it, a shape: its plugs of the curve and the place.
    CURVE_RUNS = {"arcLengthDimension": ("nurbsGeometry", "uParamValue")}
    #: What each three numbers of one are of that place (``RigGraph.PLACE_PARTS``): where it is, and
    #: the first two axes of its frame, its way there and its normal.
    CURVE_PARTS = {"position": "t", "normalizedTangent": "mx", "normalizedNormal": "my"}
    #: Maya's own plumbing and every driver with another before it: looked through.
    THROUGH = frozenset(MATRICES + MATH) | {
        "unitConversion", "pairBlend", "unitToTimeConversion", "timeToUnitConversion", *MaLayers.NODES,
    }  # fmt: skip
    #: Of those, what only mixes or passes on what others give: no driver itself.
    PASSES = THROUGH.difference(MATRICES, MATH)
    #: Where a node stands, what it hangs under does, and how it stands there, as a matrix, and
    #: their inverses.
    PLACES = ("worldMatrix", "worldInverseMatrix", "parentMatrix", "parentInverseMatrix", "matrix", "inverseMatrix")
    #: Key curves over anything but the clock: a driven key; a time curve something gives its time.
    DRIVEN_KEYS = ("animCurveUL", "animCurveUA", "animCurveUU", "animCurveUT", "animCurveTL", "animCurveTA", "animCurveTU", "animCurveTT")
    #: The nodes of the tree that place what is wired to them, by no number of their own.
    PLACED = frozenset(MaRivet.LAST)
    #: HumanIK's nodes: each character is read whole from the node that writes its skeleton
    #: (:attr:`CHARACTER`, :meth:`_read_character`), the rest of its network with it.
    SOLVERS = MaEval.HUMAN_IK
    #: The node a HumanIK character is read from, and the ends of its network where its
    #: joints, controls and effectors are wired in: ``(node type, the plug's tail)``.
    CHARACTER = "HIKState2SK"
    CHARACTER_PARTS = {"joint": ("HIKCharacterNode", ""), "control": ("HIKFK2State", "GX"), "effector": ("HIKEffector2State", "GX[0]")}
    GEOMETRY = {"mesh": "mesh", "nurbsCurve": "curve", "bezierCurve": "curve", "nurbsSurface": "surface", "lattice": "lattice"}
    SHEARS = ("shearXY", "shearXZ", "shearYZ")
    CHANNELS = {
        **{f"{name}{axis}": f"{name}.{axis.lower()}" for name in ("translate", "rotate", "scale") for axis in "XYZ"},
        **{name: name for name in ("translate", "rotate", "scale", "visibility")},
        **{name: RigGraph.limit_on(*held) for name, held in MaEval.LIMITS.items()},
    }
    #: The types a scalar wire or expression reads and writes.
    SCALARS = frozenset(("double", "float", "doubleLinear", "doubleAngle", "long", "short", "byte", "bool", "enum", "time"))

    def __init__(
        self,
        scene: MaTextScene,
        ends: Optional[Mapping[Tuple[str, str], Any]] = None,
        bound: Optional[Callable[[Node], Optional[Sequence[float]]]] = None,
        crosses: Optional[Callable[[Node, str], bool]] = None,
        origin: Optional[Callable[[Node], Optional[Sequence[float]]]] = None,
        scaled: Optional[Mapping[Tuple[str, str], Sequence[str]]] = None,
        logger: Any = None,
    ):
        self.scene = scene
        self.faults = Containment(logger)
        self._scaled = dict(scaled or {})
        self._origin = origin
        self._told_of = crosses
        self._bound = bound
        #: Each plug past the tree the reading was told of, a compound's parts each: every end
        #: it is of the graph's (the node: as the graph states it, one of the tree, or none for
        #: what the plug's own hangs under; its channel there, the scale and the offset that
        #: make the plug's number the channel's).
        self._ends: Dict[Tuple[str, str], List[Tuple[Any, str, float, float]]] = {}
        for (name, attr), told in (ends or {}).items():
            told = [(dict(end[0]) if isinstance(end[0], Mapping) else end[0], end[1], *map(float, end[2:] or (1.0, 0.0))) for end in (told if isinstance(told, list) else [told])]
            for node in scene.named(name):
                parts = tuple((scene.declared(node, attr) or {}).get("children") or ())
                if self._fed_alike(node, parts):  # else no one number: what drives it is read as any network
                    self._ends.update({(name, part): told for part in (attr, *parts)})
        #: Each node that keeps constraints of another app's (:meth:`_read_stack`,
        #: :meth:`_read_idle`): the node they are on, and the constraints.
        self._stacks: Dict[str, Tuple[Node, List[Dict[str, Any]]]] = self._stacks_of()
        for name, (moved, held) in self._stacks.items():  # what drives a strength of one sets a plug of its own
            own = {"id": f"{self._id(moved)}/{UsdLayers.spelled(name)}", "path": name, "kind": "transform"}
            for node in scene.named(name):
                self._ends.update({(name, self._number_kept(node, role, called)): [(own, word, 1.0, 0.0)] for role, (called, word) in MaEval.numbers_kept(held).items()})
        self._nodes: Dict[str, Dict[str, Any]] = {}
        self._held: Dict[str, Node] = {}  # each id's node of the scene
        self._records: List[Dict[str, Any]] = []
        self._inert: Dict[str, List[str]] = {}
        #: What another app plays a little apart, each a sentence.
        self.notices: List[str] = []
        self._programs: Dict[str, str] = {}  # each expression read as a program: its node's id
        #: Each network told a step at a time (:meth:`_stepped`), by the path of each node in it that
        #: was read there first; and each plug one is read by: ``(the network, the node, its step)``.
        self._stepping: Dict[str, _Steps] = {}
        self._long: Dict[str, Tuple[_Steps, Node, str]] = {}
        self._plains: Dict[str, Optional[Dict[int, ast.AST]]] = {}  # each expression that only sets outputs: what each is (:meth:`_plain`)
        self._told: Set[str] = set()  # each node some record was read from
        #: Each node of a network that fits a spline chain to its curve (:meth:`_fitted`), bends a
        #: chain by its goal's distance (``MaReach``), or tells an aim where its up stands
        #: (:meth:`_standing`).
        self._fits: Set[str] = set()
        #: Each node that sets a channel and no reader is for (:meth:`_unworded`), by its path:
        #: the plugs it sets.
        self._sets_of: Dict[str, List[End]] = {}
        self._points: Dict[Tuple[Any, ...], str] = {}  # what each derived node stands for (:meth:`_carried`): its id
        self._goals: Dict[str, Optional[Tuple[Node, Node]]] = {}  # a handle's path: the goal it is read as (:meth:`_goal_of`)
        #: What is told by how the file plays (:meth:`_look_on`): whose it is, the frames to look at, and
        #: what to ask at each, which gives whether it is told by then.
        self._asked: List[Tuple[Node, Set[float], Callable[[], bool]]] = []
        #: Each node that turns another, and the record it is.
        self._turns: List[Tuple[Node, Dict[str, Any]]] = []
        #: Each ``decomposeMatrix`` a source is told by the angles of, by its path, with the ``half_turns`` those
        #: sources share (:meth:`_spelled`).
        self._spells: Dict[str, Tuple[Node, Dict[str, int]]] = {}
        #: ``{record id: {frame: how the angles it goes by are told there}}`` of each read one by one: how
        #: Maya names a half turn, or another turn its last digit names (:meth:`_half_turned`), and
        #: nothing at any other.
        self._edges: Dict[str, Dict[float, str]] = {}
        #: Each constraint that points a node at others by Maya's own rule, by its word in a record's
        #: ``provenance``.
        self._aims: Dict[str, Node] = {}
        #: The plugs of a constraint's own numbers that something beside its record reads (:meth:`_shared`).
        self._numbers: List[str] = []

    # ------------------------------------------------------------------ identity
    def _id(self, node: Node) -> str:
        above = self.scene.above(node)
        return f"{self._id(above) if above is not None else ''}/{self.scene.step(node)}"

    def _plug(self, node: Node, attr: str) -> str:
        """A plug as the graph names it: ``<id>.<channel>``, one of what a transform draws
        by the transform (``RigNode.DRAWN``)."""
        if self._is_kept(node, attr):
            return self._sets(node, attr)[0][0]
        node, channel = self._where(node, attr)
        return f"{self._id(node)}.{channel}"

    def _where(self, node: Node, attr: str) -> Tuple[Node, str]:
        """``(the node of the graph, its channel there)`` *attr* of *node* is, one of an array by its place in it."""
        weighed = self._weighed((node, attr))
        if weighed is not None:
            return weighed
        if self._crosses(node, attr.split("[")[0]) and self.scene.is_a(node, "shape"):
            return self.scene.above(node), f"{RigNode.DRAWN}.{attr}"
        return node, self.CHANNELS.get(attr, attr)

    def _crosses(self, node: Node, attr: str) -> bool:
        """Whether *attr* of *node* crosses by its name, as the reading was told (*crosses*)."""
        return self._told_of is not None and self.scene.is_a(node, "dagNode") and self._told_of(node, attr)

    def _from(self, node: Node) -> str:
        return f"{self.scene.type(node)}:{self.scene.name(node)}"

    @staticmethod
    def named_in(word: str) -> str:
        """The node a word of a record's ``provenance`` names, as its scene names it
        (``MaTextScene.name``): a word is the node's type, a colon, that name.

        Example:
            >>> MaRigReading.named_in("pointConstraint:tail_pointConstraint1")
            'tail_pointConstraint1'
        """
        return word.split(":", 1)[-1]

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
                kind = {"locator": "locator", **self.GEOMETRY, "nurbsSurface": "transform"}.get(scene.type(shapes[0]), "transform")
        rest: Dict[str, Any] = {}
        if scene.is_a(node, "transform"):
            rest = {name: [float(v) for v in scene.get(node, name)] for name in ("translate", "rotate", "scale")}
            rest["rotate_order"] = MaMatrix.ORDERS[scene.get(node, "rotateOrder")]
            turns = scene.rest(node) if kind == "joint" else {"rotateAxis": [float(v) for v in scene.get(node, "rotateAxis")]}
            origin = self._origin(node) if self._origin is not None else None
            if origin and any(origin):
                rest["origin"] = [float(v) for v in origin]
            axis = turns["rotateAxis"]
            if any(axis):  # what its channels turn about: a root from a Z-up scene has one
                rest["rotate_axis"] = axis
            if not scene.source(node, self.STACKED) and self._matrix(node, self.STACKED, _Composition()):  # still, and more than none
                rest["offset_parent"] = [float(v) for v in scene.get(node, self.STACKED)]
            if kind == "joint":
                rest["rotate"], rest["joint_orient"] = turns["rotate"], turns["jointOrient"]
                # Under a handle ``rotate`` is what the solver left; this is where it starts.
                rest["preferred_angle"] = turns["preferredAngle"]
                rest.update(self._bound_rest(node, rest))
                limits = self._turn_limits(node)
                if any(limits):
                    rest["limits"] = limits
        out = {"id": node_id, "path": scene.path(node), "kind": kind, "rest": rest}
        shape = self._curve(node) if kind == "curve" else None
        if shape:
            out["shape"] = shape
        return out

    def _turn_limits(self, node: Node) -> List[Optional[List[Optional[float]]]]:
        """What *node*'s own limits hold each axis of its ``rotate`` within, ``[the least, the
        most]`` in degrees, ``None`` a side, or an axis, with none: a chain a solver bends
        keeps to them as it bends."""
        held = self.scene.limits(node)
        return [list(held[plug]) if plug in held else None for plug in ("rotateX", "rotateY", "rotateZ")]

    def _bound_rest(self, node: Node, rest: Mapping[str, Any]) -> Dict[str, Any]:
        """A joint's ``translate``, ``rotate`` and ``scale`` where it was bound (schema 12.4:
        a skin's bind pose, a character's stance), on what it hangs under as that was bound,
        else as it stands: where a builder rests its bone, and counts its moves from; nothing
        where nothing bound it. A group a joint hangs under keeps its channels as it stands
        (its pivots are not worked back out of a bound world)."""
        world = self._bound(node) if self._bound is not None else None
        if world is None:
            return {}
        above = self.scene.above(node)
        over = (self._bound(above) or self.scene.world(above)) if above is not None else MaMatrix.IDENTITY
        over = MaMatrix.mul(rest["offset_parent"], over) if "offset_parent" in rest else over  # its own still frame there
        scale, _shear, turn, move = MaMatrix.parts(MaMatrix.mul(world, MaMatrix.inverse(over)))
        ra = MaMatrix.rotation([math.radians(v) for v in rest.get("rotate_axis", (0.0, 0.0, 0.0))])
        jo = MaMatrix.rotation([math.radians(v) for v in rest["joint_orient"]])
        own = MaMatrix.euler(MaMatrix.product(MaMatrix.inverse(ra), turn, MaMatrix.inverse(jo)), MaMatrix.ORDERS.index(rest["rotate_order"]))
        return {"translate": [float(v) for v in move], "rotate": [math.degrees(v) for v in own], "scale": [float(v) for v in scale]}

    def _curve(self, node: Node) -> Dict[str, Any]:
        """What a consumer makes a curve from."""
        for shape in self.scene.below(node, "nurbsCurve"):
            if not self.scene.get(shape, "intermediateObject"):
                held = self.scene.curve(shape)
                return {"type": "nurbsCurve", **held} if held else {}
        return {}

    def _declare(self, node: Node, attr: str) -> None:
        """Record an attribute a person, or a tool, gave a node: its kind, its range, its value
        now (a carrier may write an enum as its NAME, and math needs the number back), and of
        a slot of a vector, the vector and its place in it (a host keeps the vector whole)."""
        weighed = self._weighed((node, attr))
        if weighed is not None:
            self._add(weighed[0])
            return  # a number of the mesh's own, which travels with its shapes
        if self._is_kept(node, attr):
            self._hold(node, attr)
            return
        if attr in self.DIALS and self.scene.type(node) == "ikHandle" and self._goal_of(node):
            return  # the number of a record, as a constraint's weight is: its handle lands as none
        holder, channel = self._where(node, attr)
        node_id = self._add(holder)
        held = None if channel in self.CHANNELS.values() else self.scene.declared(node, attr)
        if not held:
            return
        entry = {name: held[name] for name in ("type", "keyable", "min", "max", "default", "of", "at") if name in held}
        value = self.scene.get(node, attr)
        if isinstance(value, (bool, int, float)):
            entry["value"] = float(value)
        if held.get("enum"):
            entry["enum"] = dict(held["enum"])
        self._nodes[node_id].setdefault("attrs", {}).setdefault(channel, {}).update(entry)
        if self._keyed(node, attr) and any(self.scene.is_a(node, kind) for kind in ("constraint", *MaEval.DIALS)):
            self._hold(node, attr)  # which lands as no node that has its keys

    # ------------------------------------------------------------------ past the tree
    def _fed_alike(self, node: Node, parts: Sequence[str]) -> bool:
        """Whether each of *parts* (a compound's children) of *node* is fed as the
        others are: by one output, through the same conversion of its unit, or by
        nothing. Parts fed apart, or some of them alone, hold no one number."""
        return len({self._behind(node, part) for part in parts}) <= 1

    def _behind(self, node: Node, plug: str) -> Optional[Tuple[str, str, float]]:
        """What drives *plug* of *node* (``MaEval.driver``), by its node's name."""
        fed = self.scene.values.driver(node, plug)
        return (self.scene.name(fed[0]), fed[1], round(fed[2], 12)) if fed else None

    def _past(self, node: Node, attr: str) -> Sequence[Tuple[Any, str, float, float]]:
        """The ends *attr* of *node* is of the graph's, where the reading was told of it
        (``ends``): a number a rig sets that is no channel of the tree's, a material's. One
        of an array is told of by its own name, or with the whole."""
        name = self.scene.name(node) if self._ends else ""
        return self._ends.get((name, attr)) or self._ends.get((name, attr.split("[")[0]), ())

    def _ends_told(self, node: Node, attr: str) -> Tuple[Tuple[str, str], ...]:
        """``(whose, its plug there)`` of each end past the tree *attr* of *node* is (:meth:`_past`), a
        number of what a node draws by that node: two told alike are one."""
        owned = ((self.scene.above(node) if owner is None else owner, channel) for owner, channel, *_unit in self._past(node, attr))
        return tuple((owner["id"] if isinstance(owner, Mapping) else self.scene.path(owner), channel) for owner, channel in owned)

    def _weighed(self, end: Optional[End]) -> Optional[Tuple[Node, str]]:
        """``(the node of the tree, its channel there)`` that *end*, a plug of a node which is
        none of it, is a number of: a blend shape's weight, a number of the mesh it moves. A
        record reads it there as it sets it."""
        told = self._past(*end) if end is not None else ()
        return next(((node, channel) for node, channel, *_unit in told if node is not None and not isinstance(node, Mapping)), None)

    def _sets(self, node: Node, attr: str) -> List[Tuple[str, float, float]]:
        """``(the graph's plug, a scale, an offset)`` of each end *attr* of *node*, which a
        record sets, is of the graph's: a plug of the tree, its node taken in and the
        attribute said, or each past it, in the unit it is told in there."""
        past = self._past(node, attr)
        if not past:
            self._declare(node, attr)
            return [(self._plug(node, attr), 1.0, 0.0)]
        return [(f"{owner}.{channel}", scale, offset) for owner, (_entry, channel, scale, offset) in zip(self._owners(node, attr), past)]

    def _owners(self, node: Node, attr: str) -> List[str]:
        """The id of each node of the graph, taken into it, that *attr* of *node* is a plug of
        (:meth:`_where`, :meth:`_past`)."""
        past = self._past(node, attr)
        for entry in (entry for entry, *_channel in past if isinstance(entry, Mapping)):
            self._nodes.setdefault(entry["id"], dict(entry))
        owners = [entry["id"] if isinstance(entry, Mapping) else self._add(self.scene.above(node) if entry is None else entry) for entry, *_channel in past]
        return owners or [self._add(self._where(node, attr)[0])]

    # ------------------------------------------------------------------ records
    def _tell(self, op: str, dest: End, sources: Sequence[Mapping[str, Any]], params: Mapping[str, Any], provenance: Sequence[str]) -> None:
        """State what sets the plug *dest*: a ``channel`` record of each end it is of the
        graph's (:meth:`_sets`), its value told in that end's unit (``RigExpr.in_unit``);
        beneath animation layers, how much of it those leave (``blend``) and that they add to it."""
        beneath = self.scene.under_layers(dest[0]).get(dest[1])
        if beneath is not None:
            params = {**params, "blend": self._share_said(beneath[1]), "blend_adds": MaLayers.none(dest[1])}
        for target, *unit in self._sets(*dest):
            by = self._scaled.get((self.scene.name(dest[0]), RigGraph.split_plug(target)[1]), ()) if self._scaled else ()
            if [plug for plug in by if plug != dest[1]]:
                self._tell_scaled(op, target, dest, by, sources, params, unit, provenance)
                continue
            self._emit("channel", op, target, [dict(source) for source in sources], RigExpr.in_unit(op, params, unit), list(provenance))

    def _tell_scaled(
        self, op: str, target: str, dest: End, by: Sequence[str], sources: Sequence[Mapping[str, Any]], params: Mapping[str, Any], unit: Sequence[float], provenance: Sequence[str]
    ) -> None:
        """State what sets the plug *target* by *dest*, told there in *unit*, times what each other of
        *by* of its node gives (a blend shape's envelope over one of its weights): an ``expr``, or
        opaque where that says none, a driven key's curve or a factor with keys of its own."""
        node, comp = dest[0], _Composition(sources)
        role = str(sources[0].get("role")) if sources else ""
        text = {"linear": f"{role} * {params.get('scale', 1.0)!r} + {params.get('offset', 0.0)!r}", "expr": params.get("expr")}.get(op)
        others = [plug for plug in by if plug != dest[1]]
        held = self._scalars(node, others, comp) if text is not None else None
        if held is None:
            origin = {"app": "maya", "node_type": self.scene.type(node), "node": self.scene.name(node)}
            self._emit("opaque", "opaque", target, [], {"origin": origin}, list(provenance))
            return
        expr = RigExpr.in_unit("expr", {"expr": " * ".join(f"({one})" for one in (text, *held))}, unit)["expr"]
        expr = RigExpr.reduce(expr)
        self._emit("channel", "expr", target, [dict(source) for source in comp.sources], {"expr": expr}, list(dict.fromkeys((*provenance, *comp.provenance))))

    def _emit(self, shape: str, op: str, target: Any, sources: List[Dict[str, Any]], params: Dict[str, Any], provenance: List[str], name: str = "") -> None:
        self._told.update(provenance)
        self._records.append(
            {
                "id": f"rec_{len(self._records) + 1:03d}", "shape": shape, "op": op, "target": target,
                "sources": sources, "params": params, "provenance": provenance, **({"name": name} if name else {}),
            }  # fmt: skip
        )

    def _named(self, node: Node, default: str = "") -> str:
        """What *node* is called (``MaText.given``), for the record that is it (``RigRecord.name``): nothing
        where it is *default*, the name Maya gives one of its kind, so the target names it
        its own way. The number Maya counts a default name by is none of the name: a second
        ``ikHandle2`` is as much Maya's own as the first. Maya counts every one, so a name
        that ends in no number is a person's."""
        name = MaText.given(node)
        stem = default.rstrip("0123456789")
        return "" if default and name.startswith(stem) and name[len(stem) :].isdigit() else name

    def _constraint_named(self, constraint: Node, driven: Node, sources: Iterable[Mapping[str, Any]], params: Mapping[str, Any]) -> str:
        """What *constraint* is called (:meth:`_named`): Maya's own name for it too where it
        holds what an app may have to keep on its node by that name (weights keyed in time
        that no one share says, turns mixed angle by angle)."""
        weights = [source.get("weight") for source in sources]
        held = "blend_interp" in params or any(map(RigGraph.is_keyed, weights))
        if held and self.scene.type(constraint) == "pointConstraint" and all(map(RigGraph.is_keyed, weights)):
            held = not RigGraph.shares([KeyCurve.from_dict(weight["keys"]) for weight in weights])
        return self._named(constraint, "" if held else f"{self.scene.name(driven).rpartition('|')[2]}_{self.scene.type(constraint)}1")

    def _opaque(self, node: Node, targets: Iterable[Optional[Node]], served: Iterable[Node] = (), why: Any = "") -> None:
        """State that *node* moves *targets* some way the graph has no word for, the nodes
        that only serve it (*served*: a handle's pole) said with it, and *why* where that is known."""
        self._freeze(node, self._moved_ids(node, targets), served, why=str(why))

    def _freeze(self, node: Node, ids: Iterable[str], served: Iterable[Node] = (), unread: str = "", why: str = "") -> None:
        """As :meth:`_opaque`, what *node* moves by its *ids* in the graph, a number that moves
        its node nowhere by its plug, each such a record of its own. *unread*: what of *node* a
        fault left so, as the ``provenance`` words it (:meth:`_read_or_freeze`)."""
        ids, kind = list(dict.fromkeys(ids)), self.scene.type(node)
        if not ids:  # it moves nothing: no driver, and said to be none
            self._inert.setdefault(kind, []).append(self.scene.name(node))
            return
        origin = {"app": "maya", "node_type": kind, "node": self.scene.name(node)}
        plugs = [held for held in ids if "." in held]
        for target in (*([{"ids": [held for held in ids if held not in plugs]}] if len(plugs) < len(ids) else []), *plugs):
            said = {"origin": origin, **({"unread": self.faults.left[unread]} if unread else {}), **({"why": why} if why else {})}
            self._emit("opaque", "opaque", target, [], said, [unread or self._from(node), *map(self._from, served)])

    def _read_or_freeze(self, owner: str, read: Callable[[], Any], node: Node, moved: Callable[[], Iterable[str]]) -> Any:
        """What *read* gives, which reads *owner*, what the graph is read from; where a fault leaves
        it out (``Containment``), state that *node* moves what *moved* gives, by its ids in the graph."""
        return self.faults.step(owner, f"{owner} could not be read: what it moves is keyed", read, instead=lambda: self._freeze(node, moved(), unread=owner))

    def _moved_by(self, node: Node) -> List[str]:
        """What *node* moves, by its ids in the graph: of a constraint what it drives, of a
        handle its chain, of any other all it reaches."""
        kind = self.scene.type(node)
        ends = [self._driven_by(node)] if kind.endswith("Constraint") else self._ik_chain(node)[0] or [node] if kind == "ikHandle" else self._moves(node)
        return self._moved_ids(node, ends)

    def _moved_ids(self, node: Node, ends: Iterable[Optional[Node]]) -> List[str]:
        """The id in the graph of each of *ends*, nodes *node* moves, and of each number it reaches."""
        return [*(self._add(end) for end in ends if end is not None), *self._reached(node)[1]]

    def _moved_at(self, node: Node, attr: str) -> List[str]:
        """What a wire into *attr* of *node* moves, by its ids in the graph."""
        return [self._add(node)] if attr == self.STACKED else [plug for plug, *_unit in self._sets(node, attr)]

    # ------------------------------------------------------------------ wires
    def _dag(self, end: Optional[End]) -> Optional[End]:
        """*end* where it is a node of the scene's tree."""
        return end if end and self.scene.is_a(end[0], "dagNode") else None

    def _plugged(self, end: Optional[End]) -> Optional[End]:
        """*end* where it is a plug of the scene's tree a record can name: one a person or a
        record sets, where what a node works out itself is a measure (:meth:`_gives`); or one
        told as a number of the tree's (:meth:`_weighed`), but one read past (:meth:`_is_past`);
        or a number of a constraint of another app's (:meth:`_is_kept`), or one a record names of a node
        outside the tree (``MaEval.DIALS``), but how far along one runs that goes round again
        (:meth:`_laps`). A constraint's own number, or such a one, that another plug of the tree is
        wired straight into is that one, as its record says it (:meth:`_value`)."""
        if self._weighed(end) is not None:
            return None if self._is_past(*end) else end
        if end is not None and self._is_kept(*end):
            return end
        if end is not None and end[1] in MaEval.DIALS.get(self.scene.type(end[0]), ()) and not (end[1] == "uValue" and self._laps(end[0])):
            return self._names(*end) or end
        if self._dag(end) is None or self.scene.computed(*end):
            return None
        return any(self.scene.is_a(end[0], kind) for kind in MaEval.RECORDED) and self._names(*end) or end

    def _is_past(self, node: Node, attr: str) -> bool:
        """Whether *attr* of *node* is a number of a deformer that something drives: what reads it
        reads what does, for the other app has a driver read such a one a frame late, or never."""
        weighed = self._weighed((node, attr))
        fed = self.scene.source(node, attr) if weighed is not None and MaDeformNumbers.said(weighed[1]) else None
        return fed is not None and not self.scene.values.in_time(fed[0])

    def _told_by(self, source: End, into: End, factor: float = 1.0) -> float:
        """What the number told of the plug *source* is times to be the one told of *into*, where
        the conversions between them multiply by *factor*: a wire carries what Maya holds, an
        angle in radians, which both its ends tell in degrees."""
        gives, takes = (math.pi / 180.0 if self._angular(*end) else 1.0 for end in (source, into))
        by = factor * gives / takes
        return 1.0 if abs(by - 1.0) < 1e-9 else by

    def _names(self, node: Node, attr: str) -> Optional[End]:
        """The plug of the tree that holds the number *attr* of *node* does, wired in straight or
        past the conversion of its unit: the one a record names. ``None`` for any other."""
        fed = self.scene.values.driver(node, attr)
        return self._plugged(fed[:2]) if fed and self._told_by(fed[:2], (node, attr), fed[2]) == 1.0 else None

    def _is_dial(self, node: Node, attr: str) -> bool:
        """Whether *attr* of *node*, which is not of the tree, is a number a record names by its
        plug, so what sets it is a record of its own: one of ``MaEval.DIALS``, a weight of a constraint or
        a number of its offset, or how much of a constraint the node it drives takes (:meth:`_mixed`), the weight
        of the ``pairBlend`` that mixes the two. A plug of the tree wired straight in is the one named instead."""
        kind = self.scene.type(node)
        if kind == "pairBlend":
            dial = attr == "weight" and any(self.scene.type(there) in MaEval.MIXES for there, _plug in self.scene.ins(node).values())
        elif self.scene.is_a(node, "constraint"):
            dial = self._holds_off(node, attr) or (self.scene.declared(node, attr) or {}).get("own")
        else:
            dial = attr in MaEval.DIALS.get(kind, ())
        return dial and self._names(node, attr) is None

    def _value(self, node: Node, attr: str) -> Any:
        """A number, or ``{"plug": ...}`` where something drives it (:meth:`_names`). What a
        network drives names the plug itself, which the network's own record sets. A key on it
        is motion, no rig: its value."""
        fed = self.scene.values.driver(node, attr)
        if not fed or self.scene.values.in_time(fed[0]):
            return self.scene.get(node, attr)
        named = self._names(node, attr) or (node, attr)
        self._declare(*named)
        return {"plug": self._plug(*named)}

    def _moves(self, node: Node, but: Iterable[str] = ()) -> List[Node]:
        """Every node of the tree *node* reaches through other drivers, however many, *but*
        those of these paths: by what it works out, not by what reads a number it is told
        (``MaEval.DIALS``)."""
        return self._reached(node, but)[0]

    def _reached(self, node: Node, but: Iterable[str] = ()) -> Tuple[List[Node], List[str]]:
        """:meth:`_moves`, and the graph's plug of each number of one that is reached the
        same way and moves it nowhere (:meth:`_weighed`)."""
        out: Dict[str, Node] = {}
        numbers: Dict[str, None] = {}
        going, seen = [node], set(but)
        while going:
            one = going.pop()
            name = self.scene.path(one)
            if name in seen:
                continue
            seen.add(name)
            told = MaEval.DIALS.get(self.scene.type(one), ())
            for there, into in (end for attr, ends in self.scene.outs(one).items() if attr not in told for end in ends):
                if self._weighed((there, into)) is not None:
                    numbers.update(dict.fromkeys(plug for plug, *_unit in self._sets(there, into)))
                elif self.scene.is_a(there, "dagNode"):
                    there = self.scene.above(there) if self.scene.is_a(there, "shape") else there
                    out.setdefault(self.scene.path(there), there)
                elif self.scene.type(there) in self.THROUGH:
                    going.append(there)
        return list(out.values()), list(numbers)

    def _reaches(self, node: Node, attr: str) -> List[Tuple[End, float]]:
        """Every plug of the tree *attr* feeds through unit conversions alone, each with what
        its number is times there (:meth:`_told_by`), one under animation layers as the
        channel they play over (``MaTextScene.layered``); each number a record names
        on a node outside it (:meth:`_is_dial`); and each plug past the tree the reading was told of
        (``ends``), once: a compound's parts fed alike are one number."""
        out, going, past = [], [(node, attr, 1.0)], []
        while going:
            one, plug, factor = going.pop()
            for there, into in self.scene.outs(one).get(plug, ()):
                if self.scene.type(there) in self.CONVERSIONS:
                    going.append((there, into.replace("input", "output"), factor * self._converts(there)))
                    continue
                there, into = self.scene.layered(there, into) or (there, into)
                told = self._ends_told(there, into)
                if told in past or not (told or self.scene.is_a(there, "dagNode") or self._is_dial(there, into)):
                    continue
                past += [told] if told else []
                out.append(((there, into), self._told_by((node, attr), (there, into), factor)))
        return out

    #: The nodes Maya puts on a wire whose two ends count in different units.
    CONVERSIONS = ("unitConversion", "timeToUnitConversion", "unitToTimeConversion")

    def _converts(self, node: Node) -> float:
        """What the conversion *node* multiplies by, a time counted in the frames told."""
        kind, factor = self.scene.type(node), float(self.scene.get(node, "conversionFactor"))
        ticks = MaEval.TICKS / float(self.scene.clock()["fps"])
        return factor * ticks if kind == "timeToUnitConversion" else factor / ticks if kind == "unitToTimeConversion" else factor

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

    def _keyed(self, node: Node, attr: str) -> Optional[Dict[str, Any]]:
        """The keys a person set *attr* with (``RigGraph.is_keyed``); ``None`` where none do."""
        fed = self.scene.source(node, attr)
        held = self.scene.key_curve(fed[0]) if fed and self.scene.values.in_time(fed[0]) else None
        return {"keys": held.to_dict()} if held is not None and held.keys else None  # one left with no key says 0

    def _number(self, node: Node, attr: str) -> Any:
        """The number *attr* of *node*, whatever sets it: keys (:meth:`_keyed`), a plug, or
        itself (:meth:`_value`)."""
        return self._keyed(node, attr) or self._value(node, attr)

    def _shared(self, node: Node, attr: str, but: Collection[Node] = ()) -> Any:
        """The number *attr* of a constraint's own, held by *node*, as :meth:`_number` has it; but
        where something else reads it too, another number of that node or any of another, *but* the
        nodes its record is made of and what a constraint wires to its own target, its own plug,
        whatever sets it: what it holds is its node's to say (``RigGraph.held``), unless no other
        record reads it (``RigGraph.tell_lone``)."""
        ends = self.scene.outs(node).get(attr, ())
        keyed, beside = self._keyed(node, attr), [there for there, into in ends if there not in but and not (there == node and into.startswith(("target[", "tg[")))]
        if beside and self.scene.is_a(node, "constraint"):
            pair = self._whole_pair(self._driven_by(node)) or ()  # one record
            beside = [there for there in beside if there not in pair]
        if not beside or not keyed and self.scene.source(node, attr):
            return keyed or self._value(node, attr)
        self._hold(node, attr)
        self._numbers.append(self._plug(node, attr))
        return {"plug": self._numbers[-1]}

    def _hold(self, node: Node, attr: str) -> None:
        """State of the node *node* is in the graph what its number *attr* holds, by itself."""
        holder, channel = self._owners(node, attr)[0], RigGraph.split_plug(self._plug(node, attr))[1]
        entry = self._nodes[holder].setdefault("attrs", {}).setdefault(channel, {"type": "double", "keyable": True})
        entry.update(self._keyed(node, attr) or {}, value=float(self.scene.get(node, attr)))

    def _given_off(self, giver: Node) -> List[End]:
        """The plugs that take what *giver* gives of a place, a turn or a size: a constraint, or what
        a node rides (``MaEval.RIDDEN``), past what Maya adds to a place on a path (``MaEval.ridden``)."""
        scene, told, out = self.scene, MaEval.RIDDEN.get(self.scene.type(giver)), []
        gives = {name.format(axis.lower(), axis) for name in told for axis in "XYZ"} if told else None
        for attr, ends in scene.outs(giver).items():
            for there, into in ends if (attr.startswith("constraint") if gives is None else attr in gives) else ():
                past = any(scene.values.ridden(None, f"translate{axis}", (there, "output")) for axis in "XYZ")
                out += scene.outs(there).get("output", ()) if past else [(there, into)]
        return out

    def _mixes(self, giver: Node, driven: Optional[Node]) -> Dict[str, Tuple[Node, str]]:
        """``{channel of *driven*: (the pairBlend, its input that holds the node's own)}`` of each that
        mixes what *giver* (:meth:`_given_off`) gives there with what *driven* holds of its own; empty
        where that gives it alone, or layers play over the two (:meth:`_under_layers`).

        Raises:
            RigRefusal: What it gives is mixed some other way."""
        scene, mixes, under = self.scene, {}, self.scene.under_layers(driven) if driven is not None else ()
        for there, into in self._given_off(giver):
            plug, own = f"{into[2:3].lower()}{into[3:-1]}", f"{into[:-1]}1"
            if scene.type(there) != "pairBlend" or plug in under:
                continue
            ends = scene.outs(there).get(f"out{into[2:-1]}", ())
            if not ends:
                continue  # nothing takes it
            if driven is None or any(end != driven or attr != plug for end, attr in ends) or not into.endswith("2"):
                raise RigRefusal("another node, or another channel, takes it mixed")
            if not self._owns(scene.source(there, own)):
                raise RigRefusal("it is mixed with more than its node's own")
            mixes[plug] = there, own
        return mixes

    def _mix_said(self, mix: Node, giver: Node, driven: Node, mixes: Collection[Node]) -> Any:
        """How much of what *giver* gives the ``pairBlend`` *mix* takes: a number, the keys of the
        attribute Maya gives *driven* for it (``MaEval.MIXES``), or the plug that sets it, another
        attribute of *driven* too, which two channels may each have one of, or its own
        plug where more than the *mixes* of *giver* take it (:meth:`_shared`)."""
        scene, fed = self.scene, self.scene.source(mix, "weight")
        if fed and fed[0] == driven:
            driver = scene.source(*fed)
            if driver is None or scene.values.in_time(driver[0]):
                if fed[1] == MaEval.MIXES[scene.type(giver)]:
                    return self._shared(*fed, mixes)
        return self._keyed(mix, "weight") or self._value(mix, "weight")

    def _owns(self, end: Optional[End]) -> bool:
        """Whether *end*, what sets a plug, gives it its node's own (``MaEval.owns``)."""
        while end and self.scene.type(end[0]).startswith(MaLayers.BLEND):
            end = self.scene.source(end[0], f"inputA{end[1][len('output'):]}")
        return not end or MaEval.is_motion(self.scene.type(end[0]))

    def _mixed(self, constraint: Node, channels: Sequence[str], skip: Mapping[str, Sequence[str]] = MappingProxyType({}), driven: Optional[Node] = None) -> Dict[str, Any]:
        """How its node takes a constraint, or what *driven* rides, in part, over what it holds of its
        own (``RigGraph.MIXING``): of each axis of *channels*, but those *skip* leaves the node, as much as
        the ``pairBlend`` there takes (:meth:`_mixes`, :meth:`_mix_said`), none and all of it by its mode, else all.
        Those that turn by the angles themselves say so (``blend_interp``): Maya's own way, where another
        app slerps. One that animation layers play over is added to what those give, as much of
        each axis as they leave (``blend_adds``, where the node stands with nothing of either: a size,
        multiplied, nowhere).

        Raises:
            RigRefusal: It is mixed, or layered over, as no record says."""
        scene, driven = self.scene, driven or self._driven_by(constraint)
        mixes, layered = self._mixes(constraint, driven), self._under_layers(constraint, driven)
        if not mixes and not layered:
            return {}
        if mixes and layered:
            raise RigRefusal("layers play over some of it, and none over what is mixed with more")

        def much(plug: str) -> Any:
            """How much of the channel *plug* is taken."""
            if plug in layered:
                return self._share_said(layered[plug])
            if plug not in mixes:
                return 1.0
            mix = mixes[plug][0]
            mode = int(scene.get(mix, "rotateMode" if plug.startswith("rotate") else f"{plug}Mode"))
            return float(mode - 1) if mode else self._mix_said(mix, constraint, driven, [there for there, _own in mixes.values()])

        shares = {what: [None if axis in skip.get(what, ()) else much(f"{what}{axis.upper()}") for axis in "xyz"] for what in channels}
        said = RigGraph.taking(shares)
        turns = any(share not in (None, 1.0) for share in shares.get("rotate", ()))
        if layered:
            none = {} if "scale" in channels else self._hung(driven, *([(0.0, 0.0, 0.0)] * 2))
            return {**said, "blend_adds": none, **({"blend_interp": "euler"} if turns else {})}
        modes = {int(scene.get(mix, "rotateMode" if plug.startswith("rotate") else f"{plug}Mode")) for plug, (mix, _own) in mixes.items()}
        if modes == {2} and not any(scene.source(*end) for end in mixes.values()):
            return {}  # each side of it gives channels of its own: nothing is mixed
        euler = turns and not any(scene.get(mix, "rotInterpolation") for plug, (mix, _own) in mixes.items() if plug.startswith("rotate"))
        if turns and not euler and any(share not in (None, max(shares["rotate"], key=shares["rotate"].count)) for share in shares["rotate"]):
            raise RigRefusal("its turn is mixed as one, by more than one share")
        if turns and not euler and any(scene.get(mix, "rotateOrder") != scene.get(driven, "rotateOrder") for plug, (mix, _own) in mixes.items() if plug.startswith("rotate")):
            raise RigRefusal("its turn is mixed as one, in another order than it turns in")  # a pairBlend told none reads xyz
        return {**said, **({"blend_interp": "euler"} if euler else {})}

    @staticmethod
    def _share_said(left: Any) -> Any:
        """How much animation layers *left* of what is under them, as a record's ``blend``."""
        return {"keys": left.to_dict()} if isinstance(left, KeyCurve) else 1.0 if abs(left - 1.0) < 1e-9 else left

    def _under_layers(self, giver: Node, driven: Optional[Node]) -> Dict[str, Any]:
        """``{channel of *driven*: how much is left there of what *giver* (:meth:`_given_off`) gives}``
        where animation layers play over any of it.

        Raises:
            RigRefusal: They leave it as no one share or key curve says."""
        held = self.scene.under_layers(driven) if driven is not None else {}
        found = {plug: left for plug, (end, left) in held.items() if (self.scene.values.ridden(driven, plug, end) or end)[0] == giver}
        if not found and any(self.scene.type(there).startswith(MaLayers.BLEND) for there, _into in self._given_off(giver)):
            raise RigRefusal("layers play over it another way")
        return found

    def _given_to(self, node: Node, plug: str) -> Optional[End]:
        """The output that gives *plug* of *node*, past what that has of its own: animation layers
        (:meth:`_under_layers`), or keys a ``pairBlend`` mixes it with (:meth:`_mixes`)."""
        under, mixed = self.scene.under_layers(node).get(plug), self.scene.values.mixed(node, plug)
        return under[0] if under else self.scene.source(mixed[0], f"{mixed[1][:-1]}2") if mixed else self.scene.source(node, plug)

    def _skipped(self, constraint: Node, driven: Node, channels: Sequence[str]) -> Tuple[Dict[str, bool], Dict[str, List[str]]]:
        """``(wired, skip)`` of a *constraint*: whether anything takes what it gives of each of
        *channels*, and the axes of those *driven* takes but some of that it leaves it (the
        record's ``skip``).

        Raises:
            RigRefusal: It is mixed, or layered over, as no record says."""
        scene, mixes, layered = self.scene, self._mixes(constraint, driven), self._under_layers(constraint, driven)
        outs, wired, skip = scene.outs(constraint), {}, {}
        for name in channels:
            ends = {axis: [there for there, _into in outs.get(f"constraint{name.capitalize()}{axis}", ())] for axis in "XYZ"}
            off = [axis.lower() for axis, there in ends.items() if driven not in there and f"{name}{axis}" not in mixes and f"{name}{axis}" not in layered]
            wired[name] = any(ends.values())
            if 0 < len(off) < 3:
                skip[name] = off
        return wired, skip

    def _weight(self, constraint: Node, index: int) -> Any:
        """A target's weight (:meth:`_given`)."""
        return self._given(constraint, f"target[{index}].targetWeight")

    def _given(self, node: Node, attr: str) -> Any:
        """The number *attr* of *node* (:meth:`_shared`). A constraint wires what it holds of
        a target from an attribute of its own, which is what a person keys (``{"keys": ...}``,
        ``RigGraph.is_keyed``) and drives."""
        own = self.scene.source(node, attr)
        return self._shared(*own) if own and own[0] == node else self._shared(node, attr)

    def _read_blend(self, constraint: Node) -> None:
        scene, kind = self.scene, self.scene.type(constraint)
        driven, targets = self._driven_by(constraint), self._targets(constraint)
        if driven is None or not targets or self._works(constraint) != 1.0:
            self._opaque(constraint, [driven], why="its nodeState" if driven is not None and targets else "")
            return
        if kind in ("pointConstraint", "parentConstraint") and scene.is_a(driven, "ikHandle") and (self._goal_of(driven) or (None, None))[1] is constraint:
            return  # what holds a made handle at its goal: read with the handle (:meth:`_read_ik`)
        if kind == "orientConstraint" and scene.is_a(targets[0][1], "ikHandle") and self._goal_of(targets[0][1]) and (self._turned_end(targets[0][1]) or (None, None))[1] is constraint:
            return  # and what turns the end of its chain
        pair = self._whole_pair(driven) if kind in ("parentConstraint", "orientConstraint", "scaleConstraint") else None
        if pair is not None and constraint == pair[1]:
            return  # read with the constraint it goes with
        sources, offsets = [], False
        for index, target in targets:
            source: Dict[str, Any] = {"id": self._add(target), "role": "space", "weight": self._weight(constraint, index)}
            weight = scene.source(constraint, f"target[{index}].targetWeight")
            called = (scene.declared(*weight) or {}).get("label") if weight and weight[0] == constraint else ""
            if called:  # its weight's label is what takes it
                source["name"] = called
            sources.append(source)
        lets_go = self._lets_go(sources)
        # An output cut moves nothing; all of them cut may be wired again.
        try:
            self._hold_to(constraint, (*self.OFFSETS, *(() if lets_go else self.LEFT)))
            for source, (index, target) in zip(sources, targets):
                offset = self._offset(constraint, kind, index, driven, target)
                if offset:
                    source["offset"], offsets = offset, True
            wired, skip = self._skipped(constraint, driven, self.BLENDS[kind])
            mixed = self._mixed(constraint, self.BLENDS[kind], skip)
        except RigRefusal as refusal:
            self._opaque(constraint, [driven], why=refusal)
            return
        if offsets:  # beside one held apart, a space that is not says so: none, not unsaid
            for source in sources:
                source.setdefault("offset", {})
        channels = [name for name in self.BLENDS[kind] if wired[name]] or list(self.BLENDS[kind])
        params: Dict[str, Any] = {"compose": "matrix" if kind == "parentConstraint" else "independent", "maintain_offset": offsets, **mixed, **self._aside(constraint, driven)}
        if skip:
            params["skip"] = skip
        if mixed and lets_go:
            params["rest"] = self._rest(constraint, driven)
        if "rotate" in channels and len(sources) > 1 and scene.declared(constraint, "interpType"):  # how turns mix
            params["interp"] = RigGraph.BLEND_INTERPS[int(scene.get(constraint, "interpType"))]
            self._sided(constraint, targets, sources, params["interp"])
        named = self._constraint_named(constraint, driven, sources, params)
        whole = pair is not None and constraint == pair[0]
        target = {"id": self._add(driven), "channels": [*channels, "scale"] if whole else channels}
        self._emit("transform", "blend", target, sources, params, list(map(self._from, pair if whole else (constraint,))), named)
        self._turns += [(constraint, self._records[-1])] if "rotate" in channels else []

    #: The settings of a constraint: what moves its node by being set (measured, each number of each
    #: kind one by one), an axis left out, beside its weights and its node state. Those that hold
    #: its node off what it follows, those an aim goes by, and where it leaves its node once nothing holds that, by themselves.
    OFFSETS = ("offset", "targetOffsetTranslate", "targetOffsetRotate")
    AIMS_BY = ("aimVector", "upVector", "worldUpVector")
    LEFT = ("restTranslate", "restRotate", "restScale", "enableRestPosition")
    SETTINGS = (
        *OFFSETS, *AIMS_BY, *LEFT, "worldUpType", "interpType", "constraintOffsetPolarity", "useOldOffsetCalculation",
    )  # fmt: skip

    def _playing(self, constraint: Node) -> List[str]:
        """Each of :attr:`SETTINGS` of *constraint* that keys play or a wire sets."""
        named = (plug.rpartition(".")[2].rstrip("XYZ") for plug in self.scene.ins(constraint))
        return list(dict.fromkeys(name for name in named if name in self.SETTINGS))

    def _holds_off(self, node: Node, attr: str) -> bool:
        """Whether *attr* of *node* is a number of a constraint's offset, or of what an aim goes by, which its record says as it plays."""
        return self.scene.is_a(node, "constraint") and attr.rpartition(".")[2].rstrip("XYZ") in (*self.OFFSETS, *self.AIMS_BY)

    def _hold_to(self, constraint: Node, said: Collection[str] = ()) -> None:
        """The one rule for a setting that plays: the record of *constraint* says it as it plays, or it
        moves nothing there (*said*, both), or there is no such record. Never left to a check to find,
        which looks at a few frames and lets a little pass.

        Raises:
            RigRefusal: Another of them plays: which."""
        left = [name for name in self._playing(constraint) if name not in said]
        if left:
            raise RigRefusal(f"a key or a wire plays its {' and '.join(left)}")

    @staticmethod
    def _lets_go(sources: Iterable[Mapping[str, Any]]) -> bool:
        """Whether the weights of *sources* may all reach nothing."""
        return all(isinstance(source["weight"], dict) or source["weight"] <= 0.0 for source in sources)

    def _aside(self, constraint: Node, driven: Node) -> Dict[str, bool]:
        """``{"aside": ...}`` where *constraint* turns the joint *driven* less the size of the joint
        over it and *driven* takes that size, or the other way: Maya's orient and aim constraints go by
        the ``inverseScale`` wired to them, whatever *Segment Scale Compensate* says. Nothing where
        that size turns nothing: one alike on every axis, which nothing moves."""
        scene = self.scene
        if not scene.is_a(driven, "joint") or not scene.declared(constraint, "inverseScale"):
            return {}
        above, reads = scene.source(driven, "inverseScale"), scene.source(constraint, "inverseScale") is not None
        if above is None or reads == bool(scene.get(driven, "segmentScaleCompensate")):
            return {}
        size = [float(v) for v in scene.get(driven, "inverseScale")]
        moves = any(scene.source(above[0], f"scale{axis}") for axis in ("", *"XYZ"))
        return {"aside": reads} if moves or min(size) <= 0.0 or max(size) - min(size) > self.UNSAID else {}

    def _sided(self, constraint: Node, targets: Sequence[Tuple[int, Node]], sources: Sequence[Dict[str, Any]], way: str) -> None:
        """Where two of *targets* come to stand more than half a turn apart, as the angles spell
        them that *constraint* mixes the turns of: what that means for *way*. An *average* goes
        on by those angles, the long way around past the half turn, so each of *sources*
        says ``far``: whether it stands on another side than the first now. One that goes
        whichever way it last did (*no flip*, *cache*) hangs on how the scene is played, which is
        said to the person. A target a constraint turns has no angles that say its side, which
        is whichever it last was: near the first's."""
        if way not in ("average", "no_flip", "cache"):
            return
        spelled = [k for k, (_index, target) in enumerate(targets) if not self._turned_by_one(target)]
        if len(spelled) < 2 or spelled[0]:
            return
        now: List[bool] = []

        def apart() -> bool:
            first, *others = (self._side(constraint, targets[k][0]) for k in spelled)
            sides = [sum(a * b for a, b in zip(side, first)) < 0.0 for side in others]
            now[:] = now or sides
            if not any(sides):
                return False
            if way == "average":
                for k, far in zip(spelled, (False, *now)):
                    sources[k]["far"] = far
            else:
                self.notices.append(
                    f"{self.scene.name(constraint)} turns {self.scene.name(self._driven_by(constraint))} whichever way it last turned, so by how the scene is "
                    "played: past half a turn it is shown the shorter way."
                )
            return True

        self._look_on(constraint, apart)

    def _turned_by_one(self, node: Node) -> bool:
        """Whether a constraint sets how *node* turns."""
        fed = (self.scene.source(node, f"rotate{axis}") for axis in "XYZ")
        return any(end is not None and self.scene.is_a(end[0], "constraint") for end in fed)

    def _look_on(self, constraint: Node, ask: Callable[[], bool]) -> None:
        """Have *ask* called where the scene stands now, and then at each frame of its range to look at
        *constraint* in (``MaTextScene.stirs``), until it gives True: what its record says of how the
        file plays. Asked once all is read (:meth:`_tell_looks`)."""
        clock = self.scene.clock()
        frames = self.scene.stirs(constraint, *clock["frame_range"])
        self._asked.append((constraint, {clock["now"], *map(float, frames)}, ask))

    def _tell_looks(self) -> None:
        """Ask all that :meth:`_look_on` was given in one pass over the frames: to go to one works out
        again whatever moves on the way, for one constraint or for all."""
        now, told = self.scene.clock()["now"], set()
        try:
            for frame in sorted(set().union(*(frames for _whose, frames, _ask in self._asked)), key=lambda frame: (frame != now, frame)):
                asked = [k for k, (_whose, frames, _ask) in enumerate(self._asked) if k not in told and frame in frames]
                if asked:
                    self.scene.go(frame)
                for k in asked:
                    whose, _frames, ask = self._asked[k]
                    if self._read_or_freeze(self._from(whose), ask, whose, functools.partial(self._moved_by, whose)):
                        told.add(k)
        finally:
            self.scene.go(now)

    def _ask_half_turns(self) -> None:
        """Look on as it plays each that turns a node whose angles are read one by one, by angles it picks
        (``MaTextScene.picked``), so its record says which way a half turn of them is told
        (``half_turns``): one taken in part or added to, one read as a number, one whose angles say which side
        of a mix it is on (``far``), and what one of those is told by the angles of; and each ``decomposeMatrix`` whose angles are read, so each source says it."""
        turned: Dict[str, List[Tuple[Node, Dict[str, Any]]]] = {}
        for node, record in self._turns:
            turned.setdefault(record["target"]["id"], []).append((node, record))
        plugs = [plug for record in map(RigRecord.from_dict, self._records) for plug in (*(source.get("plug") for source in record.sources), *(plug for _path, plug in record.plug_paths()))]
        read = {node_id for node_id, channel in (RigGraph.split_plug(plug) for plug in plugs if isinstance(plug, str)) if channel.startswith("rotate")}
        read |= {source["id"] for record in self._records for source in record["sources"] if "far" in source}
        asked = [
            node_id for node_id, held in turned.items()
            if node_id in read or any(RigGraph.taken(record["params"], "rotate") != [1.0] * 3 or "blend_adds" in record["params"] for _node, record in held)
        ]  # fmt: skip
        for node_id in asked:  # and on, by what each is told by
            asked += [source["id"] for _node, record in turned[node_id] for source in record["sources"] if source.get("role") == "space" and source["id"] in turned and source["id"] not in asked]
        held = [(node, record["params"].setdefault("half_turns", {}), [record]) for node_id in asked for node, record in turned[node_id] if self.scene.values.picks_angles(node)]
        read: Dict[int, Dict[str, Dict[str, Any]]] = {}  # by the words its sources share, the records that read each of the others
        for record in self._records:
            for source in record["sources"]:
                if "half_turns" in source:
                    read.setdefault(id(source["half_turns"]), {})[record["id"]] = record
        held += [(node, said, [*read[id(said)].values()]) for node, said in self._spells.values() if id(said) in read]
        for (_node, said, records), told in zip(held, self.scene.picked([node for node, _said, _records in held], *self.scene.clock()["frame_range"])):
            ways, edges = self._half_turned(told)
            said.update(ways)
            for record in records:  # one of several angles stands at an edge where any of them does
                stands = self._edges.setdefault(record["id"], {})
                stands.update((frame, stands.get(frame, "") + edge) for frame, edge in edges.items())
        for record in self._records:
            for says in (record["params"], *record["sources"]):
                if says.get("half_turns") == {}:
                    del says["half_turns"]

    def _half_turned(self, picked: Mapping[float, Optional[Tuple[str, List[float]]]]) -> Tuple[Dict[str, int], Dict[float, str]]:
        """``(which way a turn spelled by the angles *picked* at each of those frames tells an outer
        half turn where it stands, the edges it stands at)``: the way by axis, where that is another
        than one unsaid has (``RigExpr.half_turn``): Maya goes by the last digit of its doubles, which no
        host that counts in singles holds. Of one told both ways as it plays, the way it is most
        often; each frame it is, or another turn two sets of angles spell alike far from none, is
        an edge (``""`` at any other), for a build to be held to there."""
        ways, edges = {}, {}
        near, first = self.scene.HALF, ""
        for frame, (order, angles) in ((frame, told) for frame, told in picked.items() if told is not None):
            told = {axis: 1 if angles["xyz".index(axis)] > 0.0 else -1 for axis in order[::2] if abs(abs(angles["xyz".index(axis)]) - math.pi) < near}
            ties = abs(sum(map(abs, angles)) - 1.5 * math.pi) < near
            edges[frame] = f"{sorted(told.items())}" if told else "either" if ties else ""
            first = order
            for axis, way in told.items():
                ways[axis] = ways.get(axis, 0) + way
        return {axis: 1 if way > 0 else -1 for axis, way in sorted(ways.items()) if way and (way > 0) != (RigExpr.half_turn(first) > 0)}, edges

    def _side(self, constraint: Node, index: int) -> List[float]:
        """The turn *constraint* holds its node at off its target *index*, on the side its angles
        spell."""
        return self.scene.values.side(constraint, f"target[{index}].")

    def _whole_pair(self, driven: Node) -> Optional[Tuple[Node, Node]]:
        """``(its parent constraint, its scale constraint)`` where the two copy the whole place
        of the same targets onto *driven*, or all of it but where it stands (an orient
        constraint for the first, or a parent one that gives no place), one weight for both:
        neither holds an offset or leaves an axis, the second is called as Maya calls it, and it
        takes its weights from the first, or both from one plug; a lone target has all of it. What *driven* holds of its own
        beneath the first may be kept (:meth:`_mix`), none of it taken. ``None`` otherwise, and
        where the turn of several is mixed another way than the shortest."""
        scene, whole = self.scene, []
        turns = scene.source(driven, "rotateX")
        placed = turns is not None and any(end is not None and end[0] == turns[0] for end in (scene.source(driven, f"translate{axis}") for axis in "XYZ"))
        if turns and scene.type(turns[0]) == "pairBlend":
            turns = scene.source(turns[0], "inRotateX2")
        first = "orientConstraint" if turns and scene.type(turns[0]) == "orientConstraint" else "parentConstraint"
        for kind, attrs in ((first, self.BLENDS[first]), ("scaleConstraint", ("scale",))):
            attrs = [attr for attr in attrs if placed or attr != "translate"]
            fed = [scene.source(driven, f"{attr}{axis}") for attr in attrs for axis in "XYZ"]
            if kind != "scaleConstraint" and all(fed) and scene.type(fed[0][0]) == "pairBlend" and all(end[0] == fed[0][0] for end in fed):
                mix = fed[0][0]
                if not self._takes_all(mix, driven):
                    return None
                fed = [scene.source(mix, f"in{attr.capitalize()}{axis}2") for attr in attrs for axis in "XYZ"]
            if not all(fed) or scene.type(fed[0][0]) != kind or any(end[0] != fed[0][0] for end in fed):
                return None
            whole.append(fed[0][0])
        place, size = whole
        targets = self._targets(place)
        if [scene.path(node) for _index, node in targets] != [scene.path(node) for _index, node in self._targets(size)] or not targets:
            return None
        if any(self._works(node) != 1.0 or self._playing(node) or self._offset(node, scene.type(node), index, driven, target) for node in whole for index, target in self._targets(node)):
            return None
        if scene.name(size).rpartition("|")[2] != f"{scene.name(driven).rpartition('|')[2]}_scaleConstraint1":
            return None
        if len(targets) > 1 and RigGraph.BLEND_INTERPS[int(scene.get(place, "interpType"))] != "shortest":
            return None

        def weighed(node: Node, index: int) -> End:
            own = scene.source(node, f"target[{index}].targetWeight")
            return own if own and own[0] == node else (node, f"target[{index}].targetWeight")

        for (first, _target), (second, _same) in zip(targets, self._targets(size)):
            one, other = weighed(place, first), weighed(size, second)
            fed = scene.source(*other)
            tied = fed is not None and fed in (one, scene.source(*one))
            alone = len(targets) == 1 and all(scene.source(*end) is None and float(scene.get(*end)) == 1.0 for end in (one, other))
            if not tied and not alone:
                return None
        return place, size

    def _takes_all(self, mix: Node, driven: Node) -> bool:
        """Whether the ``pairBlend`` *mix* gives *driven* the whole of its second side, and
        nothing says it otherwise in time: its weight, or the attribute of *driven* that sets it."""
        fed = self.scene.source(mix, "weight")
        end = fed if fed and fed[0] == driven else (mix, "weight")
        return (fed is None or end is fed) and self.scene.source(*end) is None and float(self.scene.get(*end)) == 1.0

    def _rest(self, constraint: Node, driven: Node) -> Dict[str, List[float]]:
        """Where *constraint* leaves *driven* once its weights all reach nothing (Maya's own
        rest of it), as :meth:`_hung` says it, and its own size there; the ``angles`` it says
        too, where no turn tells them."""
        place, turn, size = (self.scene.get(constraint, name) if self.scene.declared(constraint, name) else None for name in ("restTranslate", "restRotate", "restScale"))
        out = {**self._hung(driven, place, turn), **({} if size is None else {"scale": [float(v) for v in size]})}
        if turn is not None:
            order, angles = int(self.scene.get(driven, "rotateOrder")), [math.radians(float(v)) for v in turn]
            if max(abs(a - b) for a, b in zip(angles, MaMatrix.euler(MaMatrix.rotation(angles, order), order))) > 1e-6:
                out["angles"] = [float(v) for v in turn]
        return out

    def _hung(self, driven: Node, place: Optional[Sequence[float]], turn: Optional[Sequence[float]]) -> Dict[str, List[float]]:
        """Where *driven* stands with its ``translate`` at *place* and its ``rotate`` at *turn*, as
        an offset from the frame it hangs in: its pivot, which is what a constraint places, and
        its whole turn. Neither is said of one that is ``None``."""
        scene, out = self.scene, {}
        if place is not None:
            place = [place, *(scene.get(driven, name) for name in ("rotatePivot", "rotatePivotTranslate"))]
            out["translate"] = [sum(map(float, axis)) for axis in zip(*place)]
        if turn is not None:
            joint = scene.is_a(driven, "joint")
            turns = [([math.radians(float(v)) for v in held], order) for held, order in (
                (scene.get(driven, "rotateAxis"), 0),
                (turn, int(scene.get(driven, "rotateOrder"))),
                *(((scene.get(driven, "jointOrient"), 0),) if joint else ()),
            )]  # fmt: skip
            out["rotate"] = [math.degrees(v) for v in MaMatrix.euler(MaMatrix.product(*(MaMatrix.rotation(*held) for held in turns)))]
        return out

    def _offset(self, constraint: Node, kind: str, index: int, driven: Node, target: Node) -> Dict[str, Any]:
        """How *constraint* holds *driven* from the target *target* (its *index*), each stated
        by its whole axes: Maya's works in what turns a node's ``rotate``, so the
        ``rotateAxis`` of each stands between the two, with no offset of its own too, and
        its angles are in *driven*'s own rotate order."""
        out: Dict[str, Any] = {}
        for attr, name in (("targetOffsetTranslate", "translate"), ("targetOffsetRotate", "rotate")):
            if self.scene.declared(constraint, attr):
                out.update(self._held_off(constraint, f"target[{index}].{attr}", name))
        none = {"pointConstraint": 0.0, "orientConstraint": 0.0, "scaleConstraint": 1.0}.get(kind)
        if none is not None and self.scene.declared(constraint, "offset"):
            out.update(self._held_off(constraint, "offset", self.BLENDS[kind][0], none))
        if "rotate" in self.BLENDS[kind]:
            here, there = (self.scene.turn(node, "rotateAxis") for node in (driven, target))
            order = int(self.scene.get(constraint, "constraintRotateOrder"))
            if any(RigOp.moving(value) for held in out.values() for value in held):
                return {**out, **self._beside(order if "rotate" in out else 0, here, MaMatrix.inverse(there))}
            if here != there or "rotate" in out and (order or here != list(MaMatrix.IDENTITY)):
                held = MaMatrix.rotation([math.radians(v) for v in out.get("rotate", (0.0, 0.0, 0.0))], order)
                out["rotate"] = [math.degrees(v) for v in MaMatrix.euler(MaMatrix.product(here, held, MaMatrix.inverse(there)))]
                if all(abs(v) <= self.UNSAID for v in out["rotate"]):
                    del out["rotate"]  # what it holds is what one node's axes are turned from the other's
            if "translate" in out:
                out["translate"] = list(MaMatrix.vector(out["translate"], MaMatrix.inverse(there)))
        return out

    @staticmethod
    def _beside(order: int, past: Sequence[float], axes: Sequence[float] = MaMatrix.IDENTITY) -> Dict[str, Any]:
        """What an ``offset`` that plays says beside its numbers: the *order* its turn is told in, the
        still turn *past* that, and that of the *axes* it plays along; what is none unsaid."""
        turns = {"axes": axes, "past": past}
        said = {word: [math.degrees(v) for v in MaMatrix.euler(turn)] for word, turn in turns.items() if list(turn) != list(MaMatrix.IDENTITY)}
        return {**({"order": MaMatrix.ORDERS[order]} if order else {}), **said}

    def _held_off(self, constraint: Node, attr: str, name: str, none: float = 0.0) -> Dict[str, List[Any]]:
        """``{name: the three numbers *attr* of *constraint* holds}``, each a number, the keys or the plug
        that plays it (:meth:`_shared`); nothing where each is *none*."""
        held = self._three(constraint, attr)
        return {name: held} if any(isinstance(v, dict) or abs(v - none) > self.UNSAID for v in held) else {}

    def _three(self, constraint: Node, attr: str) -> List[Any]:
        """The three numbers *attr* of *constraint* holds, each a number, the keys or the plug that plays
        it. One an ``offset`` holds for several targets is each one's, so where it is keyed, by its own plug."""
        held, several = [float(v) for v in self.scene.get(constraint, attr)], attr == "offset" and len(self._targets(constraint)) > 1
        for at, plug in enumerate(f"{attr}{axis}" for axis in "XYZ"):
            if self.scene.source(constraint, plug) is None:
                continue
            held[at] = self._shared(constraint, plug)
            if several and RigOp.is_keyed(held[at]):
                self._hold(constraint, plug)
                held[at] = {"plug": self._plug(constraint, plug)}
        return held

    def _read_surface(self, constraint: Node) -> None:
        """A node laid on one mesh, NURBS surface or curve, where that comes nearest, its own channels
        kept beneath. On the heaviest of several it is opaque: Maya's alone."""
        scene, driven = self.scene, self._driven_by(constraint)
        ends = [(index, scene.source(constraint, f"target[{index}].targetGeometry")) for index in scene.indices(constraint, "target")]
        on, laid = self._works(constraint), scene.outs(constraint).get("constraintGeometry")
        role = self._lies_on(ends[0][1][0]) if len(ends) == 1 and ends[0][1] else ""
        if driven is None or not laid or on is None or not role:
            self._opaque(constraint, [driven])
            return
        ((index, (shape, _plug)),) = ends
        # A weight lets go of nothing (``MaEval.surface_of``): one that stays 0 never held any.
        weight = 0.0 if self._weight(constraint, index) == 0.0 else on
        sources = [{"id": self._add(scene.above(shape)), "role": role, "weight": weight}]
        free = [scene.source(driven, f"translate{axis}") is None for axis in "XYZ"]
        # What no channel sets Maya counts from where it last stood: it wanders, which no key is to stop.
        params: Dict[str, Any] = {"walks": True} if any(free) and (scene.plays(constraint) or not all(free)) else {}
        if turns := scene.by_axis(driven):
            params["by_axis"] = turns
        named = self._constraint_named(constraint, driven, (), params)  # its one weight is its own switch, kept by no name
        self._emit("transform", "surface", {"id": self._add(driven), "channels": ["translate"]}, sources, params, [self._from(constraint)], named)
        if role == "surface" and not scene.filled(shape):
            self.notices.append(
                f"{scene.name(driven)} is laid on {scene.name(scene.above(shape))}, which has a face of more than four corners that is not flat: "
                "Maya fills such a face its own way, so it stands near where Maya has it, not on the same place."
            )

    def _read_rivet(self, node: Node) -> None:
        """What rides a mesh at a place of its map, or several at the mean of theirs (``MaRivet``),
        by a ``follicle`` or a ``pointOnPolyConstraint``: the place is the scene's, and the turn,
        past what the node is turned by itself, the mesh's there. Opaque where that is not all
        that places it."""
        scene, follicle = self.scene, self.scene.type(node) == "follicle"
        moved = [self._driven_by(node)]
        if follicle:  # what else one gives is its hair's
            placed = [there for attr, ends in scene.outs(node).items() if attr.startswith(("outTranslate", "outRotate")) for there, _attr in ends]
            whole = {scene.path(there): there for there in placed}
            moved = list(whole.values()) if len(whole) == 1 and scene.is_a(placed[0], "transform") else self._moves(node) if placed else []
        try:
            if len(moved) != 1:
                raise RigRefusal("it moves no one node")
            (driven,) = moved
            channels, offset = self._ridden(node, driven, "out" if follicle else "constraint")
            mixed = self._ridden_so(node, driven, channels)
        except RigRefusal:
            self._opaque(node, moved)
            return
        rides = scene.ridden(node)
        stands, mesh = scene.source(node, "inputWorldMatrix") if follicle else None, rides[0]["mesh"]  # where the mesh is
        by = stands[0] if stands and scene.type(stands[0]) == "multMatrix" else None  # as what its node hangs in has it
        if stands and by is None and stands[0] != mesh or by and not (self._put_under(by, "matrixIn[1]", driven) and scene.source(by, "matrixIn[0]") == (mesh, "worldMatrix")):
            self._opaque(node, moved)
            return
        sources, usual = [], {"weight": 1.0, "map": "", "locked": False, **RigGraph.RIVET_MESH}
        for at, on in zip(["parameter"] if follicle else [f"target[{index}].target" for index in scene.indices(node, "target")], rides):
            place = {way: self._given(node, f"{at}{way.upper()}") for way in "uv"}
            said = {**on, "weight": 1.0 if follicle else self._given(node, f"{at}Weight")}
            sources.append({"id": self._add(scene.above(on["mesh"])), "role": "surface", **place, **{word: said[word] for word, value in usual.items() if said[word] != value}})
        own = follicle and by is None and self._takes_of(driven) is not None  # it gives the node's channels, and knows nothing of what that hangs in
        rest = {} if follicle else {what: numbers for what, numbers in self._rest(node, driven).items() if (what if what != "angles" else "rotate") in channels and any(numbers)}
        params: Dict[str, Any] = {"kind": "follicle" if follicle else "constraint", **mixed}
        params.update({word: value for word, value in (("flip", follicle and bool(scene.get(node, "flipDirection"))), ("own", own), ("offset", offset), ("rest", rest)) if value})
        named, own = self._named(node, "" if follicle else f"{scene.name(driven).rpartition('|')[2]}_{scene.type(node)}1"), f"{scene.name(driven).rpartition('|')[2]}Shape"
        if named == own:  # as the builder calls a node's own shape
            named = ""
        self._emit("transform", "rivet", {"id": self._add(driven), "channels": channels}, sources, params, [self._from(node), *([self._from(by)] if by else [])], named)
        self._turns += [(node, self._records[-1])] if "rotate" in channels else []

    def _ridden(self, node: Node, driven: Node, gives: str) -> Tuple[List[str], Dict[str, List[float]]]:
        """``(the channels, the offset)`` by which *node*, whose plugs begin with *gives*, has
        *driven* ride its mesh: ``translate`` counted in what it hangs in, ``rotate`` the
        turn from the mesh's frame there to the node's.

        Raises:
            RigRefusal: Something else has a part in where it stands."""
        scene, follicle = self.scene, gives == "out"
        given = {(what, axis): self._given_to(driven, f"{what}{axis}") for what in ("translate", "rotate") for axis in "XYZ"}
        rides = {what: any(end and end[0] == node for (of, _axis), end in given.items() if of == what) for what in ("translate", "rotate")}
        if not rides["translate"] or any(end and end[0] == node and end[1] != f"{gives}{what.capitalize()}{axis}" for (what, axis), end in given.items()) or not scene.ridden(node):
            raise RigRefusal("it gives it no place, or by other channels")
        if scene.strays(node):
            raise RigRefusal("it comes to stand where only Maya knows")
        offset: Dict[str, List[float]] = {}
        if self._works(node) != 1.0:
            raise RigRefusal("it lets go of it")
        if follicle and scene.leaves(node):
            raise RigRefusal("off its map it stands where no other app has its mesh")
        if follicle:  # it gives the node's channels: its pivot, which is its place, stands off by what it holds
            slid = [sum(axis) for axis in zip(*(map(float, scene.get(driven, name)) for name in ("rotatePivot", "rotatePivotTranslate")))]
        else:
            if any(scene.source(node, f"{name}{axis}") for name in ("offsetTranslate", "offsetRotate") for axis in ("", *"XYZ")):
                raise RigRefusal("its offset is driven")
            slid = [float(v) for v in scene.get(node, "offsetTranslate")]
        if any(slid):
            offset["translate"] = slid
        if not rides["rotate"]:
            return ["translate"], offset
        order = int(scene.get(driven, "rotateOrder") or 0)
        if follicle and order or scene.is_a(driven, "joint") and any(scene.get(driven, "jointOrient")):
            raise RigRefusal("its own channels turn it on")
        turn = scene.turn(driven, "rotateAxis")
        if not follicle:
            turn = MaMatrix.mul(turn, scene.turn(node, "offsetRotate", order))
        angles = [round(math.degrees(v), 9) + 0.0 for v in MaMatrix.euler(turn)]
        if any(angles):
            offset["rotate"] = angles
        return ["translate", "rotate"], offset

    def _ridden_so(self, node: Node, driven: Node, channels: Sequence[str]) -> Dict[str, Any]:
        """How *driven* takes the *channels* it rides *node* by, over what it holds of its own
        (:meth:`_mixed`), or not at all: an axis it takes none of is left it (``skip``), whatever sets that.

        Raises:
            RigRefusal: It takes none of a whole channel, or mixes one with more than its own."""
        skip: Dict[str, List[str]] = {}
        for what, axis in ((what, axis) for what in channels for axis in "XYZ"):
            end = self._given_to(driven, f"{what}{axis}")
            if end and (self.scene.values.ridden(driven, f"{what}{axis}", end) or end)[0] == node:
                continue
            skip.setdefault(what, []).append(axis.lower())
        if any(len(axes) == 3 for axes in skip.values()):
            raise RigRefusal("it gives it none of a channel it rides by")
        return {**self._mixed(node, channels, skip, driven), **({"skip": skip} if skip else {})}

    def _takes_of(self, node: Node) -> Optional[Node]:
        """What *node* hangs in, whose place it takes, wherever that stands; ``None`` for the world."""
        return self.scene.above(node) if self.scene.get(node, "inheritsTransform") else None

    def _works(self, constraint: Node) -> Any:
        """Whether *constraint* works, as its node state lets it (``MaEval.lets``): 1 or 0, or
        keys of the two (``RigGraph.switches``); ``None`` where anything else sets it."""
        states, kind = self._number(constraint, "nodeState"), self.scene.type(constraint)
        if RigGraph.is_plug(states):
            return None
        if not RigGraph.is_keyed(states):
            return float(MaEval.works_in(kind, states))
        curve = KeyCurve.from_dict(states["keys"])
        for key in curve.keys:
            key.value = float(MaEval.works_in(kind, key.value))
        said = {"keys": curve.to_dict()}
        return said if RigGraph.switches(said) else None

    def _standing(self, constraint: Node) -> Tuple[Optional[str], List[Node]]:
        """``(the id of what the up of the aim *constraint* reads for its place, the nodes between)``:
        a node by the point it is held by, which one with a pivot is not at its own matrix but at
        that times its move (``MaRigBuilder._stands_at``), or as :meth:`_carried` tells any other."""
        scene, fed = self.scene, self.scene.source(constraint, "worldUpMatrix")
        by = fed[0] if fed else None
        if by and scene.type(by) == "multMatrix" and set(scene.ins(by)) == {"matrixIn[1]"} and scene.indices(by, "matrixIn") == [0, 1]:
            placed, moved = scene.source(by, "matrixIn[1]"), [float(v) for v in scene.get(by, "matrixIn[0]")]
            if placed[1].startswith("worldMatrix") and self._dag(placed) and moved[:12] == MaMatrix.IDENTITY[:12]:
                held = self._add(placed[0])
                if math.dist(moved[12:15], self._nodes[held]["rest"].get("origin") or (0.0, 0.0, 0.0)) <= 1e-6 * max(1.0, *map(abs, moved)):
                    return held, [by]
        return self._carried(constraint, "worldUpMatrix", (0.0, 0.0, 0.0)), []

    def _read_aim(self, constraint: Node) -> None:
        if MaReach.read(self, constraint):
            return
        scene = self.scene
        driven, targets, why = self._driven_by(constraint), self._aimed_by(constraint), None
        weights = {index: self._weight(constraint, index) for index, *_target in targets}
        lets_go = self._lets_go({"weight": weight} for weight in weights.values())
        try:
            mode = scene.get(constraint, "worldUpType")
            gone = mode == 2 and scene.source(constraint, "worldUpMatrix") is None  # its up object: what is left is a still way
            self._hold_to(constraint, ("offset", *self.AIMS_BY[: 2 if gone else 3], *(() if lets_go else self.LEFT)))
            skip = self._skipped(constraint, driven, ["rotate"])[1] if driven is not None else {}
            mixed = self._mixed(constraint, ["rotate"], skip)
            offset = self._turned_past(constraint, driven, self._aims_so(constraint, mode)) if driven is not None else {}
        except RigRefusal as refusal:
            why = refusal
        mode, above, between = scene.get(constraint, "worldUpType"), None, []  # 0 the scene's, 1 an object, 2 its turn, 3 a vector, 4 none
        by = scene.source(constraint, "worldUpMatrix") if mode in (1, 2) else None
        if by is not None:
            above, between = (self._add(by[0]), []) if mode == 2 and self._dag(by) else self._standing(constraint)
        still = self._still_up(constraint, mode, by)
        if driven is None or not targets or why or (by is not None and above is None) or self._works(constraint) != 1.0:
            self._opaque(constraint, [driven], why=why or "")
            return
        sources = [{"id": self._add(target), "role": role, "weight": weights[index], **words} for index, target, role, words in targets]
        # The file holds each axis with the node's ``rotateAxis`` still to come: stated in its own,
        # but where one of them or its offset plays: that then says that turn itself (``past``).
        own = MaMatrix.inverse(scene.turn(driven, "rotateAxis"))
        told = lambda attr: [round(v, 9) + 0.0 for v in MaMatrix.vector(scene.get(constraint, attr), own)]  # noqa: E731
        if self._aims_so(constraint, mode) or any(map(RigOp.moving, offset.get("rotate", ()))):
            told = functools.partial(self._three, constraint)
        axes = (("aim_axis", "aimVector"), ("up_axis", "upVector"))[: 1 if mode == 4 else 2]  # with no reference Maya uses no up axis
        params: Dict[str, Any] = {name: told(attr) for name, attr in axes}
        params.update(mixed, **({"skip": skip} if skip else {}), **self._aside(constraint, driven))
        if mixed and lets_go:
            params["rest"] = self._rest(constraint, driven)
        if offset:
            params["offset"] = offset
        up = self._three(constraint, "worldUpVector") if mode in (2, 3) else []
        if scene.type(constraint) == MaEval.AIMS["target"] and not scene.declared(constraint, MaEval.ALIGNED):
            self._aims[self._from(constraint)] = constraint
        if above is not None:
            sources.append({"id": above, "role": "up"})
            params["up_ref"] = {"kind": "object", "role": "up"} if mode == 1 else {"kind": "object_axis", "role": "up", "axis": up}
        elif still:
            params["up_ref"] = still
        elif mode in (0, 3):
            params["up_ref"] = {"kind": "axis", "vector": up if mode else self._up()}
            if scene.declared(constraint, MaEval.ALIGNED):
                params["up_ref"]["along"] = [float(v) for v in scene.get(constraint, MaEval.ALIGNED)]
        named, served = self._constraint_named(constraint, driven, sources, params), list(map(self._from, between))
        self._fits.update(served)
        self._emit("transform", "aim", {"id": self._add(driven), "channels": ["rotate"]}, sources, params, [self._from(constraint), *served], named)
        self._turns.append((constraint, self._records[-1]))

    def _aims_so(self, constraint: Node, mode: int) -> bool:
        """Whether an axis the aim *constraint* turns its node by plays; *mode*, how it finds its up."""
        return bool(set(self.AIMS_BY[: 1 if mode == 4 else 2]).intersection(self._playing(constraint)))

    def _turned_past(self, constraint: Node, driven: Node, played: bool) -> Dict[str, Any]:
        """The ``offset`` of the aim *constraint* of *driven*: how far past its aim that is turned, in
        *driven*'s own axes, as its ``rotateAxis`` leaves them; in those before that where it plays, or
        an axis of the aim does (*played*)."""
        scene = self.scene
        said = self._held_off(constraint, "offset", "rotate") if scene.declared(constraint, "offset") else {}
        order, axes = int(scene.get(constraint, "constraintRotateOrder")), scene.turn(driven, "rotateAxis")
        if played or any(map(RigOp.moving, said.get("rotate", ()))):
            return {**said, **self._beside(order if said else 0, axes)}
        held = [math.radians(v) for v in said.get("rotate", ())]
        if all(abs(v) <= 1e-8 for v in held):
            return {}
        return {"rotate": [math.degrees(v) for v in MaMatrix.euler(MaMatrix.product(axes, MaMatrix.rotation(held, order), MaMatrix.inverse(axes)))]}

    def _aimed_by(self, constraint: Node) -> List[Tuple[int, Node, str, Dict[str, Any]]]:
        """``(its place in the list, the node, its role, what else is said of it)`` of each thing the
        *constraint* points its node by (``MaEval.AIMS``); of a mesh how it has its normals, but as one
        usually does (``RigGraph.RIVET_MESH``). None where one is a shape only Maya has, or told in no
        world; or a curve of several that is counted by another step than one a span: how much each
        counts for goes by how fast it runs."""
        role = next(role for role, kind in MaEval.AIMS.items() if kind == self.scene.type(constraint))
        if role == "target":
            return [(index, target, role, {}) for index, target in self._targets(constraint)]
        out, indices = [], self.scene.indices(constraint, "target")
        for index in indices:
            shape, plug = self.scene.source(constraint, f"target[{index}].targetGeometry") or (None, "")
            if shape is None or not plug.startswith("world"):
                return []
            faces = self.scene.faces(shape, whole=True) if self.scene.type(shape) in ("mesh", "nurbsSurface") else None
            if role == "surface" and faces is None:
                return []
            if role == "curve":
                breaks = self.scene.curve(shape).get("breaks") if self._lies_on(shape) == role else None
                if not breaks or len(indices) > 1 and any(abs(after - before - 1.0) > 1e-6 for before, after in zip(breaks, breaks[1:])):
                    return []
            usual = {**RigGraph.RIVET_MESH, "locked": False}
            out.append((index, self.scene.above(shape), role, {word: said for word, said in (faces or {}).items() if said != usual[word]}))
        return out

    def _lies_on(self, shape: Node) -> str:
        """The role of *shape* in what goes by where it comes nearest: ``surface`` for a mesh, or a NURBS
        surface that is told of (:meth:`MaTextScene.sought`), ``curve`` for a curve whose points are known;
        ``""`` for one Maya alone works out."""
        if self.scene.type(shape) == "mesh" or self.scene.type(shape) == "nurbsSurface" and self.scene.sought(shape):
            return "surface"
        known = self.GEOMETRY.get(self.scene.type(shape)) == "curve" and not self.scene.get(shape, "intermediateObject") and self.scene.curve(shape)
        return "curve" if known else ""

    def _still_up(self, node: Node, mode: int, by: Optional[End]) -> Optional[Dict[str, Any]]:
        """The ``up_ref`` of *node* where it goes by an up object (*mode* 1), or its turn (2), and
        none is there (*by*): Maya plays on by the matrix the one deleted left, a still place
        or a still direction. ``None`` where there is one, or it goes by none."""
        if by is not None or mode not in (1, 2):
            return None
        if mode == 1:
            left = self.scene.get(node, "worldUpMatrix") or MaMatrix.IDENTITY
            return {"kind": "point", "at": [round(float(v), 9) + 0.0 for v in left[12:15]]}
        return {"kind": "axis", "vector": self._left_way(node, "worldUpVector", "worldUpMatrix")}

    def _left_way(self, node: Node, vector: str, matrix: str) -> List[float]:
        """The world direction the number *vector* of *node* is, by the turn its *matrix* holds
        with nothing wired to it."""
        left = self.scene.get(node, matrix) or MaMatrix.IDENTITY
        return [round(v, 9) + 0.0 for v in MaMatrix.vector([float(v) for v in self.scene.get(node, vector)], left)]

    def _up(self) -> List[float]:
        return [0.0, 0.0, 1.0] if self.scene.clock()["up_axis"] == "z" else [0.0, 1.0, 0.0]

    # ------------------------------------------------------------------ IK
    def _ik_chain(self, handle: Node) -> Tuple[List[Node], List[float]]:
        """The joints *handle* turns, first to last, and where the chain ends in the last
        one where no joint stands there (its ``tip``); no joints where the handle has none."""
        scene = self.scene
        start, effector = (scene.source(handle, name) for name in ("startJoint", "endEffector"))
        end = scene.source(effector[0], "translateX") if effector else None
        tip: List[float] = []
        if effector and not end:  # no joint places it: it stands in the joint it hangs under
            above = scene.above(effector[0])
            if above is not None and scene.is_a(above, "joint"):
                end, tip = (above, ""), [float(v) for v in scene.get(effector[0], "translate")]
        if not start or not end:
            return [], tip
        chain, above = [end[0]], scene.above(end[0])
        while chain[0] != start[0] and above is not None:
            if scene.is_a(above, "joint"):  # a group between them it turns none of
                chain.insert(0, above)
            above = scene.above(above)
        return chain, tip

    def _turned_end(self, handle: Node) -> Optional[Tuple[Node, Node, List[float]]]:
        """``(what holds *handle* off its goal, what turns the joint its chain ends at, where that
        joint ends in its own axes)`` of another app's IK whose goal turns that joint too, as
        ``MaRigBuilder._led`` makes one; ``None`` of any other."""
        scene = self.scene
        effector, held = scene.source(handle, "endEffector"), scene.below(handle, "parentConstraint")
        end = scene.source(effector[0], "translateX") if effector else None
        targets = self._targets(held[0]) if end and len(held) == 1 and scene.values.constraints_of(handle) else []
        turns = [made for made in scene.below(end[0], "orientConstraint") if [to for _index, to in self._targets(made)] == [handle]] if len(targets) == 1 else []
        if len(turns) != 1:
            return None
        ((index, goal),) = targets
        off = [-float(v) for v in scene.get(held[0], f"target[{index}].targetOffsetTranslate")]
        return held[0], turns[0], list(MaMatrix.vector(MaMatrix.vector(off, scene.world(goal)), MaMatrix.inverse(scene.world(end[0]))))

    def _over(self, nodes: Iterable[Node]) -> Optional[Node]:
        """The lowest node that holds every one of *nodes*, ``None`` where the world alone
        does: where :class:`MaRigBuilder` hangs a part it makes for what ties them."""
        ways = []
        for node in nodes:
            way, above = [], self.scene.above(node)
            while above is not None:
                way.insert(0, above)
                above = self.scene.above(above)
            ways.append(way)
        shared = None
        for level in zip(*ways):
            if any(node is not level[0] for node in level):
                break
            shared = level[0]
        return shared

    def _goal_of(self, handle: Node) -> Optional[Tuple[Node, Node]]:
        """``(the goal, the constraint that holds it there)`` of a *handle* that says nothing
        its goal does not, else ``None``.

        Maya needs a handle node where the other app's IK reaches for an object itself, and
        :class:`MaRigBuilder` makes it in one form: under the lowest node that holds all the
        IK ties, held at its one goal by a point constraint of Maya's own name, whole and
        with no offset, with nothing else driving it, reading it or hanging under it. A
        handle in that form is read as its goal, since writing it again gives the same
        nodes; one that says anything more stays the node it is. So does a single chain's by
        any turn but the one its chain rests at the end of (:meth:`_rests`), from which that
        chain turns: it hangs under what the chain does."""
        scene = self.scene
        key = scene.path(handle)
        if key not in self._goals:
            self._goals[key] = self._folded(handle)
        return self._goals[key]

    def _folded(self, handle: Node) -> Optional[Tuple[Node, Node]]:
        scene = self.scene
        poles = scene.below(handle, "poleVectorConstraint")
        held = [kid for kid in scene.below(handle) if not any(kid is pole for pole in poles)]
        leaf, end = scene.name(handle).rpartition("|")[2], self._turned_end(handle)
        kind = "parentConstraint" if end else "pointConstraint"
        if len(held) != 1 or scene.type(held[0]) != kind or scene.name(held[0]).rpartition("|")[2] != f"{leaf}_{kind}1":
            return None
        (constraint,) = held
        targets = self._targets(constraint)
        if len(targets) != 1 or self._playing(constraint) or self._works(constraint) != 1.0 or self._weight(constraint, targets[0][0]) != 1.0 or not end and self._offset(constraint, kind, *targets[0][:1], handle, targets[0][1]):
            return None
        goal, own = targets[0][1], [constraint, *poles, *(end[1:2] if end else ())]
        placed = {f"{what}{axis}" for what in ("translate", *(("rotate",) if end else ())) for axis in "XYZ"}
        ins = scene.ins(handle)
        for attr, (node, _plug) in ins.items():
            mine = attr in ("startJoint", "endEffector", "ikSolver", MaEval.KEPT_ON, *self.DIALS) or (
                node is constraint if attr in placed else attr.startswith("poleVector") and any(node is pole for pole in poles)
            )
            if not mine:
                return None
        if not placed <= set(ins) or any(not any(there is node for node in own) for ends in scene.outs(handle).values() for there, _into in ends):
            return None
        chain, tip = self._ik_chain(handle)
        solver = scene.source(handle, "ikSolver")
        if chain and solver and scene.type(solver[0]) == "ikSCsolver":
            return (goal, constraint) if scene.above(handle) is scene.above(chain[0]) and self._rests(handle, chain if tip else chain[:-1]) else None
        ties = [*chain, goal, *(target for pole in poles for _index, target in self._targets(pole))]
        if not chain or scene.above(handle) is not self._over(ties):
            return None
        return goal, constraint

    #: How far two turns may part and be one, on an axis one long: what a file rounds its angles by.
    RESTS = 1e-6

    def _rests(self, handle: Node, joints: Sequence[Node]) -> bool:
        """Whether *handle* is turned as the last of *joints* is, in what the first hangs in, with
        each at the angle it prefers."""
        held = MaMatrix.product(self.scene.turn(handle, "rotateAxis"), self.scene.turn(handle, "rotate", int(self.scene.get(handle, "rotateOrder"))))
        return max(abs(a - b) for a, b in zip(held, self._leans(joints)[-1])) < self.RESTS

    def _leans(self, joints: Sequence[Node]) -> List[Matrix]:
        """How each of *joints* is turned in what the first hangs in, with each at the angle it
        prefers, where a solve starts from."""
        out = [MaMatrix.IDENTITY]
        for at, joint in enumerate(joints):
            order, held = int(self.scene.get(joint, "rotateOrder")), MaMatrix.parts(self.scene.values.past_groups(joint))[2] if at else MaMatrix.IDENTITY
            out.append(MaMatrix.product(self.scene.turn(joint, "rotateAxis"), self.scene.turn(joint, "preferredAngle", order), self.scene.turn(joint, "jointOrient"), held, out[-1]))
        return out[1:]

    def _bends(self, chain: Sequence[Node], tip: Sequence[float]) -> bool:
        """Whether the *chain* of a single chain handle (:meth:`_ik_chain`) is turned by nothing but
        that handle: a joint alone, or several that do not rest in one line, which fold about
        the hinge they rest by and not toward a pole."""
        turned = chain if tip else chain[:-1]
        return len(turned) == 1 or MaIk.hinge([MaMatrix.vector(run, lean) for run, lean in zip(self._runs(chain, tip), self._leans(turned))]) is not None

    def _runs(self, chain: Sequence[Node], tip: Sequence[float]) -> List[List[float]]:
        """Where the next joint of *chain* stands, or it ends (*tip*), from each, in its own axes."""
        return [self.scene.values.bone_to(joint) for joint in chain[1:]] + ([[*tip]] if tip else [])

    def _pole_played(self, pole: Node) -> str:
        """What of the constraint *pole* plays that no record of its handle says: a setting, how much each
        target of several counts for, or whether it works; empty for none."""
        weights = [self._weight(pole, index) for index, _target in self._targets(pole)]
        moves = [weight for weight in weights if isinstance(weight, dict)]
        whole = len(weights) == 1 and all(map(RigOp.is_keyed, moves)) and not RigGraph.reach_none([KeyCurve.from_dict(weight["keys"]) for weight in moves])  # of one, any is all
        if moves and not whole or self._works(pole) != 1.0:
            return f"a key or a wire plays how much of {self.scene.name(pole)} is taken"
        try:
            self._hold_to(pole, self.LEFT)
        except RigRefusal as refusal:
            return f"{refusal}, of {self.scene.name(pole)}"
        return ""

    #: The numbers of a handle that say how its chain takes the solve: no place of its own.
    DIALS = ("ikBlend", "twist")

    def _read_ik(self, handle: Node) -> None:
        scene = self.scene
        solver = scene.source(handle, "ikSolver")
        chain, tip = self._ik_chain(handle)
        if not chain:
            self._opaque(handle, [handle])
            return
        provenance, kind = [self._from(handle)], scene.type(solver[0]) if solver else ""
        solve = scene.values.solve_of(handle)
        # ``ikBlend`` slerps each joint's own turn toward the solve's (measured: exact), the
        # graph's ``blend``.
        blend = self._blend(handle)
        sources: List[Dict[str, Any]] = []
        params: Dict[str, Any] = {"rank": solve.rank} if solve is not None and solve.rank > 1 else {}
        lands = kind != "ikSplineSolver"
        folded = self._goal_of(handle) if lands else None
        end = self._turned_end(handle) if folded else None
        tip = end[2] if end else tip
        if not lands:  # its handle's own place moves nothing: the curve is what drives
            curve = scene.source(handle, "inCurve")
            if not curve:
                self._opaque(handle, chain)
                return
            along = self._taken_along(handle, curve[0], chain[0])
            if along:
                curve, params["carried"] = along[0], True
                self._fits.update(map(self._from, along[1]))
                provenance.extend(map(self._from, along[1]))
            owner = scene.above(curve[0]) if scene.is_a(curve[0], "shape") else curve[0]
            sources.append({"id": self._add(owner), "role": "curve"})
            params.update(self._twist(handle, sources, len(chain) - (not tip)))
            params.update(MaReach.kept(self, handle))
            lands = self._says_more(handle, [*chain, owner, *(by[0] for by in (self._dag(scene.source(handle, plug)) for plug in self.UPS) if by)])
            if lands:
                sources.append({"id": self._add(handle), "role": "handle"})
            if not along and not scene.get(handle, "rootOnCurve"):  # the chain runs from where its first joint stands
                params["root_on_curve"] = False
            fitted = self._fitted(chain, tip, curve[0], along and along[1][1])
            if fitted:  # the network that sizes its bones is the solver's own: one record
                params["stretch"] = fitted[0]
                self._fits.update(map(self._from, fitted[1]))
                provenance.extend(map(self._from, fitted[1]))
        else:
            if folded:  # made for a goal the other app's IK reaches for itself: the goal is the node
                provenance.append(self._from(folded[1]))
            sources.append({"id": self._add(folded[0] if folded else handle), "role": "goal"})
            params["solver"] = "single_chain" if end else MaIk.WORDS.get(kind, kind or "unknown")
            if end:  # no pole holds it: its handle's own plane is Maya's to have one
                params["turns_end"] = True
                provenance.append(self._from(end[1]))
            # A single chain solver reads no twist (measured in Maya 2025). A lone joint's is said past
            # what the handle holds, which no number of the handle's own can then be.
            past = MaIk.lone_twist(self._runs(chain, tip)[0]) if kind == "ikRPsolver" and len(chain) == (1 if tip and not end else 2) else 0.0
            twist = 0.0 if kind == "ikSCsolver" else (folded or past) and self._keyed(handle, "twist") or self._turned(handle, "twist")
            params["twist"] = self._more(twist, past, f"{sources[0]['id']}/{params['solver']}.twist", self._from(handle))
            params.update(MaReach.kept(self, handle))
            if any(scene.values.whole(joint) is not None for joint in chain):  # split to bend so, whatever its axes at rest
                params["hinged"] = True
            scale = scene.fold_scale(chain[0]) if kind in MaIk.KEEPS else 1.0
            if abs(scale - 1.0) > 1e-9:
                params["fold_scale"] = scale
            poles = scene.below(handle, "poleVectorConstraint")
            left = next(filter(None, map(self._pole_played, poles)), "")
            if left:
                self._opaque(handle, chain, poles, why=left)
                return
            for pole in poles:
                sources += [{"id": self._add(target), "role": "pole"} for _index, target in self._targets(pole)]
                provenance.append(self._from(pole))
                called = self._named(pole, f"{scene.name(handle).rpartition('|')[2]}_poleVectorConstraint1")
                params.update({"pole_name": called} if called else {})
            vector = [] if poles or end or kind == "ikSCsolver" else [self._number(handle, f"poleVector{axis}") for axis in "XYZ"]
            if any(vector):  # a direction, in the axes of what the handle hangs under
                above = scene.above(handle)
                params["pole_ref"] = {"kind": "axis", "vector": vector} if above is None else {"kind": "object_axis", "role": "pole", "axis": vector}
                sources += [{"id": self._add(above), "role": "pole"}] if above is not None else []
            if kind == "ikSCsolver" and not folded and self._bends(chain, tip):  # its own turn holds the plane
                params["pole_ref"] = {"kind": "goal"}
        if any(abs(v) > self.NO_TIP for v in tip):  # the end, in that joint's own axes and the file's unit
            params["tip"] = tip
        ends = self._named(scene.source(handle, "endEffector")[0], "effector1")
        if ends:
            params["effector"] = ends
        turned = chain if "tip" in params else chain[:-1]
        fed = [[scene.source(joint, f"rotate{axis}") for axis in "XYZ"] for joint in turned]
        if any(end and scene.type(end[0]) in MaLayers.NODES for ends in fed[1:] for end in ends):
            params.pop("constraints", None)  # by whose words that app's own solve starts from a joint's keys: layers add up to any turn
        if blend is None and any(end and MaEval.is_motion(scene.type(end[0])) for ends in fed for end in ends):
            blend = 1.0  # keys lie under the solve, which a switch turned down plays
        if blend == self.KEYED:  # its own keys, or the handle's attribute, which lands with them
            blend = self._keyed(handle, "ikBlend") if folded else self._turned(handle, "ikBlend")
        if blend is not None:
            # A turn nothing sets holds the solve's own, however little of it is taken; one of a joint split
            # to bend about one of its axes is none of its bone's, and has none of its own beside that bend.
            split = [any(ends) and scene.values.whole(joint) is not None for joint, ends in zip(turned, fed)]
            params.update(blend=blend, whole=["" if apart else "".join(axis for axis, end in zip("xyz", ends) if not end) for apart, ends in zip(split, fed)])
        # Another app's that stretches its bones gives their size too, which its own keys play here.
        sized = "stretch" in params or any((words.get("settings") or {}).get("use_stretch") for words in params.get("constraints") or ())
        target = {"chain": [self._add(joint) for joint in chain], "channels": ["rotate", *(["scale"] if sized else [])]}
        # A handle is a node of the scene, which lands as one: its name always goes with it.
        # One that lands as none says nothing by Maya's own name: one read as its goal
        # (:meth:`_goal_of`), and a spline's that says no more than its chain does.
        made = not lands or folded
        self._emit("transform", "spline_ik" if kind == "ikSplineSolver" else "ik", target, sources, params, provenance, self._named(handle, "ikHandle1" if made else ""))

    #: The plugs of a spline handle that read what its up faces.
    UPS = ("dWorldUpMatrix", "dWorldUpMatrixEnd")
    #: What a spline handle reads for its solve, which its record says.
    LEADS = ("startJoint", "endEffector", "ikSolver", "inCurve", "roll", "twist", "dTwistStart", "dTwistEnd", "dTwistRamp", "dTwistRampMult", *UPS)

    def _says_more(self, handle: Node, ties: Sequence[Node]) -> bool:
        """Whether a spline's *handle* says what its chain does not: it is seen, holds a node
        under it, stands elsewhere than under the lowest node that holds what the solve
        *ties*, or anything else reads it or sets it. One that says none is as
        :class:`MaRigBuilder` makes it from its record; any other is a node of the scene."""
        scene = self.scene
        return bool(
            scene.get(handle, "visibility")
            or list(scene.below(handle))
            or scene.above(handle) is not self._over(ties)
            or any(attr not in self.LEADS for attr in scene.ins(handle))
            or any(scene.outs(handle).values())
        )

    #: What :meth:`_blend` says of a handle whose own keys set its share of the solve.
    KEYED = "keyed"

    def _turned(self, handle: Node, attr: str) -> Any:
        """As :meth:`_value`, a number of the *handle*'s own that its solve reads: one it is
        keyed by is its own attribute, which lands with its keys."""
        fed = self.scene.source(handle, attr)
        if fed and self.scene.values.in_time(fed[0]):
            self._declare(handle, attr)
            return {"plug": self._plug(handle, attr)}
        return self._value(handle, attr)

    def _more(self, value: Any, by: float, plug: str, provenance: str) -> Any:
        """*value* (a number, its keys, or the plug that sets it) and *by*: of one a plug sets,
        a number of its record's own, *plug*, which a record of that sets."""
        if not by or not isinstance(value, dict):
            return value + by if by else value
        if RigGraph.is_keyed(value):
            return {"keys": KeyCurve.from_dict(value["keys"]).with_values_mapped(1.0, by).to_dict()}
        self._emit("channel", "linear", plug, [{"role": "a", **value}], {"scale": 1.0, "offset": by}, [provenance])
        return {"plug": plug}

    def _blend(self, handle: Node) -> Any:
        """How much of its solve the IK *handle* takes (``ikBlend``): ``None`` for all of it,
        a number, a plug that sets it, or :attr:`KEYED`."""
        fed = self.scene.source(handle, "ikBlend")
        if fed and self.scene.values.in_time(fed[0]):
            return self.KEYED
        value = self._value(handle, "ikBlend")
        if isinstance(value, dict):
            return value
        return None if value is None or abs(float(value) - 1.0) <= 1e-9 else float(value)

    #: How near the joint it hangs under an effector no joint places stands and is that
    #: joint: a tip of no length is no bone.
    NO_TIP = 1e-9
    #: How far off the one axis it runs down a bone's next joint may stand, of the bone's
    #: length, and the bone still have a size down its length.
    DOWN_AN_AXIS = 1e-4
    #: How far a number of a fitted chain's network (a rest length, of its own; a share of
    #: the curve) may stand from the one the chain itself gives and still be it.
    FITS = 1e-6

    @classmethod
    def bone_axis(cls, way: Sequence[float]) -> Optional[Tuple[int, float]]:
        """``(axis, length)`` of a bone whose next joint stands at *way* in its own joint's
        axes: the one axis it runs down, and how long it is; ``None`` where it runs down
        none (a joint's size is one number an axis, so such a bone has no size of its own)."""
        axis = max(range(3), key=lambda at: abs(way[at]))
        length = abs(float(way[axis]))
        off = math.sqrt(sum(float(v) ** 2 for at, v in enumerate(way) if at != axis))
        return (axis, length) if length > cls.NO_TIP and off <= length * cls.DOWN_AN_AXIS else None

    def _taken_along(self, handle: Node, laid: Node, first: Node) -> Optional[Tuple[End, List[Node]]]:
        """``(what gives the curve, what takes it along: the curve's, and its place's, first)``
        where the spline *handle* lays its chain along *laid*, a curve's own points taken, by a
        ``transformGeometry``, to where the joint *first* stands by its own place, as
        :meth:`MaRigBuilder._carried` makes it, whole and nothing else; ``None`` for any other."""
        scene = self.scene

        def held(node: Node, kind: str, plug: str) -> Optional[Node]:
            fed = scene.source(node, plug)
            return fed[0] if fed and scene.type(fed[0]) == kind else None

        along = held(laid, "transformGeometry", "create") if scene.is_a(laid, "nurbsCurve") and scene.get(laid, "intermediateObject") else None
        if along is None or scene.get(along, "invertTransform") or scene.get(handle, "rootOnCurve"):
            return None
        by = held(along, "composeMatrix", "transform")
        apart = by and held(by, "plusMinusAverage", "inputTranslate")
        stands, told = (apart and held(apart, "pointMatrixMult", f"input3D[{at}]") for at in (0, 1))
        start = apart and held(told or apart, "motionPath", "inPoint" if told else "input3D[1]")
        if not (stands and start) or len(scene.ins(by)) != 1 or len(scene.ins(apart)) != 2 or scene.get(apart, "operation") != 2 or told and len(scene.ins(told)) != 1:
            return None
        curve = scene.source(along, "inputGeometry")
        if curve is None or curve[1] != "local" or scene.source(start, "geometryPath") != curve or list(scene.ins(start)) != ["geometryPath"] or scene.get(start, "uValue"):
            return None
        hangs = scene.source(stands, "inMatrix")
        if hangs is None or hangs[0] is not first or not hangs[1].startswith("parentMatrix"):
            return None
        for axis in "XYZ":  # each as what sets the joint's, a key or a number
            sets, fed = (scene.source(node, f"{plug}{axis}") for node, plug in ((first, "translate"), (stands, "inPoint")))
            if sets != fed or not sets and abs(float(scene.get(first, f"translate{axis}")) - float(scene.get(stands, f"inPoint{axis}"))) > self.UNSAID:
                return None
        nodes = [along, by, apart, stands, start, *([told] if told else []), laid]
        read = [there for node in nodes if node is not by for ends in scene.outs(node).values() for there, _into in ends]
        return (curve, nodes) if all(there in (*nodes, handle) for there in read) else None

    def _fitted(self, chain: Sequence[Node], tip: Sequence[float], shape: Node, along: Optional[Node] = None) -> Optional[Tuple[Dict[str, Any], List[Node]]]:
        """``(stretch, its nodes)`` where the spline chain *chain* is sized to its share of
        the curve *shape* by the network :meth:`MaRigBuilder._fit` makes, whole and nothing
        else: a ``motionPath`` a joint at a fraction of the curve's own length, a
        ``distanceBetween`` of neighbors in the frame the chain hangs in (the curve's world,
        into what the chain hangs under, times the size its first joint sets aside), a
        ``multiplyDivide`` of that over the bone's rest length into the joint's size down
        its bone (and one that raises that size into its other two, ``side``), each bone
        below the first setting its parent's size aside. *along*: what places the curve's own
        points, where that is not its transform (:meth:`_taken_along`). ``None`` where any part
        is otherwise: what sizes the joints then is read as the network it is."""
        scene = self.scene
        ended = any(abs(v) > self.NO_TIP for v in tip)
        bones = list(chain) if ended else list(chain[:-1])
        ways = self._runs(chain, tip if ended else [])
        runs = [self.bone_axis(way) for way in ways]
        if not bones or any(run is None for run in runs):
            return None
        above = scene.above(chain[0])
        owner = scene.above(shape) if scene.is_a(shape, "shape") else shape
        nodes: List[Node] = []
        points: List[Optional[Node]] = [None] * (len(bones) + 1)
        placed: Optional[End] = None
        sides: Set[Optional[float]] = set()

        def held(node: Node, kind: str, out: str, plug: str) -> Optional[Node]:
            """The *kind* whose *out* drives *plug* of *node*."""
            fed = scene.source(node, plug)
            return fed[0] if fed and fed[1] == out and scene.type(fed[0]) == kind else None

        for at, (bone, (axis, length)) in enumerate(zip(bones, runs)):
            down = "XYZ"[axis]
            size = held(bone, "multiplyDivide", "outputX", f"scale{down}")
            span = size is not None and held(size, "distanceBetween", "distance", "input1X")
            if not span or scene.get(size, "operation") != 2 or scene.source(size, "input2X"):
                return None
            if abs(float(scene.get(size, "input2X")) - length) > length * self.FITS:
                return None
            for end, slot in (("1", at), ("2", at + 1)):
                point = held(span, "motionPath", "allCoordinates", f"point{end}")
                through = scene.source(span, f"inMatrix{end}")
                if point is None or through is None or (points[slot] is not None and points[slot] is not point):
                    return None
                if placed is not None and (placed[0] is not through[0] or placed[1] != through[1]):
                    return None  # one frame for the whole chain
                points[slot], placed = point, through
            across = {held(bone, "multiplyDivide", "outputX", f"scale{other}") for other in "XYZ" if other != down}
            if len(across) != 1:
                return None
            (power,) = across
            if power is None:
                if any(scene.source(bone, f"scale{other}") for other in "XYZ" if other != down):
                    return None  # something else sizes it across: no part of this
            elif scene.get(power, "operation") != 3 or held(power, "multiplyDivide", "outputX", "input1X") is not size or scene.source(power, "input2X"):
                return None
            sides.add(None if power is None else float(scene.get(power, "input2X")))
            if at and (not scene.get(bone, "segmentScaleCompensate") or (scene.source(bone, "inverseScale") or (None,))[0] is not bones[at - 1]):
                return None  # it takes the size above with its own: no chain the other solver sizes
            nodes += [size, span, *([power] if power is not None else [])]
        # The curve's own points, taken to the frame the chain hangs in: each step of it
        # in its order, and no other.
        if placed is None:
            return None
        terms: List[Any] = [placed]  # each what is wired in, or the matrix held there
        if scene.type(placed[0]) == "multMatrix" and placed[1] == "matrixSum":
            terms = [scene.source(placed[0], plug) or scene.get(placed[0], plug) for plug in (f"matrixIn[{at}]" for at in scene.indices(placed[0], "matrixIn"))]
            if len(terms) < 2:
                return None
            nodes.append(placed[0])
        if terms[0][0] is not (along or owner) or not terms.pop(0)[1].startswith("outputMatrix" if along else "worldMatrix"):
            return None
        if above is not None and (not terms or terms[0][0] is not above or not terms.pop(0)[1].startswith("worldInverseMatrix")):
            return None
        aside, stated = scene.source(chain[0], "inverseScale"), [float(v) for v in scene.get(chain[0], "inverseScale") or (1.0, 1.0, 1.0)]
        if scene.get(chain[0], "segmentScaleCompensate") and (aside or any(abs(v - 1.0) > self.UNSAID for v in stated)):
            if not terms or not self._sizes_only(terms[0], aside, stated):
                return None  # measured with the size its first joint sets aside: another length
            nodes += [terms[0][0]] if aside else []
            terms.pop(0)
        if terms:
            return None
        shares: List[float] = []
        for point in points:
            fed = scene.source(point, "geometryPath")
            if fed is None or fed[0] is not shape or fed[1] != "local" or not scene.get(point, "fractionMode") or scene.source(point, "uValue"):
                return None
            shares.append(float(scene.get(point, "uValue") or 0.0))
        if len(sides) != 1:
            return None
        nodes += [point for point in points if point is not None]
        for node in nodes:  # the whole network, and nothing else reads a part of it
            for there, into in (end for ends in scene.outs(node).values() for end in ends):
                sizes = into.startswith("scale") and any(there is bone for bone in bones)
                if not sizes and not any(there is held for held in nodes):
                    return None  # a network of its own: read as the nodes it is
        stretch: Dict[str, Any] = {"enabled": True, "mode": "arc_length"}
        if any(abs(a - b) > self.FITS for a, b in zip(shares, RigGraph.fit_shares([length for _axis, length in runs]))):
            stretch["shares"] = shares
        (side,) = sides
        if side is not None:
            stretch["side"] = side
        return stretch, nodes
    def _sizes_only(self, term: Any, aside: Optional[End], stated: Sequence[float]) -> bool:
        """Whether *term*, what is wired into a product or the matrix it holds there, is a size
        and nothing more: a ``composeMatrix`` of the size *aside* gives, or where nothing does,
        the matrix of the size *stated*."""
        scene, wired = self.scene, isinstance(term, tuple)
        if aside is None:
            return not wired and all(abs(a - b) <= self.FITS for a, b in zip(term, MaMatrix.scaling(stated)))
        if not wired or scene.type(term[0]) != "composeMatrix" or term[1] != "outputMatrix" or scene.get(term[0], "useEulerRotation") is False:
            return False
        if any(abs(float(v or 0.0)) > self.UNSAID for part in ("inputTranslate", "inputRotate", "inputShear") for v in scene.get(term[0], part) or ()):
            return False
        ins = scene.ins(term[0])
        return set(ins) == {"inputScale"} and ins["inputScale"][0] is aside[0] and ins["inputScale"][1] == aside[1]

    #: How far a number the file states may stand from the one that says nothing (no
    #: offset, a flat end, a whole weight) and still say nothing.
    UNSAID = 1e-9

    #: ``dForwardAxis``, ``dWorldUpAxis`` (2, 5 and 8 take the nearer sign) and
    #: ``dWorldUpType`` (a Start/End type adds ``end``) as the graph says them.
    def _twist(self, handle: Node, sources: List[Dict[str, Any]], count: int) -> Dict[str, Any]:
        """A spline handle's twist and, where its advanced twist is on, what its up faces
        (``up_ref``, its objects added to *sources*).

        Measured: joint ``i`` of ``n`` turns its ``up_axis`` onto the up vector slerped from
        the start to the end at ``i / (n - 1)``, then rolls about its ``aim_axis`` by ``roll +
        start + (end - start) * i / (n - 1)``. Maya's Total twist is ``start`` 0; its Start/End
        leaves the FIRST joint out of that ramp, so a start that is not 0 is ``start_end``. Its
        Ramp (``ramp``) turns each of the *count* joints the solver turns by its own of the
        ``turns``, times ``scale`` (``MaRamp``)."""
        scene = self.scene
        twist = {"distribution": "linear", "roll": self._turned(handle, "roll"), "start": 0.0, "end": self._turned(handle, "twist")}
        params: Dict[str, Any] = {"twist": twist}
        if not scene.get(handle, "dTwistControlEnable"):
            return params
        by = scene.get(handle, "dTwistValueType")
        if by == 1:
            twist["start"], twist["end"] = self._turned(handle, "dTwistStart"), self._turned(handle, "dTwistEnd")
            if twist["start"] != 0.0:
                twist["distribution"] = "start_end"
        elif by == 2:
            fed = scene.source(handle, "dTwistRamp")
            ramp = scene.ramp(fed[0]) if fed else None
            twist["end"] = 0.0
            if ramp is not None:
                twist.update(distribution="ramp", turns=ramp.turns(count), scale=self._turned(handle, "dTwistRampMult"))
            elif fed:  # no word for it
                twist["distribution"] = "texture"
        front, (up, nearer) = MaIk.FRONTS[int(scene.get(handle, "dForwardAxis"))], MaIk.TOPS[int(scene.get(handle, "dWorldUpAxis"))]
        params["aim_axis"], params["up_axis"] = list(map(float, front)), list(map(float, up))
        if nearer:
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
        if mode >= len(MaIk.UP_TYPES):
            return {"kind": "relative"}
        control, two = MaIk.UP_TYPES[mode]
        kind = MaIk.UP_KINDS[control]
        refs: List[Dict[str, Any]] = []
        found: List[Dict[str, Any]] = []
        if kind == "object_axis" and not any(scene.source(handle, f"dWorldUpMatrix{suffix}") for suffix in ("", "End")):
            ends = ("", "End") if two else ("",)  # its objects gone, the turns they left are still directions
            refs = [{"vector": self._left_way(handle, f"dWorldUpVector{suffix}", f"dWorldUpMatrix{suffix}")} for suffix in ends]
            return {"kind": "axis", **refs[0], **({"end": refs[1]} if len(refs) > 1 else {})}
        for suffix, role in (("", "up_start"), ("End", "up_end"))[: 2 if two else 1]:
            vector = [float(v) for v in scene.get(handle, f"dWorldUpVector{suffix}")]
            if kind == "axis":
                refs.append({"vector": vector})
                continue
            try:
                found.append({"id": self._faced(scene.source(handle, f"dWorldUpMatrix{suffix}"), "dWorldUpMatrix"), "role": role})
            except RigRefusal:
                return {"kind": "matrix"}
            refs.append({"role": role, "axis": vector} if kind == "object_axis" else {"role": role})
        sources.extend(found)
        return {"kind": kind, **refs[0], **({"end": refs[1]} if len(refs) > 1 else {})}

    # ------------------------------------------------------------------ driven keys
    def _by_points(self, curve: Node) -> bool:
        """Whether a ``curve`` record's points say all of the driven key *curve*: no step, and
        no handle of a length of its own (a third of its span is any one's)."""
        if curve.is_time_curve:
            return False
        held = self.scene.key_curve(curve)
        for key, after in zip(held.keys, held.keys[1:]):
            third = (after.time - key.time) / 3.0
            if key.interpolation not in ("bezier", "linear") or held.weighted and max(abs(key.out_handle[0] - third), abs(after.in_handle[0] + third)) > 1e-6 * third:
                return False
        return True

    def _read_driven_key(self, curve: Node) -> None:
        """One ``curve`` for each plug it sets, in that plug's own unit, over what drives it as
        that is told: a plug, or a measure, one number of either times another and one added.
        Over any other math, or where points do not say it (:meth:`_by_points`), it is a word of
        an ``expr`` (:meth:`_of_curve`), as one that feeds only others is of theirs. One a motion
        path is read with is that one's (:meth:`_paths_own`)."""
        ends, comp = [end for end in self._reaches(curve, "output") if not self._paths_own(*end[0])], _Composition()
        if not ends:
            return
        driver = self._scalar(curve, "input", comp)
        reads = RigExpr.affine(driver) if driver is not None and len(comp.sources) == 1 else None
        if reads is None or not reads[1] or not self._by_points(curve):
            self._read_math(curve)
            return
        (source,), provenance = comp.sources, [self._from(curve), *comp.provenance]
        points = [[float(v) for v in key] for key in self.scene.keys(curve)]
        keying = self.scene.keying(curve)
        params: Dict[str, Any] = {"points": points, "interp": keying["interp"]}
        # An end that goes on along a flat tangent holds its key: it is said only where it moves.
        for side, end in (("pre", points[0][2] if points else 0.0), ("post", points[-1][3] if points else 0.0)):
            if keying[side] != "constant" and (keying[side] != "linear" or abs(end) > self.UNSAID):
                params[side] = keying[side]
        _role, by, plus = reads
        params = RigExpr.over_unit(params, (1.0 / by, -plus / by))
        for dest, factor in ends:
            self._tell("curve", dest, [source], RigExpr.in_unit("curve", params, (factor, 0.0)), provenance)

    # ------------------------------------------------------------------ math
    def _read_math(self, node: Node, told: Container[Tuple[str, str]] = ()) -> None:
        """One record for each plug of the tree a network ends in, as the SIMPLEST operator
        that states it: a ``linear`` where it is one plug (or measure) times a number and one
        added, else an ``expr``. A node that feeds only others is read as their operand, and
        one nothing composes is opaque. The plugs *told* already (a node's path, its attribute)
        are left out."""
        for out in list(self.scene.outs(node)):
            ends = [end for end in self._reaches(node, out) if (self.scene.path(end[0][0]), end[0][1]) not in told]
            if not ends:
                continue
            comp = _Composition()
            expr = self._gives(node, out, comp)
            if expr is None:
                self._opaque(node, self._moves(node))
                return
            straight = RigExpr.affine(expr) if len(comp.sources) == 1 else None
            for dest, factor in ends:
                if straight and straight[0]:
                    self._tell("linear", dest, comp.sources, {"scale": straight[1] * factor, "offset": straight[2] * factor}, comp.provenance)
                    continue
                scaled = expr if abs(factor - 1.0) < 1e-12 else RigExpr.reduce(f"({expr}) * {factor!r}")
                self._tell("expr", dest, comp.sources, {"expr": scaled}, comp.provenance)

    # ------------------------------------------------------------------ composed networks
    def _scalar(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """What *attr* holds, as an expression: what is wired in or keys it, else its number; an
        angle in degrees, and radians where one is wired into a plain number (what a wire carries)."""
        fed = self.scene.source(node, attr)
        keyed = self._keyed(node, attr) if fed and self.scene.type(fed[0]) == "animCurveTU" else None
        if keyed is not None:
            return comp.weight(keyed)
        if fed:
            held, angle, given = self._gives(*fed, comp), self._angular(node, attr), self._angular(*fed)
            return held if held is None or angle == given else RigExpr.reduce(f"{'degrees' if angle else 'radians'}({held})")
        value = self.scene.get(node, attr)
        return comp.number(value) if isinstance(value, (bool, int, float)) else None

    def _scalars(self, node: Node, attrs: Iterable[str], comp: _Composition) -> Optional[List[str]]:
        out = [self._scalar(node, attr, comp) for attr in attrs]
        return None if None in out else out

    @_Composition.inward
    def _gives(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """What *node* gives at *attr*, back to plugs of the tree, numbers and measures;
        ``None`` where something on the way does not compose."""
        plug = self.scene.path(node), attr
        if plug in comp.told:
            return comp.told[plug]
        if self._stepping.get(plug[0], comp) is not comp:  # a long network's, as each other number of it is
            long = self._stepped(node, attr)
            if long is not None:
                return self._goes_on(long, comp)
        kind, whole, segment = self.scene.type(node), attr, attr.rsplit(".", 1)[-1]
        attr = segment if self._weighed((node, segment)) is not None else segment.split("[")[0]
        held = self._plugged((node, attr))
        if held:
            node, named = (node, whole) if held == (node, attr) and "[" in whole else held  # one of an array is none of its others
            self._declare(node, named)
            return comp.plug(self._plug(node, named))
        if self._is_past(node, attr):
            return self._scalar(node, attr, comp)
        if kind in self.CONVERSIONS:
            fed = self.scene.source(node, segment.replace("output", "input"))
            inner = self._gives(*fed, comp) if fed else None
            if inner is None:
                return None
            factor = self._converts(node)
            if self._angular(*fed):  # it counts degrees, and the factor is of a radian
                factor *= math.pi / 180.0
            return inner if abs(factor - 1.0) < 1e-12 else RigExpr.reduce(f"({inner}) * {factor!r}")
        ruled = self._of_function if kind in MaFunctions.KINDS else self._of_quaternion if kind in MaQuaternions.INPUTS else None
        reader = getattr(self, f"_of_{kind}", ruled)
        expr = reader(node, segment, comp) if reader else None
        if expr is None:
            return None
        comp.touched(self._from(node))
        return comp.says(plug, expr)

    def _giver(self, end: End) -> Node:
        """The node that gives *end*, past the conversions on the wire."""
        node: Node = end[0]
        while self.scene.type(node) in self.CONVERSIONS:
            fed = self.scene.source(node, "input")
            if fed is None:
                break
            node = fed[0]
        return node

    def _of_time(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """The clock, in the frames told; ``None`` where something else drives that node."""
        return self._now(comp) if attr == "outTime" and (not self.scene.ins(node) or self.scene.warp() is not None) else None

    def _now(self, comp: _Composition) -> str:
        """What the scene's clock tells: the frame, through its Time Warp where that is on."""
        warp = self.scene.warp()
        return comp.clock() if warp is None else f"keyed({comp.keys(warp.to_dict())}, {comp.clock()})"

    def _of_curve(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """What a key curve gives at what is wired into it, or at the clock. What only counts
        that in the file's unit is its keys' own (:meth:`_read_driven_key`)."""
        over = comp.clock() if self.scene.values.in_time(node) else self._scalar(node, "input", comp)
        if over is None or attr != "output":
            return None
        held, fed = self.scene.key_curve(node), self.scene.source(node, "input")
        if not held.keys:
            return comp.number(0.0)
        reads = RigExpr.affine(over) if fed and self.scene.type(fed[0]) in self.CONVERSIONS else None
        if reads and reads[1] > 0 and reads[1:] != (1.0, 0.0):
            over, held = reads[0], held.with_times_mapped(1.0 / reads[1], -reads[2] / reads[1])
        return f"keyed({comp.keys(held.to_dict())}, {over})"

    _of_animCurveUL = _of_animCurveUA = _of_animCurveUU = _of_animCurveUT = _of_curve
    _of_animCurveTL = _of_animCurveTA = _of_animCurveTU = _of_animCurveTT = _of_curve

    def _of_function(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """A math node's output by its rule (:class:`MaFunctions`), over what is wired into it;
        ``None`` where what picks the rule is driven too."""
        scene, kind = self.scene, self.scene.type(node)
        names, array = MaFunctions.SETTINGS.get(kind, ()), MaFunctions.places(kind, attr)
        if any(scene.source(node, name) for name in names):
            return None
        settings = tuple(int(scene.get(node, name)) for name in names)
        rule = MaFunctions.given(kind, attr, settings, tuple(sorted(scene.indices(node, array))) if array else ())
        return self._ruled(node, attr, *rule, comp) if rule is not None else None

    def _ruled(self, node: Node, attr: str, said: str, reads: Mapping[str, Any], comp: _Composition) -> Optional[str]:
        """*said*, a rule of what *node* gives at *attr* in radians, over what each of its
        variables *reads*: a plug of the node, or an element of a matrix (:meth:`_element`)."""
        held: Dict[str, str] = {}
        mark = comp.mark()
        for name, read in reads.items():
            value = self._scalar(node, read, comp) if isinstance(read, str) else self._element(node, *read, comp)
            if value is None:
                return None
            held[name] = f"radians({value})" if isinstance(read, str) and self._angular(node, read) else value
        if not isinstance(comp, _Steps):
            on = next((comp.goes_on[role] for value in held.values() for role in RigExpr.names(value) if role in comp.goes_on), None) if comp.goes_on else None
            long = self._outgrown(said, held) or any(max(itertools.accumulate((c == "(") - (c == ")") for c in value), default=0) > self.NESTED for value in held.values())
            plug = self._stepped(node, attr, on) if long or on is not None else None
            if plug is not None:
                comp.back(mark)
                return self._goes_on(plug, comp)
            if long:
                return None
        said = RigExpr.settled(RigExpr.inlined(said, held))
        return RigExpr.reduce(f"degrees({said})" if self._angular(node, attr) else said)

    #: How long an expression a network may come to, past which a driver would be hundreds of
    #: others, and how deep its brackets may go, half what Python's own parser takes: past
    #: either it is told a step at a time (:meth:`_stepped`).
    LONGEST, NESTED = 20000, 100

    def _outgrown(self, said: str, held: Mapping[str, str]) -> bool:
        """Whether *said*, its variables written out as they are *held*, is more than :attr:`LONGEST`: asked
        before it is put together and reduced, which takes little off one and seconds over it."""
        return len(said) + sum(times * (len(held[name]) - len(name)) for name, times in RigExpr.names(said).items()) > self.LONGEST

    def _stepped(self, node: Node, attr: str, on: Optional[_Steps] = None) -> Optional[str]:
        """Tell the network that gives *attr* of *node* a step at a time (:class:`_Steps`): *on*
        after the one it reads, where that is told so already. The plug it is read by from here
        (:attr:`_long`); ``None`` where something in it is no program's."""
        plug = f"{self._id(node)}.{attr}"
        if plug in self._long:
            return plug
        steps = self._stepping.setdefault(self.scene.path(node), on or _Steps())
        try:
            said = self._gives(node, attr, steps)
        except RigRefusal:
            return None
        if said is None:
            return None
        self._long[plug] = steps, node, said
        return plug

    def _goes_on(self, plug: str, comp: _Composition) -> str:
        """The step read by *plug* (:attr:`_long`), as *comp* reads it."""
        role = comp.plug(plug)
        comp.goes_on[role] = self._long[plug][0]
        return role

    def _tell_steps(self) -> None:
        """A ``program`` record of each network told a step at a time, its outputs the steps the
        others read: named as the node that gives the first."""
        if not self._long:
            return

        def read(value: Any) -> Iterator[str]:
            if isinstance(value, str):
                yield from (value,) if value in self._long else ()
            elif isinstance(value, (Mapping, list, tuple)):
                for part in value.values() if isinstance(value, Mapping) else value:
                    yield from read(part)

        def placed(value: Any) -> Any:
            if isinstance(value, Mapping):
                return {name: placed(part) for name, part in value.items()}
            return type(value)(map(placed, value)) if isinstance(value, (list, tuple)) else places.get(value, value) if isinstance(value, str) else value

        outs = list(dict.fromkeys(read(self._records)))
        for plug in outs:  # a program may read another
            outs += [other for other in dict.fromkeys(read(self._long[plug][0].sources)) if other not in outs]
        places: Dict[str, str] = {}
        for steps in {id(self._long[plug][0]): self._long[plug][0] for plug in outs}.values():
            mine = [plug for plug in outs if self._long[plug][0] is steps]
            made, at = steps.programs([self._long[plug][2] for plug in mine], functools.partial(self._program_of, steps))
            places.update({plug: at[self._long[plug][2]] for plug in mine})
            for program, text, sources in made:
                self._emit("channel", "program", f"{program}.O", sources, {"program": text}, steps.provenance)
        self._records[:] = placed(self._records)

    def _program_of(self, steps: _Steps, step: str) -> str:
        """The id of a program's node, made here for the node that gives the *step* of *steps*: one of its own."""
        (node, *_others), program = self.scene.named(steps.gives[step][0]), ""
        while not program or program in self._nodes:
            program = f"{program or self._id(node)}{'_' if program else ''}"
        self._nodes[program] = {"id": program, "path": self.scene.path(node), "kind": RigNode.PROGRAM}
        self._held[program] = node
        return program

    #: The ramp Maya makes a ``remapValue`` with: each stop's place, its value, and how it
    #: goes on to the next (``MaStops``).
    STRAIGHT = ((0.0, 0.0, MaStops.LINEAR), (1.0, 1.0, MaStops.LINEAR))

    def _of_remapValue(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """The range a ``remapValue`` is on the ramp it is made with (:attr:`STRAIGHT`), or
        what the keys its ramp is (``MaStops.curve``) make of its input's share of its range.
        None gives a ramp of a stop eased by a cosine or not at all, or one that is fed, or
        has no stop (Maya holds its low end there)."""
        array, part = MaStops.GIVES.get(attr, ("", ""))
        if not array or any(plug.startswith(f"{array}[") for plug in self.scene.ins(node)):
            return None
        ramp = MaStops.of(self.scene, node, array, part)
        curve = ramp.curve()
        held = self._scalars(node, ("inputValue", "inputMin", "inputMax", "outputMin", "outputMax"), comp) if curve is not None else None
        if held is None:
            return None
        if tuple(ramp.stops) == self.STRAIGHT:
            return "remap({}, {}, {}, {}, {})".format(*held)
        return "lerp({3}, {4}, keyed({5}, remap({0}, {1}, {2}, 0.0, 1.0)))".format(*held, comp.keys(curve.to_dict()))

    def _of_distanceBetween(self, node: Node, _attr: str, comp: _Composition) -> Optional[str]:
        return self._apart(node, (("point1", "inMatrix1"), ("point2", "inMatrix2")), comp)

    def _of_distanceDimShape(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        return self._apart(node, (("startPoint", ""), ("endPoint", "")), comp) if attr == "distance" else None

    def _apart(self, node: Node, sides: Sequence[Tuple[str, str]], comp: _Composition) -> Optional[str]:
        """How far apart the two points of *node* are (*sides*: each its plug, and that of the
        matrix it is carried through): a measure where each is where something stands, else
        the math of their six numbers."""
        ends = [self._end(node, *side) for side in sides]
        if None not in ends:
            return comp.measure(measure="distance", id=ends[0], to=ends[1])
        plugs: Dict[str, Any] = {}
        for at, (end, (point, through)) in enumerate(zip(ends, sides), 1):
            carried = through and (self.scene.source(node, through) or list(self.scene.get(node, through) or MaMatrix.IDENTITY) != list(MaMatrix.IDENTITY))
            if carried and (end is None or any(self.scene.get(node, point))):
                return None
            plugs.update({f"point{at}{axis}": (through, 3, column) if carried else f"{point}{axis}" for column, axis in enumerate(MaEval.AXES)})
        said, reads = MaFunctions.given("distanceBetween", "distance")
        return self._ruled(node, "distance", said, {name: plugs[read] for name, read in reads.items()}, comp)

    def _end(self, node: Node, point: str, through: str) -> Optional[str]:
        """The id of what stands where the *point* of *node* is, carried through its matrix
        *through*: a point of its own, or one read whole from where something stands (a
        locator's ``worldPosition``, a matrix's place)."""
        fed = [self.scene.source(node, f"{point}{axis}") for axis in MaEval.AXES]
        if not any(fed):
            return self._carried(node, through, [float(v) for v in self.scene.get(node, point)]) if through else None
        if None in fed or through and self.scene.source(node, through) or len({self.scene.path(by) for by, _plug in fed}) > 1:
            return None
        by, reads = fed[0][0], [plug.rsplit(".", 1)[-1] for _by, plug in fed]
        if reads == [f"worldPosition{axis}" for axis in MaEval.AXES]:
            return self._located(by)
        return self._carried(by, "inputMatrix", (0.0, 0.0, 0.0)) if reads == [f"outputTranslate{axis}" for axis in MaEval.AXES] else None

    def _located(self, locator: Node) -> Optional[str]:
        """The id of what stands where the shape *locator* is, at its own place on its transform."""
        return self._spot((self.scene.above(locator), "worldMatrix[0]"), [float(v) for v in self.scene.get(locator, "localPosition")], "localPosition")

    def _of_locator(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """One number of where a locator stands in the world."""
        spot = self._located(node) if attr[:-1] == "worldPosition" else None
        return comp.measure(measure="place", id=spot, part=f"t{attr[-1].lower()}") if spot else None

    def _of_decomposeMatrix(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """A measure: one part of where a node stands, in the world or another's frame
        (:meth:`_place`)."""
        place = self._spelled(node, attr, comp)
        return comp.measure(**place) if place is not None else None

    def _element(self, node: Node, plug: str, row: int, column: int, comp: _Composition) -> Optional[str]:
        """One number of the matrix *plug* of *node*: its own, else that of the place wired in
        (:meth:`_stands`), whose fourth column is none, none, none and one."""
        if self.scene.source(node, plug) is None:
            held = self.scene.get(node, plug)
            return comp.number(held[row * 4 + column]) if isinstance(held, (list, tuple)) and len(held) == 16 else None
        if column == 3:
            return comp.number(float(row == 3))
        place = self._stands(node, plug, comp)
        return comp.measure(**place, part=("t" if row == 3 else f"m{'xyz'[row]}") + "xyz"[column]) if place is not None else None

    def _of_rotationFromMatrix(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """The turn of a place, in xyz."""
        place = self._stands(node, "input", comp)
        return comp.measure(**place, part=f"r{attr[-1].lower()}", order="xyz") if place is not None else None

    def _of_scaleFromMatrix(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """The size of a place."""
        place = self._stands(node, "input", comp)
        return comp.measure(**place, part=f"s{attr[-1].lower()}") if place is not None else None

    def _of_quaternion(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """A quaternion node's output, worked out over what is wired into it
        (:class:`MaQuaternions`)."""
        scene, kind = self.scene, self.scene.type(node)
        order = int(scene.get(node, MaQuaternions.ORDER[kind])) if kind in MaQuaternions.ORDER else 0
        way = int(scene.get(node, "angleInterpolation")) if kind == "quatSlerp" else 0
        still = ""
        if kind == "quatToEuler":
            still = "".join(a for a in "XYZ" if scene.source(node, f"inputQuat{a}") is None and not scene.get(node, f"inputQuat{a}"))
            place = self._angle_of(node, attr, order, still, comp)
            if place is not None:
                return place
            still = still if len(still) > 1 else ""
        said = MaQuaternions.given(kind, attr, order, way, still)
        return self._ruled(node, attr, said, {name: name for name in RigExpr.names(said)}, comp) if said is not None else None

    def _angle_of(self, node: Node, attr: str, order: int, still: str, comp: _Composition) -> Optional[str]:
        """What a ``quatToEuler`` gives at *attr* where the quaternion is one place's, by that
        place's own word: its angle in the node's order, or about the one axis wired in (a twist
        joint's), the other two *still*; ``None`` for any other quaternion."""
        turning = [a for a in "XYZ" if a not in still]
        ends = {a: self.scene.source(node, f"inputQuat{a}") for a in (*turning, "W")}
        parts = ends["W"] and ends["W"][0]
        if not turning or not all(end and end[0] == parts and end[1] == f"outputQuat{a}" for a, end in ends.items()) or self.scene.type(parts) != "decomposeMatrix":
            return None
        axis, spelled = attr[-1], MaMatrix.ORDERS[order]
        if len(turning) == 2:
            return None
        if len(turning) == 1 and axis != turning[0]:
            return comp.number(0.0)
        place = self._place(parts, f"outputQuat{axis}", comp)
        if place is None:
            return None
        if len(turning) == 3:
            return comp.measure(**{**place, "part": f"r{axis.lower()}", "order": spelled})
        angle = comp.measure(**{**place, "part": f"a{axis.lower()}"})
        # Of the middle axis, which alone passes no quarter, Maya spells the turn on past it.
        return angle if axis.lower() != spelled[1] else f"select({angle} < (-90), {angle} + 360, {angle})"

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
        if not scene.is_a(shape, "nurbsCurve") or not plug.startswith(("worldSpace", "local")):
            return None
        curve = self._add(scene.above(shape))
        if plug.startswith("local"):
            if space is not None:
                return None
            space = curve
        return comp.measure(measure="arc_length", id=curve, **({"space": space} if space is not None else {}))

    # ------------------------------------------------------------------ a place of a curve
    def _of_curve_place(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """A measure: one number of the place of a curve *node* tells (:meth:`_on_curve`): of where
        it is, of its frame (:attr:`CURVE_PARTS`), or, of the nearest one, its parameter."""
        near, part = attr == "parameter", self.CURVE_PARTS.get(attr[:-1], "")
        place = self._on_curve(node) if part or near else None
        if place is None:
            return None
        return comp.measure(measure="parameter", id=place) if near else comp.measure(measure="place", id=place, part=part + attr[-1].lower())

    _of_pointOnCurveInfo = _of_nearestPointOnCurve = _of_curve_place

    def _of_arcLengthDimension(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """A measure: how long a curve is in the world, or up to the place the dimension stands at."""
        read = self._curve_read(node) if attr == "arcLength" else None
        if read is None or read[1].get("local"):
            return None
        (curve,), params, _besides = read
        whole = isinstance(params["u"], (int, float)) and params["u"] >= params["parametric"][-1]
        place = None if whole else self._on_curve(node)
        return comp.measure(measure="arc_length", id=curve["id"], **({} if whole else {"to": place})) if whole or place else None

    def _on_curve(self, node: Node) -> Optional[str]:
        """The id of what stands at the place of a curve *node* tells: a derived node, whose
        ``transform/path`` says where. ``None`` where the curve, or what the place is nearest to, is
        not known."""
        stands = (self.scene.path(node), self.scene.type(node))
        if stands not in self._points:
            read = self._curve_read(node)
            if read is None:
                return None
            holds = self.scene.above(node) if self.scene.type(node) in self.CURVE_RUNS else node  # a dimension is a shape
            named = "#" + self.scene.name(holds).rsplit("|", 1)[-1]
            derived = next(name for name in (named, *(f"{named}_{at}" for at in range(2, len(self._points) + 3))) if name not in self._nodes)
            self._points[stands] = derived
            self._nodes[derived] = {"id": derived, "kind": "derived"}
            sources, params, through = read
            turned = any(ends and not out.startswith(("position", "parameter", "arcLength")) for out, ends in self.scene.outs(node).items())
            self._emit("transform", "path", {"id": derived, "channels": ["world"]}, sources, {**params, "follow": turned}, [self._from(node), *through], self._named(node, f"{self.scene.type(node)}1"))
        return self._points[stands]

    def _curve_read(self, node: Node) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]]:
        """``(the sources, the params, what else it is read from)`` of the place of a curve *node*
        tells: at a number of the curve's own count of its spans, or the one nearest to a point."""
        scene, told = self.scene, self.scene.type(node)
        plug, along = self.CURVE_RUNS.get(told, ("inputCurve", "parameter"))
        fed, kind = scene.source(node, plug), self.CURVE_PLACES.get(told, "point")
        if fed is None or not scene.is_a(fed[0], "nurbsCurve") or not fed[1].startswith(("worldSpace", "local")):
            return None
        sources, params = [{"id": self._add(scene.above(fed[0])), "role": "curve"}], {"kind": kind, **({"local": True} if fed[1].startswith("local") else {})}
        breaks = scene.curve(fed[0]).get("breaks")
        if not breaks:
            return None
        if kind == "nearest":
            near = self._at_point(node, "inPosition")
            return near and ([*sources, {"id": near[0], "role": "near"}], {**params, "parametric": breaks}, near[1])
        share = told in self.CURVE_PLACES and scene.get(node, "turnOnPercentage")
        if share and scene.source(node, "turnOnPercentage"):
            return None
        return sources, {**params, "u": self._shared(node, along), "parametric": breaks, **({"percent": True} if share else {})}, []

    def _at_point(self, node: Node, attr: str) -> Optional[Tuple[str, List[str]]]:
        """``(the id of what stands where the point *attr* of *node* is, what that is read from)``: the
        node the three numbers wired in are the place of, else a ``derived`` one of whatever they are."""
        stands = (self.scene.path(node), attr)
        if stands in self._points:
            return self._points[stands], []
        comp = _Composition()
        three = self._scalars(node, [f"{attr}{axis}" for axis in MaEval.AXES], comp)
        if three is None:
            return None
        one = [{key: value for key, value in source.items() if key not in ("role", "part")} for source in comp.sources]
        parts = [(source["role"], source.get("part")) for source in comp.sources]
        if parts == list(zip(three, ("tx", "ty", "tz"))) and one == [{"measure": "place", "id": one[0].get("id")}] * 3:
            return one[0]["id"], comp.provenance
        named = f"#{self.scene.name(node).rsplit('|', 1)[-1]}_{attr}"
        self._points[stands] = derived = next(name for name in (named, *(f"{named}_{at}" for at in range(2, len(self._points) + 3))) if name not in self._nodes)
        self._nodes[derived] = {"id": derived, "kind": "derived"}
        self._emit_matrix(derived, ("world",), RigMatrix.compose(translate=three), comp)
        return derived, []

    def _read_curve_place(self, node: Node) -> None:
        """One ``transform/path`` for each node that stands whole where *node* tells of its curve
        (:meth:`_stood_at`), and what else reads that place as any math (:meth:`_read_math`)."""
        read, told = self._curve_read(node), set()
        for driven, own, through in self._stood_at(node) if read is not None else ():
            sources, params, besides = read
            self._emit(
                "transform", "path", {"id": self._add(driven), "channels": ["translate"]}, [dict(source) for source in sources], {**params, "follow": False, **({"own": True} if own else {})},
                [self._from(node), *besides, *through], self._named(node, f"{self.scene.type(node)}1"),
            )  # fmt: skip
            told.update((self.scene.path(driven), f"translate{axis}") for axis in MaEval.AXES)
            self._fits.update(through)
        self._read_math(node, told)

    def _stood_at(self, node: Node) -> Iterator[Tuple[Node, bool, List[str]]]:
        """``(the node, whether it is told in what that hangs under, the nodes between)`` of each
        node whose whole ``translate`` is the place of a curve *node* tells: its numbers as they are,
        or taken by one node into what it hangs under."""
        scene = self.scene
        for there, into in scene.outs(node).get("positionX", ()):
            kind, plug = scene.type(there), into[:-1]
            if into[-1] != "X" or not self._three_of(there, plug, node, "position"):
                continue
            if plug == "translate" and scene.is_a(there, "transform"):
                moved, own, through = [there], True, []
            elif (kind, plug) == ("pointMatrixMult", "inPoint") and not scene.get(there, "vectorMultiply"):
                moved, own, through = self._all_moved(there, "inMatrix"), False, [self._from(there)]
            elif (kind, plug) == ("vectorProduct", "input1") and scene.get(there, "operation") == 4 and not scene.get(there, "normalizeOutput"):
                moved, own, through = self._all_moved(there, "matrix"), False, [self._from(there)]
            else:
                continue
            for driven in moved:
                if not self._is_moved(driven) or any(self._nodes[self._add(driven)]["rest"].get("origin") or ()):
                    continue  # one held by another point: number by number
                yield driven, own and self._takes_of(driven) is not None, through

    def _all_moved(self, node: Node, matrix: str) -> List[Node]:
        """The nodes the point *node* gives is the whole ``translate`` of, where its *matrix* takes
        that into what each hangs under, and nothing else reads it; else none."""
        space, ends = self._framing(self.scene.source(node, matrix)), [end for ends in self.scene.outs(node).values() for end in ends]
        there = {self.scene.path(driven): driven for driven, _into in ends}
        whole = space is not None and all(
            self.scene.is_a(driven, "transform") and self._three_of(driven, "translate", node, "output") and (self.scene.path(space[0]) if space[0] else None) == (self.scene.path(above) if (above := self._takes_of(driven)) else None)
            for driven in there.values()
        )
        return list(there.values()) if whole and all(into.startswith("translate") for _driven, into in ends) else []

    def _three_of(self, node: Node, into: str, by: Node, out: str) -> bool:
        """Whether the three numbers *into* of *node* are the three *out* of *by*, axis by axis."""
        return all(self.scene.source(node, f"{into}{axis}") == (by, f"{out}{axis}") for axis in MaEval.AXES)

    # ------------------------------------------------------------------ matrices
    def _matrix(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """*attr*'s matrix as an expression: what is wired in, else a constant (``""`` for
        identity, which a product drops)."""
        fed = self.scene.source(node, attr)
        if fed:
            return self._matrix_of(*fed, comp)
        values = self.scene.get(node, attr)
        return comp.constant([float(v) for v in values]) if isinstance(values, (list, tuple)) and len(values) == 16 else None

    @_Composition.inward
    def _matrix_of(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """The matrix *node* gives at *attr*, in Maya's order (``a * b`` applies ``a`` first)."""
        leaf, kind = attr.split("[")[0], self.scene.type(node)
        if self.scene.is_a(node, "dagNode"):
            if leaf in self.PLACES[2:]:  # its offset parent matrix is in its parent's
                own, above = self._matrix(node, "offsetParentMatrix", comp), self.scene.above(node)
                ref = None if own is None else " * ".join(filter(None, (own, comp.node(self._add(above)) if above is not None else "")))
                if ref is not None and leaf in self.PLACES[4:]:
                    ref = comp.node(self._add(node)) + (f" * inverse({ref})" if ref else "")
            elif leaf in self.PLACES:
                ref = comp.node(self._add(node))
            else:
                return None
            return f"inverse({ref})" if ref and leaf in self.PLACES[1::2] else ref
        out, tells = self.MATRIX_OUT.get(kind, (None, ""))
        expr = getattr(self, tells)(node, comp, *re.findall(r"\[(\d+)\]", attr)) if out == leaf else None  # of a row of outputs, which
        if expr is not None:
            comp.touched(self._from(node))
        return expr

    def _multiplied(self, node: Node, comp: _Composition) -> Optional[str]:
        beyond = self._past_ends(node)
        if beyond is not None:
            path, stood, turned, ways, curves = beyond
            stands = self._on_path(path, stood, turned, ways, [self._from(curve) for curve in curves])
            for one in (stood, self.scene.source(node, "matrixIn[0]")[0]):
                comp.touched(self._from(one))
            return stands and comp.node(stands)
        held = [self._matrix(node, f"matrixIn[{index}]", comp) for index in self.scene.indices(node, "matrixIn")]
        return None if None in held else " * ".join(filter(None, held))

    def _whole_word(self, node: Node, comp: _Composition) -> Optional[str]:
        """An ``inverseMatrix`` or a ``transposeMatrix``: the word of one matrix it is
        (``RigMatrix.WHOLE``)."""
        inner = self._matrix(node, "inputMatrix", comp)
        return inner and f"{self.scene.type(node)[: -len('Matrix')]}({inner})"

    def _passed(self, node: Node, comp: _Composition) -> Optional[str]:
        """A ``holdMatrix``, or a ``passMatrix``: what it passes, times what it sizes it by."""
        held = self._matrix(node, "inMatrix", comp)
        by = "1.0" if self.scene.type(node) == "holdMatrix" else self._scalar(node, "inScale", comp)
        if held is None or by is None or RigMatrix.number(by) == 1.0:
            return held if by is not None else None
        return RigMatrix.sum([(held or comp.identity(), by)])

    def _pinned(self, node: Node, comp: _Composition, index: str) -> Optional[str]:
        """The place *index* of a ``uvPin``: the frame its mesh carries there, turned to the axes
        it is told; of a ``proximityPin``: what it is given, as its mesh takes it along. Each out
        where the mesh's node stands where that is what it is given."""
        on, near = self.scene.pinned(node), self.scene.type(node) == "proximityPin"
        if on is None:
            return None
        at = self._matrix(node, f"inputMatrix[{index}]", comp) if near else self._scalars(node, [f"coordinate[{index}].coordinate{way}" for way in "UV"], comp)
        if at is None:
            return None
        if on["unsure"]:
            self.notices.append(
                f"{self.scene.name(node)} stands where faces of {self.scene.name(self.scene.above(on['mesh']))} meet: Maya follows the map "
                "of one of them it picks its own way, so it may stand turned another way about the surface's normal there."
            )
        mesh = comp.node(self._add(self.scene.above(on["mesh"])))
        said = {"map": on["map"], "split": on["split"]}
        if near:
            first = f"inverse({comp.node(self._add(self.scene.above(on['first'])))})" if on["first"] is not None else ""
            frame = RigMatrix.carry(" * ".join(filter(None, (at, first))) or comp.identity(), mesh, along=on["along"], **said)
        else:
            frame = " * ".join(filter(None, (comp.constant(on["turn"]), RigMatrix.pin(mesh, *at, **said))))
        return f"{frame} * {mesh}" if on["moved"] else frame

    def _summed(self, node: Node, comp: _Composition) -> Optional[str]:
        """A ``wtAddMatrix``, each matrix by its weight, a number, one worked out or keyed, or
        an ``addMatrix``, each whole. One of no weight is of the sum where something is wired in."""
        weighed, parts = self.scene.type(node) == "wtAddMatrix", []
        for index in self.scene.indices(node, "wtMatrix" if weighed else "matrixIn"):
            at = f"wtMatrix[{index}]."
            held = self._matrix(node, at + "matrixIn" if weighed else f"matrixIn[{index}]", comp)
            weight = self._scalar(node, at + "weightIn", comp) if weighed else "1.0"
            if held is None or weight is None:
                return None
            still = RigMatrix.number(weight)
            if still != 0.0 or self.scene.source(node, at + "matrixIn"):
                parts.append((held or comp.identity(), weight if still is None else repr(float(still))))
        return RigMatrix.sum(parts) if parts else None

    def _chosen(self, node: Node, comp: _Composition) -> Optional[str]:
        """A ``choice`` of matrices: the one it picks, else, where that is driven, from the first
        whole toward each other as it is picked."""
        picks, select = self.scene.indices(node, "input"), self._scalar(node, "selector", comp)
        if select is None or not picks:
            return None
        still = RigExpr.affine(select)
        if still is not None and not still[0]:
            at = int(RigExpr.MEANS["round"](still[2]))
            return self._matrix(node, f"input[{at}]", comp) if at in picks else None
        held = [self._matrix(node, f"input[{index}]", comp) for index in picks]
        if None in held:
            return None
        out = held[0] or comp.identity()
        for index, matrix in zip(picks[1:], held[1:]):
            out = RigMatrix.blend(out, matrix or comp.identity(), f"select(round({select}) == {index}, 1.0, 0.0)")
        return out

    def _composed(self, node: Node, comp: _Composition) -> Optional[str]:
        """A ``composeMatrix``: its numbers as they are driven. One that turns in another order
        than xyz, or in one that is driven, or shears, is the product Maya makes it of
        (:meth:`_factor`); a quaternion is the angles it makes. One that stands on a motion path
        is that place, a node of its own (:meth:`_on_path`), over the rest of it."""
        three = lambda name: self._scalars(node, [f"input{name}{axis}" for axis in "XYZ"], comp)  # noqa: E731
        if self.scene.source(node, "useEulerRotation"):
            return None
        path, turned = self._path_under(node)
        move, size, shear, order = ["0.0"] * 3 if path else three("Translate"), three("Scale"), three("Shear"), 0
        turns: List[str] = []
        if turned:
            turn = ["0.0"] * 3
        elif self.scene.get(node, "useEulerRotation"):
            turn, driven = three("Rotate"), self.scene.source(node, "inputRotateOrder")
            if driven:
                picked = self._scalar(node, "inputRotateOrder", comp)
                if picked is None or turn is None:
                    return None
                turns, turn = self._any_order(turn, picked), ["0.0"] * 3
            else:
                order = int(self.scene.get(node, "inputRotateOrder"))
        else:
            given = self._scalars(node, [f"inputQuat{axis}" for axis in "XYZW"], comp)
            said = [MaQuaternions.given("quatToEuler", f"outputRotate{axis}", 0, 0, "") for axis in "XYZ"]
            turn = given and [RigExpr.reduce(f"degrees({RigExpr.inlined(word, {f'inputQuat{a}': f'({n})' for a, n in zip('XYZW', given)})})") for word in said]
        if None in (move, size, shear, turn):
            return None
        sheared = [v for v in shear if RigMatrix.number(v) != 0.0]
        stands = self._on_path(path, node, turned) if path else ""
        if stands is None:
            return None
        if not sheared and not order and not turns and not path:
            return RigMatrix.compose(translate=move, rotate=turn, scale=size)
        factors = [self._factor(comp, scale=size)] if any(RigMatrix.number(v) != 1.0 for v in size) else []
        if sheared:
            factors.append(self._factor(comp, shear=shear))
        for axis in MaMatrix.ORDERS[order] if order else ():
            if RigMatrix.number(turn["xyz".index(axis)]) != 0.0:
                factors.append(self._factor(comp, rotate=[turn["xyz".index(axis)] if axis == at else "0.0" for at in "xyz"]))
        factors += turns
        stood = not order and not turns and (not path or any(RigMatrix.number(v) != 0.0 for v in turn))
        if stood or any(RigMatrix.number(v) != 0.0 for v in move) or not factors and not path:
            factors.append(self._factor(comp, translate=move, **({} if order else {"rotate": turn})))
        return " * ".join([*factors, *([comp.node(stands)] if stands else [])])

    @staticmethod
    def _factor(comp: _Composition, **said: Sequence[str]) -> str:
        """The matrix of the parts *said*, three numbers each: a constant where nothing drives them."""
        still = {part: [RigMatrix.number(number) for number in numbers] for part, numbers in said.items()}
        if any(None in numbers for numbers in still.values()):
            xy, xz, yz = said.get("shear", ("0.0",) * 3)
            return RigMatrix.rows(["1.0", "0.0", "0.0", xy, "1.0", "0.0", xz, yz, "1.0", *["0.0"] * 3]) if "shear" in said else RigMatrix.compose(**said)
        size, shear, turn, move = (still.get(part, [float(part == "scale")] * 3) for part in RigMatrix.PARTS)
        return comp.identity(MaMatrix.product(MaMatrix.scaling(size), MaMatrix.shearing(shear), MaMatrix.rotation([*map(math.radians, turn)]), MaMatrix.translation(move)))

    def _path_under(self, node: Node) -> Tuple[Optional[Node], bool]:
        """``(the motion path, whether it turns it too)`` the ``composeMatrix`` *node* stands on:
        the one its whole place is, axis by axis, and its angles, in the order that says them in."""
        scene = self.scene

        def given(into: str, outs: Sequence[str]) -> Optional[Node]:
            """The one node whose *outs* are what is wired into *into*, axis by axis."""
            ends = [scene.source(node, f"{into}{axis}") for axis in "XYZ"]
            return ends[0][0] if all(end and end[1] == out and scene.path(end[0]) == scene.path(ends[0][0]) for end, out in zip(ends, outs)) else None

        path, turner = given("inputTranslate", ("xCoordinate", "yCoordinate", "zCoordinate")), given("inputRotate", ("rotateX", "rotateY", "rotateZ"))
        if path is None or scene.type(path) != "motionPath":
            return None, False
        order = scene.source(node, "inputRotateOrder")
        alike = scene.path(order[0]) == scene.path(path) if order else scene.get(node, "inputRotateOrder") == scene.get(path, "rotateOrder")
        return path, turner is not None and scene.path(turner) == scene.path(path) and alike and bool(scene.get(node, "useEulerRotation"))

    def _past_ends(self, node: Node) -> Optional[Tuple[Node, Node, bool, List[List[float]], List[Node]]]:
        """``(the motion path, what stands on it, whether it turns it, how it goes on past each
        end, the driven keys that say so)`` where the ``multMatrix`` *node* is where a path is,
        its way gone on with past its ends (``MaRigBuilder._beyond``); None for any other."""
        scene = self.scene
        fed = [scene.source(node, f"matrixIn[{at}]") for at in (0, 1)]
        if scene.indices(node, "matrixIn") != [0, 1] or any(end is None or scene.type(end[0]) != "composeMatrix" for end in fed):
            return None
        (slid, _out), (stood, _out) = fed
        (path, turned), ways, curves = self._path_under(stood), [[0.0] * 3, [0.0] * 3], []
        if path is None or not scene.get(path, "fractionMode") or not scene.ins(slid):
            return None
        for into, (curve, _out) in scene.ins(slid).items():
            by = scene.source(curve, "input") if scene.type(curve) == "animCurveUL" else None
            keys = [key[:2] for key in scene.keys(curve)] if by == (path, "uValue") else []
            straight = keys and scene.keying(curve) == dict.fromkeys(("interp", "pre", "post"), "linear")
            if not straight or [place for place, _far in keys] != [-1.0, 0.0, 1.0, 2.0] or keys[1][1] or keys[2][1] or into[:-1] != "inputTranslate":
                return None
            ways[0]["XYZ".index(into[-1])], ways[1]["XYZ".index(into[-1])] = keys[0][1], keys[3][1]
            curves.append(curve)
        return path, stood, turned, ways, curves

    def _on_path(self, path: Node, stood: Node, turned: bool, beyond: Sequence[Sequence[float]] = (), said: Sequence[str] = ()) -> Optional[str]:
        """The id of what stands on the motion *path*, *turned* by it or not, and going on
        *beyond* its ends as *said* by what is of these names: a ``derived`` node,
        named as the first that does (*stood*), whose ``transform/path`` record says where.
        ``None`` where the path has no curve."""
        stands, curve = (self.scene.path(path), "motionPath", turned, bool(beyond)), self.scene.source(path, "geometryPath")
        if curve is None:
            return None
        if stands not in self._points:
            named = "#" + self.scene.name(stood).rsplit("|", 1)[-1]
            self._points[stands] = derived = next(name for name in (named, *(f"{named}_{at}" for at in range(2, len(self._points) + 3))) if name not in self._nodes)
            self._nodes[derived] = {"id": derived, "kind": "derived"}
            self._read_path(path, curve, None, derived, turned, beyond, said)
        return self._points[stands]

    @staticmethod
    def _any_order(turn: Sequence[str], order: str) -> List[str]:
        """The three factors of a turn by the angles *turn* in whichever *order* a number says
        (Maya's, its nearest whole): each about one axis, the one that order has first, second
        or last, so by the one angle and none about the others."""
        whole = f"round({order})"
        later = lambda near, far: f"select({whole} < 3, ({whole} + {near}) % 3, ({whole} + {far}) % 3)"  # noqa: E731
        slots = (f"{whole} % 3", later(1, 2), later(2, 1))  # xyz yzx zxy, then xzy yxz zyx
        return [RigMatrix.compose(rotate=[f"select({slot} == {axis}, {angle}, 0.0)" for axis, angle in enumerate(turn)]) for slot in slots]

    def _rowed(self, node: Node, comp: _Composition) -> Optional[str]:
        """A ``fourByFourMatrix``, where its fourth column is a place's: that of a curve whose
        frame it holds (:meth:`_framed`), else its twelve numbers."""
        if not all(self._still(node, f"in{row}3", float(row == 3)) for row in range(4)):
            return None
        framed = self._framed(node, comp)
        if framed is not None:
            return framed
        numbers = self._scalars(node, [f"in{row}{column}" for row in range(4) for column in range(3)], comp)
        return numbers and RigMatrix.rows(numbers)

    def _framed(self, node: Node, comp: _Composition) -> Optional[str]:
        """The place of a curve the ``fourByFourMatrix`` *node* holds: its way, its normal and the
        cross of the two (a ``vectorProduct``) a row each, in any order, over where it is. ``None``
        for any other."""
        scene, crossed = self.scene, []

        def given(held: Node, plugs: Sequence[str]) -> Tuple[Optional[Node], str]:
            """The node whose three numbers of one name are wired into *plugs*, and that name."""
            ends = [scene.source(held, plug) for plug in plugs]
            alike = all(ends) and all(end[0] == ends[0][0] and end[1] == f"{ends[0][1][:-1]}{axis}" for end, axis in zip(ends, MaEval.AXES))
            return (ends[0][0], ends[0][1][:-1]) if alike else (None, "")

        def axis(by: Optional[Node], out: str) -> Tuple[Optional[Node], Sequence[float]]:
            """The place *out* of *by* is an axis of, and which."""
            part = self.CURVE_PARTS.get(out, "") if by is not None and scene.type(by) == "pointOnCurveInfo" else ""
            if part[:1] == "m":
                return by, [float(part[1] == way) for way in "xyz"]
            if by is None or scene.type(by) != "vectorProduct" or out != "output" or scene.get(by, "operation") != 2 or scene.source(by, "operation"):
                return None, ()
            (one, first), (two, second) = (axis(*given(by, [f"input{at}{way}" for way in MaEval.AXES])) for at in (1, 2))
            if one is None or one != two:
                return None, ()
            crossed.append(by)
            return one, MaMatrix.cross(first, second)

        point, out = given(node, [f"in3{column}" for column in range(3)])
        rows = [axis(*given(node, [f"in{row}{column}" for column in range(3)])) for row in range(3)] if out == "position" else []
        if not rows or any(by != point or not any(way) for by, way in rows):
            return None
        place = self._on_curve(point)
        if place is None:
            return None
        for by in crossed:
            comp.touched(self._from(by))
        turn = comp.constant([*(v for _by, way in rows for v in (*way, 0.0)), 0.0, 0.0, 0.0, 1.0])
        return " * ".join(filter(None, (turn, comp.node(place))))

    def _still(self, node: Node, attr: str, value: float) -> bool:
        """Whether *attr* holds *value*, and nothing drives it."""
        return self.scene.source(node, attr) is None and abs(float(self.scene.get(node, attr)) - value) <= self.UNSAID

    def _switched(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """How much a yes or no lets through: all or nothing."""
        held = self._scalar(node, attr, comp)
        if held is None or self.scene.source(node, attr) is None:
            return held and ("1.0" if self.scene.get(node, attr) else "0.0")
        return f"select(round({held}) == 0, 0.0, 1.0)"

    def _some_parts(self, node: Node, comp: _Composition) -> Optional[str]:
        """A ``pickMatrix``: from none toward its input whole, by each part it takes."""
        inner = self._matrix(node, "inputMatrix", comp)
        shares = {part: self._switched(node, f"use{part.capitalize()}", comp) for part in RigMatrix.PARTS}
        if inner is None or None in shares.values():
            return None
        return RigMatrix.blend(comp.identity(), inner or comp.identity(), "1.0", **shares)

    def _over_spaces(self, node: Node, enabled: str, comp: _Composition) -> Optional[Tuple[str, List[Tuple[str, str, str]], str]]:
        """``(input, targets, what stands after the whole)`` of a node that lays targets over an
        input, each target its plugs' start, its matrix and its weight (one that weighs nothing
        left out), as ``MaEval`` works it out; ``None`` where a part does not compose."""
        base, laid = self._matrix(node, "inputMatrix", comp), []
        pre, post = (self._matrix(node, f"{name}SpaceMatrix", comp) for name in ("pre", "post"))
        on, envelope = self._switched(node, "enable", comp), self._scalar(node, "envelope", comp)
        if None in (pre, post, base, on, envelope):
            return None
        envelope = RigExpr.reduce(f"clamp({envelope}, 0.0, 1.0)") if RigMatrix.number(envelope) is None else str(min(max(float(envelope.strip("()")), 0.0), 1.0))
        for index in self.scene.indices(node, "target"):
            at = f"target[{index}]."
            if self._still(node, at + "weight", 0.0) or self._still(node, at + enabled, 0.0):
                continue
            matrix = self._matrix(node, at + "targetMatrix", comp)
            shown, weight = self._switched(node, at + enabled, comp), self._scalar(node, at + "weight", comp)
            if None in (matrix, shown, weight):
                return None
            weight = RigExpr.reduce(" * ".join(f"({factor})" for factor in (weight, envelope, shown, on) if RigMatrix.number(factor) != 1.0) or "1.0")
            if RigMatrix.number(weight) != 0.0:
                laid.append((at, " * ".join(filter(None, (matrix, pre))), weight))
        return " * ".join(filter(None, (base, pre))), laid, post

    def _aimed(self, node: Node, comp: _Composition) -> Optional[str]:
        """An ``aimMatrix``, each attribute the word for it (``RigMatrix.AIM``); ``None``
        where one the expression holds still is driven."""
        inner = self._matrix(node, "inputMatrix", comp)
        said: Dict[str, Any] = {}
        ways: Dict[str, str] = {}
        for word, kind, _unsaid in RigMatrix.AIM if inner is not None else ():
            attr = MaEval.AIMING[word]
            if kind in ("matrix", "number"):
                said[word] = self._matrix(node, attr, comp) if kind == "matrix" else self._scalar(node, attr, comp)
                if said[word] is None:
                    return None
                continue
            if any(self.scene.source(node, name) for name in ((attr,) if isinstance(kind, tuple) else (attr, *(attr + a for a in "XYZ")))):
                along = None if isinstance(kind, tuple) else self._way_of(node, word, attr)
                if along is None:
                    return None
                said[word], ways[self.AIMED_BY[word][0]] = along[0], comp.node(along[1])
                continue
            value = self.scene.get(node, attr)
            said[word] = kind[int(value)] if isinstance(kind, tuple) else [float(v) for v in value]
        return None if inner is None else RigMatrix.aim(inner or comp.identity(), **{**said, **ways})

    #: The two directions an aim lies along (``align``): what each is told on the axes of, and which way it is taken.
    AIMED_BY = {"vector": ("to", "mode"), "up_vector": ("up", "up_mode")}

    def _way_of(self, node: Node, word: str, attr: str) -> Optional[Tuple[List[float], str]]:
        """``(the axis, the id of what it is one of)`` where the direction *attr* of the ``aimMatrix``
        *node* is the way of a curve at a place of it, or its normal there, and the aim lies along
        that; ``None`` for any other that is driven."""
        scene, into = self.scene, MaEval.AIMING
        ends, (on, mode) = [scene.source(node, f"{attr}{axis}") for axis in MaEval.AXES], self.AIMED_BY.get(word, ("", ""))
        if not on or None in ends or scene.type(ends[0][0]) != "pointOnCurveInfo" or self._matrix(node, into[on], _Composition()) != "" or not self._still(node, into[mode], 2.0):
            return None
        axis = {"tangent": 0, "normalizedTangent": 0, "normal": 1, "normalizedNormal": 1}.get(ends[0][1][:-1])
        place = self._on_curve(ends[0][0]) if axis is not None and self._three_of(node, attr, ends[0][0], ends[0][1][:-1]) else None
        return ([float(at == axis) for at in range(3)], place) if place is not None else None

    def _blended(self, node: Node, comp: _Composition) -> Optional[str]:
        """A ``blendMatrix``: from its input toward each target by its weight, each part by its
        own share of it."""
        held = self._over_spaces(node, "useMatrix", comp)
        if held is None:
            return None
        out, laid, post = held
        for at, matrix, weight in laid:
            shares = {part: self._scalar(node, f"{at}{part}Weight", comp) for part in RigMatrix.PARTS}
            if None in shares.values():
                return None
            out = RigMatrix.blend(out or comp.identity(), matrix or comp.identity(), weight, **shares)
        return " * ".join(filter(None, (out, post)))

    def _parented(self, node: Node, comp: _Composition) -> Optional[str]:
        """A ``parentMatrix``: the running mean of its targets, each by its offset, over what they
        leave of its input (``MaEval``), as blends toward each in turn."""
        held = self._over_spaces(node, "enableTarget", comp)
        if held is None:
            return None
        out, laid, post = held
        weights = [f"({weight})" for _at, _matrix, weight in laid]
        for index, (at, matrix, weight) in enumerate(laid):
            offset = self._matrix(node, at + "offsetMatrix", comp)
            if offset is None:
                return None
            toward, total = " * ".join(filter(None, (offset, matrix))), " + ".join(weights)
            if index + 1 == len(laid):  # all of them by now, and what they leave
                share = f"{weights[index]} / max({total}, 1.0)" if index else f"min({weight}, 1.0)"
            else:
                taken = f"max(1.0 - ({total}), 0.0) + {' + '.join(weights[: index + 1])}"
                share = f"select({taken} > 0.0, {weights[index]} / ({taken}), 0.0)"
            if all(RigMatrix.number(one) is not None for one in weights):
                share = comp.number(RigExpr.value(share, {}))
            whole = RigMatrix.number(share) == 1.0
            out = toward if whole else RigMatrix.blend(out or comp.identity(), toward or comp.identity(), share if RigMatrix.number(share) is not None else RigExpr.reduce(share))
        return " * ".join(filter(None, (out, post)))

    def _carried(self, node: Node, attr: str, point: Sequence[float]) -> Optional[str]:
        """The id of what stands where *point* is, carried through the matrix wired into
        *attr* (:meth:`_spot`)."""
        fed = self.scene.source(node, attr)
        return self._spot(fed, point, attr) if fed else None

    def _faced(self, fed: Optional[End], attr: str) -> str:
        """The id of what an up goes by, whose world, or what a network makes of some, the matrix
        *fed* to *attr* is: a node of the tree, or a ``derived`` one (:meth:`_spot`).

        Raises:
            RigRefusal: No record says how that matrix comes about, or it is none."""
        if fed and fed[1].startswith("worldMatrix") and self._dag(fed):
            return self._add(fed[0])
        stands = self._spot(fed, (0.0, 0.0, 0.0), attr) if fed else None
        if stands is None:
            raise RigRefusal("its up goes by a matrix no record says")
        return stands

    def _spot(self, fed: End, point: Sequence[float], attr: str) -> Optional[str]:
        """The id of what stands where *point* is, carried through the matrix *fed* gives: a
        node of the tree at the point it is held by (``rest.origin``), else a ``derived`` one
        (``#<node>``, of *attr* too where the point is off it) whose place a
        ``transform/matrix`` record states."""
        away = any(abs(v) > 1e-12 for v in point)
        if fed[1].startswith("worldMatrix") and self._dag(fed):
            held = self._add(fed[0])
            if math.dist(point, self._nodes[held]["rest"].get("origin") or (0.0, 0.0, 0.0)) <= 1e-9 * max(1.0, *map(abs, point)):
                return held
        stands = (self.scene.path(fed[0]), fed[1], tuple(point) if away else ())
        derived = self._points.get(stands)
        if derived is None:
            comp = _Composition()
            expr = self._matrix_of(*fed, comp)
            if expr is None:
                return None
            if away:
                moved = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, *point, 1.0]
                expr = " * ".join(filter(None, (comp.constant(moved), expr)))
            named = "#" + self.scene.name(fed[0]).rsplit("|", 1)[-1] + (f"_{attr}" if away else "")
            derived = next(name for name in (named, *(f"{named}_{at}" for at in range(2, len(self._points) + 3))) if name not in self._nodes)
            self._points[stands] = derived
            self._nodes[derived] = {"id": derived, "kind": "derived"}
            self._emit_matrix(derived, ("world",), expr, comp)
        return derived

    def _emit_matrix(self, node_id: str, channels: Sequence[str], expr: str, comp: _Composition, name: str = "") -> None:
        params: Dict[str, Any] = {"expr": expr or comp.identity()}
        read = list(dict.fromkeys(re.findall(r"\bk\d+\b", params["expr"])))  # numbered as they are met; one nothing says, left out
        if read:
            params["expr"] = re.sub(r"\bk\d+\b", lambda name: f"k{read.index(name[0])}", params["expr"])
            params["constants"] = [comp.constants[int(name[1:])] for name in read]
        self._emit("transform", "matrix", {"id": node_id, "channels": list(channels)}, comp.sources, params, comp.provenance, name)

    def _read_matrix(self, node: Node) -> None:
        """One ``transform/matrix`` for each ``offsetParentMatrix`` the network ends in; a node
        that ends elsewhere is read by what takes it, else opaque. A ``decomposeMatrix`` is a
        node's place (:meth:`_read_place`)."""
        if self.scene.type(node) == "decomposeMatrix":
            self._read_place(node)
            return
        out = self.MATRIX_OUT.get(self.scene.type(node), (None,))[0]
        if out is None:
            if self._from(node) not in self._told:  # else read already, as what takes it (a program's input)
                self._opaque(node, self._moves(node))
            return
        told = self._from(node) in self._told
        ends = [(plug, end) for plug, ends in self.scene.outs(node).items() if plug.split("[")[0] == out for end in ends]
        for plug, (there, attr) in ends:
            if attr != "offsetParentMatrix":
                continue
            moved = {"id": self._add(there), "channels": ["offset_parent"]}
            if told and any(record["target"] == moved for record in self._records):
                continue  # the last node of another app's constraints, whose record says it (:meth:`_read_stack`)
            comp = _Composition()
            expr = self._matrix_of(node, plug, comp)
            if expr is None:
                self._opaque(node, self._moves(node))
                return
            aside = self._set_aside(there, comp)
            expr = " * ".join(filter(None, (aside and f"inverse({aside})", expr)))
            placed = [each for _plug, (each, attr) in ends if attr == "offsetParentMatrix"]
            alone = [source.get("id") for source in comp.sources if source["role"] == expr]  # a derived node's place: named as that
            self._emit_matrix(moved["id"], moved["channels"], expr, comp, "" if alone and alone[0][:1] == "#" else self._called(node, placed, self.OFFSET_NAMED))

    def _sizes_aside(self, node: Node) -> bool:
        """Whether all *node* tells is the size its parent stands at, to joints that set that
        aside (``MaRigBuilder._size_aside``): how they take their parent, and no driver."""
        scene, ends = self.scene, [end for ends in self.scene.outs(node).values() for end in ends]
        if scene.type(node) == "multMatrix":
            return bool(ends) and all(attr == "inputMatrix" and scene.type(there) == "decomposeMatrix" and self._sizes_aside(there) for there, attr in ends)
        by = scene.source(node, "inputMatrix") if scene.type(node) == "decomposeMatrix" else None
        if not by or not ends or any(attr[:12] != "inverseScale" for _there, attr in ends):
            return False
        above = {scene.path(over) if over is not None else "" for over in (scene.above(there) for there, _attr in ends)}
        fed = [scene.source(by[0], f"matrixIn[{at}]") if scene.type(by[0]) == "multMatrix" else None for at in (0, 1)]
        return all(held and held[1] == attr and {scene.path(held[0])} == above for held, attr in zip(fed, ("matrix", "offsetParentMatrix")))

    def _set_aside(self, node: Node, comp: _Composition) -> str:
        """The size of what the joint *node* hangs under that it sets aside (Segment Scale
        Compensate), as a matrix: Maya takes it out of a joint's own place, beneath its offset
        parent matrix. ``""`` where it sets none aside, or one that is ever 1."""
        scene, above = self.scene, self.scene.above(node)
        held = scene.is_a(node, "joint") and scene.get(node, "segmentScaleCompensate") and scene.source(node, "inverseScale")
        if not held or above is None or scene.path(held[0]) != scene.path(above):
            return ""
        plays = [scene.source(above, "scale") or scene.source(above, f"scale{axis}") for axis in "XYZ"]
        sizes = [comp.plug(self._plug(above, f"scale{axis}")) if fed else repr(float(scene.get(above, f"scale{axis}"))) for axis, fed in zip("XYZ", plays)]
        return "" if {RigMatrix.number(size) for size in sizes} == {1.0} else f"compose(scale=({', '.join(sizes)}))"

    def _called(self, node: Node, placed: Iterable[Node], unnamed: str) -> str:
        """What a network is named: as *node*, its last, unless Maya named it (``multMatrix3``),
        or :class:`MaRigBuilder` did for want of a name (*unnamed*, after one of the nodes *placed*);
        and as it says it was (``MaText.GIVEN_NAME``) while that still stands after that node's
        own, which told it from another of the name."""
        name, after = self._named(node), [self.scene.name(each).rpartition("|")[2] for each in placed]
        given = self.scene.get(node, MaText.GIVEN_NAME) if self.scene.declared(node, MaText.GIVEN_NAME) else None
        if given and name in [MaText.named_after("{}_{}", each, given) for each in after]:
            return given
        own = re.escape(name[: name.rfind(":") + 1] + self.scene.type(node))  # numbered in its namespace
        return "" if re.fullmatch(rf"(?:{'|'.join((own, *map(re.escape, map(unnamed.format, after))))})\d*", name) else name

    def _gives_matrix(self, node: Node) -> bool:
        """Whether what the ``choice`` *node* picks, of any type, places a node."""
        return any(attr == "offsetParentMatrix" for _there, attr in self.scene.outs(node).get("output", ()))

    def _read_place(self, node: Node) -> None:
        """What the ``decomposeMatrix`` *node* gives straight to the tree (through unit
        conversions alone): the whole of a node's own matrix (:meth:`_wholly`), one
        ``transform/matrix`` that gives its four channels; else each part to a plug, a
        ``linear`` of that ``place`` (:meth:`_place`). A part another node reads is that node's
        operand, read with it; one that is no place leaves the node opaque, as :meth:`graph`
        does one that none read."""
        whole, own = [], list(self._wholly(node))
        for placed in own:
            comp = _Composition()
            expr = self._matrix(node, "inputMatrix", comp)
            if expr is not None:
                comp.touched(self._from(node))
                self._emit_matrix(self._add(placed), RigGraph.OWN, expr, comp, self._called(node, own, self.PLACE_NAMED))
                whole.append(placed)
        for out in list(self.scene.outs(node)):
            ends = [end for end in self._reaches(node, out) if end[0][0] not in whole]
            if not ends:
                continue
            comp = _Composition()
            if self._gives(node, out, comp) is None:
                if self._from(node) not in self._told:
                    self._opaque(node, self._moves(node))
                return
            for dest, factor in ends:
                self._tell("linear", dest, comp.sources, {"scale": factor, "offset": 0.0}, comp.provenance)

    #: Each output of a ``decomposeMatrix`` that is a number of a transform's own matrix, and the
    #: channel that says that number again.
    WHOLE = MappingProxyType({
        f"output{part.capitalize()}{'XYZ'[at]}": f"{part}{('XY', 'XZ', 'YZ')[at] if part == 'shear' else 'XYZ'[at]}" for part in RigGraph.OWN for at in range(3)
    })  # fmt: skip

    def _wholly(self, node: Node) -> List[Node]:
        """The nodes the ``decomposeMatrix`` *node* places whole: each of their channels is the
        number it gives for it, in their own turn order, and they stand by those alone
        (:meth:`by_channels`). Taken apart and put together so, its matrix is what they are,
        sheared or not. One whose channels something else reads as numbers is told by each."""
        scene, given = self.scene, {}
        for out, into in self.WHOLE.items():
            for there, attr in scene.outs(node).get(out, ()):
                if attr == into and scene.is_a(there, "transform"):
                    given.setdefault(scene.path(there), (there, set()))[1].add(attr)
        turned = scene.source(node, "inputRotateOrder") is None and scene.get(node, "inputRotateOrder")
        return [
            there for there, into in given.values()
            if len(into) == len(self.WHOLE) and turned == scene.get(there, "rotateOrder") and scene.source(there, "rotateOrder") is None and self.by_channels(there)
            and not any(attr in into and not scene.is_a(end, "constraint") for attr, ends in scene.outs(there).items() for end, _into in ends)
        ]  # fmt: skip

    def by_channels(self, node: Node) -> bool:
        """Whether *node* stands in what it hangs under by its ``translate``, ``rotate``, ``scale``
        and ``shear`` alone: nothing else of it turns, moves or sizes it, and it sets nothing of
        what it hangs under aside."""
        scene = self.scene
        aside = scene.is_a(node, "joint") and scene.get(node, "segmentScaleCompensate")
        others = [name for name in dict.fromkeys(sum(MaEval.PLACE, ())) if name not in RigGraph.OWN and (aside or name != "inverseScale") and scene.declared(node, name)]
        wired = [into for into in scene.ins(node) if into.startswith((*others, "offsetParentMatrix", "inheritsTransform"))]
        moved = any(abs(float(v) - (name == "inverseScale")) > self.UNSAID for name in others for v in scene.get(node, name))
        return not wired and not moved and bool(scene.get(node, "inheritsTransform")) and self._matrix(node, "offsetParentMatrix", _Composition()) == ""

    # ------------------------------------------------------------------ expressions
    def _read_expression(self, node: Node) -> None:
        """One ``expr`` for each plug of the tree it sets, where it only sets outputs in the
        grammar's words (:meth:`_read_plain`); else a ``program`` (:meth:`_read_program`: a
        loop, a vector, a local set again), which may be read with what reads it. What
        neither reads stays opaque, whole."""
        name = self.scene.name(node)
        if name in self._stacks:
            self._read_stack(node)
            return
        if self._programs.get(name):
            return
        self._programs[name] = ""  # none till its own words are looked at
        plain = self._read_plain(node)
        del self._programs[name]
        if not plain and not self._read_program(node):
            self._opaque(node, self._moves(node))

    # ------------------------------------------------------------------ another app's constraints
    def _stacks_of(self) -> Dict[str, Tuple[Node, List[Dict[str, Any]]]]:
        """``{its name: (the node they are on, the constraints)}`` of each node that keeps
        constraints of another app's (``MaEval.constraints_of``): an expression that still moves a node by
        them, and a ``network`` node still linked to the one they are on, which moves nothing."""
        scene, out = self.scene, {}
        for node in scene.every("network"):
            held = scene.values.constraints_of(node)
            on = scene.source(node, MaEval.KEPT_ON) if held is not None else None
            if on is not None:
                out[scene.name(node)] = on[0], held
        for node in scene.every("expression"):
            held, going = scene.values.constraints_of(node), [node]
            for into in ("in00", "matrixIn", "offsetParentMatrix"):
                going = [there for one in going for ends in scene.outs(one).values() for there, plug in ends if plug.split("[")[0] == into]
            if held is not None and going:
                out[scene.name(node)] = going[0], held
        return out

    def _number_kept(self, node: Node, role: str, called: str) -> str:
        """The attribute of *node* that holds the number of *role* of the constraints of another
        app's it keeps: what that input of an expression reads, whatever it is called, else the
        one *called* so (``MaEval.numbers_kept``)."""
        if self.scene.type(node) == "expression":
            fed = self.scene.source(node, f"input[{role[1:]}]")
            return fed[1] if fed is not None and fed[0] == node else ""
        return called if self.scene.declared(node, called) else ""

    def _is_kept(self, node: Node, attr: str) -> bool:
        """Whether *attr* of *node*, which keeps constraints of another app's, is a number of one of
        them (:meth:`_number_kept`): a plug of its own, told on the node they are on."""
        name = self.scene.name(node) if self._stacks else ""
        return name in self._stacks and (name, attr) in self._ends

    def _numbers_kept(self, node: Node, held: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """The sources that say each number of the constraints *held* that *node* keeps, how
        strongly each acts first: a number, keyed in time, or its plug, where a rig sets it or
        something beside them reads it (:meth:`_shared`)."""
        scene, out = self.scene, []
        for role, (called, word) in MaEval.numbers_kept(held).items():
            attr = self._number_kept(node, role, called)
            if attr and scene.source(node, attr) is not None and not self._keyed(node, attr):
                weight: Any = {"plug": self._plug(node, attr)}
            else:
                weight = self._shared(node, attr) if attr else scene.get(node, f"input[{role[1:]}]")
            stands = 1.0 if word == f"w{role[1:]}" else 0.0
            out.append({"role": role, "weight": stands if weight is None else weight if isinstance(weight, dict) else float(weight)})
        return out

    def _read_idle(self, node: Node) -> None:
        """One ``idle/stack`` for the constraints of another app's that move nothing the
        ``network`` node *node* keeps (``MaRigBuilder._build_idle``): each by its own words, how
        strongly it would act, and each node it reads that is still there."""
        scene, (owner, held) = self.scene, self._stacks[self.scene.name(node)]
        read = {f"T{at}": scene.source(node, f"{MaEval.KEPT_READS}[{at}]") for at in scene.indices(node, MaEval.KEPT_READS)}
        there = {role: end[0] for role, end in read.items() if end is not None}
        held = [
            {**{word: said for word, said in one.items() if word not in RigGraph.READS or said in there}, **({"targets": [of if of[0] in there else ["", *of[1:]] for of in one["targets"]]} if "targets" in one else {})}
            for one in held
        ]
        sources = [*self._numbers_kept(node, held), *({"role": role, "id": self._add(end)} for role, end in there.items())]
        name = self._named(node, f"{scene.name(owner).rpartition('|')[2]}_constraints_off1")
        self._emit("idle", "stack", {"id": self._add(owner)}, sources, {"constraints": held}, [self._from(node)], name)

    #: ``{what an input of a :meth:`_read_stack` is off: the attribute that holds the place it tells a part of}``.
    TELLS_PLACE = MappingProxyType({"decomposeMatrix": "inputMatrix", "pointMatrixMult": "inPoint", "rowFromMatrix": "matrix"})

    def _read_stack(self, node: Node) -> None:
        """One ``transform/stack`` for the constraints of another app's the expression *node*
        works out (``MaRigBuilder._build_stack``): each constraint by its own words, how
        strongly it acts, and each node it reads, by what its inputs are off (:attr:`TELLS_PLACE`).
        What the expression computes is theirs to say."""
        scene, (moved, held) = self.scene, self._stacks[self.scene.name(node)]
        sources, provenance = self._numbers_kept(node, held), [self._from(node)]
        said = {source["role"] for source in sources}
        for k in scene.indices(node, "input"):
            fed = self.scene.values.driver(node, f"input[{k}]") if f"I{k}" not in said else None  # a length, in another unit's file
            kind = scene.type(fed[0]) if fed is not None else None
            if kind not in self.TELLS_PLACE:
                continue
            spot, read = kind == "pointMatrixMult", scene.source(fed[0], self.TELLS_PLACE[kind])
            provenance.append(self._from(fed[0]))
            if read is not None and scene.type(read[0]) == "multMatrix":
                provenance.append(self._from(read[0]))
                factors = (scene.source(read[0], f"matrixIn[{i}]") for i in scene.indices(read[0], "matrixIn"))
                read = next((end for end in factors if end is not None), None)
            path, turned = self._path_under(read[0]) if read is not None and scene.type(read[0]) == "composeMatrix" else (None, False)
            placed = self._on_path(path, read[0], turned) if path is not None else self._add(read[0]) if read is not None and scene.is_a(read[0], "dagNode") else None
            if placed is None:
                continue
            own = {"own": True} if spot or read[1] == "matrix" else {}
            told = f"m{'xyzw'[int(scene.get(fed[0], 'input') or 0)]}" if kind == "rowFromMatrix" else "t" if spot else self.PARTS[fed[1][:-1]]
            sources.append({"measure": "place", "id": placed, **own, "part": told + fed[1][-1].lower(), "role": f"I{k}"})
        for rows, _in in scene.outs(node).get("output[0]", ()):  # the matrix its numbers are, and what takes that
            provenance += [self._from(rows), *(self._from(there) for there, _into in scene.outs(rows).get("output", ()))]
        name = self._named(node, f"{scene.name(moved).rpartition('|')[2]}_constraints1")
        self._emit("transform", "stack", {"id": self._add(moved), "channels": ["offset_parent"]}, sources, {"constraints": held}, list(dict.fromkeys(provenance)), name)

    # ------------------------------------------------------------------ programs
    #: What a ``decomposeMatrix`` gives, as the part of a ``place`` measure.
    PARTS = {"outputTranslate": "t", "outputRotate": "r", "outputScale": "s", "outputQuat": "q", "outputShear": "h"}

    def _read_program(self, node: Node) -> bool:
        """An expression its statements do not state as assignments (a loop, a local, a
        vector) as a ``program`` record (:class:`RigProgram`) on a node of its own, where
        :class:`MaExpression` reads it and each input is a plug of the tree, a number, a node's
        place in another's frame (a ``decomposeMatrix``), or what math gives (:meth:`_stepped`). Its outputs are its node's
        plugs ``O[k]``: one that ends in the tree is a ``linear`` record, and a network
        reading one composes it as an operand (:meth:`_of_expression`). False where it is
        none, and nothing is recorded. One already read, by what reads it, is not again."""
        name = self.scene.name(node)
        if name not in self._programs and name not in self._stacks:
            self._programs[name] = ""  # until it is one: what goes round to it is read by none
            if not self._record_program(node):
                del self._programs[name]
        return bool(self._programs.get(name))

    def _record_program(self, node: Node) -> bool:
        """:meth:`_read_program`, of one not read yet."""
        held = MaExpression.read(str(self.scene.get(node, "internalExpression") or ""))
        if held is None:
            return False
        tree, comp = ast.parse(held.program), _Composition()
        sources: List[Dict[str, Any]] = []
        numbers: Dict[int, float] = {}
        times: Dict[int, ast.expr] = {}
        units: Dict[int, Tuple[float, float]] = {}
        pace = float(self.scene.clock()["pace"])
        for k in RigProgram.inputs(held.program):
            fed = self.scene.source(node, f"input[{k}]")
            if fed is None:
                value = self.scene.get(node, f"input[{k}]")
                if not isinstance(value, (bool, int, float)):
                    return False
                numbers[k] = float(value)
                continue
            keyed = self._keyed(node, f"input[{k}]") if self.scene.type(fed[0]) == "animCurveTU" else None
            if keyed is not None:
                sources.append({"weight": keyed, "role": f"I{k}"})
                continue
            if self.scene.type(self._giver(fed)) == "time":
                alone = _Composition()
                said = self._gives(*fed, alone)
                if said is None or any("keys" in source for source in alone.sources):
                    return False
                times[k] = ast.parse(RigExpr.inlined(said, {source["role"]: "frame" for source in alone.sources}), mode="eval").body
                continue
            if self.scene.type(fed[0]) == "decomposeMatrix":
                source = self._spelled(*fed, comp)
            else:
                source, *units[k] = self._read_before(*fed, comp) or (None, 1.0, 0.0)
            if source is None:
                return False
            by = self._told_by(fed, (node, f"input[{k}]"))  # an angle wired straight in, in a file in radians
            if by != 1.0:
                units[k] = [by * number for number in units.get(k, (1.0, 0.0))]
            sources.append({**source, "role": f"I{k}"})

        class Said(ast.NodeTransformer):
            """An input nothing feeds as the number it holds, one the clock feeds as that, one
            in the unit it is wired in, and the clock itself in the frames told (a program's
            own, where one is no other's)."""

            def visit_Subscript(self, part: ast.Subscript) -> ast.AST:
                if part.value.id != "I":
                    return part
                k = part.slice.value
                if k in numbers:
                    return ast.Constant(numbers[k])
                scale, offset = units.get(k, (1.0, 0.0))
                said = times.get(k, part)
                said = ast.BinOp(said, ast.Mult(), ast.Constant(scale)) if scale != 1.0 else said
                return ast.BinOp(said, ast.Add(), ast.Constant(offset)) if offset else said

            def visit_Name(self, part: ast.Name) -> ast.AST:
                return ast.BinOp(part, ast.Div(), ast.Constant(pace)) if part.id == "frame" and pace != 1.0 else part

        units = {k: unit for k, unit in units.items() if tuple(unit) != (1.0, 0.0)}
        text = ast.unparse(Said().visit(tree)) if numbers or times or units or pace != 1.0 else held.program
        program = self._id(node)
        self._nodes[program] = {"id": program, "path": self.scene.path(node), "kind": RigNode.PROGRAM}
        self._held[program] = node
        self._programs[self.scene.name(node)] = program
        self._emit("channel", "program", f"{program}.O", sources, {"program": text}, [self._from(node), *comp.provenance])
        for k in RigProgram.outputs(text):
            for dest, factor in self._reaches(node, f"output[{k}]"):
                self._tell("linear", dest, [{"plug": f"{program}.O[{k}]", "role": "a"}], {"scale": factor, "offset": 0.0}, [self._from(node)])
        return True

    def _read_before(self, node: Node, attr: str, comp: _Composition) -> Optional[Tuple[Dict[str, Any], float, float]]:
        """:meth:`_single` of what *attr* of *node* gives a program: one source, through a key
        curve or not. Else an expression before it is a program too, which this one reads, and
        math a program of its own (:meth:`_stepped`)."""
        for apart in (False, True):
            alone = _Composition()
            alone.apart = apart
            read = self._single(node, attr, alone) or self._through_keys(node, attr, alone)
            if read is not None:
                comp.provenance += [entry for entry in alone.provenance if entry not in comp.provenance]
                return read
        steps = _Steps()
        steps.apart = True
        plug = self._stepped(node, attr, steps)
        return ({"plug": plug}, 1.0, 0.0) if plug else None

    def _single(self, node: Node, attr: str, comp: _Composition) -> Optional[Tuple[Dict[str, Any], float, float]]:
        """The one source *attr* of *node* is, what it is times there (another unit's) and what
        is added; ``None`` where it is worked out some other way."""
        said = self._gives(node, attr, comp)
        role, scale, offset = (RigExpr.affine(said) if said is not None else None) or ("", 0.0, 0.0)
        return next((({k: v for k, v in s.items() if k != "role"}, scale, offset) for s in comp.sources if s["role"] == role), None)

    def _through_keys(self, node: Node, attr: str, comp: _Composition) -> Optional[Tuple[Dict[str, Any], float, float]]:
        """:meth:`_single`, of one source read through a key curve, which that says as its ``keyed``."""
        expr, lifted = RigExpr.lifted(self._gives(node, attr, comp) or "0")
        given, (keys, over) = {source["role"]: source for source in comp.sources}, next(iter(lifted.values()), ("", "0"))
        fit, reads = RigExpr.affine(expr), RigExpr.affine(over)
        if len(lifted) != 1 or fit is None or fit[0] not in lifted or reads is None or reads[1] <= 0.0 or reads[0] not in given:
            return None
        curve = KeyCurve.from_dict(given[keys]["keys"]).with_times_mapped(1.0 / reads[1], -reads[2] / reads[1])
        return {**{word: value for word, value in given[reads[0]].items() if word != "role"}, "keyed": curve.to_dict()}, *fit[1:]

    def _place(self, node: Node, attr: str, comp: _Composition) -> Optional[Dict[str, Any]]:
        """A ``decomposeMatrix``'s part as a ``place`` measure (:meth:`_stands`): ``part`` is
        ``t``, ``r`` (degrees, in the node's ``inputRotateOrder``), ``s``, ``q`` or ``h`` (a
        shear) and the axis (``RigGraph.PLACE_PARTS``)."""
        place = self._stands(node, "inputMatrix", comp) if attr[:-1] in self.PARTS else None
        if place is None:
            return None
        part = self.PARTS[attr[:-1]] + attr[-1].lower()
        return {**place, "part": part, **({"order": MaMatrix.ORDERS[self.scene.get(node, "inputRotateOrder")]} if part[0] == "r" else {})}

    def _spelled(self, node: Node, attr: str, comp: _Composition) -> Optional[Dict[str, Any]]:
        """:meth:`_place`, one told by angles *node* picks with the ``half_turns`` of them, which
        :meth:`_ask_half_turns` tells (a quaternion is as its angles in xyz make it)."""
        place = self._place(node, attr, comp)
        if place is None or place["part"][0] != "r" and (place["part"][0] != "q" or self.scene.get(node, "inputRotateOrder")):
            return place
        return {**place, "half_turns": self._spells.setdefault(self.scene.path(node), (node, {}))[1]}

    def _stands(self, node: Node, into: str, comp: _Composition) -> Optional[Dict[str, Any]]:
        """The place the matrix wired into *into* of *node* is: where ``id`` stands in the
        frame of ``space`` (the world where none), from a node's ``worldMatrix`` alone or
        times another's ``worldInverseMatrix`` (a ``multMatrix``; its ``parentMatrix`` is
        what it hangs under). What no node's world says, a network does: ``id`` is then the
        derived node that stands there (:meth:`_carried`). A constant after them is
        the ``frame`` that is read in (a writer whose world stands another way up
        than the graph it wrote, ``MaRigBuilder._world_frame``), one before them stands
        ``within`` the node's own (a joint read on its bone's axes). ``None`` where the matrix is worked out some way the graph has no word for."""
        fed = self.scene.source(node, into)
        if fed is None:
            return None
        ends, framed, through = [(node, into, fed)], {}, []
        if self.scene.type(fed[0]) == "multMatrix" and fed[1] == "matrixSum":
            plugs = [f"matrixIn[{i}]" for i in self.scene.indices(fed[0], "matrixIn")]
            ends = [(fed[0], plug, self.scene.source(fed[0], plug)) for plug in plugs]
            for name, at in (("within", 0), ("frame", -1)):
                if len(ends) > 1 and ends[at][2] is None:
                    held = self.scene.get(fed[0], ends[at][1])
                    if not isinstance(held, (list, tuple)) or len(held) != 16:
                        return None
                    framed[name] = [float(v) for v in held]
                    del ends[at]
            through = [self._from(fed[0])]
        space = self._framing(ends[1][2]) if len(ends) == 2 else None
        if ends[0][2] is None or len(ends) > 2 or len(ends) == 2 and space is None:  # no node in another's frame
            ends, framed, through, space = [(node, into, fed)], {}, [], None
        holder, plug, world = ends[0]
        stands = self._framing(world, "worldMatrix", "parentMatrix")
        placed = self._add(stands[0]) if stands and stands[0] else self._carried(holder, plug, (0.0, 0.0, 0.0))
        if placed is None:
            return None
        for name in (*through, self._from(node)):
            comp.touched(name)
        return {"measure": "place", "id": placed, **({"space": self._add(space[0])} if space and space[0] else {}), **framed}

    def _framing(self, end: Optional[Tuple[Node, str]], own: str = "worldInverseMatrix", above: str = "parentInverseMatrix") -> Optional[Tuple[Optional[Node]]]:
        """The node whose world, or its inverse, the output *end* is: by *own* its own node's,
        by *above* what that one hangs under (none, the world) where no offset parent matrix of
        its own is between; ``None`` for any other output."""
        leaf = end[1].split("[")[0] if self._dag(end) else ""
        if leaf == above and self._matrix(end[0], "offsetParentMatrix", _Composition()) != "":
            return None
        return (end[0] if leaf == own else self.scene.above(end[0]),) if leaf in (own, above) else None

    def _of_expression(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """An output of an expression: of one that only sets outputs, what that output is
        (:meth:`_worded`), as a math node's is; of any other, and of each where *comp* keeps
        them ``apart``, its node's plug ``O[k]``, read as a program."""
        name, found, mark = self.scene.name(node), re.fullmatch(r"output\[(\d+)\]", attr), comp.mark()
        said = self._worded(node, attr, comp) if not self._programs.get(name) and not comp.apart else None
        if said is None and found and self._read_program(node):
            comp.back(mark)
            return comp.plug(f"{self._programs[name]}.O[{found.group(1)}]")
        return said

    def _worded(self, node: Node, attr: str, comp: _Composition) -> Optional[str]:
        """What an output of an expression is in the grammar's own words: the angles of a turn
        spelled another way (:meth:`_picked`), else what it is set to (:meth:`_plain`)."""
        found = re.fullmatch(r"output\[(\d+)\]", attr)
        picked = self._picked(node) if found else None
        if picked:
            place = self._place(picked[0], picked[1][int(found.group(1))], comp)
            return comp.measure(**place, pick=picked[2]) if place is not None else None
        return self._plain(node, int(found.group(1)), comp) if found else None

    def _picked(self, node: Node) -> Optional[Tuple[Node, List[str], str]]:
        """``(a decomposeMatrix, the attribute each output re-spells, by which pick)`` of an
        expression that tells its turn by another pick (``RigProgram.PICKS``): its text is what
        that pick is written as (``RigProgram.in_units``), each number read from that turn,
        and what it stands nearest, from the node's own. ``None`` for any other."""
        said, scene = MaExpression.read(str(self.scene.get(node, "internalExpression") or "")), self.scene
        for (part, pick), rule in RigProgram.PICKS.items() if said is not None else ():
            fed = [self.scene.values.driver(node, f"input[{k}]") for k in RigProgram.inputs(rule)]
            if not all(fed) or scene.type(fed[0][0]) != "decomposeMatrix":
                continue
            parts, by = fed[0][0], round(180.0 / math.pi, 12) if part == "r" else 1.0
            order = MaMatrix.ORDERS[int(scene.get(parts, "inputRotateOrder"))] if part == "r" else "xyzw"
            fed = [(*end[:2], round(end[2], 12)) for end in fed]
            attrs = [f"{next(name for name, kind in self.PARTS.items() if kind == part)}{axis.upper()}" for axis in order]
            wanted, reads = [(parts, attr, by) for attr in attrs], {}
            if pick == RigGraph.NEAR:
                own = self._own_angles(parts, order)
                if own is None:
                    continue
                wanted += [(own[0], f"rotate{axis}", by) for axis, _sign in own[1]]
                reads = {f"I{k}": (sign, 0.0) for k, (_axis, sign) in enumerate(own[1], len(attrs))}
            if fed == wanted and said.program == MaExpression.read(MaExpression.mel(RigProgram.in_units(rule, reads))).program:
                return parts, attrs, pick
        return None

    def _own_angles(self, parts: Node, order: str) -> Optional[Tuple[Node, List[Tuple[str, float]]]]:
        """``(the node whose place a ``decomposeMatrix`` *parts* reads, [(the axis, its
        sign)])``: the channel each angle of *order* is, in the frame the place is stated in
        within the node (one of its joints' other axes); ``None`` where it is none's."""
        place = self._place(parts, "outputRotateX", _Composition())
        node = place and self._held.get(place["id"])
        if not node:
            return None
        within = place.get("within") or MaMatrix.IDENTITY
        rows = [within[4 * "xyz".index(axis) :][:3] for axis in order]
        at = [max(range(3), key=lambda k: abs(row[k])) for row in rows]
        if any(abs(abs(row[k]) - 1.0) > 1e-6 for row, k in zip(rows, at)):
            return None
        return node, [("XYZ"[k], math.copysign(1.0, row[k])) for row, k in zip(rows, at)]

    def _plain(self, node: Node, k: int, comp: _Composition) -> Optional[str]:
        """What output *k* of an expression is in the grammar, where the expression only
        sets outputs, each from its inputs in words the grammar has: its MEL as
        :class:`MaExpression` reads it, those words as ``RigExpr.from_python`` reads a
        driver's (a ``fmod`` or MEL's ``%`` the remainder, a ``pow`` the power, a choice a
        ``select``), each input what is wired into it, the clock by its own words
        (:meth:`_timed`). ``None`` where it is more (:meth:`MaExpression.outputs`), or would
        come to more than :attr:`LONGEST`: a program's."""
        name = self.scene.name(node)
        if name not in self._plains:
            self._plains[name] = self._outputs(node)
        stated = (self._plains[name] or {}).get(k)
        if stated is None:
            return None
        words = {part.id for part in ast.walk(stated) if isinstance(part, ast.Name)}
        inputs = sorted((word for word in words if re.fullmatch(r"_i\d+", word)), key=lambda held: int(held[2:]))
        times = [word for word in RigProgram.CLOCK if word in words]
        said = RigExpr.from_python(ast.unparse(stated), [*inputs, *times])
        if said is None:
            return None
        held = {one: self._scalar(node, f"input[{one[2:]}]", comp) for one in inputs}
        held.update({word: self._timed(word, comp) for word in times})
        if None in held.values() or self._outgrown(said, held):
            return None
        told = RigExpr.inlined(said, held)
        # As it is typed, but where a wire brings in a number of its own (another unit's).
        return told if all(held[one].isidentifier() for one in inputs) else RigExpr.reduce(told)

    def _timed(self, word: str, comp: _Composition) -> str:
        """What an expression's *word* for the clock (``RigProgram.CLOCK``) is of the frame
        told: ``frame`` one of the file's own, ``time`` a second."""
        clock = self.scene.clock()
        by = float(clock["pace"] if word == "frame" else clock["fps"])
        return self._now(comp) if by == 1.0 else f"({self._now(comp)} / {comp.number(by)})"

    def _outputs(self, node: Node) -> Optional[Dict[int, ast.AST]]:
        """What each output of the expression *node* is set to (:meth:`MaExpression.outputs`)."""
        held = MaExpression.read(str(self.scene.get(node, "internalExpression") or ""))
        return held and held.outputs()

    def _read_plain(self, node: Node) -> bool:
        """One ``expr`` for each plug of the tree an expression that only sets outputs
        reaches (:meth:`_plain`); one that feeds only others is read as their operand.
        False where an output of it is more than the grammar says, and nothing is recorded."""
        stated = []
        for out in list(self.scene.outs(node)):
            comp = _Composition()
            expr = self._gives(node, out, comp)
            if expr is None:
                return False
            stated.extend((dest, factor, expr, comp) for dest, factor in self._reaches(node, out))
        for dest, factor, expr, comp in stated:
            scaled = expr if abs(factor - 1.0) < 1e-12 else RigExpr.reduce(f"({expr}) * {comp.number(factor)}")
            self._tell("expr", dest, comp.sources, {"expr": scaled}, comp.provenance)
        return bool(self.scene.outs(node))

    def told_as(self, end: Optional[End]) -> Optional[str]:
        """What *end*, an output of an expression, is in the grammar; ``None`` for anything else."""
        return self._worded(*end, _Composition()) if end and self.scene.type(end[0]) == "expression" else None

    # ------------------------------------------------------------------ plain wires
    def _scalar_channel(self, attr: str) -> bool:
        """Whether *attr* is one number of a transform's own: an axis of its move, turn
        or size, an end of what holds that, or its visibility (what shows a control)."""
        channel = self.CHANNELS.get(attr, "")
        return "." in channel or channel == "visibility"

    def _wires(self) -> List[Tuple[End, End, float]]:
        """``(what it sets, what it reads, times what)`` of each plain wire: a channel of a
        transform, or an attribute that crosses by its name on one or on what it draws
        (:meth:`_crosses`), read from another's number, a constraint's own among them, or from the clock, with no more than
        a unit conversion between; or a transform's ``offsetParentMatrix``, read from where
        another stands. No driver node sits on one, so no census finds it. What a follicle
        works out is its rivet's (:attr:`MaRivet.LAST`), told there whole."""
        out = []
        for node, reads in self._drawn_with():
            for attr in self.scene.outs(reads):
                if self._kind(reads, attr) not in self.SCALARS:
                    continue
                if reads is not node and not self._crosses(reads, attr) and (self.scene.type(reads) in MaRivet.LAST or not self.scene.computed(reads, attr)):
                    continue
                out += [((there, into), (reads, attr), factor) for (there, into), factor in self._reaches(reads, attr) if self._takes(there, into)]
            fed = self._dag(self.scene.source(node, self.STACKED)) if reads is node else None
            if fed and fed[1].split("[")[0] in self.PLACES:
                out.append(((node, self.STACKED), fed, 1.0))
        said = dict.fromkeys(held for kind in (*MaEval.RECORDED, *MaEval.DIALS, "pairBlend") for held in self.scene.kinds(kind))
        stacks = (node for name in self._stacks for node in self.scene.named(name))
        for node in (*(node for kind in said for node in self.scene.every(kind)), *stacks):  # a weight, a solve's blend
            for attr in self.scene.outs(node):
                handles = self.scene.type(node) == "ikHandle" and attr in self.DIALS
                if handles or (self.scene.declared(node, attr) or {}).get("own") or self._holds_off(node, attr) or self._is_dial(node, attr):
                    held = self._plugged((node, attr)) or (node, attr)
                    out += [((there, into), held, factor) for (there, into), factor in self._reaches(node, attr) if there != node and self._takes(there, into)]
        for name, attr in self._ends:  # a weight another reads
            for node in self.scene.named(name) if self._ends[name, attr][0][0] is not None else ():
                if attr in self.scene.outs(node) and self._weighed((node, attr)) is not None:
                    out += [((there, into), (node, attr), factor) for (there, into), factor in self._reaches(node, attr) if self._takes(there, into)]
        for clock in self.scene.every("time"):
            if not self.scene.ins(clock) or self.scene.warp() is not None:
                out += [((there, into), (clock, "outTime"), factor) for (there, into), factor in self._reaches(clock, "outTime") if self._takes(there, into)]
        return out

    #: What moves a transform from where its own channels stand it.
    STACKED = "offsetParentMatrix"

    def _is_moved(self, node: Node) -> bool:
        """Whether *node* is a transform a rig's records move: any but those a record is read from."""
        return self.scene.is_a(node, "transform") and not any(self.scene.is_a(node, kind) for kind in MaEval.RECORDED)

    def _drawn_with(self) -> Iterable[Tuple[Node, Node]]:
        """``(the transform, it or a shape it draws)`` of each a rig's records move."""
        for node in (node for kind in self.scene.kinds("transform") for node in self.scene.every(kind) if self._is_moved(node)):
            yield node, node
            path = self.scene.path(node)
            yield from ((node, shape) for shape in self.scene.below(node, "shape") if self.scene.path(self.scene.above(shape)) == path)

    def _takes(self, node: Node, attr: str) -> bool:
        """Whether what sets *attr* of *node* is a rig's to say: a channel, an attribute a
        person gave it or that crosses by its name, a plug past the tree (:meth:`_past`), a
        number a record names (:meth:`_is_dial`). No rig says the material a strand of hair wears."""
        if attr.startswith("aiCurveShader"):
            return False
        if self._past(node, attr) or self._crosses(node, attr) or self._is_dial(node, attr):
            return True
        own = self._scalar_channel(attr) or (self.scene.declared(node, attr) or {}).get("own")
        return bool(own) and self._is_moved(node)

    def _read_wire(self, dest: End, source: End, factor: float) -> None:
        wire = f"wire:{self.scene.name(dest[0])}.{dest[1]}"
        if dest[1] == self.STACKED:
            comp = _Composition()
            expr = self._matrix_of(*source, comp)
            comp.touched(wire)
            self._emit_matrix(self._add(dest[0]), ("offset_parent",), expr or "", comp)
            return
        comp = _Composition()
        read = self._gives(*source, comp)
        if read == "a":
            self._tell("linear", dest, comp.sources, {"scale": factor, "offset": 0.0}, [wire])
        elif read is not None and (self.scene.type(source[0]) == "time" or self._is_past(*source)):  # through its warp, or what drives it
            scaled = read if abs(factor - 1.0) < 1e-12 else f"{read} * {comp.number(factor)}"
            self._tell("expr", dest, comp.sources, {"expr": scaled}, [wire])
        else:
            self._opaque(source[0], [dest[0]])

    def _unworded(self, worded: Iterable[str], wires: Iterable[Tuple[End, End, float]]) -> Dict[str, List[Node]]:
        """``{type: its nodes}`` of every other node that sets what a rig says (:meth:`_takes`),
        past what only passes a number on (:attr:`PASSES`): found from what it sets, so that a
        type no reader is for (none of *worded*), and one of a Maya to come, is said to move
        it. A key is motion, no rig, and a plain wire (*wires*) is read."""
        scene, worded, out = self.scene, frozenset(worded), {}
        told = lambda node, attr: self._ends_told(node, attr) or (scene.path(node), attr)  # noqa: E731
        plain = {told(*dest) for dest, _source, _factor in wires}  # a color's parts past the tree, fed alike, are one
        plugs = [(holds, attr) for _node, holds in self._drawn_with() for attr in scene.ins(holds)]
        plugs += [(node, attr) for name, attr in self._ends for node in scene.named(name) if attr in scene.ins(node)]
        dials = dict.fromkeys(held for kind in ("constraint", *MaEval.DIALS, "pairBlend") for held in scene.kinds(kind))
        plugs += [(node, attr) for kind in dials for node in scene.every(kind) for attr in scene.ins(node) if self._is_dial(node, attr)]
        for holds, attr in plugs:
            parts = (scene.declared(holds, attr) or {}).get("children") or (attr,)
            parts = [part for part in parts if (scene.declared(holds, part) or {}).get("type") != "message"]  # it names a node, and moves nothing
            said = next((part for part in (attr, *parts) if part == self.STACKED or self._takes(holds, part)), None)
            if said is None or any(told(holds, part) in plain for part in parts):
                continue
            going, seen = [end for end in (scene.source(holds, part) for part in parts) if end], set()
            while going:
                by, plug = going.pop()
                kind, name = scene.type(by), scene.path(by)
                if name in seen or self._weighed((by, plug)) is not None:
                    continue
                seen.add(name)
                if kind in self.PASSES:  # by the values it takes in: how it mixes them (a share, an order) is the mix's to say
                    going += [end for plug, end in scene.ins(by).items() if plug.startswith("in")]
                elif kind not in worded and not MaEval.is_motion(kind):
                    if name not in self._sets_of:
                        self._sets_of[name] = []
                        out.setdefault(kind, []).append(by)
                    self._sets_of[name].append((holds, said))
        return out

    def _read_motion_path(self, node: Node) -> None:
        ends = {self.scene.path(there): there for ends in self.scene.outs(node).values() for there, _into in ends}
        stood = [name for name, there in ends.items() if self.scene.type(there) == "composeMatrix" and self._path_under(there)[0] is not None]
        for name in stood:  # the driven keys its place past its ends is are read with it (:meth:`_past_ends`)
            for there, _into in (end for outs in self.scene.outs(ends[name]).values() for end in outs):
                beyond = self._past_ends(there) if self.scene.type(there) == "multMatrix" else None
                self._fits.update(self._from(curve) for curve in (beyond[4] if beyond else ()))
        moved, curve = self._moves(node, stood), self.scene.source(node, "geometryPath")
        if stood and not moved:
            return  # what stands on it is read with what takes that (:meth:`_on_path`)
        if not moved or not curve:
            self._opaque(node, moved)
            return
        for driven in moved:
            try:
                self._read_path(node, curve, driven)
            except RigRefusal:
                self._opaque(node, [driven])

    def _read_path(self, node: Node, curve: End, driven: Optional[Node], stands: str = "", turned: bool = True, beyond: Sequence[Sequence[float]] = (), said: Sequence[str] = ()) -> None:
        """What the motion path *node* down *curve* does for *driven*, one of those it moves.
        Maya gives a node its place there by its own channels (``own``), so one told in what *driven*
        hangs under (:meth:`_put_under`) is one of the world's curve and the world's up. With no
        node, for the derived one of the id *stands*, *turned* by it or not, and gone on *beyond*
        its ends by the nodes *said*: its world.

        Raises:
            RigRefusal: *driven* takes it mixed, or layered over, as no record says."""
        scene, through = self.scene, []
        world = driven is not None and self._put_under(curve[0], "transform", driven) and scene.source(curve[0], "inputGeometry")
        if world:
            through.append(self._from(curve[0]))
            curve = world
        sources = [{"id": self._add(scene.above(curve[0]) if scene.is_a(curve[0], "shape") else curve[0]), "role": "curve"}]
        turns = turned if driven is None else any(end and end[0] == node for end in (self._given_to(driven, f"rotate{axis}") for axis in "XYZ"))
        follow = bool(scene.get(node, "follow")) and turns
        channels = ["world"] if driven is None else ["translate", "rotate"] if follow else ["translate"]
        mixed = {} if driven is None else self._ridden_so(node, driven, channels)
        laps = self._laps(node)
        own = driven is not None and not world and self._takes_of(driven) is not None
        params: Dict[str, Any] = {"u": self._shared(node, "laps" if laps else "uValue"), "follow": follow, **({"own": True} if own else {}), **({"laps": True} if laps else {}), **({"beyond": [list(way) for way in beyond]} if beyond else {})}
        through += [*said, *([self._from(laps)] if laps else [])]
        rolls: List[Dict[str, Any]] = []
        words = scene.values.constraints_of(node)
        if words:
            params["constraints"] = words
        if not scene.get(node, "fractionMode"):  # ``u`` counts the curve's own spans, not a share of its length
            params["parametric"] = scene.curve(curve[0]).get("breaks") or [0.0, 1.0]
        if follow:
            turn = (0.0, 0.0, 0.0) if driven is None else scene.get(driven, "rotateAxis")
            own = MaMatrix.inverse(MaMatrix.rotation([math.radians(float(v)) for v in turn]))
            for name, attr, turned in (("front_axis", "frontAxis", "inverseFront"), ("up_axis", "upAxis", "inverseUp")):
                sign = -1.0 if scene.get(node, turned) else 1.0
                axis = [sign * (at == scene.get(node, attr)) for at in range(3)]
                params[name] = [round(v, 9) + 0.0 for v in MaMatrix.vector(axis, own)]
            if scene.get(node, "bank"):
                params["bank"] = {name: self._shared(node, attr) for name, attr in (("scale", "bankScale"), ("limit", "bankLimit"))}
                by = MaMatrix.sized(scene.world(scene.above(driven))) if world else 1.0  # one over a length, which is the world's here
                if abs(by - 1.0) > 1e-9 and not RigGraph.is_plug(scale := params["bank"]["scale"]):
                    params["bank"]["scale"] = {"keys": KeyCurve.from_dict(scale["keys"]).with_values_mapped(by, 0.0).to_dict()} if RigGraph.is_keyed(scale) else scale * by
            along = self._twisted_along(node)
            rolls = [self._from(scene.source(node, "frontTwist")[0])] if along else []
            twist = {way: self._shared(node, f"{way}Twist") for way in ("front", "up", "side")[bool(along) :]}
            if words and words[0].get("rolls") and not RigGraph.is_plug(twist.get("front")):  # the other app's own way rolls it so
                way, front = -1.0 if scene.get(node, "inverseFront") else 1.0, twist.pop("front")
                twist["roll"] = {"keys": KeyCurve.from_dict(front["keys"]).with_values_mapped(way, 0.0).to_dict()} if RigGraph.is_keyed(front) else front * way
            twist = {**({"along": along} if along else {}), **{way: turn for way, turn in twist.items() if isinstance(turn, dict) or abs(turn) > 1e-6}}
            if twist:
                params["twist"] = twist
            mode, by = scene.get(node, "worldUpType"), scene.source(node, "worldUpMatrix")
            up = [float(v) for v in scene.get(node, "worldUpVector")]
            still = self._still_up(node, mode, by)
            if world and by and mode in (1, 2):  # as the world has it, before it is told in there
                if self._put_under(node, "worldUpMatrix", driven):
                    mode, by = 3, None
                elif scene.type(by[0]) == "multMatrix" and self._put_under(by[0], "matrixIn[1]", driven):
                    through.append(self._from(by[0]))
                    whole, by = by[0], scene.source(by[0], "matrixIn[0]")
                    still = None if by else {"kind": "point", "at": [round(float(v), 9) + 0.0 for v in scene.get(whole, "matrixIn[0]")[12:15]]}
            if mode in (1, 2) and by:
                sources.append({"id": self._faced(by, "worldUpMatrix"), "role": "up"})
                params["up_ref"] = {"kind": "object", "role": "up"} if mode == 1 else {"kind": "object_axis", "role": "up", "axis": up}
            else:  # 0 the scene's, 3 a vector, 4 the curve's own normal
                params["up_ref"] = still or ({"kind": "normal"} if mode == 4 else {"kind": "axis", "vector": up if mode == 3 else self._up()})
        params.update(mixed)
        placed = [] if driven is None else [self._from(add) for add in (self._past_pivot(node, driven, axis) for axis in "XYZ") if add]
        self._fits.update((*placed, *([self._from(laps)] if laps else ())))
        self._emit(
            "transform", "path", {"id": stands or self._add(driven), "channels": channels}, sources, params,
            [self._from(node), *through, *rolls, *placed], self._named(node, "motionPath1"),
        )  # fmt: skip
        self._turns += [(node, self._records[-1])] if "rotate" in channels else []

    def _laps(self, node: Node) -> Optional[Node]:
        """The driven key that has the motion path *node* go round its way again past an end, as
        many times as its own ``laps`` counts (``MaRigBuilder._lapped``); None where none does."""
        scene, by = self.scene, self.scene.source(node, "uValue")
        if by is None or scene.type(by[0]) != "animCurveUU" or scene.source(by[0], "input") != (node, "laps") or not scene.get(node, "fractionMode"):
            return None
        alike = scene.keying(by[0]) == {"interp": "linear", "pre": "cycle", "post": "cycle"} and [key[:2] for key in scene.keys(by[0])] == [[0.0, 0.0], [1.0, 1.0]]
        return by[0] if alike else None

    def _twisted_along(self, node: Node) -> List[List[float]]:
        """How far the motion path *node* twists what is on it by where on it that is, a driven
        key of its front twist over its own place: ``[[place, degrees about the way it runs],
        ...]``; none where anything else does, or it is no straight run between two of its keys."""
        by = self.scene.source(node, "frontTwist")
        fed = by and self.scene.type(by[0]) == "animCurveUA" and self.scene.source(by[0], "input")
        if not fed or fed != (node, "uValue") or not self.scene.get(node, "fractionMode"):
            return []
        if self.scene.keying(by[0]) != {"interp": "linear", "pre": "constant", "post": "constant"}:
            return []
        way = -1.0 if self.scene.get(node, "inverseFront") else 1.0
        return [[float(place), round(float(turn) * way, 9) + 0.0] for place, turn, *_slopes in self.scene.keys(by[0])]

    def _paths_own(self, node: Node, attr: str) -> bool:
        """Whether what sets *attr* of *node* is a part of how that motion path runs, and said with it: how
        it goes round again (:meth:`_laps`), how it twists by where on it (:meth:`_twisted_along`)."""
        return self.scene.type(node) == "motionPath" and bool(attr == "uValue" and self._laps(node) or attr == "frontTwist" and self._twisted_along(node))

    def _put_under(self, node: Node, attr: str, driven: Node) -> bool:
        """Whether the matrix *attr* of *node* is the inverse of what *driven* hangs under: what
        tells a thing of the world in there."""
        by, above = self.scene.source(node, attr), self.scene.above(driven)
        return bool(by and above is not None and by[0] == above and by[1].split("[")[0] == "worldInverseMatrix")

    def _past_pivot(self, path: Node, driven: Node, axis: str) -> Optional[Node]:
        """The node Maya puts between the motion *path* and one axis of what it moves
        (``MaEval.ridden``); ``None`` where none does just that."""
        plug = f"translate{axis}"
        fed = self._given_to(driven, plug)
        rides = self.scene.values.ridden(driven, plug, fed)
        return fed[0] if rides and rides[0] == path and fed[0] != path else None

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
        named = self._named(node)
        named = "" if re.fullmatch(r"skinCluster\d*", named) else named  # Maya's own: the target's stands
        for owner, shape in owners:
            kind = self.scene.type(shape)
            params: Dict[str, Any] = {"geometry": self.GEOMETRY.get(kind, kind)}
            if self.GEOMETRY.get(kind) == "curve":
                params.update(self._binding(held, owner, shape))
            self._emit("points", "skin", {"id": self._add(owner), "points": "all"}, [dict(s) for s in sources], params, [self._from(node)], named)

    def _read_cluster(self, node: Node) -> None:
        """The ``points/skin`` of each curve *node* and the clusters beside it carry as one skin
        would (``MaScene.clusters``), said once: what a spline's controls move it by. Its
        ``clusters`` name each, and say whether its handle is a locator too."""
        for shape, held in self.scene.clusters(node):
            owner = self.scene.above(shape)
            if not held:
                self._opaque(node, [owner])
            elif held["clusters"][0] == node:
                sources = [{"id": self._add(joint), "role": "influence"} for joint in held["joints"]]
                named = [{"name": self.scene.name(one), "locator": drawn} for one, drawn in zip(held["clusters"], held["locators"])]
                params = {"geometry": "curve", "clusters": named, **self._binding(held, owner, shape)}
                self._emit("points", "skin", {"id": self._add(owner), "points": "all"}, sources, params, [self._from(one) for one in held["clusters"]])

    def _read_character(self, skeleton: Node) -> None:
        """A HumanIK character: one ``transform/character`` record. Its target is each joint
        the solve moves, with the word HumanIK names its role with (``parts``); its sources
        are each role's control and effector, read whole, and each joint it names and does
        not move (its reference); its params the character's name, its definition as HumanIK
        states it (the stance it took the character in, its limits), the solver's settings
        and whether its controls are in HumanIK's keying groups. What the scene holds of it
        (each joint's frames, each effector's reach) the scene states each way. Every node
        of its network is said with it; a network wanting a part (no character, no control
        rig) is a solve the graph has no word for."""
        network = self._network(skeleton)
        held = {kind: [node for node in network if self.scene.type(node) == kind] for kind in ("HIKCharacterNode", "HIKFK2State", "HIKEffector2State", "HIKProperty2State")}
        if not all(held[kind] for kind in ("HIKCharacterNode", "HIKFK2State")):
            self._opaque(skeleton, self._moves(skeleton), [node for node in network if node is not skeleton])
            return
        character = held["HIKCharacterNode"][0]
        moved = {self.scene.name(end): end for ends in self.scene.outs(skeleton).values() for end, _attr in ends}
        roles = self._roles(character, "")
        chain = [(role, node) for role, node in roles.items() if self.scene.name(node) in moved]
        if not chain:  # its joints are moved some other way (keyed in its place): it moves nothing
            self._opaque(skeleton, self._moves(skeleton), [node for node in network if node is not skeleton])
            return
        sources = [{"id": self._add(node), "role": "joint", "part": role} for role, node in roles.items() if self.scene.name(node) not in moved]
        members = []
        for role in ("control", "effector"):
            kind, tail = self.CHARACTER_PARTS[role]
            for state in held[kind]:
                for part, node in self._roles(state, tail).items():
                    sources.append({"id": self._add(node), "role": role, "part": part})
                    members.append(node)
        keying = {self.scene.name(end): end for node in members for ends in self.scene.outs(node).values() for end, _attr in ends if self.scene.type(end) == "keyingGroup"}
        params: Dict[str, Any] = {"name": self.scene.name(character), "definition": self._own(character), "keying": bool(keying)}
        if held["HIKProperty2State"]:
            params["settings"] = self._own(held["HIKProperty2State"][0])
        solves = self._solves(skeleton, params.get("settings", {}))
        if solves:
            params["solves"] = solves
        target = {"chain": [self._add(node) for _role, node in chain], "parts": [role for role, _node in chain], "channels": ["translate", "rotate", "scale"]}
        told = [self._from(node) for node in [*network, *keying.values()]]
        self._emit("transform", "character", target, sources, params, told)

    def _solves(self, skeleton: Node, settings: Mapping[str, Any]) -> List[Dict[str, Any]]:
        """Each part of the character *skeleton* solves that an effector turns over the
        file's frames, reaching whole or part way, and whose solve is stated under the solver's
        *settings* (``MaHumanIk.PROGRAM``), as a program: the hips (``MaHumanIkHips``), the spine
        (``MaHumanIkSpine``), each limb (``MaHumanIkLimb``), the joints a chain's end's
        effector turns (``MaHumanIkEnd``), then each part's joints that bend one way where no
        other program turns them (``MaHumanIkHinges``: a knee, an elbow, a hand's or a foot's
        digits). Each ``{"part": the role it is named for, "program", "tables", "sources":
        each input as a record's source, "writes": the plug each output sets}``.
        A builder with HumanIK's own solver needs none of it; one without builds each, so
        the part moves live. None where the scene is not one worked out from its text."""
        from pythontk.file_utils.ma_file.ma_humanik import MaHumanIk
        from pythontk.file_utils.ma_file.ma_humanik_hinges import MaHumanIkHinges

        values = getattr(self.scene, "values", None)
        if values is None or getattr(values, "scene", None) is None:
            return []
        hik = MaHumanIk(values, skeleton)
        if not hik.controls or hik.definition is None or hik.state is None:
            return []
        first, last = self.scene.span()
        was, reaching = values.frame, {name: [] for name in hik.effectors}
        try:
            for step in range(int(last - first) + 1):
                values.go(first + step)
                for name in hik.effectors:
                    reach, turn = hik._reach(name)
                    reaching[name].append((reach, turn, hik._number(hik.state, f"{name}Pull")))
        finally:
            values.go(was)
        how = MaHumanIk.driven_by(list(hik.joints), list(hik.controls), reaching, settings)
        by = {name: tuple(any(step[k] for step in steps) for k in (0, 1)) for name, steps in reaching.items()}
        role_of = {id(joint): role for role, joint in hik.joints.items()}

        def turns(program: Any) -> List[str]:
            return [role_of.get(id(joint), "") for joint, _plug in program.writes] if program is not None else []

        programs = [program for program in hik._programs({name: moves for name, moves in by.items() if any(moves)}) if turns(program) and all(how.get(role) == MaHumanIk.PROGRAM for role in turns(program))]
        taken = {role for program in programs for role in turns(program)}
        for part, roles in MaHumanIk.hinged(list(hik.joints), list(hik.controls)).items():  # a hinge another program does not turn
            hinged = [role for role in roles if how.get(role) == MaHumanIk.PROGRAM and role not in taken]
            programs.append(MaHumanIkHinges.of(hik, part, hinged))
        solves = []
        for program in programs:
            if program is None:
                continue
            sources = []
            for k, read in enumerate(program.inputs):
                if read.get("measure") == "place":
                    source = {"measure": "place", "id": self._add(read["node"]), **({"space": self._add(read["space"])} if read["space"] is not None else {}), "part": read["part"]}
                else:
                    self._declare(read["node"], read["plug"])
                    source = {"plug": self._plug(read["node"], read["plug"])}
                sources.append({**source, "role": f"I{k}"})
            writes = [self._plug(joint, plug) for joint, plug in program.writes]
            solves.append({"part": program.part, "program": program.text, "tables": program.tables, "sources": sources, "writes": writes})
        return solves

    def _network(self, node: Node) -> List[Node]:
        """*node* and every HumanIK node it is wired to through HumanIK's own (:attr:`SOLVERS`)."""
        found: Dict[str, Node] = {}
        going = [node]
        while going:
            one = going.pop()
            if self.scene.name(one) in found or self.scene.type(one) not in self.SOLVERS:
                continue
            found[self.scene.name(one)] = one
            going += [end for end, _attr in self.scene.ins(one).values()]
            going += [end for ends in self.scene.outs(one).values() for end, _attr in ends]
        return list(found.values())

    def _roles(self, node: Node, tail: str) -> Dict[str, Node]:
        """``{role: the scene node}`` wired into *node*'s plugs that end in *tail*, the role
        the plug's name without it: a character's ``Hips`` (``c_Hips.Character``), a
        state's ``HipsGX`` (``c_Ctrl_Hips.worldMatrix``)."""
        out: Dict[str, Node] = {}
        for attr, (end, _out) in self.scene.ins(node).items():
            if attr.endswith(tail) and self.scene.is_a(end, "dagNode"):
                out[attr[: len(attr) - len(tail)] if tail else attr] = end
        return out

    def _own(self, node: Node) -> Dict[str, Any]:
        """What *node* is set to of its own (:meth:`MaTextScene.stated`), its plain values."""
        return {attr: value for attr, value in self.scene.stated(node).items() if isinstance(value, (bool, int, float))}

    def _binding(self, held: Dict[str, Any], owner: Node, shape: Node) -> Dict[str, Any]:
        """What a skinned CURVE's motion is made of, which no carrier ships: ``cv = sum(w *
        rest * geom * bind * the joint's world)``, the same blended as dual quaternions, or a part of each."""
        joints, drawn = range(len(held["joints"])), self.scene.curve(shape)
        # A point that repeats one goes as that does, whatever is said of itself.
        points = MaCurveShape.going(len(drawn.get("cvs") or ()), drawn.get("degree", 0), 2 * (drawn.get("form") == "periodic")).tolist()
        return {
            "weights": [[float(held["weights"].get(point, {}).get(which, 0.0)) for which in joints] for point in points if held["weights"]],
            "bind": held["binds"],
            "rest_points": self.scene.curve(shape, before=True).get("cvs") or [],
            "geom_matrix": held["geom"],
            "method": self.SKINNING[held["method"]],
            **({"blends": [float(held["mixed"].get(point, 0.0)) for point in points]} if held["method"] == self.SKINNING.index("weightBlended") else {}),
        }


class MaRigReading(_MaRigReadingInternal):
    """A Maya scene's rig as a ``RigGraph`` document (plain data).

    Parameters:
        scene: The scene.
        ends: The plugs past the scene's tree a rig may set, which the reading names as
            it is told: ``{(a node's name, its attribute): (the graph's node it is of,
            its channel there)}``. A map's gain is one (``MaMaterials.gains``): the
            node a plain ``{"id", "path", "kind": "material"}``, the channel
            ``<channel>.gain``. A scale and an offset may follow, where the number times the
            scale, plus the offset, is the channel's; and a list of such ends, where one
            attribute is more than one node's (a placement two materials share). What sets
            one is a record like any other, and the node that holds it is no driver.
        bound: Where a node stood when it was bound (a skin's bind pose, a character's
            stance), as ``scene.world`` gives a world; ``None`` where nothing bound it. A
            joint it names rests there (each node's ``rest``, schema 12.4); without it,
            every node rests as it stands.
        origin: The point of a node, in its own frame, that another app holds it by: the one it
            turns and sizes about (``MaNodes.origin``), where a landing stands it there. The
            node's ``rest.origin``, which a builder takes back out of where that app's node
            stands, and the point a distance to the node is measured to; ``None`` for a node
            held where its matrix is.
        crosses: Whether an attribute of a transform, or of the shape it draws, crosses by its
            name (``MaNodes.crosses``): one a plain wire sets is a record then, and a shape's is
            its transform's plug ``drawn.<attribute>``. Without it, only an attribute added to
            a transform is.
        scaled: Of the ends, each whose number is what sets it times what more of the same node
            holds: ``{(the node's name, the channel): [each such plug]}`` (a weight, by its
            blend shape's envelope).

    Example:
        >>> data = MaRigReading(MaTextScene(MaText.load("O:/rig.ma"))).graph()
        >>> RigGraph.from_dict(data).coverage()["unaccounted"]
        0
    """

    #: The shapes a rig draws itself with: a transform that holds any other is content.
    DRAWN = frozenset(("nurbsCurve", "bezierCurve", "locator"))

    def census(self) -> Dict[str, List[Any]]:
        """``{type: its nodes}`` of every driver the scene has. A key curve is one only where
        something is wired into it; ``wire`` holds each plain wire, a driver with no node;
        of the ``network`` nodes, which drive nothing, those that keep constraints
        switched off (:meth:`_read_idle`); and each other type that sets a channel no reader
        is for (:meth:`_unworded`). Not what only tells a joint its parent's size (:meth:`_sizes_aside`)."""
        kinds = (*self.BLENDS, "geometryConstraint", *MaRivet.LAST, *MaEval.AIMS.values(), "poleVectorConstraint", "ikHandle", "motionPath", *self.CURVE_PLACES, "expression")
        out: Dict[str, List[Any]] = {}
        drives = {*self._stacks, *map(self.scene.name, self.scene.every("skinCluster"))}  # whatever number it holds too
        past = {name for name, _attr in self._ends} - drives  # what holds a plug past the tree is its owner's, no driver
        for kind in (*kinds, *self.DRIVEN_KEYS, *self.MATH, *self.MATRICES, "skinCluster", *self.SOLVERS):
            nodes = [node for node in self.scene.every(kind) if self.scene.name(node) not in past] if past else self.scene.every(kind)
            out[kind] = [n for n in nodes if self.scene.source(n, "input") and not self.scene.values.in_time(n)] if kind in self.DRIVEN_KEYS else nodes
        for kind in ("decomposeMatrix", "multMatrix"):
            out[kind] = [node for node in out[kind] if not self._sizes_aside(node)]
        out["cluster"] = [node for node in self.scene.every("cluster") if self.scene.clusters(node)]  # a mesh's is no part of a rig
        out["wire"] = self._wires()
        for kind, nodes in self._unworded((*out, "poleVectorConstraint"), out["wire"]).items():
            out.setdefault(kind, []).extend(nodes)
        out["network"] = [*out.get("network", ()), *(node for node in self.scene.every("network") if self.scene.name(node) in self._stacks)]
        return {kind: nodes for kind, nodes in out.items() if nodes}

    def graph(self) -> Dict[str, Any]:
        """The document: ``version``, ``source`` (with its ``census``, and the drivers that
        move nothing, ``inert``), ``nodes`` and ``records``. Every driver counted is in some
        record's ``provenance``. One that a fault nobody foresaw left unread is ``opaque``,
        ``unread`` its fault (``Containment``): what it moves is keyed, and the rest is a rig."""
        self.faults.left.clear()
        return self.faults.whole(self._read_graph)

    def _read_graph(self) -> Dict[str, Any]:
        """:meth:`graph`, read once from the start."""
        for held in (
            self.notices, self._nodes, self._held, self._records, self._inert, self._programs, self._plains, self._told, self._goals, self._fits, self._stepping, self._long,
            self._sets_of, self._points, self._asked, self._aims, self._numbers, self._turns, self._edges, self._spells,
        ):  # fmt: skip
            held.clear()
        census = self.census()
        readers = {
            **dict.fromkeys(self.BLENDS, self._read_blend),
            "geometryConstraint": self._read_surface,
            **dict.fromkeys(MaRivet.LAST, self._read_rivet),
            **dict.fromkeys(MaEval.AIMS.values(), self._read_aim),
            "ikHandle": self._read_ik,
            "motionPath": self._read_motion_path,
            "expression": self._read_expression,
            "network": self._read_idle,
            "skinCluster": self._read_skin,
            "cluster": self._read_cluster,
            **dict.fromkeys(self.DRIVEN_KEYS, self._read_driven_key),
            **dict.fromkeys(self.MATH, self._read_math),
            **dict.fromkeys(self.CURVE_PLACES, self._read_curve_place),
            **dict.fromkeys(self.MATRICES, self._read_matrix),
            "choice": lambda node: (self._read_matrix if self._gives_matrix(node) else self._read_math)(node),
            **dict.fromkeys(self.SOLVERS, lambda node: None),  # read with its character's
            self.CHARACTER: self._read_character,
        }
        for kind, nodes in census.items():
            if kind == "wire":
                for wire in nodes:
                    (node, attr), source, *_factor = wire
                    self._read_or_freeze(f"wire:{self.scene.name(node)}.{attr}", functools.partial(self._read_wire, *wire), source[0], functools.partial(self._moved_at, node, attr))
            elif kind != "poleVectorConstraint":  # read by the handle it serves
                for node in nodes:
                    unworded = self._sets_of.get(self.scene.path(node))
                    if unworded:
                        numbers = [plug for plug in unworded if self._weighed(plug) is not None or self._is_dial(*plug)]
                        self._freeze(node, [owner for plug in unworded for owner in (self._owners(*plug) if plug not in numbers else [held for held, *_unit in self._sets(*plug)])])
                    elif self._from(node) not in self._fits:  # a fitted chain's network is its handle's (:meth:`_fitted`)
                        self._read_or_freeze(self._from(node), functools.partial(readers[kind], node), node, functools.partial(self._moved_by, node))
        RigGraph.tell_lone(self._nodes, self._records, self._numbers)
        self._tell_looks()
        self._ask_half_turns()  # of what a look on told the side of, too
        self._tell_steps()
        # What is in no record by now drives something nobody read: a pole with no handle, a
        # math or matrix node whose network did not compose.
        told = {entry for record in self._records for entry in record["provenance"]}
        for kind in ("poleVectorConstraint", "motionPath", *self.DRIVEN_KEYS, *self.MATH, *self.MATRICES, *self.SOLVERS):
            for node in census.get(kind, ()):
                if self._from(node) not in told and self.scene.name(node) not in self._inert.get(kind, ()):
                    self._opaque(node, [self._driven_by(node)] if kind == "poleVectorConstraint" else self._moves(node))
        clock = self.scene.clock()
        counts = {kind: len(nodes) - len(self._inert.get(kind, ())) for kind, nodes in census.items()}
        return {
            "version": 1,
            "source": {
                "app": "maya",
                **{name: clock[name] for name in ("app_version", "up_axis", "time_unit", "fps", "frame_range")},
                "linear_unit": "cm",  # whatever the file is stated in (``MaEval.TOLD``)
                "angular_unit": "deg",
                "rest_frame": clock["now"],
                "census": {kind: count for kind, count in counts.items() if count > 0},
                "inert": dict(self._inert),
            },
            "nodes": list(self._nodes.values()),
            "records": list(self._records),
        }

    def plays(self, graph: Mapping[str, Any]) -> Callable[[Node, str], Optional[str]]:
        """What tells the part of *graph* a plug of a node is, where a record gives it by itself
        (``RigGraph.plays``); ``None`` of any other, and of one with keys of the node's own beneath
        what gives it (``MaEval.mixed``): a person's, which land beneath it."""
        said, values = RigGraph.from_dict(graph).plays(), self.scene.values

        def part(node: Node, attr: str) -> Optional[str]:
            if not said:
                return None
            mix = values.mixed(node, attr)
            if mix is not None and values.source(*mix) is not None:
                return None
            if attr in self.SHEARS:
                return said.get(f"{self._id(node)}.shear")
            above = next((channel for entry, channel, *_unit in self._past(node, attr) if entry is None), "")  # a number of what a node draws
            return said.get(f"{self._id(self.scene.above(node))}.{above}" if above else self._plug(node, attr))

        return part

    def section(self, frames: Sequence[float], graph: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """The rig (schema 15.3) of a file that samples *frames*: the ``graph``, its
        ``coverage``, and what a consumer holds its own build against: ``verify_samples``,
        where each node a record moves stands at each frame, and ``verify_axes``, its world
        axes there, with those of every node a record reads at the one the file stood at as it
        was saved, ``verify_stood``: what lands is measured there, where a node that stands
        still until its rig is built is where one that plays is; and
        ``verify_landed``, where its own channels stand each node otherwise there
        (``{node id: {"point", "axes"}}``: a key a solve takes part of over).

        Parameters:
            graph: The rig as this reading read it last (:meth:`graph`), where it was read
                already: it is not read again."""
        data = graph or self.graph()
        graph = RigGraph.from_dict(data)
        moved = sorted({node_id for record in graph.records for node_id in record.target_ids()})
        read = sorted({node_id for record in graph.records for node_id in (*record.node_ids(), *record.hung_ids(), *record.seen_ids())}.difference(moved))
        stood = {node_id for record in graph.records for node_id in record.stood_ids()}
        samples: Dict[str, Dict[str, List[float]]] = {}
        axes: Dict[str, Dict[str, List[List[float]]]] = {}
        landed: Dict[str, Dict[str, Any]] = {}
        now = float(self.scene.clock()["now"])
        try:
            for frame, looked in {**self._looks(graph, frames), now: None}.items():
                self.scene.go(frame)
                held = [(node_id, self._held.get(node_id)) for node_id in (moved if looked is None else looked) + (read if frame == now else [])]
                held = [(node_id, node) for node_id, node in held if node is not None and self.scene.is_a(node, "transform") and self.scene.stood(node)]
                for node_id, node in held:
                    # Another handle than a spline's is snapped to its chain's end while its solve takes no
                    # share, which no record says: what holds it stands it where its channels do.
                    snapped = self.scene.type(node) == "ikHandle" and node_id not in stood
                    world = [float(v) for v in (self.scene.landed([node])[0] if snapped else self.scene.world(node))]
                    if node_id not in read:
                        samples.setdefault(node_id, {})[str(frame)] = world[12:15]
                    axes.setdefault(node_id, {})[str(frame)] = [world[0:3], world[4:7], world[8:11]]
                if frame == now:  # where a landing stands each: its own channels
                    for (node_id, node), own in zip(held, self.scene.landed([node for _id, node in held])):
                        if self.scene.type(node) == "ikHandle" and node_id not in stood:  # it lands where it plays
                            own = self.scene.world(node)
                        point, turn = [float(v) for v in own[12:15]], [[float(v) for v in own[at : at + 3]] for at in (0, 4, 8)]
                        if RigLanding.elsewhere((point, turn), (samples.get(node_id, {}).get(str(frame), point), axes[node_id][str(frame)])):
                            landed[node_id] = {"point": point, "axes": turn}
        finally:
            self.scene.go(now)
        return {"graph": data, "coverage": graph.coverage(), "verify_samples": samples, "verify_axes": axes, "verify_landed": landed, "verify_stood": now}

    def _looks(self, graph: RigGraph, frames: Sequence[float]) -> Dict[float, Optional[List[str]]]:
        """``{frame: the nodes to sample there}``: every one a record moves (None) at each of
        *frames*, and between them what a record of a keyed strength moves, where that is
        keyed (``RigGraph.keyed_times``); an IK of limited joints or a spline chain, where
        its goal, or its curve's end, may be out of reach, past which each app bends it its own
        way (``MaTextScene.strained``); a node whose turn a record gives and limits of its own hold, where they
        hold it back the most (``MaTextScene.held_back``); an aim, where it points as nothing says how what it
        turns stands, which each app turns by a rule of its own (``MaTextScene.unsteered``); and a turn
        read angle by angle, where only the last digit of Maya's math says how it is spelled (:meth:`_half_turned`)."""
        looks: Dict[float, Optional[List[str]]] = dict.fromkeys(frames)
        first, last = min(frames), max(frames)
        aims = {entry: record.id for record in graph.records if record.op == "aim" for entry in record.provenance if entry in self._aims}
        unsteered = dict(zip(aims.values(), self.scene.unsteered([self._aims[entry] for entry in aims], first, last)))
        turned = {node_id: self._held.get(node_id) for record in graph.records if record.op not in ("ik", "spline_ik") for node_id in record.turned_ids()}
        turned = {node_id: node for node_id, node in turned.items() if node is not None and self.scene.is_a(node, "transform")}
        held_back = dict(zip(turned, self.scene.held_back(list(turned.values()), first, last)))
        solved = [record for record in graph.records if record.op in ("ik", "spline_ik")]
        strained = dict(zip((record.id for record in solved), self.scene.strained([self._held[record.target["chain"][0]] for record in solved], first, last)))
        for record in graph.records:
            edges = sorted(self._edges.get(record.id, {}).items())
            named = [frame for (_f, before), (frame, here), (_g, after) in zip([(0.0, ""), *edges], edges, [*edges[1:], (0.0, "")]) if here and not before == here == after]
            for frame in (*(float(round(time)) for time in (*graph.keyed_times(record), *strained.get(record.id, ()), *named)), *unsteered.get(record.id, ()), *(at for node_id in record.target_ids() for at in held_back.get(node_id, ()))):
                if first < frame < last and looks.get(frame, ()) is not None:
                    looks[frame] = sorted({*looks.get(frame, ()), *record.target_ids()})
        return looks

    def machinery(self, roots: Iterable[Node], graph: Optional[Dict[str, Any]] = None, rebuilt: bool = False) -> Dict[str, str]:
        """The apparatus a rig is worked with, which a bake leaves with nothing to do:
        ``{path: kind}`` (``RigMachinery.classify``, which decides).

        What holds any other shape than a rig draws itself with is content, and so is what a
        skin of content hangs on. The rig is what *graph* names, every constraint and IK node,
        and every control a ``controller`` tag names.

        Parameters:
            roots: The nodes to tell of, with what hangs under them.
            graph: The scene's rig, where it was read already (:meth:`graph`).
            rebuilt: Name only Maya's own constraint and IK nodes (:attr:`FOLDED`): where
                the rig is rebuilt the other app holds those as constraints of what they
                drive, and every node a person made arrives as authored, a handle the graph
                names among them.
        """
        scene, graph = self.scene, graph or self.graph()
        held = dict(self._under(roots))
        nodes = {path: self._kind_of(node) for path, node in held.items() if scene.is_a(node, "transform")}
        stays: List[Node] = []
        for cluster in scene.every("skinCluster"):
            skin = scene.skin(cluster)
            if any(scene.type(shape) not in self.DRAWN for shape in skin["geometry"]):
                stays += skin["joints"]
        rig: List[Node] = [node for kind in self.apparatus_types() for node in scene.every(kind)]
        for tag in scene.every("controller"):
            control = scene.source(tag, "controllerObject")
            rig += [control[0]] if control else []
        named = {node["path"] for node in graph["nodes"] if node.get("path")}
        seeds = {path for path, node in held.items() if node in rig or scene.path(node) in named}
        kinds = RigMachinery.classify(nodes, seeds=seeds, protected=[path for path, node in held.items() if node in stays])
        if rebuilt:
            lands = {path for path, node in held.items() if scene.type(node) == "ikHandle" and scene.path(node) in named}
            kinds = {path: kind for path, kind in kinds.items() if kind in self.FOLDED and path not in lands}
        return kinds

    #: The kinds of apparatus that are Maya's own node for what the other app holds as a
    #: constraint of the node it drives: where the rig is rebuilt, they are all that goes.
    FOLDED = ("constraint", "ik")

    @classmethod
    def apparatus_types(cls) -> Tuple[str, ...]:
        """The node types of a rig's apparatus: Maya's own node for what the other app holds
        as a constraint or an IK of the node it drives, which a rig record states and writes
        back, never where it landed."""
        return (*cls.BLENDS, "geometryConstraint", *MaEval.AIMS.values(), "poleVectorConstraint", "ikHandle", "ikEffector")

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

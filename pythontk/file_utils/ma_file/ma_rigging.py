# !/usr/bin/python
# coding=utf-8
"""A rig built in the text of a ``.ma``: constraints, IK handles, drivers (``MaRigBuilder``)."""

import ast
import contextlib
import copy
import dataclasses
import json
import math
import re
from typing import Any, Callable, Collection, Dict, Iterable, Iterator, List, Mapping, Optional, Protocol, Sequence, Set, Tuple, Union, runtime_checkable

from pythontk.core_utils.engines.rig_graph.rig_capability import RigCapability
from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr
from pythontk.core_utils.engines.rig_graph.rig_matrix import RigMatrix
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph, RigNode, RigRefusal
from pythontk.core_utils.engines.rig_graph.rig_ops import RigOp
from pythontk.core_utils.engines.rig_graph.rig_plan import RigPlanner
from pythontk.core_utils.engines.rig_graph.rig_program import RigProgram
from pythontk.core_utils.engines.rig_graph.rig_transfer import RigTransfer
from pythontk.core_utils.engines.rig_graph.rig_report import ReportEntry
from pythontk.core_utils.engines.rig_graph.rig_verify import AXIS_REACH_M, RigVerify
from pythontk.file_utils.ma_file.ma_cameras import MaCameras
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_expression import MaExpression
from pythontk.file_utils.ma_file.ma_functions import MaFunctions
from pythontk.file_utils.ma_file.ma_humanik import MaHumanIk
from pythontk.file_utils.ma_file.ma_ik import MaIk
from pythontk.file_utils.ma_file.ma_layers import MaLayers
from pythontk.file_utils.ma_file.ma_lights import MaLights
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_nodes import MaNodes
from pythontk.file_utils.ma_file.ma_parts import MaParts
from pythontk.file_utils.ma_file.ma_ramp import MaStops
from pythontk.file_utils.ma_file.ma_reach import MaReach
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_deform_numbers import MaDeformNumbers
from pythontk.file_utils.ma_file.ma_shape_weights import MaShapeWeights
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaMesh
from pythontk.file_utils.ma_file.ma_rivets import MaNurbsRivet, MaRivet
from pythontk.file_utils.ma_file.ma_surface import MaSurface
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.usd.layers import UsdLayers
from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.key_curve import KeyCurve


@runtime_checkable
class MaChannels(Protocol):
    """How the file holds a channel the graph names: the attribute, and what its value in
    the file is of the graph's (``file = graph * scale + offset``, the file's own units: a
    length in its unit, an angle in degrees). A writer that placed the nodes itself gives
    its own (one that measured how it wrote each); :class:`PureMaChannels` reads the
    graph's units."""

    def held(self, node: MaNode, channel: str) -> Optional[Tuple[str, float, float]]:
        """``(attribute, scale, offset)``; ``None`` where no one attribute holds it."""

    def near(self, attr: str) -> float:
        """Less than this, in the file's units, an offset of *attr* that math of the graph undoes leaves
        none: what the other app's precision keeps of a node's rest."""

    def limited(self, node: MaNode, channel: str) -> Optional[Tuple[str, float, float]]:
        """:meth:`held`, of a *channel* as limits of *node*'s own hold it: one of a turn the other
        app holds by no angles is still limited by some."""

    def along(self, node: MaNode, channel: str) -> Optional[Tuple[Sequence[float], float, float]]:
        """``(a way of length 1, scale, offset)``: what *node*'s translate holds along that way,
        where the three of it hold a *channel* that no one does (a place told in axes at a
        slant to those *node* hangs in); ``None`` where they do not."""

    def length(self, space: Optional[MaNode] = None) -> float:
        """What a length the graph states between two points is in the file's unit: one
        measured in the world, or in the frame of *space*, as a node under it holds its
        translate (a writer that put the unit into a frame's size holds it as it is)."""

    def axes(self, node: MaNode) -> Optional[Sequence[Sequence[float]]]:
        """How *node*'s own axes stand from the graph's node's: the file's axes are the
        graph's times this 3 x 3 turn (a joint's frame, where a bone's is not Maya's);
        ``None`` where they are the same."""

    def size(self, node: MaNode) -> Sequence[float]:
        """How large *node* stands, along its own axes, where the graph's node stands at no
        size: one the other app has no place for (a bone's rest holds none, so a joint bound
        at a size is drawn from there). Three ones where the two are as large."""

    def origin(self, node: MaNode) -> Sequence[float]:
        """The point of *node*, in its own frame and the file's unit, where the graph's node
        stands: the pivot of a node the other app holds by the point it turns about. Three
        zeros where the two stand at one place."""

    def weight_plugs(self, node: MaNode, weight: str) -> Sequence[Tuple[MaNode, str]]:
        """Each ``(blend shape, attribute)`` the file holds *weight* of the mesh *node* draws in:
        a shape several nodes wear, each with deformers of its own, has a blend shape for each.
        None where the mesh's own says it (:meth:`MaRigBuilder._weighed`)."""

    def deform_plugs(self, node: MaNode, word: str) -> Optional[Sequence[Tuple[MaNode, str, float, float]]]:
        """Each ``(deformer, attribute, a scale, an offset)`` the file holds the number *word*
        (``MaDeformNumbers.word``) of what deforms the mesh *node* draws in, its value the
        graph's times the one and the other more. Empty where the mesh's own deformer of that
        name says it (:meth:`MaRigBuilder._deformed`); ``None`` where the mesh is stated by the
        points that deformer gives, so nothing is left to drive."""

    def own_place(self, node: MaNode) -> Optional[Tuple[Sequence[float], Sequence[float], Sequence[float]]]:
        """``(translate, rotate, scale)`` the file would state *node* by were its own
        channels alone to place it, in the file's units (a turn in degrees): what a node
        a solver places holds beneath what the solver gives. ``None`` where the file
        states it so already."""

    def rests(self, node: MaNode) -> Mapping[str, Sequence[float]]:
        """What another app's node says of its constraint's rest by Maya's own names
        (``MaNodes.rests_apart``), in Maya's units: one its own channels could not hold."""

    def sets_aside(self, node: MaNode) -> bool:
        """Whether the joint *node*, which sets its parent's size aside, does so with all the
        size that one stands at, not its ``scale`` alone as Maya's own wire has it: what else
        sizes it there is the file's word for what sizes it in the graph's scene."""

    def world(self, node: Optional[MaNode] = None) -> Sequence[float]:
        """The graph's world as the file's: 16 numbers, a row after another, a point of the
        graph's world (a row) times them the file's, its axes and its unit both (a host
        that stands Z up, stating its file Y up, turns the one onto the other here); or, of a
        *node* that hangs under nothing in the file, the axes and the unit of what the graph hangs it
        in, where that is none of the file's nodes (an armature)."""


class PureMaChannels:
    """Each channel as its name says, in the units the graph states (``source``)."""

    def __init__(self, source: Optional[Mapping[str, Any]] = None):
        """
        Parameters:
            source: The graph's ``source``: its ``linear_unit`` (centimeters where none)
                and its ``angular_unit`` (degrees where none).

        Raises:
            ValueError: A ``linear_unit`` the length table (``MathUtils.LENGTH_UNIT_FACTORS``)
                does not hold.
        """
        source = source or {}
        unit = source.get("linear_unit") or "cm"
        meters = MathUtils.metres_per_unit(unit)
        if meters is None:
            raise ValueError(f"the graph states its lengths in {unit!r}, a unit the length table does not hold")
        self._length = meters * 100.0  # in centimeters, what ``MaEval`` works in
        self._angle = _MaRigBuilderInternal._degrees_in(source)

    def held(self, node: MaNode, channel: str) -> Optional[Tuple[str, float, float]]:
        kind = channel.partition(".")[0]
        factor = self._length if kind == "translate" else self._angle if kind == "rotate" else 1.0
        return _MaRigBuilderInternal.CHANNELS.get(channel, channel), factor, 0.0

    def near(self, attr: str) -> float:
        return 0.0  # it states each as the graph does

    def limited(self, node: MaNode, channel: str) -> Optional[Tuple[str, float, float]]:
        return self.held(node, channel)  # by the same angles

    def along(self, node: MaNode, channel: str) -> Optional[Tuple[Sequence[float], float, float]]:
        return None  # one attribute holds each

    def length(self, space: Optional[MaNode] = None) -> float:
        return self._length  # every frame is the graph's, in the file's unit

    def axes(self, node: MaNode) -> Optional[Sequence[Sequence[float]]]:
        return None  # every node's axes are the graph's

    def size(self, node: MaNode) -> Sequence[float]:
        return (1.0, 1.0, 1.0)  # and as large

    def origin(self, node: MaNode) -> Sequence[float]:
        return (0.0, 0.0, 0.0)  # at one place

    def weight_plugs(self, node: MaNode, weight: str) -> Sequence[Tuple[MaNode, str]]:
        return ()  # the mesh's own blend shape says it

    def deform_plugs(self, node: MaNode, word: str) -> Sequence[Tuple[MaNode, str, float, float]]:
        return ()  # and its own deformer

    def own_place(self, node: MaNode) -> Optional[Tuple[Sequence[float], Sequence[float], Sequence[float]]]:
        return None  # the file states each node by its own channels

    def sets_aside(self, node: MaNode) -> bool:
        return False  # each as its author wired it

    def rests(self, node: MaNode) -> Mapping[str, Sequence[float]]:
        return {}  # none: each is where its node stands

    def world(self, node: Optional[MaNode] = None) -> Sequence[float]:
        return MaMatrix.scaling([self._length] * 3)  # the graph's axes, in the file's unit


class _MaRigBuilderInternal:
    """Which node an id names, and each kind of record as Maya's nodes."""

    CHANNELS = {f"{what}.{axis}": f"{what}{axis.upper()}" for what in ("translate", "rotate", "scale") for axis in "xyz"}
    CHANNELS["visibility"] = "visibility"
    CHANNELS.update((RigGraph.limit_on(*held), name) for name, held in MaEval.LIMITS.items())
    #: ``{an attribute limits can hold: its channel}``.
    _LIMITED = {f"{family}{axis}": f"{family}.{axis.lower()}" for family in MaEval.LIMITED for axis in "XYZ"}
    #: The plugs of a transform as a constraint reads them of a target: ``{its: the target's}``.
    READ = {
        "t": "tt", "rp": "trp", "rpt": "trt", "r": "tr", "ro": "tro", "s": "ts", "pm": "tpm",
        "jo": "tjo", "ssc": "tsc", "is": "tis",
    }  # fmt: skip
    #: Each constraint: what it reads of a target, what of the node it drives, and what it gives.
    CONSTRAINTS = {
        "parentConstraint": (("t", "rp", "rpt", "r", "ro", "s", "pm", "jo", "ssc", "is"), {"ro": "cro", "pim": "cpim", "rp": "crp", "rpt": "crt", "jo": "cjo"}, "tr"),
        "pointConstraint": (("t", "rp", "rpt", "pm"), {"pim": "cpim", "rp": "crp", "rpt": "crt"}, "t"),
        "orientConstraint": (("r", "ro", "pm", "jo"), {"ro": "cro", "pim": "cpim", "jo": "cjo", "is": "is"}, "r"),
        "scaleConstraint": (("s", "pm"), {"pim": "cpim", "ssc": "tsc"}, "s"),
        "aimConstraint": (("t", "rp", "rpt", "pm"), {"pim": "cpim", "t": "ct", "rp": "crp", "rpt": "crt", "ro": "cro", "jo": "cjo", "is": "is"}, "r"),
        **dict.fromkeys(MaEval.ON_SHAPE, ((), {"pim": "cpim", "t": "ct", "rp": "crp", "rpt": "crt", "ro": "cro", "jo": "cjo"}, "r")),  # each reads a shape (:meth:`_build_aim`)
        "geometryConstraint": ((), {"pim": "cpim"}, ""),  # it reads a shape, and gives the node one (:meth:`_build_surface`)
        "pointOnPolyConstraint": ((), {"ro": "cro", "pim": "cpim", "rp": "crp", "rpt": "crt"}, "tr"),  # a shape too (:meth:`_build_rivet`)
    }  # fmt: skip
    JOINTS = frozenset(("jo", "ssc", "is"))  # what only a joint has to be read
    #: The sine of a bend between two bones that is none.
    STRAIGHT = 1e-4

    def __init__(
        self,
        scene: MaText,
        values: Optional[MaEval] = None,
        known: Optional[Mapping[int, str]] = None,
        channels: Optional[MaChannels] = None,
        ends: Optional[Callable[[str, str, str], Optional[Tuple[MaNode, Sequence[Any]]]]] = None,
        ids: Optional[Mapping[int, str]] = None,
    ):
        """
        Parameters:
            scene: The file to build in.
            values: What works its nodes out; one of its own by default.
            known: ``{a node's id: what the graph's sender calls it}``, where the file
                names it otherwise: a file keeps one name for two nodes under two parents.
            channels: How the file holds each channel a record drives or reads
                (:class:`MaChannels`); the graph's units by default (:class:`PureMaChannels`).
            ends: Where the file holds a plug of a node that stands nowhere
                (``RigNode.NOWHERE``, a program apart): called with the node's kind, its
                ``path`` and the channel, it gives ``(a node, its attributes that each
                hold the one number)``, or ``None``: an attribute by its name, or ``(its
                name, a scale, an offset)`` where it holds the number in another unit. A
                map's gain is one (``MaShading.held``); with none given, a record on such a
                plug fails.
            ids: ``{a node's id: the graph's own id of it}``, where the sender knows it. A node
                is found by its names else, which no more tell apart the bones of two
                armatures alike where neither armature is a node of the file.
        """
        self.scene, self.values, self.known = scene, values or MaEval(scene), dict(known or {})
        self._ends, self._ids = ends, dict(ids or {})
        #: How the file holds each channel a record drives or reads (:class:`MaChannels`).
        self.channels: MaChannels = channels or PureMaChannels()
        self._by_source = channels is None  # in the units each graph built states (:meth:`_reset`)
        self._reset()

    def _reset(self, source: Optional[Mapping[str, Any]] = None) -> None:
        """Hold nothing built, in the terms of a graph whose ``source`` is *source*: its
        units, its up axis and its frames a second (the graph's defaults where None)."""
        source = source or {}
        if self._by_source:
            self.channels = PureMaChannels(source)
        #: The source's up axis, its frames a second, and what one of its angles is in degrees.
        self._up = str(source.get("up_axis") or "y").lower()
        self._fps = float(source.get("fps") or 24.0)
        self._degrees = self._degrees_in(source)
        self._paths: Dict[str, MaNode] = {}
        self._leaves: Dict[str, List[Tuple[List[str], MaNode]]] = {}
        #: What each record changes of the file, held by its id as it does (``MaText.history``).
        self._history = self.scene.history
        self._history.clear()
        #: By record: the node that is the record here, of all it makes or finds (:meth:`nodes_of`).
        self._leads: Dict[str, MaNode] = {}
        self._rides: Dict[int, MaNode] = {}  # by its id, what has each node that rides a mesh do so
        self._asked: Dict[int, str] = {}  # a made node's id: the name it asked for and found taken
        self._words: Set[str] = set()  # what the graph's records are called
        #: What a network computes, its roles as the outputs they read (``ast.dump``): its
        #: output and the part of the history it is, for another record that computes it alike.
        self._shared: Dict[str, Tuple[Tuple[MaNode, str], str]] = {}
        self._nameless: Set[int] = set()  # the matrix networks a record made that gave them no name
        self._current = ""
        #: A constraint's own weight a record drives: ``{plug: record}`` as the plan has them,
        #: and once made ``{plug: (the constraint's record, the constraint, its attribute)}``.
        self._feeders: Dict[str, Any] = {}
        self._owned: Dict[str, Tuple[str, MaNode, str, float, float]] = {}
        self._keepers: Dict[str, str] = {}  # by the id of a node outside the tree that has numbers: the record it is, by its name
        self._slots: Dict[str, Tuple[str, int]] = {}  # each plug that is a slot of a vector: the vector, its place
        #: The graph's nodes that stand nowhere (``RigNode.NOWHERE``): ``{id: (kind, path)}``;
        #: and of each plug of one the file holds in several attributes, the rest (:meth:`_past`).
        self._nowhere: Dict[str, Tuple[str, str]] = {}
        self._graph = RigGraph()  # last built
        self._stated_at = RigGraph().held  #: what the graph states a number holds by itself (``RigGraph.held``)
        self._alike: Dict[Tuple[int, str], Tuple[Tuple[Any, ...], ...]] = {}
        #: By IK record: the joints it turns, where the bone of each ends in the joint's own
        #: axes, and the ids of the keys that hold their turns (:meth:`again`).
        self._bends: Dict[str, Tuple[List[MaNode], List[List[float]], Set[int]]] = {}
        self._retaken: Dict[str, Set[str]] = {}  # by an IK's record, where another turns some of its joints too: those that stand by the last of the two
        self._halved: Dict[str, Set[int]] = {}  # the joints an IK being built has restated (:meth:`_split`)
        self._leaning: Dict[str, Dict[str, Any]] = {}  # how far those bend off a hinge that something else than keys turns
        #: By record of a solve taken whole over its joints' own turns: those joints (:meth:`commit`).
        self._beneath: Dict[str, List[MaNode]] = {}
        self._done: Set[str] = set()  # built with the constraint whose weight they drive
        self._builds: List[Any] = []  # the records built, as they were, and the frame they were at (:meth:`_reread`)
        self._built_at = 0.0
        #: A derived node's world as a record made it: ``{"#name": (its network, the output)}``.
        self._derived: Dict[str, Tuple[MaNode, str]] = {}
        #: Of those, each that is a place of a curve (:meth:`_build_curve_place`): the node that tells
        #: it, and whether its turn is read.
        self._curve_places: Dict[str, Tuple[MaNode, bool]] = {}
        self._paces: Dict[str, Tuple[float, float]] = {}  # and how the file counts each one's curve (:meth:`_counted`)
        self._run_to: Set[str] = set()  # those a length runs to and nothing else reads
        #: Where each node a record names stood before anything was built (:meth:`_pose`).
        self._showed: Dict[int, Dict[str, Any]] = {}
        self._resized: Set[int] = set()  # the nodes a record may give a size (:meth:`_is_sized`)
        self._spent: Set[int] = set()  # the key curves a record that holds took the place of (:meth:`settle`)
        self._stuck: Dict[str, List[str]] = {}  # by record: what could not be put back (:meth:`remove`)

    @classmethod
    def _degrees_in(cls, source: Mapping[str, Any]) -> float:
        """What one of the angles a graph's *source* states is in degrees: its
        ``angular_unit``, radians where that says so, else degrees."""
        return cls.DEGREES if str(source.get("angular_unit") or "deg").startswith("rad") else 1.0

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
            if node.id in self._ids:
                self._paths[self._ids[node.id]] = node
            self._leaves.setdefault(path[-1], []).append((path[:-1], node))

    def _leaf(self, node_id: str) -> str:
        """What the node *node_id* of the graph is called (``RigGraph.leaf``), as Maya can hold it."""
        return MaText.spelled(self._graph.leaf(node_id))

    def node(self, node_id: str) -> Optional[MaNode]:
        """The file's node an id of the graph last built names, ``None`` where none is it."""
        return self._node(node_id)

    def _node(self, node_id: str) -> Optional[MaNode]:
        """The node an id of the graph names: by its whole path, else by its leaf, the one
        of several that hangs under the most of the id's own (a bone's id has its armature
        alone before it, the node every bone above it too). One that stands nowhere (a
        material's) is no node of the tree, whatever its leaf names."""
        if node_id in self._nowhere:
            return None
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
            raise RigRefusal(f"no node for {node_id!r}")
        return node

    def _plug(self, plug: str) -> Tuple[MaNode, str]:
        node_id, channel = RigGraph.split_plug(plug)
        node = self._require(node_id)
        attr = self._slot(plug, node, self.CHANNELS.get(channel, channel))
        self._has(node, attr)
        return node, attr

    @staticmethod
    def _source(record: Any, role: str) -> Optional[Mapping[str, Any]]:
        return next((source for source in record.sources if source.get("role") == role), None)

    def _world(self, vector: Sequence[float]) -> Sequence[float]:
        """A world direction of the source's, as this world holds it."""
        return RigVerify.convert_point(vector, "m", self._up, "m", self.values.up)

    def _point(self, place: Sequence[float]) -> Sequence[float]:
        """A place in the source's world, as this world holds it."""
        return [v * self.channels.length() for v in self._world(place)]

    def _own(self, node: MaNode, vector: Sequence[float]) -> List[float]:
        """A direction the graph states in *node*'s own axes, in the axes the file's node
        holds (:meth:`MaChannels.axes`: a joint's, where its bone's are not Maya's)."""
        turn = self.channels.axes(node)
        if turn is None:
            return [float(v) for v in vector]
        return [sum(float(turn[k][i]) * float(vector[k]) for k in range(3)) for i in range(3)]

    def _within(self, node: MaNode, place: Sequence[float]) -> List[float]:
        """*place*, which the graph tells in *node*'s own frame, as the file's node holds it:
        along its axes, in its unit, and by its size (:meth:`MaChannels.size`)."""
        by = self.channels.length(node)
        return [v / size for v, size in zip(self._own(node, [float(v) * by for v in place]), self.channels.size(node))]

    def _axis(self, node: MaNode) -> Matrix:
        """The turn *node*'s ``rotateAxis`` gives it once its ``rotate`` has: what a
        constraint, which sets ``rotate``, never sees."""
        return MaMatrix.rotation(self.values.three(node, "rotateAxis"))

    def _between(self, driven: MaNode, target: MaNode, held: Optional[Mapping[str, Any]] = None) -> List[float]:
        """The offset, in degrees, a constraint that turns *driven* as *target* needs for the
        two to stand as the graph has them, in the axes it states each by: turned alike, or
        with the turn *held* states between them (a source's ``offset``, its ``rotate``).
        A constraint works in what turns a node's ``rotate``: the axes the file's node
        holds the graph's in (:meth:`MaChannels.axes`) and its ``rotateAxis`` stand
        between the two, and Maya reads its angles in *driven*'s rotate order."""
        past, apart, axes = (self._still_turn(held, word) for word in ("past", "rotate", "axes"))
        turn = MaMatrix.product(MaMatrix.inverse(self._frame(driven)), past, apart, axes, self._frame(target))
        return [round(math.degrees(v), 9) + 0.0 for v in MaMatrix.euler(turn, self._order(driven))]

    def _still_turn(self, held: Optional[Mapping[str, Any]], word: str) -> Matrix:
        """The turn an offset *held* states by *word* (``rotate``, ``axes``, ``past``), which none plays."""
        angles = [math.radians(float(v) * self._degrees) for v in (held or {}).get(word) or (0.0, 0.0, 0.0)]
        return MaMatrix.rotation(angles, MaMatrix.ORDERS.index((held or {}).get("order") or "xyz") if word == "rotate" else 0)

    @staticmethod
    def _plays(held: Optional[Mapping[str, Any]]) -> bool:
        """Whether a key or a plug plays a number of the offset *held*."""
        return any(RigOp.moving(value) for word in ("translate", "rotate", "scale") for value in (held or {}).get(word) or ())

    def _play_offset(self, record: Any, made: MaNode, held: Mapping[str, Any], driven: MaNode, target: Optional[MaNode], attrs: Mapping[str, str]) -> None:
        """Set the offset *held*, some of whose numbers play, on the constraint *made* of *driven*, by
        the attribute *attrs* names for each of its words: number by number, each as it plays. Of an aim,
        which is told in *driven*'s own axes alone, there is no *target*.

        Raises:
            RigRefusal: The file has one of them along none of its own axes."""
        rides, axes = "target" in attrs.get("translate", ""), self._still_turn(held, "axes")
        for word, attr in attrs.items():
            numbers = held.get(word) or ((1.0 if word == "scale" else 0.0),) * 3
            rows = [[float(row == at) for at in range(3)] for row in range(3)]
            if word == "translate":
                told = [list(MaMatrix.vector(row, axes)) for row in rows]
                rows = [self._apart(target, {"translate": row}) if rides else self._hung(driven, row) for row in told]
            elif word == "rotate":
                sides = MaMatrix.mul(MaMatrix.inverse(self._frame(driven)), self._still_turn(held, "past")), MaMatrix.IDENTITY if target is None else MaMatrix.mul(axes, self._frame(target))
                counted = sum(isinstance(value, dict) or value != 0.0 for value in numbers)
                if "rotate" in held and any(abs(a - b) > 2e-6 for side in sides for a, b in zip(side, MaMatrix.IDENTITY)) or counted > 1 and (held.get("order") or "xyz") != MaMatrix.ORDERS[self._order(driven)]:
                    raise RigRefusal(f"{driven.name}: a key or a wire plays its offset, by angles Maya has none of")
                rows = [[v * self._degrees for v in row] for row in rows]
            if any(abs(v) > 1e-6 * abs(row[at]) for at, row in enumerate(rows) for i, v in enumerate(row) if i != at):
                raise RigRefusal(f"{driven.name}: a key or a wire plays its offset, along axes Maya has none of")
            for at, axis in enumerate("XYZ"):
                self._dial(record, made, f"{attr}{axis}", numbers[at], {"translate": "animCurveTL", "rotate": "animCurveTA"}.get(word, "animCurveTU"), round(rows[at][at], 12))

    def _frame(self, node: MaNode) -> Matrix:
        """How what turns *node*'s ``rotate`` stands from the graph's node: the axes the file's
        node holds the graph's in (:meth:`_facing`), then its ``rotateAxis``."""
        return MaMatrix.mul(self._facing(node), self._axis(node))

    def _facing(self, node: MaNode) -> Matrix:
        """The axes the file's *node* holds the graph's in (:meth:`MaChannels.axes`), as a turn."""
        return self._turned_axes(node) or list(MaMatrix.IDENTITY)

    def _rests(self, node: MaNode, axis: Optional[Matrix] = None, orient: Optional[Matrix] = None) -> None:
        """Have *node*, which something is to give its whole turn, turned besides by *axis* (its
        rotate axis) and *orient* (a joint's) alone; what is ``None`` stays as it is."""
        for name, plug, turn in (("rotateAxis", "ra", axis), ("jointOrient", "jo", orient if self.scene.is_a(node, "joint") else None)):
            if turn is not None and not self._identity(MaMatrix.mul(MaMatrix.inverse(turn), MaMatrix.rotation(self.values.three(node, name)))):
                self._three(node, plug, [round(math.degrees(v), 9) + 0.0 for v in MaMatrix.euler(turn)])
                self.values.forget()

    def _order(self, node: MaNode) -> int:
        """The order *node* turns in, as Maya numbers them."""
        return int(self.values.number(node, "rotateOrder"))

    def _apart(self, target: MaNode, held: Mapping[str, Any]) -> List[float]:
        """Where *held* (a source's ``offset``) states the driven from *target*, as a parent
        constraint holds it: in what turns the target's ``rotate``, in the file's unit."""
        by = self.channels.length(target)
        told = self._turns(target, [float(v) * by for v in held.get("translate") or (0.0, 0.0, 0.0)])
        return [round(v / size, 12) + 0.0 for v, size in zip(told, self.channels.size(target))]

    def _turns(self, node: MaNode, vector: Sequence[float]) -> List[float]:
        """A direction the graph states in *node*'s own axes, as what turns its ``rotate``
        holds it (:meth:`_own`, then its ``rotateAxis``, still to come there)."""
        return list(MaMatrix.vector(self._own(node, vector), self._axis(node)))

    @staticmethod
    def _literal(weight: Any) -> float:
        """What a *weight* is made at: 1 where something plays it."""
        return 1.0 if isinstance(weight, dict) else float(weight)

    # ------------------------------------------------------------------ nodes
    def _make(self, node_type: str, name: str, parent: Optional[MaNode] = None, *said: str) -> MaNode:
        node = self.scene.make(node_type, name, parent, *said)
        if node.name != name and not name.endswith("#"):  # taken, perhaps by keys the record takes the place of (:meth:`settle`)
            self._asked[node.id] = name
        return node

    def _named_for(self, node: MaNode, attr: str) -> str:
        """What a node made to set *attr* of *node* is named by, as Maya names a curve: for the
        two, a weight by its alias."""
        alias = MaShapeWeights.aliases(self.values.stored(node, "attributeAliasList")).get(attr, "") if node.type == "blendShape" else ""
        return f"{node.name}_{alias or attr}"

    def _of(self, record_id: str) -> None:
        """What is built from here on is the record *record_id*'s; ``""``, no record's."""
        self._current = self._history.who = record_id

    def _free(self, *ends: Tuple[MaNode, str]) -> None:
        """Take the keys off *ends*."""
        self.scene.unwire(ends)
        self.values.forget(wires=True)

    def _keyed(self, node: MaNode, *what: str) -> List[Tuple[MaNode, str]]:
        """The channels of *node* only its keys drive."""
        ends = [(node, f"{name}{axis}") for name in what for axis in "XYZ"]
        return [end for end in ends if self._timed(*end)]

    def _own_off(self, node: MaNode, *what: str, skip: Collection[str] = ()) -> Dict[str, Tuple[MaNode, str]]:
        """``{channel: what plays it}`` of the keys *node* holds of its own at *what*, taken off it, but
        those *skip* leaves it (:meth:`_skips`)."""
        keyed = [(node, attr) for node, attr in self._keyed(node, *what) if f"{attr[0]}{attr[-1].lower()}" not in skip]
        own = {attr: self.values.source(there, attr) for there, attr in keyed}
        self._free(*keyed)
        return own

    def _timed(self, node: MaNode, attr: str) -> bool:
        held = self.values.source(node, attr)
        return bool(held) and held[0].is_time_curve

    def _constraint(self, kind: str, driven: MaNode, targets: Sequence[Tuple[MaNode, float]], skip: Iterable[str] = (), name: str = "", aside: Optional[bool] = None, called: Sequence[str] = ()) -> MaNode:
        """A constraint of *driven* to *targets*, each with its weight, wired as Maya wires
        one. *skip* names what of the two it does not drive, a whole channel (``"r"``) or one
        axis of one (``"ty"``); *name* is what the source called it (``RigRecord.name``),
        Maya's own where it gave none; *aside*, whether it turns a joint less the size of the one
        over it: as that joint does where ``None``; *called*, what the source called what takes each
        target, where that is another word: the label of its weight."""
        skip = set(skip)
        ma = self.scene
        reads, knows, gives = self.CONSTRAINTS[kind]
        made = self._lead(self._make(kind, name or f"{driven.name}_{kind}1", driven, 'setAttr -k on ".nds"', 'setAttr -k off ".v"'))
        ma.say(made, *(f'setAttr -k off ".{what}{axis}"' for what in "trs" for axis in "xyz"), 'setAttr ".erp" yes')
        for index, (target, weight) in enumerate(targets):
            self._target(made, index, target, weight, reads, *called[index : index + 1])
        # A size its joint does not set aside is none for the constraint to count so (but where that is
        # said), nor one with nothing wired to be set aside.
        joint = ma.is_a(driven, "joint")
        tells = {"jo": joint, "is": joint and (self.values.get(driven, "segmentScaleCompensate") if aside is None else aside), "ssc": joint and self.values.source(driven, "inverseScale")}
        for plug, into in knows.items():
            if tells.get(plug, True):
                ma.wire(driven, plug, made, into)
        for what in gives:
            if what not in skip:
                for axis in "xyz":
                    if f"{what}{axis}" not in skip:
                        ma.wire(made, f"c{what}{axis}", driven, f"{what}{axis}")
        return made

    def _gives(self, made: MaNode, driven: MaNode, plug: str) -> Optional[Tuple[MaNode, str]]:
        """The end by which *made*, a constraint or what *driven* rides (``MaEval.ridden``), gives that
        its *plug*; ``None`` where anything else does."""
        source = self.values.source(driven, plug)
        if source is not None and source[0] is made and made.type.endswith("Constraint"):
            return made, f"c{plug[0]}{plug[-1].lower()}"
        rides = self.values.ridden(driven, plug, source)
        return source if rides is not None and rides[0] is made else None

    def _taken(self, record: Any, driven: MaNode, made: MaNode, params: Mapping[str, Any], own: Mapping[str, Tuple[MaNode, str]]) -> None:
        """Have *driven* take *made*, built of *record*, as ``params.blend`` says, over what it holds of its
        own or added to it."""
        if "blend" in params and params.get("blend_adds") is None:
            self._mixes(record, driven, made, params, own)
        elif "blend" in params:
            self._adds(driven, made, params, own)

    def _mixes(self, record: Any, driven: MaNode, made: MaNode, params: Mapping[str, Any], own: Mapping[str, Tuple[MaNode, str]]) -> None:
        """Have *driven* take *made*, the constraint built of it or what it rides (:meth:`_gives`),
        only by so much of each axis as *params* say (:meth:`_shares_told`), over what it holds of its own: *own*,
        the keys taken off its channels, and what the file holds of the others. By a
        ``pairBlend``, as Maya makes one of a keyed node it constrains, its weight the
        attribute it gives that node (``MaEval.MIXES``), or what sets it, which takes an axis whole, or
        none of it, by its mode; and one more for each other share, a turn's three by one mode."""
        ma, blend, shares = self.scene, params["blend"], self._shares_told(driven, params)
        self._rest_apart(made, driven, params.get("rest"))
        held = self.channels.own_place(driven)
        if held is not None:
            place = held[:2]
        else:  # what the file says of each: the constraint is wired over it by now
            place, turn = ([float(self.values.stored(driven, f"{what}{axis}") or 0.0) for axis in "XYZ"] for what in ("translate", "rotate"))
            place = (place, list(map(math.degrees, turn)))
        mixes: List[Tuple[Any, Dict[str, int], MaNode]] = []  # (how much, how it takes each: 0 so much, 1 none, 2 all; the pairBlend)

        def mixed(share: Any, mode: str) -> MaNode:
            """The ``pairBlend`` that takes *share* by its *mode* (``tx``, ``r``)."""
            how = 0 if share == blend or share not in (0.0, 1.0) else 1 + int(share)
            share = blend if how else share
            found = next(((modes, mix) for one, modes, mix in mixes if one == share and modes.get(mode, how) == how), None)
            if found is None:
                found = {}, self._make("pairBlend", "pairBlend1")
                mixes.append((share, *found))
                ma.wire(driven, "ro", found[1], "ro")
            found[0][mode] = how
            return found[1]

        turns = []
        for what, stands in zip("tr", place):
            for axis, number in zip("xyz", stands):
                word = {"t": "Translate", "r": "Rotate"}[what] + axis.upper()
                source = self._gives(made, driven, word[0].lower() + word[1:])
                if source is None:
                    continue
                keys, share = own.get(word[0].lower() + word[1:]), shares[f"{what}{axis}"]
                turns += [share] if what == "r" else []
                mix = mixed(share, what if what == "r" else f"{what}{axis}")
                # Of an axis taken whole they play nothing, and are its node's all the same.
                if keys is not None:
                    ma.wire(keys[0], keys[1], mix, f"in{word}1")
                elif number:
                    ma.put(mix, f"in{word}1", number)
                ma.unwire([(driven, word[0].lower() + word[1:])])
                ma.wire(*source, mix, f"in{word}2")
                ma.wire(mix, f"out{word}", driven, f"{what}{axis}")
        slerps = any(share != 1.0 for share in turns) and params.get("blend_interp") != "euler"
        if slerps and any(share != turns[0] for share in turns):
            raise RigRefusal(f"{driven.name}: a turn mixed the shortest way, about its axes by more than one share")
        name = MaEval.MIXES[made.type]
        if not RigGraph.is_plug(blend):
            if self.scene.lacks(driven, name):
                ma.say(driven, f'addAttr -ci true -k true -sn "{name}" -ln "{name}" -dv 1 -smn 0 -smx 1 -at "double"')
            self._put_share(blend, driven, name, f"{driven.name}_{name}", flags="-k on")
        for share, modes, mix in mixes:
            if slerps and modes.get("r") == 0:
                ma.put(mix, "ri", 1)
            for mode in ("tx", "ty", "tz", "r"):
                if modes.get(mode, 2):
                    ma.put(mix, f"{mode}m", modes.get(mode, 2))
            if share == blend and not RigGraph.is_plug(blend):
                ma.wire(driven, name, mix, "w")
            else:
                self._dial(record, mix, "weight", share)
        self.values.forget(wires=True)

    def _shares_told(self, driven: MaNode, params: Mapping[str, Any]) -> Dict[str, Any]:
        """``{an attribute of *driven* (``tx``): how much of it *params* have it take}``
        (``RigGraph.taken``), by the attribute the file holds each channel in (:meth:`_skips`)."""
        out: Dict[str, Any] = {}
        for what in self.ADDS:
            shares = RigGraph.taken(params, what)
            alike = all(share == shares[0] for share in shares)
            out.update({f"{what[0]}{axis}" if alike else self._skips(driven, {what: [axis]}).pop(): share for axis, share in zip("xyz", shares)})
        return out

    def _put_share(self, share: Any, node: MaNode, attr: str, named: str, flags: str = "") -> None:
        """Set how much *attr* of *node* takes: a number, or keys, their curve called *named*."""
        self.scene.put(node, attr, 1.0 if RigGraph.is_keyed(share) else float(share), flags=flags)
        if RigGraph.is_keyed(share):
            self._keys(share, node, attr, named)

    def _adds(self, driven: MaNode, made: MaNode, params: Mapping[str, Any], own: Mapping[str, Tuple[MaNode, str]]) -> None:
        """Add what *driven* holds of its own (as :meth:`_mixes` has it) to the part it takes of
        *made*, the constraint built of it or what it rides (:meth:`_gives`): by the node Maya adds an animation layer with, a
        channel each, which the layers it is made of take the place of (``MaLayers.write``). A
        size is multiplied, as a layer of Maya's does one."""
        held, shares = self.channels.own_place(driven), self._shares_told(driven, params)
        self._rest_apart(made, driven, params.get("rest"))
        keyed: List[Tuple[Any, Tuple[MaNode, str]]] = []  # what sets how much of the constraint each takes
        for what in self.ADDS:
            for axis in "XYZ":
                plug, share = f"{what}{axis}", shares[f"{what[0]}{axis.lower()}"]
                source = self._gives(made, driven, plug)
                if source is None:
                    continue
                by = self._put_over(driven, plug, source, own.get(plug), held, share, next((end for one, end in keyed if one == share), None))
                keyed += [(share, by)] if by is not None else []
        self.values.forget(wires=True)

    #: The node Maya adds an animation layer over each kind of channel with.
    ADDS = {"translate": "animBlendNodeAdditiveDL", "rotate": "animBlendNodeAdditiveDA", "scale": MaLayers.SIZES}

    def _put_over(self, driven: MaNode, plug: str, source: Tuple[MaNode, str], keys: Optional[Tuple[MaNode, str]], place: Any, blend: Any, share: Any = None) -> Optional[Tuple[MaNode, str]]:
        """Put what *driven* holds of its own at *plug*, its *keys* or the number *place*
        (``MaChannels.own_place``) has there, over *source*, which sets it, so much of it as
        *blend* says, by a node of :attr:`ADDS`; nothing where that is none and all of it is
        taken. *share* sets how much where one did for another of its channels; gives the keys that do."""
        ma, what = self.scene, plug[:-1]
        none = MaLayers.none(what)
        number = place[list(self.ADDS).index(what)]["XYZ".index(plug[-1])] if place is not None else none
        if keys is None and abs(number - none) < self.NO_OWN and blend == 1.0:
            return None
        mix = self._make(self.ADDS[what], MaText.named_after(f"{{}}_{plug}_{{}}", driven.name, source[0].name))
        if none:
            ma.put(mix, "acm", 1)
        if keys is not None:
            ma.wire(keys[0], keys[1], mix, "ib")
        else:
            ma.put(mix, "ib", number)
        ma.unwire([(driven, plug)])
        ma.wire(*source, mix, "ia")
        ma.wire(mix, "o", driven, plug)
        if share is not None:
            ma.wire(*share, mix, "wa")
        elif RigGraph.is_plug(blend):
            self._plugged(blend, mix, "wa", f"{mix.name}_weightA")
        elif RigGraph.is_keyed(blend):
            self._keys(blend, mix, "wa", f"{mix.name}_weightA")
            return ma.nodes[mix.sources["weightA"][0]], "o"
        else:
            ma.put(mix, "wa", float(blend))
        return None

    #: How far from none, in the file's units, a channel of its own is none: what single
    #: precision leaves of a place counted from another.
    NO_OWN = 1e-5

    def _keys(self, value: Mapping[str, Any], node: MaNode, attr: str, name: str, kind: str = "animCurveTU") -> None:
        """Key *attr* of *node* as *value* is keyed (``RigGraph.is_keyed``), by a curve
        called *name*, of the *kind* Maya itself keys it by."""
        self.scene.wire(self._keyed_curve(value, name, kind), "o", node, attr)

    def _keyed_curve(self, value: Mapping[str, Any], name: str, kind: str = "animCurveTU") -> MaNode:
        """The curve *name*, of *kind*, that plays *value* (``RigGraph.is_keyed``)."""
        curve = self._make(kind, name)
        if not MaParts(self.scene).key(curve, KeyCurve.from_dict(value["keys"])):
            raise RigRefusal(f"{name}: its keys play in a way Maya's do not")
        return curve

    def _target(self, made: MaNode, index: int, target: MaNode, weight: float, reads: Iterable[str], label: str = "") -> None:
        ma = self.scene
        said = label and f" -nn {MaText.quoted(label)}"
        ma.say(made, f'addAttr -ci true -k true -sn "w{index}" -ln "{ma.own_name(target.name)}W{index}"{said} -dv 1 -min 0 -at "double"')
        ma.put(made, f"w{index}", weight, flags="-k on")
        for plug in reads:
            if plug not in self.JOINTS or ma.is_a(target, "joint"):
                ma.wire(target, plug, made, f"tg[{index}].{self.READ[plug]}")
        ma.wire(made, f"w{index}", made, f"tg[{index}].tw")

    #: How far, in centimeters, a record may leave what it drives from where that stood,
    #: :attr:`REACH` out along its axes too: what :class:`RigVerify` lets one play off by.
    AWAY = RigVerify.default_tolerance("cm")
    #: How far out along a node's axes, in centimeters, a turn or a size is measured: where
    #: :class:`RigVerify` compares a node's axes.
    REACH = AXIS_REACH_M / MathUtils.metres_per_unit("cm")

    @classmethod
    def apart(cls, a: Matrix, b: Matrix) -> float:
        """How far *b* stands from *a*, in centimeters: :attr:`REACH` out along its axes
        too, so a turn or a size counts."""
        sizes = [math.sqrt(MaMatrix.dot(a[at : at + 3], a[at : at + 3])) or 1.0 for at in (0, 4, 8)]
        tips = [math.dist(a[at : at + 3], b[at : at + 3]) * cls.REACH / size for at, size in zip((0, 4, 8), sizes)]
        return max(math.dist(a[12:15], b[12:15]), *tips)

    def _off(self, stood: Iterable[Matrix], moved: Iterable[Tuple[MaNode, bool]]) -> float:
        """How far any of *moved* (``(node, whether its turn counts)``) stands from where it *stood*."""
        now = [(self.values.world(node), whole) for node, whole in moved]
        return max((self.apart(was, at) if whole else math.dist(was[12:15], at[12:15]) for was, (at, whole) in zip(stood, now)), default=0.0)

    # ------------------------------------------------------------------ what drives a transform
    #: A transform's channels a record may drive, each whole and by its axes.
    POSED = tuple(f"{what}{axis}" for what in ("translate", "rotate", "scale") for axis in ("", "X", "Y", "Z"))

    def _pose(self, node_ids: Iterable[str]) -> Dict[int, Dict[str, Any]]:
        """``{node id: {channel: value}}`` of each transform *node_ids* name, as it stands
        now: read before anything is built, it is where the sender showed each, which what
        holds one from another is measured in (``MaEval.standing``). A record built since
        has its node where this model works it out, a solver's fit its own and not the
        sender's: an offset measured from there held the difference."""
        nodes = (node for node in map(self._node, node_ids) if node is not None and self.scene.is_a(node, "transform"))
        return {node.id: {plug: self.values.get(node, plug) for plug in self.POSED} for node in nodes}

    def _stood(self, node: MaNode) -> Tuple[Matrix, List[List[float]]]:
        """Where *node* stands in the world, and its own translate, rotate and scale."""
        return self.values.world(node), [self.values.three(node, what) for what in ("translate", "rotate", "scale")]

    #: How far apart, in degrees, two turns may stand and be one: what single precision
    #: leaves in the same offset measured off two targets.
    SAME_TURN = 1e-4

    def _build_blend(self, record: Any, params: Mapping[str, Any]) -> None:
        driven = self._require(record.target["id"])
        channels = set(record.target.get("channels") or ("translate", "rotate"))
        alone = {"translate": "pointConstraint", "rotate": "orientConstraint", "scale": "scaleConstraint"}
        sized = len(channels) > 1 and "scale" in channels  # no part of another's: a scale constraint's beside it
        channels -= {"scale"} if sized else set()
        kind = alone[next(iter(channels))] if len(channels) == 1 else "parentConstraint"
        if sized:
            if params.get("blend", 1.0) != 1.0 or params.get("blend_adds") is not None or params.get("maintain_offset", True) or params.get("skip"):
                raise RigRefusal(f"{driven.name}: a whole place copied in part, added to its own, or held apart")
        offset = bool(params.get("maintain_offset", True))
        skip = self._skips(driven, params.get("skip") or {})
        if kind == "pointConstraint" and offset and params.get("compose") == "matrix":
            kind = "parentConstraint"  # the offset turns with the space; a point constraint's holds still
            skip.add("r")
        targets = [(self._require(source["id"]), self._literal(source.get("weight", 1.0))) for source in record.sources]
        # With no offset it is turned as its source is, each in the axes the graph states it
        # by; with one its source states, by that: only one no source states is measured.
        stated = [source.get("offset") for source in record.sources]
        known = [None if offset and held is None else held or {} for held in stated]
        played = [self._plays(held) for held in known]
        turns = [None if held is None or plays else self._between(driven, target, held) for (target, _weight), held, plays in zip(targets, known, played)]
        several = any(held != known[0] for held in known) if any(played) else None not in turns and any(abs(a - b) > self.SAME_TURN for turn in turns for a, b in zip(turn, turns[0]))
        if kind == "orientConstraint" and several:
            kind = "parentConstraint"  # one offset a target, where an orient constraint has one for all
            skip.add("t")
        elif kind != "parentConstraint" and several and any(played):
            raise RigRefusal(f"{driven.name}: a key or a wire plays its offset from one of its targets alone")
        with self.values.standing(self._showed):
            stood = self._stood(driven)
        keyed = [end for end in self._keyed(driven, *channels) if f"{end[1][0]}{end[1][-1].lower()}" not in skip]
        own = {attr: self.values.source(node, attr) for node, attr in keyed}
        self._free(*keyed)
        made = self._constraint(kind, driven, targets, skip, record.name, params.get("aside"), [source.get("name") or "" for source in record.sources])
        interp = params.get("interp")
        if interp and self.scene.long(made, "int"):  # before what is measured under it: its weights, its offset
            self.scene.put(made, "int", RigGraph.BLEND_INTERPS.index(interp))
        self._weigh(record, made)
        if offset:
            # As the sender showed the two, not as what has been built since has its sources.
            with self.values.standing(self._showed):
                self._offset(made, driven, *stood)
        if "blend" not in params:
            self._rest(made, driven, stood[1])
        for index, ((target, _weight), held, turn) in enumerate(zip(targets, known, turns)):
            if held is None:
                continue
            if played[index]:
                attrs = {"translate": f"target[{index}].targetOffsetTranslate", "rotate": f"target[{index}].targetOffsetRotate"} if kind == "parentConstraint" else {next(iter(channels)): "offset"}
                if index == 0 or kind == "parentConstraint":  # else one for all
                    self._play_offset(record, made, held, driven, target, attrs)
                continue
            if kind == "parentConstraint":
                for plug, numbers in (("tot", self._apart(target, held)), ("tor", turn)):
                    if offset or any(numbers):
                        self._three(made, f"tg[{index}].{plug}", numbers)
            elif kind == "orientConstraint" and None not in turns and (offset or any(turn)):
                self._three(made, "o", turn)
            elif kind == "pointConstraint" and offset:
                self._three(made, "o", self._hung(driven, held.get("translate")))
            elif kind == "scaleConstraint" and offset:
                self._three(made, "o", held.get("scale") or (1.0, 1.0, 1.0))
        if kind == "parentConstraint" and "r" not in skip and (interp or "average") == "average":
            self._sides(made, record.sources)
        if self.scene.long(made, "lr"):  # the turn it last gave, which *no flip* and *cache* go on from
            with self.values.standing(self._showed):
                self._three(made, "lr", list(map(math.degrees, self.values.three(made, "constraintRotate"))))
        if "blend" in params and kind not in MaEval.MIXES and params.get("blend_adds") is None:
            raise RigRefusal(f"{made.name}: Maya mixes no {kind} with what a node holds of its own")
        self._taken(record, driven, made, params, own)
        if sized:
            self._free(*self._keyed(driven, "scale"))
            size = self._constraint(alone["scale"], driven, targets)
            for index in range(len(targets)):  # one weight for both
                self.scene.wire(made, f"w{index}", size, f"w{index}")
            self._rest(size, driven, stood[1])
            self.values.forget(wires=True)

    #: How near a half turn an angle is one a host that counts in singles tells no side of (``RigExpr.turn_picked``).
    HALF_TURN = 3e-5

    def _showed_halfway(self, sources: Sequence[Mapping[str, Any]]) -> Dict[int, Dict[str, Any]]:
        """The pose the sender showed (:attr:`_showed`), each node of *sources* that rides a mesh or runs along
        a curve told as Maya will: an outer angle of its turn that stands a half turn there has its side by
        its last digit, which no pose sent holds. Where the scene plays it that is none it stays at: the one
        the graph's own ``far`` goes by (a record's ``half_turns``); else the one it has in this file."""
        pose, spaces = dict(self._showed), {source["id"] for source in sources}
        for record in self._graph.records:
            if record.shape != "transform" or record.op not in RigGraph.SPELLS or record.target.get("id") not in spaces:
                continue
            node = self._require(record.target["id"])
            order, angles = MaMatrix.ORDERS[self._order(node)], pose.get(node.id, {}).get("rotate")
            halved = [axis for axis in order[::2] if angles is not None and abs(abs(angles["xyz".index(axis)]) - math.pi) < self.HALF_TURN]
            if not halved:
                continue
            stands, plays = self.values.three(node, "rotate"), self.values.plays(node)
            told = list(angles)
            for axis in halved:
                at = "xyz".index(axis)
                told[at] = math.copysign(math.pi, RigExpr.half_turn(order, record.params.get("half_turns"), axis) if plays else stands[at])
            pose[node.id] = {**pose[node.id], "rotate": tuple(told), **{f"rotate{axis}": angle for axis, angle in zip("XYZ", told)}}
        return pose

    def _sides(self, made: MaNode, sources: Sequence[Mapping[str, Any]]) -> None:
        """Spell the turned offset of each space of the parent constraint *made* after the
        first a whole turn on where it stands on another side of the first's
        (``MaEval.side``) than the graph's *sources* say (``far``): Maya's *average* goes the short
        way between two near ones, and the long between two far, by which side their angles
        give each, which is not the source's where the file's axes are not. The turn is the same
        one."""
        values, meant = self.values, [bool(source.get("far")) for source in sources]
        with values.standing(self._showed_halfway(sources)):
            first, *others = [values.side(made, f"target[{index}].") for index in values.indices(made, "target")]
            far = [index for index, side in enumerate(others, 1) if (sum(a * b for a, b in zip(first, side)) < 0.0) != meant[index]]
            spelled = {index: [math.degrees(v) for v in values.three(made, f"target[{index}].targetOffsetRotate")] for index in far}
        if any(values.source(made, f"target[{index}].targetOffsetRotate{axis}") for index in far for axis in "XYZ"):
            raise RigRefusal(f"{made.name}: a key or a wire plays its offset, past half a turn from its first target's")
        for index, (x, y, z) in spelled.items():
            self._three(made, f"tg[{index}].tor", (x, y, z - math.copysign(360.0, z)))
        values.forget()

    def _skips(self, driven: MaNode, skip: Mapping[str, Sequence[str]]) -> Set[str]:
        """The attributes of *driven* a constraint leaves its own, as :meth:`_constraint`
        names them (``"ty"``): each channel *skip* names (``{"translate": ["y"]}``, as the
        graph names them) in the attribute the file holds it in (:meth:`MaChannels.held`),
        whose keys, if any, still move it."""
        attrs = set()
        for name, axes in skip.items():
            for axis in axes:
                held = self.channels.held(driven, f"{name}.{axis}")
                attr = held[0] if held else ""
                if attr[:-1] not in ("translate", "rotate", "scale"):
                    raise RigRefusal(f"{driven.name}: no one attribute holds its {name}.{axis}, which the constraint leaves it")
                attrs.add(f"{attr[0]}{attr[-1].lower()}")
        return attrs

    def _own_weight(self, record: Any, weight: Any) -> Optional[str]:
        """The plug *weight* names where it is the constraint's own *record* makes (:meth:`_own_plug`):
        a node under the one it drives, where Maya keeps one."""
        own = self._own_plug(record, weight)
        return own if own is not None and RigGraph.split_plug(own)[0].rpartition("/")[0] == record.target.get("id") else None

    def _own_plug(self, record: Any, value: Any) -> Optional[str]:
        """The plug that sets the number *value*, where it is one of the constraint's own *record*
        makes (a handle's ``ikBlend``, a motion path's ``uValue``): of a node the file does not hold
        until the constraint is made, and that is no other record (:attr:`_keepers`)."""
        node_id = RigGraph.split_plug(value["plug"])[0] if RigGraph.is_plug(value) else ""
        return value["plug"] if node_id and node_id not in self._paths and self._keepers.get(node_id, record.id) == record.id else None

    def _dial(self, record: Any, made: MaNode, attr: str, value: Any, kind: str = "animCurveTU", scale: float = 1.0, offset: float = 0.0) -> None:
        """Set the number *attr* (its long name) of *made*, the node that is *record*, as the
        graph's *value* is: keyed, by a curve of *kind* named after both; driven, by the plug it names, or by
        the record of its own plug, built now; or the number. The file holds it as
        ``value * scale + offset``."""
        own, same, named = self._own_plug(record, value), (scale, offset) == (1.0, 0.0), f"{made.name}_{attr}"
        if own is not None:
            value = self._own_number(own, record, made, attr, scale, offset)
        if value is None:
            return
        if RigGraph.is_keyed(value):
            self._keys(value if same else {"keys": KeyCurve.from_dict(value["keys"]).with_values_mapped(scale, offset).to_dict()}, made, attr, named, kind)
        elif RigGraph.is_plug(value):
            if self._held(value["plug"])[:2] != (made, attr):
                self._plugged(value, made, attr, named, scale, offset)
        else:
            self.scene.put(made, attr, float(value) * scale + offset)

    def _own_number(self, plug: str, record: Any, made: MaNode, attr: str, scale: float = 1.0, offset: float = 0.0) -> Any:
        """Have the *plug* of a number of a constraint's own be the *attr* of *made*, the node that is
        *record*, which holds it times *scale* and *offset* more: driven by the record the plan has
        for it, built now. What it holds where none does (``RigGraph.held``), else ``None``; the plug
        itself where another attribute is the number already."""
        if self._owned.get(plug, ("", made, attr))[1:3] != (made, attr):
            return {"plug": plug}
        self._owned[plug] = (record.id, made, attr, scale, offset)
        if plug not in self._feeders:
            return self._stated_at(plug)
        self._build_with(self._feeders[plug])
        return None

    def _weigh(self, record: Any, made: MaNode) -> None:
        """Drive each weight of *made* a plug holds: one of another node's wired in, through
        how the file holds it; its own driven by the record the plan has for it, built now,
        so the offset is taken at the weights in force. One keyed in time holds its keys."""
        for index, source in enumerate(record.sources):
            weight, attr = source.get("weight"), f"w{index}"
            own = self._own_weight(record, weight)
            if own is not None:
                weight = self._own_number(own, record, made, attr)
            if RigGraph.is_plug(weight):
                self._plugged(weight, made, attr, f"{made.name}_{attr}")
            elif RigGraph.is_keyed(weight):
                self._keys(weight, made, attr, f"{made.name}_{self.scene.long(made, attr)}")
            elif own is not None and weight is not None:
                self.scene.put(made, attr, float(weight))
        self.values.forget(wires=True)

    def _plugged(self, value: Mapping[str, Any], node: MaNode, attr: str, named: str, times: float = 1.0, more: float = 0.0) -> None:
        """Drive the number *attr* of *node* by the plug *value* names, in the graph's unit
        (*times* it and *more*): what the file holds it by (:meth:`_held`) taken out again."""
        source, read, scale, offset = self._held(value["plug"])
        unit, given = self._unit(source, read), self._unit(node, attr)
        _role, by, plus = RigExpr.affine(RigExpr.through("a", {"a": (scale / unit, offset / unit)}, (times / given, more / given))) or ("a", 1.0, 0.0)
        self._linear((source, read), by, plus, node, attr, named)

    def _build_with(self, record: Any) -> None:
        """Build *record* now, inside the one being built, its nodes its own."""
        was = self._current
        self._of(record.id)
        try:
            getattr(self, self.REGISTRY[f"{record.shape}/{record.op}"])(record, record.params.copy())
        except Exception:
            self.remove(record.id)
            raise
        finally:
            self._of(was)
        self._done.add(record.id)

    def _offset(self, made: MaNode, driven: MaNode, world: Matrix, own: Sequence[Sequence[float]]) -> None:
        """Give the constraint *made* the offset that leaves *driven* at *world*, its own
        translate, rotate and scale as they were: measured whole, nothing under it taken
        for none (what is none is stated so: a source's ``offset``, :meth:`_build_blend`)."""
        values = self.values
        values.forget(wires=True)
        # a constraint turns ``rotate``, a joint's orient after it, in what the node hangs in; its
        # ``rotateAxis`` turns it first, so is none of the offset's
        turn = MaMatrix.mul(MaMatrix.rotation(own[1], self._order(driven)), MaMatrix.rotation(values.three(made, "constraintJointOrient")))

        def away(target: Matrix) -> Iterable[float]:
            return map(math.degrees, MaMatrix.euler(MaMatrix.mul(turn, MaMatrix.inverse(target)), self._order(driven)))

        def given(what: str, rest: float) -> List[float]:
            return [values.number(made, f"constraint{what}{axis}", rest) for axis in "XYZ"]

        if made.type == "parentConstraint":
            at = MaMatrix.point(values.three(driven, "rotatePivot"), world)
            for index in values.indices(made, "target"):
                frame = values.target_frame(made, f"target[{index}].")
                self._three(made, f"tg[{index}].tot", MaMatrix.point(at, MaMatrix.inverse(frame)))
                self._three(made, f"tg[{index}].tor", away(values.target_turn(made, f"target[{index}].")))
        elif made.type == "pointConstraint":
            self._three(made, "o", (a - b for a, b in zip(own[0], given("Translate", 0.0))))
        elif made.type == "orientConstraint":
            self._three(made, "o", away(values.targets_turn(made)))
        else:
            self._three(made, "o", values.scale_offset(made, [a / (b or 1.0) for a, b in zip(own[2], given("Scale", 1.0))]))
        values.forget()

    def _rest(self, made: MaNode, driven: MaNode, stood: Sequence[Sequence[float]], own: bool = True) -> None:
        """Give the constraint *made* its rest: where *driven* stands with its weights off,
        which is what the node holds of its own beneath it (``MaChannels.own_place``; the
        file's channels where the writer says none apart: *stood*, its translate, its rotate
        and, where a constraint sizes it, its scale).
        Maya keeps no value of a channel a constraint drives: this is where the node's own
        lives, or by the name Maya has for it (``MaChannels.rests``). Not *own*: *stood*
        it is."""
        held = self.channels.own_place(driven) if own else None
        said = self.channels.rests(driven)
        place, turn, *size = held if held is not None else (stood[0], list(map(math.degrees, stood[1])), *stood[2:])
        for plug, numbers in zip(("rst", "rsrr", "restScale"), (place, turn, *size)):
            name = self.scene.long(made, plug)
            if name:
                self._three(made, plug, said.get(name, numbers))

    def _rest_apart(self, made: MaNode, driven: MaNode, rest: Optional[Mapping[str, Any]]) -> None:
        """Give the constraint *made* its rest where what *driven* holds of its own is no part of
        it, mixed with it or added to it: what the record says of it (*rest*), else where the
        constraint alone stands *driven*, as Maya makes one. What it rides (``MaEval.RIDDEN``) has its
        own by now, or has none."""
        self.values.forget()
        if made.type in MaEval.RIDDEN:
            return
        if rest is not None:
            alone = self._left_at(driven, rest)
        else:
            alone = [self.values.three(made, f"constraint{what}") if self.scene.long(made, f"c{what[0].lower()}x") else (0.0,) * 3 for what in ("Translate", "Rotate", "Scale")]
        self._rest(made, driven, alone, own=False)

    def _left_at(self, driven: MaNode, rest: Mapping[str, Any]) -> List[Sequence[float]]:
        """*driven*'s translate, rotate (radians) and scale where its constraint leaves it at *rest*
        (``RigGraph.OPS``): a place and a turn from the frame it hangs in, each by the axes
        the graph has, that turn by the angles it is spelled by, and its own size."""
        above, place = self._over_it(driven), self._hung(driven, rest.get("translate"), stands=True)
        pivot = [self.values.three(driven, name) for name in ("rotatePivot", "rotatePivotTranslate")]
        turn = MaMatrix.rotation([math.radians(float(v) * self._degrees) for v in rest.get("rotate") or (0.0, 0.0, 0.0)])
        hung = MaMatrix.parts(self.channels.world())[2] if above is None else self._facing(above)
        orient = MaMatrix.rotation(self.values.three(driven, "jointOrient")) if self.scene.is_a(driven, "joint") else MaMatrix.IDENTITY
        turn = MaMatrix.product(MaMatrix.inverse(self._frame(driven)), turn, hung, MaMatrix.inverse(orient))
        order = self._order(driven)
        angles, spelled = MaMatrix.euler(turn, order), list(rest.get("angles") or ())
        held = [self.channels.held(driven, f"rotate.{letter}") for letter in "xyz"] if spelled else [None]
        if all(end is not None and end[0].startswith("rotate") for end in held):
            said = {end[0][-1]: math.radians(angle * end[1] + end[2]) for angle, end in zip(spelled, held)}
            said = [said.get(axis, 0.0) for axis in "XYZ"]
            if max(abs(a - b) for a, b in zip(MaMatrix.rotation(said, order), MaMatrix.rotation(angles, order))) < 1e-5:  # else another was set since
                angles = said
        return [[a - b - c for a, b, c in zip(place, *pivot)], angles, rest.get("scale") or (1.0, 1.0, 1.0)]

    def _hung(self, driven: MaNode, place: Optional[Sequence[float]], stands: bool = False) -> List[float]:
        """*place*, which the graph tells along the axes of what *driven* hangs under, along those the
        file has there. At the file's top it is told in what the graph hangs it in (an armature); one
        where it *stands*, a constraint's rest, in the world."""
        above, said = self._over_it(driven), [float(v) for v in place or (0.0, 0.0, 0.0)]
        return list(MaMatrix.point(said, self.channels.world(None if stands else driven)) if above is None else self._within(above, said))

    def _three(self, node: MaNode, plug: str, numbers: Iterable[float]) -> None:
        self.scene.put(node, plug, *numbers, kind="double3")

    def _build_aim(self, record: Any, params: Mapping[str, Any]) -> None:
        ma, driven = self.scene, self._require(record.target["id"])
        aims = [source for source in record.sources if source.get("role") in MaEval.AIMS]
        if len({source["role"] for source in aims}) != 1:
            raise RigRefusal("an aim needs a source to point by, or several of one role")
        role = aims[0]["role"]
        shapes = [] if role == "target" else list(map(self._lain_on, aims))
        for source, (shape, _plug) in zip(aims, shapes if role == "surface" else ()):
            if shape.type == "nurbsSurface":  # it has no faces to part
                continue
            self._part(shape, int(source.get("split", RigGraph.RIVET_MESH["split"])))
            rivet = MaRivet.of(self.values, shape)
            if rivet is not None and not rivet.told():
                raise RigRefusal(f"{shape.name} has a face of more than four corners that is not flat, or not evenly smooth, and Maya fills that its own way")
        up_ref, up = params.get("up_ref") or {}, self._source(record, "up")
        kind = up_ref.get("kind")
        above = str(up["id"]) if up is not None and kind in ("object", "object_axis") else None
        turned, skip = map(math.degrees, self.values.three(driven, "rotate")), self._skips(driven, params.get("skip") or {})
        keyed = [end for end in self._keyed(driven, "rotate") if f"r{end[1][-1].lower()}" not in skip]
        own = {attr: self.values.source(node, attr) for node, attr in keyed}
        self._free(*keyed)
        # Maya aims at the weighted mean of its targets: one constraint of them all.
        aimed = [(self._require(source["id"]), self._literal(source.get("weight", 1.0))) for source in aims]
        made = self._constraint(MaEval.AIMS[role], driven, aimed, skip, record.name, aside=params.get("aside"))
        for index, (shape, plug) in enumerate(shapes):
            ma.wire(shape, plug, made, f"tg[{index}].tgm")
        self._weigh(record, made)
        aim, up_axis = params.get("aim_axis") or (1.0, 0.0, 0.0), params.get("up_axis") or (0.0, 1.0, 0.0)
        after, held, plays = None, params.get("offset"), self._plays(params.get("offset"))  # what turns it once it is aimed
        if not plays and not any(map(RigOp.moving, (*aim, *up_axis))):
            aim, up_axis = self._turns(driven, aim), self._turns(driven, up_axis)
            if held:
                after = MaMatrix.rotation([math.radians(v) for v in self._between(driven, driven, held)], self._order(driven))
                if kind:
                    aim, up_axis, after = self._squared(aim, up_axis, after)
        elif not plays:  # told in what turns its ``rotate``, as that is
            after = MaMatrix.product(MaMatrix.inverse(self._frame(driven)), self._still_turn(held, "past"), self._still_turn(held, "rotate"))
        none = after is None or RigVerify.worst(abs(a - b) for a, b in zip(after, MaMatrix.IDENTITY)) < 1e-9
        if role != "target" and (plays or not none):
            raise RigRefusal(f"Maya's {MaEval.AIMS[role]} holds its node off by no turn")
        self._put_way(record, made, "aimVector", aim)
        if kind or params.get("up_axis"):  # with no reference Maya uses none: its own default stays
            self._put_way(record, made, "upVector", up_axis)
        vector, told = up_ref.get("axis"), None if above is None else lambda way: self._up_by(above, way)[1]
        if above is not None:
            by = self._world_of(above)
            ma.put(made, "wut", 1 if kind == "object" else 2)
            ma.wire(*(self._stands_at(by[0]) if kind == "object" and above not in self._derived else by), made, "wum")
        elif kind == "point":
            self._faces_point(made, up_ref)
        elif kind == "axis":
            ma.put(made, "wut", 3)
            vector, told = up_ref.get("vector") or (0.0, 0.0, 1.0), self._world
        else:
            ma.put(made, "wut", 4)
        if vector:
            self._put_way(record, made, "worldUpVector", vector, told)
        if up_ref.get("along"):  # another rule there than Maya's own
            ma.give(made, MaEval.ALIGNED, [round(float(v), 9) + 0.0 for v in self._world(up_ref["along"])])
        if not none:
            self._three(made, "o", [round(math.degrees(v), 9) + 0.0 for v in MaMatrix.euler(after, self._order(driven))])
        if plays:
            self._play_offset(record, made, params["offset"], driven, None, {"rotate": "offset"})
        held = self.channels.own_place(driven) if "blend" not in params else None
        self._three(made, "rsrr", turned if held is None else held[1])
        self._taken(record, driven, made, params, own)

    def _put_way(self, record: Any, made: MaNode, attr: str, way: Sequence[Any], told: Optional[Callable[[Sequence[float]], Sequence[float]]] = None) -> None:
        """Set the three numbers *attr* of the constraint *made*, which is *record*, to the *way* the graph
        states, each a number or what plays it, *told* along the axes the file holds it by.

        Raises:
            RigRefusal: One plays along none of those."""
        if not any(map(RigOp.moving, way)):
            self._three(made, attr, way if told is None else told(way))
            return
        rows = [list(row) if told is None else told(row) for row in ([float(at == index) for at in range(3)] for index in range(3))]
        for at, axis in enumerate("XYZ"):
            parts = [(round(row[at], 9), value) for row, value in zip(rows, way) if abs(row[at]) > 1e-6]
            if len(parts) != 1:
                raise RigRefusal(f"{made.name}: a key or a wire plays its {attr}, along axes Maya has none of")
            self._dial(record, made, f"{attr}{axis}", parts[0][1], "animCurveTU", parts[0][0])

    def _faces_point(self, made: MaNode, up_ref: Mapping[str, Any], within: Optional[Tuple[MaNode, str]] = None) -> None:
        """Turn the up of *made* toward a still place of the world (``up_ref`` of kind ``point``),
        as Maya holds one whose up object is gone: by the matrix it left (*within*:
        :meth:`_told_in`)."""
        self.scene.put(made, "wut", 1)
        self._feed_matrix(made, "wum", self._told_in([*MaMatrix.IDENTITY[:12], *self._point(up_ref["at"]), 1.0], within, made))

    def _told_in(self, whole: Union[List[float], Tuple[MaNode, str]], within: Optional[Tuple[MaNode, str]], made: MaNode) -> Union[List[float], Tuple[MaNode, str]]:
        """The matrix *whole* of the world (an output, or numbers) as *made* reads it, whose
        own space is another node's (*within*, that node's inverse)."""
        return whole if within is None else (self._product(f"{made.name}_{'up' if made.type == 'motionPath' else 'mesh'}_multMatrix1", [whole, within]), "o")

    @classmethod
    def _squared(cls, aim: Sequence[float], up: Sequence[float], after: Matrix) -> Tuple[List[float], List[float], Matrix]:
        """An aim by the axes *aim* and *up*, turned by *after* once it is aimed, said as
        Maya's own *maintain offset* says one: by two of the node's own six axes, those
        nearest, and one turn after. The two say the same: an aim by any axes is one by the
        nearest two and the turn between. Only along its up do they part, where Maya turns the
        axis it aims by the shortest way: axes that are none of the six, which the turn takes
        back onto two of them, are those two, with no turn after."""

        def frame(one: Sequence[float], two: Sequence[float]) -> Matrix:
            x = [v / math.sqrt(MaMatrix.dot(one, one)) for v in one]
            y = [b - MaMatrix.dot(x, two) * a for a, b in zip(x, two)]
            y = [v / math.sqrt(MaMatrix.dot(y, y)) for v in y]
            return [*x, 0.0, *y, 0.0, *MaMatrix.cross(x, y), 0.0, 0.0, 0.0, 0.0, 1.0]

        def nearest(way: Sequence[float], but: Optional[int] = None) -> Tuple[int, List[float]]:
            at = max((i for i in range(3) if i != but), key=lambda i: (round(abs(way[i]), 6), -i))
            return at, [math.copysign(float(i == at), way[i]) + 0.0 for i in range(3)]

        square = lambda axes: all(sorted(map(abs, axes[row : row + 3]))[1] < 1e-6 for row in (0, 4))  # noqa: E731
        said = frame(aim, up)
        bare = MaMatrix.mul(said, MaMatrix.inverse(after))
        own = square(bare) and not square(said)
        at, first = nearest((bare if own else said)[0:3])
        second = nearest((bare if own else said)[4:7], at)[1]
        return first, second, list(MaMatrix.IDENTITY) if own else MaMatrix.product(after, MaMatrix.inverse(said), frame(first, second))

    # ------------------------------------------------------------------ chains
    def _handle(self, record: Any, solver: str, held: Optional[MaNode] = None) -> Tuple[MaNode, List[MaNode]]:
        """An IK handle over *record*'s chain, standing at its end, and the chain's joints:
        *held* where one stands there already (:meth:`_handled`), else one made, named as the
        source called it."""
        ma = self.scene
        chain = [self._require(node_id) for node_id in record.target.get("chain") or ()]
        tip = self._tip(record, chain[-1]) if chain else None
        if len(chain) < (1 if tip else 2):
            raise RigRefusal("an IK record needs a chain, and where it ends")
        path = [ma.nodes[uid] for uid in ma.chains(chain[-1].id)[0]]
        path = [node for node in path[path.index(chain[0]) :] if ma.is_a(node, "joint")] if chain[0] in path else []  # a group between them it turns none of
        if not path or any(node not in path for node in chain):
            raise RigRefusal(f"{chain[-1].name} hangs under {chain[0].name} by no chain of joints")
        world = self.values.world(path[-1])
        turned = path if tip else path[:-1]
        if solver != "ikSplineSolver":
            stands = [*turned, *path[len(turned) :]]
            for joint, turn in zip(turned, self._preferred(turned, tip or self.values.bone_to(path[-1]))):
                self._three(joint, "pa", turn)
            tip = self._evened(turned, stands, tip)
        if "blend" not in record.params:  # one taken in part mixes its joints' own turns in
            self._free(*(end for joint in turned for end in self._keyed(joint, "rotate")))
        beside = turned[-1] if tip else ma.nodes[path[-1].parents[0]]
        effector = self._make("ikEffector", record.params.get("effector") or "effector#", beside, 'setAttr ".v" no', 'setAttr ".hd" yes')
        if tip:
            world = [*world[:12], *MaMatrix.point(tip, world), 1.0]
            self._three(effector, "t", tip)
        # Its end joint's own place, and never what a network moves that by, by its offset parent
        # matrix: the source's chain ends at its last bone, wherever a constraint takes what hangs
        # there, and a network that reads the chain would be part of its solve, which Maya's
        # parallel evaluation then plays from what the frame before left (``MaIk.loops``).
        for plug in () if tip else ("tx", "ty", "tz"):
            ma.wire(path[-1], plug, effector, plug)
        handle = held if held is not None and self._handled(held, record) else None
        if handle is None:  # the mechanism's own part: under what holds all of it, where the chain ends
            # A single chain's turns the chain from a pose told in what that hangs in: under that.
            home = next((ma.nodes[uid] for uid in path[0].parents), None) if solver == "ikSCsolver" else self._over(record)
            # An IK is a constraint where its record comes from, which draws nothing: its
            # handle is hidden, as its effector is (what is moved is its goal).
            handle = self._make("ikHandle", record.name or "ikHandle1", home, 'setAttr ".v" no', *self._on_curve(record))
            own = world if home is None else MaMatrix.mul(world, MaMatrix.inverse(self.values.world(home)))
            self._three(handle, "t", own[12:15])
            if solver == "ikSCsolver":  # its turn is the plane the chain bends in: the one it rests in
                own = self._leans(turned)[-1]
                own = own if home is None else MaMatrix.mul(own, MaMatrix.inverse(self.values.world(home)))
            self._three(handle, "r", map(math.degrees, MaMatrix.euler(MaMatrix.parts(own)[2], 0)))
        self._lead(handle, whatever=True)
        if record.params.get("rank", 1) > 1:  # of those that share a joint the one solved last takes it (``MaIk.chains``)
            ma.put(handle, "hpr", int(record.params["rank"]))
        ma.wire(path[0], "msg", handle, "hsj")
        ma.wire(effector, "hp", handle, "hee")
        ma.wire(self._solver(solver, path[0]), "msg", handle, "hsv")
        self.values.forget(wires=True)
        return handle, path

    def _started(self, joint: MaNode) -> Matrix:
        """How *joint* turns what it holds, in the axes it hangs in, at the angle it prefers."""
        turn = MaMatrix.rotation(self.values.three(joint, "preferredAngle"), int(self.values.number(joint, "rotateOrder")))
        return MaMatrix.product(self._axis(joint), turn, MaMatrix.rotation(self.values.three(joint, "jointOrient")))

    #: How far off straight (degrees) a limb starts whose joints' keys tell how each stands.
    READY = 2.0

    def _readied(self, joints: Sequence[MaNode], ends: Sequence[Sequence[float]]) -> None:
        """Have the solve of a limb whose own keys tell how its two *joints* stand (:meth:`_hold`)
        start from it all but straight (:attr:`READY`), bent as it was, its first joint at rest:
        Maya folds a limb by the second alone, and turns the first along as it opens it past where
        it starts, off its hinge where their axes stand off that. *ends*: where the bone of each
        ends, in its own axes."""
        values, (first, second), (before, after) = self.values, joints, ends
        prefers = self._started(second)
        out = MaMatrix.vector(after, prefers)
        hinge = MaMatrix.cross(before, out)
        size = math.sqrt(MaMatrix.dot(hinge, hinge))
        less = math.radians(self.READY) - math.atan2(size, MaMatrix.dot(before, out))
        if less >= 0.0:
            return
        starts = MaMatrix.product(prefers, MaMatrix.about([v / size for v in hinge], less), MaMatrix.inverse(MaMatrix.rotation(values.three(second, "jointOrient"))))
        self._three(second, "pa", map(math.degrees, MaMatrix.euler(MaMatrix.mul(MaMatrix.inverse(self._axis(second)), starts), int(values.number(second, "rotateOrder")))))
        self._three(first, "pa", (0.0, 0.0, 0.0))
        values.forget(wires=True)

    @staticmethod
    def _hinged(hinge: Sequence[float], along: Sequence[float], order: int, orient: Matrix, prefers: Matrix) -> Matrix:
        """The orient, in the axes a joint hangs in, one axis of which is *hinge*, for a joint
        that rests at *orient* and *prefers* a turn there with its bone *along*: its own axes
        turned the least, a few degrees about its bone, where that turn is then about the hinge
        alone. Else the one whose last axis of rotate order *order* that is, and at which that
        turn has none about the order's middle axis: any there tilts the first axis onto the
        hinge, and the bend with it."""
        rows = [orient[4 * at : 4 * at + 3] for at in range(3)]
        near = max(range(3), key=lambda at: abs(MaMatrix.dot(rows[at], hinge)))
        over = math.copysign(1.0, MaMatrix.dot(rows[near], hinge))
        frame = MaMatrix.mul(MaMatrix.parts(orient)[2], MaIk.swing([over * v for v in rows[near]], hinge))
        axis = MaMatrix.mul(orient, MaMatrix.inverse(frame))
        starts = MaMatrix.euler(MaMatrix.product(MaMatrix.inverse(axis), prefers, axis), order)
        if max(abs(angle) for at, angle in enumerate(starts) if at != near) < _MaRigBuilderInternal.HINGE:
            return frame
        first, middle, last = ("xyz".index(axis) for axis in MaMatrix.ORDERS[order])
        size = math.sqrt(MaMatrix.dot(hinge, hinge))
        rows: List[Any] = [None, None, None]
        rows[last] = [v / size for v in hinge]
        size = math.sqrt(MaMatrix.dot(along, along))
        rows[first] = [v / size for v in along]
        rows[middle] = MaMatrix.cross(rows[last], rows[first])
        if (middle - first) % 3 != 1:
            rows[middle] = [-v for v in rows[middle]]

        def matrix(rows: Sequence[Sequence[float]]) -> Matrix:
            return [*rows[0], 0.0, *rows[1], 0.0, *rows[2], 0.0, 0.0, 0.0, 0.0, 1.0]

        axis = MaMatrix.mul(orient, MaMatrix.inverse(matrix(rows)))
        turn = MaMatrix.product(MaMatrix.inverse(axis), prefers, axis)
        a, b = turn[4 * first + last], turn[4 * middle + last]
        if math.hypot(a, b) > 1e-12:
            c, s = b / math.hypot(a, b), -a / math.hypot(a, b)
            u, v = rows[first], rows[middle]
            rows[first], rows[middle] = [c * x + s * y for x, y in zip(u, v)], [c * y - s * x for x, y in zip(u, v)]
        return matrix(rows)

    #: How far (radians) a joint's turn may stand off a hinge and be about it alone.
    HINGE = 1e-5

    def _hold(self, joint: MaNode, whole: str) -> List[MaNode]:
        """Hold each channel of *joint*'s turn that nothing sets at what it is, by one key,
        but the axes the solve sets *whole* (in the graph's axes): Maya mixes an IK with a
        joint's own turn only where something sets it, and turns any other channel by the
        whole solve, its own forgotten. The key says so of itself (``MaEval.HOLDS``)."""
        made: List[MaNode] = []
        free = {max(range(3), key=lambda at: abs(own[at])) for own in (self._own(joint, [float(a == axis) for a in "xyz"]) for axis in whole)}
        for axis in set(range(3)) - free:
            plug = f"rotate{'XYZ'[axis]}"
            if self.values.source(joint, plug) is None:
                made.append(self._held_by_key(joint, plug, "animCurveTA", math.degrees(self.values.own(joint, plug))))
        self.values.forget(wires=True)
        return made

    def _held_by_key(self, node: MaNode, plug: str, kind: str, value: float) -> MaNode:
        """The one key, on a curve of *kind*, that holds *plug* of *node* at *value*, in the
        unit the curve shows, and says so of itself (``MaEval.HOLDS``)."""
        curve = self._make(kind, f"{node.name}_{plug}")
        self.scene.run(curve, "ktv[]", ["1", repr(value)], 2)
        self.scene.give(curve, MaEval.HOLDS, True)
        self.scene.wire(curve, "o", node, plug)
        return curve

    def _preferred(self, joints: Sequence[MaNode], end: Sequence[float]) -> List[List[float]]:
        """The turn, in degrees, each of *joints* starts a solve from: its bone's own
        (``MaChannels.own_place``: the other app's solver starts from a bone's channels and
        Maya's from the angle its joint prefers, so the two are one fact), and the way it
        stands now where the source tells none, or where its own leave the chain straight,
        which Maya's solver would not bend (one joint only turns). *end*: where the chain
        ends, in the last."""
        own = [self.channels.own_place(joint) for joint in joints]
        if None not in own:
            turns = [[float(v) for v in place[1]] for place in own]
            if len(joints) == 1:
                return turns
            runs = [*(self.values.bone_to(joint) for joint in joints), end]
            for joint, turn, before, after in zip(joints[1:], turns[1:], runs[1:], runs[2:]):
                order = int(self.values.number(joint, "rotateOrder"))
                spun = MaMatrix.product(self._axis(joint), MaMatrix.rotation(list(map(math.radians, turn)), order), MaMatrix.rotation(self.values.three(joint, "jointOrient")), self.values.past_groups(joint))
                off = MaMatrix.cross(before, MaMatrix.vector(after, spun))
                if MaMatrix.dot(off, off) > (self.STRAIGHT**2) * MaMatrix.dot(before, before) * MaMatrix.dot(after, after):
                    return turns
        return [list(map(math.degrees, self.values.three(joint, "rotate"))) for joint in joints]

    def _leans(self, joints: Sequence[MaNode], said: Optional[Sequence[Tuple[Sequence[float], Sequence[float]]]] = None) -> List[Matrix]:
        """The world matrix of each of *joints* as each stands at the angle it prefers, where a
        solve starts from, whatever frame the scene stands at. *said*: the angles, in radians, and
        the place of each, for those it holds."""
        values, out = self.values, []
        for joint, (angles, place) in zip(joints, said or [(values.three(joint, "preferredAngle"), values.three(joint, "translate")) for joint in joints]):
            turn = MaMatrix.rotation(angles, int(values.number(joint, "rotateOrder")))
            above = MaMatrix.mul(values.past_groups(joint), out[-1]) if out else values.above(joint)
            out.append(MaMatrix.mul(values.jointed(joint, turn, place), above))
        return out

    #: The digits an app of single precision may be sure of, of the greatest number it holds.
    SURE = (7, 6)

    @staticmethod
    def _sure(numbers: Sequence[float], size: float, digits: int) -> List[float]:
        """*numbers* by the first *digits* of *size*, or of the greatest of them where that is more."""
        size = max(size, *map(abs, numbers))
        return [round(v, digits - 1 - math.floor(math.log10(size))) + 0.0 for v in numbers] if size else list(numbers)

    def _evened(self, turned: Sequence[MaNode], stands: Sequence[MaNode], tip: Optional[Sequence[float]]) -> Optional[Sequence[float]]:
        """State where the joints *stands* of a chain are, and the angles those the solver turns
        (*turned*) prefer, by the digits that are sure, where by those two of them stand as far off
        its line on either side: Maya bends it by the farther, however little (``MaIk.hinge``).
        Returns where it ends in the last joint, no joint of its own (*tip*), by them too.

        A place is as sure as where the chain stands, whose digits that app holds, in the size of
        what it hangs in: by its own numbers alone, a zigzag far from the origin came home bent the
        other way."""
        values = self.values
        places = [*(values.three(joint, "translate") for joint in stands), *([tip] if tip else ())]
        prefers = [values.three(joint, "preferredAngle") for joint in turned]
        stood = self._leans(turned)
        reach = max(abs(v) for at in stood for v in at[12:15])
        reaches = [reach / min(map(abs, MaMatrix.parts(at)[0])) for at in stood]
        for digits in self.SURE if len(turned) > 2 else ():
            ends = [places[0], *(self._sure(place, reach, digits) for place, reach in zip(places[1:], reaches))]
            turns = [self._sure([math.degrees(v) for v in turn], math.degrees(1.0), digits) for turn in prefers]  # it holds a turn as numbers up to one
            held = self._leans(turned, [(list(map(math.radians, turn)), end) for turn, end in zip(turns, ends)])
            spots = [*(at[12:15] for at in held), MaMatrix.point(ends[-1], held[-1] if tip else MaMatrix.mul(values.past_groups(stands[-1]), held[-1]))]
            first, *others = MaIk.farthest([[b - a for a, b in zip(p, q)] for p, q in zip(spots, spots[1:])]) or [()]
            if any(MaMatrix.dot(first, other) < 0.0 for other in others):
                for plug, joints, numbers in (("t", stands[1:], ends[1:]), ("pa", turned, turns)):
                    for joint, three in zip(joints, numbers):
                        self._three(joint, plug, three)
                return ends[-1] if tip else None
        return tip

    def _over(self, record: Any) -> Optional[MaNode]:
        """The lowest node that holds every node *record* ties (its chain, its curve, what
        it reaches for or faces): what a part made for the record hangs under, as a rig
        keeps a handle beside what it leads; ``None`` where the world alone holds them
        (where Maya makes a handle)."""
        ma = self.scene
        # What a pole's direction is told in the axes of is no node the IK ties: it is this one.
        held = {source["id"] for source in record.sources if source.get("role") == "pole"} if record.params.get("pole_ref") else set()
        share = self._own_plug(record, record.params.get("blend"))
        if share is not None:  # a plug of the handle this is worked out for, not made yet
            held.add(RigGraph.split_plug(share)[0])
        ways = [ma.chains(self._require(node_id).id)[0][:-1] for node_id in record.node_ids() if node_id not in held]
        shared = None
        for level in zip(*ways):
            if len(set(level)) != 1:
                break
            shared = level[0]
        return ma.nodes[shared] if shared is not None else None

    def _tip(self, record: Any, joint: MaNode) -> Optional[List[float]]:
        """Where *record*'s chain ends, where no joint stands at it: the end the graph states
        in the last joint's own axes, in the axes and the unit the file's *joint* holds
        (:class:`MaChannels`: a bone's tail is down its Y, in meters)."""
        tip = record.params.get("tip")
        return self._within(joint, tip) if tip else None

    def _handled(self, node: MaNode, record: Any) -> bool:
        """Make *node* the IK handle of *record*, where it is the one the source made: the
        node the record is named after (the other app lands a handle as a plain node of its
        name), a transform drawing nothing but a locator (a handle draws itself: the locator
        goes), wherever it stands: an IK's is its goal, out of the chain's reach or not, and
        a spline IK's curve leads. A goal whose own turn holds the chain's plane is it, whatever
        the record is named. Taken back with the record, its locator too."""
        ma, rolled = self.scene, (record.params.get("pole_ref") or {}).get("kind") == "goal"
        if node.type != "transform" or not rolled and (not record.name or node.name != record.name):
            return False
        shapes = [ma.nodes[uid] for uid in node.children if ma.is_a(ma.nodes[uid], "shape")]
        if any(shape.type != "locator" or shape.sources or shape.outs for shape in shapes):
            return False
        ma.drop(*(shape.id for shape in shapes))
        ma.retype(node, "ikHandle")  # what it was given of a handle's own (its share) is its own again
        self._curves_as(node)
        ma.say(node, *self._on_curve(record))
        return True

    def _curves_as(self, node: MaNode) -> None:
        """Have each curve that keys *node* be of the kind its channel is there, its keys as
        they read: a number given to one node (a twist) is an angle of another, the slope of
        its tangents held in radians."""
        for plug, (uid, _plug) in node.sources.items():
            made = self.scene.nodes[uid]
            row = self.scene.row(node, plug) if made.type in ("animCurveTU", *MaParts.CURVES.values()) else None
            kind = made.type if row is None else MaParts.CURVES.get(row[1], "animCurveTU")
            if kind != made.type:
                keys = self.values.key_curve(made, float(self.values.fps), 1.0 / self.values.shown(made))
                self.scene.retype(made, kind)
                MaParts(self.scene).key(made, keys)

    @staticmethod
    def _on_curve(record: Any) -> Tuple[str, ...]:
        """What a handle says of where *record*'s chain starts: a spline chain's Root on
        curve, but for one that starts where its first joint stands. It tells any other solver
        nothing, as Maya writes none of its handles."""
        return ('setAttr ".roc" yes',) if record.op == "spline_ik" and _MaRigBuilderInternal._roots(record.params) else ()

    @staticmethod
    def _roots(params: Mapping[str, Any]) -> bool:
        """Whether a ``spline_ik`` of *params* stands its first joint on its curve, whatever that
        joint's own place is; else the chain starts at that place."""
        return bool(params.get("root_on_curve", True)) and not params.get("carried")

    def _solver(self, kind: str, joint: MaNode) -> MaNode:
        """The one solver of *kind* in the namespace of *joint*, as each file Maya references has its own: it
        bends a chain by the one set up before it on its solver (``MaIk.scale``), and no other file's is."""
        name = MaText.named_after(kind, joint.name)
        held = next((node for node in self.scene.nodes.values() if node.type == kind and MaText.named_after(kind, node.name) == name), None)
        if held is None:
            with self._history.of(""):  # no record's: what is taken back leaves it, as Maya does
                held = self.scene.make(kind, name)
                self.scene.wire(held, "msg", self.scene.find("ikSystem")[0], "sol", "-na")
        return held

    def _build_ik(self, record: Any, params: Mapping[str, Any]) -> None:
        if params.get("bend"):  # as another app's solver bends it, which none of Maya's does
            MaReach.build(self, record, params)
            return
        ma, values = self.scene, self.values
        goal, pole = self._source(record, "goal"), self._source(record, "pole")
        goal = self._require(goal["id"]) if goal else None
        pole = self._require(pole["id"]) if pole else None
        chain = [self._require(node_id) for node_id in record.target.get("chain") or ()]
        tip = self._tip(record, chain[-1]) if chain else None
        solver, led = MaIk.WRITTEN.get(str(params.get("solver")), "ikRPsolver"), None
        if params.get("turns_end"):  # its last joint is the goal's to turn: the rest reach for where that one starts
            led, tip = (chain[-1], tip) if tip else (chain[-2], values.bone_to(chain[-1])), None
            chain, solver = chain[: chain.index(led[0]) + 1], "ikRPsolver"
            chained = {**record.target, "chain": record.target["chain"][: len(chain)]}
            record = dataclasses.replace(record, target=chained, params={name: said for name, said in params.items() if name != "tip"})
        worlds = [values.world(node) for node in chain]
        stands = [world[12:15] for world in worlds] + ([MaMatrix.point(tip, worlds[-1])] if tip else [])
        handle, path = self._handle(record, solver, None if led else goal)
        MaReach.keep(self, handle, params)
        blend = params.get("blend")
        if blend is not None and blend != 1.0:
            self._dial(record, handle, "ikBlend", blend)
        turned, held_by = (path if tip else path[:-1]), set()
        if blend is not None:
            whole = params.get("whole") or ()
            for at, joint in enumerate(turned):
                held_by.update(node.id for node in self._hold(joint, whole[at] if at < len(whole) else ""))
        if blend == 1.0:
            self._beneath[record.id] = turned
        if params.get("solver") != "single_chain":  # each app bends that one its own way
            ends = [values.bone_to(joint) for joint in path[1:]] + ([list(tip)] if tip else [])
            self._bends[record.id] = turned, ends, held_by
        if params.get("hinged"):  # before its twist is told off the way it bends
            halved = self._halved.setdefault(record.id, set())
            under = lambda: {solve.handle.id: solve.hinged for solve in values.solve_of(handle).beneath.values()}  # noqa: E731
            were = under()
            for first in (False, True):
                if values.solve_of(handle).hinged:
                    break
                if first and blend is not None and len(turned) > 1:  # its own keys, of any turn, are of the axes it has
                    self._readied(turned, ends)
                else:  # the axes of its first count too, where it opens past how it starts
                    halved.update(self._split(record.id, first))
            if any(were[handle] and not bends for handle, bends in under().items()):
                raise RigRefusal(f"{turned[0].name} bends about a hinge of another handle's too")
            far, turn = values.solve_of(handle).leans
            if far > self.AWAY:
                raise RigRefusal(f"{turned[-1].name} bends off its own axes, and more than its keys turn it: no solve of Maya's bends it so")
            if far > MaIk.HINGED:  # as near as what a record is held to, and named
                self._leaning[record.id] = {"measured": far, "unit": "cm", "degrees": turn}
        if led:
            self._led(record, handle, goal, *led, "blend" in params)
        elif goal is not None and handle is not goal:
            # The other app's IK reaches for where its goal stands, whatever way the goal
            # turns: the handle stands there, held by its place alone, with no offset. It
            # is the one form a handle is made in, which the reader takes back as the goal
            # (``MaRigReading._goal_of``).
            above = ma.chains(handle.id)[0][:-1]
            place = values.world(goal)
            if above:
                place = MaMatrix.mul(place, MaMatrix.inverse(values.world(ma.nodes[above[-1]])))
            self._three(handle, "t", place[12:15])
            self._constraint("pointConstraint", handle, [(goal, 1.0)])
        ref = params.get("pole_ref")
        if ref and ref.get("kind") == "goal":  # a single chain's: the handle's own turn, or the turn of what it stands for
            if goal is not None and handle is not goal:
                self._constraint("orientConstraint", handle, [(goal, 1.0)])
            return
        if ref:
            said, now = self._traded(record, handle, "poleVector", self._pole_vector(handle, pole, ref))
            self._three(handle, "poleVector", [stands if isinstance(value, dict) else value * by for (value, by), stands in zip(said, now)])
            for axis, (value, by) in zip("XYZ", said):
                if isinstance(value, dict):
                    self._dial(record, handle, f"poleVector{axis}", value, scale=by)
            self._twisted(record, handle, chain, worlds)
            return
        # A pole vector is told in what the handle hangs under.
        above = next((ma.nodes[uid] for uid in handle.parents), None)
        beside = lambda way: way if above is None else MaMatrix.vector(way, MaMatrix.inverse(values.world(above)))  # noqa: E731
        if pole is None:  # the way its bend points, or it would turn to Maya's own
            self._three(handle, "poleVector", beside(self._bend(stands)))
            return
        made = self._make("poleVectorConstraint", params.get("pole_name") or f"{handle.name}_poleVectorConstraint1", handle, 'setAttr ".erp" yes')
        self._target(made, 0, pole, 1.0, self.CONSTRAINTS["pointConstraint"][0])
        ma.wire(handle, "pim", made, "cpim")
        ma.wire(path[0], "pm", made, "ps")
        ma.wire(path[0], "t", made, "crp")
        # Where it holds the pole from where the chain starts: what Maya notes on one as it makes it.
        self._three(made, "rst", beside([a - b for a, b in zip(values.world(pole)[12:15], stands[0])]))
        for axis in "xyz":
            ma.wire(made, f"ct{axis}", handle, f"pv{axis}")
        self._twisted(record, handle, chain, worlds)

    def _led(self, record: Any, handle: MaNode, goal: MaNode, end: MaNode, tip: Sequence[float], keyed: bool) -> None:
        """Have *goal* turn *end*, the joint the chain of *handle* reaches for, as well as lead it:
        the handle held off the goal where that joint starts for its *tip* to be at the goal,
        turned as the joint, and the joint turned as the handle. Read back by
        ``MaRigReading._turned_end``. *keyed*: over what the joint holds of its own."""
        ma, values = self.scene, self.values
        world, stood, at = values.world(end), self._stood(end), values.world(goal)
        turn = MaMatrix.product(MaMatrix.inverse(self._frame(end)), self._frame(goal))
        spun = MaMatrix.product(turn, MaMatrix.parts(at)[2])
        way = MaMatrix.vector([v * size for v, size in zip(tip, MaMatrix.parts(world)[0])], spun)
        start = [a - b for a, b in zip(at[12:15], way)]
        above = next((ma.nodes[uid] for uid in handle.parents), None)
        back = list(MaMatrix.IDENTITY) if above is None else MaMatrix.inverse(values.world(above))
        self._three(handle, "t", MaMatrix.point(start, back))
        self._three(handle, "r", map(math.degrees, MaMatrix.euler(MaMatrix.parts(MaMatrix.mul(spun, back))[2], 0)))
        held = self._constraint("parentConstraint", handle, [(goal, 1.0)])
        self._three(held, "tg[0].tot", MaMatrix.point(start, MaMatrix.inverse(at)))
        self._three(held, "tg[0].tor", [round(math.degrees(v), 9) + 0.0 for v in MaMatrix.euler(turn, 0)])
        own = {attr: values.source(node, attr) for node, attr in self._keyed(end, "rotate")}
        self._free(*self._keyed(end, "rotate"))
        made = self._constraint("orientConstraint", end, [(handle, 1.0)])
        if keyed:
            self._mixes(record, end, made, {"blend": 1.0}, own)
        else:
            self._rest(made, end, stood[1])
        values.forget(wires=True)

    #: How far a chain may stand from its place, of its length, and be there: what an app's
    #: own solver, in single precision, leaves.
    A_MISS = 1e-5

    def _twisted(self, record: Any, handle: MaNode, chain: Sequence[MaNode], stood: Sequence[Matrix]) -> None:
        """Turn the bend of the *chain* of *handle* off its pole's plane by the twist *record*
        states, in degrees, where that is what stands it where it *stood*: Maya's own solve
        leaves the plane a little by itself where a joint's axes stand off its bend
        (``MaIk``), which an app that bends about a hinge can only have said as a twist. One
        that brings the chain less than half the way there is that. A chain that takes a
        part of its solve, or whose joints another turns too, shows no such thing: its twist is stated. One that stands straight shows
        it by its joints' turns alone, which count beside their places. One that moves is the
        plug or the keys that say it. A lone joint's is stated too, from the axis of its own that
        Maya holds its plane by (``MaIk.lone_twist``): its place shows none."""
        params = record.params
        twist, lone = params.get("twist"), len(chain) == (1 if "tip" in params else 2)
        least = -MaIk.lone_twist(self._tip(record, chain[-1]) or self.values.bone_to(chain[-1])) if lone else 0.0
        if isinstance(twist, dict) or lone:
            self._dial(record, handle, "twist", twist or 0.0, "animCurveTA", offset=least)
            return
        if not twist:
            return

        def misses() -> float:
            self.values.forget(wires=True)
            return max(self.apart(was, self.values.world(joint)) for was, joint in zip(stood, chain))

        without = misses() if params.get("blend") is None and record.id not in self._retaken else None
        size = sum(math.dist(a[12:15], b[12:15]) for a, b in zip(stood, stood[1:]))
        if without is not None and without <= self.A_MISS * size:
            return
        before = self._history.mark()
        self.scene.put(handle, "twist", float(twist))
        if without is not None and misses() > without / 2.0:
            self._history.back(before)
            self.values.forget(wires=True)

    def _traded(self, record: Any, node: MaNode, vector: str, said: Sequence[Tuple[Any, float]]) -> Tuple[List[Tuple[Any, float]], List[float]]:
        """``(what sets each number of the direction *vector* of *node*, what each stands at)``,
        as *said* on the file's axes (``RigGraph.turned``). One the node holds itself on another
        of the graph's axes goes where that axis is here: the keys it has with it, and what a
        record sets it by set there (:attr:`_owned`)."""
        values, said, now = self.values, list(said), list(self.values.three(node, vector))
        stood, moves = list(now), []
        for at, (value, by) in enumerate(said):
            held = self._held(value["plug"]) if RigGraph.is_plug(value) else None
            if held is not None and held[0] is node and held[1][:-1] == vector and (held[1], by) != (f"{vector}{'XYZ'[at]}", 1.0):
                moves.append((at, value["plug"], held[1], by, values.source(node, held[1])))
                now[at] = stood["XYZ".index(held[1][-1])] * by
        scene = MaTextScene(self.scene, values)
        keys = {at: {"keys": scene.key_curve(fed[0]).to_dict()} for at, _plug, _held, _by, fed in moves if fed and fed[0].is_time_curve}
        self._free(*[(node, attr) for _at, _plug, attr, _by, _fed in moves])
        for at, plug, _attr, by, _fed in moves:
            if at in keys:
                said[at] = keys[at], by
            else:
                self._owned[plug] = record.id, node, f"{vector}{'XYZ'[at]}", by, 0.0
        return said, now

    def _pole_vector(self, handle: MaNode, pole: Optional[MaNode], ref: Mapping[str, Any]) -> List[Tuple[Any, float]]:
        """The direction *ref* (``pole_ref``) holds the plane of a chain by, in the axes of
        what its *handle* hangs under, where Maya reads it: the world's, or that of the node
        *pole*. Each of its three numbers as ``(its value, times what)`` (``RigGraph.turned``)."""
        above = next((self.scene.nodes[uid] for uid in handle.parents), None)

        def held(way: Sequence[float]) -> Sequence[float]:
            way = self._own(pole, way) if pole is not None else self._world(way)
            if above is pole:
                return way
            way = MaMatrix.vector(way, self.values.world(pole)) if pole is not None else way
            return MaMatrix.vector(way, MaMatrix.inverse(self.values.world(above))) if above is not None else way

        ways = [held([float(at == axis) for at in range(3)]) for axis in range(3)]
        return RigGraph.turned(ref.get("axis" if pole is not None else "vector") or (0.0, 1.0, 0.0), list(zip(*ways)))

    @classmethod
    def _bend(cls, points: Sequence[Sequence[float]]) -> List[float]:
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
        return [v / length for v in most] if length > cls.SAME_NUMBER else [0.0, 1.0, 0.0]

    #: The controls of a spline handle's twist that its *Advanced Twist* reads.
    ADVANCED = ("dTwistStart", "dTwistEnd", "dTwistRampMult")

    def _spun(self, record: Any, handle: MaNode, twist: Mapping[str, Any], faced: bool) -> None:
        """Turn the joints of the spline *handle* along their chain as *twist* says: Maya's own
        Total twist where it turns them evenly from none, else *Advanced Twist*'s Start/End
        or its Ramp, a color at each joint, which only a chain *faced* some way up has."""
        ma, kind = self.scene, twist.get("distribution", "linear")
        said = [value["plug"].rsplit(".", 1)[-1] for value in twist.values() if RigGraph.is_plug(value)]
        if kind == "linear" and not set(said) & set(self.ADVANCED):
            dials = {"twist": twist.get("end", 0.0)}
        elif not faced:
            raise RigRefusal(f"a spline_ik's {kind} twist needs a way up")
        elif kind == "ramp":
            turns, dials = twist["turns"], {"dTwistRampMult": twist["scale"]}
            ramp = self._make("ramp", f"{handle.name}_twist")
            for at, turn in enumerate(turns[1:]):
                ma.put(ramp, f"cel[{at}].ep", (at + 1) / (len(turns) - 1))
                self._three(ramp, f"cel[{at}].ec", [float(turn)] * 3)
            ma.wire(ramp, "outColor", handle, "dTwistRamp")
            ma.put(handle, "dTwistValueType", 2)
        else:
            dials = {"dTwistStart": twist.get("start", 0.0), "dTwistEnd": twist.get("end", 0.0)}
            ma.put(handle, "dTwistValueType", 1)
        for attr, value in {"roll": twist.get("roll", 0.0), **dials}.items():
            self._dial(record, handle, attr, value, "animCurveTU" if attr in self.ADVANCED else "animCurveTA")

    def _build_spline_ik(self, record: Any, params: Mapping[str, Any]) -> None:
        curve = self._source(record, "curve")
        if curve is None:
            raise RigRefusal("a spline_ik needs a 'curve' source")
        shape = self._curve(curve["id"])
        landed = self._source(record, "handle")
        named = [self._require(landed["id"])] if landed else self.scene.find(record.name) if record.name else []
        handle, joints = self._handle(record, "ikSplineSolver", named[0] if len(named) == 1 else None)
        along, placed = self._carried(shape, joints[0]) if params.get("carried") else ((shape, "ws"), (self.scene.nodes[shape.parents[0]], "wm"))
        self.scene.wire(*along, handle, "ic")
        MaReach.keep(self, handle, params)
        blend = params.get("blend")
        stood = blend is None and self._roots(params)  # the solver stands the first joint: its keys say nothing more
        if stood:
            self._free(*self._keyed(joints[0], "translate"))
        if blend is not None:  # taken in part, its joints' own channels play beneath it
            if blend != 1.0:
                self._dial(record, handle, "ikBlend", blend)
            whole, turned = params.get("whole") or (), joints if params.get("tip") else joints[:-1]
            for at, joint in enumerate(turned):
                self._hold(joint, whole[at] if at < len(whole) else "")
            if blend == 1.0:
                self._beneath[record.id] = turned
        elif "scale" in (record.target.get("channels") or ()):  # each said its turn under a size that is set aside now
            self._beneath[record.id] = joints if params.get("tip") else joints[:-1]
        # What else the source's solver gave each joint (the other app's stands every bone of
        # its chain and sizes it), Maya's leaves the joint's own: the keys go, and the chain is
        # held to where it stood (:meth:`build`).
        given = [what for what in ("translate", "scale") if what in (record.target.get("channels") or ())]
        self._free(*(end for at, joint in enumerate(joints) for end in self._keyed(joint, *(what for what in given if at or stood or what != "translate"))))
        for at, joint in enumerate(joints):
            own = self.channels.own_place(joint)
            if own is None:
                continue
            # Maya's solver starts from no pose and the other app's from the joint's own:
            # that turn is the angle the joint prefers, which lands as the bone's again.
            self._three(joint, "pa", own[1])
            # What the solver gives is its to give again: the scene showed its fit of one frame.
            if ("translate" in given) if at else stood:
                self._three(joint, "t", self._sure(own[0], 0.0, self.SURE[0]))
            if "scale" in given:
                self._three(joint, "s", own[2])
                # Nor does it shear one, as a size above it does what lies askew under it.
                self._free(*(end for end in ((joint, f"shear{plane}") for plane in ("XY", "XZ", "YZ")) if self._timed(*end)))
                self._three(joint, "sh", (0.0, 0.0, 0.0))
        self.values.forget()
        stretch = params.get("stretch") or {}
        if stretch.get("enabled"):
            self._fit(record, joints, shape, placed, stretch)
        self._spun(record, handle, params.get("twist") or {}, bool(params.get("up_ref")))
        if params.get("up_ref"):
            self._faced(record, handle, joints[0], params)
        self.values.forget(wires=True)  # and the solver turns the handle with its last joint
        stands = [self.values.three(handle, plug) for plug in ("translate", "rotate")]
        self._three(handle, "t", stands[0])
        self._three(handle, "r", map(math.degrees, stands[1]))

    def _carried(self, shape: MaNode, first: MaNode) -> Tuple[Tuple[MaNode, str], Tuple[MaNode, str]]:
        """``(what gives the curve, where its own points are taken)`` of the curve *shape* as its
        own points draw it in the graph's world, taken to where the joint *first* stands by its
        own place (``carried``, the other app's *Chain Offset*, which reads nothing of where the
        curve stands: measured): a ``transformGeometry`` by that place less the curve's start.
        The place is read off what sets the joint's, as the joint itself waits for its solver in
        Maya: read, it would go round. The handle reads it off a curve shape, as Maya's solver
        keeps the first curve any other node gives it (measured: the chain stands while the curve
        bends). ``MaRigReading._taken_along`` reads the whole of it back."""
        ma, values = self.scene, self.values
        stands, start = self._make("pointMatrixMult", f"{first.name}_stands#"), self._make("motionPath", "motionPath#")
        for axis, still in zip("XYZ", values.three(first, "translate")):
            fed = values.source(first, f"translate{axis}")
            self._feed(stands, f"ip{axis.lower()}", fed or still)
        ma.wire(first, "pm", stands, "im")
        ma.put(start, "fm", True)
        ma.wire(shape, "l", start, "gp")
        apart, by = self._make("plusMinusAverage", "plusMinusAverage#"), self._make("composeMatrix", "composeMatrix#")
        starts = start, "ac"
        size, _shear, turn, _move = MaMatrix.parts(world := list(self.channels.world()))
        if not self._identity(world):  # what the graph's axes and its unit are in the file
            told = self._make("pointMatrixMult", f"{shape.name}_starts#")
            ma.wire(*starts, told, "ip")
            ma.put(told, "im", *world, kind="matrix")
            ma.put(by, "is", *size, kind="double3")
            ma.put(by, "ir", *(round(math.degrees(v), 9) + 0.0 for v in MaMatrix.euler(turn)), kind="double3")
            starts = told, "o"
        ma.put(apart, "op", 2)
        ma.wire(stands, "o", apart, "i3[0]")
        ma.wire(*starts, apart, "i3[1]")
        ma.wire(apart, "o3", by, "it")
        laid = self._make("nurbsCurve", f"{shape.name}_laid#", ma.nodes[shape.parents[0]], 'setAttr -k off ".v"', 'setAttr ".io" yes')
        ma.wire(*self._curve_by(shape, (by, "omat"), "l"), laid, "cr")
        return (laid, "l"), (by, "omat")

    def _faced(self, record: Any, handle: MaNode, first: MaNode, params: Mapping[str, Any]) -> None:
        """Turn the joints of the spline *handle*, whose chain starts at *first*, up the way
        ``up_ref`` says: Maya's *Advanced Twist*."""
        ma, up_ref = self.scene, params["up_ref"]
        end = up_ref.get("end")
        ma.put(handle, "dtce", True)
        ma.put(handle, "dwut", MaIk.up_type(up_ref["kind"], bool(end)))
        front, top = (tuple(int(round(v)) for v in self._turns(first, axis)) for axis in (params.get("aim_axis") or (1, 0, 0), params.get("up_axis") or (0, 1, 0)))
        ma.put(handle, "dForwardAxis", MaIk.value(MaIk.FRONTS, front))
        nearer = bool(params.get("up_axis_closest"))
        ma.put(handle, "dWorldUpAxis", MaIk.value(MaIk.TOPS, (tuple(map(abs, top)) if nearer else top, nearer)))
        for suffix, ref in (("", up_ref), ("End", end)):
            by, way = self._up_by(self._source(record, ref["role"])["id"], ref.get("axis") or ()) if ref and ref.get("role") else (None, (ref or {}).get("axis"))
            if ref and (ref.get("vector") or way):
                self._three(handle, f"dWorldUpVector{suffix}", way or self._world(ref["vector"]))
            if by is not None:
                self.scene.wire(*by, handle, f"dWorldUpMatrix{suffix}")

    def _fit(self, record: Any, joints: Sequence[MaNode], shape: MaNode, placed: Tuple[MaNode, str], stretch: Mapping[str, Any]) -> None:
        """Size each bone of a spline chain to its share of the curve (``stretch``, the other
        app's Fit Curve), as the network Maya's own solver then strides:

        - a point on the curve for each joint, at its share of the curve's length measured
          on the curve's own points (a ``motionPath`` by fraction of its ``local`` curve);
        - the distance between neighbors in the frame the chain hangs in (a
          ``distanceBetween`` through where the curve is *placed*, there), with the size the first
          joint sets aside put back (a ``composeMatrix`` of what its ``inverseScale``
          holds: a joint that sets its parent's size aside is no longer by it, and measured
          in the parent's frame alone a chain under a joint twice the size comes out half
          its curve's length);
        - that over the bone's rest length (a ``multiplyDivide``) into the joint's size down
          its bone, and that size to the power ``side`` into its other two where the record
          says one (the other app's inverse and volume modes).

        Each bone below the first sets its parent's size aside (``segmentScaleCompensate``),
        as the other app's solver sizes each bone alone. ``MaRigReading._fitted`` reads the
        whole of it back as the record's ``stretch``.

        Raises:
            RigRefusal: A mode that is not ``arc_length``, a bone that runs down no one
                axis of its joint, shares that are not one for each joint, or a file that
                states its lengths in another unit than Maya holds them in (the rest length
                is a plain number).
        """
        ma, values = self.scene, self.values
        if str(stretch.get("mode") or "arc_length") != "arc_length":
            raise RigRefusal(f"no network fits a chain by {stretch.get('mode')!r}")
        tip = self._tip(record, joints[-1])
        bones = list(joints) if tip else list(joints[:-1])
        ways = [*map(values.bone_to, joints[1:]), *([tip] if tip else [])]
        runs = [MaRigReading.bone_axis(way) for way in ways]
        if not bones or any(run is None for run in runs):
            raise RigRefusal("a chain fits its curve by each bone's size down its length: one of its bones runs down no one axis of its joint")
        if abs(values.unit(bones[0], "translateX") - 1.0) > self.SAME_NUMBER:
            raise RigRefusal("a fitted chain's rest lengths are plain numbers: the file states its lengths in another unit than Maya holds")
        shares = [float(v) for v in stretch.get("shares") or RigGraph.fit_shares([length for _axis, length in runs])]
        if len(shares) != len(bones) + 1:
            raise RigRefusal(f"a chain of {len(bones)} bones stands at {len(bones) + 1} shares of its curve, not {len(shares)}")
        side = float(stretch.get("side") or 0.0)
        # The curve's own points, taken to the frame the chain hangs in: where it hangs
        # under nothing and sets no size aside, that frame is the world.
        above = ma.nodes[joints[0].parents[0]] if joints[0].parents else None
        frame: List[Union[Matrix, Tuple[MaNode, str]]] = [placed, *([(above, "wim")] if above is not None else [])]
        aside, held = values.source(joints[0], "inverseScale"), values.three(joints[0], "inverseScale")
        if values.get(joints[0], "segmentScaleCompensate"):
            if aside:
                back = self._make("composeMatrix", "composeMatrix#")
                ma.wire(*aside, back, "is")
                frame.append((back, "omat"))
            elif any(abs(v - 1.0) > self.SAME_NUMBER for v in held):
                frame.append(MaMatrix.scaling(held))
        place = placed if len(frame) == 1 else (self._product("multMatrix#", frame), "o")
        points = []
        for share in shares:
            point = self._make("motionPath", "motionPath#")
            ma.put(point, "fm", True)
            ma.put(point, "u", share)
            ma.wire(shape, "l", point, "gp")
            points.append(point)
        for at, (bone, (axis, length)) in enumerate(zip(bones, runs)):
            span = self._make("distanceBetween", "distanceBetween#")
            for end, point in (("1", points[at]), ("2", points[at + 1])):
                ma.wire(point, "ac", span, f"p{end}")
                ma.wire(*place, span, f"im{end}")
            size = self._make("multiplyDivide", "multiplyDivide#")
            ma.put(size, "op", 2)
            ma.wire(span, "d", size, "i1x")
            ma.put(size, "i2x", length)
            self._drive((size, "ox"), bone, f"scale{'XYZ'[axis]}")
            if side:
                across = self._make("multiplyDivide", "multiplyDivide#")
                ma.put(across, "op", 3)
                ma.wire(size, "ox", across, "i1x")
                ma.put(across, "i2x", side)
                for other in (name for name in "XYZ" if name != "XYZ"[axis]):
                    self._drive((across, "ox"), bone, f"scale{other}")
            if at and (not values.get(bone, "segmentScaleCompensate") or values.source(bone, "inverseScale") is None):
                ma.put(bone, "ssc", True)
                if values.source(bone, "inverseScale") is None:
                    ma.wire(bones[at - 1], "s", bone, "is")
        values.forget(wires=True)

    def _build_matrix(self, record: Any, params: Mapping[str, Any]) -> None:
        """A ``transform/matrix`` record as the network Maya places one with (:meth:`_matrix`).

        A derived node's world (``#name``) is the network's output under the node's name,
        which a record that reads the node wires from (:meth:`_world_of`). A node's offset
        parent matrix is the network into its ``opm``, its own channels, keys and all, its
        own beneath: what it stands off by is a constant of the expression. A node's own
        matrix is the network taken apart into its channels (:meth:`_placed_whole`)."""
        channels = list(record.target.get("channels") or ["offset_parent"])
        target_id = str(record.target["id"])
        terms = RigMatrix.terms(params["expr"])
        if channels == ["world"]:
            named = record.name or self._leaf(target_id)
            made = self._matrix(terms, record, params, named)
            if not isinstance(made, tuple):  # a constant world: a product of it alone
                held = self._make("multMatrix", named)
                self.scene.put(held, "i[0]", *made, kind="matrix")
                made = held, "o"
            self._derived[target_id] = made
            return
        if set(channels) == set(RigGraph.OWN):
            self._placed_whole(record, params, self._require(target_id), terms)
            return
        if channels != ["offset_parent"]:
            raise RigRefusal(f"no matrix network places {channels}")
        node, values = self._require(target_id), self.values
        self._offset_free(node)
        named = self._network_named(record, node, MaRigReading.OFFSET_NAMED)
        parent = self.scene.nodes[node.parents[0]] if node.parents else None
        beside = [(self._node(node_id), inverted) for node_id, inverted in (self._named_by(record, term) for term in terms) if node_id]
        aside = {inverted for held, inverted in beside if held is parent} == {True}  # not one put back over it (P * M * inverse(P))
        if parent is not None and self.scene.is_a(node, "joint") and values.get(node, "segmentScaleCompensate"):
            if terms and self._sizes(record, terms[0], parent):
                terms = terms[1:]  # what the joint does of itself
            elif aside and self._is_sized(parent):
                self.scene.put(node, "ssc", False)  # the network sets its whole parent aside, its size too
        made = self._matrix(terms, record, params, named, parent)
        self._feed_matrix(node, "opm", made)
        self._size_aside(node)
        if isinstance(made, tuple):
            self._say_named(record, made[0], named)
        values.forget(wires=True)

    def _sizes(self, record: Any, term: Tuple[Any, ...], node: MaNode) -> bool:
        """Whether *term* undoes the size of *node*, as a joint under it does by its Segment
        Scale Compensate (``MaRigReading._set_aside``)."""
        inner = term[1] if term[0] == "inverse" and isinstance(term[1], (list, tuple)) else ()
        if len(inner) != 1 or inner[0][0] != "compose" or any(tuple(inner[0][1][part]) != tuple(unsaid) for part, unsaid in RigMatrix.COMPOSED if part != "scale"):
            return False
        plugs, scale = {str(source.get("role")): source.get("plug") for source in record.sources}, self.values.three(node, "scale")
        for axis, said, stands in zip("xyz", inner[0][1]["scale"], scale):
            still = RigMatrix.number(said)
            node_id, channel = ("", "") if still is not None or not plugs.get(said) else RigGraph.split_plug(plugs[said])
            if not (abs(still - stands) < 1e-9 if still is not None else channel == f"scale.{axis}" and self._node(node_id) is node):
                return False
        return True

    @staticmethod
    def _sized_by(record: Any) -> List[str]:
        """The ids of the nodes *record* may give a size."""
        if isinstance(record.target, str):
            node_id, channel = RigGraph.split_plug(record.target)
            return [node_id] if channel.partition(".")[0] == "scale" else []
        channels = (record.target or {}).get("channels") if isinstance(record.target, Mapping) else None
        return [] if channels and {"scale", "offset_parent"}.isdisjoint(channels) else record.target_ids()

    def _is_sized(self, node: MaNode) -> bool:
        """Whether *node* ever has a size of its own: one it stands at, plays, or a record gives it."""
        plays = any(self.values.source(node, f"scale{axis}") is not None for axis in "XYZ")
        return plays or node.id in self._resized or any(abs(size - 1.0) > self.SAME_NUMBER for size in self.values.three(node, "scale"))

    def _network_named(self, record: Any, node: MaNode, unnamed: str) -> str:
        """What the network that places *node* is called: as *record* is, after its node too where
        another has that name (one network of a file alone may, and records of one name stand
        each on its own node, :meth:`_say_named`), or for want of a name *unnamed* after it.
        Read back by ``MaRigReading._called``."""
        if not record.name:
            return unnamed.format(node.name)
        return MaText.named_after("{}_{}", node.name, record.name) if self.scene.find(record.name) else record.name

    def _say_named(self, record: Any, made: MaNode, named: str) -> None:
        """Have *made*, the node of *record*'s network called *named*, say what the record is
        called where that is another name (``MaText.GIVEN_NAME``)."""
        if record.name and named != record.name and made.name == named:
            self.scene.give(made, MaText.GIVEN_NAME, record.name)

    def _placed_whole(self, record: Any, params: Mapping[str, Any], node: MaNode, terms: Sequence[Tuple[Any, ...]]) -> None:
        """*node* where *terms* say, by its own channels: a ``decomposeMatrix`` of it, in the
        node's turn order, each part into the channel it is. Its rotate axis (the up axis
        change a root is stated with) goes: its whole turn is given."""
        if any(self.values.three(node, "rotateAxis")):
            self.scene.put(node, "ra", 0.0, 0.0, 0.0, kind="double3")
            self.values.forget()
        if not MaRigReading(MaTextScene(self.scene, self.values)).by_channels(node):
            raise RigRefusal(f"{node.name} stands by more than its channels")
        named = self._network_named(record, node, MaRigReading.PLACE_NAMED)
        made = self._lead(self._make("decomposeMatrix", named))
        self._say_named(record, made, named)
        parent = self.scene.nodes[node.parents[0]] if node.parents else None
        self._feed_matrix(made, "imat", self._matrix(terms, record, params, f"{named}_multMatrix1", parent, own=True))
        turned = int(self.values.number(node, "rotateOrder"))
        if turned:
            self.scene.put(made, "ro", turned)
        for out, into in MaRigReading.WHOLE.items():
            self._drive((made, out), node, into)

    def _world_of(self, node_id: str) -> Tuple[MaNode, str]:
        """The output that says where the node *node_id* stands: a derived node's network
        (:meth:`_build_matrix`), any other node's ``worldMatrix``."""
        return self._derived_at(node_id) if node_id in self._derived else (self._require(node_id), "wm")

    def _up_by(self, node_id: str, axis: Sequence[float] = ()) -> Tuple[Tuple[MaNode, str], List[float]]:
        """``(the output, the way)``: what an up goes by that the graph tells by the node *node_id*, its
        world (:meth:`_world_of`), and an *axis* of that as the file holds it. A derived node has the
        axes the network gives it."""
        by = self._world_of(node_id)
        return by, [float(v) for v in axis] if node_id in self._derived or not axis else self._own(by[0], axis)

    #: How near two numbers the file's math works out stand and are one: what double
    #: precision leaves of them.
    SAME_NUMBER = 1e-9

    @classmethod
    def _identity(cls, matrix: Sequence[float]) -> bool:
        return all(abs(a - b) < cls.SAME_NUMBER for a, b in zip(matrix, MaMatrix.IDENTITY))

    def _offset_free(self, node: MaNode) -> None:
        """Raises: RigRefusal: something states the *node*'s *Offset Parent Matrix* already."""
        if self.values.source(node, "offsetParentMatrix") is not None or not self._identity(self.values.matrix(node, "offsetParentMatrix")):
            raise RigRefusal(f"{node.name} is moved by its offset parent matrix already")

    def _feed_matrix(self, node: MaNode, plug: str, value: Union[List[float], Tuple[MaNode, str]]) -> None:
        if isinstance(value, tuple):
            self.scene.wire(*value, node, plug)
        elif not self._identity(value):
            self.scene.put(node, plug, *value, kind="matrix")

    def _matrix(
        self, terms: Sequence[Tuple[Any, ...]], record: Any, params: Mapping[str, Any], named: str, under: Optional[MaNode] = None, own: bool = False
    ) -> Union[List[float], Tuple[MaNode, str]]:
        """*terms*, a matrix expression of the graph (``RigMatrix.terms``), as Maya's nodes,
        each the one its form is read from (``MaRigReading``): a product one ``multMatrix`` of
        its factors, a node's inverse its ``worldInverseMatrix`` (an ``inverseMatrix`` of
        anything else), a blend one ``blendMatrix`` of its targets in turn (some parts of one
        matrix, a ``pickMatrix``), a sum one ``wtAddMatrix`` (each whole, an ``addMatrix``; of
        a part of one, a ``passMatrix``), each weight keyed where its source is, an aim one ``aimMatrix``, a pin one ``uvPin``, which takes the
        turn before it and the world of its mesh after it in (:meth:`_on_mesh`), one carried by a
        mesh one ``proximityPin``, with that world too, one made of numbers a ``composeMatrix`` or a
        ``fourByFourMatrix``, each number the network it reads as. The node the whole is made of is
        *named*: an output, or a constant matrix (``kN``). A node the graph holds by another point
        (:meth:`MaChannels.origin`) is read from there, and so is *under*, the one the node the
        whole places hangs under, before that one's own channels or as the matrix they are (*own*):
        two constants that then stand side by side are one, and one that moves nothing is none. A
        network another record computes alike, by the same name where it was given one, is the node
        it made (:meth:`_once`)."""
        constants = params.get("constants") or []
        ends, reads = self._sourced(record, [s for s in record.sources if not {"plug", "measure", "keys"}.isdisjoint(s)])
        count = {"top": True, "weights": 0}

        def is_top() -> bool:
            """Whether the node now begun is the one the whole is made of: the first asked for."""
            top, count["top"] = count["top"], False
            return top

        def make(kind: str, top: Optional[bool] = None) -> MaNode:
            """A node of *kind*; one that is made after what goes into it says whether it is *top*."""
            top = is_top() if top is None else top
            return self._lead(self._make(kind, named)) if top else self._make(kind, f"{named}_{kind}1")

        def at_its_origin(term: Tuple[Any, ...]) -> Tuple[Optional[Matrix], Optional[Matrix]]:
            """What stands before and after a node's world, its inverse or a frame told in it, for
            its origin."""
            held = term[self.ON_MESH[term[0]]] if term[0] in self.ON_MESH else term
            node_id, inverted = self._named_by(record, held)
            if not node_id or node_id in self._derived:
                return None, None
            node = self._require(node_id)
            return (None, self._origin(node, -1.0)) if inverted or held is not term else (self._origin(node), None)

        def product(factors: Sequence[Tuple[Any, ...]], ends: Tuple[Optional[Matrix], Optional[Matrix]] = (None, None)) -> List[Any]:
            """The *factors* between two *ends*, each a constant or a form still to be made."""
            held: List[Any] = []
            for item in (ends[0], *(each for term in factors for each in (at_its_origin(term)[0], term, at_its_origin(term)[1])), ends[1]):
                if isinstance(item, tuple) and item[0] == "const":
                    item = [float(v) for v in constants[item[1]]]
                if isinstance(item, list) and held and isinstance(held[-1], list):
                    item = MaMatrix.mul(held.pop(), item)
                if item is not None and not (isinstance(item, list) and self._constant(item) is None):
                    held.append(item)
            for at in reversed([at for at, item in enumerate(held) if item[0] in self.ON_MESH]):  # one node: a turn onto its axes, the pin, where its mesh stands
                start = at - (at > 0 and held[at][0] == "pin" and isinstance(held[at - 1], list) and MaRivet.axes(held[at - 1]) is not None)
                end = at + 1 + (held[at + 1 : at + 2] == [held[at][self.ON_MESH[held[at][0]]]] and self._takes_along(record, held[at]))
                held[start:end] = [("pinned", held[start:end])]
            return held

        known = {str(s.get("role")): str(s.get("id") or s.get("plug") or s.get("weight")) for s in record.sources}
        keyed = {str(s.get("role")): s["weight"] for s in record.sources if RigGraph.is_keyed(s.get("weight"))}
        known.update((f"k{index}", str(rows)) for index, rows in enumerate(constants))

        def alike(factors: Sequence[Any], called: str) -> str:
            """What tells one network from another: its factors by the nodes, the plugs and the
            numbers they read, and the name it was given."""
            told = []
            for factor in (each for item in factors for each in (item[1] if item[0] == "pinned" else [item])):
                tree = ast.parse(str(factor) if isinstance(factor, list) else RigMatrix.text([factor]), mode="eval")
                for name in ast.walk(tree):
                    if isinstance(name, ast.Name):
                        name.id = known.get(name.id, name.id)
                told.append(ast.dump(tree))
            return f"matrix {called} {told}"

        def once(factors: Sequence[Any], called: str, make: Callable[[], Tuple[MaNode, str]]) -> Tuple[MaNode, str]:
            """The network of *factors*: asked for by no name, whichever there is; by one, one
            made for no name takes it."""
            key, unnamed = alike(factors, called), alike(factors, "")
            made = self._shared[unnamed][0][0] if self._live(unnamed) else None
            if called and made is not None and made.id in self._nameless and not self._live(key):
                self._nameless.discard(made.id)
                self._shared[key] = self._shared[unnamed]
                if self.scene.find(called):
                    self._asked[made.id] = called  # as :meth:`_make` leaves one whose name is taken
                else:
                    self.scene.rename(made, called)
            out = self._once(key, make)
            if made is None:
                self._shared[unnamed] = self._shared[key]
                self._nameless.update(() if called else [out[0].id])
            return out

        def whole(factors: Sequence[Tuple[Any, ...]], ends: Tuple[Optional[Matrix], Optional[Matrix]] = (None, None), called: str = "") -> Union[List[float], Tuple[MaNode, str]]:
            held = product(factors, ends)
            if len(held) < 2:
                return single(held[0], called) if held else list(MaMatrix.IDENTITY)

            def multiplied() -> Tuple[MaNode, str]:
                made = make("multMatrix")
                for index, factor in enumerate(held):
                    self._feed_matrix(made, f"i[{index}]", single(factor))
                return made, "o"

            return once(held, called, multiplied)

        def single(factor: Any, called: str = "") -> Union[List[float], Tuple[MaNode, str]]:
            """One of a :func:`product`'s: its numbers, or an output, one worked out made once."""
            if isinstance(factor, list):
                return factor
            node_id, inverted = self._named_by(record, factor)
            if node_id and not (inverted and node_id in self._derived):  # an output of a node there is
                return value(factor)
            return once([factor], called, lambda: value(factor))

        def weigh(made: MaNode, plug: str, text: Any) -> None:
            still = RigMatrix.number(text)
            if still is not None:
                self._feed(made, plug, still)
                return
            fit = RigExpr.affine(str(text)) if keyed else None
            if fit is not None and fit[0] in keyed:
                keys = KeyCurve.from_dict(keyed[fit[0]]["keys"]).with_values_mapped(*fit[1:])
                self._keys({"keys": keys.to_dict()}, made, plug, f"{made.name}_{plug.replace('[', '_').replace('].', '_')}")
                return
            kind, called = self._kind(made, plug), f"{named}_{count['weights']:02d}"
            unit = self._unit(made, plug)
            said, read = self._keyed_by(RigExpr.through(str(text), reads, (1.0 / unit, 0.0)), ends, called, kind)
            fit = RigExpr.affine(said)
            if fit is not None and fit[0] and fit[1:] == (1.0, 0.0):
                self._linear(read[fit[0]], 1.0, 0.0, made, plug, called)
                return
            given = self._worked(said, read, called, kind == "angle")
            if isinstance(given, tuple):
                self._give(given, made, plug)
            else:
                self._feed(made, plug, given * unit)
            count["weights"] += 1

        def value(term: Tuple[Any, ...]) -> Union[List[float], Tuple[MaNode, str]]:
            """What *term*, no constant, is; a node's world as the file has it, its origin told
            beside it."""
            node_id, inverted = self._named_by(record, term)
            if term[0] == "node":
                if not node_id:
                    raise RigRefusal(f"{term[1]}: no node's world")
                return self._world_of(node_id)
            if inverted and node_id and node_id not in self._derived:
                return self._require(node_id), "wim"
            if term[0] in RigMatrix.WHOLE:
                top, inner = is_top(), whole(term[1])
                if not isinstance(inner, tuple):
                    return MaMatrix.inverse(inner) if term[0] == "inverse" else MaMatrix.transposed(inner)
                made = make(f"{term[0]}Matrix", top)
                self.scene.wire(*inner, made, "imat")
                return made, "omat"
            if term[0] == "pinned":
                *turn, pin = term[1][: -1 if term[1][-1][0] == "node" else None]
                made = make("uvPin" if pin[0] == "pin" else "proximityPin")
                mesh = self._on_mesh(record, made, pin, len(term[1]) > len(turn) + 1)
                if pin[0] == "carry":
                    self._feed_matrix(made, "imat[0]", whole(pin[1], (None, self._origin(mesh))))
                    if pin[3]["along"] != RigMatrix.ALONG[0]:
                        self.scene.put(made, "crdm", RigMatrix.ALONG.index(pin[3]["along"]))
                    return made, "omat[0]"
                for plug, axis, usual in zip(("nrm", "tng"), MaRivet.axes(turn[0]) if turn else MaRivet.USUAL, MaRivet.USUAL):
                    if axis != usual:
                        self.scene.put(made, plug, axis)
                for way, at in zip("uv", pin[2:4]):
                    weigh(made, f"coord[0].c{way}", at)
                return made, "omat[0]"
            if term[0] == "aim":
                made, rows = make("aimMatrix"), self.scene.types.rows("aimMatrix")
                self._feed_matrix(made, "imat", whole(term[1]))
                for word, kind, unsaid in RigMatrix.AIM:
                    plug, said = rows[MaEval.AIMING[word]][0], term[2][word]
                    if kind == "matrix":
                        self._feed_matrix(made, plug, whole(said or ()))
                    elif kind == "number":
                        if said != unsaid:
                            weigh(made, plug, said)
                    elif said != unsaid:
                        self.scene.put(made, plug, *((kind.index(said),) if isinstance(kind, tuple) else said), **({} if isinstance(kind, tuple) else {"kind": "double3"}))
                return made, "tmat"
            if term[0] == "sum":
                one, whole_each = len(term[1]) == 1, {RigMatrix.number(by) for _one, by in term[1]} == {1.0}
                made = make("wtAddMatrix" if one == whole_each else "passMatrix" if one else "addMatrix")  # all of one is a sum still
                for index, (one, by) in enumerate(term[1]):
                    into, weighed = {"passMatrix": ("i", "s"), "addMatrix": (f"i[{index}]", ""), "wtAddMatrix": (f"i[{index}].m", f"i[{index}].w")}[made.type]
                    self._feed_matrix(made, into, whole(one))
                    if weighed:
                        weigh(made, weighed, by)
                return made, "o"
            if term[0] == "compose":
                made = make("composeMatrix")
                for part, unsaid in RigMatrix.COMPOSED:
                    for axis, number, none in zip("xyz", term[1][part], unsaid):
                        if number != none:
                            weigh(made, f"i{part[0]}{axis}", number)
                return made, "omat"
            if term[0] == "rows":
                made = make("fourByFourMatrix")
                for at, number in enumerate(term[1]):
                    if RigMatrix.number(number) != float(at % 4 == 0):
                        weigh(made, f"i{at // 3}{at % 3}", number)
                return made, "o"
            chain, start = [], [term]  # blend(blend(start, a, u), b, v): from start toward a by u, then b by v
            while len(start) == 1 and start[0][0] == "blend":
                _kind, first, toward, by, shares = start[0]
                chain.insert(0, (toward, by, {part: RigMatrix.share(shares, part) for part in RigMatrix.PARTS}))
                start = first
            top, held = is_top(), whole(start)
            taken = {part: RigMatrix.number(share) for part, share in chain[0][2].items()}
            if len(chain) == 1 and RigMatrix.number(chain[0][1]) == 1.0 and set(taken.values()) in ({0.0}, {0.0, 1.0}) and isinstance(held, list) and self._identity(held):
                made = make("pickMatrix", top)  # some parts of one matrix, over none
                self._feed_matrix(made, "imat", whole(chain[0][0]))
                for part, share in taken.items():
                    if not share:
                        self.scene.put(made, part[:3], False)
                return made, "tmat"
            made = make("blendMatrix", top)
            self._feed_matrix(made, "imat", held)
            self.scene.say(made, f'setAttr -s {len(chain)} ".tgt"')
            for index, (toward, by, shares) in enumerate(chain):
                self._feed_matrix(made, f"tgt[{index}].tmat", whole(toward))
                weigh(made, f"tgt[{index}].wgt", by)
                for part, share in shares.items():
                    if RigMatrix.number(share) != 1.0:
                        weigh(made, f"tgt[{index}].{part[:3]}", share)
            return made, "omat"

        given = "" if own else record.name or (self._leaf(str(record.target["id"])) if under is None and str(record.target["id"]).startswith("#") else "")
        around = (None if own else self._origin(under, -1.0), self._origin(under)) if under is not None else (None, None)
        return whole(terms, around, "" if re.fullmatch(r"(mult|inverse|transpose|blend|aim|pick|parent|compose|fourByFour|hold|pass|add|wtAdd)Matrix\d*|(choice|uvPin|proximityPin)\d*", given) else given)

    #: The terms of a matrix expression that are on a mesh, and where each says which.
    ON_MESH = {"pin": 1, "carry": 2}

    def _on_mesh(self, record: Any, made: MaNode, term: Tuple[Any, ...], moved: bool) -> MaNode:
        """Wire the mesh the *term* is on into *made*, a ``uvPin`` or a ``proximityPin``: as it
        stands in the world where its node is to have *moved* it. The place is found on the mesh
        before a skin bends it, so that is wired too: told none, a ``uvPin`` finds it on the mesh
        as Maya first sees it, and a ``proximityPin`` takes nothing along. Gives the mesh's node."""
        ma, node_id = self.scene, self._named_by(record, term[self.ON_MESH[term[0]]])[0]
        shape = self._ridden(node_id) if term[0] == "pin" else self._shape(node_id, "mesh", "mesh")
        if shape.type == "nurbsSurface":  # a place of it is where its two ways say, bent or not
            ma.wire(shape, "ws" if moved else "l", made, "curgeom")
            return self._require(node_id)
        rest = self._unbent(shape)
        self._part(rest, int(term[-1]["split"]))
        ma.wire(shape, "w" if moved else "o", made, "curgeom")
        if rest is not shape or term[0] == "carry":
            ma.wire(rest, "o", made, "orggeom")
        if term[-1]["map"]:
            ma.put(made, "msn", term[-1]["map"], kind="string")
        return self._require(node_id)

    def _takes_along(self, record: Any, term: Tuple[Any, ...]) -> bool:
        """Whether the node the pin of *term* is on may move that itself, as it stands in the world: not
        a NURBS surface that is sized there, whose frame a ``uvPin`` has square (``MaNurbsRivet``)."""
        node_id = self._named_by(record, term[self.ON_MESH[term[0]]])[0]
        shape = self._ridden(node_id) if term[0] == "pin" and node_id else None
        return shape is None or shape.type != "nurbsSurface" or MaNurbsRivet.square(self.values, shape)

    def _unbent(self, shape: MaNode) -> MaNode:
        """The mesh what deforms *shape* bends, itself where nothing does."""
        mesh = MaSurface.mesh(self.values, shape)
        if mesh is None:
            raise RigRefusal(f"{shape.name} is behind modeling steps")
        if not mesh.order:
            return shape
        rest = next((step for step, _into, _plug in reversed(mesh.above) if step.type == "mesh"), None)
        if rest is None:
            raise RigRefusal(f"{shape.name} has no mesh its deformers bend")
        return rest

    @staticmethod
    def _named_by(record: Any, term: Tuple[Any, ...]) -> Tuple[str, bool]:
        """``(id, inverted)`` of the node whose world, or its inverse, *term* is; no id where
        it is neither."""
        inverted = term[0] == "inverse" and len(term[1]) == 1 and term[1][0][0] == "node"
        role = term[1][0][1] if inverted else term[1] if term[0] == "node" else None
        return next((str(s["id"]) for s in record.sources if role is not None and s.get("role") == role and "id" in s), ""), inverted

    def _lain_on(self, source: Mapping[str, Any]) -> Tuple[MaNode, str]:
        """``(the shape, its plug that tells it in the world)`` of a *source* read for where it
        comes nearest: a ``surface``, which is a mesh or a NURBS surface, or a ``curve``."""
        if source["role"] == "surface":
            shape = self._ridden(source["id"])
            return shape, "w" if shape.type == "mesh" else "ws"
        return self._curve(source["id"]), "ws"

    def _curve(self, node_id: str) -> MaNode:
        return self._shape(node_id, "nurbsCurve", "NURBS curve")  # a bezierCurve is one

    def _ridden(self, node_id: str) -> MaNode:
        """What the node *node_id* names draws that a node may ride: a mesh or a NURBS surface."""
        held = self._require(node_id)
        surface = any(self.scene.is_a(self.scene.nodes[uid], "nurbsSurface") for uid in held.children)
        return self._shape(node_id, *(("nurbsSurface", "NURBS surface") if surface else ("mesh", "mesh")))

    def _shape(self, node_id: str, kind: str, called: str) -> MaNode:
        """The shape of *kind* the node *node_id* names carries, *called* so where it has none."""
        held = self._require(node_id)
        kids = (self.scene.nodes[uid] for uid in held.children)
        shape = next((kid for kid in kids if self.scene.is_a(kid, kind) and not self.values.stored(kid, "intermediateObject")), None)
        if shape is None:
            raise RigRefusal(f"{held.name} carries no {called}")
        return shape

    def _build_surface(self, record: Any, params: Mapping[str, Any]) -> None:
        """What lays a node on a mesh or a curve: a ``geometryConstraint`` over the node's own
        channels, keys and all. It works or not by its node state, as a person switches one: a
        weight lets go of nothing in Maya (``MaEval.surface_of``)."""
        ma, driven = self.scene, self._require(record.target["id"])
        on = self._source(record, "surface") or self._source(record, "curve")
        if on is None:
            raise RigRefusal("a node is laid on a 'surface' or a 'curve' source")
        if self.values.source(driven, MaEval.LAID) is not None:
            raise RigRefusal(f"{driven.name} is laid on a surface already: Maya lays it on one")
        (shape, plug), weight = self._lain_on(on), on.get("weight", 1.0)
        if not RigGraph.switches(weight):
            raise RigRefusal(f"{driven.name} is laid on {shape.name} in part, which Maya does not")
        made = self._constraint("geometryConstraint", driven, [], name=record.name)
        self._target(made, 0, self._require(on["id"]), 1.0, ())
        ma.wire(shape, plug, made, "tg[0].tgm")
        ma.wire(made, "cgm", driven, "g")
        if RigGraph.is_keyed(weight):
            states = KeyCurve.from_dict(weight["keys"]).with_values_mapped(-1.0, 1.0)  # 0 works, 1 has no effect
            self._keys({"keys": states.to_dict()}, made, "nds", f"{made.name}_nodeState")
        elif not weight:
            ma.put(made, "nds", 1, flags="-k on")
        self.values.forget(wires=True)
        self._showed.update(self._pose([record.target["id"]]))  # what is held from it is held from where it lies

    def _build_rivet(self, record: Any, params: Mapping[str, Any]) -> None:
        """What rides a mesh at a place of its map, or a NURBS surface at one of its own: a ``follicle``
        under the node, or, on meshes, a ``pointOnPolyConstraint``, which alone holds an offset, rides several and has a rest."""
        ma, driven, rides = self.scene, self._require(record.target["id"]), [source for source in record.sources if source.get("role") == "surface"]
        if not rides or params.get("kind") == "follicle" and len(rides) > 1:
            raise RigRefusal(f"a node rides a 'surface' source, by a follicle one: not {len(rides)}")
        turns, offset = "rotate" in record.target["channels"], params.get("offset") or {}
        shapes = [self._ridden(on["id"]) for on in rides]
        if params.get("kind") != "follicle" and any(shape.type != "mesh" for shape in shapes):
            raise RigRefusal("Maya's constraint to a point of a mesh rides no NURBS surface")
        for shape, on in zip(shapes, rides):
            if shape.type == "mesh":
                self._part(shape, int(on.get("split", RigGraph.RIVET_MESH["split"])))
        skip = self._skips(driven, params.get("skip") or {})
        own = self._own_off(driven, "translate", *(["rotate"] if turns else []), skip=skip)
        turn = MaMatrix.rotation([math.radians(float(v)) for v in offset.get("rotate") or (0.0, 0.0, 0.0)])
        slid = self._hung(driven, offset["translate"]) if offset.get("translate") else (0.0, 0.0, 0.0)
        if turns:  # it gives the node its whole turn, and neither kind knows of a joint's orient
            self._rests(driven, orient=MaMatrix.IDENTITY)
        if params.get("kind") == "follicle":
            if turns:  # it has no offset: the node is turned by itself, as its rotate axis says
                self._rests(driven, axis=MaMatrix.mul(MaMatrix.inverse(self._facing(driven)), turn))
            # It gives the node's channels: its pivot, which is its place, stands off by what the node holds.
            off, held = ([by - at for by, at in zip(slid, self.values.three(driven, "rotatePivot"))], self.values.three(driven, "rotatePivotTranslate"))
            if max(abs(a - b) for a, b in zip(off, held)) > 1e-6:
                self._three(driven, "rpt", off)
            made = self._rides_by_follicle(record, driven, *shapes, turns, params, skip)
            dials = [("parameterU", rides[0].get("u", 0.0)), ("parameterV", rides[0].get("v", 0.0))]
        else:
            by_name = next((on["map"] for on in rides if on.get("map")), "")
            if by_name:
                raise RigRefusal(f"{driven.name} rides a mesh by its map {by_name}, and Maya's constraint knows only the first")
            made, dials = self._constraint("pointOnPolyConstraint", driven, [], skip if turns else {*skip, "r"}, record.name), []
            for index, (shape, on) in enumerate(zip(shapes, rides)):
                target = self._require(on["id"])
                called = ma.own_name(target.name)
                self._target(made, index, target, 1.0, ())
                ma.wire(shape, "w", made, f"tg[{index}].tm")
                for way in "uv":
                    ma.say(made, f'addAttr -ci true -k true -sn "{way}{index}" -ln "{called}{way.upper()}{index}" -at "double"')
                    ma.wire(made, f"{way}{index}", made, f"tg[{index}].t{way}")
                    dials.append((f"{called}{way.upper()}{index}", on.get(way, 0.0)))
                dials += [(f"{called}W{index}", on["weight"])] if on.get("weight", 1.0) != 1.0 else []
            rests, turned, _size = self._left_at(driven, params.get("rest") or {})
            for plug, numbers in (("rst", rests), ("rsrr", list(map(math.degrees, turned)))):
                if max(map(abs, numbers)) > 1e-9:  # else as Maya has one that is not said
                    self._three(made, plug, numbers)
            if any(slid):
                self._three(made, "ot", slid)
            turn = MaMatrix.mul(MaMatrix.inverse(self._frame(driven)), turn)
            if turns and not self._identity(turn):
                self._three(made, "or", map(math.degrees, MaMatrix.euler(turn, self._order(driven))))
        for plug, value in dials:
            self._dial(record, made, plug, value)
        self.values.forget(wires=True)
        if MaRivet.stands(self.values, made) is None and all(MaRivet.of(self.values, shape) is not None for shape in shapes):
            raise RigRefusal("only Maya knows how it stands there: on a face of more than four corners that crosses itself, a still place past its map, or locked normals a skin turns")
        self._rides[driven.id] = made
        self._taken(record, driven, made, params, own)
        self._showed.update(self._pose([record.target["id"]]))  # what is held from it is held from where it rides

    def _rides_by_follicle(self, record: Any, driven: MaNode, shape: MaNode, turns: bool, params: Mapping[str, Any], skip: Collection[str]) -> MaNode:
        """A ``follicle`` that has *driven* ride *shape*, a mesh or a NURBS surface, wired as Maya's own
        scripts wire one. It gives a node its own channels (``own``), but those *skip* leaves it. One that
        is to stand where the mesh is, under
        what stands off the world, rides the mesh as it is in there."""
        ma, above = self.scene, None if params.get("own") else self._over_it(driven)
        above = above if above is not None and self._off_world(above) else None
        made = self._lead(self._make("follicle", record.name or f"{driven.name}Shape", driven, 'setAttr -k off ".v"'))
        for ramp in ("sts", "cws"):  # its hair's, as Maya gives one: an empty ramp is a warning there
            ma.say(made, f'setAttr -s 2 ".{ramp}[0:1]"  0 1 3 1 0.2 3')
        (on,) = record.sources
        if shape.type == "mesh" and (on.get("map") or self._first_map(shape) != "map1"):
            ma.put(made, "msn", on.get("map") or self._first_map(shape), kind="string")
        if params.get("flip"):
            ma.put(made, "fld", True)
        ma.wire(shape, *(("o", made, "inm") if shape.type == "mesh" else ("l", made, "is")))
        self._feed_matrix(made, "iwm", self._told_in((shape, "wm"), (above, "wim") if above is not None else None, made))
        for what in "tr" if turns else "t":
            for axis in "xyz" if "blend" in params or skip else ("",):  # what goes over one is a node an axis
                if f"{what}{axis}" not in skip:
                    ma.wire(made, f"o{what}{axis}", driven, f"{what}{axis}")
        if turns:
            ma.put(driven, "ro", 0)  # it turns a node in no other order
        return made

    def _part(self, shape: MaNode, split: int) -> None:
        """Have the mesh *shape* give its faces of four corners out parted by *split*: one
        way for all that ride it."""
        key = f"parted {shape.id}"
        if MaSurface.split(self.values, shape) == split:
            if self._live(key):  # another that rides it had it so
                self._history.hold(self._shared[key][1])
            return
        if any(self.scene.nodes[uid].type in (*MaRivet.LAST, "geometryConstraint", MaEval.AIMS["surface"]) for ends in shape.outs.values() for uid, _plug in ends):
            raise RigRefusal(f"{shape.name} is parted another way for what rides it already")
        self._once(key, lambda: MaParts(self.scene).part(shape, split))
        self.values.forget()
        for what in ("surface", "rivet"):
            self.values.still.pop((shape.id, what), None)

    def _first_map(self, shape: MaNode) -> str:
        """The name of the first map of the mesh *shape*."""
        mesh = MaSurface.mesh(self.values, shape)
        return mesh.uv_sets[0][0] if mesh is not None and mesh.uv_sets else "map1"

    def _lay(self, record: Any) -> None:
        """Have Maya lay the node of a surface *record* as its source is laid: by its whole place,
        or along the axes ``params.by_axis`` names, one after another. Maya goes by how the file
        wires the three channels, and by what it plays first (``MaEval.by_axis``)."""
        driven, values = self._require(record.target["id"]), self.values
        self._of(record.id)
        meant = [f"translate{attr[1].upper()}" for axis in record.params.get("by_axis") or () for attr in self._skips(driven, {"translate": [axis]})]
        turns = [f"translate{values.AXES[at]}" for at in values.by_axis(driven)]
        if meant == turns:
            return
        if meant:
            ends = [(plug, source) for plug in meant if (source := driven.sources.get(plug)) is not None]
            self._free(*((driven, plug) for plug, _source in ends))
            for plug, (uid, out) in ends:
                self.scene.wire(self.scene.nodes[uid], out, driven, plug)
            values.forget(wires=True)
            self.scene.last(values.ahead(driven))
        else:
            self._lay_whole(driven)
        values.forget(wires=True)

    def _lay_whole(self, driven: MaNode) -> None:
        """Give *driven* its place by one wire, which Maya lays whole: from what gives all three
        of its channels, else from a ``pairBlend``, one side of it what is given and the other
        what the node holds of its own."""
        ma, fed = self.scene, {axis: self.values.source(driven, f"translate{axis}") for axis in self.values.AXES}
        given = {axis: end for axis, end in fed.items() if end is not None and not end[0].is_time_curve}
        own = {axis: float(self.values.stored(driven, f"translate{axis}") or 0.0) for axis in fed}
        self._free(*((driven, f"translate{axis}") for axis, end in fed.items() if end is not None))
        (by, plug), *_others = given.values()
        whole = (ma.row(by, plug) or [None] * 4)[3]
        if whole is None or by.type != "pairBlend" and list(given.values()) != [(by, name) for name in ma.children_of(by, whole)]:
            by, whole = self._make("pairBlend", "pairBlend1"), "outTranslate"
            for axis, end in given.items():
                ma.wire(*end, by, f"it{axis.lower()}2")
                ma.put(by, f"t{axis.lower()}m", 2)
        for axis in fed.keys() - given.keys():
            ma.put(by, f"t{axis.lower()}m", 1)
            if fed[axis] is not None:
                ma.wire(*fed[axis], by, f"it{axis.lower()}1")
            elif own[axis]:
                ma.put(by, f"it{axis.lower()}1", own[axis])
        ma.wire(by, whole, driven, "t")

    def _hold_place(self, record: Any) -> None:
        """Hold each channel of the place of a node laid on a surface that nothing sets, where
        something it follows from plays: Maya counts such a one from where it last stood, and
        the node wanders (``MaEval.HOLDS``). One its source has wander says so (``walks``)."""
        self._of(record.id)
        driven = self._require(record.target["id"])
        free = [f"translate{axis}" for axis in "XYZ" if self.values.source(driven, f"translate{axis}") is None]
        if record.params.get("walks") or not free or len(free) == 3 and not self.values.plays(self.values.laid_by(driven)):
            return
        own = dict(zip((f"translate{axis}" for axis in "XYZ"), self.values.own_move(driven)))
        for plug in free:
            self._held_by_key(driven, plug, "animCurveTL", own[plug])
        self.values.forget(wires=True)

    def _build_path(self, record: Any, params: Mapping[str, Any]) -> None:
        """A ``motionPath``, into the channels of the node it moves as Maya's own command wires
        one. A derived node (``#name``) is where the path is, whatever stands there: a
        ``composeMatrix`` of its place and its turn, which a matrix that reads the node wires
        from (:meth:`_world_of`), so what rides it keeps its own channels."""
        ma, curve, stands = self.scene, self._source(record, "curve"), list(record.target.get("channels") or ()) == ["world"]
        driven = None if stands else self._require(record.target["id"])
        if curve is None:
            raise RigRefusal("a path needs a 'curve' source")
        if params.get("kind", RigGraph.PLACED[0]) != RigGraph.PLACED[0]:
            self._build_curve_place(record, params, curve["id"], driven)
            return
        shape, follow = self._curve(curve["id"]), bool(params.get("follow", True))
        # Maya gives a node its place on a path by its own channels: in what it hangs under, where that is not what is meant.
        above = self.scene.nodes[driven.parents[0]] if driven and driven.parents and not params.get("own") else None
        within = (above, "wim") if above is not None and self._off_world(above) else None
        skip = self._skips(driven, params.get("skip") or {}) if driven else set()
        own = self._own_off(driven, "translate", *(["rotate"] if follow else []), skip=skip) if driven else {}
        made = self._lead(self._make("motionPath", record.name or "motionPath1"))
        if params.get("constraints"):  # another app's own words of it (:meth:`_keep_constraints`)
            ma.give(made, MaEval.STACK, json.dumps(params["constraints"], separators=(",", ":")))
        spans = params.get("parametric")
        ma.put(made, "fm", not spans)
        if params.get("laps"):
            self._dial(record, made, self._lapped(made), params.get("u", 0.0))
        else:
            self._dial(record, made, "uValue", params.get("u", 0.0), "animCurveTL", *(self._counted(shape, spans) if spans else ()))
        ma.put(made, "f", follow)
        bank, twist = params.get("bank") or {}, params.get("twist") or {}
        if bank:
            ma.put(made, "b", True)
            # a bend is one over a length, and in what the node hangs in a length is told by its size
            self._dial(record, made, "bankScale", bank.get("scale", 1.0), scale=1.0 / MaMatrix.sized(self.values.world(above)) if within else 1.0)
            self._dial(record, made, "bankLimit", bank.get("limit", 90.0), "animCurveTA")
        for way, turn in twist.items():
            if way not in ("along", "roll"):
                self._dial(record, made, f"{way}Twist", turn, "animCurveTA")
        if follow:
            stated = params.get("front_axis") or (1.0, 0.0, 0.0), params.get("up_axis") or (0.0, 1.0, 0.0)
            if driven:
                self._lets_turn(driven, *stated, twist)
            for plug, turned, told in (("fa", "if", stated[0]), ("ua", "iu", stated[1])):
                axis = self._turns(driven, told) if driven else self._world(told)
                at = max(range(3), key=lambda i: abs(axis[i]))
                ma.put(made, plug, at)
                if axis[at] < 0.0:
                    ma.put(made, turned, True)
            self._path_up(record, made, params.get("up_ref") or {}, within)
            if twist.get("along"):
                self._twist_along(made, twist)
            elif twist.get("roll"):
                if "front" in twist:
                    raise RigRefusal("a path twisted as its way bends is twisted no other way about its front")
                self._dial(record, made, "frontTwist", twist["roll"], "animCurveTA", self._way_on(made))
        ma.wire(*((shape, "ws") if within is None else self._curve_by(shape, within)), made, "gp")
        if not driven:
            stood = self._make("composeMatrix", self._leaf(str(record.target["id"])))
            ma.wire(made, "ac", stood, "it")
            if follow:
                ma.wire(made, "r", stood, "ir")
            self._derived[str(record.target["id"])] = self._beyond(made, stood, params["beyond"]) if params.get("beyond") else (stood, "omat")
            return
        if params.get("beyond"):
            raise RigRefusal("a path that goes on past its way is one over its node's own channels")
        ma.wire(made, "msg", driven, "sml")
        for axis in "xyz":
            if f"t{axis}" not in skip:  # past what the node's own pivot adds, as Maya wires one
                placed = self._make("addDoubleLinear", "addDoubleLinear#")
                ma.wire(driven, f"tmr{axis}", placed, "i1")
                ma.wire(made, f"{axis}c", placed, "i2")
                ma.wire(placed, "o", driven, f"t{axis}")
            if follow and f"r{axis}" not in skip:
                ma.wire(made, f"r{axis}", driven, f"r{axis}")
        if follow:
            ma.put(made, "ro", int(self.values.get(driven, "rotateOrder")))  # in the order it has
            ma.wire(made, "ro", driven, "ro")
        self.values.forget(wires=True)
        self._taken(record, driven, made, params, own)

    @staticmethod
    def _run_to_alone(records: Iterable[Any]) -> Set[str]:
        """The places of a curve a length runs to and nothing else reads, by their ids: the node that
        measures it is all there is of each."""
        read = [source for record in records for source in record.sources]
        ends = {str(source["to"]) for source in read if source.get("measure") == "arc_length" and source.get("to")}
        return ends - {str(source.get(key)) for source in read for key in ("id", "to") if key == "id" or source.get("measure") != "arc_length"}

    def _build_curve_place(self, record: Any, params: Mapping[str, Any], curve: str, driven: Optional[MaNode]) -> None:
        """A ``pointOnCurveInfo`` or a ``nearestPointOnCurve`` of the *curve*, its place wired into the
        ``translate`` of the node *driven*, through what that hangs under where it is told in the
        world; or for a derived node, whose numbers are read off it (:meth:`_place`), its frame a
        matrix only where one is asked for (:meth:`_derived_at`)."""
        ma, target = self.scene, str(record.target["id"])
        if driven is None:
            made = self._place_on(record, params, self._curve(curve), target)
            self._curve_places[target] = made, bool(params.get("follow", True))
            if params.get("parametric"):
                self._paces[target] = self._counted(self._curve(curve), params["parametric"])
            self._derived[target] = made, ""
            return
        if params.get("follow", True):
            raise RigRefusal("a point of a curve gives its node a place, and no turn of its own")
        if any(self.channels.origin(driven)):
            raise RigRefusal(f"{driven.name} is held by another point than its own")
        above = ma.nodes[driven.parents[0]] if driven.parents and not params.get("own") else None
        self._free(*self._keyed(driven, "translate"))
        end = self._place_on(record, params, self._curve(curve)), "p"
        if above is not None and self._off_world(above):
            into = self._make("pointMatrixMult", f"{driven.name}_pointMatrixMult1")
            ma.wire(*end, into, "ip")
            ma.wire(driven, "pim", into, "im")
            end = into, "o"
        ma.wire(*end, driven, "t")

    def _place_on(self, record: Any, params: Mapping[str, Any], shape: MaNode, stands: str = "") -> MaNode:
        """The node that tells the place *record* says of the curve *shape*, one for every record that
        says the same (:meth:`_once`); one a length alone runs to is the ``arcLengthDimension``, the
        shape of the transform it is called by."""
        ma, near, spans = self.scene, self._source(record, "near"), params.get("parametric")
        nearest, ends = params["kind"] == "nearest", stands in self._run_to
        if nearest and near is None:
            raise RigRefusal("the nearest place of a curve needs what it is nearest to")
        kind = "arcLengthDimension" if ends else "nearestPointOnCurve" if nearest else "pointOnCurveInfo"
        told = json.dumps([params.get("u"), bool(params.get("percent")), bool(params.get("local")), near and near["id"], record.name], sort_keys=True)
        key = f"{kind} {shape.id} {told}"
        fresh = not self._live(key)

        def make() -> Tuple[MaNode, str]:
            named = record.name or f"{kind}1"
            holds = next((one for one in ma.find(self._leaf(stands)) if one.type == "transform"), None) or self._make("transform", self._leaf(stands)) if ends else None
            made = self._make(kind, named, holds)
            ma.wire(shape, "l" if params.get("local") else "ws", made, "ng" if ends else "ic")
            if params.get("percent"):
                ma.put(made, "top", True)
            if nearest:
                ma.wire(*self._spot_of(near["id"]), made, "ip")
            return made, ""

        made = self._lead(self._once(key, make)[0])
        if fresh and not nearest:  # past what is shared: what sets it is a record's own
            held = (1.0, 0.0) if params.get("percent") or not spans else self._counted(shape, spans)
            self._dial(record, made, "uParamValue" if ends else "parameter", params.get("u", 0.0), "animCurveTU", *held)
        return made

    def _spot_of(self, node_id: str) -> Tuple[MaNode, str]:
        """The output that is the point *node_id* stands at in the file's world."""
        if node_id in self._curve_places:
            return self._curve_places[node_id][0], "p"
        node = None if node_id in self._derived else self._require(node_id)
        origin = tuple(map(float, self.channels.origin(node))) if node is not None else ()
        for kid in (self.scene.nodes[uid] for uid in node.children) if node is not None else ():
            if kid.type == "locator" and tuple(self.values.three(kid, "localPosition")) == (origin or (0.0, 0.0, 0.0)):
                return kid, "wp"

        def parted() -> Tuple[MaNode, str]:
            made = self._make("decomposeMatrix", f"{self._leaf(node_id)}_spot_decomposeMatrix1")
            self.scene.wire(*(self._stands_at(node) if node is not None else self._derived_at(node_id)), made, "imat")
            return made, "ot"

        return self._once(f"spot of {node_id}", parted)

    def _derived_at(self, node_id: str) -> Tuple[MaNode, str]:
        """The output that is where the derived node *node_id* stands, as a matrix: of a place of a
        curve, its way there, its normal, the cross of the two and the place, made now that it is asked for."""
        if node_id not in self._curve_places:
            return self._derived[node_id]
        made, turned = self._curve_places[node_id]
        ma = self.scene

        def framed() -> Tuple[MaNode, str]:
            if not turned:
                held = self._make("composeMatrix", f"{made.name}_composeMatrix1")
                ma.wire(made, "p", held, "it")
                return held, "omat"
            held = self._make("fourByFourMatrix", f"{made.name}_fourByFourMatrix1")
            for row, (by, out) in enumerate(((made, "nt"), (made, "nn"), self._across(made), (made, "p"))):
                for column, axis in enumerate("xyz"):
                    ma.wire(by, f"{out}{axis}", held, f"i{row}{column}")
            return held, "o"

        return self._once(f"frame of {made.id}", framed)

    def _across(self, point: MaNode) -> Tuple[MaNode, str]:
        """The third axis at the *point* of a curve: the cross of its way and its normal."""

        def crossed() -> Tuple[MaNode, str]:
            made = self._make("vectorProduct", f"{point.name}_vectorProduct1")
            self.scene.put(made, "op", 2)
            self.scene.wire(point, "nt", made, "i1")
            self.scene.wire(point, "nn", made, "i2")
            return made, "o"

        return self._once(f"across {point.id}", crossed)

    def _off_world(self, node: MaNode) -> bool:
        """Whether *node* stands off the world's own place, turn and size, or something
        moves it or what it hangs under."""
        line = [node]
        while line[-1].parents:
            line.append(self.scene.nodes[line[-1].parents[0]])
        plugs = ("offsetParentMatrix", *(f"{what}{axis}" for what in ("translate", "rotate", "scale") for axis in "XYZ"))
        moved = any(self.values.source(one, plug) for one in line for plug in plugs)
        return moved or not self._identity(self.values.world(node))

    def _path_up(self, record: Any, made: MaNode, up_ref: Mapping[str, Any], within: Optional[Tuple[MaNode, str]]) -> None:
        """Turn the up of the motion path *made* as the graph's *up_ref* says: told in what the
        node it moves hangs under, where that is not the world (*within*, its inverse)."""
        ma, up, kind = self.scene, self._source(record, "up"), up_ref.get("kind")
        if kind == "normal":
            ma.put(made, "wut", 4)
        elif up is not None:
            by, way = self._up_by(up["id"], up_ref.get("axis") or ())
            ma.put(made, "wut", 1 if kind == "object" else 2)
            if way:
                self._three(made, "wu", way)
            self._feed_matrix(made, "wum", self._told_in(by, within, made))
        elif kind == "point":
            self._faces_point(made, up_ref, within)
        elif up_ref.get("vector"):
            self._three(made, "wu", self._world(up_ref["vector"]))
            if within is not None:
                ma.put(made, "wut", 2)
                ma.wire(*within, made, "wum")

    def _twist_along(self, path: MaNode, twist: Mapping[str, Any]) -> None:
        """Twist what is on the motion path *path* by where on it that is, as ``along`` of *twist*
        says: ``[[place, degrees about the way it runs], ...]``, a straight run between two. A
        driven key of the path's front twist over its own ``uValue``."""
        if "front" in twist or "roll" in twist or not path.values.get("fractionMode"):
            raise RigRefusal("a path twisted by its place counts it by its length, and is twisted no other way about its front")
        self._over_place(path, "animCurveUA", [(place, turn * self._way_on(path)) for place, turn in twist["along"]], path, "ft", f"{path.name}_frontTwist")

    @staticmethod
    def _way_on(path: MaNode) -> float:
        """Which way the front twist of the motion *path* turns about the way it runs."""
        return -1.0 if path.values.get("inverseFront") else 1.0

    def _over_place(self, path: MaNode, kind: str, keys: Iterable[Sequence[float]], into: MaNode, plug: str, named: str, by: str = "u", past: str = "constant") -> None:
        """A driven key *named* of straight runs through *keys*, of *kind*, over the motion
        *path*'s own ``uValue`` (or its *by*), and as said *past* its ends, into *plug* of *into*."""
        curve, keys = self._make(kind, named), [tuple(map(float, key)) for key in keys]
        ends = [f'setAttr ".{side}" {MaParts.INFINITY[past]}' for side in ("pre", "pst")] if past != "constant" else ()
        self.scene.say(curve, 'setAttr ".tan" 2', 'setAttr ".wgt" no', *ends)
        self.scene.run(curve, "ktv[]", [repr(v) for key in keys for v in key], 2)
        for side, at, (a, b) in (("i", 0, keys[:2]), ("o", len(keys) - 1, keys[-2:])) if past == "linear" else ():
            self._goes_on(curve, side, at, (b[1] - a[1]) * self.values.shown(curve) / (b[0] - a[0]))
        self.scene.wire(path, by, curve, "i")
        self.scene.wire(curve, "o", into, plug)

    def _lapped(self, path: MaNode) -> str:
        """Have the motion *path* go round its closed way again past an end, where Maya's own
        stands: the attribute given it that counts its laps, 1 a whole length, its ``uValue`` a
        driven key of the lap it is in."""
        if not path.values.get("fractionMode"):
            raise RigRefusal("a path that goes round again counts its way by its length")
        self.scene.give(path, "laps", 0.0)
        self._over_place(path, "animCurveUU", ((0, 0), (1, 1)), path, "u", f"{path.name}_uValue", "laps", "cycle")
        return "laps"

    def _beyond(self, path: MaNode, stood: MaNode, ways: Sequence[Sequence[float]]) -> Tuple[MaNode, str]:
        """What stands on the motion *path* (*stood*), going on past its ends as *ways* say, where
        Maya's own stands: a place in its own axes that is none along the way, a driven key past
        it, times where it is there."""
        slid, whole = self._make("composeMatrix", f"{path.name}_beyond"), self._make("multMatrix", f"{stood.name}_whole")
        start, end = (self._point(way) for way in ways)
        for axis, before, after in zip("xyz", start, end):
            if max(abs(before), abs(after)) > self.SAME_NUMBER:
                self._over_place(path, "animCurveUL", ((-1, before), (0, 0), (1, 0), (2, after)), slid, f"it{axis}", f"{slid.name}_translate{axis.upper()}", past="linear")
        for at, term in enumerate((slid, stood)):
            self.scene.wire(term, "omat", whole, f"i[{at}]")
        return whole, "o"

    def _lets_turn(self, node: MaNode, front: Sequence[float], up: Sequence[float], twisted: Iterable[str]) -> None:
        """Let a motion path give *node* its whole turn. A path turns a node's ``rotate``, its
        *front* and its *up* each one axis of that, and twists it (the ways *twisted*) about
        the axes as they run. What else turns the node (its rotate axis, a joint's orient: the
        up axis change a root is stated with) stays where that is still so, and goes where it
        is not: past the path an orient turns it on, and a rotate axis that turns a twisted
        axis round would twist it the other way."""
        oriented = self.scene.is_a(node, "joint") and any(self.values.three(node, "jointOrient"))
        ways = dict(zip(("front", "up", "side"), (front, up, MaMatrix.cross(front, up))))
        runs = [(self._turns(node, [abs(v) for v in axis] if way in twisted else axis), way in twisted) for way, axis in ways.items()]
        if oriented or any(max(axis if twists else map(abs, axis)) < 1.0 - self.STRAIGHT for axis, twists in runs):
            self._rests(node, MaMatrix.IDENTITY, MaMatrix.IDENTITY)

    def _counted(self, shape: MaNode, spans: Sequence[float]) -> Tuple[float, float]:
        """``(scale, offset)`` from a place counted over *spans* to one over the curve *shape*
        as the file holds it, whose own count may begin and end elsewhere."""
        held = MaCurveShape.of(self.values, shape)
        first, last = held.domain if held is not None else (spans[0], spans[-1])
        pace = (last - first) / ((spans[-1] - spans[0]) or 1.0)
        return (1.0, 0.0) if abs(pace - 1.0) < 1e-9 and abs(first - spans[0]) < 1e-9 else (pace, first - spans[0] * pace)

    # ------------------------------------------------------------------ what drives a channel
    #: An angle as the math reads it (degrees), from what a plug carries (radians), and back.
    DEGREES, RADIANS = math.degrees(1.0), math.radians(1.0)

    def _kind(self, node: MaNode, attr: str) -> str:
        """The type of *node*'s *attr* (either of its names, or a slot's: ``target[0].targetOffsetRotateX``)."""
        attr = MaText.leaf(attr)
        return (self.scene.row(node, self.scene.long(node, attr) or attr) or ("", ""))[1]

    def _held(self, plug: str) -> Tuple[MaNode, str, float, float]:
        """``(node, attribute, scale, offset)`` the file holds *plug* by (:class:`MaChannels`),
        a constraint's own weight by its attribute."""
        owned = self._owned.get(plug)
        if owned is not None:
            return owned[1:]
        node_id, channel = RigGraph.split_plug(plug)
        if node_id in self._nowhere:
            return self._past(plug, *self._nowhere[node_id], channel)
        node = self._require(node_id)
        kind, dot, attr = channel.partition(".")
        kind = kind if dot else ""  # an attribute a person calls by one of these words is one like any other
        if kind == RigNode.DRAWN:  # of what it draws: its first shape's, under the name it has there
            (node, *others), held = self._drawn(plug, node), (attr, 1.0, 0.0)
            if attr == MaNodes.SHOWN:  # what shows one of them shows them all (``MaNodes.blinks``)
                self._alike[(node.id, attr)] = tuple((other, attr) for other in others)
        elif kind == RigNode.STATED:
            node, held = self._stated(plug, node, attr)
        elif kind == RigNode.LIMIT:
            held = self._limited(node, channel)
        else:
            held = self.channels.held(node, channel)
        if held is None:
            raise RigRefusal(f"{plug}: no one attribute of {node.name} holds it")
        attr, scale, offset = held
        attr = self._slot(plug, node, attr)
        self._has(node, attr, plug)
        return node, attr, float(scale), float(offset)

    def _limited(self, node: MaNode, channel: str) -> Optional[Tuple[str, float, float]]:
        """What holds the end *channel* of a limit of *node*'s own (``RigNode.LIMIT``), as
        ``MaChannels.limited`` says the channel it limits: the other end where that runs the other way."""
        own, end, switch = RigGraph.limit_of(channel) or ("", 0, False)
        held = self.channels.limited(node, own) if own else None
        if held is None or held[0] not in self._LIMITED or not held[1]:
            return None
        attr, scale, offset = held
        name = self.CHANNELS[RigGraph.limit_on(self._LIMITED[attr], end if scale > 0.0 else 1 - end, switch)]
        return (name, 1.0, 0.0) if switch else (name, scale, offset)

    def _has(self, node: MaNode, attr: str, plug: str = "") -> None:
        """Give *node* the number *attr* where it has none, as what the graph states it holds
        where that is a *plug* of its own (``RigGraph.held``)."""
        key = f"attribute {node.id} {attr}"

        def give() -> None:
            self.scene.say(node, f'addAttr -ci true -k true -sn "{attr}" -ln "{attr}" -at "double"')
            held = self._stated_at(plug) if plug else None
            if RigGraph.is_keyed(held):
                self._keys(held, node, attr, f"{node.name}_{attr}")
            elif held is not None:
                self.scene.put(node, attr, float(held))

        if self._live(key) or self.scene.canon(node, attr) is None:
            self._once(key, give)

    def _slot(self, plug: str, node: MaNode, attr: str) -> str:
        """The attribute *node* holds *plug* by where the graph names it otherwise than the
        file: a slot of a vector the node's type declares (its ``of`` and ``at``) is the part
        the type calls that (``overrideColorR`` of ``overrideColorRGB``); else *attr*."""
        whole, at = self._slots.get(plug, ("", 0))
        if whole and not self.scene.long(node, attr):
            self._once(f"row {node.id} {whole}", lambda: self.scene.give_row(node, whole))
        parts = self.scene.children_of(node, whole) if whole and not self.scene.long(node, attr) and self.scene.long(node, whole) else ()
        return parts[at] if at < len(parts) else attr

    def _drawn(self, plug: str, node: MaNode) -> List[MaNode]:
        """The shapes *node* draws, first the one that holds what is said of them all
        (``MaPlaced.drawn``); where it draws none, what shows it is its first joints' to say, as
        another app's armature draws its bones."""
        kids = [self.scene.nodes[uid] for uid in node.children]
        shapes = [kid for kid in kids if self.scene.is_a(kid, "shape") and not kid.values.get("intermediateObject")]
        if not shapes and plug.endswith(f"{RigNode.DRAWN}.{MaNodes.SHOWN}"):
            shapes = [kid for kid in kids if kid.type == "joint"]
        if not shapes:
            raise RigRefusal(f"{plug}: {node.name} draws nothing that holds it")
        return shapes

    def _stated(self, plug: str, node: MaNode, word: str) -> Tuple[MaNode, Optional[Tuple[str, float, float]]]:
        """``(the light or the camera *node* draws, (the attribute that is its *word*, a scale,
        an offset))``, the attribute's number of the word's (``MaLights.stated``,
        ``MaCameras``); one its type leaves to its renderer is added to it, at what it is unsaid.
        A weight of the mesh it draws is one of the blend shape that calls it that, a number of
        what deforms it one of that deformer's."""
        weight, _colon, setting = MaShapeWeights.word(f"{RigNode.STATED}.{word}").partition(":")
        if weight:
            return self._weighed(plug, node, weight, setting)
        number = MaDeformNumbers.word(f"{RigNode.STATED}.{word}")
        if number:
            return self._deformed(plug, node, number)
        scene = MaTextScene(self.scene, self.values)
        lights = MaLights(scene, scene.colors, whole=True)
        shape = next((one for one in self._drawn(plug, node) if one.type == "camera" or lights.is_light(one)), None)
        if shape is None:
            raise RigRefusal(f"{plug}: {node.name} draws no light and no camera")
        said = MaCameras.stated(scene, shape) if shape.type == "camera" else lights.stated(node, shape)
        held = next(((attr, 1.0 / times, 0.0) for attr, (own, times) in said.items() if own == word and times), None)
        key = held and f"attribute {shape.id} {held[0]}"
        if key and (self._live(key) or self.scene.lacks(shape, held[0])):
            self._once(key, lambda: self.scene.give(shape, held[0], float(MaLights.CONTROLS[held[0]][1])))
        return shape, held

    def _weighed(self, plug: str, node: MaNode, weight: str, setting: str = "") -> Tuple[MaNode, Tuple[str, float, float]]:
        """``(the blend shape of the mesh *node* draws that calls one so, (the plug of its
        *weight*, or that of its own that is *setting*, 1, 0))``; what drives it drives each other
        that holds the same shape (:meth:`MaChannels.weight_plugs`)."""
        (blend, attr), *others = self.channels.weight_plugs(node, weight) or ((None, ""),)
        if blend is not None:
            self._alike[(blend.id, setting or attr)] = tuple((other, setting or name) for other, name in others)
            return blend, (setting or attr, 1.0, 0.0)
        for shape in self._drawn(plug, node):
            for blend, _place in MaMesh.deformers(self.values, shape) if shape.type == "mesh" else ():
                called = MaShapeWeights.aliases(self.values.stored(blend, "attributeAliasList")) if blend.type == "blendShape" else {}
                held = next((attr for attr, alias in called.items() if alias == weight), None)
                if held is not None:
                    return blend, (setting or held, 1.0, 0.0)
        raise RigRefusal(f"{plug}: no blend shape of {node.name} has a target of that name")

    def _deformed(self, plug: str, node: MaNode, word: str) -> Tuple[MaNode, Tuple[str, float, float]]:
        """``(a deformer of the mesh *node* draws, (the attribute that is its number *word*, a
        scale, an offset))``; what drives it drives each other that holds the same number
        (:meth:`MaChannels.deform_plugs`)."""
        found = list(self.channels.deform_plugs(node, word) or ())
        for shape in () if found else self._drawn(plug, node):
            steps = [step for step, _place in reversed(MaMesh.deformers(self.values, shape))] if shape.type == "mesh" else []
            found += [(*held, 1.0, 0.0) for channel, held in MaDeformNumbers.of(self.values, steps).items() if MaDeformNumbers.word(channel) == word]
        if not found:
            raise RigRefusal(f"{plug}: nothing that deforms {node.name} in Maya has that number")
        (step, attr, by, at), *others = found
        self._alike[(step.id, attr)] = tuple((other, name, scale / by, offset - at * scale / by) for other, name, scale, offset in others)
        return step, (attr, by, at)

    def _shared_numbers(self, records: Iterable[Any]) -> Tuple[Set[str], Dict[str, List[str]]]:
        """Of the *records* that set a number of a deformer (:meth:`_stated`): the ids of those
        whose number the file has none of (:meth:`MaChannels.deform_plugs`), and, by the first
        that sets one, those that set it again: one deformer of several meshes, or one blend shape
        a record switches by each of its weights."""
        gone, first, again = set(), {}, {}
        for record in records:
            node_id, channel = RigGraph.split_plug(record.target) if isinstance(record.target, str) else ("", "")
            node = self._node(node_id) if MaDeformNumbers.said(channel) else None
            if node is None:
                continue
            if MaDeformNumbers.word(channel) and self.channels.deform_plugs(node, MaDeformNumbers.word(channel)) is None:
                gone.add(record.id)
                continue
            try:
                step, held = self._stated(record.target, node, channel.partition(".")[2])
            except RigRefusal:
                continue  # told of as it is built
            lead = first.setdefault((step.id, held[0]), record.id)
            if lead != record.id:
                again.setdefault(lead, []).append(record.id)
        return gone, again

    def _past(self, plug: str, kind: str, path: str, channel: str) -> Tuple[MaNode, str, float, float]:
        """``(node, attribute, scale, offset)`` the file holds *plug* by, where it is no channel
        of the tree's (*kind*, *path*): what the builder was given says where (``ends``), an
        attribute that holds the graph's number by its name, one that holds it in another unit
        with the scale and the offset it does by. Each other attribute that holds it is driven
        with the first (:meth:`_drive`). What the answer made to hold it (a gain at 1, between
        a map and its shader) is the record's, and goes with it."""
        if not self._ends:
            raise RigRefusal(f"{plug}: nothing of the file holds it")
        found = self._ends(kind, path, channel)
        if not found or not found[1]:
            raise RigRefusal(f"{plug}: nothing of the file holds it")
        node, held = found
        (first, by, at), *others = ((end, 1.0, 0.0) if isinstance(end, str) else end for end in held)
        self._alike[(node.id, first)] = tuple((node, attr, scale / by, offset - at * scale / by) for attr, scale, offset in others)
        return node, first, float(by), float(at)

    def _converted(self, node: MaNode, attr: str, factor: float) -> Tuple[MaNode, str]:
        made = self._make("unitConversion", "unitConversion1")
        self.scene.put(made, "cf", factor)
        self.scene.wire(node, attr, made, "i")
        return made, "o"

    def _unit(self, node: MaNode, attr: str) -> float:
        """The unit the math tells *attr* in, of what the file holds: where it is a length, the
        one the scene is worked in, so a number in it reads as the ones beside it."""
        return MaEval.scales(self.scene.worked)["distance"] if self._kind(node, attr) == "distance" else 1.0

    def _read(self, node: MaNode, attr: str) -> Tuple[MaNode, str]:
        """*node*'s *attr* as the math reads it: an angle in degrees, a time in frames, a length
        in the scene's unit (:meth:`_unit`), as Maya converts one."""
        kind = self._kind(node, attr)
        if kind == "time":
            return self._once(f"frames {node.id} {attr}", lambda: self._framed(node, attr, 1.0))
        by = self.DEGREES if kind == "angle" else 1.0 / self._unit(node, attr)
        return self._converted(node, attr, by) if by != 1.0 else (node, attr)

    @staticmethod
    def _is_clock(end: Tuple[MaNode, str]) -> bool:
        """Whether the output *end* is the scene's clock, which a key curve goes by unwired and
        an expression says as ``frame``. A time a person's own attribute holds is a number
        as any other, told in frames (:meth:`_read`)."""
        return end[0].type == "time"

    def _framed(self, node: MaNode, attr: str, by: float) -> Tuple[MaNode, str]:
        """The time *node*'s *attr* holds as a plain number, *by* for each frame, through the
        node Maya makes for one."""
        made = self._make("timeToUnitConversion", "timeToUnitConversion1")
        self.scene.put(made, "cf", by / self.values.ticks)
        self.scene.wire(node, attr, made, "i")
        return made, "o"

    def _drive(self, source: Tuple[MaNode, str], node: MaNode, attr: str, told: Optional[Tuple[MaNode, str]] = None) -> None:
        """Wire *source* into *attr*, and into each other that holds the same number; *told* is
        that number as the math tells it, where *source* is it as Maya holds one."""
        for node, part, *unit in ((node, attr), *self._alike.get((node.id, attr), ())):
            if unit and unit != [1.0, 0.0]:  # the same number in another unit
                self._linear(told or source, *unit, node, part, self._named_for(node, part))
                continue
            if self._timed(node, part):
                self._free((node, part))
            self.scene.wire(*source, node, part)

    def _give(self, source: Tuple[MaNode, str], node: MaNode, attr: str) -> None:
        """Drive *attr* with what the math gives (an angle in degrees, or one itself; a length
        in the scene's unit; a time in frames)."""
        if self._kind(node, attr) == "time":
            made = self._make("unitToTimeConversion", "unitToTimeConversion1")
            self.scene.put(made, "cf", self.values.ticks)
            self.scene.wire(*source, made, "i")
            self._drive((made, "o"), node, attr)
            return
        by = self._unit(node, attr)
        if self._kind(node, attr) == "angle" and self._kind(*source) != "angle":
            by = self.RADIANS
        self._drive(self._converted(*source, by) if by != 1.0 else source, node, attr, source)

    def _live(self, key: str) -> bool:
        """Whether what was made once under *key* (:meth:`_once`) is still in the file."""
        return key in self._shared and self._history.is_held(self._shared[key][1])

    def _once(self, key: str, make: Callable[[], Any]) -> Any:
        """What *make* makes, an output most often, made once for every record that reads the same (*key*):
        Maya reads one output as often as it is wired (:attr:`_shared`). Each record that
        reads it holds it (``MaHistory.hold``), so it stays while one of them does."""
        if not self._live(key):
            self._shared.pop(key, None)
            self._history.hold(f"once {key}")  # first: what a make that raises began goes with its record
            with self._history.of(f"once {key}"):
                self._shared[key] = make(), self._history.who
        out, part = self._shared[key]
        self._history.hold(part)
        return out

    def _sourced(self, record: Any, sources: Optional[Sequence[Mapping[str, Any]]] = None) -> Tuple[Dict[str, Tuple[MaNode, str]], Dict[str, Tuple[float, float]]]:
        """Each role of *record* (of *sources*, those of its a number is read of): the output the
        math reads it at, and how what it reads there holds it (:meth:`_read`).
        A measure is the output of the nodes that make it, the same for every record that
        reads the same (:meth:`_once`). A number keyed in time that math reads is its curve's; a
        constraint's own strength is no source of what it computes (:meth:`_weigh`)."""
        ends: Dict[str, Tuple[MaNode, str]] = {}
        reads: Dict[str, Tuple[float, float]] = {}
        whole = {source["id"] for source in record.sources if source.get("own") and not str(source.get("part")).startswith("t")}
        for source in record.sources if sources is None else sources:
            role = str(source.get("role") or "a")
            if source.get("measure") == "distance":
                ends[role] = self._once(f"distance {source['id']} {source['to']}", lambda: self._distance(record, source))
                reads[role] = self.channels.length(), 0.0
            elif source.get("measure") == "arc_length":
                space = self._require(source["space"]) if source.get("space") else None
                if source.get("to"):
                    if source["to"] not in self._run_to or space is not None:
                        raise RigRefusal("a length runs to a place that nothing else reads, and is one of the world's")
                    ends[role], reads[role] = (self._curve_places[source["to"]][0], "al"), (self.channels.length(), 0.0)
                    continue
                ends[role] = self._once(f"arc_length {source['id']} {source.get('space') or ''}", lambda: (self._arc_length(source), "al"))
                reads[role] = self.channels.length(space), 0.0
            elif source.get("measure") == "place":
                ends[role], reads[role] = self._place(source, spot=bool(source.get("own")) and source["id"] not in whole)
            elif source.get("measure") == "parameter":
                ends[role], reads[role] = self._parameter(source["id"])
            elif source.get("measure") == "clock":
                ends[role], reads[role] = (self.scene.find("time1")[0], "o"), (self.values.fps / self._fps, 0.0)
            elif "plug" in source:
                ends[role], reads[role] = self._read_plug(source["plug"])
            elif "keys" in source:  # a curve a word of the math reads by (:meth:`_keyed_by`)
                ends[role] = KeyCurve.from_dict(source["keys"])
            elif record.shape == "channel" and RigGraph.is_keyed(source.get("weight")):
                node_id, attr = RigGraph.split_plug(str(record.target))
                ends[role], reads[role] = (self._keyed_curve(source["weight"], f"{self._leaf(node_id)}_{attr}_{role}"), "o"), (1.0, 0.0)
            elif "weight" not in source:  # a constraint's strength: its own number (:meth:`_weigh`)
                raise RigRefusal(f"{role}: a source of a kind no node reads")
        return ends, {role: (scale / self._unit(*ends[role]), offset / self._unit(*ends[role])) for role, (scale, offset) in reads.items()}

    def _read_plug(self, plug: str) -> Tuple[Tuple[MaNode, str], Tuple[float, float]]:
        """The output the math reads *plug* at, and how that holds it: the one attribute that
        does (:meth:`_held`), else what a translate holds along a way (``MaChannels.along``),
        the dot of a ``vectorProduct``: of its own numbers, so what it moves can move what
        the node hangs under."""
        try:
            node, attr, scale, offset = self._held(plug)
            return (node, attr), (scale, offset)
        except RigRefusal:
            node_id, channel = RigGraph.split_plug(plug)
            along = self.channels.along(self._require(node_id), channel) if node_id not in self._nowhere else None
            if along is None:
                raise
        node, (way, scale, offset) = self._require(node_id), along

        def made() -> Tuple[MaNode, str]:
            dot = self._make("vectorProduct", f"{node.name}_{channel.replace('.', '_')}_vectorProduct1")
            self.scene.wire(node, "t", dot, "input1")
            self.scene.put(dot, "input2", *way, kind="double3" if self._kind(dot, "input2") == "double3" else "float3")
            return dot, "ox"

        return self._once(f"along {plug}", made), (scale, offset)

    #: A ``place`` measure's part, as a ``decomposeMatrix`` gives it, or as a ``quatToEuler`` of
    #: that one's quaternion about the one axis (``a``).
    PLACED = {"t": "ot", "r": "or", "s": "os", "q": "oq", "h": "osh", "a": "or"}

    def _parameter(self, node_id: str) -> Tuple[Tuple[MaNode, str], Tuple[float, float]]:
        """How far along its curve the place *node_id* is, by the curve's spans as the graph counts them."""
        if node_id not in self._curve_places:
            raise RigRefusal(f"{node_id}: no place of a curve")
        made = self._curve_places[node_id][0]
        pace, first = self._paces.get(node_id, (1.0, 0.0))
        return (made, "pr"), (1.0 / pace, -first / pace)

    def _distance(self, record: Any, source: Mapping[str, Any]) -> Tuple[MaNode, str]:
        """A ``distanceBetween`` of the two nodes *source* names, each in the world."""
        made = self._make("distanceBetween", f"{self._leaf(RigGraph.split_plug(str(record.target))[0])}_distanceBetween1")
        for side, node_id in (("1", source["id"]), ("2", source["to"])):
            self.scene.wire(*self._world_of(node_id), made, f"im{side}")
            at = () if node_id in self._derived else self.channels.origin(self._require(node_id))
            if any(at):
                self.scene.put(made, f"p{side}", *(float(v) for v in at), kind="double3")
        return made, "d"

    def _place(self, source: Mapping[str, Any], spot: bool = False) -> Tuple[Tuple[MaNode, str], Tuple[float, float]]:
        """Where ``id`` stands in the frame of ``space`` (the world where none), one part of
        it, as ``MaRigReading`` reads one: a ``decomposeMatrix`` of its ``worldMatrix``, times
        the other's ``worldInverseMatrix`` (a ``multMatrix``) where there is a space. With
        ``own``, where its own channels stand it under what it hangs under, whatever moves it
        from there by its offset parent matrix; with *spot*, where nothing but its translate is
        read so, that alone, by a ``pointMatrixMult``: what turns it is no part of it, so two
        that aim at each other are no loop. A node whose axes are not the graph's
        (:meth:`MaChannels.axes`) is read through them, and through what *source* states:
        ``within`` that node's own frame, and the ``frame`` after the space's. Where the two
        undo each other, neither is written; a translate in a frame that only names the
        world's axes otherwise is one of those, its way said by a sign, and so is a number of
        its matrix (a ``rowFromMatrix``). One node
        in one frame is read again, not made again (:meth:`_once`): its world there, and a
        ``decomposeMatrix`` for each turn order (its ``ro``). An angle or a quaternion told by
        another pick (``RigProgram.PICKS``) is that one's own through one expression."""
        ma, part = self.scene, str(source["part"])
        name = self._leaf(str(source["id"]))
        derived, on = str(source["id"]) in self._derived, self._curve_places.get(str(source["id"]))
        node = None if derived else self._require(source["id"])
        before = self._constant(source.get("within")) if node is None else self._constant(self._moved(source.get("within"), node), self._held_frame(node))
        if part[0] == "t" and before is not None and all(abs(v) <= self.SAME_FRAME for v in before[12:15]):
            before = None  # what turns or sizes it where it stands moves it nowhere
        frame = f"place {source['id']} {source.get('space') or ''} {[round(v, 9) for v in before or ()]}{' own' if source.get('own') else ''}"
        if source.get("space"):
            held, size = None, 1.0
            length = self.channels.length(self._require(source["space"]))
            frame += f" {source.get('frame') or ''}"
        else:
            held, size = self._world_frame(source)
            length = size
            told = self._told_axis(held, "xyz".index(part[-1])) if held and part[0] in "tm" else None
            if told is not None:
                part, length, size, held = f"{part[:-1]}{'xyz'[told[0]]}", length * told[1], size * told[1], None
            frame += f" {[round(v, 9) for v in held or ()]}"
        if spot and node is not None and not (held or source.get("space") or before):
            made = self._once(f"spot {source['id']}", lambda: (self._spot(node), ""))[0]
            return (made, f"o{part[1]}"), (length, 0.0)
        if on is not None and part[0] in "tm" and not (held or source.get("space") or before):  # off the node that tells it
            by, out = self._across(on[0]) if part[:2] == "mz" else (on[0], {"t": "p", "mx": "nt", "my": "nn"}[part[:-1]])
            return (by, f"{out}{part[-1]}"), (length if part[0] == "t" else size, 0.0)

        def world() -> Tuple[MaNode, str]:
            stands = [self._derived_at(str(source["id"]))] if node is None else self._own_world(node) if source.get("own") else [(node, "wm")]
            factors: List[Any] = [*([before] if before else []), *stands]
            if source.get("space"):
                space = self._require(source["space"])
                axes = self._held_frame(space)
                after = self._constant(MaMatrix.inverse(axes) if axes else None, self._moved(source.get("frame"), space))
                factors += [(space, "wim"), *([after] if after else [])]
            elif held:
                factors.append(held)
            return factors[0] if len(factors) == 1 else (self._product(f"{name}_{'space' if source.get('space') else 'frame'}_multMatrix1", factors), "o")

        def parted(turn: int) -> Tuple[MaNode, str]:
            parts = self._make("decomposeMatrix", f"{name}_space_decomposeMatrix1")
            ma.wire(*self._once(frame, world), parts, "imat")
            if turn:
                ma.put(parts, "ro", turn)
            return parts, ""

        if part[0] == "m":  # a number of its matrix, off that row of it

            def row() -> Tuple[MaNode, str]:
                made = self._make("rowFromMatrix", f"{name}_{part[1]}_rowFromMatrix1")
                ma.put(made, "input", "xyz".index(part[1]))
                ma.wire(*self._once(frame, world), made, "matrix")
                return made, ""

            return (self._once(f"{frame} {part[:2]}", row)[0], f"output{part[2].upper()}"), (size, 0.0)

        # A decomposeMatrix tells its turn in one order: a turn reads off one in its own, any other part off any.
        reads = {"t": length, "s": size, "r": self._degrees, "a": self._degrees}
        orders, untold = range(len(MaMatrix.ORDERS)), f"{frame} untold"
        turn = MaMatrix.ORDERS.index(str(source.get("order") or "xyz")) if part[0] == "r" else next((ro for ro in orders if self._live(f"{frame} {ro}")), None)
        if turn is not None and self._live(untold) and not self._live(f"{frame} {turn}"):  # none has read its turn: it tells this one
            self._shared[f"{frame} {turn}"] = (parts, _), whose = self._shared.pop(untold)
            if turn:
                with self._history.of(whose):  # for each that reads its turn from here on
                    ma.put(parts, "ro", turn)
        parts = self._once(untold if turn is None else f"{frame} {turn}", lambda: parted(turn or 0))[0]

        def about() -> Tuple[MaNode, str]:  # the turn's twist: its quaternion's one axis and w
            made = self._make("quatToEuler", f"{name}_twist_quatToEuler1")
            for axis in (part[1], "w"):
                ma.wire(parts, f"oq{axis}", made, f"iq{axis}")
            if part[1] == "y":  # an order it is no middle of: the middle angle passes a half turn
                ma.put(made, "iro", MaMatrix.ORDERS.index("yzx"))
            return made, ""

        def picked() -> Tuple[MaNode, str]:
            ends = {f"I{k}": (parts, f"{self.PLACED[part[0]]}{axis}") for k, axis in enumerate(told)}
            holds: Dict[str, Tuple[float, float]] = {}
            if pick == RigGraph.NEAR:  # the node's own angles beside them
                for k, axis in enumerate(told, len(told)):
                    node, attr, by, plus = self._held(f"{source['id']}.rotate.{axis}")
                    ends[f"I{k}"], holds[f"I{k}"] = (node, attr), (round(by / self._degrees, 12), plus)
            made, text = self._program_node(RigProgram.PICKS[part[0], pick], holds, f"{name}_{'turn' if part[0] == 'r' else 'quaternion'}")
            self._put_in(made, text, ends)
            return made, ""

        if part[0] == "a":
            parts = self._once(f"{frame} about {part[1]}", about)[0]
        elif source.get("pick"):
            pick, told = str(source["pick"]), MaMatrix.ORDERS[turn] if part[0] == "r" else "xyzw"
            return (self._once(f"{frame} {turn} {part[0]} {pick}", picked)[0], f"out[{told.index(part[1])}]"), (reads.get(part[0], 1.0), 0.0)
        return (parts, f"{self.PLACED[part[0]]}{part[1]}"), (reads.get(part[0], 1.0), 0.0)

    def _told_axis(self, held: Sequence[float], axis: int) -> Optional[Tuple[int, float]]:
        """``(axis, sign)`` of the world that a place's *axis* is once *held* turns it, where
        it is one of them alone."""
        along = [float(held[4 * at + axis]) for at in range(4)]
        most = max(range(3), key=lambda at: abs(along[at]))
        rest = [abs(v) for at, v in enumerate(along) if at != most]
        return (most, math.copysign(1.0, along[most])) if max(rest) <= self.SAME_FRAME and abs(abs(along[most]) - 1.0) <= self.SAME_FRAME else None

    def _moved(self, stated: Optional[Sequence[float]], node: MaNode) -> Optional[Matrix]:
        """The constant a graph states in the frame of *node*, in the unit the file holds there."""
        if not stated:
            return None
        length = self.channels.length(node)
        return [*(float(v) for v in stated[:12]), *(float(v) / length for v in stated[12:15]), 1.0]

    def _constant(self, *factors: Optional[Sequence[float]]) -> Optional[Matrix]:
        """The product of the *factors* there are; ``None`` where it moves nothing."""
        held = MaMatrix.product(MaMatrix.IDENTITY, *(factor for factor in factors if factor))
        return None if all(abs(a - b) <= self.SAME_FRAME for a, b in zip(held, MaMatrix.IDENTITY)) else held

    def _product(self, named: str, factors: Iterable[Union[Sequence[float], Tuple[MaNode, str]]]) -> MaNode:
        """A ``multMatrix`` called *named* of *factors*, each a node's output or 16 numbers."""
        made = self._make("multMatrix", named)
        for at, factor in enumerate(factors):
            if isinstance(factor, tuple):
                self.scene.wire(*factor, made, f"i[{at}]")
            else:
                self.scene.put(made, f"i[{at}]", *factor, kind="matrix")
        return made

    def _turned_axes(self, node: MaNode) -> Optional[Matrix]:
        """The graph's axes of *node* in the file's node's own (:meth:`MaChannels.axes`), as a
        matrix its world is read through; ``None`` where the two are the same."""
        axes = self.channels.axes(node)
        return None if axes is None else [*(float(v) for row in axes for v in (*row[:3], 0.0)), 0.0, 0.0, 0.0, 1.0]

    def _held_frame(self, node: MaNode) -> Optional[Matrix]:
        """The graph's frame of *node* in the file's node's own, whole: its axes
        (:meth:`_turned_axes`), less the size only the file's holds (:meth:`MaChannels.size`),
        at the point the graph's stands (:meth:`MaChannels.origin`); ``None`` where the two are
        the same."""
        axes, size = self._turned_axes(node), [1.0 / v for v in self.channels.size(node)]
        sized = None if all(v == 1.0 for v in size) else MaMatrix.scaling(size)
        factors = [factor for factor in (axes, sized, self._origin(node)) if factor]
        return MaMatrix.product(*factors) if factors else None

    def _origin(self, node: MaNode, by: float = 1.0) -> Optional[Matrix]:
        """The move, *by* times, from where the file holds *node* to where the graph does
        (:meth:`MaChannels.origin`); ``None`` for none."""
        at = [by * float(v) for v in self.channels.origin(node)]
        return [*MaMatrix.IDENTITY[:12], *at, 1.0] if any(at) else None

    def _stands_at(self, node: MaNode) -> Tuple[MaNode, str]:
        """The output that holds, as its place, where the graph's *node* stands: its world matrix,
        from its pivot where it has one (:meth:`_origin`; ``MaRigReading._standing`` reads it back)."""
        origin = self._origin(node)
        return (node, "wm") if origin is None else (self._product(f"{node.name}_stands_multMatrix1", [origin, (node, "wm")]), "o")

    def _over_it(self, node: MaNode) -> Optional[MaNode]:
        """What *node* hangs under and moves with; ``None`` where nothing."""
        return self.scene.nodes[node.parents[0]] if node.parents and self.values.get(node, "inheritsTransform") else None

    def _spot(self, node: MaNode) -> MaNode:
        """A ``pointMatrixMult`` of where *node*'s own translate stands it."""
        made, (_own, *under) = self._make("pointMatrixMult", f"{node.name}_spot_pointMatrixMult1"), self._own_world(node)
        self.scene.wire(node, "t", made, "ip")
        if len(under) == 1:
            self._feed_matrix(made, "im", under[0])
        elif under:
            self.scene.wire(self._product(f"{node.name}_spot_multMatrix1", under), "o", made, "im")
        return made

    def _counts_from(self, node: MaNode) -> Optional[Matrix]:
        """The still frame *node*'s own channels count from: its offset parent matrix, or what
        a stack that took that says of it (``MaEval.counts_from``); ``None`` for none."""
        wired = self.values.source(node, "offsetParentMatrix") is not None
        frame = self.values.counts_from(node) if wired else list(self.values.matrix(node, "offsetParentMatrix"))
        return None if frame is None or self._identity(frame) else frame

    def _own_world(self, node: MaNode) -> List[Union[Matrix, Tuple[MaNode, str]]]:
        """What multiplies to where *node*'s own channels stand it."""
        above, beneath = self._over_it(node), self._counts_from(node)
        return [(node, "m"), *([] if beneath is None else [beneath]), *([] if above is None else [(above, "wm")])]

    #: How near a frame's numbers stand to none where it is none: what a host that holds
    #: single precision leaves of a quarter turn and a unit.
    SAME_FRAME = 1e-6

    def _world_frame(self, source: Mapping[str, Any]) -> Tuple[Optional[Matrix], float]:
        """``(the constant between a node's world and the frame a world place is read in,
        what the file's number is of the graph's)``. The place is the node's world in the
        graph's, times the frame *source* states (none: the graph's world itself); the file
        holds the node in its own world (``MaChannels.world``), so the constant is that
        world undone, then the frame. A frame that moves no origin gives its size to the
        reading, as a place in a space is read, and what is left is a turn: ``None`` where
        it is none, the two frames undoing each other."""
        stated = [float(v) for v in source.get("frame") or MaMatrix.IDENTITY]
        held = MaMatrix.product(MaMatrix.inverse(list(self.channels.world())), stated)
        size = 1.0
        if not any(abs(v) > self.SAME_FRAME for v in held[12:15]):
            sizes, shear, turn, _move = MaMatrix.parts(held)
            if max(sizes) - min(sizes) <= self.SAME_FRAME * max(map(abs, sizes)) and not any(abs(v) > self.SAME_FRAME for v in shear):
                size, held = sizes[0], turn
        if abs(size - 1.0) <= self.SAME_FRAME:
            size = 1.0
        same = all(abs(a - b) <= self.SAME_FRAME for a, b in zip(held, MaMatrix.IDENTITY))
        return (None if same else held), 1.0 / size

    def _arc_length(self, source: Mapping[str, Any]) -> MaNode:
        """A ``curveInfo`` measuring the curve *source* names: in the world, in its own space,
        or in another node's (through a ``transformGeometry``), as ``MaRigReading`` reads one."""
        ma, shape, space = self.scene, self._curve(source["id"]), source.get("space")
        info = self._make("curveInfo", f"{shape.name}_curveInfo1")
        if space == source["id"]:
            ma.wire(shape, "l", info, "ic")
        elif space:
            space = self._require(space)
            sized = self._held_frame(space) if any(v != 1.0 for v in self.channels.size(space)) else None
            whole = [(space, "wim"), *([MaMatrix.inverse(sized)] if sized else [])]
            ma.wire(*self._curve_by(shape, whole[0] if sized is None else (self._product(f"{shape.name}_space_multMatrix1", whole), "o")), info, "ic")
        else:
            ma.wire(shape, "ws", info, "ic")
        return info

    def _curve_by(self, shape: MaNode, matrix: Tuple[MaNode, str], out: str = "ws") -> Tuple[MaNode, str]:
        """The curve *shape*, of the world or by another *out* of its own, as the output *matrix*
        takes it: what gives it."""
        moved = self._make("transformGeometry", f"{shape.name}_transformGeometry1")
        self.scene.wire(shape, out, moved, "ig")
        self.scene.wire(*matrix, moved, "txf")
        return moved, "og"

    def _feed(self, node: MaNode, plug: str, value: Union[float, Tuple[MaNode, str]]) -> None:
        if isinstance(value, tuple):
            self.scene.wire(*value, node, plug)
        else:
            self.scene.put(node, plug, float(value))

    #: The grammar's words MEL has none of: an expression's node says what each is.
    LACKING = ("lerp", "remap", "round")

    def _network(self, tree: ast.AST, ends: Mapping[str, Tuple[MaNode, str]], named: str, angle: bool = False) -> Union[float, Tuple[MaNode, str]]:
        """*tree* as Maya's nodes, each the one its form is read from (the reader's table, the
        other way: ``MaFunctions.written``): an output, or a number. Where it is to drive an
        *angle*, told in degrees, an output that is one stays it (:meth:`_give`).

        What another record computes alike, of the same outputs, is the node it made: Maya
        reads one output as often as it is wired (:attr:`_shared`).

        Raises:
            RigRefusal: A part no node computes (a bare quotient, which has no answer by
                nothing where Maya's nodes tell that apart): the expression's node, which has
                none either, is made instead (:meth:`_worked`).
        """
        read: Dict[str, Tuple[MaNode, str]] = {}

        class Ends(ast.NodeTransformer):  # each role as the output it reads: what makes two alike
            def visit_Name(self, name: ast.Name) -> ast.AST:
                held = ends.get(name.id)
                return ast.Name(f"{held[0].id}.{held[1]}", ast.Load()) if held else name

        def value(node: ast.AST) -> Union[float, Tuple[MaNode, str]]:
            if isinstance(node, ast.Name):
                if node.id not in read:  # one conversion of an angle, however often it is read
                    read[node.id] = self._read(*ends[node.id])
                return read[node.id]
            if isinstance(node, ast.Constant):
                return float(node.value)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                if isinstance(node.operand, ast.Constant):  # a number below zero, as Python spells one
                    return -float(node.operand.value)
                return value(ast.BinOp(node.operand, ast.Mult(), ast.Constant(-1.0)))
            return self._once(ast.dump(Ends().visit(copy.deepcopy(node))), lambda: computed(node))

        def fed(out: MaNode, plug: str, part: ast.AST) -> None:
            """*part* into *plug*, an angle there (told in radians) from the angle it is, else
            through Maya's own conversion."""
            if self._kind(out, plug) != "angle":
                self._feed(out, plug, value(part))
                return
            turned = ast.parse(RigExpr.reduce(f"degrees({ast.unparse(part)})"), mode="eval").body
            end = ends.get(turned.id) if isinstance(turned, ast.Name) else None
            if end is not None and self._kind(*end) == "angle":
                self.scene.wire(*end, out, plug)
                return
            given = value(turned)
            self._feed(out, plug, self._converted(*given, self.RADIANS) if isinstance(given, tuple) else given)

        def computed(node: ast.AST) -> Tuple[MaNode, str]:
            if getattr(getattr(node, "func", None), "id", None) == "remap" and MaFunctions.written(node) is None:
                # The straight ramp Maya makes one with: a file that states none holds its low end.
                out = self._make("remapValue", f"{named}_remapValue1", None, MaStops(MaRigReading.STRAIGHT).said("vl"))
                for plug, part in zip(("i", "imn", "imx", "omn", "omx"), node.args):
                    self._feed(out, plug, value(part))
                return out, "ov"
            inner, by = turned(node)
            return self._converted(*told(inner), by) if inner is not None else given(node)

        curves = {role for role, end in ends.items() if isinstance(end, tuple) and end[0].type.startswith("animCurve")}

        def given(node: ast.AST) -> Tuple[MaNode, str]:
            summed = MaFunctions.summed(node, curves) if curves else None
            if summed is not None:
                out = self._make("blendWeighted", "blendWeighted1", None, f'setAttr -s {sum(plug.startswith("input") for plug in summed)} ".i"')
                for plug, part in summed.items():
                    self._feed(out, plug, value(part))
                return out, "output"
            found = MaFunctions.written(node)
            if found is None:
                raise RigRefusal(f"no node computes {ast.unparse(node)}")
            kind, settings, attr, reads = found
            out, rows = self._make(kind, f"{named}_{kind}1"), self.scene.types.rows(kind)
            for setting, held in zip(MaFunctions.SETTINGS.get(kind, ()), settings):
                if held != rows[setting][4]:
                    self.scene.put(out, setting, held)
            for plug, part in reads.items():
                fed(out, plug, part)
            return out, attr

        def turned(node: ast.AST) -> Tuple[Optional[ast.AST], float]:
            """``(the angle a node gives, what it is multiplied by)`` that *node* is, if it is one."""
            by = node.right.value if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) and isinstance(node.right, ast.Constant) else None
            for side, factor in ((node.left, by),) if by is not None else ((node, 1.0),):
                found = MaFunctions.written(side)
                if found is not None and self.scene.types.rows(found[0])[found[2]][1] == "angle":
                    return side, float(factor)
            return None, 1.0

        def told(node: ast.AST) -> Tuple[MaNode, str]:
            return self._once(f"angle {ast.dump(Ends().visit(copy.deepcopy(node)))}", lambda: given(node))

        inner, by = turned(tree)
        if angle and inner is not None and abs(by * self.RADIANS - 1.0) < 1e-9:
            return told(inner)
        return value(tree)

    #: The key curve Maya drives a channel of a kind by.
    DRIVES = {"angle": "animCurveUA", "distance": "animCurveUL"}

    def _keyed_by(self, expr: str, ends: Mapping[str, Any], named: str, kind: str = "") -> Tuple[str, Mapping[str, Any]]:
        """*expr* over *ends* with each number a key curve gives in it (``keyed``) an output of
        that curve, made here over what it goes by: the clock alone, or a driven key. One the
        channel *expr* drives is given by, whole or as a part of a sum, is of the channel's
        *kind*, as Maya keys it."""
        expr, lifted = RigExpr.lifted(expr)
        if not lifted:
            return expr, ends
        ends, whole = dict(ends), RigExpr.affine(expr)
        summed = MaFunctions.summed(ast.parse(RigExpr.reduce(expr), mode="eval").body, lifted) or {}
        gives = {part.id for plug, part in summed.items() if plug.startswith("input")} | ({whole[0]} if whole else set())
        for name, (keys, over) in lifted.items():
            curve = ends[keys]
            ramp = self._ramp(ast.parse(over, mode="eval").body, curve)
            if ramp is not None:  # the share of a range through a ramp: a ``remapValue``
                expr, between = self._ramped(expr, name)
                ends[name] = self._ranged(ramp, over, between, ends, named)
                continue
            if whole and whole[0] == name:
                curve, expr = curve.with_values_mapped(*whole[1:]), name
            reads, clock = RigExpr.affine(over), any(self._is_clock(ends[role]) for role in RigExpr.names(over))
            time = ends[reads[0]] if reads is not None and reads[1] > 0.0 and reads[0] else None
            timed, made = time is not None and self._kind(*time) == "time", kind if name in gives else ""
            # One of its own for each that reads it: a person edits one channel's keys, never another's.
            node = self._lead(self._make(MaParts.CURVES.get(made, "animCurveTU") if timed else self.DRIVES.get(made, "animCurveUU"), named))
            if made == "distance":  # the file holds a length in centimeters, the math tells it in the scene's unit
                curve = curve.with_values_mapped(self._unit(node, "o"), 0.0)
            if not MaParts(self.scene).key(node, curve.with_times_mapped(1.0 / reads[1], -reads[2] / reads[1]) if timed else curve):
                raise RigRefusal(f"{named}: its keys play in a way Maya's do not")
            if not timed:
                self._feed(node, "i", self._expression(over, ends, named) if clock else self._worked(over, ends, named))
            elif not clock:  # a time of a person's own: Maya wires it straight in
                self.scene.wire(*time, node, "i")
            ends[name] = node, "o"
        return expr, ends

    @staticmethod
    def _ramped(expr: str, name: str) -> Tuple[str, List[str]]:
        """``(*expr* over what the ramp *name* gives, the two numbers it goes between)``: those *expr* mixes by
        it, times and past what stands around that, so that all of it is one ``remapValue``."""
        between = ["0.0", "1.0"]
        for part in ast.walk(ast.parse(expr, mode="eval")):
            if isinstance(part, ast.Call) and getattr(part.func, "id", None) == "lerp" and ast.unparse(part.args[2]) == name:
                rest = RigExpr.swapped(expr, ast.unparse(part), "_")
                if name not in RigExpr.names(rest):  # read by nothing else
                    expr, between = RigExpr.swapped(rest, "_", name), list(map(ast.unparse, part.args[:2]))
                break
        fit = RigExpr.affine(expr)
        if fit is None or fit[0] != name:
            return expr, between
        return name, [RigExpr.reduce(f"({end}) * {fit[1]!r} + {fit[2]!r}") for end in between]

    @staticmethod
    def _ramp(over: ast.AST, curve: Any) -> Optional[MaStops]:
        """The ramp a ``remapValue`` takes *over* through where *curve* is one over a number's
        share of a range (``MaRigReading._of_remapValue``, the other way)."""
        if getattr(getattr(over, "func", None), "id", None) != "remap" or [getattr(part, "value", None) for part in over.args[3:]] != [0.0, 1.0]:
            return None
        return MaStops.drawn(curve)

    def _ranged(self, ramp: MaStops, over: str, gives: Sequence[str], ends: Mapping[str, Any], named: str) -> Tuple[MaNode, str]:
        """What a ``remapValue`` *gives*, from the one to the other, of *over* through *ramp*:
        one node for all that read the same."""
        fed = [*map(ast.unparse, ast.parse(over, mode="eval").body.args[:3]), *gives]

        def made() -> Tuple[MaNode, str]:
            node = self._make("remapValue", f"{named}_remapValue1", None, ramp.said("vl"))
            for plug, part in zip(("i", "imn", "imx", "omn", "omx"), fed):
                self._feed(node, plug, self._worked(part, ends, named))
            return node, "ov"

        reads = {role: re.sub(r"\W", "_", f"n{ends[role][0].id}_{ends[role][1]}") for part in fed for role in RigExpr.names(part)}
        return self._once(f"ramp {ramp.stops} {[RigExpr.inlined(part, reads) for part in fed]}", made)

    def _worked(self, expr: str, ends: Mapping[str, Tuple[MaNode, str]], named: str, angle: bool = False) -> Union[float, Tuple[MaNode, str]]:
        """What gives *expr*: the nodes it reads as (:meth:`_network`), or one ``expression``
        node where a part has none; a number where it is one."""
        expr, ends = self._keyed_by(expr, ends, named)
        before = self._history.mark()
        try:
            return self._network(ast.parse(RigExpr.reduce(expr), mode="eval").body, ends, named, angle)
        except RigRefusal:
            self._history.back(before)  # what the network began
            return self._expression(expr, ends, named)

    def _expression(self, expr: str, ends: Mapping[str, Tuple[MaNode, str]], named: str) -> Tuple[MaNode, str]:
        """The output of one ``expression`` node that says *expr*, each role one of its inputs:
        the words a driver says it in (``RigExpr.to_python``: a remainder ``fmod``, a power
        ``pow``, a choice), a word MEL has none of restated (:attr:`LACKING`), as MEL says
        them (``MaExpression.mel``), the clock by its own word. ``MaRigReading`` reads each back.

        Raises:
            RigRefusal: It says what no MEL does.
        """
        said = RigExpr.names(expr)
        times = [role for role in ends if role in said and self._is_clock(ends[role])]
        roles = [role for role in ends if role in said and role not in times]  # its inputs in the record's order
        reads = {**{role: f"I[{index}]" for index, role in enumerate(roles)}, **dict.fromkeys(times, "frame")}
        text = RigExpr.to_python(RigExpr.restated(expr, self.LACKING), reads)

        class Whole(ast.NodeTransformer):  # a whole number as MEL writes one
            def visit_Constant(self, number: ast.Constant) -> ast.AST:
                whole = isinstance(number.value, float) and number.value.is_integer()
                return ast.Constant(int(number.value)) if whole else number

        try:
            body = MaExpression.mel(f"O[0] = {ast.unparse(Whole().visit(ast.parse(text, mode='eval')))}", told=self.scene.number).strip()
        except ValueError as error:
            raise RigRefusal(f"an expression's node says no such thing: {error}") from error
        made = self._lead(self._make("expression", f"{named}_EXP", None, 'setAttr -k on ".nds"'))
        if roles:
            self.scene.say(made, f'setAttr -s {len(roles)} ".in"')
        self.scene.put(made, "ixp", body, kind="string")
        self._keep_time(made, body)
        for index, role in enumerate(roles):
            self.scene.wire(*self._read(*ends[role]), made, f"in[{index}]")
        return made, "out[0]"

    def _linear(self, source: Tuple[MaNode, str], scale: float, offset: float, node: MaNode, attr: str, named: str) -> None:
        """``source * scale + offset``, each told as the math tells it (:meth:`_read`), driving
        *attr*, as the reader reads each node: a wire alone, a ``reverse`` (``1 - a``), a
        ``multiplyDivide``, a ``plusMinusAverage``; none where it is that attribute itself, as it
        is. The clock, where math is done with it, is an ``expression``, as a person writes one."""
        if source[0] is node and source[1] == attr and (scale, offset) == (1.0, 0.0):
            return
        if scale == 1.0 and not offset and self._kind(*source) == self._kind(node, attr) in ("angle", "distance", "time"):
            self._drive(source, node, attr)  # an angle to an angle, a length to a length: Maya converts nothing
            return
        if scale == 1.0 and not offset and self._kind(*source) == "time":
            self._drive(self._framed(*source, self.RADIANS if self._kind(node, attr) == "angle" else self._unit(node, attr)), node, attr, source)
            return
        if self._is_clock(source):
            self._give(self._expression(RigExpr.reduce(f"a * {scale!r} + {offset!r}"), {"a": source}, self._named_for(node, attr)), node, attr)
            return
        tree = ast.parse(RigExpr.reduce(f"a * {scale!r} + {offset!r}"), mode="eval").body
        given = self._network(tree, {"a": source}, named)
        if not isinstance(given, tuple):
            raise RigRefusal(f"{node.name}.{attr} is driven by nothing")
        self._give(given, node, attr)

    @staticmethod
    def _role(record: Any) -> str:
        """The one source a ``linear`` or a ``curve`` reads, by whatever role it has."""
        return str(record.sources[0].get("role") or "a")

    def _build_linear(self, record: Any, params: Mapping[str, Any]) -> None:
        scale, offset = float(params.get("scale", 1.0)), float(params.get("offset", 0.0))
        self._build_expr(record, {"expr": f"{self._role(record)} * {scale!r} + {offset!r}"})

    def _driven_at(self, record: Any) -> Tuple[MaNode, str, float, float]:
        """:meth:`_held` of the plug the channel *record* sets. Of one its node puts its own over
        (``blend_adds``), what that counts from is its own's, and a size's unit too: of a
        product only one part has it."""
        node, attr, scale, offset = self._held(str(record.target))
        if record.params.get("blend_adds") is None:
            return node, attr, scale, offset
        return node, attr, 1.0 if attr[:-1] == "scale" else scale, 0.0

    def _build_over(self, record: Any, build: Callable[[Any, Mapping[str, Any]], None]) -> None:
        """Have *build* make the channel *record*, and put what its node holds of its own there
        over it (:meth:`_put_over`), as the layers it is made of are (``MaLayers.write``)."""
        node, attr, _scale, _offset = self._held(str(record.target))
        if attr[:-1] not in self.ADDS:
            raise RigRefusal(f"{record.target}: a number of its own over what sets it, of no place, turn or size")
        keys = self.values.source(node, attr) if self._timed(node, attr) else None
        if keys is not None:
            self._free((node, attr))
        place = self.channels.own_place(node)
        build(record, record.params.copy())
        self.values.forget(wires=True)
        self._put_over(node, attr, self.values.source(node, attr), keys, place, record.params.get("blend", 1.0))
        self.values.forget(wires=True)

    def _build_expr(self, record: Any, params: Mapping[str, Any]) -> None:
        """The math as the file tells each number (:meth:`_read`, ``RigExpr.through``), as the
        nodes it reads as, or one ``expression`` node where a part has none, or it reads
        nothing: the channel is held all the same."""
        node, attr, scale, offset = self._driven_at(record)
        ends, reads = self._sourced(record)
        unit = self._unit(node, attr)
        expr = RigExpr.through(str(params["expr"]), reads, (scale / unit, offset / unit), self.channels.near(attr) / unit)
        named = self._named_for(node, attr)
        expr, ends = self._keyed_by(expr, ends, named, self._kind(node, attr))
        fit = RigExpr.affine(expr)
        if fit is not None and fit[0]:
            role, by, plus = fit
            self._linear(ends[role], by, plus, node, attr, named)
            return
        if any(self._is_clock(ends[role]) for role in RigExpr.names(expr) if role in ends):
            self._give(self._expression(expr, ends, named), node, attr)  # one line that says ``frame``, no network of it
            return
        given = self._worked(expr, ends, named, self._kind(node, attr) == "angle")
        self._give(given if isinstance(given, tuple) else self._expression(expr, ends, named), node, attr)

    def _build_program(self, record: Any, params: Mapping[str, Any]) -> None:
        """A ``program`` as one ``expression`` node, named as its node is: its text as MEL
        (:meth:`MaExpression.mel`), each input as the file holds it read back into the
        graph's units, or through its key curve where it is read by one (``keyed``), its
        outputs ``O[k]`` the node's ``out[k]``, which a record reading one wires from (:meth:`_held`)."""
        ends, reads = self._sourced(record)
        program = RigGraph.split_plug(str(record.target))[0]
        named = self._leaf(program)
        for role, keyed in ((str(source["role"]), source["keyed"]) for source in record.sources if source.get("keyed")):
            over = RigExpr.through(role, {role: reads[role]}, (1.0, 0.0))
            ends[role] = self._worked(f"keyed(keys, {over})", {role: ends[role], "keys": KeyCurve.from_dict(keyed)}, f"{named}_{role}")
            reads[role] = 1.0, 0.0
        made, text = self._program_node(str(params["program"]), reads, named, params.get("tables") or ())
        self._put_in(made, text, ends)
        for k in RigProgram.outputs(text):
            self._owned[f"{program}.O[{k}]"] = (record.id, made, f"out[{k}]", 1.0, 0.0)

    def _program_node(self, program: str, reads: Mapping[str, Tuple[float, float]], named: str, tables: Sequence[Mapping[str, Any]] = ()) -> Tuple[MaNode, str]:
        """``(an expression node called *named* that computes *program*, carried with its
        *tables*, its text here)``: its inputs, each read back into the graph's units (*reads*,
        :meth:`_sourced`), still to be wired (:meth:`_put_in`)."""

        text = RigProgram.in_units(program, reads)
        made = self._lead(self._make("expression", named, None, 'setAttr -k on ".nds"'))
        inputs = RigProgram.inputs(text)
        if inputs:
            self.scene.say(made, f'setAttr -s {inputs[-1] + 1} ".in"')
        self.scene.put(made, "ixp", MaExpression.mel(text, tables, self.scene.number).rstrip("\n"), kind="string")
        self._keep_time(made, text)
        return made, text

    def _keep_time(self, made: MaNode, text: str) -> None:
        """Wire the clock into the expression *made* where its *text* reads it, as Maya does."""
        if self.scene.CLOCK.search(text):
            self.scene.wire(self.scene.find("time1")[0], "o", made, "tim")

    def _put_in(self, made: MaNode, text: str, ends: Mapping[str, Tuple[MaNode, str]]) -> None:
        """Wire each input the expression *made* reads in its *text* from its end."""
        for k in RigProgram.inputs(text):
            self.scene.wire(*self._read(*ends[f"I{k}"]), made, f"in[{k}]")

    def _build_stack(self, record: Any, params: Mapping[str, Any]) -> None:
        """Another app's constraints Maya has none of, as one ``expression`` of what they
        compute (``params.program``), its outputs the node's world by its offset parent
        matrix: its own channels, keys and all, stay its own beneath. Each constraint's
        strength is a number of the expression's, keyed or driven as a Maya constraint's
        weight is (:meth:`_weigh`), and the constraints, by their app's own words, ride it
        for a reader that has them (``MaEval.STACK``). A still frame it held in that matrix,
        which its channels count from, is said beside them (``MaEval.STACK_FRAME``)."""
        node = self._require(record.target["id"])
        if list(record.target.get("channels") or ()) != ["offset_parent"] or not params.get("program"):
            raise RigRefusal("only a program of where the node stands is built")
        if self.values.source(node, "offsetParentMatrix") is not None:
            self._offset_free(node)
        beneath = self._counts_from(node)
        ends, reads = self._sourced(record)
        made, text = self._program_node(str(params["program"]), reads, record.name or f"{node.name}_constraints1")
        ends.update((role, (made, attr)) for role, attr in self._keep_constraints(made, record, params["constraints"]).items())
        self._put_in(made, text, ends)
        rows = self._make("fourByFourMatrix", f"{node.name}_constraints_fourByFourMatrix1")
        for k in range(12):
            self.scene.wire(made, f"out[{k}]", rows, f"i{k // 3}{k % 3}")
        axes, above = self._held_frame(node), self._over_it(node)
        undone = [(node, "im"), *([MaMatrix.inverse(axes)] if axes else [])]
        under = [] if above is None else [(above, "wim")]
        product = self._product(f"{node.name}_constraints_multMatrix1", [*undone, (rows, "o"), list(self.channels.world()), *under])
        if beneath is not None:
            self.scene.give(product, MaEval.STACK_FRAME, beneath)
        self.scene.wire(product, "o", node, "opm")
        self._size_aside(node)
        self._weigh(record, made)

    def _size_aside(self, node: MaNode) -> None:
        """Have each joint that sets aside all the size *node* stands at
        (``MaChannels.sets_aside``) read that. Maya wires a parent's own ``scale`` to it,
        which is not all of it where an offset parent matrix has a part in where that stands."""
        below = [held for held in (self.scene.nodes[uid] for uid in node.children) if self.scene.is_a(held, "joint") and self.values.get(held, "segmentScaleCompensate")]
        below = [held for held in below if self.values.source(held, "inverseScale") == (node, "scale") and self.channels.sets_aside(held)]
        if not below or self.values.source(node, "offsetParentMatrix") is None:
            return
        parts = self._make("decomposeMatrix", f"{node.name}_size_decomposeMatrix1")
        self.scene.wire(self._product(f"{node.name}_size_multMatrix1", [(node, "m"), (node, "opm")]), "o", parts, "imat")
        self._free(*((held, "inverseScale") for held in below))
        for held in below:
            self.scene.wire(parts, "os", held, "is")
        self.values.forget(wires=True)

    def _keep_constraints(self, made: MaNode, record: Any, constraints: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
        """Have *made* keep another app's *constraints* by that app's own words
        (``MaEval.STACK``), each number of theirs a source says one of its own
        (``MaEval.numbers_kept``): the strength of each, called as a Maya constraint's weight is,
        and each setting that moves. ``{role of the source: that number}``."""
        out, called = {}, MaEval.numbers_kept(constraints)
        for index, source in enumerate(record.sources):
            role = str(source.get("role"))
            if role not in called:
                continue
            out[role] = f"w{index}"
            within = " -dv 1 -min 0 -max 1" if index < len(constraints) else ""
            self.scene.say(made, f'addAttr -ci true -k true -sn "w{index}" -ln "{called[role][0]}"{within} -at "double"')
            self.scene.put(made, f"w{index}", self._literal(source.get("weight", 1.0)), flags="-k on")
        self.scene.give(made, MaEval.STACK, json.dumps(constraints, separators=(",", ":")))
        return out

    def _build_idle(self, record: Any, params: Mapping[str, Any]) -> None:
        """Another app's constraints that move nothing (switched off, or given nothing to act
        by) on a ``network`` node, which moves nothing either: kept as a stack's expression
        keeps one (:meth:`_keep_constraints`), and linked to the node they are on and to each
        they read (``MaEval.KEPT_ON``, ``MaEval.KEPT_READS``). One the file does not hold is
        read no more."""
        node, held = self._require(record.target["id"]), params["constraints"]
        made = self._lead(self._make("network", record.name or f"{node.name}_constraints_off1"))
        self._keep_constraints(made, record, held)
        self.scene.link(made, MaEval.KEPT_ON, {0: node})
        reads = {int(source["role"][1:]): self._node(source["id"]) for source in record.sources if "id" in source}
        self.scene.link(made, MaEval.KEPT_READS, {at: read for at, read in reads.items() if read is not None}, many=True)
        self._weigh(record, made)

    def _build_curve(self, record: Any, params: Mapping[str, Any]) -> None:
        """A driven key: each point and slope in the file's units, read through a
        conversion where its driver is an angle."""
        node, attr, scale, offset = self._driven_at(record)
        ends, reads = self._sourced(record)
        role = self._role(record)
        params = RigExpr.over_unit(params, reads[role])
        kind = self._kind(node, attr)
        curve = self._lead(self._make(self.DRIVES.get(kind, "animCurveUU"), self._named_for(node, attr)))
        points = [list(map(float, point)) for point in params.get("points") or ()]
        past = [params.get("pre", "constant"), params.get("post", "constant")]
        smooth = params.get("interp") != "linear"
        stated = smooth and all(len(point) >= 4 for point in points)
        on = [f'setAttr ".{plug}" {MaParts.INFINITY[end]}' for plug, end in zip(("pre", "pst"), past) if end != "constant"]
        self.scene.say(curve, f'setAttr ".tan" {1 if stated else 18 if smooth else 2}', 'setAttr ".wgt" no', *on)
        xs, ys = [x for x, *_rest in points], [y * scale + offset for _x, y, *_rest in points]
        self.scene.run(curve, "ktv[]", [repr(MaText.typed(v)) for pair in zip(xs, ys) for v in pair], 2)
        held = self.values.shown(curve)  # its slopes are of its values as it holds them (a turn's, radians)
        slope = lambda angle: self._fps * math.tan(math.radians(angle)) * scale * held  # noqa: E731
        for side, at in (("i", 2), ("o", 3)) if stated else ():
            slopes = [slope(point[at]) for point in points]
            self.scene.run(curve, f"k{side}x[]", [repr(1.0 / math.hypot(1.0, s)) for s in slopes])
            self.scene.run(curve, f"k{side}y[]", [repr(s / math.hypot(1.0, s)) for s in slopes])
        for side, i, end in (("i", 0, past[0]), ("o", len(points) - 1, past[1])) if not smooth and len(points) > 1 else ():
            if end != "linear":
                continue
            # A straight end key's tangent past it is flat: a straight curve that goes on states
            # it, as its point says or else along its last span.
            j = 1 if i == 0 else i - 1
            self._goes_on(curve, side, i, slope(points[i][2 if i == 0 else 3]) if len(points[i]) >= 4 else (ys[i] - ys[j]) * held / (xs[i] - xs[j]))
        self.scene.wire(*self._read(*ends[role]), curve, "i")
        self._drive((curve, "o"), node, attr)

    def _goes_on(self, curve: MaNode, side: str, at: int, slope: float) -> None:
        """Have the straight driven key *curve* go on past its key *at*, an end, at *slope*, on
        that *side* of it (``i`` in, ``o`` out)."""
        x, y = (v / math.hypot(1.0, slope) for v in (1.0, slope))
        self.scene.say(curve, f'setAttr ".k{side}t[{at}]" 1', f'setAttr ".k{side}x[{at}]" {x!r}', f'setAttr ".k{side}y[{at}]" {y!r}')

    def _build_skin(self, record: Any, params: Mapping[str, Any]) -> None:
        """Nothing: the file states a mesh's skin, a surface's, a lattice's or a curve's, or its clusters, with its shape.
        But it must be there, or its rig is the rig of nothing."""
        ma, node = self.scene, self._require(record.target["id"])
        wanted = {held.id for held in (self._node(s["id"]) for s in record.sources if s.get("id")) if held}
        for shape in (ma.nodes[uid] for uid in node.children if any(ma.is_a(ma.nodes[uid], kind) for kind in ("mesh", "nurbsCurve", "nurbsSurface", "lattice"))):
            at, handles = shape.sources.get(MaMesh.FED.get(shape.type, "inMesh")), set()
            while at:
                step = ma.nodes[at[0]]
                joints = {uid for plug, (uid, _out) in step.sources.items() if plug.startswith("matrix[")}
                if step.type == "cluster" and "matrix" in step.sources:
                    joints = handles = handles | {step.sources["matrix"][0]}
                if wanted and step.type in ("skinCluster", "cluster") and wanted <= joints:
                    return
                through = re.search(r"\[\d+\]$", at[1])  # of what bends several shapes, the way of this one
                at = step.sources.get(f"input{through[0] if through else '[0]'}.inputGeometry") or step.sources.get("inputGeometry")
        raise RigRefusal(f"{node.name} has no {'cluster of each' if params.get('clusters') else 'skinCluster over'} {len(wanted)} joint(s)")


class MaRigBuilder(_MaRigBuilderInternal):
    """A RigGraph planned against Maya and built in the text of a ``.ma``, with no Maya:
    the builder ``RigTransfer.apply`` asks for, measured by what the file's nodes work out
    (``MaEval``).

    Example:
        >>> MaRigBuilder(scene).build(graph, nodes)["built"]
        ['rec_001']
    """

    def _build_character(self, record: Any, params: Mapping[str, Any]) -> None:
        """A HumanIK character, as HumanIK's own commands make one of the record's roles
        (:meth:`MaHumanIk.network`): its nodes, what HumanIK says of each joint, control
        and effector it links, every wire; its definition and solver settings the record's.
        The keys on what it solves go: it drives them again."""
        ma = self.scene
        members: Dict[str, MaNode] = {}
        for part, node_id in zip(record.target.get("parts") or (), record.target.get("chain") or ()):
            members[f"joint:{part}"] = self._require(node_id)
        for source in record.sources:
            members[f"{source['role']}:{source['part']}"] = self._require(source["id"])
        network = MaHumanIk.network(members, keying=bool(params.get("keying")))
        top = next(node for node in network["nodes"] if node["key"] == "{c}")
        character = self._lead(self._make(top["type"], str(params.get("name") or "Character")))
        made = {"{c}": character}
        for node in network["nodes"]:
            if node is not top:
                key = node["key"]
                asked = key.replace("{c}", character.name) if "{c}" in key else f"{key.rstrip('0123456789')}#"
                made[key] = self._make(node["type"], asked, None, *node["said"])
        for key, own in (("{c}", params.get("definition")), (next((n["key"] for n in network["nodes"] if n["type"] == "HIKProperty2State"), ""), params.get("settings"))):
            for attr, value in (own or {}).items():
                ma.put(made[key], attr, value)
        solved = [(members[w[2]], ma.canon(members[w[2]], w[3])) for w in network["wires"] if w[0].startswith("net:") and w[2].startswith("joint:")]
        self._free(*(end for end in solved if end[1] and self._timed(*end)))
        for member, said in network["members"].items():
            node = members[member]
            stated = {line.strip().rstrip(";").strip() for line in node.text}
            for statement in said:
                added = re.search(r' -ln "(\w+)"', statement) if statement.startswith("addAttr") else None
                if statement not in stated and not (added and ma.long(node, added.group(1))):
                    ma.say(node, statement)
        for source, out, target, into, words in network["wires"]:
            ends = [made[end[4:]] if end.startswith("net:") else members[end] for end in (source, target)]
            ma.wire(ends[0], out, ends[1], into, words.strip())

    REGISTRY = {
        "transform/character": "_build_character",
        "transform/surface": "_build_surface",
        "transform/rivet": "_build_rivet",
        "transform/blend": "_build_blend",
        "transform/aim": "_build_aim",
        "transform/ik": "_build_ik",
        "transform/spline_ik": "_build_spline_ik",
        "transform/path": "_build_path",
        "transform/matrix": "_build_matrix",
        "transform/stack": "_build_stack",
        "channel/linear": "_build_linear",
        "channel/curve": "_build_curve",
        "channel/expr": "_build_expr",
        "channel/program": "_build_program",
        "points/skin": "_build_skin",
        "idle/stack": "_build_idle",
    }

    #: What of an op it does not build, and why (``RigCapability.refuses``); all else of its
    #: row (``RigGraph.OPS``) it does.
    REFUSES: Dict[str, Dict[str, str]] = {
        "transform/spline_ik": {
            "twist.distribution=texture": "a twist by a texture that is no ramp",
            "up_ref.kind=relative": "an up by where each joint stood when it was bound",
            "up_ref.kind=matrix": "an up by a matrix that is no node's",
        },
    }

    @classmethod
    def capability(cls) -> Dict[str, Any]:
        """What Maya holds of a rig, as the data a planner reads (``RigCapability``)."""
        return {"target": "maya", "builds": list(cls.REGISTRY), "refuses": cls.REFUSES}

    def build(self, graph: Mapping[str, Any], nodes: Iterable[MaNode], landing: Any = None) -> Dict[str, Any]:
        """Plan *graph* and build what the plan allows over *nodes*: ``built``, ``baked``,
        ``verify``, ``report``, ``plan`` and ``edits``, as every host's builder says them.
        *landing* is asked where each node stands before anything is built (the file
        measures a node from the point its matrix stands at, which its source may not:
        ``RigLanding.stand``), and not for its axes: a joint stands in the file as its
        source has it."""
        rig = RigGraph.from_dict(graph)
        plan = RigPlanner.plan(rig, RigCapability.from_dict(self.capability()))
        self._reset(rig.source)
        self._words = {record.name for record in rig.records if record.name}
        self._index(nodes)
        self._nowhere = {node.id: (node.kind, node.path) for node in rig.nodes if node.kind in RigNode.NOWHERE and node.kind != RigNode.PROGRAM}
        self._graph, self._stated_at = rig, rig.held
        self._slots = {
            f"{node.id}.{name}": (str(held["of"]), int(held["at"])) for node in rig.nodes for name, held in (node.attrs or {}).items() if held.get("of") and held.get("at") is not None
        }
        self.values.forget()
        try:
            return self._build_all(rig, plan, landing)
        finally:
            self.values.forget()

    def _build_all(self, rig: RigGraph, plan: Any, landing: Any) -> Dict[str, Any]:
        """:meth:`build` once *rig* is planned (*plan*) and its nodes found."""
        if landing is not None:
            with self.scope():
                landing.stand(self.sample_world)
                # How each stands by its own channels: what a record adds to them at every frame
                # alike is told from here alone.
                landing.axes_before(self.sample_axes, landing.axes)
        records = self._as_handled([record for record in map(rig.record, plan.build) if record is not None])
        gone, again = self._shared_numbers(records)
        records = [record for record in records if record.id not in gone]
        self._run_to = self._run_to_alone(records)
        self._showed = self._pose({node_id for record in records for node_id in record.node_ids()})
        self._keepers = {}
        for record in records:
            for node_id in (RigGraph.split_plug(plug)[0] for _path, plug in record.plug_paths()) if record.shape == "transform" else ():
                if record.name and node_id.rpartition("/")[2] == UsdLayers.spelled(record.name) and node_id not in self._paths:
                    self._keepers.setdefault(node_id, record.id)
        owns = {
            self._own_weight(record, source.get("weight")) for record in records if record.shape in ("transform", "idle") for source in record.sources
        } | {self._own_plug(record, {"plug": plug}) for record in records if record.shape == "transform" for path, plug in record.plug_paths() if record.op in ("ik", "rivet") or not path.startswith("sources.")}  # an IK's pole holds it by one of its own, a rivet each place
        owns |= {plug for record in records for path, plug in record.plug_paths() if path.startswith("params.pole_ref.")}  # its axes may trade (:meth:`_traded`)
        self._resized = {node.id for record in records for node in map(self._node, self._sized_by(record)) if node is not None}
        self._feeders = {str(record.target): record for record in records if record.shape == "channel" and str(record.target) in owns}
        solves = [(record, set(record.target_ids()), record.params.get("rank", 1)) for record in records if record.op in ("ik", "spline_ik")]
        self._retaken = {  # by the first of them as by the last, which finds its joints where that one left them
            record.id: taken for record, turned, rank in solves if (taken := {i for _other, others, over in solves if over != rank and others & turned for i in (others if over > rank else turned)})
        }
        self._builds, self._built_at = [], self.values.frame
        built: List[str] = []
        baked, report = list(plan.bake), [entry.to_dict() for entry in plan.report]
        # A node whose own keys stand it apart from where it plays is one its record moves,
        # and one a record takes in part is stated so at whatever frame the file stands; a
        # spline's handle stands by its solve, whatever a record of its own would.
        apart = {node_id for record in records for node_id in record.stood_ids()} | set(getattr(landing, "landed", None) or ()) | RigTransfer.mixed({"graph": {"records": [record.to_dict() for record in records]}})
        # What lies on a surface before what is held from there; a constraint's own weight with it
        # (:meth:`_weigh`), so after it. Each after what moves the nodes it reads, or what those hang
        # under (how it holds its node is worked out from where they stand), what drives a channel of one
        # that stands apart till then, and the programs whose outputs it does.
        fed = {record.id for record in self._feeders.values()}
        makers: Dict[str, List[Any]] = {}
        for record in records:
            for node_id in record.target_ids():
                if record.shape == "transform" or record.op == "program" or record.shape == "channel" and node_id in apart:
                    makers.setdefault(node_id, []).append(record)
        for node_id, record_id in self._keepers.items():
            makers.setdefault(node_id, []).append(rig.record(record_id))
        turners: Dict[str, List[Any]] = {}  # what drives a channel of a node's own turn
        for record in records:
            node_id, channel = RigGraph.split_plug(str(record.target)) if record.shape == "channel" and isinstance(record.target, str) else ("", "")
            if channel.startswith("rotate"):
                turners.setdefault(node_id, []).append(record)
        ranked = sorted(records, key=lambda record: (record.op not in ("surface", "rivet"), record.op != "program", record.id in fed, record.params.get("rank", 1)))

        def moves(record: Any) -> Iterator[Any]:
            # A number of a record's own is set as it is built (:meth:`_dial`): after what that is read from.
            dialed = (node_id for _path, plug in record.plug_paths() if plug in self._feeders for node_id in self._feeders[plug].source_ids())
            for node_id in record.target_ids() if record.params.get("hinged") else ():  # whose axes it may restate (:meth:`_split`)
                yield from turners.get(node_id, ())
            # The handle of a solve and the twist it bends by are worked out from where its chain hangs.
            hangs = (RigGraph.parent_of(node_id) for node_id in record.target_ids()[:1] if record.op == "ik")
            for node_id in (*record.source_ids(), *dialed, *hangs):
                while node_id:
                    yield from makers.get(node_id, ())
                    node_id = "" if node_id in self._keepers else RigGraph.parent_of(node_id)  # a number of a constraint's own waits on that alone

        going = {record.id for record in records}
        loose = RigVerify.loose(rig, going)
        for record in RigGraph.in_turn(ranked, moves):
            record_id = record.id
            if record_id in self._done:
                built.append(record_id)
                continue
            self._of(record_id)
            kind = f"{record.shape}/{record.op}"
            # What each app's own solver lays, and what follows that, is held to nothing, or to its place alone.
            free = RigVerify.left_free(record, loose)
            moved = [(node, not free.get(i, False)) for i in record.target_ids() if i not in apart and i not in self._retaken.get(record.id, ()) and free.get(i, True) and (node := self._node(i))]
            stood = [self.values.world(node) for node, _whole in moved]
            try:
                if kind not in self.REGISTRY:
                    raise RigRefusal(f"nothing builds a {kind}")
                build = getattr(self, self.REGISTRY[kind])
                if record.shape == "channel" and record.params.get("blend_adds") is not None:
                    self._build_over(record, build)
                else:
                    build(record, record.params.copy())
                self.values.forget(wires=True)
                self._reread(record_id, self._halved.pop(record_id, set()))
                led = [node for node in map(self._node, record.target_ids()) if node is not None and self.scene.is_a(node, "transform")]
                if any(map(self.values.loop, led)):
                    raise RigRefusal("where it stands follows from itself")
                off = self._off(stood, moved)
                if off > self.AWAY and self.again([record_id]):
                    off = self._off(stood, moved)
                if off > self.AWAY:  # a turn that never changes is none `RigVerify` sees
                    raise RigRefusal(f"it would stand {off:.3g} cm from where it stood")
            except Exception as error:  # noqa: BLE001 -- a build that fails is data
                self.remove(record_id)
                baked.extend(name for name in record.baked_ids() if name not in baked)
                report.append(RigVerify.unbuilt(record, error))
                going.discard(record_id)
                loose = RigVerify.loose(rig, going)
                continue
            built.append(record_id)
            self._builds.append(record)
            self._done.update(again.get(record_id, ()))
        for record in records:
            if record.op == "surface" and record.id in built:  # once all that may move the surface is built
                self._lay(record)
                self._hold_place(record)
        self._of("")
        verify = [record_id for record_id in built if record_id in plan.verify]
        return {"built": built, "baked": baked, "verify": verify, "report": report, "plan": plan.to_dict(), "edits": []}

    def _as_handled(self, records: Sequence[Any]) -> List[Any]:
        """*records* with the IK ones, among their places, as what each reaches for stands in the
        file: Maya bends a chain by the one set up before it (``MaIk.scale``), so a chain that
        was a handle there is set up between those it was."""
        stands = {uid: at for at, uid in enumerate(self.scene.nodes)}

        def place(record: Any) -> int:
            goals = (self._node(source["id"]) for source in record.sources if source.get("role") == "goal")
            return min((stands[goal.id] for goal in goals if goal is not None), default=len(stands))

        solved = iter(sorted((record for record in records if record.op == "ik"), key=place))
        return [next(solved) if record.op == "ik" else record for record in records]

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
        self.values.forget()
        try:
            yield
        finally:
            self.values.go(here)

    def sample_world(self, node_id: str, frame: float) -> Optional[Tuple[float, float, float]]:
        """Where the node *node_id* names stands at *frame*, or ``None``; no number where that
        follows from itself (``MaEval.loops``), or at some frame only Maya knows it
        (``MaTextScene.strays``), which verifies nothing."""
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
        rides = self._rides.get(node.id)
        lost = self.values.loop(node) or rides is not None and self.scene.nodes.get(rides.id) is rides and MaTextScene(self.scene, self.values).strays(rides)
        return [math.nan] * 16 if lost else self.values.world(node)

    def nodes_of(self, record_id: str) -> List[MaNode]:
        """The nodes the record *record_id* is here: the one that is the record first (its
        constraint, its handle, its expression, the node its math ends in: :meth:`_lead`),
        then the rest it made, as they were made. None of a record that was not built, or
        was taken back (:meth:`remove`). What a link to something the record took in is
        wired to (``MaLanding.stands``)."""
        lead = self._leads.get(record_id)
        all_of = ([lead] if lead is not None else []) + self._history.made(record_id)
        return list({node.id: node for node in all_of if self.scene.nodes.get(node.id) is node}.values())

    def _lead(self, node: MaNode, whatever: bool = False) -> MaNode:
        """Hold *node* as the one the record being built is, of all it makes
        (:meth:`nodes_of`): the first so held, or *node* *whatever* was held before (a
        handle, over what holds it at its goal)."""
        if whatever or self._current not in self._leads:
            self._leads[self._current] = node
        return node

    def again(self, record_ids: Sequence[str]) -> Dict[str, None]:
        """Build each of *record_ids*, which did not hold, the other way Maya has of saying it:
        an IK's chain (:meth:`_restated`). Returns those so built (``RigVerify.verify_plan``)."""
        return {record_id: None for record_id in record_ids if self._restated(record_id)}

    def _restated(self, record_id: str) -> bool:
        """Whether the chain of the IK *record_id* was restated to bend about a hinge
        (:meth:`_split`), all that was built on its joints with it."""
        turned = self._split(record_id)
        self._reread(record_id, turned)
        return bool(turned)

    def _split(self, record_id: str, first: bool = False) -> Set[int]:
        """Restate each joint past the first of the IK *record_id*'s chain, or its *first*, so that
        it bends about one of its own axes. Returns those so restated, by id.

        Maya's solver bends a chain along a line in its joints' angles (``MaIk``), another
        app's about a hinge, and the two part where a joint's axes stand off the bend. A
        joint's rest is its ``rotateAxis`` times its ``jointOrient``, and only where the two
        meet does its ``rotate`` turn: here where the axis of it nearest the hinge is that
        hinge, whatever rotate axis it had. It rests, prefers and is held as it was, and says
        that its rest is one (``MaEval.WHOLE``), so a bone made of it is the bone it was. Its own
        keys, with those a person's clips hold for it, are said of the axes it has now
        (``MaEval.turned_curves``); a joint a wire turns is left: its channels are its own axes'."""
        chain = self._bends.get(record_id)
        if not chain:
            return set()
        joints, ends, hold = chain
        values, turned = self.values, []
        for joint, after, before in [(joints[0], ends[1], ends[0])] if first else zip(joints[1:], ends[1:], ends):
            fed = [(plug, source[0]) for plug in ("rotateX", "rotateY", "rotateZ") for source in [values.source(joint, plug)] if source is not None]
            if MaEval.WHOLE in joint.added or any(values.keyed(joint, plug) is None for plug, _curve in fed):
                return set()
            order, had = int(values.number(joint, "rotateOrder")), self._axis(joint)
            orient = MaMatrix.mul(had, MaMatrix.rotation(values.three(joint, "jointOrient")))
            prefers = MaMatrix.product(had, MaMatrix.rotation(values.three(joint, "preferredAngle"), order), MaMatrix.inverse(had))
            out = MaMatrix.vector(after, self._started(joints[1] if first else joint))
            hinge = MaMatrix.cross(before, out)
            if MaMatrix.dot(hinge, hinge) <= (self.STRAIGHT**2) * MaMatrix.dot(before, before) * MaMatrix.dot(out, out):
                continue  # it stands straight, and says no hinge
            if first:  # the next joint's hinge, as this one carries it
                out, hinge = (MaMatrix.vector(way, self._started(joint)) for way in (before, hinge))
            frame = self._hinged(hinge, out, order, orient, prefers)
            axis = MaMatrix.mul(orient, MaMatrix.inverse(frame))
            if math.dist(axis, had) <= self.HINGE:
                continue  # it bends about one of its axes as it is
            turned.append((joint, order, frame, axis, prefers, had, dict(fed)))
        self._of(record_id)
        for joint, order, frame, axis, prefers, had, fed in turned:
            own = MaMatrix.product(had, MaMatrix.rotation([float(values.own(joint, f"rotate{a}") or 0.0) for a in "XYZ"], order), MaMatrix.inverse(had))
            wants, stands = ([math.degrees(v) for v in MaMatrix.euler(MaMatrix.product(MaMatrix.inverse(axis), turn, axis), order)] for turn in (prefers, own))
            held = [curve.id for curve in fed.values() if curve.id in hold]
            keys = values.turned_curves(joint, MaMatrix.mul(MaMatrix.inverse(axis), had)) if len(held) < len(fed) else []
            self.scene.touch(joint)
            said = tuple(f'\tsetAttr ".{plug}" ' for plug in ("jo", "pa", "r", "ra"))
            joint.text[:] = [line for line in joint.text if not line.startswith(said)]
            self.scene.give(joint, MaEval.WHOLE, True)
            for plug, turn in (("jo", frame), ("ra", axis)):
                self._three(joint, plug, map(math.degrees, MaMatrix.euler(turn)))
            self._three(joint, "pa", wants)
            self._three(joint, "r", stands)
            if held and not keys:  # its keys hold the turn it had: made again of the one it has
                self.scene.drop(*held)
                self._hold(joint, "")
            axes = "" if len(fed) == 3 or math.dist(had, MaMatrix.IDENTITY) > 1e-9 else "".join(sorted(plug[-1] for plug in fed))
            for plug, curve in zip(("rotateX", "rotateY", "rotateZ"), keys):
                self._rekey(joint, plug, fed.get(plug), curve, axes)
        values.forget(wires=True)
        return {joint.id for joint, *_said in turned}

    def _rekey(self, joint: MaNode, plug: str, keys: Optional[MaNode], curve: KeyCurve, axes: str = "") -> None:
        """Have *curve*, degrees on frames, be the whole of *keys*, which plays *plug* of *joint*:
        one made for it where nothing does. *axes*: those of its turn that are keyed, where that
        is not all (``MaEval.KEYED_AXES``)."""
        if keys is None:
            keys = self._make("animCurveTA", f"{joint.name}_{plug}")
            self.scene.wire(keys, "o", joint, plug)
        MaParts(self.scene).key(keys, curve.with_values_mapped(math.radians(1.0) / self.values.unit(joint, plug)))
        self.scene.forget(keys, MaEval.HOLDS)
        if axes:
            self.scene.give(keys, MaEval.KEYED_AXES, axes)

    def _reread(self, record_id: str, joints: Set[int]) -> None:
        """Build again each record that was built on one of the *joints* the record *record_id* has
        just restated, none most often: a constraint takes a joint's ``rotate`` and ``jointOrient``,
        and holds its ``rotateAxis``, which is another now, in its own offset (:meth:`_between`)."""
        readers = [
            record
            for record in (self._builds if joints else ())
            if record.id != record_id and any(node is not None and node.id in joints for node in map(self._node, record.source_ids())) and self._history.changed(record.id)
        ]
        if not readers:
            return
        with self.scope():
            self.values.go(self._built_at)
            for record in reversed(readers):
                self.remove(record.id)
            for record in readers:
                self._build_with(record)
            self.values.forget(wires=True)

    def commit(self, record_id: str) -> int:
        """The record holds: the keys it took the place of go (:meth:`settle`), and each joint
        beneath a whole solve states the turn that solve leaves it at, no longer its own, as a
        file Maya saves does."""
        if record_id in self._beneath:
            turns = [(joint, self.values.three(joint, "rotate")) for joint in self._beneath.pop(record_id)]
            for joint, turn in turns:
                self._three(joint, "r", map(math.degrees, turn))
        curves = self._history.freed(record_id)
        self._spent |= curves
        return len(curves)

    def remove(self, record_id: str) -> int:
        """Take back what was built for *record_id*, each node it changed as it would be without
        it (``MaHistory``), and what drives a weight of its own with it."""
        self._leads.pop(record_id, None)
        self._beneath.pop(record_id, None)
        self._leaning.pop(record_id, None)
        there, changed = len(self.scene.nodes), self._history.changed(record_id)
        stuck = self._history.take_back(record_id)
        self.values.still = {key: held for key, held in self.values.still.items() if key[0] not in changed}
        if stuck:
            self._stuck.setdefault(record_id, []).extend(stuck)
        for plug in [plug for plug, held in self._owned.items() if held[0] == record_id]:
            del self._owned[plug]  # its weights go with it, and what drives them
            feeder = self._feeders.get(plug)
            if feeder is not None and feeder.id in self._done:
                self._done.discard(feeder.id)
                self.remove(feeder.id)
        self._derived = {key: end for key, end in self._derived.items() if self.scene.nodes.get(end[0].id) is end[0]}
        self._curve_places = {key: end for key, end in self._curve_places.items() if key in self._derived}
        self.values.forget(wires=True)
        return max(there - len(self.scene.nodes), 0)

    def settle(self, result: Dict[str, Any]) -> int:
        """Drop the keys no channel plays any more; a node made while they held its name
        takes it (a driven key's curve is named as the keys it replaces were), and one that Maya
        has to call otherwise than its record is called says so (``MaText.GIVEN_NAME``), but for a name
        Maya counted (``motionPath1``, whatever its namespace), which nobody gave. What a
        record taken back left behind is said in *result*, by name."""
        idle = [uid for uid in self._spent if not any(self.scene.nodes[uid].outs.values())]
        self.scene.drop(*idle)
        self._spent = set()
        for uid, name in self._asked.items():
            node = self.scene.nodes.get(uid)
            parent = node and node.parents and self.scene.nodes[node.parents[0]]
            if node is not None and self.scene.free_name(name, node.type, parent or None) == name:
                self.scene.rename(node, name)
            elif node is not None and name in self._words and not re.fullmatch(rf"{node.type}\d+", MaText.own_name(name)):
                self.scene.give(node, MaText.GIVEN_NAME, name)
        self._asked = {}
        for record_id, stuck in self._stuck.items():
            result.setdefault("report", []).append(
                ReportEntry("failed", "not_undone", record_id, detail={"left": stuck}).to_dict()
            )
        result.setdefault("report", []).extend(ReportEntry("degraded", "hinge", record_id, detail=off).to_dict() for record_id, off in self._leaning.items())
        self._leaning = {}
        self._history.close()
        return len(idle)

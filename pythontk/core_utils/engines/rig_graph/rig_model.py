# !/usr/bin/python
# coding=utf-8
"""The RigGraph document — a DCC-agnostic statement of a rig's INTENT.

NO DCC IMPORTS. This is the bottom of the rig-transfer stack; mayatk extracts
into it and blendertk builds from it, and neither can import the other.

The shape every record shares:

    a TARGET receives a value computed by an OPERATOR from some SOURCES.

Targets come in three kinds -- a transform's channels, a single plug, a set of
points -- plus ``opaque`` (a driver that was
recognized but cannot be described) and ``idle`` (constraints switched off, which
drive nothing). Those five shapes are validated strictly
here, and what an ``op`` inside a shape reads, drives and says by its row
(:attr:`RigGraph.OPS`): the vocabulary grows by a row, never by a change of the
schema, the validator or the planner.

Identity is the payload's prim path, so a record joins to a carrier prim -- and
through it to a built object -- with no name matching, no namespace rewriting
and no collision-suffix tolerance. A node's parent is its path's parent, so
there is no second spelling of the hierarchy to keep consistent.

The four shapes are :class:`~pythontk.SchemaSpec` payloads, as a material's
graph is (``MaterialGraph``): the fields below ARE the saved document, and its
JSON Schema and reference come from them. Each keeps its own ``from_dict`` /
``to_dict``, which leave out what nobody stated; :meth:`RigGraph.problems`
holds what a document must mean, beyond its shape.
"""

from __future__ import annotations

import ast
import inspect
import math
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from pythontk.math_utils.key_curve import KeyCurve

from pythontk.core_utils.engines.rig_graph.rig_ops import MIXING, OPS, RigOp
from pythontk.core_utils.engines.rig_graph.rig_program import RigProgram
from pythontk.core_utils.schema_spec import SchemaSpec
from pythontk.iter_utils._iter_utils import IterUtils

_field = SchemaSpec.spec_field

#: Bumped only when a SHAPE or the envelope changes meaning. Operators are
#: additive and unversioned: one a build has no row for is baked there.
SCHEMA_VERSION = 1

#: The five record shapes, by the ops there are.
SHAPES = tuple(dict.fromkeys(key.partition("/")[0] for key in OPS))

#: What a restricted ``expr`` may call, each the function it computes: the grammar's
#: one statement of a word, which ``RigExpr.value`` runs and each host's builder
#: spells: arithmetic, comparison (``and``, ``or`` and ``not`` of what holds, 1 or 0) and
#: these, all that a host's driver runs with no script (measured). ``select(c, a, b)``
#: returns ``a`` or ``b`` -- a FUNCTION, not control flow -- and is what lets a
#: condition node translate. ``remap(x, low, high, a, b)`` holds at its ends, as a
#: host's range node does (a ``remapValue``, a ``setRange``), and a range of no
#: width is ``a``. ``keyed(c, x)`` is what the key curve *c*, a source that is one
#: (``{"keys": ...}``), gives at *x*: a driven key, or over the clock a key like any other.
#: Its signs are arithmetic's, with ``%`` the remainder of the
#: dividend's sign (C's ``fmod``, MEL's ``%``; never Python's, the divisor's) and
#: ``//`` the floor of the quotient; ``round`` takes a half away from nothing, as a host
#: does a number it holds whole. Logic with statements (a loop, a local, a
#: vector) is no expression: it is a ``program`` record (:class:`RigProgram`), on a
#: node of its own.
EXPR_MEANS: Dict[str, Callable[..., float]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "clamp": lambda x, low, high: min(max(x, low), high),
    "floor": lambda x: float(math.floor(x)),
    "ceil": lambda x: float(math.ceil(x)),
    "trunc": lambda x: float(math.trunc(x)),
    "round": lambda x: math.copysign(math.floor(abs(x)) + (abs(x) % 1.0 >= 0.5), x),  # a hair under a half is under it, as adding one would lose
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "smoothstep": lambda low, high, x: (lambda t: t * t * (3.0 - 2.0 * t))(min(max((x - low) / (high - low), 0.0), 1.0)),
    "lerp": lambda a, b, t: a + (b - a) * t,
    "remap": lambda x, low, high, a, b: a + (b - a) * min(max((x - low) / (high - low), 0.0), 1.0) if high != low else a,
    "select": lambda test, a, b: a if test else b,
    "keyed": lambda curve, x: curve.evaluate(x),
}

#: The names a restricted ``expr`` may call (:data:`EXPR_MEANS`).
EXPR_FUNCTIONS = frozenset(EXPR_MEANS)

#: How many values each takes, ``(at least, at most)``: as many as what it computes does, but
#: for the words Python itself takes otherwise.
EXPR_TAKES: Dict[str, Tuple[int, Optional[int]]] = {
    **{word: (count, count) for word, means in EXPR_MEANS.items() if word not in ("min", "max", "log") for count in [len(inspect.signature(means).parameters)]},
    "min": (2, None),
    "max": (2, None),
    "log": (1, 1),
}

# AST node types a restricted expression may contain. Anything else -- attribute
# access, subscripting, comprehensions, lambdas, walrus -- is refused, so no
# escape into the object graph exists to begin with.
_EXPR_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


class RigRefusal(LookupError):
    """What a reader or a builder raises of a record it has no way to say: foreseen, told in its
    own words, and what the record moves is keyed. Any other exception is a fault
    (``ptk.Containment``)."""


@dataclass
class RigNode(SchemaSpec):
    """A node a record references. Not the whole scene -- only what is named,
    plus the ancestors those paths imply."""

    TYPED = True
    #: The kind of a node that holds what a rig sets on a material, and stands nowhere:
    #: each map's gain is its plug ``<channel>.gain`` (:attr:`GAIN`), where the map lies
    #: ``<channel>.uv.scale.x`` (or ``y``), ``<channel>.uv.offset.x`` (or ``y``) and
    #: ``<channel>.uv.rotation`` (:attr:`PLACED`; one placement of several maps by the
    #: first), what its image is scaled and offset by ``<channel>.tint.scale`` and
    #: ``<channel>.tint.bias`` (:attr:`TINT`; a color's three ``x``, ``y`` and ``z`` after
    #: it), the number of the image of a sequence it shows ``<channel>.image`` (:attr:`IMAGE`;
    #: one image of several maps by the first; one that plays, the number it starts from), and
    #: each number its shader holds of its own ``<value>.value`` (:attr:`VALUE`; a
    #: color's three ``<value>.value.x``, ``y`` and ``z``), by the names a material reading
    #: gives them and in its units.
    MATERIAL = "material"
    GAIN = "gain"
    PLACED = "uv"
    TINT = "tint"
    IMAGE = "image"
    VALUE = "value"
    #: What a transform draws, its shape in some hosts and its data in others, holds attributes
    #: of its own: each is the transform's plug ``drawn.<attribute>``, by the name it has there.
    DRAWN = "drawn"
    #: A light's or a camera's own number is the plug ``stated.<word>`` of the transform that
    #: draws it, by the word USD states it by and in its unit: a light's as its statement does
    #: (``stated.intensity``, ``stated.shaping:cone:angle``; ``LightStatement``), a camera's as
    #: ``UsdGeomCamera`` does (``stated.focalLength``), its lengths in meters but an aperture's
    #: and a focal length's, which are in millimeters.
    STATED = "stated"
    #: What holds a transform's own channel within limits is the transform's: each end of it the
    #: plug ``limit.<channel>.least`` or ``.most`` (:attr:`ENDS`), in the channel's unit, and what
    #: puts that end in force ``.on`` after it (``limit.translate.x.most.on``). One that stands
    #: still is the node's, and no graph says it (``RigGraph.limit_of``).
    LIMIT = "limit"
    ENDS = ("least", "most")
    #: The kind of a node that holds logic (a ``program`` record's), its outputs its plugs ``O[k]``.
    PROGRAM = "program"
    #: The kinds that stand nowhere: no place in the scene's tree, no transform to pose or sample.
    NOWHERE = frozenset((PROGRAM, MATERIAL))

    id: str = _field(
        help="Its prim path in the payload (``/rig/ctrls/ctrl_L``): its identity, and its parent's by the path's parent.",
        required=True,
        example="/rig/ctrls/ctrl_L",
        default="",
    )
    path: str = _field(help="Its path in the host it was read from; of one no node there holds (``#name``), what it is called.", default="")
    kind: str = _field(
        help=(
            "What it is: transform, joint, mesh, curve, ...; ``program`` holds logic and stands nowhere, its outputs its plugs ``O[k]``; "
            "``material`` is a material by its name (``path``), and stands nowhere: a map's gain is its plug ``<channel>.gain``, "
            "where it lies ``<channel>.uv.offset.x`` and its like, its image's tint ``<channel>.tint.scale.x`` and its like, "
            "a number of its shader's own ``<value>.value``. "
            "An attribute of what a transform draws (its shape's) is the transform's plug ``drawn.<attribute>``, and "
            "a light's or a camera's own number ``stated.<USD's word>``; what a transform's own channel is held within "
            "``limit.<channel>.least`` and ``.most``, each end's switch ``.on`` after it."
        ),
        example="transform",
        default="transform",
    )
    rest: Dict[str, Any] = _field(help="Where it rests, by channel.", default_factory=dict)
    shape: Dict[str, Any] = _field(help="What a curve or a mesh the rig reads is made of (a curve's cvs and knots).")
    attrs: Dict[str, Any] = _field(help="The custom attributes a record reads or writes, with their values; of a number of a constraint's own that more than it reads, the keys it plays too ('keys', as a value's); of a slot of a vector a host keeps whole, the vector ('of') and its place in it ('at').", default_factory=dict)
    locks: Dict[str, Any] = _field(help="Its locked channels.", default_factory=dict)
    labels: Dict[str, Any] = _field(help="A joint's side and type labels.", default_factory=dict)
    tags: List[str] = _field(help="What it is to the rig (a control, a driver joint).", default_factory=list)

    @property
    def parent(self) -> Optional[str]:
        """The parent node id, derived from this one's path."""
        return RigGraph.parent_of(self.id)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RigNode":
        """Build from plain values."""
        return cls(
            id=str(data.get("id", "")),
            path=str(data.get("path", "")),
            kind=str(data.get("kind", "transform")),
            rest=dict(data.get("rest") or {}),
            shape=data.get("shape"),
            attrs=dict(data.get("attrs") or {}),
            locks=dict(data.get("locks") or {}),
            labels=dict(data.get("labels") or {}),
            tags=list(data.get("tags") or []),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Plain-value form, omitting empty optional sections."""
        out: Dict[str, Any] = {"id": self.id, "kind": self.kind}
        for key in ("path", "rest", "attrs", "locks", "labels", "tags"):
            value = getattr(self, key)
            if value:
                out[key] = value
        if self.shape:
            out["shape"] = self.shape
        return out


@dataclass
class RigRecord(SchemaSpec):
    """One relationship: a target receives a value computed by an op from sources."""

    TYPED = True

    #: The ops that solve: what each turns is a chain, not one node.
    _SOLVES: ClassVar[Tuple[str, ...]] = ("ik", "spline_ik")

    id: str = _field(help="Its name in the graph; unique in it.", required=True, example="aim1", default="")
    shape: str = _field(
        help="Which of the five shapes it is: transform, channel, points, opaque or idle.",
        required=True,
        example="transform",
        default="",
    )
    op: str = _field(
        help="The operator, by its row (aim, blend, expr, ...).",
        required=True,
        example="aim",
        default="",
    )
    target: Any = _field(
        help=(
            "What it drives: a plug (``/n.translate.x``) for a channel, else ``{id}`` or "
            "``{chain}`` with optional ``channels``, or the ``ids`` an opaque record freezes (one "
            "number of a node, its plug); "
            "of an idle one, the ``{id}`` it is kept on and does not drive."
        ),
        example={"id": "/rig/arm"},
    )
    sources: List[Dict[str, Any]] = _field(
        help="What it reads, each with its role: a node ``id`` (and ``to`` / ``space`` for a measure), or a ``plug``.",
        default_factory=list,
    )
    params: Dict[str, Any] = _field(help="The operator's parameters; a value may be a ``{plug}``.", default_factory=dict)
    name: str = _field(
        help=(
            "What its source calls the node it is (a constraint, an IK handle, a skin), so the "
            "target names what it builds so; empty where the source's name is its own default."
        ),
        example="arm_IK",
        default="",
    )
    #: Source-app nodes this record was read FROM, by name. Not used to
    #: resolve anything -- it exists so :meth:`RigGraph.coverage` can prove the
    #: extractor accounted for every driver it saw.
    provenance: List[str] = _field(
        help="The source host's nodes it was read from, ``type:name``: how the graph proves it read every driver.",
        default_factory=list,
    )

    @property
    def key(self) -> str:
        """``"<shape>/<op>"`` -- how a capability manifest names this record."""
        return f"{self.shape}/{self.op}"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RigRecord":
        """Build from plain values."""
        return cls(
            id=str(data.get("id", "")),
            shape=str(data.get("shape", "")),
            op=str(data.get("op", "")),
            target=data.get("target"),
            sources=[dict(s) for s in (data.get("sources") or [])],
            params=dict(data.get("params") or {}),
            name=str(data.get("name") or ""),
            provenance=list(data.get("provenance") or []),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Plain-value form."""
        out: Dict[str, Any] = {"id": self.id, "shape": self.shape, "op": self.op}
        if self.target is not None:
            out["target"] = self.target
        if self.sources:
            out["sources"] = self.sources
        if self.params:
            out["params"] = self.params
        if self.name:
            out["name"] = self.name
        if self.provenance:
            out["provenance"] = self.provenance
        return out

    @property
    def label(self) -> str:
        """What a person knows it by: what it is, an ``opaque`` one the node it was read from
        and why it is one, and what it drives, each by the end of its path.

        Example:
            >>> RigRecord.from_dict({"id": "rec_001", "shape": "transform", "op": "aim", "target": {"id": "/rig/eye"}}).label
            'aim on eye'
        """
        return self.called(lambda node_id: node_id.rsplit("/", 1)[-1])

    def called(self, leaf: Callable[[str], str]) -> str:
        """:attr:`label`, each node by the name *leaf* tells of its id (:meth:`RigGraph.leaf`)."""
        origin, why = (self.params or {}).get("origin") or {}, (self.params or {}).get("why")
        what = f"{origin['node_type']} {origin.get('node', '')}".strip() if origin.get("node_type") else self.name or self.op
        what += f" ({why})" if why else ""
        on = [leaf(node_id) for node_id in self._at()]
        return f"{what} on {', '.join(on[:3])}{f' and {len(on) - 3} more' if len(on) > 3 else ''}" if on else what

    def target_ids(self) -> List[str]:
        """Node ids this record DRIVES, whatever its shape: none of an ``idle`` one.

        Returns:
            list: node ids, in the order the record names them.
        """
        return [] if self.shape == "idle" else self._at()

    def driven_parts(self) -> List[str]:
        """What of its nodes it drives (:meth:`RigGraph.part_of`), so what joins it to the
        records that read or drive the same: a node it moves, or the one number it sets.

        Example:
            >>> fk = {"id": "r", "shape": "channel", "op": "linear", "target": "/ctrl.fk"}
            >>> RigRecord.from_dict(fk).driven_parts(), RigRecord.from_dict(fk).baked_ids()
            (['/ctrl.fk'], [])
        """
        if isinstance(self.target, str) and self.shape != "idle":
            return [RigGraph.part_of(*RigGraph.split_plug(self.target))]
        return self.target_ids()

    def sets_limit(self) -> bool:
        """Whether what it drives is a limit of a node (:meth:`RigGraph.limit_of`), and no more."""
        return any(RigGraph.limit_of(RigGraph.split_plug(part)[1]) for part in self.driven_parts())

    def read_parts(self) -> List[str]:
        """What of its nodes it reads (:meth:`RigGraph.part_of`): none of an ``idle`` one."""
        return [] if self.shape == "idle" else list(dict.fromkeys(RigGraph.part_of(*named) for named in self._named()))

    def baked_ids(self) -> List[str]:
        """The nodes that play their own keys where this record is not built: all it drives,
        but one it only sets a number of, and what its solve stands (:meth:`stood_ids`)."""
        parts = self.driven_parts()
        return [*(node_id for node_id in self.target_ids() if node_id in parts), *self.stood_ids()]

    def stood_ids(self) -> List[str]:
        """The handle of a ``spline_ik``: read by nothing of the solve, which stands it at the end of
        its chain, whatever else sets it.

        Example:
            >>> laid = {"id": "r", "shape": "transform", "op": "spline_ik", "target": {"chain": ["/a", "/a/b"]}, "sources": [{"id": "/crv", "role": "curve"}, {"id": "/ikh", "role": "handle"}]}
            >>> RigRecord.from_dict(laid).stood_ids()
            ['/ikh']
        """
        return [str(source["id"]) for source in self.sources if source.get("role") == "handle"] if self.key == "transform/spline_ik" else []

    def named_ids(self) -> List[str]:
        """Every node id this record names, what it drives first: of an ``idle`` one, which
        drives and reads none, whose it is and what it would read."""
        return list(dict.fromkeys([*self._at(), *(node_id for node_id, _channel in self._named())]))

    def _at(self) -> List[str]:
        """The node ids its target names."""
        target = self.target
        if target is None:
            return []
        if isinstance(target, str):  # a plug
            return [RigGraph.split_plug(target)[0]]
        if isinstance(target, dict):
            if "chain" in target:  # a solver writing a whole chain
                return [str(i) for i in target.get("chain") or []]
            if "ids" in target:  # `opaque`
                return [str(i) for i in target.get("ids") or []]
            if "id" in target:
                return [str(target["id"])]
        return []

    def source_ids(self) -> List[str]:
        """Node ids this record READS, from both source entries and plug values: none of an
        ``idle`` one, which works nothing out.

        Returns:
            list: node ids, de-duplicated, order preserved.
        """
        return [] if self.shape == "idle" else list(dict.fromkeys(node_id for node_id, _channel in self._named()))

    def _named(self) -> Iterator[Tuple[str, str]]:
        """``(node id, channel)`` of what this record reads, in its order: a plug's
        channel, none (``""``) where it names the node itself."""
        for source in self.sources:
            # A measure source names more than one node: a distance's far end
            # (`to`), the node an arc length is measured in (`space`).
            for key in ("id", "to", "space"):
                if isinstance(source.get(key), str):
                    yield source[key], ""
            if isinstance(source.get("plug"), str):
                yield RigGraph.split_plug(source["plug"])
        for _, plug in self.plug_paths():
            yield RigGraph.split_plug(plug)

    def writes(self) -> Set[str]:
        """The channels this record writes on each node it drives: a plug's
        attribute (``scale`` of ``/n.scale.y``), the target's ``channels``, or
        :attr:`RigGraph.ALL` (the whole node) when it names none."""
        target = self.target
        if isinstance(target, str):
            return {RigGraph.split_plug(target)[1].split(".")[0]}
        if isinstance(target, dict) and target.get("channels"):
            return {str(channel) for channel in target["channels"]}
        return {RigGraph.ALL}

    #: What a record writes that moves its node, and does not only turn or size it.
    MOVING: ClassVar[Tuple[str, ...]] = ("translate", "offset_parent", "world")

    def moved_ids(self) -> List[str]:
        """The nodes this record moves: all it drives where what it writes does
        (:meth:`writes`), of a chain laid along a curve the first joint, which its solver stands
        where that starts (``root_on_curve``, not ``carried``); none of one it only turns or sizes (:attr:`stays`).

        Example:
            >>> along = {"id": "r", "shape": "transform", "op": "spline_ik", "target": {"chain": ["/a", "/a/b"], "channels": ["rotate"]}}
            >>> RigRecord.from_dict(along).moved_ids(), RigRecord.from_dict({**along, "op": "ik"}).moved_ids()
            (['/a'], [])
        """
        if self.stays:
            return []
        if not self.writes().isdisjoint((*self.MOVING, RigGraph.ALL)):
            return self.target_ids()
        along = self.op == "spline_ik" and self.params.get("root_on_curve", True) and not self.params.get("carried")
        return self.target_ids()[:1] if along else []

    @property
    def stays(self) -> bool:
        """Whether it leaves its node where that one's own channels stand it, though it sets its
        offset parent matrix: another app's constraints, each of which turns or sizes it alone
        (``stays``, its own app's word)."""
        held = (self.params or {}).get("constraints") or ()
        return self.op == "stack" and bool(held) and all(one.get("stays") for one in held)

    def reads(self) -> Dict[str, Set[str]]:
        """``{node id: channels}`` this record reads of each node it reads: a
        parameter's plug its attribute; a world POSITION (an aim's target, the object an
        aim's up turns toward, a distance's two ends, what a point constraint copies, what
        another app's constraint reads of where its target stands) its
        ``translate``, which the node's own rotation and scale do not move; anything else
        :attr:`RigGraph.ALL`, the whole node."""
        found: Dict[str, Set[str]] = {}
        up_kind = ((self.params or {}).get("up_ref") or {}).get("kind")
        # One mixed any other way carries the place in its target's frame, and reads it whole.
        points = self.op == "blend" and (self.params or {}).get("compose") != "matrix" and self.writes() == {"translate"}
        for source in self.sources:
            if isinstance(source.get("plug"), str):
                # Left out: a channel is told by its family here, so a joint
                # whose Y scale reads its own X (a hose keeping its volume)
                # would look like a loop. A true one fails its measurement.
                continue
            if source.get("own") and source.get("id") in self.target_ids():
                continue  # where its own channels stand it, which no record moves
            role = source.get("role")
            spot = self.op == "stack" and source.get("measure") == "place" and str(source.get("part")).startswith("t")
            position = points or spot or source.get("measure") == "distance" or (
                self.op == "aim"
                and (role == "target" or (role == "up" and up_kind == "object"))
            ) or role == "near"
            for key in ("id", "to", "space"):
                if isinstance(source.get(key), str):
                    channel = "translate" if position and key != "space" else RigGraph.ALL
                    found.setdefault(source[key], set()).add(channel)
        for _, plug in self.plug_paths():
            node_id, attr = RigGraph.split_plug(plug)
            found.setdefault(node_id, set()).add(attr.split(".")[0])
        return found

    #: The source roles that read a node's shape (its geometry), never its transform:
    #: a path a spline or a rider follows, a mesh a node is laid on, either an aim goes by.
    SHAPE_ROLES: ClassVar[Tuple[str, ...]] = ("curve", "surface")
    #: The measures that read a node's shape: how long its curve runs.
    SHAPE_MEASURES: ClassVar[Tuple[str, ...]] = ("arc_length",)

    def shape_ids(self) -> List[str]:
        """The node ids it reads for their shape (:attr:`SHAPE_ROLES`, :attr:`SHAPE_MEASURES`):
        geometry an app keeps as an object, never a transform a rig moves."""
        shaped = (s for s in self.sources if s.get("role") in self.SHAPE_ROLES or s.get("measure") in self.SHAPE_MEASURES)
        return list(dict.fromkeys(str(s["id"]) for s in shaped if s.get("id")))

    def node_ids(self) -> List[str]:
        """Every node id this record touches -- targets first, then sources --
        de-duplicated."""
        seen: Dict[str, None] = {}
        for node_id in self.target_ids() + self.source_ids():
            seen.setdefault(node_id, None)
        return list(seen)

    @property
    def carried(self) -> bool:
        """Whether what it states travels in the file with what it drives, and is only looked for
        there: a mesh's skin, a surface's, and a lattice's. No bake stands in for it, so it is no link of a rig
        that one breaks."""
        return self.key == "points/skin" and self.params.get("geometry", "mesh") != "curve"

    def set_axes(self) -> List[str]:
        """Each axis of its node's channels a ``transform`` record sets, none it skips: one
        record's alone (:meth:`RigGraph.shared_axes`). None of a solve's, whose joints others may
        turn too, nor of a ``surface``, which lays what the others place.

        Example:
            >>> target = {"id": "/a", "channels": ["translate"]}
            >>> RigRecord.from_dict({"shape": "transform", "op": "blend", "target": target, "params": {"skip": {"translate": ["x"]}}}).set_axes()
            ['translate.y', 'translate.z']
        """
        if self.shape != "transform" or self.op == "surface" or not isinstance(self.target, dict) or "id" not in self.target:
            return []
        skipped = self.params.get("skip") or {}
        channels = [str(channel) for channel in self.target.get("channels") or ()]
        return [f"{channel}.{axis}" for channel in channels for axis in "xyz" if axis not in (skipped.get(channel) or ())]

    def turned_ids(self) -> List[str]:
        """The nodes whose turn this record gives, of those it drives (:meth:`target_ids`). A
        solve turns each joint of its chain but the last, where the chain ends at that joint and
        at no ``tip`` beyond it: that one's turn is its own, keyed or another record's. A chain
        told by how it bends (``bend``: a solve that limits or stretches) names the joints
        it turns alone.

        Example:
            >>> arm = {"id": "r", "shape": "transform", "op": "ik", "target": {"chain": ["/a", "/a/b", "/a/b/c"], "channels": ["rotate"]}}
            >>> RigRecord.from_dict(arm).turned_ids()
            ['/a', '/a/b']
            >>> RigRecord.from_dict({**arm, "params": {"bend": {}}}).turned_ids()
            ['/a', '/a/b', '/a/b/c']
        """
        if self.shape != "transform" or "rotate" not in (self.target.get("channels") or ()):
            return []
        chain = self.target_ids()
        ends = self.op in self._SOLVES and not {"tip", "bend"} & set(self.params or {})
        return chain[:-1] if ends else chain

    #: The IK solvers no pole holds the plane of: a single chain handle, an IK with no
    #: pole target. Each app's own solver bends such a chain, but where the turn of what it
    #: reaches for is said to hold it (``pole_ref``: ``goal``).
    FREE_SOLVERS: ClassVar[Tuple[str, ...]] = ("single_chain",)

    def free_ids(self) -> Dict[str, bool]:
        """``{node id: whether it still stands where the source stood}`` for the nodes
        this record leaves to the app's own solver: the chain of an IK no pole holds
        (:attr:`FREE_SOLVERS`). One host steps such a chain to its goal from its own pose
        and another holds a plane, so two agree only on where the chain ends: its last
        node, where the chain ends at that node and at no ``tip`` beyond it (or the goal turns
        that node too, ``turns_end``), and takes the whole of the solve (``blend``: a part of it
        ends by how each joint is bent).

        So with a share two apps mix two ways (:meth:`mixed_apart`). Empty for every other
        record."""
        params = self.params or {}
        if self.mixed_apart():
            return {node_id: False for node_id in self.target_ids()}
        if self.op != "ik" or params.get("solver") not in self.FREE_SOLVERS:
            return {}
        if params.get("pole_ref") or any(source.get("role") == "pole" for source in self.sources):
            return {}
        chain = self.target_ids()
        ends = ("tip" not in params or bool(params.get("turns_end"))) and params.get("blend", 1.0) == 1.0
        return {node_id: ends and node_id == chain[-1] for node_id in chain}

    def mixed_apart(self) -> bool:
        """Whether two apps mix a share of this record two ways, alike at none and at all of it
        alone: an IK whose goal is what is mixed (``blend_by``: ``goal``), where another mixes
        each joint's turn."""
        return self.op in self._SOLVES and (self.params or {}).get("blend_by") == "goal"

    def mixes_at(self, frame: float) -> bool:
        """Whether a part of what mixes (:meth:`mixed_apart`) is taken at *frame*, neither none nor
        all of it, as far as the record says: of a share that is another plug's it says nothing."""
        from pythontk.math_utils.key_curve import KeyCurve

        blend = (self.params or {}).get("blend", 1.0)
        if RigGraph.is_keyed(blend):
            blend = KeyCurve.from_dict(blend["keys"]).evaluate(frame)
        return isinstance(blend, dict) or 1e-6 < blend < 1.0 - 1e-6

    def framed_ids(self) -> List[str]:
        """The nodes whose axes this record is built on: those it places
        (:meth:`placed_ids`), or sets a bound of, those it tells a place in the frame of
        (:meth:`hung_ids`) and those it reads, but one it reads only a number of
        that is told on no axes (:meth:`RigGraph.framed`), and the handle a spline's solve holds at its chain's end,
        which stands by that alone."""
        ends = self.stood_ids()
        led = [RigGraph.split_plug(self.target)] if isinstance(self.target, str) else []
        read = [node_id for node_id, channel in (*led, *self._named()) if node_id not in ends and (not channel or RigGraph.framed(channel))]
        return list(dict.fromkeys(self.placed_ids() + self.hung_ids() + read))

    def hung_ids(self) -> List[str]:
        """What each node this record drives hangs under, where the record tells a place in
        that frame: where a constraint or a rivet leaves its node (``rest``, ``blend_adds``), or how
        far apart along those axes it holds it (the ``offset`` of a place alone, or of a rivet);
        what the first joint of an ``ik`` does, as where its solve starts is told there; what a node whose own or offset
        parent matrix is driven does, as that matrix is of its frame; and what one does that a
        mesh, or a path, gives its ``own`` channels. Named nowhere else in it."""
        told = self.key in ("transform/rivet", "transform/path") and any(self.params.get(word) for word in ("own", "rest", "offset"))
        if self.key == "transform/ik" or told or self.key == "transform/matrix" and "world" not in (self.target.get("channels") or ()):
            above = RigGraph.parent_of(self.target_ids()[0])
            return [above] if above else []
        if self.key not in ("transform/blend", "transform/aim"):
            return []
        apart = self.params.get("compose") != "matrix" and "translate" in (self.target.get("channels") or ()) and any(source.get("offset") for source in self.sources)
        above = map(RigGraph.parent_of, self.target_ids() if apart or self.params.get("rest") or self.params.get("blend_adds") else ())
        return [node_id for node_id in above if node_id]

    def seen_ids(self) -> List[str]:
        """What each node of a ``blend`` that turns or sizes hangs under, those it reads too: a turn
        is seen from the one as from the other (``MaEval.target_turn``), and a size is told by that
        of both along their own axes, so a build may ask how each stands; and what the node of an
        ``aim`` does, which is told in there where that is sized unevenly, and with no up is turned
        from none there; and what the chain of an ``ik`` or a ``spline_ik`` hangs in, whose first
        joint a solve turns from none there too. Named nowhere else in it."""
        if self.op in self._SOLVES:
            above = RigGraph.parent_of((self.target.get("chain") or [None])[0])
            return [above] if above else []
        aims = self.key == "transform/aim"
        if not aims and (self.key != "transform/blend" or {"rotate", "scale"}.isdisjoint(self.target.get("channels") or ())):
            return []
        return list(dict.fromkeys(above for above in map(RigGraph.parent_of, self.target_ids() if aims else self.node_ids()) if above))

    def placed_ids(self) -> List[str]:
        """The nodes this record gives a place, a turn or a size: all it drives
        (:meth:`target_ids`), but the one whose points it moves, which follow their
        binding wherever their own node stands, and one it sets a number of that is told
        on no axes (its visibility, an attribute of its own or of what it draws). What
        a check of where nodes stand can say of a record is about these."""
        if self.shape == "points" or isinstance(self.target, str) and not RigGraph.on_axes(RigGraph.split_plug(self.target)[1]):
            return []
        return self.target_ids()

    def plug_paths(self) -> List[Tuple[str, str]]:
        """Every ``{"plug": ...}`` in this record, as ``(dotted path, plug)``.

        The dotted path is what a capability's ``plugs`` list names -- so
        ``sources.weight`` covers that key on ANY source, and nested params
        read ``params.twist.start``. It is the planner's rule-7 input.

        Returns:
            list: ``(path, plug)`` pairs, sources first.
        """
        return [(path, value["plug"]) for path, value in self._moving() if RigGraph.is_plug(value)]

    def _moving(self) -> Iterator[Tuple[str, Dict[str, Any]]]:
        """``(dotted path, value)`` of every value of this record that a plug sets or that is
        keyed in time, however deep, sources first."""

        def walk(value: Any, path: str) -> Iterator[Tuple[str, Dict[str, Any]]]:
            if RigGraph.is_plug(value) or RigGraph.is_keyed(value):
                yield path, value
            elif isinstance(value, dict):
                for key, sub in value.items():
                    yield from walk(sub, f"{path}.{key}")
            elif isinstance(value, (list, tuple)):
                for sub in value:
                    yield from walk(sub, path)  # a list shares its parent's path

        for source in self.sources:
            for key, value in source.items():
                if key not in ("plug", "keys"):  # what the source is, not a parameter
                    yield from walk(value, f"sources.{key}")
        yield from walk(self.params, "params")

    def keyed_paths(self) -> List[str]:
        """The dotted path of every value of this record keyed in time (``{"keys": ...}``,
        :meth:`RigGraph.is_keyed`), as :meth:`plug_paths` names one: what holds it moves, so a
        builder honors it where it honors a plug."""
        return [path for path, value in self._moving() if RigGraph.is_keyed(value)]

    def keyed_times(self) -> List[float]:
        """Every time a value of this record is keyed at (:meth:`keyed_paths`), in order:
        where a check has to look, for a strength alike at both ends of a scene says
        nothing there of what it does between."""
        from pythontk.math_utils.key_curve import KeyCurve

        held = [value for _path, value in self._moving() if RigGraph.is_keyed(value)]
        return sorted({time for value in held for time in KeyCurve.from_dict(value["keys"]).times()})


@dataclass
class RigCoverage(SchemaSpec):
    """Whether every driver node the extractor saw is accounted for
    (:meth:`RigGraph.coverage`)."""

    TYPED = True

    seen: int = _field(help="The driver nodes it saw; 0 where it took no census.", required=True)
    accounted: int = _field(help="Those a record was read from.", required=True)
    unaccounted: int = _field(help="Those none was.", required=True)
    by_type: Dict[str, int] = _field(help="The unaccounted, by node type.", required=True)
    uncensused: Dict[str, int] = _field(
        help="Nodes a record was read from whose type the census never named, by type.", required=True
    )


@dataclass
class RigGraph(SchemaSpec):
    """One scene's rig intent: what exists, and what drives what."""

    TYPED = True

    version: int = _field(help="The schema version it speaks: 1.", example=SCHEMA_VERSION, default=SCHEMA_VERSION)
    source: Dict[str, Any] = _field(
        help="Where it was read: the host, and its ``census`` of driver nodes by type.", default_factory=dict
    )
    nodes: List[RigNode] = _field(help="Each node a record names.", nested=[RigNode], default_factory=list)
    records: List[RigRecord] = _field(help="What drives what.", nested=[RigRecord], default_factory=list)

    #: What each op says, reads and may drive, by its record's ``"<shape>/<op>"``
    #: (:attr:`RigRecord.key`): the one statement of it, which a host adds only its own
    #: exceptions to (``RigCapability.refuses``).
    OPS: ClassVar[Dict[str, RigOp]] = OPS
    #: A record's read or write of a whole node (:meth:`RigRecord.reads`,
    #: :meth:`RigRecord.writes`), not of one channel.
    ALL: ClassVar[str] = "*"
    #: The channels a node stands by in what it hangs under, its own matrix taken apart: what a
    #: ``transform/matrix`` that gives it whole names as its ``channels``.
    OWN: ClassVar[Tuple[str, ...]] = ("translate", "rotate", "scale", "shear")
    #: Those that move a node whole, none of them told on its axes: what its own count from, and
    #: its place in the world.
    STANDS: ClassVar[Tuple[str, ...]] = ("offset_parent", "world")
    #: The parts of a ``place`` measure: a translate, an angle of the turn in an ``order``, a
    #: size, a quaternion's number, a shear, the angle ``about`` one axis: the turn's twist
    #: there, whatever else it does (``2 * atan2(q's axis, w)``, to a half turn either way),
    #: and a number of its matrix: ``mxy`` is how far its own x axis, as sized, goes along y.
    #: One that leans or is mirrored is taken apart one way (``RigExpr.SPLIT``): its x axis keeps
    #: its way, its y axis its side of it, and a mirror is its z size's sign.
    PLACE_PARTS: ClassVar[Tuple[str, ...]] = tuple(
        kind + axis
        for kind, axes in (("t", "xyz"), ("r", "xyz"), ("s", "xyz"), ("q", "xyzw"), ("h", "xyz"), ("a", "xyz"), *((f"m{own}", "xyz") for own in "xyz"))
        for axis in axes
    )
    #: How a ``place`` tells an ``r`` or a ``q``, each of which spells one turn many ways: as
    #: ``RigExpr.TURN_PICKED`` picks where its ``pick`` is unsaid (a ``q`` as those angles make
    #: it, in xyz), else by the rule its ``pick`` names (``RigProgram.PICKS``).
    WRAPPED: ClassVar[str] = "wrapped"
    NEAR: ClassVar[str] = "near"
    #: A source that is the frame its source app stands at, in that app's frames (seconds: over
    #: ``source.fps``). It is no node's: nothing that reads it depends on another for it.
    CLOCK: ClassVar[Mapping[str, str]] = MappingProxyType({"measure": "clock"})
    #: The channels :attr:`ALL` always covers.
    TRANSFORM: ClassVar[Tuple[str, ...]] = ("translate", "rotate", "scale")
    #: How a transform takes a constraint in part, over what it holds of its own (a ``blend``
    #: or an ``aim``): ``blend``, how much of it (a number, a plug, or keys); ``blend_interp``,
    #: how the two turns mix (``quaternion``, a slerp, where none is said; ``euler``, angle by
    #: angle); ``blend_whole``, the axes the constraint sets whole all the same; ``blend_axes``, how
    #: much of an axis is taken where that is another share than ``blend`` (:meth:`taken`); ``rest``, where
    #: the constraint leaves its node once its weights all reach nothing, an ``offset`` from the
    #: frame the node hangs in (its own channels, which hold that of any other, are mixed here);
    #: ``blend_adds``, all its node holds of its own is added to the part it takes of a
    #: ``blend``, channel by channel, and gives way to none of it (an offset animated over it):
    #: where the node stands with nothing of either, as ``rest`` says it. Of a size, which it
    #: multiplies, that says nothing: ``{}``. A ``channel`` its node adds its own to says those
    #: two, ``blend_adds`` one number: what the channel holds with nothing of either.
    MIXING: ClassVar[Tuple[str, ...]] = tuple(dict.fromkeys(path.partition(".")[0] for path in MIXING))
    #: What a ``transform/rivet`` rides its mesh as (``params.kind``): a ``follicle`` has its Z
    #: off the mesh and its X back along the map's U, on the first face that holds its place
    #: of the map, and off the map stands where the mesh does, turned by nothing; a
    #: ``constraint`` its Y off it and its X along U, on the last. One on several meshes is at the
    #: mean, by weight, of its places, of its ways off them and of its ways along U, each a unit
    #: of the world, that last made square to the other; those from the first whose place is off
    #: its map on count for none, and with none left it stands at its ``rest``, by no ``offset``.
    RIVETS: ClassVar[Tuple[str, ...]] = OPS["transform/rivet"].ways("kind")
    #: What stands a ``transform/path``'s node on its curve (``params.kind``). A ``path`` runs along
    #: it, turned as told, and holds at its ends. A ``point`` is the curve's own at a number of its
    #: spans, and none past its ends: its x axis is the curve's way there, its y axis its normal,
    #: which reaches to the middle of its bend (none where it runs straight). The ``nearest`` is
    #: where the curve comes nearest its source ``near``, unturned; how far along that is, by the
    #: curve's spans, is a ``parameter`` measure.
    PLACED: ClassVar[Tuple[str, ...]] = OPS["transform/path"].ways("kind")
    #: What a ``transform/rivet`` says of each mesh it is on, and what one that says nothing is:
    #: which way its faces of four are parted (``split``: 1 from their first corner to their
    #: third, 0 the other way, 2 the shorter) and how each face about a point counts in the
    #: normal they share (``normals``: 0 each alike, 1 by its angle there, 2 by its area, 3 by
    #: both).
    RIVET_MESH: ClassVar[Dict[str, int]] = {name: OPS["transform/rivet"].default(f"sources.{name}") for name in ("split", "normals")}
    #: What a constraint of an app's own (``params.constraints``) names each thing it reads by,
    #: its ``influence`` and its many ``targets`` apart: its target, the space it reads both
    #: in, an IK's pole, the node that stands on the path it follows.
    READS: ClassVar[Tuple[str, ...]] = ("target", "space", "pole", "path")
    #: The ``transform`` records that turn a node by angles told of its turn alone, wherever it stood before.
    SPELLS: ClassVar[Tuple[str, ...]] = ("rivet", "path")
    #: How a ``blend`` mixes two or more turned spaces (``params.interp``), in
    #: the order a source app's index reads them: ``average``, the default, is
    #: the normalized weighted sum of their quaternions, ``shortest`` a slerp from each to
    #: the next by its share of the weights, ``longest`` one the long way around, and ``no_flip``
    #: and ``cache`` whichever of those two ends nearer where the node last stood. A quaternion
    #: has two sides, and an average of two on opposite ones goes the long way: where the angles
    #: of two spaces ever spell them so, each of those says ``far`` (``sources``), whether it
    #: stands on another side than the first now; one that says nothing is on the near side.
    BLEND_INTERPS: ClassVar[Tuple[str, ...]] = OPS["transform/blend"].ways("interp")

    # --- the document's vocabulary -------------------------------------------
    # Plug addressing and the expression grammar are stateless, so they are
    # `@staticmethod`s rather than module-level functions: `CODE_STANDARD.md` §4
    # puts logic on classes reached through the class namespace, and the schema
    # these four define IS this document's. Reached as `RigGraph.split_plug(...)`
    # from the record and node shapes above (resolved at call time, which is why
    # their definitions may precede this class) and from the sibling modules.

    @staticmethod
    def is_plug(value: Any) -> bool:
        """True when *value* is a plug reference rather than a literal.

        Parameters:
            value: any parameter value read from a record.

        Returns:
            bool: whether it is ``{"plug": "<id>.<channel>"}``.
        """
        return RigOp.is_plug(value)

    @staticmethod
    def is_keyed(value: Any) -> bool:
        """True when *value* is a number keyed in time: ``{"keys": <a KeyCurve's to_dict>}``,
        its times in frames (a constraint's weight a person keyed, which no node's plug
        holds in every app).

        Parameters:
            value: any value read from a record."""
        return RigOp.is_keyed(value)

    @staticmethod
    def switches(value: Any) -> bool:
        """True when *value* is all or nothing: 1 or 0, or keys (:meth:`is_keyed`) of the two
        that each hold until the next, so no moment has a part of either.

        Parameters:
            value: any value read from a record.

        Example:
            >>> RigGraph.switches(1.0), RigGraph.switches(0.5)
            (True, False)"""
        from pythontk.math_utils.key_curve import KeyCurve

        if not RigGraph.is_keyed(value):
            return not isinstance(value, dict) and value in (0.0, 1.0)
        curve = KeyCurve.from_dict(value["keys"])
        held = all(key.interpolation == "step" for key in curve.keys[:-1]) and {curve.pre_infinity, curve.post_infinity} == {"constant"}
        return held and all(key.value in (0.0, 1.0) for key in curve.keys)

    @staticmethod
    def taken(params: Mapping[str, Any], channel: str) -> List[Any]:
        """How much of each axis of *channel* (``translate``, ``rotate``) a record that says *params*
        has its node take (:attr:`MIXING`): a number, keys or a plug each, all of it where they say
        nothing, and ``None`` of one it leaves its node (``skip``).

        Example:
            >>> RigGraph.taken({"blend": 0.5, "blend_whole": {"translate": ["z"]}, "skip": {"translate": ["x"]}}, "translate")
            [None, 0.5, 1.0]
        """
        left, whole, axes = ((params.get(word) or {}).get(channel) or () for word in ("skip", "blend_whole", "blend_axes"))
        return [None if axis in left else 1.0 if axis in whole else axes[axis] if axis in axes else params.get("blend", 1.0) for axis in "xyz"]

    @staticmethod
    def taking(shares: Mapping[str, Sequence[Any]]) -> Dict[str, Any]:
        """The words of :attr:`MIXING` that say how much of each axis of each channel is taken, as
        :meth:`taken` gives them back: ``blend``, the share of the most axes that are not taken whole (of
        as many each, the last's), and what of ``blend_whole`` and ``blend_axes`` differs from it.

        Example:
            >>> RigGraph.taking({"translate": [0.2, 1.0, 1.0], "rotate": [0.6, 0.6, 0.6]})
            {'blend': 0.6, 'blend_whole': {'translate': ['y', 'z']}, 'blend_axes': {'translate': {'x': 0.2}}}
        """
        told = {channel: {axis: 1.0 if isinstance(share, float) and abs(share - 1.0) < 1e-9 else share for axis, share in zip("xyz", row) if share is not None} for channel, row in shares.items()}
        parts = [share for row in reversed(list(told.values())) for share in row.values() if share != 1.0]
        blend = max(parts, key=parts.count) if parts else 1.0
        whole = {channel: axes for channel, row in told.items() if (axes := [axis for axis, share in row.items() if share == 1.0 != blend])}
        apart = {channel: axes for channel, row in told.items() if (axes := {axis: share for axis, share in row.items() if share not in (1.0, blend)})}
        return {"blend": blend, **({"blend_whole": whole} if whole else {}), **({"blend_axes": apart} if apart else {})}

    @staticmethod
    def shares(curves: Sequence["KeyCurve"], tolerance: float = 1e-6) -> bool:
        """Whether two weights keyed in time always add up to one: the first is what the
        second leaves, key by key, so the second alone, as the influence of the one mixed
        over the other, says both.

        Parameters:
            curves: The two weights' curves.
            tolerance: How far a value may stand from that and still be it."""
        if len(curves) != 2 or len(curves[0]) != len(curves[1]):
            return False
        left = curves[0].with_values_mapped(-1.0, 1.0).to_dict()
        return RigGraph._alike(left, curves[1].to_dict(), tolerance)

    @staticmethod
    def reach_none(curves: Sequence["KeyCurve"], tolerance: float = 1e-6) -> bool:
        """Whether weights keyed in time are all at nothing at once somewhere between their
        first key and their last: there a constraint moves nothing, and what it drives is at
        its rest.

        Parameters:
            curves: Each weight's curve.
            tolerance: How near nothing a weight is none."""
        times = sorted({time for curve in curves for time in curve.times()})
        between = [a + (b - a) * at / 8.0 for a, b in zip(times, times[1:]) for at in range(1, 8)]
        return any(all(curve.evaluate(time) <= tolerance for curve in curves) for time in [*times, *between])

    @staticmethod
    def _alike(a: Any, b: Any, tolerance: float) -> bool:
        """Whether *a* and *b*, plain data, are one but for numbers within *tolerance*."""
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(RigGraph._alike(a[key], b[key], tolerance) for key in a)
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(RigGraph._alike(x, y, tolerance) for x, y in zip(a, b))
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(a - b) <= tolerance
        return a == b

    @staticmethod
    def fit_shares(lengths: Sequence[float]) -> List[float]:
        """Where each joint of a chain of bones of *lengths* stands along a curve the chain
        fits (a ``spline_ik``'s ``stretch``), as a share of the curve's length: the bones'
        own lengths, summed and scaled to one. A record says its ``shares`` only where they
        are other than these.

        Parameters:
            lengths: Each bone's rest length, first to last, in any one unit.

        Returns:
            One share for each joint, the chain's end too: ``len(lengths) + 1`` numbers
            from 0 to 1.
        """
        whole, at, shares = float(sum(lengths)) or 1.0, 0.0, [0.0]
        for length in lengths:
            at += float(length)
            shares.append(at / whole)
        return shares

    @staticmethod
    def turned(vector: Sequence[Any], rows: Sequence[Sequence[float]]) -> List[Tuple[Any, float]]:
        """The direction *vector*, each of its three numbers one that may be keyed or set by a
        plug (an IK's ``pole_ref``), told on other axes: each number there as ``(the value,
        times what)``, keyed and driven as the one it runs along.

        Parameters:
            vector: The direction's three values.
            rows: What turns it (3x3), a row for each number it gives. A size alike on every
                axis turns nothing, and is left out.

        Raises:
            RigRefusal: A number there mixes one that moves with another.

        Example:
            >>> RigGraph.turned([{"plug": "/knee.side"}, 2.0, 5.0], [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
            [({'plug': '/knee.side'}, 1.0), (-5.0, 1.0), (2.0, 1.0)]
        """
        (a, b, c), (d, e, f), (g, h, i) = rows
        size = abs(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)) ** (1.0 / 3.0) or 1.0
        out: List[Tuple[Any, float]] = []
        for row in rows:
            shares = [by / size for by in row]
            shares = [float(round(by)) if abs(by - round(by)) < 1e-6 else by for by in shares]
            moving = [(value, by) for value, by in zip(vector, shares) if by and isinstance(value, dict)]
            still = sum(float(value) * by for value, by in zip(vector, shares) if not isinstance(value, dict))
            if moving and (len(moving) > 1 or still):
                raise RigRefusal("a direction that moves runs along no one axis of what holds it")
            out.append(moving[0] if moving else (still, 1.0))
        return out

    @classmethod
    def on_axes(cls, channel: str) -> bool:
        """Whether *channel* (``"translate.x"``) is told on its node's axes: a place, a turn or
        a size, against a number that reads alike however the node stands.

        Example:
            >>> [RigGraph.on_axes(name) for name in ("rotate.y", "visibility", "drawn.lineWidth")]
            [True, False, False]
        """
        return channel.split(".")[0] in cls.TRANSFORM

    @classmethod
    def framed(cls, channel: str) -> bool:
        """Whether *channel* is a number of its node's own axes: told on them (:meth:`on_axes`), or
        an end of what holds one that is (:meth:`limit_of`), which moves its node nowhere by itself.

        Example:
            >>> [RigGraph.framed(name) for name in ("rotate.y", "limit.rotate.y.most", "visibility")]
            [True, True, False]
        """
        return cls.on_axes(channel) or cls.limit_of(channel) is not None

    @classmethod
    def part_of(cls, node_id: str, channel: str) -> str:
        """What of *node_id* a change of *channel* is a change of: the node itself, where the
        channel is told on its axes (:meth:`on_axes`) or none is named, else that number, which
        moves its node nowhere (a component of it, or one of a list of them, the whole).

        Example:
            >>> [RigGraph.part_of("/a", name) for name in ("", "rotate.y", "fk", "O[3]", "stated.focalLength")]
            ['/a', '/a', '/a.fk', '/a.O', '/a.stated.focalLength']
            >>> [RigGraph.part_of("/a", name) for name in ("offset_parent", "world", "limit.rotate.x.most.on")]
            ['/a', '/a', '/a.limit.rotate.x.most.on']
        """
        if channel in ("", cls.ALL, *cls.STANDS) or cls.on_axes(channel):
            return node_id
        kind, _dot, word = channel.partition(".")
        if kind == RigNode.LIMIT:
            return f"{node_id}.{channel}"  # each end of each is a number of its own
        number = f"{kind}.{word.partition('.')[0]}" if kind == RigNode.STATED and word else kind.partition("[")[0]
        return f"{node_id}.{number}"

    @classmethod
    def limit_of(cls, channel: str) -> Optional[Tuple[str, int, bool]]:
        """``(the channel it holds, which end: 0 the least, 1 the most, whether it is that end's
        switch)`` of *channel* that is a limit's (:attr:`RigNode.LIMIT`); ``None`` of any other.

        Example:
            >>> RigGraph.limit_of("limit.translate.x.most"), RigGraph.limit_of("limit.rotate.y.least.on"), RigGraph.limit_of("limit")
            (('translate.x', 1, False), ('rotate.y', 0, True), None)
        """
        kind, _dot, held = channel.partition(".")
        own, switch = (held[: -len(".on")], True) if held.endswith(".on") else (held, False)
        own, _dot, end = own.rpartition(".")
        return (own, RigNode.ENDS.index(end), switch) if kind == RigNode.LIMIT and cls.on_axes(own) and end in RigNode.ENDS else None

    @staticmethod
    def limit_on(channel: str, end: int, switch: bool = False) -> str:
        """The channel of a node that is the *end* (0 the least, 1 the most) its own *channel* is
        held within, or that end's *switch* (:meth:`limit_of`)."""
        return f"{RigNode.LIMIT}.{channel}.{RigNode.ENDS[end]}{'.on' if switch else ''}"

    @staticmethod
    def split_plug(plug: str) -> Tuple[str, str]:
        """Split ``"<id>.<channel>"`` into its node id and channel.

        A sanitized prim name cannot contain ``.``, so the FIRST dot ends the path
        and everything after it is the channel -- unambiguous with no escaping,
        which is the reason ids are paths rather than names.

        Parameters:
            plug (str): e.g. ``"/rig/ctrls/ctrl_L.translate.x"``.

        Returns:
            tuple: ``(node_id, channel)``; channel is ``""`` when the string holds
                no dot (a bare node reference).
        """
        head, sep, tail = plug.partition(".")
        return (head, tail) if sep else (plug, "")

    @staticmethod
    def parent_of(node_id: str) -> Optional[str]:
        """The parent path of *node_id*, or None for a root.

        Parameters:
            node_id (str): a prim path, e.g. ``"/rig/ctrls/ctrl_L"``.

        Returns:
            str | None: ``"/rig/ctrls"``, or None when there is no parent left.
        """
        head, sep, _ = node_id.rstrip("/").rpartition("/")
        return head if (sep and head) else None

    @staticmethod
    def validate_expression(expr: str, variables: Sequence[str] = ()) -> List[str]:
        """Check *expr* against the restricted grammar; return the reasons it fails.

        Sibling of :meth:`pythontk.MathUtils.eval_expression`, which is a
        CALCULATOR -- it takes no variables, exposes the whole ``math`` module and
        returns a formatted string. A rig expression is a different contract: named
        variables, comparisons, a deliberately narrower allowlist
        (:data:`EXPR_FUNCTIONS`) and a numeric result. They share only the idea of
        walking an AST and refusing everything not named, so they stay apart rather
        than one being bent into the other.

        Parameters:
            expr (str): the expression source.
            variables (Sequence[str]): names the expression may read (a record's
                source roles).

        Returns:
            list: human-readable failures; empty when the expression is acceptable.
        """
        if not isinstance(expr, str) or not expr.strip():
            return ["expression is empty"]
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as error:
            return [f"expression does not parse ({error.msg})"]

        known = set(variables)
        errors: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "id", None)
                if name not in EXPR_FUNCTIONS:
                    errors.append(
                        f"call to {name or 'a computed callee'!s} is not allowed"
                    )
                    continue
                if node.keywords:
                    errors.append("keyword arguments are not allowed")
                least, most = EXPR_TAKES[name]
                if len(node.args) < least or most is not None and len(node.args) > most:
                    errors.append(f"{name} takes {least}{'' if most == least else ' or more'}, not {len(node.args)}")
                elif name == "keyed" and not isinstance(node.args[0], ast.Name):
                    errors.append("keyed reads a curve by its name")
                continue
            if isinstance(node, ast.Name):
                # A call's own callee was handled above; a bare name must be a
                # variable the record actually supplies.
                if node.id not in known and node.id not in EXPR_FUNCTIONS:
                    errors.append(f"unknown variable {node.id!r}")
                continue
            if isinstance(node, ast.Constant):
                if not isinstance(node.value, (int, float)) or isinstance(
                    node.value, bool
                ):
                    errors.append(
                        f"only numeric literals are allowed, got {node.value!r}"
                    )
                continue
            if not isinstance(node, _EXPR_NODES):
                errors.append(f"{type(node).__name__} is not allowed in an expression")
        return errors

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RigGraph":
        """Build from plain values (the serialized envelope)."""
        return cls(
            version=int(data.get("version", SCHEMA_VERSION)),
            source=dict(data.get("source") or {}),
            nodes=[RigNode.from_dict(n) for n in (data.get("nodes") or [])],
            records=[RigRecord.from_dict(r) for r in (data.get("records") or [])],
        )

    @staticmethod
    def solves_stated(data: Mapping[str, Any]) -> Dict[str, Any]:
        """*data* (a graph document) as a builder with no character solver of its own reads
        it: each ``transform/character``'s solves (``params.solves``: the hips reaching,
        ``MaHumanIkHips``; a limb, ``MaHumanIkLimb``) as the records they state, a
        ``channel/program`` on a ``program`` node named for its character and part and a
        ``channel/linear`` per plug it writes, each record's id its character's and the
        part's, so the plan takes a solve with its character (they share its joints). The
        character keeps its solves, to tell which joints they move.

        Example:
            >>> program = {"part": "LeftArm", "program": "O[0] = I[0]", "tables": [], "sources": [{"plug": "/a.rt", "role": "I0"}], "writes": ["/a.rotate.x"]}
            >>> record = {"id": "r1", "shape": "transform", "op": "character", "target": {"chain": ["/a"]}, "sources": [], "params": {"name": "c", "solves": [program]}}
            >>> stated = RigGraph.solves_stated({"nodes": [{"id": "/a"}], "records": [record]})
            >>> [(r["id"], r["op"], r["target"]) for r in stated["records"][1:]]
            [('r1:LeftArm', 'program', '/c_LeftArm_solve.O'), ('r1:LeftArm:0', 'linear', '/a.rotate.x')]
        """
        out = {**data, "nodes": list(data.get("nodes") or []), "records": []}
        taken = {node.get("id") for node in out["nodes"]}
        for record in data.get("records") or []:
            out["records"].append(record)
            if f"{record.get('shape')}/{record.get('op')}" != "transform/character":
                continue
            for solve in (record.get("params") or {}).get("solves") or []:
                name = f"{(record.get('params') or {}).get('name') or 'character'}_{solve['part']}_solve"
                node_id, count = f"/{name}", 1
                while node_id in taken:
                    count += 1
                    node_id = f"/{name}{count}"
                taken.add(node_id)
                out["nodes"].append({"id": node_id, "path": node_id[1:], "kind": RigNode.PROGRAM})
                stem = f"{record['id']}:{solve['part']}" + (f"{count}" if count > 1 else "")  # unique as its node is
                out["records"].append(
                    {"id": stem, "shape": "channel", "op": "program", "target": f"{node_id}.O", "sources": list(solve.get("sources") or []),
                     "params": {"program": solve["program"], "tables": list(solve.get("tables") or [])}, "provenance": list(record.get("provenance") or [])}
                )  # fmt: skip
                for k, plug in enumerate(solve.get("writes") or []):
                    out["records"].append(
                        {"id": f"{stem}:{k}", "shape": "channel", "op": "linear", "target": plug, "sources": [{"plug": f"{node_id}.O[{k}]", "role": "a"}],
                         "params": {"scale": 1.0, "offset": 0.0}, "provenance": list(record.get("provenance") or [])}
                    )  # fmt: skip
        return out

    def to_dict(self) -> Dict[str, Any]:
        """Plain-value form of the whole envelope."""
        out: Dict[str, Any] = {"version": self.version, "source": self.source}
        out["nodes"] = [n.to_dict() for n in self.nodes]
        out["records"] = [r.to_dict() for r in self.records]
        return out

    def node(self, node_id: str) -> Optional[RigNode]:
        """The node with *node_id*, or None."""
        return self._told("nodes", node_id)

    def _told(self, what: str, held_id: str) -> Any:
        """The first of the list *what* (``nodes``, ``records``) with the id *held_id*, or None. Where each
        stood when one was last looked for is looked at before it is believed, so the list may change at will."""
        held, places = getattr(self, what), self.__dict__.setdefault("_places", {}).setdefault(what, {})
        at = places.get(held_id)
        if at is None or at >= len(held) or held[at].id != held_id:
            places.clear()
            for at, one in enumerate(held):
                places.setdefault(one.id, at)
            at = places.get(held_id)
        return None if at is None else held[at]

    def held(self, plug: str) -> Any:
        """What the number *plug* is itself holds, where no record sets it, as a record states a
        value: keyed in time, or still (``RigNode.attrs``); ``None`` where the graph says neither.

        Example:
            >>> RigGraph(nodes=[RigNode(id="/a/pc", attrs={"w0": {"value": 0.4}})]).held("/a/pc.w0")
            0.4
        """
        entry = self._attr(plug)
        said = {"keys": entry["keys"]} if entry.get("keys") else entry.get("value")
        return None if said is None or any(record.target == plug for record in self.records) else said

    def _attr(self, plug: str) -> Mapping[str, Any]:
        """What the graph says of the attribute *plug* is (``RigNode.attrs``); empty where nothing."""
        node_id, attr = self.split_plug(plug)
        node = self.node(node_id)
        return (node.attrs or {}).get(attr) or {} if node is not None else {}

    @classmethod
    def tell_lone(cls, nodes: MutableMapping[str, Dict[str, Any]], records: Iterable[Dict[str, Any]], numbers: Iterable[str]) -> None:
        """Say each of *numbers*, plugs whose nodes say what they hold (:meth:`held`), where the one
        place of *records* (plain values, as *nodes* by their ids) that reads it does, as what it
        holds: a reader's last step, for what a scene's nodes read of each other may be one record's.
        A node only such a number was said of goes.

        Example:
            >>> nodes = {"/a": {"id": "/a"}, "/a/pc": {"id": "/a/pc", "attrs": {"w0": {"value": 0.4}}}}
            >>> record = {"target": {"id": "/a"}, "sources": [{"id": "/b", "weight": {"plug": "/a/pc.w0"}}], "params": {}}
            >>> RigGraph.tell_lone(nodes, [record], ["/a/pc.w0"])
            >>> record["sources"], list(nodes)
            ([{'id': '/b', 'weight': 0.4}], ['/a'])
        """
        places: Dict[str, List[Optional[Tuple[Any, Any]]]] = {plug: [] for plug in numbers}

        def walk(held: Any, back: Optional[Tuple[Any, Any]] = None) -> Iterator[str]:
            for at, value in held.items() if isinstance(held, dict) else enumerate(held):
                if isinstance(value, str):
                    yield cls.split_plug(value)[0]
                    if at == "plug" and value in places:
                        places[value].append(back if len(held) == 1 else None)
                elif isinstance(value, (dict, list)):
                    yield from walk(value, (held, at))

        def named() -> Set[str]:
            return {node_id for record in records for node_id in walk({name: record[name] for name in ("target", "sources", "params")})} if places else set()

        named()
        lone = {plug: found for plug, found in places.items() if len(found) < 2 and None not in found}
        for plug, found in lone.items():
            node_id, attr = cls.split_plug(plug)
            entry = nodes[node_id]["attrs"].pop(attr)
            for held, at in found:
                held[at] = {"keys": entry["keys"]} if entry.get("keys") else entry["value"]
        left = named() if lone else set()
        for node_id in {cls.split_plug(plug)[0] for plug in lone}:
            if not nodes[node_id]["attrs"]:
                del nodes[node_id]["attrs"]
                if node_id not in left:
                    del nodes[node_id]

    def keyed_times(self, record: "RigRecord") -> List[float]:
        """Every time a number *record* reads is keyed at, one it states (``RigRecord.keyed_times``)
        or one of a constraint's own (:meth:`held`)."""
        from pythontk.math_utils.key_curve import KeyCurve

        plugs = {plug for _path, plug in record.plug_paths()}.union(source["plug"] for source in record.sources if isinstance(source.get("plug"), str))
        held = [self.held(plug) for plug in plugs if self._attr(plug).get("keys")]
        return sorted({*record.keyed_times(), *(time for value in held if value for time in KeyCurve.from_dict(value["keys"]).times())})

    def leaf(self, node_id: str) -> str:
        """What the node *node_id* is called where it stands, its namespace with it: the end of its
        ``path``, where it says one, which its id may spell otherwise; else that of its id. One no node
        of the host holds is called by all of that path (two of one name have an id each).

        Example:
            >>> RigGraph(nodes=[RigNode(id="#mid_2", path="mid", kind="derived")]).leaf("#mid_2")
            'mid'
            >>> RigGraph(nodes=[RigNode(id="/one_rig/one_hand", path="|one:rig|one:hand")]).leaf("/one_rig/one_hand")
            'one:hand'
            >>> RigGraph().leaf("/rig/hand")
            'hand'
        """
        node, end = self.node(node_id), node_id.rsplit("/", 1)[-1].lstrip("#")
        path = node.path if node is not None else ""
        if node_id.startswith("#"):
            return path or end
        names = (path[at:] for at in (0, *(at + 1 for at, char in enumerate(path) if char in "|:")))  # a bone's is led by its armature's
        called = {re.sub(r"\W", "_", name, flags=re.ASCII): name for name in names if name}
        return next((called[said] for said in (end, end[1:], re.sub(r"_\d+$", "", end)) if said in called), end)  # one numbered: another beside it is spelled so

    def spoken(self, text: Any) -> str:
        """*text*, each node's id in it as the path of what it is called (:meth:`leaf`), for a person to read.

        Example:
            >>> RigGraph(nodes=[RigNode(id="/one_hand", path="|one:hand")]).spoken("/one_hand: a wire plays its offset")
            '/one:hand: a wire plays its offset'
        """
        ids = {node.id for node in self.nodes}
        return re.sub(r"(?<![\w/])(?:/\w+)+", lambda said: "".join("/" + self.leaf(said[0][: at.end()]) for at in re.finditer(r"/\w+", said[0])) if said[0] in ids else said[0], str(text), flags=re.ASCII)

    def record(self, record_id: str) -> Optional[RigRecord]:
        """The record with *record_id*, or None."""
        return self._told("records", record_id)

    def problems(self) -> List[str]:
        """Check the envelope, the five shapes and each record against the row of
        its op (:attr:`OPS`); return every failure found.

        Validates what this schema OWNS: the version, record shapes, identity,
        the restricted expression grammar, and what each op reads, may
        drive and says. What a target does not build of an op is that target's,
        resolved by the planner (``RigCapability.rejects``).

        Returns:
            list: human-readable failures; empty means the document is well
                formed (not that any target can build it).
        """
        errors: List[str] = []
        if self.version != SCHEMA_VERSION:
            errors.append(
                f"unknown schema version {self.version} (this build speaks {SCHEMA_VERSION})"
            )

        seen_nodes: Dict[str, None] = {}
        for node in self.nodes:
            if not node.id:
                errors.append("a node has no id")
            elif node.id in seen_nodes:
                errors.append(f"duplicate node id {node.id!r}")
            seen_nodes.setdefault(node.id, None)

        seen_records: Dict[str, None] = {}
        for record in self.records:
            label = record.id or "<unnamed>"
            if not record.id:
                errors.append("a record has no id")
            elif record.id in seen_records:
                errors.append(f"duplicate record id {record.id!r}")
            seen_records.setdefault(record.id, None)

            if record.shape not in SHAPES:
                errors.append(f"{label}: unknown shape {record.shape!r}")
            elif record.op and record.key not in self.OPS:
                errors.append(f"{label}: unknown op {record.key!r}")
            if not record.op:
                errors.append(f"{label}: no op")
            errors.extend(f"{label}: {what}" for what in self.faults(record))
            for node_id in record.named_ids():
                if node_id and node_id not in seen_nodes:
                    errors.append(f"{label}: references unknown node {node_id!r}")
        errors.extend(f"{late}: sets {channel} of {node_id!r}, as {early} does" for late, early, node_id, channel in self.shared_axes(self.records))
        return errors

    @staticmethod
    def shared_axes(records: Iterable[RigRecord]) -> List[Tuple[str, str, str, str]]:
        """The channels two of *records* set, an axis of one at least: each app would choose which
        wins, so what two constraints make of one channel together is one record's (a ``stack``).

        Returns:
            list: ``(the later record's id, the earlier's, the node's, the channel)``, each once.
        """
        first: Dict[Tuple[str, str], str] = {}
        found: Dict[Tuple[str, str, str, str], None] = {}
        for record in records:
            for axis in record.set_axes():
                node_id = str(record.target["id"])
                early = first.setdefault((node_id, axis), record.id)
                if early != record.id:
                    found[record.id, early, node_id, axis.partition(".")[0]] = None
        return list(found)

    def faults(self, record: RigRecord) -> List[str]:
        """What *record* says that no build may take for its word: against the structure of its
        shape, the grammar of what it computes, and the row of its op (:meth:`RigOp.faults`).
        A target asks what it has no builder for apart (``RigCapability.rejects``).

        Parameters:
            record: One of the graph's, or one of its shape, as another tool may have said it:
                what no check can read is a fault too, never an error of the asker's.

        Returns:
            list: Each fault in words; empty where a build may take it for its word.
        """
        try:
            return self._faults(record)
        except (TypeError, AttributeError, LookupError, ValueError, RecursionError) as error:
            return [f"it is of no shape a record has: {error!r}"]

    def _faults(self, record: RigRecord) -> List[str]:
        """:meth:`faults`, of a record whose parts are of the kinds they are said in."""
        target, row = record.target, self.OPS.get(record.key)
        at = target if isinstance(target, dict) else {}
        if record.shape == "channel" and not (isinstance(target, str) and "." in target):
            errors = ["a channel target must be a plug"]
        elif record.shape == "transform" and not ("id" in at or "chain" in at):
            errors = ["a transform target needs an id or a chain"]
        elif record.op in record._SOLVES and not at.get("chain"):
            errors = ["what a solve turns is a chain"]
        elif record.shape in ("idle", "points") and "id" not in at:
            errors = [f"{'an' if record.shape == 'idle' else 'a'} {record.shape} target needs an id"]
        elif record.shape == "opaque" and not (at.get("ids") or isinstance(target, str) and "." in target):
            errors = ["an opaque record must name the ids it freezes, or the plug"]
        elif record.key == "channel/expr":
            errors = self.validate_expression(record.params.get("expr", ""), [str(s.get("role", "")) for s in record.sources])
        elif record.key == "channel/program":
            errors = self._validate_program(record)
        elif record.key == "transform/character":
            errors = self._validate_character(record)
        elif record.key == "transform/stack":
            errors = self._validate_stack(record)
        elif record.shape == "idle" or record.key == "transform/ik" and "constraints" in record.params:
            errors = self._validate_constraints(record)
        else:
            errors = []
        return errors + [f"{where}: {what}" for where, what in row.faults(record)] if row is not None else errors

    def _validate_program(self, record: RigRecord) -> List[str]:
        """A ``channel/program``: its target ``<node>.O`` on a ``program`` node, its
        ``params.program`` one (:meth:`RigProgram.validate`) of the ``params.tables`` it
        carries, each input it reads, ``I[k]``, a source of the role ``I<k>``."""
        node_id, channel = RigGraph.split_plug(str(record.target))
        kinds = {node.id: node.kind for node in self.nodes}
        errors = [] if channel == "O" and kinds.get(node_id) == "program" else ["a program's target is the O of a program node"]
        return errors + self._program_said(record.params.get("program"), record.params.get("tables", []), record.sources)

    @staticmethod
    def _program_said(text: Any, tables: Any, sources: Sequence[Mapping[str, Any]]) -> List[str]:
        """What is wrong with a program: its text one (:meth:`RigProgram.validate`) of the
        *tables* it carries, each input it reads, ``I[k]``, a source of the role ``I<k>``."""
        if not isinstance(text, str):
            return ["a program record needs params.program"]
        if not isinstance(tables, list) or not all(isinstance(table, dict) for table in tables):
            return ["a program's tables are a list of dicts"]
        said = RigProgram.validate(text, tables)
        if said:
            return said
        roles = {str(s.get("role", "")) for s in sources}
        return [f"its input I[{k}] has no source of the role I{k}" for k in RigProgram.inputs(text) if f"I{k}" not in roles]

    def _validate_stack(self, record: RigRecord) -> List[str]:
        """A ``transform/stack``'s ``params.constraints``, none where the program is all of it
        (how much a bone takes of its parent), each by its ``type``
        and what it reads the role of a source; and its ``params.program``, where it says one
        (:meth:`_program_said`: a record read from an app that was given a program leaves it
        to its constraints), which sets the node's world, its outputs 0 to 11."""
        errors, text = self._validate_constraints(record), record.params.get("program")
        if text is not None:
            said = self._program_said(text, [], record.sources)
            errors += said or ([] if RigProgram.outputs(text) == list(range(12)) else ["a stack's program sets its outputs 0 to 11"])
        return errors

    @staticmethod
    def settings_said(constraint: Mapping[str, Any]) -> List[Tuple[str, Optional[int], str]]:
        """``(the setting, which of a vector, the role)`` of each number among the ``settings`` of an
        app's own *constraint* that a source says, for it moves or something else reads it.

        Example:
            >>> RigGraph.settings_said({"type": "X", "settings": {"far": {"role": "I2"}, "at": [0.0, {"role": "I3"}], "how": "IN"}})
            [('far', None, 'I2'), ('at', 1, 'I3')]
        """
        held = constraint.get("settings") or {}
        rows = [(name, at, value) for name, said in held.items() for at, value in (enumerate(said) if isinstance(said, list) else ((None, said),))]
        return [(name, at, str(value.get("role", ""))) for name, at, value in rows if isinstance(value, dict)]

    @staticmethod
    def _validate_constraints(record: RigRecord) -> List[str]:
        """An app's own constraints, ``params.constraints``: one at least of those kept idle, each by its ``type``
        and what it reads (:attr:`READS`), or is set by (:meth:`settings_said`), the role of a source."""
        held = record.params.get("constraints")
        none = record.shape == "transform" and not any("weight" in source for source in record.sources)  # no strength of one
        if not isinstance(held, list) or not (held or none) or not all(isinstance(one, dict) and one.get("type") for one in held):
            return ["a stack's constraints are a list of dicts, each of a type"]
        roles = {str(source.get("role", "")) for source in record.sources}
        read = [role for one in held for role in (*map(one.get, ("influence", *RigGraph.READS)), *(of[0] for of in one.get("targets", ()))) if role]
        read += [role for one in held for _name, _at, role in RigGraph.settings_said(one)]
        return [f"it reads {role}, no source of its" for role in read if role not in roles]

    def _validate_character(self, record: RigRecord) -> List[str]:
        """A ``transform/character``'s chain (a joint at least) and its ``params.solves``: each
        part's program (:meth:`_program_said`), and each plug it writes a channel of a joint
        of the character's chain (the nodes its sources name are checked as every record's
        are)."""
        solves = record.params.get("solves", [])
        if not isinstance(solves, list) or not all(isinstance(solve, dict) for solve in solves):
            return ["a character's solves are a list of dicts"]
        chain, errors = set((record.target or {}).get("chain") or ()), []
        if not chain:
            return ["a character moves no joint"]
        for solve in solves:
            name = solve.get("part", "?")
            errors += [f"the {name} solve: {reason}" for reason in self._program_said(solve.get("program"), solve.get("tables", []), solve.get("sources", []))]
            errors += [f"the {name} solve: it writes {plug}, no joint of the chain" for plug in solve.get("writes", []) if RigGraph.split_plug(str(plug))[0] not in chain]
        return errors

    def coverage(self) -> Dict[str, Any]:
        """Prove the extractor accounted for every driver node it saw.

        "Emit ``opaque`` rather than nothing" is the schema's central rule --
        an omitted driver is indistinguishable from "this node is free", so the
        consumer leaves its target STATIC instead of baking it, and the loss
        report says everything is fine. As prose aimed at extractor authors
        that rule is worth nothing: measured on a production scene, a first-cut
        extractor emitted records for 241 of 539 driver nodes and reported a
        clean bill of health for the 55% it never looked at.

        So an extractor states what it SAW in ``source.census`` (source node
        type -> count) and what each record was read FROM in the record's
        ``provenance``; the difference is what nobody accounted for. A consumer
        that finds any is looking at an incomplete graph, whatever the plan says.

        Provenance is counted as DISTINCT source nodes, never as occurrences:
        two records legitimately read the same constraint, and tallying both
        would let one node stand in for another and report a clean bill of
        health while a real driver went unread -- the very false negative this
        exists to catch.

        Returns:
            dict: A :class:`RigCoverage`. ``seen`` is 0 when no census was
                recorded, which itself means the graph cannot make this promise;
                anything in ``uncensused`` is an extractor contradicting
                itself, and a reason to trust neither number.
        """
        census: Dict[str, int] = dict(self.source.get("census") or {})
        seen_nodes: Dict[str, set] = {}
        for record in self.records:
            for entry in record.provenance:
                node_type, _, node = entry.partition(":")
                seen_nodes.setdefault(node_type, set()).add(node or entry)
        by_type = {}
        for node_type, count in census.items():
            missing = count - len(seen_nodes.get(node_type, ()))
            if missing > 0:
                by_type[node_type] = missing
        return {
            "seen": sum(census.values()),
            "accounted": sum(
                min(len(seen_nodes.get(t, ())), c) for t, c in census.items()
            ),
            "unaccounted": sum(by_type.values()),
            "by_type": by_type,
            "uncensused": {
                node_type: len(nodes)
                for node_type, nodes in seen_nodes.items()
                if node_type not in census
            },
        }

    def components(self, record_ids: Optional[Iterable[str]] = None) -> List[List[str]]:
        """Group records into RIG COMPONENTS: two records share one when a node
        one of them drives is driven or read by the other, transitively, or a number
        of one (:meth:`part_of`): a control's own number is apart from where it stands.

        A component is the unit a consumer can honestly call "a rig": one
        chain from the thing an animator grabs to the thing that deforms.
        Two that only READ one node are two rigs, nothing flowing between
        them: what either reads and drives is the same whether the other is
        there or not. (Joined there too, one failure in a generated rig took
        55 records with it on average, not 2.5.) A mesh's skin joins nothing
        (:attr:`RigRecord.carried`); a curve's hands its joints on to the
        solve that reads the curve. Nor does what sets a limit of a node (:meth:`limit_of`) join what
        stands the nodes it goes by, or what reads that limit: it holds the same by its record as by its
        keys, so one that cannot be built costs neither, nor one of those the limit.
        Any link in it that bakes leaves the links above driving a bake and
        the links below following one, so the planner (section 9.3, the
        component rule) and the verifier take a component back WHOLE.
        Measured on a production module: 119 records built and verified and
        not one of them driving anything usable, because every chain's spline
        IK and auto-bend math had baked underneath them.

        Parameters:
            record_ids: Restrict to these records (the planner leaves
                out what no reader could read). Default: every record.

        Returns:
            list: Components, each a list of record ids in ``records`` order,
                the components themselves ordered by their first record.
        """
        wanted = None if record_ids is None else set(record_ids)
        records = [r for r in self.records if wanted is None or r.id in wanted]
        driven, held = {part for record in records for part in record.driven_parts()}, {node.id for node in self.nodes if node.rest}

        def joins(record: RigRecord) -> List[str]:
            reads = [part for part in record.read_parts() if self.split_plug(part)[0] not in held or not (record.sets_limit() or self.limit_of(self.split_plug(part)[1]))]
            return [] if record.carried else [part for part in dict.fromkeys(record.driven_parts() + reads) if part in driven]

        return [[record.id for record in group] for group in IterUtils.group_by_shared(records, joins)]

    def standing(self, record_ids: Iterable[str]) -> List[str]:
        """The components (:meth:`components`) of *record_ids* and all they stand by, to the last:
        each record that sets something of a node one of them names, or of one that hangs over it.
        Built alone, these come out as they do among all the others.

        Example:
            >>> told = [("a", "/up", "/o"), ("b", "/up/x", "/p"), ("c", "/y", "/up/x"), ("d", "/z", "/o")]
            >>> rows = [{"id": of, "shape": "transform", "op": "blend", "target": {"id": on}, "sources": [{"id": by}]} for of, on, by in told]
            >>> RigGraph.from_dict({"records": rows}).standing(["c"])
            ['a', 'b', 'c']
        """
        wanted, setters, records = set(record_ids), {}, {}
        for record in self.records:
            records.setdefault(record.id, []).append(record)
            for node_id in (*record.target_ids(), *record.stood_ids()):
                setters.setdefault(node_id, []).append(record.id)
        found = {record_id for component in self.components() if not wanted.isdisjoint(component) for record_id in component}
        going, met = list(found), set()
        while going:
            named = {node_id for record in records[going.pop()] for node_id in record.named_ids()}
            fresh = {over for node_id in named for over in (node_id, *self._above(node_id))} - met
            met |= fresh
            behind = {record_id for node_id in fresh for record_id in setters.get(node_id, ())} - found
            found |= behind
            going += behind
        return [record.id for record in self.records if record.id in found]

    def sharing(self, record_ids: Iterable[str]) -> List[str]:
        """*record_ids*, and each record that does not stand without them, to the last: one that
        drives what they do, since no node plays its keys and a record at once; and, of a node
        the scene does not hold (no ``rest``: a constraint's weight, a program's output), which
        plays no keys, one that reads what they drive, and one that drives what they alone read.
        A mesh's skin goes with none (:attr:`RigRecord.carried`)."""
        return next(self.sharing_each([record_ids]))

    def sharing_each(self, groups: Iterable[Iterable[str]]) -> Iterator[List[str]]:
        """:meth:`sharing` of each of *groups* by itself, what each record drives and reads worked
        out once for all of them.

        Example:
            >>> told = [{"id": of, "shape": "channel", "op": "linear", "target": f"/{on}.fk"} for of, on in ("ax", "bx", "cy")]
            >>> list(RigGraph.from_dict({"records": told}).sharing_each([["a"], ["c"]]))
            [['a', 'b'], ['c']]
        """
        held = {node.id for node in self.nodes if node.rest}
        drives, reads = ([list(parts(record)) for record in self.records] for parts in (RigRecord.driven_parts, RigRecord.read_parts))
        drivers, readers, named = {}, {}, {}  # {a part: the places of the records that drive it}, that read it, {an id: the places of those of it}
        for at, record in enumerate(self.records):
            named.setdefault(record.id, []).append(at)
            for by, parts in ((drivers, drives[at]), (readers, reads[at])):
                for part in parts:
                    by.setdefault(part, []).append(at)
        unheld = {part for part in (*drivers, *readers) if self.split_plug(part)[0] not in held}
        for record_ids in groups:
            found = set(record_ids)
            going = [at for record_id in found for at in named.get(record_id, ())]

            def alone(part: str) -> bool:
                """Whether *part* is read, and by none that stands."""
                return part in unheld and part in readers and all(self.records[at].id in found for at in readers[part])

            while going:
                at = going.pop()
                near = [other for part in drives[at] for other in (*drivers[part], *(readers.get(part, ()) if part in unheld else ()))]
                near += [other for part in reads[at] for other in drivers.get(part, ()) if all(map(alone, drives[other]))]
                for record in (self.records[other] for other in near):
                    if record.id not in found and not record.carried:
                        found.add(record.id)
                        going += named[record.id]
            yield [record.id for record in self.records if record.id in found]

    def plays(self) -> Dict[str, str]:
        """``{plug: what of its node it is}`` (:meth:`part_of`) of each number of a node a record
        of the graph gives by itself: none a record gives a part of over the node's own
        (``blend``; an axis of ``blend_whole`` it gives whole), or moves the node by with its own beneath (:attr:`STANDS`), none of the place
        a chain is laid from (``carried``, no ``root_on_curve``), and none of what an ``opaque`` one
        sets too. The three of a ``shear`` are one. A spline's handle stands by its solve however
        much of that its chain takes (:meth:`RigRecord.stood_ids`).

        Example:
            >>> held = {"id": "r", "shape": "transform", "op": "blend", "target": {"id": "/a", "channels": ["translate"]}, "params": {"skip": {"translate": ["x"]}}}
            >>> RigGraph.from_dict({"records": [held, {"id": "s", "shape": "channel", "op": "linear", "target": "/a.fk"}]}).plays()
            {'/a.translate.y': '/a', '/a.translate.z': '/a', '/a.fk': '/a.fk'}
        """
        unsaid = {part for record in self.records if record.op == "opaque" for part in record.driven_parts()}
        out: Dict[str, str] = {}
        for record in self.records:
            out.update((f"{node_id}.{channel}.{axis}", node_id) for node_id in record.stood_ids() if node_id not in unsaid for channel in ("translate", "rotate") for axis in "xyz")
            if record.op == "opaque" or record.shape not in ("channel", "transform") or record.op in ("stack", "surface"):
                continue
            if isinstance(record.target, str):
                node_id, channel = self.split_plug(record.target)
                said = [(node_id, channel)]
            else:
                own, turned, moved = record.writes() & set(self.OWN), record.turned_ids(), set(record.moved_ids())
                said = [(node_id, channel) for channel in self.OWN if channel in own for node_id in (turned if channel == "rotate" else record.target_ids())]
                said += [(node_id, "translate") for node_id in moved if record.op == "spline_ik"]
                if record.op == "spline_ik" and (record.params.get("carried") or not record.params.get("root_on_curve", True)):
                    said = [one for one in said if one != (record.target_ids()[0], "translate")]  # laid from where that stands by its own
            skipped, whole = record.params.get("skip") or {}, (record.params.get("blend_whole") or {}) if "blend" in record.params else None
            whole = {} if record.params.get("blend_adds") is not None else whole  # its own is added to those too
            for node_id, channel in said:
                if whole is not None and channel not in whole:
                    continue
                part = self.part_of(node_id, "" if channel == "shear" else channel)
                if part in unsaid:
                    continue
                axes = [f".{axis}" for axis in ("xyz" if whole is None else whole[channel]) if axis not in (skipped.get(channel) or ())] if channel in self.TRANSFORM else [""]
                out.update((f"{node_id}.{channel}{axis}", part) for axis in axes)
        return out

    @staticmethod
    def in_turn(records: Iterable[RigRecord], after: Callable[[RigRecord], Iterable[RigRecord]]) -> List[RigRecord]:
        """*records* as a builder makes them: in the order they stand, but each once those
        *after* gives for it are made. Of a loop, the one met first waits for the rest."""
        records = list(records)
        wanted = {record.id for record in records}
        out: List[RigRecord] = []
        met: Set[str] = set()
        for record in records:
            waiting = [] if record.id in met else [(record, iter(after(record)))]
            met.add(record.id)
            while waiting:
                one, rest = waiting[-1]
                first = next((other for other in rest if other.id in wanted and other.id not in met), None)
                if first is None:
                    out.append(waiting.pop()[0])
                else:
                    met.add(first.id)
                    waiting.append((first, iter(after(first))))
        return out

    def carried_reads(self) -> Set[str]:
        """The nodes a record reads by their OWN channel (a translate, rotate or scale
        plug) while the rig moves what they hang under: a solver that reads a control's
        turn and turns the group over it.

        A node's own channel stands apart from where its parent puts it, so this is no
        loop where each channel is evaluated alone. An app that places an object whole
        before any of it can be read (one host's objects, though its bones are read apart) sees
        one, and can hold such a rig only as one rig's parts: a joint moved over a joint is
        none, two bones of one skeleton as they are. A property a person made is
        read apart everywhere, and a node read whole (where it stands) is a loop in every
        app, which the planner's cycles tell (:meth:`iter_channel_edges`).

        Returns:
            set: node ids, each read by a record that moves something over it: what it
                drives, or what another record drives from that.
        """
        records = [r for r in self.records if r.shape != "opaque"]
        joints = {node.id for node in self.nodes if node.kind == "joint"}
        carried: Dict[str, List[List[str]]] = {}  # {a node: what each record drives that reads it, or one below}
        for record in records:
            drives = record.target_ids()
            for node_id in {over for read in record.source_ids() for over in (read, *self._above(read))}:
                carried.setdefault(node_id, []).append(drives)

        found: Set[str] = set()
        for record in records:
            plugs = [s["plug"] for s in record.sources if isinstance(s.get("plug"), str)]
            plugs += [plug for _path, plug in record.plug_paths()]
            own = {node_id for node_id, attr in map(self.split_plug, plugs) if attr.split(".")[0] in self.TRANSFORM}
            if not own:
                continue
            going = record.target_ids()
            moved = set(going)
            while going:  # what moving those moves on: what every record that reads one, or one below, drives
                fresh = {node_id for drives in carried.get(going.pop(), ()) for node_id in drives} - moved
                moved |= fresh
                going += fresh
            found |= {node_id for node_id in own if not (moved - joints if node_id in joints else moved).isdisjoint(self._above(node_id))}
        return found

    @classmethod
    def _above(cls, node_id: str) -> Iterator[str]:
        """The nodes *node_id* hangs under, the nearest first."""
        above = cls.parent_of(node_id)
        while above is not None:
            yield above
            above = cls.parent_of(above)

    def iter_channel_edges(
        self,
    ) -> Iterator[Tuple[Tuple[str, str], Tuple[str, str]]]:
        """``((source, channel), (target, channel))`` for every dependency a
        record creates: from what it reads of a node (:meth:`RigRecord.reads`)
        to what it writes on each node it drives (:meth:`RigRecord.writes`).

        The planner's cycle detection runs on these, so a cycle is one the
        channels close: two ends that aim at each other (each reads the
        other's position and writes its own rotation, a piston) are none.
        :attr:`ALL` stands for every channel named on that node and the three
        transform channels; read, for none of what the node draws, which moves it
        nowhere (a camera focused by how far something is from it). A position read of a node
        is of what stands it there too (:attr:`STANDS`), but of a record that only turns it
        (:attr:`RigRecord.stays`). ``opaque`` records create none.

        Yields:
            tuple: ``((source_id, channel), (target_id, channel))``.
        """
        records = [r for r in self.records if r.shape != "opaque"]
        named: Dict[str, Set[str]] = {}
        stood: Dict[str, Set[str]] = {}  # what beside its translate moves a node's place
        for record in records:
            for node_id in record.target_ids():
                named.setdefault(node_id, set()).update(record.writes())
                stood.setdefault(node_id, set()).update(() if record.stays else record.writes() & set(self.STANDS))
            for node_id, channels in record.reads().items():
                named.setdefault(node_id, set()).update(channels)

        still = {RigNode.STATED, RigNode.DRAWN}

        def expand(node_id: str, channels: Set[str]) -> Set[str]:
            if self.ALL not in channels:
                return channels
            return (named.get(node_id, set()) | set(self.TRANSFORM)) - {self.ALL}

        for record in records:
            targets = record.target_ids()
            writes = record.writes()
            for source_id, reads in record.reads().items():
                over = stood.get(source_id, set()) if "translate" in reads else set()
                for read in (expand(source_id, reads) | over) - (still if self.ALL in reads else set()):
                    for target_id in targets:
                        for write in expand(target_id, writes):
                            yield (source_id, read), (target_id, write)

# !/usr/bin/python
# coding=utf-8
"""What an op of a RigGraph IS: one row for each, read by both apps' halves.

NO DCC IMPORTS. A row states an op once: its meaning, the roles of its sources, the channels
it may drive, and each parameter with its type, its quantity and what leaving it out means.
:meth:`RigOp.faults` holds a record to its row; a host states only what it does NOT build of
one (:class:`~pythontk.core_utils.engines.rig_graph.rig_capability.RigCapability`).

A parameter is named by the dotted path :meth:`RigRecord.plug_paths` spells it by, below
``params`` (``twist.start``) or in a source (``sources.weight``); a map whose keys are its
source's own words is one starred row (``settings.*``).

An angle is in the graph's ``angular_unit`` and a length in its ``linear_unit``, so a row says
the quantity, never the unit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Literal, Mapping, NamedTuple, Optional, Sequence, Tuple, get_args

from pythontk.core_utils.schema_spec import SchemaSpec, ValidationResult

#: Three numbers, by x, y and z.
Three = Tuple[float, float, float]
Axes = List[Literal["x", "y", "z"]]


class RigParam(NamedTuple):
    """One parameter of an op, or one key of its sources."""

    type: Any
    help: str
    #: What it is where a record leaves it out. ``None``: leaving it out says something no
    #: value does, which :attr:`help` tells.
    default: Any = None
    #: What it measures, where it is no bare number: ``angle`` or ``length``. None too where
    #: the channel it drives tells it.
    quantity: str = ""
    #: Whether a plug or keys may stand for it, or for one of its numbers.
    moves: bool = False
    #: Whether a record must say it.
    required: bool = False
    #: ``(the path it hangs on, the values there that ask for it)``: with any other it says
    #: nothing, and is no fault. No values: with anything said there.
    when: Tuple[str, Tuple[Any, ...]] = ("", ())

    def fault(self, value: Any) -> str:
        """What is wrong with *value* here; empty where it is one."""
        if RigOp.moving(value) and not self.moves:
            return "a plug or keys stand for it, and it cannot move"
        result = ValidationResult()
        SchemaSpec._type_errors(self.type, RigOp.held(value) if self.moves else value, "", result)
        return "; ".join(result.errors).lstrip(": ")


class RigRole(NamedTuple):
    """What a source of one role is to its op."""

    help: str
    #: How many of its sources may have it.
    most: Optional[int] = 1
    least: int = 0


@dataclass(frozen=True)
class RigOp:
    """One op: what it says, reads and may drive."""

    help: str
    #: By name; ``*`` where a record's own words name them (an expression's variables).
    roles: Mapping[str, RigRole] = field(default_factory=dict)
    params: Mapping[str, RigParam] = field(default_factory=dict)
    #: ``None`` where it drives one number, a plug of any kind.
    channels: Optional[Tuple[str, ...]] = None
    #: Roles that stand for one another: a record's sources have one of them, and no other.
    one_of: Tuple[str, ...] = ()

    @staticmethod
    def is_plug(value: Any) -> bool:
        """Whether a plug sets *value*: ``{"plug": "<id>.<channel>"}``."""
        return isinstance(value, dict) and isinstance(value.get("plug"), str)

    @staticmethod
    def is_keyed(value: Any) -> bool:
        """Whether *value* is keyed in time: ``{"keys": <a KeyCurve's to_dict>}``."""
        return isinstance(value, dict) and isinstance(value.get("keys"), dict)

    @classmethod
    def moving(cls, value: Any) -> bool:
        """Whether a plug sets *value*, or it is keyed in time."""
        return cls.is_plug(value) or cls.is_keyed(value)

    @classmethod
    def held(cls, value: Any) -> Any:
        """*value* with a number where a plug or keys give one."""
        if cls.moving(value):
            return 0.0
        return [cls.held(item) for item in value] if isinstance(value, list) else value

    def param(self, path: str) -> Optional[RigParam]:
        """The row of the parameter at *path*: its own, else the starred one of the map it is a
        key of; ``None`` where the op has none."""
        found, head = self.params.get(path), path
        while found is None and "." in head:
            head = head.rpartition(".")[0]
            found = self.params.get(f"{head}.*")
        return found

    def said(self, record: Any) -> Iterator[Tuple[str, Any]]:
        """``(path, value)`` of each parameter *record* states, a map by its keys as far as
        the row goes, its sources' own keys after."""
        maps = {path.rpartition(".")[0] for path in self.params}
        maps |= {head.rpartition(".")[0] for head in maps}
        going = [("", record.params), *(("sources", source) for source in record.sources)]
        while going:
            head, held = going.pop(0)
            for key, value in held.items():
                path = f"{head}.{key}" if head else key
                if path == "sources.role":
                    continue
                if path in maps and isinstance(value, dict) and value and not self.moving(value):
                    going.append((path, value))
                else:
                    yield path, value

    def faults(self, record: Any) -> List[Tuple[str, str]]:
        """``(where, what)`` for all that *record* says against this row."""
        found: List[Tuple[str, str]] = []
        if self.channels is not None and isinstance(record.target, dict):
            found += [(str(channel), "no channel of this op") for channel in record.target.get("channels") or () if channel not in self.channels]
        if "*" not in self.roles:
            count: Dict[str, int] = {}
            for source in record.sources:
                role = str(source.get("role"))
                count[role] = count.get(role, 0) + 1
            found += [(role, "no role of this op") for role in count if role not in self.roles]
            for role, (_help, most, least) in self.roles.items():
                many = count.get(role, 0)
                if most is not None and many > most or many < least:
                    found.append((role, f"{many} sources, where it takes {least if many < least else most}"))
            told = [role for role in self.one_of if role in count]
            if self.one_of and len(told) != 1:
                found.append((" or ".join(self.one_of), f"{' and '.join(told) or 'none'}, where it takes one of them"))
        said = {}
        for path, value in self.said(record):
            row = self.param(path)
            said[path] = value
            if value == {} and any(name.startswith(f"{path}.") for name in self.params):
                continue  # a map that says nothing
            if row is None:
                found.append((path, "no parameter of this op"))
            else:
                fault = row.fault(value)
                if fault:
                    found.append((path, fault))
        for path, row in self.params.items():
            if not row.required or path in said or path.startswith("sources."):
                continue  # one source's keys are its own
            on, values = row.when
            if not on or (said.get(on, self.default(on)) in values if values else any(way == on or way.startswith(f"{on}.") for way in said)):
                found.append((path, "must be said"))
        return found

    def default(self, path: str) -> Any:
        """What the parameter at *path* is where a record leaves it out."""
        row = self.params.get(path)
        return row.default if row is not None else None

    def ways(self, path: str) -> Tuple[Any, ...]:
        """The words the parameter at *path* may be, in their order."""
        return get_args(self.params[path].type)


_P, _R = RigParam, RigRole


def _where(kinds: Sequence[str], role: str, on: str = "up_ref", moves: bool = False) -> Dict[str, RigParam]:
    """The rows of a way told by *on*, by those of the *kinds* an op takes; *role*, what its
    source is there; *moves*, whether a plug or keys may stand for a number of it."""
    kind = f"{on}.kind"
    rows = {
        "axis": {"vector": _P(Three, "The way itself, in the scene.", moves=moves, required=True, when=(kind, ("axis",)))},
        "object": {},
        "object_axis": {"axis": _P(Three, f"The axis of the {role} that is the way.", moves=moves, required=True, when=(kind, ("object_axis",)))},
        "point": {"at": _P(Three, "The place in the scene the way goes to.", quantity="length", required=True, when=(kind, ("point",)))},
        "goal": {},
    }
    read = tuple(way for way in ("object", "object_axis") if way in kinds)
    return {
        kind: _P(Literal[tuple(kinds)], "What tells it: a way in the scene (axis), a node's place (object) or an axis of one (object_axis), a still place (point), the curve's own (normal), the turn of the goal (goal).", required=True, when=(on, ())),
        **{f"{on}.{name}": row for way, held in rows.items() if way in kinds for name, row in held.items()},
        **({f"{on}.role": _P(Literal[role], "The role of the node read.", required=True, when=(kind, read))} if read else {}),
    }


#: What each source that is a number, not a node, may say (``RigExpr``, ``MaExpr``).
_NUMBER = {
    "sources.plug": _P(str, "The plug read."),
    "sources.measure": _P(Literal["place", "distance", "arc_length", "parameter", "clock"], "What is measured, where no plug holds it: a parameter, where on its curve a transform/path stands its node, by its spans."),
    "sources.id": _P(str, "The node read."),
    "sources.to": _P(str, "The far end of a distance; of a length, the place of the curve (a transform/path's node) it runs to, none: its end."),
    "sources.space": _P(str, "The node it is measured in; none: the scene."),
    "sources.part": _P(str, "Which number of a place (RigGraph.PLACE_PARTS)."),
    "sources.order": _P(Literal["xyz", "yzx", "zxy", "xzy", "yxz", "zyx"], "The order a turn is told in.", "xyz"),
    "sources.pick": _P(Literal["wrapped", "near"], "Which spelling of a turn; none: RigExpr.TURN_PICKED."),
    "sources.half_turns": _P(Dict[str, int], "Which way an outer half turn of the angles so picked is told, forward (1) or back (-1), by its axis; none: RigExpr.half_turn."),
    "sources.frame": _P(List[float], "A matrix by rows the place is read through first; none: none."),
    "sources.within": _P(List[float], "A matrix by rows it stands in its node by; none: none."),
    "sources.keys": _P(Dict[str, Any], "A key curve (KeyCurve.to_dict) a word of the expression reads a number through: keyed(c, x)."),
    "sources.own": _P(bool, "Whether it stands where its own channels put it, before any constraint.", False),
}  # fmt: skip
#: A source that is a node, read whole.
_NODE = {"sources.id": _P(str, "The node read.")}
_WEIGHT = {"sources.weight": _P(float, "How much of it, next to the others.", 1.0, moves=True)}
#: A number no node of the scene holds, read where it is: its keys alone (``RigGraph.is_keyed``).
_KEYED = {"sources.weight": _P(float, "The number itself, keyed in time.", moves=True)}
#: How a constraint is taken in part, over what its node holds of its own (``RigGraph.MIXING``).
MIXING = {
    "blend": _P(float, "How much of it is taken, over what the node holds of its own. Said at 1 too: the node then keeps channels of its own beneath it.", moves=True),
    "blend_interp": _P(Literal["quaternion", "euler"], "How the two turns mix.", "quaternion", when=("blend", ())),
    "blend_whole.translate": _P(Axes, "The axes the constraint sets whole all the same.", when=("blend", ())),
    "blend_whole.rotate": _P(Axes, "The axes the constraint sets whole all the same.", when=("blend", ())),
    **{f"blend_axes.{channel}.{axis}": _P(float, "How much of this axis alone is taken, where not as much as of the rest.", moves=True, when=("blend", ())) for channel in ("translate", "rotate") for axis in "xyz"},
    "rest.translate": _P(Three, "Where its node stands with its weights at nothing, in the frame it hangs in.", quantity="length"),
    "rest.rotate": _P(Three, "How its node is turned there.", quantity="angle"),
    "rest.angles": _P(Three, "The rotates of its node that spell that turn, each as its channel holds it, where they are others than the turn's own: what mixes it angle by angle goes by them.", quantity="angle"),
    "blend_adds.translate": _P(Three, "What its node holds of its own is added to it, or, of a size, multiplied by it: where the node stands with nothing of either (of a size, nowhere). Said at zeros too.", quantity="length", when=("blend", ())),
    "blend_adds.rotate": _P(Three, "How its node is turned there.", quantity="angle", when=("blend", ())),
}  # fmt: skip
#: How what a node rides is taken so, or not at all: a path never lets go of it, and a rivet says itself where it rests.
_MIXED = {
    **{f"skip.{channel}": _P(Axes, "The axes it leaves the node's own.", ()) for channel in ("translate", "rotate")},
    **{path: said for path, said in MIXING.items() if not path.startswith("rest.")},
}
#: How a number of a node is set beneath what the node holds of its own there (``RigGraph.MIXING``).
_BENEATH = {
    "blend": _P(float, "How much of it is taken, beneath what the channel holds of its own. Said at 1 too: the node then keeps that channel of its own.", moves=True),
    "blend_adds": _P(float, "What the channel holds of its own is added to it, or, of a size, multiplied by it: what it holds with nothing of either.", when=("blend", ())),
}  # fmt: skip
#: What an IK of either kind says of its chain.
_CHAIN = {
    "tip": _P(Three, "Where the chain ends, in the axes of its last joint; none: at that joint.", quantity="length"),
    "effector": _P(str, "What its end is called; none: the app's own name.", ""),
    "blend": _P(float, "How much of the solve is taken. Said at 1 too: the joints then keep channels of their own beneath it.", moves=True),
    "blend_by": _P(Literal["joint", "goal"], "What a part of it mixes: each joint's turn, or where the goal is.", "joint", when=("blend", ())),
    "whole": _P(List[str], "For each joint, the axes nothing else sets, which hold the whole solve.", when=("blend", ())),
    "rank": _P(int, "Which it is of the solves that share its joints: a joint takes the last of them that is on at all, and none of the others.", 1),
}  # fmt: skip
#: What the turn of a joint is worked out in, where that is not what the joint itself hangs in.
_ASIDE = {"aside": _P(bool, "Whether its turn is worked out less the size of what its node hangs in, as for one that sets that aside; unsaid: as its node does.")}
#: Which way the turn it gives tells a half turn about an outer axis, where its angles are read one by one.
_HALVES = {f"half_turns.{axis}": _P(Literal[1, -1], "Which way an outer half turn of its own angles is told there, forward or back; none: RigExpr.half_turn.") for axis in "xyz"}
#: What is said of a mesh one goes by the normals of.
_FACES = {
    "locked": _P(bool, "Whether the normals of the mesh are its own to state.", False),
    "split": _P(Literal[0, 1, 2], "How a face of four is parted (RigGraph.RIVET_MESH).", 2),
    "normals": _P(Literal[0, 1, 2, 3], "How the faces about a point count in its normal.", 3),
}
_UP_AXIS = {"up_axis": _P(Three, "The axis held toward the up, in the node's own frame.", (0.0, 1.0, 0.0))}
_STACK = {
    "constraints": _P(List[Dict[str, Any]], "Each by its own app's words, in its order.", required=True),
    "sources.weight": _P(float, "What sets how much of a constraint is taken.", moves=True),
}  # fmt: skip
_ENDS = Literal["constant", "linear", "cycle", "cycle_offset", "oscillate"]
_TURN = ("translate", "rotate", "scale")
_OWN = _P(bool, "Whether that is where the node stands by its own channels, in what it hangs in, and not in the world.", False)

OPS: Dict[str, RigOp] = {
    "transform/blend": RigOp(
        "Places, turns or sizes a node by one or more others, weighed: a point, orient, parent or scale constraint.",
        {"space": _R("A node it follows.", None, 1)},
        {
            **_NODE, **_WEIGHT,
            "sources.offset.translate": _P(Three, "How far from it the node is held.", (0.0, 0.0, 0.0), "length", True),
            "sources.offset.rotate": _P(Three, "How it is turned from it.", (0.0, 0.0, 0.0), "angle", True),
            "sources.offset.scale": _P(Three, "How it is sized from it.", (1.0, 1.0, 1.0), moves=True),
            "sources.offset.order": _P(str, "The order that turn is told in.", "xyz"),
            "sources.offset.axes": _P(Three, "A still turn from the axes the offset is told in to the ones it plays along.", (0.0, 0.0, 0.0), "angle"),
            "sources.offset.past": _P(Three, "A still turn past the one that plays.", (0.0, 0.0, 0.0), "angle"),
            "sources.far": _P(bool, "Said where its turn may come to stand past half a turn from the first one's: whether it does now."),
            "sources.name": _P(str, "What its maker called what takes it, where that is not the record's own name."),
            "compose": _P(Literal["matrix", "independent"], "Whether the node is carried by each as one frame, or takes each channel by itself.", "independent"),
            "maintain_offset": _P(bool, "Whether it is held off what it follows; with no offset said, as far as it stands.", True),
            **{f"skip.{what}": _P(Axes, "The axes it leaves the node's own.", ()) for what in _TURN},
            "interp": _P(Literal["no_flip", "average", "shortest", "longest", "cache"], "How several turns mix.", "average"),
            **_ASIDE, **_HALVES,
            **MIXING,
            "rest.scale": _P(Three, "And its own size there.", (1.0, 1.0, 1.0)),
        },
        _TURN,
    ),
    "transform/aim": RigOp(
        "Turns a node so an axis of it points at its targets, or as they face or run, weighed, another held toward an up; with no up, the least it can.",
        {
            "target": _R("A node it points at.", None), "up": _R("What its up is told by."),
            "surface": _R("A mesh it points as, by how that faces where it comes nearest to the node.", None),
            "curve": _R("A curve it points along, by how that runs where it comes nearest to the node.", None),
        },
        {
            **_NODE, **_WEIGHT, **{f"sources.{word}": said for word, said in _FACES.items()}, "aim_axis": _P(Three, "The axis that points, in the node's own frame.", required=True, moves=True), "up_axis": _UP_AXIS["up_axis"]._replace(moves=True),
            **_where(("axis", "object", "object_axis", "point"), "up", moves=True),
            "up_ref.along": _P(Three, "The up where the node points along it; none: any.", when=("up_ref.kind", ("axis",))),
            "offset.rotate": _P(Three, "A turn past where it points.", (0.0, 0.0, 0.0), "angle", True),
            "offset.order": _P(str, "The order that turn is told in.", "xyz"),
            "offset.past": _P(Three, "A still turn past the one that plays; where one of its axes does, past them all, which are told before it.", (0.0, 0.0, 0.0), "angle"),
            "skip.rotate": _P(Axes, "The axes it leaves the node's own.", ()),
            **_ASIDE, **_HALVES,
            **{path: said for path, said in MIXING.items() if not path.startswith(("blend_whole.translate", "blend_axes.translate"))},
        },
        ("rotate",),
        one_of=("target", "surface", "curve"),
    ),
    "transform/ik": RigOp(
        "Bends a chain of joints so its end reaches a goal.",
        {"goal": _R("What the end reaches for.", 1, 1), "pole": _R("What the bend goes toward.", None)},
        {
            **_NODE, **_WEIGHT, **_CHAIN, **_where(("axis", "object_axis", "goal"), "pole", "pole_ref", True),
            "solver": _P(Literal["rotate_plane", "single_chain", "two_bone"], "Whether a pole holds the plane of the bend, or nothing does.", "rotate_plane"),
            "pole_name": _P(str, "What holds it to its pole is called; none: the app's own name.", ""),
            "twist": _P(float, "A turn of that plane about the way to the goal.", 0.0, "angle", True),
            "turns_end": _P(bool, "Whether the last joint it turns is turned as the goal is.", False),
            "hinged": _P(bool, "Whether its solver bends the chain about one hinge, whatever axes its joints turn about.", False),
            "fold_scale": _P(float, "How many times its longest bone the length is its solver tells how far by as the chain folds (MaIk.scale).", 1.0),
            "bend.*": _P(List, "How far each joint turns by how far the goal is (MaReach), where the solver of its app is no other's.", quantity="angle"),
            "pole_angle": _P(float, "The turn of the plane, where it moves.", None, "angle", True, when=("bend", ())),
            "constraints": _P(List[Dict[str, Any]], "The IK by its own app's words.", when=("bend", ())),
            "on": _P(str, "The joint that holds it, where that is not the last it turns.", when=("bend", ())),
        },
        ("rotate", "scale"),
    ),
    "transform/spline_ik": RigOp(
        "Lays a chain of joints along a curve.",
        {
            "curve": _R("What it lies along.", 1, 1), "handle": _R("The node its solver holds at its end, where one says more than the chain."),
            "up_start": _R("What the up of its start is told by."), "up_end": _R("What the up of its end is told by."),
        },
        {
            **_NODE, **_CHAIN, "aim_axis": _P(Three, "The axis that goes along it, in each joint's own frame.", required=True, when=("up_ref", ())), **_UP_AXIS,
            **_where(("axis", "object", "object_axis", "relative", "matrix"), "up_start"),
            "up_ref.end.role": _P(Literal["up_end"], "The role of the node the up of its end is read from.", when=("up_ref.kind", ("object", "object_axis"))),
            "up_ref.end.axis": _P(Three, "The axis of that node.", when=("up_ref.kind", ("object_axis",))),
            "up_ref.end.vector": _P(Three, "The up of its end.", when=("up_ref.kind", ("axis",))),
            "up_axis_closest": _P(bool, "Whether that axis is held by its nearer sign.", False, when=("up_ref", ())),
            "root_on_curve": _P(bool, "Whether it starts at the start of the curve, not where its first joint stands.", True),
            "carried": _P(bool, "Whether it lies as the curve's own points do, wherever the curve stands, from where its first joint stands by its own place.", False),
            "twist.distribution": _P(Literal["linear", "start_end", "ramp", "texture"], "How the twist goes along it: evenly, evenly past the first joint, or by a ramp.", "linear"),
            "twist.roll": _P(float, "A turn every joint takes.", 0.0, "angle", True),
            "twist.start": _P(float, "The twist at its start.", 0.0, "angle", True),
            "twist.end": _P(float, "The twist at its end.", 0.0, "angle", True),
            "twist.turns": _P(List[float], "What the ramp says at each joint.", required=True, when=("twist.distribution", ("ramp",))),
            "twist.scale": _P(float, "What each of those is times.", None, "angle", True, True, ("twist.distribution", ("ramp",))),
            "stretch.enabled": _P(bool, "Whether its joints are sized to run the whole curve.", False),
            "stretch.mode": _P(Literal["arc_length"], "By what: the length of the curve.", "arc_length"),
            "stretch.shares": _P(List[float], "How far along the curve each joint stands; none: by the lengths of its bones."),
            "stretch.side": _P(float, "The power of its size its other two axes take.", 0.0),
            "constraints": _P(List[Dict[str, Any]], "What lays it by its own app's words, beyond where it is.", ()),
        },
        ("rotate", "translate", "scale"),
    ),
    "transform/path": RigOp(
        "Stands a node at a place along a curve, turned along it or not.",
        {"curve": _R("What it runs along.", 1, 1), "up": _R("What its up is told by."), "near": _R("What the nearest place is nearest to.")},
        {
            **_NODE,
            "kind": _P(Literal["path", "point", "nearest"], "What stands it there (RigGraph.PLACED): what runs along it, a point of it, none past its ends, or the point of it nearest to a node.", "path"),
            "u": _P(float, "How far along: a share of its length, or by its spans.", moves=True, required=True, when=("kind", ("path", "point"))),
            "local": _P(bool, "Whether the curve is read as it lies in its own space, as if that were the scene's.", False, when=("kind", ("point", "nearest"))),
            "percent": _P(bool, "Whether u is a share of all its spans count, from the first to the last.", False, when=("kind", ("point",))),
            "parametric": _P(List[float], "Where each span begins, and the last ends: u counts by them; none: u is a share of the length."),
            "follow": _P(bool, "Whether it turns along the curve.", True), "own": _OWN,
            "front_axis": _P(Three, "The axis that goes along it, in the node's own frame.", (1.0, 0.0, 0.0), when=("follow", (True,))),
            "up_axis": _UP_AXIS["up_axis"]._replace(when=("follow", (True,))),
            **_where(("axis", "object", "object_axis", "point", "normal"), "up"),
            "bank.scale": _P(float, "How much it leans into a bend.", moves=True, required=True, when=("bank", ())),
            "bank.limit": _P(float, "The most it leans.", None, "angle", True, True, ("bank", ())),
            **{f"twist.{way}": _P(float, f"A turn about its {way} axis.", 0.0, "angle", True) for way in ("front", "up", "side")},
            "twist.roll": _P(float, "A turn about the way it runs, where that is no one turn by where along it is (its way bends as it plays).", 0.0, "angle", True, when=("follow", (True,))),
            "twist.along": _P(List[List[float]], "A turn about the way it runs, by where along it is: a share of its length and the turn there, each.", (), "angle", when=("follow", (True,))),
            "laps": _P(bool, "Whether past an end of a closed way it goes round again; else it stands at that end.", False),
            "beyond": _P(List[Three], "How it goes on past the start, and past the end, of an open way: as far along the axes the path is told in, for each whole length of the way; none: it stands at that end.", (), "length"),
            "constraints": _P(List[Dict[str, Any]], "What runs it by its own app's words, beyond where it is.", ()),
            **_HALVES, **_MIXED,
        },
        ("translate", "rotate", "world"),
    ),
    "transform/rivet": RigOp(
        "Holds a node at a place of a mesh's map, or at the mean of several, weighed.",
        {"surface": _R("A mesh it rides; the first whose place is off its map ends the row.", None, 1)},
        {
            **_NODE, **_WEIGHT, "kind": _P(Literal["follicle", "constraint"], "Whose axes it stands by (RigGraph.RIVETS).", required=True),
            "sources.u": _P(float, "The place along U.", moves=True, required=True), "sources.v": _P(float, "The place along V.", moves=True, required=True),
            "sources.map": _P(str, "The map; none: the mesh's first.", ""),
            **{f"sources.{word}": said for word, said in _FACES.items()},
            "flip": _P(bool, "Whether it stands by the other side.", False),
            "own": _OWN,
            "offset.translate": _P(Three, "How far off it the node stands.", (0.0, 0.0, 0.0), "length"),
            "offset.rotate": _P(Three, "How it is turned from it.", (0.0, 0.0, 0.0), "angle"),
            "rest.translate": _P(Three, "Where a constraint stands it, in the frame it hangs in, with nothing to hold it by: the weights at none, or the first place off its map.", (0.0, 0.0, 0.0), "length"),
            "rest.rotate": _P(Three, "How it is turned there.", (0.0, 0.0, 0.0), "angle"),
            "rest.angles": MIXING["rest.angles"],
            **_HALVES, **_MIXED,
        },
        ("translate", "rotate"),
    ),
    "transform/surface": RigOp(
        "Lays a node on the nearest point of a mesh or a curve.",
        {"surface": _R("The mesh."), "curve": _R("The curve, whose nearest point is found in the world, where a mesh's is in its own space.")},
        {**_NODE, **_WEIGHT, "walks": _P(bool, "Whether its source counts it from where it last stood, as no channel sets its place.", False), "by_axis": _P(Axes, "The axes of its own place it is laid along, one after another, over what stands still; none: whole.", ())},
        ("translate",),
        one_of=("surface", "curve"),
    ),
    "transform/matrix": RigOp(
        "Gives a node the matrix a product of others comes to (RigMatrix).",
        {"*": _R("A name of the expression: a node by its world, or a number it reads.", None)},
        {**_NUMBER, **_WEIGHT, "expr": _P(str, "The product.", required=True), "constants": _P(List[List[float]], "The matrices it names k0, k1, by rows.", ())},
        ("offset_parent", "world", "translate", "rotate", "scale", "shear"),
    ),
    "transform/stack": RigOp(
        "Stands a node where another app's constraints do, by the program of what they compute.",
        {"*": _R("An input of the program, or what a constraint names.", None)},
        {**_NUMBER, **_STACK, "program": _P(str, "What they compute (RigProgram), its outputs the matrix; none: what the app that has them does.")},
        ("offset_parent",),
    ),
    "transform/character": RigOp(
        "Solves a whole body: a HumanIK character.",
        {"joint": _R("A joint it names and does not move.", None), "control": _R("A control of its rig.", None), "effector": _R("An effector of its rig.", None)},
        {
            **_NODE, "sources.part": _P(str, "The word it names the role of that node by.", required=True),
            "name": _P(str, "What it is called.", "Character"),
            "definition.*": _P(Any, "What it holds of its own, by its own words."),
            "settings.*": _P(Any, "What its solver is set to, by its own words."),
            "keying": _P(bool, "Whether its controls are in its keying groups.", False),
            "solves": _P(List[Dict[str, Any]], "Each part it solves as a program, for an app with no solver of it.", (), moves=True),
        },
        _TURN,
    ),
    "channel/linear": RigOp(
        "Sets a number to another, times a scale, plus an offset.",
        {"*": _R("The number read.", 1, 1)},
        {**_NUMBER, **_KEYED, "scale": _P(float, "What it is times.", 1.0), "offset": _P(float, "What is added to it.", 0.0), **_BENEATH},
    ),
    "channel/curve": RigOp(
        "Sets a number by a curve over another: a driven key.",
        {"*": _R("The number read.", 1, 1)},
        {
            **_NUMBER, "points": _P(List[List[float]], "Each key: where it is, its value and, where they are said, its two slopes.", required=True),
            "interp": _P(Literal["linear", "bezier"], "How it goes between them.", required=True),
            "pre": _P(_ENDS, "What it does before the first.", "constant"), "post": _P(_ENDS, "What it does after the last.", "constant"),
            **_BENEATH,
        },
    ),
    "channel/expr": RigOp(
        "Sets a number by an expression of others (EXPR_MEANS).",
        {"*": _R("A name of the expression.", None)},
        {**_NUMBER, **_KEYED, "expr": _P(str, "The expression.", required=True), **_BENEATH},
    ),
    "channel/program": RigOp(
        "Sets the outputs of a node that computes (RigProgram).",
        {"*": _R("An input of the program, I0 and on.", None)},
        {**_NUMBER, **_KEYED, "sources.keyed": _P(Dict[str, Any], "The key curve (KeyCurve.to_dict) the input is read through: a driven key before it, or between two programs."), "program": _P(str, "What it computes.", required=True), "tables": _P(List[Dict[str, Any]], "The curves it looks up.", ())},
    ),
    "points/skin": RigOp(
        "Moves the points of a shape by joints. A mesh's travels with it; a curve's is all here.",
        {"influence": _R("A joint that moves some of it.", None, 1)},
        {
            **_NODE, "geometry": _P(Literal["mesh", "curve", "surface", "lattice"], "What it moves the points of.", "mesh"),
            "weights": _P(List[List[float]], "How much of each joint, by point.", when=("geometry", ("curve",))),
            "bind": _P(List[List[float]], "The matrix each joint was bound by, undone, by rows.", when=("geometry", ("curve",))),
            "rest_points": _P(List[List[float]], "Where each point rests.", quantity="length", when=("geometry", ("curve",))),
            "geom_matrix": _P(List[float], "Where the shape stood when it was bound, by rows.", when=("geometry", ("curve",))),
            "method": _P(Literal["classicLinear", "dualQuaternion", "weightBlended"], "How the joints mix.", "classicLinear", when=("geometry", ("curve",))),
            "blends": _P(List[float], "How much of dual quaternions each point takes, the rest the weighted sum.", when=("method", ("weightBlended",))),
            "clusters": _P(List[Dict[str, Any]], "What each joint is of, where clusters move it: its name, and whether it is a locator too. A point none holds stays.", (), when=("geometry", ("curve",))),
        },
        (),
    ),
    "idle/stack": RigOp(
        "Constraints kept on a node that they do not move.",
        {"*": _R("What a constraint names.", None)},
        {**_NODE, **_STACK},
        (),
    ),
    "opaque/opaque": RigOp(
        "Something that moves its nodes and that the graph has no word for: they are baked.",
        params={
            **{f"origin.{word}": _P(str, help_, required=True) for word, help_ in (("app", "The app it is of."), ("node_type", "What it is there."), ("node", "Its name there."))},
            "why": _P(str, "What of it the graph has no word for, where its reader knows."),
            "unread": _P(str, "The reader's own fault, where one left it unread: it costs what sets the same as it does, and the rest of its rig is built."),
        },
    ),
}  # fmt: skip

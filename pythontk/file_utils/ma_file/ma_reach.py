# !/usr/bin/python
# coding=utf-8
"""An IK chain as another app's own solver bends it, in Maya's nodes (schema 15.64).

Maya's solvers bend a chain their own way. One another app bends by nothing but how far its
goal is (an ``ik`` record's ``bend``) needs none of them: an aim constraint turns the first
joint to the goal, its up toward the pole, and driven keys over the goal's distance say the
rest: the turn past that aim (the constraint's ``offset``), and each later joint's own. The
goal and the pole lead it as they lead a handle, nothing is baked, and Maya plays it alike
however it evaluates (measured in 2025: DG, serial and parallel). A part of the solve is a
``pairBlend`` a joint, all on the one share. Where the pole lets go, the aim takes no up at all
(its *World Up Type*, switched): the least turn from how the chain starts, as an IK no pole
holds turns.

One class holds the form's two halves, how it is built and how it is read, so neither can
drift from the other.
"""
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr
from pythontk.core_utils.engines.rig_graph.rig_model import RigRefusal
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_math import MaMatrix


class MaReach:
    """The nodes of a chain bent by its goal's distance: made for a rig's builder
    (:meth:`build`), read back for its reader (:meth:`read`)."""

    #: What the aim constraint calls the angle its up is turned by, where that moves (degrees).
    DIAL = "poleAngle"
    #: What it calls whether the pole holds the chain, where that is switched.
    POLED = "poleHolds"
    #: The driven keys that say a turn, and a size.
    TURNS, SIZES = "animCurveUA", "animCurveUU"

    # ------------------------------------------------------------------ built
    @classmethod
    def build(cls, rig: Any, record: Any, params: Mapping[str, Any]) -> None:
        """Bend the chain of *record*, an ``ik`` that states its ``bend``, as *rig*
        (``MaRigBuilder``) holds its nodes.

        Raises:
            RigRefusal: A node it names is not in the file, or its first turns about a pivot.
        """
        ma, bend = rig.scene, params["bend"]
        goal, pole = (rig._require(rig._source(record, role)["id"]) for role in ("goal", "pole"))
        joints = [rig._require(node_id) for node_id in record.target["chain"]]
        first, after = joints[0], joints[1:]
        if any(any(rig.values.three(first, name)) for name in ("rotatePivot", "rotatePivotTranslate")):
            raise RigRefusal(f"{first.name} turns about a pivot, not where it stands")
        keyed = rig._keyed(first, "rotate")
        own = {attr: rig.values.source(node, attr) for node, attr in keyed}
        rig._free(*keyed, *(end for joint in after for end in rig._keyed(joint, "rotate")))
        starts = [rig.channels.own_place(joint) for joint in joints]
        if "blend" not in params:  # where the other app's solver starts from
            for joint, start in zip(joints, starts):
                if start is not None:
                    rig._three(joint, "pa", start[1])
        held, start = rig._source(record, "pole").get("weight", 1.0), None
        if held != 1.0:  # by what it is turned from where nothing holds it, kept with the joint
            rig._three(first, "pa", starts[0][1] if starts[0] is not None else [math.degrees(v) for v in rig.values.three(first, "rotate")])
            start = cls._start(rig.values.three(first, "preferredAngle"), rig.values.three(first, "jointOrient"), rig._order(first))
        made = rig._constraint("aimConstraint", first, [(goal, 1.0)], name=record.name)
        cls._aimed(rig, record, params, made, first, pole, start)
        if start is not None:
            cls._let_go(rig, record, made, held)
        if starts[0] is not None:
            rig._three(made, "rsrr", starts[0][1])
        past = [[math.radians(v) for v in rig._between(first, first, {"rotate": turn})] for turn in bend["turns"][0]]
        past = cls._near(past if start is None else [cls._after(turn, start, rig._order(first)) for turn in past], rig._order(first))
        still = len(bend["reach"]) == 1  # one bone, which the goal's distance bends no way
        span = None if still else cls._span(rig, first, goal)
        reach = [float(v) * cls._unit(rig, first) for v in bend["reach"]]
        if still:
            rig._three(made, "o", list(map(math.degrees, past[0])))
        for axis, told in zip("XYZ", zip(*past)) if not still else ():
            ma.wire(cls._curve(rig, cls.TURNS, f"{first.name}_reach{axis}", span, reach, map(math.degrees, told)), "o", made, f"o{axis.lower()}")
        share = None
        if "blend" in params:
            rig._mixes(record, first, made, params, own)
            share = rig.values.source(rig.values.source(first, "rotateX")[0], "weight")
        for joint, start, turns in zip(after, starts[1:], bend["turns"][1:]):
            cls._turned(rig, joint, start, span, reach, turns, share)
        for node_id, joint, sizes in zip(record.target["chain"], joints, bend.get("sizes") or ()):
            cls._sized(rig, node_id, joint, span, reach, sizes, share)
        cls.keep(rig, made, params)
        rig.values.forget(wires=True)

    @staticmethod
    def keep(rig: Any, node: Any, params: Mapping[str, Any]) -> None:
        """Have *node*, what *rig* made of an IK, keep what *params* says of it by its own app's
        words (``constraints``) and which joint it was ``on``: :meth:`kept` reads them back."""
        if params.get("constraints"):
            rig.scene.give(node, MaEval.STACK, json.dumps(params["constraints"], separators=(",", ":")))
        if params.get("on"):
            rig.scene.link(node, MaEval.KEPT_ON, {0: rig._require(params["on"])})

    @staticmethod
    def _start(rotate: Sequence[float], orient: Sequence[float], order: int) -> List[float]:
        """How a joint its own channels turn by *rotate* (in *order*, its *orient* after) stands
        in the frame it hangs in. An aim with no up turns its node the least it can from that
        frame's own axes; so a chain a pole may let go of is told in those, not in its first
        joint's: its axes as they start, its offset with that start after."""
        return MaMatrix.mul(MaMatrix.rotation(rotate, order), MaMatrix.rotation(orient))

    @staticmethod
    def _after(turn: Sequence[float], more: Sequence[float], order: int) -> Sequence[float]:
        """The angles of *turn* (radians, in *order*) with the turn *more* after it."""
        return MaMatrix.euler(MaMatrix.mul(MaMatrix.rotation(turn, order), more), order)

    @classmethod
    def _let_go(cls, rig: Any, record: Any, made: Any, held: Any) -> None:
        """Have the aim *made* point its up at the pole where *held*, a number of the
        constraint's own (:attr:`POLED`), is above nothing, and take none elsewhere."""
        ma = rig.scene
        ma.give(made, cls.POLED, 1.0)
        rig._dial(record, made, cls.POLED, held)
        picks = rig._make("condition", f"{made.name}_{cls.POLED}")
        ma.wire(made, cls.POLED, picks, "ft")
        for plug, number in (("op", 2), ("ctr", 1.0), ("cfr", 4.0)):  # above nothing: an object's; else none
            ma.put(picks, plug, number)
        ma.wire(picks, "ocr", made, "wut")

    @classmethod
    def _aimed(cls, rig: Any, record: Any, params: Mapping[str, Any], made: Any, first: Any, pole: Any, start: Optional[Sequence[float]] = None) -> None:
        """Point *made*, the aim constraint of *first*, its up toward *pole*: turned between two
        ways by an angle of the constraint's own where that moves (:attr:`DIAL`). *start*: how
        the joint starts, where its axes are told by that (:meth:`_start`)."""
        ma, bend = rig.scene, params["bend"]
        aim, *ways = [rig._turns(first, way) for way in (bend["aim"], *bend["up"])]
        if start is not None:
            aim, *ways = [list(MaMatrix.vector(way, start)) for way in (aim, *ways)]
        rig._three(made, "a", aim)
        rig._three(made, "u", ways[0])
        ma.put(made, "wut", 1)
        ma.wire(*rig._stands_at(pole), made, "wum")
        if params.get("pole_angle") is None or len(ways) < 2:
            return
        ma.give(made, cls.DIAL, 0.0)
        rig._dial(record, made, cls.DIAL, params["pole_angle"], scale=rig._degrees)
        for axis, (a, b) in zip("XYZ", zip(*ways)):
            said = f"cos(a * {math.pi / 180.0!r}) * {a!r} + sin(a * {math.pi / 180.0!r}) * {b!r}"
            rig._give(rig._expression(said, {"a": (made, cls.DIAL)}, f"{made.name}_upVector{axis}"), made, f"upVector{axis}")

    @staticmethod
    def _span(rig: Any, first: Any, goal: Any) -> Any:
        """A ``distanceBetween`` of *first* and *goal* in the frame *first* hangs in: by its
        channels, as its own world waits on the solve."""
        there = rig._product(f"{first.name}_reach_multMatrix1", [(goal, "wm"), (first, "pim")])
        span = rig._make("distanceBetween", f"{first.name}_reach1")
        for out, into in (((there, "o"), "im2"), ((goal, "rp"), "p2"), ((first, "t"), "p1")):
            rig.scene.wire(*out, span, into)
        return span

    @staticmethod
    def _unit(rig: Any, first: Any) -> float:
        """What a length the graph tells in the frame *first* hangs in is there in the file."""
        return math.dist(rig._hung(first, (1.0, 0.0, 0.0)), rig._hung(first, (0.0, 0.0, 0.0)))

    @staticmethod
    def _near(turns: Sequence[Sequence[float]], order: int) -> List[Sequence[float]]:
        """*turns*, angles in *order*, each spelled as near the one before as it can be."""
        out: List[Sequence[float]] = []
        for turn in turns:
            out.append(MaMatrix.nearest(turn, out[-1] if out else (0.0, 0.0, 0.0), order))
        return out

    @staticmethod
    def _curve(rig: Any, kind: str, name: str, span: Any, reach: Sequence[float], values: Any) -> Any:
        """The driven keys that give *values* over the distance *span* says, straight between
        two and held past either end; where a run of them is one number, by its ends."""
        curve, keys = rig._make(kind, f"{name}1"), list(zip(reach, map(float, values)))
        keys = [key for at, key in enumerate(keys) if at in (0, len(keys) - 1) or not keys[at - 1][1] == key[1] == keys[at + 1][1]]
        rig.scene.say(curve, 'setAttr ".tan" 2', 'setAttr ".wgt" no')
        rig.scene.run(curve, "ktv[]", [repr(v) for key in keys for v in key], 2)
        rig.scene.wire(span, "d", curve, "i")
        return curve

    @classmethod
    def _turned(cls, rig: Any, joint: Any, start: Any, span: Any, reach: Sequence[float], turns: Sequence[Sequence[float]], share: Any) -> None:
        """Turn *joint* as *turns* says, each from the frame it hangs in; a *share* of it, where
        the chain takes one, over the turn its own channels hold (*start*)."""
        ma = rig.scene
        stated = [math.degrees(v) for v in rig.values.three(joint, "rotate")] if start is None else start[1]
        told = cls._near([rig._left_at(joint, {"rotate": turn})[1] for turn in turns], rig._order(joint))
        mix = None
        if share is not None:
            mix = rig._make("pairBlend", "pairBlend1")
            ma.wire(joint, "ro", mix, "ro")
            ma.put(mix, "ri", 1)
            for axis in "xyz":
                ma.put(mix, f"t{axis}m", 2)
            ma.wire(*share, mix, "w")
        for axis, angles, stands in zip("XYZ", zip(*told), stated):
            curve = cls._curve(rig, cls.TURNS, f"{joint.name}_reach{axis}", span, reach, map(math.degrees, angles))
            if mix is None:
                rig._drive((curve, "o"), joint, f"r{axis.lower()}")
                continue
            if stands:
                ma.put(mix, f"inRotate{axis}1", float(stands))
            ma.wire(curve, "o", mix, f"inRotate{axis}2")
            rig._drive((mix, f"outRotate{axis}"), joint, f"r{axis.lower()}")

    @classmethod
    def _sized(cls, rig: Any, node_id: str, joint: Any, span: Any, reach: Sequence[float], sizes: Sequence[float], share: Any) -> None:
        """Size *joint*, *node_id* in the graph, as *sizes* says, a *share* of it over its own:
        one curve for the axes the file holds alike."""
        ma, curves = rig.scene, {}
        for axis in "xyz":
            _node, attr, by, plus = rig._held(f"{node_id}.scale.{axis}")
            if (by, plus) not in curves:
                out = cls._curve(rig, cls.SIZES, f"{joint.name}_reachSize", span, reach, (size * by + plus for size in sizes)), "o"
                if share is not None:
                    mix = rig._make("blendTwoAttr", f"{joint.name}_reachSize_blendTwoAttr1")
                    ma.put(mix, "i[0]", by + plus)
                    ma.wire(*out, mix, "i[1]")
                    ma.wire(*share, mix, "ab")
                    out = mix, "o"
                curves[by, plus] = out
            rig._drive(curves[by, plus], joint, attr)

    # ------------------------------------------------------------------ read back
    @classmethod
    def read(cls, rig: Any, constraint: Any) -> bool:
        """State the chain the aim *constraint* leads by driven keys (:meth:`build`) as the one
        ``ik`` record it is, all its nodes with it, for *rig* (``MaRigReading``). False, and
        nothing stated, where it is any other aim, or its nodes were wired otherwise since."""
        scene, words = rig.scene, rig.scene.values.constraints_of(constraint)
        first, targets = rig._driven_by(constraint), rig._targets(constraint)
        pole, between = rig._standing(constraint) if words else (None, [])
        parts = cls._parts(scene, constraint, first) if words and words[0].get("type") == "IK" and first is not None and pole is not None and len(targets) == 1 else None
        if parts is None or rig._works(constraint) != 1.0:
            return False
        joints, turned, sized, nodes = parts
        try:
            mixed = rig._mixed(constraint, ["rotate"])
        except RigRefusal:
            return False
        reach = sorted({x for curves in (*turned, *sized) for curve in curves for x, *_rest in scene.keys(curve)}) or [0.0]
        told = [[cls._at(scene.keys(curve), reach) for curve in curves] for curves in turned] or [[[float(v)] for v in scene.get(constraint, "offset")]]
        past, holds = [list(turn) for turn in zip(*told[0])], []
        back = MaMatrix.inverse(scene.turn(first, "rotateAxis"))
        if scene.declared(constraint, cls.POLED):  # told by how the chain starts
            by, order = scene.source(constraint, "worldUpType"), int(scene.get(first, "rotateOrder"))
            start = MaMatrix.inverse(cls._start(*([math.radians(float(v)) for v in scene.get(first, name)] for name in ("preferredAngle", "jointOrient")), order))
            past = [[math.degrees(v) for v in cls._after([math.radians(v) for v in turn], start, order)] for turn in past]
            back, holds = MaMatrix.mul(start, back), [by[0]] if by else []
        turns = [cls._stated(scene, constraint, first, past)]
        turns += [cls._stated(scene, None, joint, zip(*angles)) for joint, angles in zip(joints[1:], told[1:])]
        params: Dict[str, Any] = {"solver": "rotate_plane", **mixed}
        ways, dials = cls._ways(rig, constraint)
        params["bend"] = {
            "aim": list(MaMatrix.vector(scene.get(constraint, "aimVector"), back)),
            "up": [list(MaMatrix.vector(way, back)) for way in ways],
            "reach": reach,
            "turns": turns,
            **({"sizes": [cls._at(scene.keys(curves[0]), reach) for curves in sized]} if sized else {}),
        }
        own = (*nodes, *between, *dials, *holds)
        if dials:
            params["pole_angle"] = rig._shared(constraint, cls.DIAL, own)
        params.update(cls.kept(rig, constraint))
        target = {"chain": [rig._add(joint) for joint in joints], "channels": ["rotate", *(["scale"] if sized else [])]}
        held = {"weight": rig._shared(constraint, cls.POLED, own)} if holds else {}
        sources = [{"id": rig._add(targets[0][1]), "role": "goal"}, {"id": pole, "role": "pole", **held}]
        served = [rig._from(node) for node in own]
        rig._fits.update(served)
        rig._emit("transform", "ik", target, sources, params, [rig._from(constraint), *served], rig._constraint_named(constraint, first, sources[:1], {}))
        return True

    @classmethod
    def bends(cls, values: MaEval, joint: Any) -> bool:
        """Whether *joint* is one of a chain another app's IK was made of (:meth:`build`): what
        turns it is told by the distance the chain's aim constraint goes by."""
        fed = values.source(joint, "rotateX")
        for kind, attr in (("pairBlend", "inRotateX2"), ("aimConstraint", "offsetX")):
            if fed is not None and fed[0].type == kind:
                fed = values.source(fed[0], attr)
        span = values.source(fed[0], "input") if fed is not None and fed[0].type == cls.TURNS else None
        if span is None or span[0].type != "distanceBetween":
            return False
        nodes = values.scene.nodes
        led = (nodes[uid] for told, _into in span[0].outs.get("distance", ()) for uid, into in nodes[told].outs.get("output", ()) if into == "offsetX")
        return any(MaEval.STACK in node.added for node in led)

    @staticmethod
    def kept(rig: Any, node: Any) -> Dict[str, Any]:
        """What *node* keeps of the IK another app made it of (:meth:`keep`), as a record's params."""
        words, scene = rig.scene.values.constraints_of(node), rig.scene
        on = scene.source(node, MaEval.KEPT_ON) if words and scene.declared(node, MaEval.KEPT_ON) else None
        return {**({"constraints": words} if words else {}), **({"on": rig._add(on[0])} if on is not None else {})}

    @classmethod
    def _parts(cls, scene: Any, constraint: Any, first: Any) -> Optional[Tuple[List[Any], List[List[Any]], List[List[Any]], List[Any]]]:
        """``(the joints, first to last; the curves that turn each, one an axis; those that size
        each, or none; all the nodes besides the constraint)`` of the chain it leads, by what
        reads the distance its ``offset`` does; the one joint alone, turned by no curve, where
        nothing drives it; ``None`` where that is no such chain."""
        past = [scene.source(constraint, f"offset{axis}") for axis in "XYZ"]
        if not any(past):
            return [first], [], [], []
        if not all(end and scene.type(end[0]) == cls.TURNS for end in past):
            return None
        spans = [scene.source(end[0], "input") for end in past]
        if not all(end and scene.type(end[0]) == "distanceBetween" and end[0] == spans[0][0] for end in spans):
            return None
        span = spans[0][0]
        there = scene.source(span, "inMatrix2")
        nodes = [*([there[0]] if there else []), span]
        turned: Dict[str, Dict[str, Any]] = {scene.path(first): {f"rotate{axis}": end[0] for axis, end in zip("XYZ", past)}}
        joints, sized = {scene.path(first): first}, {}
        for curve, _attr in scene.outs(span).get("distance", ()):
            nodes.append(curve)
            for there, attr in scene.outs(curve).get("output", ()):
                ends = [(there, attr)]
                if scene.type(there) == "pairBlend" and attr.startswith("inRotate") and attr.endswith("2"):
                    ends = scene.outs(there).get(f"outRotate{attr[8]}", ())
                elif scene.type(there) == "blendTwoAttr" and attr == "input[1]":
                    ends = scene.outs(there).get("output", ())
                nodes += [there] if ends and ends[0][0] != there else []
                for joint, into in ends:
                    if joint == constraint:
                        continue
                    if not scene.is_a(joint, "transform") or into[:-1] not in ("rotate", "scale"):
                        return None
                    path = scene.path(joint)
                    joints[path] = joint
                    (turned if into[:-1] == "rotate" else sized).setdefault(path, {})[into] = curve
        chain, left = [first], [path for path in joints if path != scene.path(first)]
        while left:
            path = next((path for path in left if scene.above(joints[path]) == chain[-1]), None)
            if path is None:
                return None
            left.remove(path)
            chain.append(joints[path])
        paths = [scene.path(joint) for joint in chain]
        if any(len(turned.get(path, ())) != 3 for path in paths) or sized and any(len(sized.get(path, ())) != 3 for path in paths):
            return None
        rows = [[[held[path][f"{what}{axis}"] for axis in "XYZ"] for path in paths] if held else [] for held, what in ((turned, "rotate"), (sized, "scale"))]
        return chain, rows[0], rows[1], [node for at, node in enumerate(nodes) if node not in nodes[:at]]

    @staticmethod
    def _at(keys: Sequence[Sequence[float]], reach: Sequence[float]) -> List[float]:
        """What straight driven *keys* give at each of *reach*, rising."""
        out, at = [], 0
        for place in reach:
            while at < len(keys) - 1 and keys[at + 1][0] <= place:
                at += 1
            (x, y), (far, value) = keys[at][:2], keys[min(at + 1, len(keys) - 1)][:2]
            out.append(y if place <= x or far <= x else y + (value - y) * (place - x) / (far - x))
        return out

    @staticmethod
    def _stated(scene: Any, constraint: Any, joint: Any, turns: Any) -> List[List[float]]:
        """The angles *turns* (degrees) of *joint*'s channels as the graph states each: from the
        frame it hangs in; of the *constraint*'s offset, past its aim about *joint*'s own axes."""
        about = scene.turn(joint, "rotateAxis")
        order = int(scene.get(joint, "rotateOrder"))
        if constraint is not None:
            after = MaMatrix.inverse(about)
        else:
            after = scene.turn(joint, "jointOrient") if scene.is_a(joint, "joint") else MaMatrix.IDENTITY
        out: List[Sequence[float]] = []
        for turn in turns:
            angles = MaMatrix.euler(MaMatrix.product(about, MaMatrix.rotation([math.radians(v) for v in turn], order), after))
            out.append(MaMatrix.nearest(angles, out[-1] if out else (0.0, 0.0, 0.0)))
        return [[math.degrees(v) for v in angles] for angles in out]

    @classmethod
    def _ways(cls, rig: Any, constraint: Any) -> Tuple[List[Sequence[float]], List[Any]]:
        """``(the up vector of *constraint*, or the two its dial turns it between; the
        expressions that do)``."""
        scene, fed = rig.scene, [rig.scene.source(constraint, f"upVector{axis}") for axis in "XYZ"]
        said = [rig.told_as(end) for end in fed]
        if not all(said) or not scene.declared(constraint, cls.DIAL):
            return [scene.get(constraint, "upVector")], []
        rows = [RigExpr.value(expr, dict.fromkeys(RigExpr.names(expr), angle)) for angle in (0.0, 90.0) for expr in said]
        return [rows[:3], rows[3:]], [end[0] for end in fed]

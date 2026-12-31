# !/usr/bin/python
# coding=utf-8
"""A Maya scene as its readers ask after it, answered from a ``.ma``'s text."""

import bisect
import copy
import functools
import math
import re
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

from pythontk.core_utils.handoff.scene_unit import SceneColors, SceneImage, SceneUnit
from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_layers import MaLayers
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_nurbs_surface import MaNurbsSurface
from pythontk.file_utils.ma_file.ma_ramp import MaRamp
from pythontk.file_utils.ma_file.ma_rivets import MaRivet
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaSkin
from pythontk.file_utils.ma_file.ma_text import MaNode, MaNodeTypes, MaText
from pythontk.file_utils.usd.layers import UsdLayers
from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.key_curve import KeyCurve
from pythontk.str_utils._str_utils import StrUtils
from pythontk.vid_utils._vid_utils import VidUtils

#: A node as the scene hands it out: a reader compares it and gives it back, no more.
Node = Any
#: A node and one of its attributes: its long name, an array's element with its index.
End = Tuple[Node, str]


class MaTextScene:
    """The nodes of a Maya scene and what they hold, by the text *scene* that states them, worked
    out by *values*. Lengths are in centimeters and angles in degrees, whatever the scene is
    worked in (``MaEval.TOLD``), and times in frames; a matrix is told as Maya holds it.

    Example:
        >>> MaRigReading(MaTextScene(MaText.load("O:/rig.ma"))).graph()["records"]
    """

    #: The units a scene of Maya's is worked in.
    LINEAR = SceneUnit("cm", frozenset(MathUtils.LENGTH_UNIT_FACTORS))
    ANGULAR = SceneUnit("deg", frozenset(("deg", "rad")))
    #: The size of the image a scene of Maya's is rendered at.
    IMAGE = SceneImage("960x540")
    #: What Maya names an attribute's type, where the table has another word.
    KINDS = {"distance": "doubleLinear", "angle": "doubleAngle", "Boolean": "bool", "Int": "long", "Long": "long", "compound": "TdataCompound"}
    WHOLE = frozenset(("enum", "Int", "Long", "Short", "Byte", "Char"))
    FORMS = ("open", "closed", "periodic")

    def __init__(self, scene: MaText, values: Optional[MaEval] = None):
        self.scene, self.values = scene, values or MaEval(scene)
        self._every: Optional[Dict[str, List[MaNode]]] = None
        self._names: Dict[Tuple[int, ...], str] = {}
        self._elsewhere: Dict[Tuple[int, ...], MaNode] = {}  # by the way down to each, the nodes read at another place than their first
        self._steps: Optional[Dict[Optional[int], Dict[str, str]]] = None  # by what each hangs under (:meth:`step`)
        self._astray: Optional[Set[int]] = None  # the ids of the nodes not :meth:`stood`

    # ------------------------------------------------------------------ nodes
    def _typed(self) -> Dict[str, List[MaNode]]:
        if self._every is None:
            held: Dict[str, List[MaNode]] = {}
            for node in sorted(self.scene.nodes.values(), key=lambda n: (StrUtils.natural_sort_key(n.name), n.id)):
                held.setdefault(node.type, []).append(node)
            self._every = held
        return self._every

    def every(self, kind: str) -> List[MaNode]:
        """The nodes of exactly the type *kind*, by name."""
        return list(self._typed().get(kind, ()))

    def kinds(self, kind: str) -> List[str]:
        """The types the scene has nodes of that are *kind* or made of it, *kind* first."""
        return sorted((held for held in self._typed() if kind in self.scene.types.kinds(held)), key=lambda held: (held != kind, held))

    def named(self, name: str) -> List[MaNode]:
        """What *name*, or the end of a path, names."""
        return self.scene.find(name)

    @staticmethod
    def type(node: MaNode) -> str:
        return node.type

    def is_a(self, node: MaNode, kind: str) -> bool:
        return self.scene.is_a(node, kind)

    def name(self, node: MaNode) -> str:
        """The shortest name that tells *node* from every other."""
        key = tuple(node.way) or (node.id,)
        held = self._names.get(key)
        if held is None:
            held = node.name
            others, own = self.scene.ends_at(node.name, 1).get(node.name, set()) - {node.id}, self.scene.nodes.get(node.id, node) is node
            if (others or not own) and self.is_a(node, "dagNode"):  # one read at another of its places goes by the whole path
                held, parts = self.path(node), self.path(node)[1:].split("|")
                tails = (("|".join(parts[-many:]), many) for many in range(2, len(parts) + 1) if own)
                held = next((tail for tail, many in tails if self.scene.ends_at(node.name, many).get(tail) == {node.id}), held)
            self._names[key] = held
        return held

    def path(self, node: MaNode) -> str:
        """*node*'s whole path (``|rig|ctrl``): of the place it is read at, else the first of its own."""
        if not self.is_a(node, "dagNode"):
            return node.name
        return "".join(f"|{self.scene.nodes[uid].name}" for uid in node.way or self.scene.chains(node.id)[0])

    def step(self, node: MaNode) -> str:
        """What *node* is in the path of an id: its name as such a path spells it, apart from what stands beside
        it (``UsdLayers.told_apart``)."""
        if self._steps is None:
            beside: Dict[Optional[int], List[str]] = {}
            for each in self.scene.nodes.values():
                for uid in each.parents or (None,):
                    beside.setdefault(uid, []).append(each.name)
            self._steps = {uid: apart for uid, names in beside.items() if (apart := UsdLayers.told_apart(names))}
        above = self.above(node) if self._steps else None
        return self._steps.get(above.id if above is not None else None, {}).get(node.name) or UsdLayers.spelled(node.name)

    def above(self, node: MaNode) -> Optional[MaNode]:
        if node.way:
            return self._at(node.way[:-1])
        return self.scene.nodes[node.parents[0]] if node.parents else None

    def _at(self, way: Sequence[int]) -> Optional[MaNode]:
        """The node *way* ends at, as it is read at that one of its places."""
        if not way or list(way) == self.scene.chains(way[-1])[0]:
            return self.scene.nodes[way[-1]] if way else None
        held = self._elsewhere.get(tuple(way))
        if held is None:
            held = self._elsewhere[tuple(way)] = copy.copy(self.scene.nodes[way[-1]])
            held.way = tuple(way)
        return held

    def below(self, node: MaNode, kind: str = "dagNode") -> List[MaNode]:
        """What hangs right under *node*, of the type *kind* or one made of it."""
        return [kid for kid in (self.scene.nodes[uid] for uid in node.children) if self.is_a(kid, kind)]

    # ------------------------------------------------------------------ wires
    def source(self, node: MaNode, attr: str) -> Optional[Tuple[MaNode, str]]:
        """What is wired into *attr*, or the like child of what is wired into its compound: a node
        of several places at that one its plug is of (``worldMatrix[1]``: the second)."""
        fed = self.values.source(node, attr)
        array, _bracket, which = fed[1].rstrip("]").rpartition("[") if fed is not None else ("", "", "")
        if array not in MaText.OF_ITS_WAY or which == "0":
            return fed
        ways = self.scene.chains(fed[0].id)
        return (self._at(ways[int(which)]), fed[1]) if int(which) < len(ways) else fed

    def ins(self, node: MaNode) -> Dict[str, Tuple[MaNode, str]]:
        """``{attribute: what is wired into it}``, each wire as the file states it."""
        return {attr: (self.scene.nodes[uid], plug) for attr, (uid, plug) in node.sources.items()}

    def outs(self, node: MaNode) -> Dict[str, List[Tuple[MaNode, str]]]:
        """``{attribute: what it is wired into}``, a compound's wire as its children's, but of one
        with a wire of its own, which it plays by (:meth:`source`). A ``message`` is a reference
        and no value: left out."""
        out: Dict[str, List[Tuple[MaNode, str]]] = {}
        for plug, ends in node.outs.items():
            row = self.scene.row(node, MaText.leaf(plug))
            if row and row[1] == "message":
                continue
            for uid, into in ends:
                there = self.scene.nodes[uid]
                for a, b in self.pairs(node, plug, there, into):
                    out.setdefault(a, []).append((there, b))
        return out

    def pairs(self, node: MaNode, plug: str, there: MaNode, into: str) -> List[Tuple[str, str]]:
        """What the wire from *plug* of *node* into *into* of *there* carries, number by number:
        ``[(the plug that gives it, the one that takes it)]``, as :meth:`outs` tells them."""
        ours, theirs = self.values.parts(node, plug), self.values.parts(there, into)
        if node.type == there.type == "unitConversion":  # as many as what goes into the first of them has
            fed = self.values.given_by((node, "output"))
            count = len(self.values.parts(*fed)) if fed else 0
            ours, theirs = ([f"{end}[{at}]" for at in range(count)] for end in (plug, into))
        elif node.type == "unitConversion":  # it names no parts of what it carries: each by its place
            ours = [f"{plug}[{at}]" for at in range(len(theirs))]
        elif there.type == "unitConversion":
            theirs = [f"{into}[{at}]" for at in range(len(ours))]
        same = bool(ours) and len(ours) == len(theirs)
        return [(a, b) for a, b in (zip(ours, theirs) if same else ((plug, into),)) if b == into or b not in there.sources]

    # ------------------------------------------------------------------ what they hold
    def get(self, node: MaNode, attr: str) -> Any:
        """The value *attr* has now; a compound's, its children's."""
        return self._told(node, attr, self.values.get(node, attr))

    def turn(self, node: MaNode, attr: str, order: int = 0) -> Matrix:
        """The turn that *attr*, three angles of *node*, says."""
        return MaMatrix.rotation([math.radians(float(v)) for v in self.get(node, attr)], order)

    def _told(self, node: MaNode, attr: str, value: Any) -> Any:
        if isinstance(value, tuple) and not (value and isinstance(value[0], str)):
            kids = self.scene.children_of(node, MaText.leaf(attr))
            return [self._told(node, kid, v) for kid, v in zip(kids, value)] if len(kids) == len(value) else list(value)
        kind = (self.scene.row(node, MaText.leaf(attr)) or ("", ""))[1]
        if kind == "Boolean":
            return bool(value)
        if kind in self.WHOLE and isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return value
        return float(value) / (self.values.ticks if kind == "time" else self.values.TOLD.get(kind, 1.0))

    def indices(self, node: MaNode, attr: str) -> List[int]:
        """The elements the array *attr* has."""
        return self.values.indices(node, attr)

    def stated(self, node: MaNode) -> Dict[str, Any]:
        """``{attribute: its value}`` for each attribute *node* is set to by hand, not left
        at its default, by its long name and in :meth:`get`'s units: what a node no
        reader has a word for holds of its own (a HumanIK character's stance and limits).
        A value Maya fills itself (a typed blob) is left out."""
        told = ((attr, self.get(node, attr)) for attr in node.values)
        return {attr: value for attr, value in told if isinstance(value, (bool, int, float, list))}

    def declared(self, node: MaNode, attr: str) -> Optional[Dict[str, Any]]:
        """What *attr* is: its ``type`` as Maya names it, ``keyable``, ``own`` (a person's, or
        a tool's), and where it has them its ``min``, ``max``, ``default``, ``label``, ``enum``
        (``{name: value}``) and ``children``; of a slot of a vector (``MaText.VECTORS``, kept
        whole), the vector (``of``) and its place in it (``at``); ``None`` where *node* has
        none such."""
        attr = MaText.leaf(attr)
        row = self.scene.row(node, attr)
        if row is None:
            return None
        said = node.flags.get(attr, {}).get("keyable")
        kind = row[1][2:].lower() if row[1].startswith("t:") else self.KINDS.get(row[1], row[1][:1].lower() + row[1][1:])
        out: Dict[str, Any] = {"type": kind, "keyable": "k" in row[2] if said is None else said, "own": attr in node.added}
        out.update({side: value for side, value in (row[6] if len(row) > 6 else {}).items() if side in ("min", "max", "label")})
        out["default"] = row[4] if isinstance(row[4], (int, float)) else 0.0
        if len(row) > 5 and row[5]:
            out["enum"] = {name: int(value) for value, name in row[5].items()}
        kids = self.scene.children_of(node, attr)
        if kids:
            out["children"] = list(kids)
        whole = self.scene.row(node, row[3]) if row[3] else None
        if whole is not None and whole[1] in MaText.VECTORS:
            out["of"], out["at"] = row[3], list(self.scene.children_of(node, row[3])).index(attr)
        return out

    def computed(self, node: MaNode, attr: str) -> bool:
        """Whether *node* works *attr* out itself, so that nothing sets it (a locator's
        ``worldPosition``)."""
        attr = MaText.leaf(attr)
        row = None if attr in node.added else self.scene.row(node, attr)
        return row is not None and "w" not in row[2]

    def keys(self, curve: MaNode) -> List[List[float]]:
        """Each key of a driven curve: what drives it, its value, its tangents' angles in and out."""
        held = self.values.curve(curve)
        unit = self.values.shown(curve)

        def angles(side: int) -> Iterator[float]:
            # As a graph draws it: in the units shown, a driver's units counted as seconds.
            return (math.degrees(math.atan(held.goes_on(v) / unit / self.values.fps)) for v in held.tangents()[side])

        return [[float(x), y / unit, into, out] for x, y, into, out in zip(held.told, held.ys, angles(0), angles(1))]

    def key_curve(self, curve: MaNode) -> KeyCurve:
        """A key curve, its values as :meth:`get` tells them: one keyed in time on the scene's
        frames, a driven one on what drives it."""
        return self.values.key_curve(curve, float(self.values.fps) if curve.is_time_curve else 1.0, 1.0 / self.values.shown(curve))

    def warp(self) -> Optional[KeyCurve]:
        """What frame the scene's clock tells at each, where its Time Warp is on."""
        return None if self.values.warp is None else self.key_curve(self.values.warp)

    def under_layers(self, node: MaNode) -> Dict[str, Tuple[End, Union[KeyCurve, float]]]:
        """``{attribute: (the output that gives it beneath animation layers, how much of that
        they leave)}`` of *node* (``MaLayers.over``)."""
        return dict(self.values.layers.over.get(node.id, ()))

    def layered(self, blend: MaNode, attr: str) -> Optional[End]:
        """The channel animation layers play over what is wired into *attr* of *blend*
        (``MaLayers.bases``); ``None`` where they are not told so, or it is no layer's."""
        return self.values.layers.bases.get((blend.id, attr)) if blend.type.startswith(MaLayers.BLEND) else None

    def keying(self, curve: MaNode) -> Dict[str, str]:
        """How a driven curve joins its keys and goes on past them: ``interp`` (``linear`` where
        each key goes straight to the next, else ``bezier``), and ``pre`` and ``post``, how it
        goes on before its first key and after its last (``constant``, ``linear``, ``cycle``,
        ``cycle_offset`` or ``oscillate``)."""
        held = self.values.curve(curve)
        within = [*held.kinds_out[:-1], *held.kinds_in[1:]]
        straight = bool(within) and all(kind == held.LINEAR for kind in within)
        pre, post = (MaEval.INFINITY.get(int(mode), "constant") for mode in held.infinity)
        return {"interp": "linear" if straight else "bezier", "pre": pre, "post": post}

    def curve(self, shape: MaNode, before: bool = False) -> Dict[str, Any]:
        """A ``nurbsCurve``'s ``degree``, ``form`` (``open``, ``closed``, ``periodic``), ``knots``
        and ``cvs`` in its own space, its ``breaks``: the parameter each of its spans begins at, and
        where the last ends, and where they do not all pull alike its points' ``weights``; empty
        where it is not known. *before* tells it as it comes to the first of what deforms it."""
        held = MaCurveShape.rest(self.values, shape) if before else MaCurveShape.of(self.values, shape)
        if held is None:
            return {}
        points = [[float(v) for v in point[:3]] for point in held.points]
        return {"degree": int(held.degree), "form": self.FORMS[held.form], "knots": [float(k) for k in held.knots], "cvs": points, "breaks": list(map(float, held.breaks)), **({"weights": list(map(float, held.weights))} if held.weights else {})}

    # What rides a mesh as it is before all or some of what deforms it (an intermediate one)
    # has none to ride in another app, which holds the mesh as it ends up alone.

    def pinned(self, node: MaNode) -> Optional[Dict[str, Any]]:
        """What *node*, a type of ``MaRivet.PLACES``, rides now: the ``mesh``, the name of its
        ``map`` where not the first, which way its faces are parted (``split``), whether the
        mesh's node moves it (``moved``) and Maya may turn it another way
        (``unsure``), with a ``uvPin``'s the ``turn`` its axes make of the mesh's frame there, a
        ``proximityPin``'s what that frame lies ``along`` (``RigMatrix.ALONG``) and the shape in
        whose space what it takes along is told (``first``, ``None`` for the world). ``None``
        where only Maya knows where it stands."""
        held = MaRivet.pinned(self.values, node)
        return None if held is None or self.values.get(held["mesh"], "intermediateObject") else held

    def ridden(self, node: MaNode) -> List[Dict[str, Any]]:
        """Each place *node*, a type of ``MaRivet.LAST``, rides, in the order it takes them: the
        ``mesh``, the name of its ``map`` where not the first, and how it has its normals
        (:meth:`faces`). None where only Maya knows where that stands it."""
        out: List[Dict[str, Any]] = []
        for ride in MaRivet.ridden(self.values, node) or () if MaRivet.stands(self.values, node) is not None else ():
            faces = self.faces(ride.shape)
            if faces is None:
                return []
            first = MaRivet.of(self.values, ride.shape).first_map
            out.append({"mesh": ride.shape, "map": "" if ride.map == first else ride.map, **faces})
        return out

    def strays(self, node: MaNode) -> bool:
        """Whether *node*, a type of ``MaRivet.LAST``, comes to stand where only Maya knows as the
        file plays: one told not to rest that is held by nothing at some frame, or on a face
        that crosses itself, or comes to as it bends."""
        return self._strayed(node) is None

    def leaves(self, node: MaNode) -> bool:
        """Whether the ``follicle`` *node* comes to stand off its map as the file plays, on a mesh
        with a pivot of its own (frozen channels leave one): Maya stands it where that counts its
        points from, and another app has the mesh stand where it turns."""
        meshes = [self.above(ride.shape) for ride in MaRivet.ridden(self.values, node) or ()] if self._strayed(node) else []
        return any(any(self.values.three(mesh, name)) for mesh in meshes for name in ("rotatePivot", "scalePivot"))

    def _strayed(self, node: MaNode) -> Optional[bool]:
        """``None`` for one that strays (:meth:`strays`), else whether it leaves its map
        (:meth:`leaves`). One pass over the frames looks at all that something moves over
        their mesh, or lets go of it, or whose face Maya cuts anew as it bends, and once at each other."""
        if (node.id, "strays") not in self.values.still:
            self._find_strays()
        return self.values.still[node.id, "strays"]

    def _find_strays(self) -> None:
        values, (first, last), asked, now = self.values, self.span(), {}, self.values.frame
        for node in (node for kind in MaRivet.LAST for node in self.every(kind)):
            values.still[node.id, "strays"], asked[node.id] = False, (node, {now})
            moves = MaRivet.moves(values, node)
            cut = MaRivet.cuts(values, node, moves=moves)
            if moves or cut:
                some = not cut and node.type != "follicle" and values.number(node, "enableRestPosition", 1.0)
                asked[node.id] = node, {*(self.stirs(node, first, last) if some else values.stirs(node, first, last)[0])}
        try:
            for frame in sorted(set().union(*(frames for _node, frames in asked.values()))):
                left = [node for node, frames in asked.values() if frame in frames and values.still[node.id, "strays"] is not None]
                if left:
                    values.go(float(frame))
                for node in left:
                    off = MaRivet.strays(values, node)
                    values.still[node.id, "strays"] = None if off is None else off or values.still[node.id, "strays"]
        finally:
            values.go(now)

    def faces(self, shape: MaNode, whole: bool = False) -> Optional[Dict[str, Any]]:
        """How the ``mesh`` *shape* has its normals: which way its faces are parted (``split``), how
        they are weighed about a point (``normals``) and whether one is ``locked``; ``None`` for one
        no other app has (an intermediate one), or only Maya works out: what a skin makes of a
        locked one too, and with *whole* one with a face other apps cut otherwise (:meth:`filled`). A
        ``nurbsSurface`` has none of these: as a mesh usually does."""
        rivet = None if self.values.get(shape, "intermediateObject") else MaRivet.of(self.values, shape)
        if whole and rivet is not None and not rivet.told():
            return None
        return None if rivet is None else rivet.normals

    def sought(self, shape: MaNode) -> bool:
        """Whether where the ``nurbsSurface`` *shape*, one another app has, comes nearest to a place
        is told (``MaNurbsSurface.sought``)."""
        surface = None if self.values.get(shape, "intermediateObject") else MaNurbsSurface.of(self.values, shape)
        return surface is not None and surface.sought

    def filled(self, shape: MaNode) -> bool:
        """Whether another app fills each face of the ``mesh`` *shape* where Maya does: one of
        more than four corners that is not flat Maya cuts its own way (``MaRivet.told``)."""
        rivet = MaRivet.of(self.values, shape)
        return rivet is None or rivet.told(facing=False)

    def skin(self, node: MaNode) -> Dict[str, Any]:
        """A ``skinCluster``'s ``joints`` (in order), what it ends in (``geometry``), and for each
        joint its ``binds``; its ``geom`` matrix, its ``method``, ``weights``
        (``{point: {which joint: how much}}``) and ``mixed``, how much of dual quaternions each point
        takes where the skin mixes the two."""
        held = MaSkin(self.values, node)
        order = sorted(held.joints)
        at = {index: which for which, index in enumerate(order)}
        return {
            "joints": [held.joints[index] for index in order],
            "geometry": self._ends_in(node),
            "binds": [[float(v) for v in held.binds[index]] for index in order],
            "geom": [float(v) for v in held.geometry],
            "method": held.method,
            "weights": {point: {at[i]: w for i, w in row.items() if i in at} for point, row in held.weights.items()},
            "mixed": held.mixed,
        }

    def clusters(self, node: MaNode) -> List[Tuple[MaNode, Dict[str, Any]]]:
        """Each curve the ``cluster`` *node* moves, with what moves it where clusters hold its points
        (``MaDeforms.held``): what :meth:`skin` tells of one, its ``joints`` their handles, and
        beside it the ``clusters`` and whether each handle is a locator too (``locators``).
        Nothing in place of that where they do not, and no ``weights`` where an envelope plays or the
        curve has gone from where one was bound: what they alone make of it is not where it is. One
        switched off for good moves none."""
        out = []
        for shape in self._ends_in(node) if not MaDeforms.idle(self.values, node) else ():
            if not self.is_a(shape, "nurbsCurve"):
                continue
            mesh = MaCurveShape.bends(self.values, shape)
            held = [one for one in MaDeforms(self.values, shape, mesh).held() or () if not MaDeforms.idle(self.values, one[0])]
            rest = MaCurveShape.rest(self.values, shape) if held and len(held) < len(mesh.deforms) else None
            if rest is not None and not all(rest.holds_whole(points.tolist()) for _step, _cluster, points, *_how in held):
                held = None  # a curve blend shapes move is not made anew over its clusters
            stands = self.values.world(shape)
            told: Dict[str, Any] = {}
            if held:
                weights: Dict[int, Dict[int, float]] = {}
                for at, (_step, _cluster, points, _into, shares, _stood) in enumerate(held):
                    for point, share in zip(points.tolist(), shares.tolist()):
                        weights.setdefault(point, {})[at] = share
                handles = [cluster.handle for _step, cluster, *_how in held]
                told = {
                    "joints": handles,
                    "clusters": [step for step, *_held in held],
                    "locators": [any(self.scene.nodes[uid].type == "locator" for uid in handle.children) for handle in handles],
                    "binds": [[float(v) for v in MaMatrix.mul(MaMatrix.inverse(stands), into)] for _step, _cluster, _points, into, *_how in held],
                    "geom": [float(v) for v in stands],
                    "method": 0,
                    "weights": {} if any(how[-1] is not None or any(self.values.source(step, plug) is not None for plug in ("envelope", "nodeState")) for step, *how in held) else weights,
                }
            out.append((shape, told))
        return out

    def ramp(self, node: MaNode) -> Optional[MaRamp]:
        """A ``ramp`` texture by how light it is along its V; None where that is not known."""
        return MaRamp.of(self.values, node)

    def _ends_in(self, node: MaNode) -> List[MaNode]:
        """The shapes a deformer ends in, through those after it: each gives on in a row of its own
        what it takes there, and what else it bends in another."""
        out: List[MaNode] = []
        going, seen = [(node, "")], set()
        while going:
            one, row = going.pop(0)
            if (one.id, row) in seen:
                continue
            seen.add((one.id, row))
            for plug in sorted(p for p in one.outs if MaText.leaf(p) == "outputGeometry" and p.endswith(row)):
                for uid, into in one.outs[plug]:
                    there, given = self.scene.nodes[uid], re.match(r"input(\[\d+\])", into)
                    if self.is_a(there, "shape"):
                        out.append(there)
                    else:
                        going.append((there, given[1] if given else ""))
        return out

    # ------------------------------------------------------------------ where and when
    def world(self, node: MaNode) -> Matrix:
        """Where *node* stands now."""
        return list(self.values.world(node))

    def landed(self, nodes: List[MaNode]) -> List[Matrix]:
        """Where each of *nodes* stands now by what its channels' own keys say, though a solve
        or a surface sets them too (an IK's keyed joints), and by what a constraint or a wire
        makes of the rest: where a landing that keys each channel as its file does, and as it
        plays where no key does, stands it, as :meth:`world` tells it."""
        with self.values.standing(self.values.driven(nodes)), self.values.unsolved():
            return [self.world(node) for node in nodes]

    def rest(self, joint: MaNode) -> Dict[str, List[float]]:
        """The ``jointOrient`` and ``rotateAxis`` *joint* rests at and its ``rotate`` and
        ``preferredAngle`` from there, in degrees: its channels, but for one whose rest
        its writer split between the first two (``MaEval.WHOLE``), which rests at both as one."""
        values, turns = self.values, ("rotate", "preferredAngle")
        rest = {name: values.three(joint, name) for name in ("jointOrient", "rotateAxis", *turns)}
        axis = values.whole(joint)
        if axis is not None:
            rest.update({name: values.turned_whole(joint, rest[name]) for name in turns})
            rest.update(rotateAxis=(0.0, 0.0, 0.0), jointOrient=MaMatrix.euler(MaMatrix.mul(axis, MaMatrix.rotation(rest["jointOrient"]))))
        return {name: [math.degrees(v) for v in held] for name, held in rest.items()}

    def limits(self, node: MaNode) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """``{channel: (the least, the most)}`` a limit in force holds *node*'s own channel
        within, an angle in degrees, ``None`` a side with none."""
        return {plug: tuple(None if side is None else self._told(node, plug, side) for side in sides) for plug, sides in self.values.limits(node).items()}

    def fold_scale(self, joint: MaNode) -> float:
        """What the IK that turns *joint* tells how far by (``MaIk.scale``)."""
        solve = self.values.ik_of(joint)
        return 1.0 if solve is None else solve.scale

    #: How many frames of a range, about, a chain's goal is looked at in (:meth:`strained`), and a
    #: constraint at first (:meth:`stirs`).
    LOOKED = 240

    def strained(self, joints: Sequence[MaNode], first: float, last: float) -> List[List[float]]:
        """For each of *joints*, the whole frames from *first* to *last* where the solve of the IK that turns it is
        strained the most: where its goal stands nearest and farthest, if limits hold a joint of
        the chain past the first (out of their reach, if it ever is); where a spline's chain goes
        over the end of its curve and turns there the most. None of any other."""
        solves, asked = [self.values.ik_of(joint) for joint in joints], []
        splines = [solve is not None and solve.kind == "ikSplineSolver" for solve in solves]
        for solve, spline in zip(solves, splines):
            held = spline or solve is not None and any(plug.startswith("rotate") for joint in solve.joints[1:] for plug in self.values.limits(joint))
            by = max(1, math.ceil((last - first) / (self.LOOKED // 4 if spline else self.LOOKED)))  # a whole solve each
            asked.append([float(frame) for frame in range(math.ceil(first), math.floor(last) + 1, by)] if held else [])
        found = self._followed(asked, lambda index: solves[index].over if splines[index] else solves[index].far, lambda *_two: ())
        return [
            sorted({pick(fars, key=fars.get) for pick in ((max,) if spline else (min, max))}) if fars and (any(fars.values()) or not spline) else []
            for spline, fars in zip(splines, found)
        ]

    def held_back(self, nodes: Sequence[MaNode], first: float, last: float) -> List[List[float]]:
        """For each of *nodes*, the whole frames from *first* to *last* where the limits of its own turn hold it back the
        most: where it is set the farthest past each of them, and where the angles it is set to, so held, make another
        turn, the farthest, than those nearest none do, by which an app whose limits read the turn itself reckons. None
        of one no limit holds back."""
        values, plugs = self.values, [f"rotate{axis}" for axis in "XYZ"]

        def look(index: int) -> List[float]:
            node, order = nodes[index], int(values.number(nodes[index], "rotateOrder"))
            angles, limits = [float(values.own(node, plug) or 0.0) for plug in plugs], values.limits(node)
            sides = [limits.get(plug, (None, None)) for plug in plugs]
            nearest = MaMatrix.nearest(MaMatrix.euler(MaMatrix.rotation(angles, order), order), (0.0, 0.0, 0.0), order, power=1)
            told, read = (MaMatrix.rotation(list(map(values.between, spelled, sides)), order) for spelled in (angles, nearest))
            past = [0.0 if end is None else max(way * (angle - end), 0.0) for angle, ends in zip(angles, sides) for way, end in zip((-1.0, 1.0), ends)]
            return [*past, max(abs(a - b) for a, b in zip(told, read))]

        limited = [any(plug in values.limits_ever(node) for plug in plugs) for node in nodes]
        found = self._followed([self.stirs(node, first, last) if held else () for node, held in zip(nodes, limited)], look, lambda *_two: ())
        return [sorted({float(max(told, key=lambda at: told[at][which])) for which in range(7) if told and max(row[which] for row in told.values()) > self.HALF}) for told in found]

    def stirs(self, node: MaNode, first: float, last: float) -> List[int]:
        """The whole frames from *first* to *last* to look at *node* in: where what it says changes
        (``MaEval.stirs``), all of them where they are few, else about :attr:`LOOKED` over the
        range, with each at which it starts or stops, and each a key is at but of more keys than that."""
        return self._spaced(*self.values.stirs(node, first, last), math.ceil((last - first) / self.LOOKED))

    @classmethod
    def _spaced(cls, frames: Sequence[int], keys: Sequence[float], by: int) -> List[int]:
        """Of *frames*, each multiple of *by*, the first and the last of those in a row, and those on
        either side of each of *keys*, where they are no more than :attr:`LOOKED`."""
        held, stays = {*frames}, {to(key) for key in keys for to in (math.floor, math.ceil)} if len(keys) <= cls.LOOKED else ()
        return [at for at in frames if by < 2 or at % by == 0 or at in stays or at - 1 not in held or at + 1 not in held]

    def unsteered(self, aims: Sequence[MaNode], first: float, last: float) -> List[List[float]]:
        """For each of *aims* (``aimConstraint``), the whole and half frames from *first* to *last* at which it
        points where nothing says how what it turns stands, or nowhere (``MaEval.steers``): the first and the last of
        those it stays so in. One pass over the frames looks at them all, for to go to one works
        out again whatever moves on the way.

        One whose ends curves of places alone move is looked at at a few frames, which tell what it says
        at every other (:meth:`_told_by`): exactly, however far apart and however bent its keys. Any
        other is looked at at each whole frame, or at about :attr:`LOOKED` and between two where it could have
        come there and gone; and at a half where it may have been there between two (:meth:`_between`)."""
        values = self.values
        stirs = [values.stirs(aim, first, last) for aim in aims]
        few = [self._told_by(values.carried_by(aim), frames) for aim, (frames, _keys) in zip(aims, stirs)]
        by = math.ceil((last - first) / self.LOOKED)
        asked = [self._spaced(*held, by) if told_by is None else told_by[1] for held, told_by in zip(stirs, few)]
        found = self._followed(
            asked,
            lambda index: (values.steers if few[index] is None else values.pointed)(aims[index]),
            lambda index, a, b, told, row: self._between(*stirs[index], a, b, told, row) if few[index] is None else [],
        )
        lost = [[(at, told[at] is not None and told[at][2]) for at in sorted(told)] if told_by is None else self._lost(aim, *told_by, told) for aim, told_by, told in zip(aims, few, found)]
        return [[float(at) for before, (at, held), after in zip([(0, False), *row], row, [*row[1:], (0, False)]) if held and not (before[1] and after[1])] for row in lost]

    def _followed(self, asked: Sequence[Sequence[float]], look: Callable[[int], Any], between: Callable[[int, float, float, Mapping[float, Any], Sequence[float]], Sequence[float]]) -> List[Dict[float, Any]]:
        """``{frame: what *look* gives there}`` of each of the lists of frames *asked*, by its place among them, and
        of each frame *between* says to look at next between two of those that are told, given them all in a row, until
        it says no more. One pass over the frames looks at them all, for to go to one works out again whatever
        moves on the way."""
        here, asked = self.values.frame, [[*frames] for frames in asked]
        spans, found = [[*zip(frames, frames[1:])] for frames in asked], [{} for _frames in asked]
        try:
            while any(asked):
                going: Dict[float, List[int]] = {}
                for index, frames in enumerate(asked):
                    for frame in frames:
                        going.setdefault(frame, []).append(index)
                for frame in sorted(going):
                    self.values.go(float(frame))
                    for index in going[frame]:
                        found[index][frame] = look(index)
                for index, told in enumerate(found):
                    row = sorted(told)
                    halved = [(a, at, b) for a, b in spans[index] for at in between(index, a, b, told, row)]
                    asked[index] = [at for _a, at, _b in halved]
                    spans[index] = [span for a, at, b in halved for span in ((a, at), (at, b))]
        finally:
            self.values.go(here)
        return found

    def seen(self, nodes: Sequence[MaNode], look: Callable[[int], Any]) -> List[List[Any]]:
        """What *look* tells of each of *nodes*, by its place among them, on each frame of :meth:`span` that something
        the scene plays moves it at, all in one pass."""
        found = self._followed([self.values.stirs(node, *self.span())[0] for node in nodes], look, lambda *_held: ())
        return [[told[frame] for frame in sorted(told)] for told in found]

    def given(self, nodes: Sequence[MaNode], plugs: Sequence[str], room: Callable[[int, Any], Any]) -> List[Dict[str, List[List[float]]]]:
        """``{plug: the three it is given, a row for each frame looked at}`` of each of *nodes*, whatever gives it: at its
        keys and at about :attr:`GLANCED` of the frames something moves it at, and between two of those for as long as
        the three went as far about there as they may before they mean another thing: *room* says how far, for each
        plug of each row of what the node of that place in *nodes* was given (rows, plugs, 3)."""
        import numpy as np

        stirs, rooms = [self.values.stirs(node, *self.span()) for node in nodes], [{} for _node in nodes]

        def between(index: int, a: float, b: float, told: Mapping[float, Any], row: Sequence[float]) -> Sequence[float]:
            frames, held = stirs[index][0], rooms[index]
            within = frames[bisect.bisect_right(frames, a) : bisect.bisect_left(frames, b)]
            if not within:
                return []
            new = [at for at in row if at not in held]
            if new:
                held.update(zip(new, np.asarray(room(index, np.array([told[at] for at in new])))))
            near = row[max(bisect.bisect_left(row, a) - 1, 0) :][:4]  # a peak between two that stand alike is told by those beside them
            went = np.abs(np.diff([told[at] for at in near], axis=0)).sum(axis=2).max(axis=0)
            left = np.minimum(held[a], held[b])
            return [within[len(within) // 2]] if ((went > 0.0) & (left <= went)).any() else []

        found = self._followed([self._strewn(*held) for held in stirs], lambda index: [list(self.values.three(nodes[index], plug)) for plug in plugs], between)
        return [{plug: [told[frame][at] for frame in sorted(told)] for at, plug in enumerate(plugs)} for told in found]

    @classmethod
    def _strewn(cls, frames: Sequence[int], keys: Sequence[float]) -> List[int]:
        """Of *frames*, about :attr:`GLANCED` over all of them, each at another place of its share, so that what comes
        round is not met at one place of its round each time; and the ends and the *keys* :meth:`_spaced` has."""
        few = cls.GLANCED
        if len(frames) <= few:
            return [*frames]
        strewn = {frames[int((at + at * 0.618034 % 1.0) * len(frames) / few)] for at in range(few)}
        return sorted({*strewn, *cls._spaced(frames, keys, len(frames))})

    #: How near a half turn is one, in radians: as near as a host that counts in singles tells.
    HALF = 1e-5
    #: How many frames of a range, about, a turn is looked at in at first (:meth:`picked`), but for its keys.
    GLANCED = 40

    def picked(self, nodes: Sequence[MaNode], first: float, last: float) -> List[Dict[float, Optional[Tuple[str, List[float]]]]]:
        """``{frame: (order, angles)}`` of each of *nodes*, one that turns another by angles it picks
        (``MaEval.picks``; ``None`` where it picks none): now, at its keys, at a few whole frames from *first*
        to *last*, and at every one between two of those but where, by how far the key curves of angles that
        turn it went, no outer angle can have been a half turn there, and no other spelling told
        (``MaMatrix.room``). Where anything else turns it, or has a weight of it changed, nothing says how
        far that goes, and every frame is looked at (``MaEval.turned_by``)."""
        values, now, start, end = self.values, self.values.frame, math.ceil(first), math.floor(last)
        asked, stirs, gone = [], [], []
        for node in nodes:
            frames, keys = values.stirs(node, first, last)
            by = values.turned_by(node) if len(frames) > 2 else None
            stirs.append(frames)
            gone.append(None if by is None else self._gone(by[0], start, end))
            looks = frames if by is None else self._spaced(frames, keys, math.ceil((last - first) / self.GLANCED))
            changed = [values.moves(curve) for curve in (by or ((), ()))[1]]
            if any(endless for _frames, endless in changed):
                looks = frames
            asked.append(sorted({now, *looks, *(at for moved, _endless in changed for frame in moved for at in (frame, frame + 1) if start <= at <= end)}))

        def look(index: int) -> Any:
            for name in ("constraintRotate", "rotate", "outputRotate", "outRotate"):
                values.three(nodes[index], name)
            told = values.picks.get(nodes[index].id)
            room = None if told is None or gone[index] is None else (MaMatrix.room(told[1], told[0]) - self.HALF) / values.sways(nodes[index])
            return told, room

        def between(index: int, a: float, b: float, told: Mapping[float, Any], _row: Sequence[float]) -> Sequence[float]:
            frames, went = stirs[index], gone[index]
            within = frames[bisect.bisect_right(frames, a) : bisect.bisect_left(frames, b)]
            if not within or went is None:
                return within
            rooms = [told[at][1] for at in (a, b) if told[at][1] is not None]
            whole = start <= a and b <= end  # each frame between is as near one of the two as half the way, or it is all of it
            far = went[min(math.ceil(b), end) - start] - went[max(math.floor(a), start) - start]
            return [within[len(within) // 2]] if rooms and min(rooms) <= (far / 2.0 if whole else far) else []

        return [{frame: held[0] for frame, held in told.items()} for told in self._followed(asked, look, between)]

    def _gone(self, curves: Sequence[MaNode], first: int, last: int) -> Any:
        """How far the key *curves* went by each whole frame from *first* to *last*, all together."""
        import numpy as np

        steps = np.zeros(last - first + 1)
        for curve in curves:
            steps[1:] += np.abs(np.diff(self.values.played(curve, range(first, last + 1))))
        return steps.cumsum()

    def _told_by(self, curves: Optional[Sequence[MaNode]], frames: Sequence[int]) -> Optional[Tuple[List[float], List[float], Any]]:
        """``(the whole frames *frames* and the half ones between them, the few of those to look at, how much
        of each of the few every one is)`` of what the *curves* move, each along a line of its own
        (``MaEval.carried_by``): that is a sum of what they say, so where the numbers they say at one frame
        are a mix of those they say at others, it is that mix of what it is there. The few are those
        none of which is a mix of the rest: no more than the curves, and one. None with no *curves* told."""
        import numpy as np

        if curves is None:
            return None
        every = sorted({*map(float, frames), *(a + 0.5 for a, b in zip(frames, frames[1:]) if b - a == 1)})
        if not every:
            return [], [], None
        said = np.stack([np.ones(len(every)), *(np.asarray(self.values.played(curve, every), "f8") for curve in curves)], axis=1)
        said[:, 1:] -= said[0, 1:]
        said /= np.maximum(np.abs(said).max(axis=0), 1e-300)
        rest, few = said.copy(), []
        while len(few) < said.shape[1]:  # the one farthest from any mix of those there are
            sizes = np.linalg.norm(rest, axis=1)
            at = int(sizes.argmax())
            if sizes[at] < 1e-9:
                break
            few.append(at)
            rest -= np.outer(rest @ rest[at], rest[at]) / sizes[at] ** 2
        return every, [every[at] for at in few], np.linalg.lstsq(said[few].T, said.T, rcond=None)[0].T

    def _lost(self, aim: MaNode, every: Sequence[float], few: Sequence[float], shares: Any, told: Mapping[float, Any]) -> List[Tuple[float, bool]]:
        """``[(frame, whether *aim* points where nothing steers it)]`` at *every* frame, by the *shares*
        that is of what it *told* at the *few* (:meth:`_told_by`, ``MaEval.pointed``)."""
        import numpy as np

        if None in told.values() or not every:
            return []
        said = shares @ [[*way, *up] for way, up in map(told.get, few)]
        way, up = said[:, :3], said[:, 3:]
        line = up if np.any(up) else np.broadcast_to(self.values.three(aim, "aimVector"), way.shape)
        size = lambda rows: np.einsum("ij,ij->i", rows, rows)  # noqa: E731
        near = size(np.cross(way, line)) <= 1e-8 * size(way) * size(line) + 1e-20 * size(line)  # ten times as far off as it tells any two apart
        steered = {at: self.values.steered(aim, (row[:3], row[3:])) for at, row in zip(np.flatnonzero(near).tolist(), said[near].tolist())}
        return [(frame, steered.get(at) is not None and steered[at][2]) for at, frame in enumerate(every)]

    def _between(self, frames: Sequence[int], keys: Sequence[float], a: float, b: float, told: Mapping[float, Any], row: Sequence[float]) -> List[float]:
        """The frame to look at next, if any, between two that an aim is *told* at (``{frame: what it says
        there}``, the frames in a *row*), *a* and *b*, for it to have been where nothing steers it in there: the
        one of the whole *frames* midway, where it turned at least half as far as it stood off; with none, the
        half one, where it went past there from one side to the other, or one of *keys* is, by which it may have
        turned back; and either, where it may have touched there (:meth:`_touches`)."""
        here, there = told[a], told[b]
        within = frames[bisect.bisect_right(frames, a) : bisect.bisect_left(frames, b)]
        if not within and b - a != 1:
            return []
        points = [one is not None and any(one[0]) for one in (here, there)]
        if not all(points):
            could = any(points)  # at its own target it says nothing of the way it came
        elif within:
            (way, blind, _lost), (way_on, blind_on, _lost_on) = here, there
            across = MaMatrix.angle(blind, blind_on)  # an up is no other, told the other way along it
            could = 0.0 < MaMatrix.angle(way, blind) + MaMatrix.angle(way_on, blind_on) < 2.0 * (MaMatrix.angle(way, way_on) + min(across, math.pi - across))
        else:
            (along, across), (along_on, across_on) = (self._parted(way, blind) for way, blind, _lost in (here, there))
            could = max(along, along_on) > 0.0 > MaMatrix.dot(across, across_on) or bisect.bisect_right(keys, a) < bisect.bisect_left(keys, b)
        could = could or self._touches(a, b, told, row)
        return [frames[bisect.bisect_right(frames, a) + len(within) // 2] if within else (a + b) / 2.0] if could else []

    @staticmethod
    def _touches(a: float, b: float, told: Mapping[float, Any], row: Sequence[float]) -> bool:
        """Whether an aim may have come to where nothing steers it and turned back between *a* and *b*, two next
        to each other in the *row* of frames it is *told* at: at the pace it comes nearer from the one before *a*, and
        goes off again to the one after *b*, it is there within the time between the two."""
        if any(told[at] is None or told[at][2] for at in (a, b)):  # it points nowhere, or is found there
            return False
        index = bisect.bisect_left(row, a)
        for at, past in ((a, row[index - 1 : index]), (b, row[index + 2 : index + 3])):
            if past and told[past[0]] is not None:
                off, was = (MaMatrix.angle(way, blind) for way, blind, _lost in (told[at], told[past[0]]))
                if not 0.0 < off * abs(at - past[0]) <= (was - off) * (b - a):
                    return False
        return True

    @staticmethod
    def _parted(way: Sequence[float], along: Sequence[float]) -> Tuple[float, List[float]]:
        """``(how far *way* goes in the direction *along*, the rest of it, across that)``."""
        size = math.hypot(*along) or 1.0
        far = MaMatrix.dot(way, along) / size
        return far, [v - far * u / size for v, u in zip(way, along)]

    def plays(self, node: MaNode) -> bool:
        """Whether anything the scene plays reaches *node*."""
        return self.values.plays(node)

    def by_axis(self, node: MaNode) -> List[str]:
        """The axes (``"x"``) *node*, laid on a surface, is laid along one after another, in turn;
        none where it is laid by its whole place."""
        return ["xyz"[axis] for axis in self.values.by_axis(node)]

    def stood(self, node: MaNode) -> bool:
        """Whether :meth:`world` tells where *node* stands: not one a constraint lays on a
        surface only Maya works out, nor what follows one."""
        if self._astray is None:
            lost = (one for one in self.every("geometryConstraint") if not self.values.lays(one))
            self._astray = set().union(*map(self.values.follows, lost))
        return node.id not in self._astray

    def go(self, frame: float) -> None:
        """Stand at *frame*."""
        self.values.go(float(frame))

    def clock(self) -> Dict[str, Any]:
        """``app_version``, ``up_axis``, ``time_unit``, ``fps``, ``frame_range``,
        ``now``, and ``pace``: how many of the frames told one of the scene's own lasts."""
        units = self.scene.units
        start, end = self.span()
        return {
            "app_version": self.scene.file_info.get("version") or "",
            "up_axis": self.values.up,
            "time_unit": units["time"] if self.values.pace == 1.0 else VidUtils.get_frame_rate(self.values.fps),
            "fps": float(self.values.fps),
            "frame_range": [start, end],
            "now": float(self.values.frame),
            "pace": float(self.values.pace),
        }

    @property
    def colors(self) -> Optional[str]:
        """The space the scene's colors are in; ``None`` where they are not managed (Rec.709)."""
        for node in self.every(self.MANAGES[1]):
            return (self.get(node, "workingSpaceName") or "ACEScg") if self.get(node, "cmEnabled") else None
        return "ACEScg"

    #: The node of a scene that says how its colors are managed, and its type.
    MANAGES = ("defaultColorMgtGlobals", "colorManagementGlobals")

    @classmethod
    @functools.lru_cache(maxsize=1)
    def managed(cls) -> SceneColors:
        """How a new scene of Maya's manages its colors: each setting of that node a person has."""
        rows = MaNodeTypes.get().rows(cls.MANAGES[1])
        return SceneColors({name: value for name, value in MaText.as_new(cls.MANAGES[0]).items() if MaEval.settable(name, rows[name])})

    def color_management(self) -> Optional[Dict[str, Any]]:
        """How the file has its colors managed, where that is not as in a new scene (``SceneColors.says``).
        A file that says nothing of it has what a new scene does."""
        node = next((node for node in self.every(self.MANAGES[1]) if node.values), None)
        if node is None:
            return None
        said = {name: (self.get(node, name), new) for name, new in self.managed().default.items()}
        return self.managed().says({name: bool(held) if isinstance(new, bool) else held for name, (held, new) in said.items() if held is not None})

    @staticmethod
    def worked(text: MaText) -> Tuple[str, str]:
        """The units of a length and of an angle *text* is worked in, by the short names."""
        held = text.worked
        length = MaEval.LENGTHS.get(held["linear"])
        named = (name for name, factor in MathUtils.LENGTH_UNIT_FACTORS.items() if factor == length)
        return next(named, "cm"), "rad" if held["angle"].startswith("rad") else "deg"

    def time_setup(self) -> Dict[str, Any]:
        """The setup the file states, as a host keeps one (its ``scene_settings``):
        ``fps``, the range played (``frame_start``, ``frame_end``), the range its animation
        spans (``anim_start``, ``anim_end``), the frame it was saved at (``frame_current``),
        the units it is worked in (``linear_unit``, ``angular_unit``: ``SceneUnit.says``), the size
        of its image (``image_size``: ``SceneImage``) and how its colors are managed
        (``color_management``: ``SceneColors``)."""
        played, (length, angle) = self.playback(), self.worked(self.scene)
        return {
            "fps": self.rate(),
            "frame_start": played["min"],
            "frame_end": played["max"],
            "anim_start": played["ast"],
            "anim_end": played["aet"],
            "frame_current": float(self.values.saved_frame),
            "linear_unit": self.LINEAR.says(length, self.scene.file_info.get(SceneUnit.KEPT)),
            "angular_unit": self.ANGULAR.says(angle),
            "image_size": self.IMAGE.says(self.image(), self.scene.file_info.get(SceneImage.KEPT)),
            "color_management": self.color_management(),
        }

    def rate(self) -> float:
        """The frames a second the file plays: its unit's, or those it says Maya has none for."""
        said = self.scene.file_info.get(SceneUnit.KEPT_RATE)
        if said and self.values.pace == 1.0 and MaEval.scales({**self.scene.units, "time": MaEval.rate(float(said))[0]})["time"] == self.values.ticks:
            return float(said)
        return float(self.values.fps)

    def image(self) -> str:
        """The size of the image the file is rendered at, in a word (``SceneImage``). A camera is
        framed by the whole's shape, whatever is said of a pixel's (measured in Maya 2025)."""
        held = self.scene.find("defaultResolution")
        if not held:
            return self.IMAGE.default
        wide, high, shape = (self.values.number(held[0], name) for name in ("width", "height", "deviceAspectRatio"))
        return SceneImage.word(wide, high, shape * high / wide)

    def span(self) -> Tuple[float, float]:
        """The whole frames that hold the range the file gives its animation, and every key that
        plays beyond it (``MaEval.keyed_range``): a person narrows a range to work on a part, and
        what is keyed outside it plays on there."""
        held, keyed = self.playback(), self.values.keyed_range or ()
        return float(math.floor(min((held["ast"], *keyed)))), float(math.ceil(max((held["aet"], *keyed))))

    def sized_at(self) -> float:
        """The frame of :meth:`span` all of the file is measured at (``MaEval.measured_at``), by the size of each node whose
        size plays: never the one it was saved at, which :meth:`time_setup` says."""
        values, span, own = self.values, self.span(), ("scaleX", "scaleY", "scaleZ")
        fed = {node: {plug: self.scene.nodes[node.sources[plug][0]] for plug in ("scale", *own) if plug in node.sources} for node in self.scene.nodes.values() if self.is_a(node, "transform")}

        def keys(by: Mapping[str, MaNode]) -> Optional[List[List[float]]]:
            """What the key curves *by* its plugs say of each axis, at the ends of the span too: one may go on past its keys."""
            said = {plug: values.curve(one).ys for plug, one in by.items() if values.is_motion(one.type)}
            return [[*said[plug], *values.played(by[plug], span)] if plug in said else [] for plug in own] if len(said) == len(by) and all(said.values()) else None

        def sizes(frame: float, those: List[MaNode]) -> List[List[float]]:
            values.go(frame)
            return [values.three(node, "scale") for node in those]

        stood = values.frame
        best = values.measured_at(span, {node: keys(by) for node, by in fed.items() if by}, sizes)
        values.go(stood)
        values.forget()  # what a solve gave is asked again: its settings may be told otherwise before it is
        return best

    def playback(self) -> Dict[str, float]:
        """What the file's own script node says is played (``min``, ``max``) and what its
        animation spans (``ast``, ``aet``), in the frames :attr:`values` tells."""
        held = {"min": 1.0, "max": 24.0, "ast": 1.0, "aet": 24.0}
        for node in self.scene.nodes.values():
            text = node.values.get("before") if node.type == "script" else None
            if isinstance(text, str) and "playbackOptions" in text:
                held.update({end: float(at) for end, at in re.findall(r"-(min|max|ast|aet)\s+(-?[\d.]+)", text)})
        return {end: at * self.values.pace for end, at in held.items()}

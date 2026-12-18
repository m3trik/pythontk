# !/usr/bin/python
# coding=utf-8
"""A Maya scene as its readers ask after it (:class:`MaScene`), answered from a ``.ma``'s
text (:class:`MaTextScene`)."""

import math
import re
from typing import Any, Dict, Iterator, List, Optional, Protocol, Tuple, runtime_checkable

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_math import Matrix
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaSkin
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.vid_utils._vid_utils import VidUtils

#: A node as the scene hands it out: a reader compares it and gives it back, no more.
Node = Any
#: A node and one of its attributes: its long name, an array's element with its index.
End = Tuple[Node, str]


@runtime_checkable
class MaScene(Protocol):
    """The nodes of a Maya scene and what they hold, for a reading that does not care
    whether Maya has it open or a file states it.

    Angles are in degrees, lengths in the scene's working unit and times in frames,
    matrices and a curve's points as Maya holds them (centimeters).
    """

    def every(self, kind: str) -> List[Node]:
        """The nodes of exactly the type *kind*, by name."""

    def named(self, name: str) -> List[Node]:
        """What *name*, or the end of a path, names."""

    def type(self, node: Node) -> str: ...

    def is_a(self, node: Node, kind: str) -> bool: ...

    def name(self, node: Node) -> str:
        """The shortest name that tells *node* from every other."""

    def path(self, node: Node) -> str:
        """*node*'s whole path (``|rig|ctrl``), its first where it has several."""

    def above(self, node: Node) -> Optional[Node]: ...

    def below(self, node: Node, kind: str = "dagNode") -> List[Node]:
        """What hangs right under *node*, of the type *kind* or one made of it."""

    def source(self, node: Node, attr: str) -> Optional[End]:
        """What is wired into *attr*, or the like child of what is wired into its compound."""

    def outs(self, node: Node) -> Dict[str, List[End]]:
        """``{attribute: what it is wired into}``, a compound's wire as its children's. A
        ``message`` is a reference and no value: left out."""

    def get(self, node: Node, attr: str) -> Any:
        """The value *attr* has now; a compound's, its children's."""

    def indices(self, node: Node, attr: str) -> List[int]:
        """The elements the array *attr* has."""

    def declared(self, node: Node, attr: str) -> Optional[Dict[str, Any]]:
        """What *attr* is: its ``type`` as Maya names it, ``keyable``, ``own`` (a person's, or
        a tool's), and where it has them its ``min``, ``max``, ``default``, ``enum``
        (``{name: value}``) and ``children``; ``None`` where *node* has none such."""

    def keys(self, curve: Node) -> List[List[float]]:
        """Each key of a driven curve: what drives it, its value, its tangents' angles in and out."""

    def expression(self, node: Node) -> str:
        """An expression's text, each plug by its name."""

    def curve(self, shape: Node) -> Dict[str, Any]:
        """A ``nurbsCurve``'s ``degree``, ``form`` (``open``, ``closed``, ``periodic``), ``knots``
        and ``cvs`` in its own space; empty where it is not known."""

    def skin(self, node: Node) -> Dict[str, Any]:
        """A ``skinCluster``'s ``joints`` (in order), what it ends in (``geometry``), and for each
        joint its ``binds``; its ``geom`` matrix, its ``method``, and ``weights``
        (``{point: {which joint: how much}}``)."""

    def world(self, node: Node) -> Matrix:
        """Where *node* stands now, its place in the working unit."""

    def go(self, frame: float) -> None:
        """Stand at *frame*."""

    def clock(self) -> Dict[str, Any]:
        """``app_version``, ``up_axis``, ``linear_unit``, ``time_unit``, ``fps``, ``frame_range``, ``now``."""


class MaTextScene:
    """A :class:`MaScene` of the text *scene*, worked out by *values*.

    Example:
        >>> MaRigReading(MaTextScene(MaText.load("O:/rig.ma"))).graph()["records"]
    """

    UNITS = {"centimeter": "cm", "meter": "m", "millimeter": "mm", "inch": "in", "foot": "ft", "yard": "yd", "kilometer": "km"}
    #: What Maya names an attribute's type, where the table has another word.
    KINDS = {"distance": "doubleLinear", "angle": "doubleAngle", "Boolean": "bool", "Int": "long", "Long": "long", "compound": "TdataCompound"}
    WHOLE = frozenset(("enum", "Int", "Long", "Short", "Byte", "Char"))
    FORMS = ("open", "closed", "periodic")

    def __init__(self, scene: MaText, values: Optional[MaEval] = None):
        self.scene, self.values = scene, values or MaEval(scene)
        self._every: Optional[Dict[str, List[MaNode]]] = None
        self._names: Dict[int, str] = {}

    # ------------------------------------------------------------------ nodes
    def every(self, kind: str) -> List[MaNode]:
        if self._every is None:
            split = re.compile(r"(\d+)").split
            held: Dict[str, List[MaNode]] = {}
            for node in sorted(self.scene.nodes.values(), key=lambda n: ([int(t) if t.isdecimal() else t for t in split(n.name)], n.id)):
                held.setdefault(node.type, []).append(node)
            self._every = held
        return list(self._every.get(kind, ()))

    def named(self, name: str) -> List[MaNode]:
        return self.scene.find(name)

    @staticmethod
    def type(node: MaNode) -> str:
        return node.type

    def is_a(self, node: MaNode, kind: str) -> bool:
        return self.scene.is_a(node, kind)

    def name(self, node: MaNode) -> str:
        held = self._names.get(node.id)
        if held is None:
            held = node.name
            others = [other for other in self.scene.find(node.name) if other is not node]
            if others and self.is_a(node, "dagNode"):
                parts = self.path(node)[1:].split("|")
                tails = ("|".join(parts[-take:]) for take in range(1, len(parts) + 1))
                held = next((tail for tail in tails if self.scene.find(tail) == [node]), self.path(node))
            self._names[node.id] = held
        return held

    def path(self, node: MaNode) -> str:
        if not self.is_a(node, "dagNode"):
            return node.name
        return "".join(f"|{self.scene.nodes[uid].name}" for uid in self.scene.chains(node.id)[0])

    def above(self, node: MaNode) -> Optional[MaNode]:
        return self.scene.nodes[node.parents[0]] if node.parents else None

    def below(self, node: MaNode, kind: str = "dagNode") -> List[MaNode]:
        return [kid for kid in (self.scene.nodes[uid] for uid in node.children) if self.is_a(kid, kind)]

    # ------------------------------------------------------------------ wires
    def source(self, node: MaNode, attr: str) -> Optional[Tuple[MaNode, str]]:
        return self.values.source(node, attr)

    def outs(self, node: MaNode) -> Dict[str, List[Tuple[MaNode, str]]]:
        out: Dict[str, List[Tuple[MaNode, str]]] = {}
        for plug, ends in node.outs.items():
            row = self.scene.row(node, MaText.leaf(plug))
            if row and row[1] == "message":
                continue
            mine = self._kids(node, plug)
            for uid, into in ends:
                there = self.scene.nodes[uid]
                theirs = self._kids(there, into) if mine else ()
                same = bool(mine) and len(mine) == len(theirs)
                for a, b in zip(mine, theirs) if same else ((plug, into),):
                    out.setdefault(a, []).append((there, b))
        return out

    def _kids(self, node: MaNode, plug: str) -> List[str]:
        """The plugs of *plug*'s children."""
        stem = f"{plug}." if plug.endswith("]") else MaText.stem(plug)
        return [stem + kid for kid in self.scene.children_of(node, MaText.leaf(plug))]

    # ------------------------------------------------------------------ what they hold
    def get(self, node: MaNode, attr: str) -> Any:
        return self._told(node, attr, self.values.get(node, attr))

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
        return {"angle": math.degrees, "distance": lambda v: v / self.values.length, "time": lambda v: v / self.values.ticks}.get(kind, float)(value)

    def indices(self, node: MaNode, attr: str) -> List[int]:
        return self.values.indices(node, attr)

    def declared(self, node: MaNode, attr: str) -> Optional[Dict[str, Any]]:
        attr = MaText.leaf(attr)
        row = self.scene.row(node, attr)
        if row is None:
            return None
        said = node.flags.get(attr, {}).get("keyable")
        kind = row[1][2:].lower() if row[1].startswith("t:") else self.KINDS.get(row[1], row[1][:1].lower() + row[1][1:])
        out: Dict[str, Any] = {"type": kind, "keyable": "k" in row[2] if said is None else said, "own": attr in node.added}
        out.update({side: value for side, value in (row[6] if len(row) > 6 else {}).items() if side in ("min", "max")})
        out["default"] = row[4] if isinstance(row[4], (int, float)) else 0.0
        if len(row) > 5 and row[5]:
            out["enum"] = {name: int(value) for value, name in row[5].items()}
        kids = self.scene.children_of(node, attr)
        if kids:
            out["children"] = list(kids)
        return out

    def keys(self, curve: MaNode) -> List[List[float]]:
        held = self.values.curve(curve)
        unit = self.values.shown(curve)

        def angles(side: int) -> Iterator[float]:
            # As a graph draws it: in the units shown, a driver's units counted as seconds.
            return (math.degrees(math.atan(held.slope_of(v) / unit / self.values.fps)) for v in held.tangents()[side])

        return [[float(x), y / unit, into, out] for x, y, into, out in zip(held.xs, held.ys, angles(0), angles(1))]

    def expression(self, node: MaNode) -> str:
        text = str(self.values.stored(node, "internalExpression") or "")
        reads = {plug: [(self.scene.nodes[uid], there)] for plug, (uid, there) in node.sources.items()}
        writes = {plug: [(self.scene.nodes[uid], there) for uid, there in ends] for plug, ends in node.outs.items()}
        for held, word, into in ((reads, "I", True), (writes, "O", False)):
            for plug, ends in held.items():
                found = re.fullmatch(r"(?:input|output)\[(\d+)\]", plug)
                if found and ends:
                    there, attr = self._beyond(*ends[0], into)
                    text = re.sub(rf"\.{word}\[{found.group(1)}\]", f"{self.name(there)}.{attr}", text)
        return text

    def _beyond(self, node: MaNode, attr: str, into: bool) -> Tuple[MaNode, str]:
        """Past ``unitConversion`` nodes, to what they carry."""
        while node.type == "unitConversion":
            if into:
                end = node.sources.get("input")
            else:
                end = next((end for end in node.outs.get("output", ())), None)
            if end is None:
                break
            node, attr = self.scene.nodes[end[0]], end[1]
        return node, attr

    def curve(self, shape: MaNode) -> Dict[str, Any]:
        held = MaCurveShape.of(self.values, shape)
        if held is None:
            return {}
        points = [[float(v) for v in point[:3]] for point in held.points]
        return {"degree": int(held.degree), "form": self.FORMS[held.form], "knots": [float(k) for k in held.knots], "cvs": points}

    def skin(self, node: MaNode) -> Dict[str, Any]:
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
        }

    def _ends_in(self, node: MaNode) -> List[MaNode]:
        """The shapes a deformer ends in."""
        out: List[MaNode] = []
        going, seen = [node], set()
        while going:
            one = going.pop(0)
            if one.id in seen:
                continue
            seen.add(one.id)
            for plug in sorted(p for p in one.outs if MaText.leaf(p) == "outputGeometry"):
                for uid, _into in one.outs[plug]:
                    there = self.scene.nodes[uid]
                    (out if self.is_a(there, "shape") else going).append(there)
        return out

    # ------------------------------------------------------------------ where and when
    def world(self, node: MaNode) -> Matrix:
        held = self.values.world(node)
        return [*held[:12], *(v / self.values.length for v in held[12:15]), held[15]]

    def go(self, frame: float) -> None:
        self.values.go(float(frame))

    def clock(self) -> Dict[str, Any]:
        units = self.scene.units
        start, end = self.span()
        return {
            "app_version": self.scene.file_info.get("version") or "",
            "up_axis": self.values.up,
            "linear_unit": self.UNITS.get(units["linear"], units["linear"]),
            "time_unit": units["time"] if self.values.pace == 1.0 else VidUtils.get_frame_rate(self.values.fps),
            "fps": float(self.values.fps),
            "frame_range": [start, end],
            "now": float(self.values.frame),
        }

    @property
    def colors(self) -> Optional[str]:
        """The space the scene's colors are in; ``None`` where they are not managed (Rec.709)."""
        for node in self.every("colorManagementGlobals"):
            return (self.get(node, "workingSpaceName") or "ACEScg") if self.get(node, "cmEnabled") else None
        return "ACEScg"

    def span(self) -> Tuple[float, float]:
        """The whole frames that hold the range the file gives its animation."""
        held = self.playback()
        return float(math.floor(held["ast"])), float(math.ceil(held["aet"]))

    def playback(self) -> Dict[str, float]:
        """What the file's own script node says is played (``min``, ``max``) and what its
        animation spans (``ast``, ``aet``), in the frames :attr:`values` tells."""
        held = {"min": 1.0, "max": 24.0, "ast": 1.0, "aet": 24.0}
        for node in self.scene.nodes.values():
            text = node.values.get("before") if node.type == "script" else None
            if isinstance(text, str) and "playbackOptions" in text:
                held.update({end: float(at) for end, at in re.findall(r"-(min|max|ast|aet)\s+(-?[\d.]+)", text)})
        return {end: at * self.values.pace for end, at in held.items()}

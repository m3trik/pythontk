# !/usr/bin/python
# coding=utf-8
"""The shapes a ``.ma`` holds: a mesh's faces, a curve's points, a skin's weights.

A shape is read as the file stores it. Modeling history is not run: a mesh whose last
state the file leaves to its history is taken from the nearest state stored upstream,
or made where the history starts from a primitive, and :attr:`MaMesh.behind` names
what was not applied.
"""

import math
import re
from bisect import bisect_right
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_text import MaNode

Point = Tuple[float, ...]


class MaSkin:
    """What a ``skinCluster`` holds."""

    def __init__(self, values: MaEval, node: MaNode):
        self.node = node
        #: ``{matrix index: the joint}``.
        self.joints: Dict[int, MaNode] = {}
        self.binds: Dict[int, Matrix] = {}
        self.moves: Dict[int, Matrix] = {}
        for i in values.indices(node, "matrix"):
            source = values.source(node, f"matrix[{i}]")
            if source is None:
                continue
            self.joints[i] = source[0]
            self.moves[i] = values.matrix(node, f"matrix[{i}]")
            self.binds[i] = values.matrix(node, f"bindPreMatrix[{i}]")
        self.geometry: Matrix = values.matrix(node, "geomMatrix")
        self.method = int(values.number(node, "skinningMethod"))
        key = (node.id, "weights")
        if key not in values.still:
            values.still[key] = self._weights(values, node)
        self.weights = values.still[key]

    @staticmethod
    def _weights(values: MaEval, node: MaNode) -> Dict[int, Dict[int, float]]:
        """``{point: {matrix index: weight}}``."""
        out: Dict[int, Dict[int, float]] = {}
        for first, _last, words in node.bulk.get("weightList[*].weights", ()):
            at, point, words = 0, first, list(words)
            while at < len(words):
                count = int(words[at])
                row = out.setdefault(point, {})
                for pair in range(at + 1, at + 1 + 2 * count, 2):
                    row[int(words[pair])] = float(words[pair + 1])
                at += 1 + 2 * count
                point += 1
        for name, value in node.values.items():
            hit = re.match(r"weightList\[(\d+)\]\.weights\[(\d+)\]$", name)
            if hit and isinstance(value, (int, float)):
                out.setdefault(int(hit.group(1)), {})[int(hit.group(2))] = float(value)
        for name, runs in node.bulk.items():
            hit = re.match(r"weightList\[(\d+)\]\.weights\[\*\]$", name)
            for first, _last, words in runs if hit else ():
                out.setdefault(int(hit.group(1)), {}).update({first + i: float(w) for i, w in enumerate(words)})
        return out

    def moved(self, points: Sequence[Point]) -> List[Point]:
        """*points* as the joints carry them (blended linearly)."""
        back = MaMatrix.inverse(self.geometry)
        steps = {i: MaMatrix.product(self.geometry, self.binds[i], self.moves[i], back) for i in self.joints}
        if self.method == 1:
            return self._turned(points, steps)
        out = []
        for at, point in enumerate(points):
            row = {i: w for i, w in self.weights.get(at, {}).items() if i in steps and w}
            total = sum(row.values())
            if not total:
                out.append(tuple(point[:3]))
                continue
            place = [0.0, 0.0, 0.0]
            for i, w in row.items():
                place = [a + w * b for a, b in zip(place, MaMatrix.point(point, steps[i]))]
            out.append(tuple(a + (1.0 - total) * b for a, b in zip(place, point)))
        return out


    def _turned(self, points: Sequence[Point], steps: Dict[int, Matrix]) -> List[Point]:
        """*points* blended by dual quaternions: what the joints stretch blends first, then
        how they turn and move."""
        parts = {i: MaMatrix.parts(m) for i, m in steps.items()}
        turns = {i: MaMatrix.quaternion(p[2]) for i, p in parts.items()}
        sizes = {i: MaMatrix.mul(MaMatrix.scaling(p[0]), MaMatrix.shearing(p[1])) for i, p in parts.items()}
        out = []
        for at, point in enumerate(points):
            row = {i: w for i, w in self.weights.get(at, {}).items() if i in steps and w}
            if not row:
                out.append(tuple(point[:3]))
                continue
            lead = turns[max(row, key=row.get)]
            real, dual, size = [0.0] * 4, [0.0] * 4, [0.0] * 16
            for i, w in row.items():
                x, y, z, s = turns[i]
                a, b, c = parts[i][3]
                w_turn = -w if sum(p * q for p, q in zip(turns[i], lead)) < 0 else w
                half = (
                    0.5 * (a * s + b * z - c * y), 0.5 * (b * s + c * x - a * z), 0.5 * (c * s + a * y - b * x),
                    -0.5 * (a * x + b * y + c * z),
                )  # fmt: skip
                real = [p + w_turn * q for p, q in zip(real, (x, y, z, s))]
                dual = [p + w_turn * q for p, q in zip(dual, half)]
                size = [p + w * q for p, q in zip(size, sizes[i])]
            long = math.sqrt(sum(v * v for v in real)) or 1.0
            x, y, z, s = (v / long for v in real)
            a, b, c, d = (v / long for v in dual)
            move = (2 * (a * s - d * x + c * y - b * z), 2 * (b * s - d * y + a * z - c * x), 2 * (c * s - d * z + b * x - a * y))
            place = MaMatrix.vector(MaMatrix.vector(point, size), MaMatrix.from_quaternion((x, y, z, s)))
            out.append(tuple(p + q for p, q in zip(place, move)))
        return out


class _History:
    """The way from a shape up to what it is made of."""

    #: Nodes that hand their geometry on as it is (what they add is not geometry).
    THROUGH = {
        "groupParts": "inputGeometry", "tweak": "input[{i}].inputGeometry", "polyTweakUV": "inputPolymesh",
        "polySoftEdge": "inputPolymesh", "createColorSet": "inputGeometry", "polyColorPerVertex": "inputPolymesh",
        "polyNormalPerVertex": "inputPolymesh", "polyAutoProj": "inputPolymesh", "polyPlanarProj": "inputPolymesh",
        "polyMapSew": "inputPolymesh", "polyMapSewMove": "inputPolymesh", "polyMapCut": "inputPolymesh", "polyLayoutUV": "inputPolymesh",
        "polyCylProj": "inputPolymesh", "polySphProj": "inputPolymesh", "polyCopyUV": "inputPolymesh", "polyMapDel": "inputPolymesh",
        "polyCreateUVSet": "inputPolymesh", "uvSetEditor": "inputGeometry",
    }  # fmt: skip
    #: The plug a node that does change it takes its geometry on.
    INTO = ("inputPolymesh", "input[{i}].inputGeometry", "inputGeometry", "inMesh", "inputMesh", "inputPoly[0]", "inputCurve")

    @classmethod
    def up(cls, values: MaEval, node: MaNode, plug: str) -> Optional[Tuple[MaNode, str, bool, str]]:
        """``(source node, its plug, whether *node* hands geometry on unchanged, the plug it
        takes it on)``."""
        index = plug.rpartition("[")[2].rstrip("]") if plug.endswith("]") else "0"
        through = cls.THROUGH.get(node.type)
        for name in [through] if through else cls.INTO:
            name = name.format(i=index)
            found = values.source(node, name)
            if found is not None:
                return found[0], found[1], bool(through), name
        return None


class MaCurveShape:
    """A NURBS curve: its points, and where it runs."""

    def __init__(self, degree: int, form: int, knots: List[float], points: List[Point]):
        self.degree, self.form, self.knots, self.points = degree, form, knots, points
        self._ends = [*knots[:1], *knots, *knots[-1:]]  # as the textbooks count them: one more at each end

    @classmethod
    def of(cls, values: MaEval, node: MaNode, plug: str = "local") -> Optional["MaCurveShape"]:
        """The curve *plug* of *node* gives; ``None`` where it is not known."""
        made = cls._of(values, node, plug, set())
        return made

    @classmethod
    def _of(cls, values: MaEval, node: MaNode, plug: str, seen: set) -> Optional["MaCurveShape"]:
        if node.id in seen:
            return None
        seen = seen | {node.id}
        if node.type in ("nurbsCurve", "bezierCurve"):
            fed = values.source(node, "create")
            curve = cls._of(values, *fed, seen) if fed else None
            if curve is None:
                key, stated = (node.id, "curve"), node.values.get("cached")
                if key not in values.still:
                    values.still[key] = cls.read(stated[1]) if isinstance(stated, tuple) and len(stated) == 2 else None
                held = values.still[key]
                curve = held and cls(held.degree, held.form, held.knots, held.points)
            elif fed:
                moves = values.run(node, "controlPoints", 3)
                if any(any(v) for v in moves.values()):
                    curve.points = [tuple(a + b for a, b in zip(p, moves.get(i, (0, 0, 0)))) for i, p in enumerate(curve.points)]
            if curve and plug.startswith("worldSpace"):
                which = int(plug.rpartition("[")[2].rstrip("]") or 0) if "[" in plug else 0
                return curve.through(values.world(node, which))
            return curve
        if node.type == "makeNurbCircle":
            return cls._circle(values, node)
        above = _History.up(values, node, plug)
        curve = cls._of(values, above[0], above[1], seen) if above else None
        if curve is None:
            return None
        if node.type == "skinCluster" and values.number(node, "envelope", 1.0):
            curve.points = MaSkin(values, node).moved(curve.points)
        elif node.type == "transformGeometry":
            m = values.matrix(node, "transform")
            return curve.through(MaMatrix.inverse(m) if values.get(node, "invertTransform") else m)
        return curve

    @classmethod
    def read(cls, words: Sequence[str]) -> "MaCurveShape":
        """The ``nurbsCurve`` data of a file: degree, spans, form, rational, dimension, the
        knots and the points."""
        degree, form, rational, size = int(words[0]), int(words[2]), words[3] == "yes", int(words[4])
        count = int(words[5])
        knots = [float(w) for w in words[6 : 6 + count]]
        at = 6 + count
        total, wide = int(words[at]), size + (1 if rational else 0)
        numbers = [float(w) for w in words[at + 1 : at + 1 + total * wide]]
        points = []
        for i in range(total):
            row = numbers[i * wide : (i + 1) * wide]
            weight = row[-1] if rational else 1.0
            points.append(tuple(v / (weight or 1.0) for v in row[:size]) + (0.0,) * (3 - size))
        return cls(degree, form, knots, points)

    @classmethod
    def _circle(cls, values: MaEval, node: MaNode) -> "MaCurveShape":
        """``makeNurbCircle``: periodic points on a circle about the node's normal."""
        sections, degree = int(values.number(node, "sections", 8)), int(values.number(node, "degree", 3))
        radius = values.number(node, "radius", 1.0)
        step = 2 * math.pi / sections
        # A cubic's points stand outside the circle its curve passes through.
        out = radius * 3 / (2 + math.cos(step)) if degree == 3 else radius
        lead = 1 if degree == 3 else 0
        points = [(out * math.cos(step * (i - lead) + math.pi / 2), out * math.sin(step * (i - lead) + math.pi / 2), 0.0) for i in range(sections + degree)]
        turn, center = MaMatrix.between((0.0, 0.0, 1.0), values.three(node, "normal")), values.three(node, "center")
        knots = [float(i - degree + 1) for i in range(sections + 2 * degree - 1)]
        curve = cls(degree, 2, knots, points)
        return curve.through(MaMatrix.mul(turn, MaMatrix.translation(center)))

    def through(self, m: Matrix) -> "MaCurveShape":
        return MaCurveShape(self.degree, self.form, self.knots, [MaMatrix.point(p, m) for p in self.points])

    @property
    def spans(self) -> int:
        return len(self.points) - self.degree

    @property
    def domain(self) -> Tuple[float, float]:
        return self.knots[self.degree - 1], self.knots[len(self.knots) - self.degree]

    def at(self, u: float, slope: bool = False) -> Point:
        """The point at parameter *u*; with *slope*, the derivative there."""
        d, knots = self.degree, self._ends
        k = bisect_right(knots, u, d + 1, max(len(self.points), d + 1)) - 1
        held = self.points[k - d : k + 1]
        if slope:
            held = [
                [d * (b - a) / ((knots[j + 1 + k] - knots[j + 1 + k - d]) or 1.0) for a, b in zip(held[j], held[j + 1])] for j in range(d)
            ]
            knots, k, d = knots[1:-1], k - 1, d - 1
        for r in range(1, d + 1):
            for j in range(d, r - 1, -1):
                span = knots[j + 1 + k - r] - knots[j + k - d]
                t = (u - knots[j + k - d]) / span if span else 0.0
                a, b, s = held[j - 1], held[j], 1 - t
                held[j] = (s * a[0] + t * b[0], s * a[1] + t * b[1], s * a[2] + t * b[2]) if len(a) == 3 else [s * p + t * q for p, q in zip(a, b)]
        return tuple(held[d])

    #: Gauss-Legendre, 5 points: exact to the 9th degree on a span.
    GAUSS = (
        (0.0, 0.5688888888888889), (0.5384693101056831, 0.47862867049936647), (-0.5384693101056831, 0.47862867049936647),
        (0.9061798459386640, 0.23692688505618908), (-0.9061798459386640, 0.23692688505618908),
    )  # fmt: skip

    @staticmethod
    @lru_cache(maxsize=256)
    def _speeds(degree: int, knots: Tuple[float, ...], count: int) -> Tuple[Any, Any]:
        """``(the rows that give a curve's derivative at each point its length is read at,
        off its points; each one's share of the length)``: the same at every frame."""
        rows, shares = [], []
        own = MaCurveShape(degree, 1, list(knots), [tuple(float(i == j) for j in range(count)) for i in range(count)])
        low, high = own.domain
        stops = sorted({k for k in knots if low <= k <= high} | {low, high})
        parts = 1 if degree == 1 else 4
        for a, b in zip(stops, stops[1:]):
            half = (b - a) / parts / 2
            for i in range(parts):
                for node, weight in MaCurveShape.GAUSS:
                    rows.append(own.at(a + half * (2 * i + 1 + node), slope=True))
                    shares.append(weight * half)
        return np.array(rows), np.array(shares)

    def length(self) -> float:
        rows, shares = self._speeds(self.degree, tuple(self.knots), len(self.points))
        return float(np.sqrt(((rows @ np.array(self.points)) ** 2).sum(axis=1)) @ shares) if len(rows) else 0.0

    def along(self, share: float) -> float:
        """The parameter at *share* (0..1) of the curve's length."""
        rows, shares = self._speeds(self.degree, tuple(self.knots), len(self.points))
        (low, high), wide = self.domain, len(self.GAUSS)
        if not len(rows) or share <= 0.0 or share >= 1.0:
            return high if share >= 1.0 else low
        parts = (np.sqrt(((rows @ np.array(self.points)) ** 2).sum(axis=1)) * shares).reshape(-1, wide).sum(axis=1)
        halves = shares.reshape(-1, wide).sum(axis=1)  # how much of the domain each part spans
        want = share * parts.sum()
        at = int(np.searchsorted(np.cumsum(parts), want))
        start, end = low + halves[:at].sum(), low + halves[: at + 1].sum()
        want -= parts[:at].sum()

        def reached(u: float) -> float:
            half = (u - start) / 2
            speeds = (self.at(start + half * (1 + node), slope=True) for node, _weight in self.GAUSS)
            return half * sum(weight * math.sqrt(MaMatrix.dot(s, s)) for s, (_node, weight) in zip(speeds, self.GAUSS))

        near, far = start, end
        for _ in range(50):
            middle = (near + far) / 2
            near, far = (middle, far) if reached(middle) < want else (near, middle)
        return (near + far) / 2

    def stride(self, u: float, reach: float) -> Tuple[Optional[float], Point]:
        """``(parameter, point)`` of the first place past *u* that stands *reach* from where
        the curve is at *u*; past the end, ``None`` and the point straight on from it."""
        here, end = self.at(u), self.domain[1]

        def gap(v: float) -> Tuple[float, Point]:
            point = self.at(v)
            return math.dist(here, point) - reach, point

        slope = self.at(u, slope=True)
        near, step = u, reach / (math.sqrt(MaMatrix.dot(slope, slope)) or 1.0)
        far = None
        while far is None:  # walk until a step goes past it
            at = min(near + step, end)
            short, point = gap(at)
            if short >= 0:
                far = at
            elif at >= end:
                slope = self.at(end, slope=True)
                size = math.sqrt(MaMatrix.dot(slope, slope)) or 1.0
                return None, tuple(p - s / size * short for p, s in zip(point, slope))
            else:
                near = at
        for _ in range(60):
            if abs(short) < 1e-9 or far - near < 1e-14:
                break
            slope, way = self.at(at, slope=True), [b - a for a, b in zip(here, point)]
            pace = MaMatrix.dot(slope, way) / (math.sqrt(MaMatrix.dot(way, way)) or 1.0)
            at = at - short / pace if pace else near
            if not near < at < far:
                at = (near + far) / 2
            short, point = gap(at)
            near, far = (at, far) if short < 0 else (near, at)
        return at, point


class MaMesh:
    """A mesh: its points, faces, hard edges, UV and color sets and locked normals."""

    def __init__(self) -> None:
        self.points: List[Point] = []
        self.faces: List[List[int]] = []  # each face's points, in order
        self.edges: List[Tuple[int, int, bool]] = []  # (from, to, hard)
        self.face_edges: List[List[int]] = []
        #: ``[(name, its points, each face's points of it or None)]``.
        self.uv_sets: List[Tuple[str, List[Point], List[Optional[List[int]]]]] = []
        self.color_sets: List[Tuple[str, List[Point], List[Optional[List[int]]]]] = []
        #: Each face corner's locked normal, face by face; empty where none is.
        self.normals: List[Optional[Point]] = []
        self.behind: List[str] = []  # the history that was not applied
        self.holed: Set[int] = set()  # the faces with a hole, read without it
        #: Each node above it, nearest first: ``(it, the node its geometry goes into, the
        #: plug it goes in on)``.
        self.above: List[Tuple[MaNode, MaNode, str]] = []
        #: What deforms it, in order, and the skin among them.
        self.deforms: List[MaNode] = []
        self.skin: Optional[MaNode] = None

    @classmethod
    def of(cls, values: MaEval, node: MaNode) -> Optional["MaMesh"]:
        """*node*'s mesh as the file stores it, before any skin or blend shape; ``None``
        where the file stores none."""
        at, plug, seen = node, "outMesh", set()
        mesh: Optional[MaMesh] = None
        steps: List[Tuple[MaNode, str]] = []  # what stands between the mesh found and *node*
        deforms: List[MaNode] = []
        way: List[Tuple[MaNode, MaNode, str]] = []
        while at.id not in seen:
            seen.add(at.id)
            if at.type == "mesh":
                fed = values.source(at, "inMesh")
                mesh = cls._stored(values, at) or mesh
                if mesh is not None and (fed is None or at is not node):
                    break
                if fed is None:
                    break
                if mesh is not None:
                    steps, deforms = [], []
                way.append((fed[0], at, "inMesh"))
                at, plug = fed
                continue
            mesh_made = _Primitives.make(values, at)
            if mesh_made is not None:
                mesh = mesh_made
                break
            above = _History.up(values, at, plug)
            if values.scene.is_a(at, "geometryFilter"):
                if at.type != "tweak":
                    deforms.append(at)
            elif not (above and above[2]):
                steps.append((at, plug))
            if above is None:
                break
            way.append((above[0], at, above[3]))
            at, plug = above[0], above[1]
        if mesh is None:
            return None
        mesh.above = way
        for step, _plug in reversed(steps):
            if not mesh._worked(values, step):
                mesh.behind.append(step.name)
        mesh.deforms = deforms[::-1]
        mesh.skin = next((d for d in deforms if d.type == "skinCluster"), None)
        return mesh

    def _worked(self, values: MaEval, step: MaNode) -> bool:
        """Apply the modeling node *step*, where it only moves points or turns faces."""
        if self.behind:
            return False  # what is under it is not what Maya gave it
        if step.type == "transformGeometry":
            m = values.matrix(step, "transform")
            m = MaMatrix.inverse(m) if values.get(step, "invertTransform") else m
            self.points = [MaMatrix.point(p, m) for p in self.points]
            return True
        if step.type == "polyTweak":
            for i, move in values.run(step, "tweak", 3).items():
                if i < len(self.points):
                    self.points[i] = tuple(a + b for a, b in zip(self.points[i], move))
            return True
        return False

    @classmethod
    def _stored(cls, values: MaEval, node: MaNode) -> Optional["MaMesh"]:
        faces = [run for run in node.bulk.get("face[*]", ())]
        single = [(int(name[5:-1]), value) for name, value in node.values.items() if re.match(r"face\[\d+\]$", name)]
        if not faces and not single:
            return None
        mesh = cls()
        mesh.points = [tuple(v) for _i, v in sorted(values.run(node, "vrts", 3).items())]
        moved = values.run(node, "pnts", 3)
        for i, move in moved.items():
            if any(move) and i < len(mesh.points):
                mesh.points[i] = tuple(a + b for a, b in zip(mesh.points[i], move))
        mesh.edges = [(int(a), int(b), not int(c)) for _i, (a, b, c) in sorted(values.run(node, "edge", 3).items())]
        mesh._read_faces([w for _f, _l, words in sorted(faces, key=lambda r: r[0]) for w in words] + [w for _i, v in sorted(single) for w in v[1]])
        for i in values.indices(node, "uvSet"):
            name = values.get(node, f"uvSet[{i}].uvSetName") or f"map{i + 1}"
            held = [tuple(v) for _i, v in sorted(values.run(node, f"uvSet[{i}].uvSetPoints", 2).items())]
            ids = mesh._uv_ids.get(i, {})
            if held:
                mesh.uv_sets.append((name, held, [ids.get(f) for f in range(len(mesh.faces))]))
        for i in values.indices(node, "colorSet"):
            name = values.get(node, f"colorSet[{i}].colorName") or f"colorSet{i + 1}"
            held = [tuple(v) for _i, v in sorted(values.run(node, f"colorSet[{i}].colorSetPoints", 4).items())]
            ids = mesh._color_ids.get(i, {})
            if held:
                mesh.color_sets.append((name, held, [ids.get(f) for f in range(len(mesh.faces))]))
        stated = values.run(node, "normals", 3)
        if any(v[0] < 1e19 for v in stated.values()):
            ids = mesh.corner_fans()
            mesh.normals = [tuple(stated[i]) if i in stated and stated[i][0] < 1e19 else None for i in ids]
        return mesh

    def _read_faces(self, words: Sequence[str]) -> None:
        """``polyFaces`` words: ``f`` a face's edges, ``h`` those of a hole in it, ``mu`` /
        ``mc`` a set's points for the corners of either."""
        self._uv_ids: Dict[int, Dict[int, List[int]]] = {}
        self._color_ids: Dict[int, Dict[int, List[int]]] = {}
        at, hole = 0, False
        while at < len(words):
            word = words[at]
            if word in ("f", "h"):
                count, hole = int(words[at + 1]), word == "h"
                if hole:
                    self.holed.add(len(self.faces) - 1)
                else:
                    edges = [int(w) for w in words[at + 2 : at + 2 + count]]
                    self.faces.append([self.edges[e][0] if e >= 0 else self.edges[-e - 1][1] for e in edges])
                    self.face_edges.append([e if e >= 0 else -e - 1 for e in edges])
                at += 2 + count
            elif word in ("mu", "mc"):
                which, count = int(words[at + 1]), int(words[at + 2])
                held = self._uv_ids if word == "mu" else self._color_ids
                if not hole:
                    held.setdefault(which, {})[len(self.faces) - 1] = [int(w) for w in words[at + 3 : at + 3 + count]]
                at += 3 + count
            elif word == "fc":
                at += 2 + int(words[at + 1])
            else:
                at += 1

    def corner_fans(self) -> List[int]:
        """Each face corner's normal, by number: corners at one point share one where only
        soft edges part their faces; numbered as they come, face by face."""
        corners: Dict[Tuple[int, int], int] = {}  # (face, point) -> corner
        beside: Dict[Tuple[int, int], List[int]] = {}  # (edge, point) -> corners there
        at = 0
        for face, (loop, edges) in enumerate(zip(self.faces, self.face_edges)):
            for i, point in enumerate(loop):
                corners[(face, i)] = at
                for edge in (edges[i], edges[i - 1]):
                    beside.setdefault((edge, point), []).append(at)
                at += 1
        lead = list(range(at))

        def top(i: int) -> int:
            while lead[i] != i:
                lead[i] = lead[lead[i]]
                i = lead[i]
            return i

        for (edge, _point), held in beside.items():
            if not self.edges[edge][2]:
                for other in held[1:]:
                    a, b = top(held[0]), top(other)
                    if a != b:
                        lead[max(a, b)] = min(a, b)
        numbers: Dict[int, int] = {}
        return [numbers.setdefault(top(i), len(numbers)) for i in range(at)]


    def corner_normals(self) -> List[Point]:
        """Each face corner's normal as Maya shows it: the locked one, else the faces about
        it that no hard edge parts, weighed by their area and their angle there."""
        fans, at = self.corner_fans(), 0
        sums: Dict[int, List[float]] = {}
        shares: List[Point] = []
        for loop in self.faces:
            ring = [self.points[i] for i in loop]
            n = [0.0, 0.0, 0.0]
            for (ax, ay, az), (bx, by, bz) in zip(ring, [*ring[1:], ring[0]]):
                n[0] += (ay - by) * (az + bz)
                n[1] += (az - bz) * (ax + bx)
                n[2] += (ax - bx) * (ay + by)
            for i, here in enumerate(ring):
                a = [p - q for p, q in zip(ring[i - 1], here)]
                b = [p - q for p, q in zip(ring[(i + 1) % len(ring)], here)]
                size = math.sqrt(MaMatrix.dot(a, a) * MaMatrix.dot(b, b))
                angle = math.acos(min(max(MaMatrix.dot(a, b) / size, -1.0), 1.0)) if size else 0.0
                held = sums.setdefault(fans[at], [0.0, 0.0, 0.0])
                for k in range(3):
                    held[k] += n[k] * angle
                shares.append(tuple(n))
                at += 1
        out = []
        for i, fan in enumerate(fans):
            stated = self.normals[i] if self.normals else None
            n = stated or sums[fan]
            size = math.sqrt(MaMatrix.dot(n, n))
            if not size:
                n, size = shares[i], math.sqrt(MaMatrix.dot(shares[i], shares[i])) or 1.0
            out.append((n[0] / size, n[1] / size, n[2] / size))
        return out

    @staticmethod
    def under(values: MaEval, node: MaNode) -> Iterator[MaNode]:
        """The shapes a transform draws, its intermediate ones left out."""
        for uid in node.children:
            kid = values.scene.nodes[uid]
            if values.scene.is_a(kid, "shape") and not values.get(kid, "intermediateObject"):
                yield kid

    @staticmethod
    def group_faces(words: Sequence[Any]) -> List[int]:
        """The faces a ``componentList`` names (``"f[0:5]"``); empty for other components."""
        out: List[int] = []
        for word in words:
            hit = re.match(r"f\[(\d+)(?::(\d+))?\]$", str(word))
            if hit:
                out.extend(range(int(hit.group(1)), int(hit.group(2) or hit.group(1)) + 1))
        return out


class _Primitives:
    """The meshes Maya's creation nodes make, whose result no file stores: point for
    point, face for face and UV for UV as Maya numbers them."""

    @classmethod
    def make(cls, values: MaEval, node: MaNode) -> Optional[MaMesh]:
        build = getattr(cls, f"_{node.type}", None)
        if build is None:
            return None
        mesh = cls._built(*build(lambda name, default=0.0: values.number(node, name, default)))
        x, y, z = values.three(node, "axis")
        size = math.sqrt(x * x + y * y + z * z)
        if size and y / size < 1 - 1e-12:
            # The shortest turn from Y to the axis.
            turn = (z / size, 0.0, -x / size, 1 + y / size) if y / size > -1 + 1e-12 else (1.0, 0.0, 0.0, 0.0)
            long = math.sqrt(sum(v * v for v in turn))
            around = MaMatrix.from_quaternion([v / long for v in turn])
            mesh.points = [MaMatrix.point(p, around) for p in mesh.points]
        return mesh

    @staticmethod
    def _built(points, faces, uvs, uv_faces, soft) -> MaMesh:
        mesh = MaMesh()
        mesh.points, mesh.faces = points, faces
        found: Dict[Tuple[int, int], int] = {}
        for loop in faces:
            edges = []
            for a, b in zip(loop, [*loop[1:], loop[0]]):
                key = (min(a, b), max(a, b))
                if key not in found:
                    found[key] = len(mesh.edges)
                    mesh.edges.append((a, b, not soft(a, b)))
                edges.append(found[key])
            mesh.face_edges.append(edges)
        mesh.uv_sets = [("map1", uvs, uv_faces)]
        return mesh

    class _Sides:
        """Flat grids that share the points, and the UVs, they meet at."""

        def __init__(self) -> None:
            self.points: List[Point] = []
            self.uvs: List[Point] = []
            self.faces: List[List[int]] = []
            self.uv_faces: List[List[int]] = []
            self._at: Dict[tuple, int] = {}

        def _one(self, held: List[Point], point: Point) -> int:
            key = (id(held), *(round(c, 9) for c in point))
            if key not in self._at:
                self._at[key] = len(held)
                held.append(point)
            return self._at[key]

        def add(self, across: int, down: int, place, left: float, low: float, wide: float, high: float, back: bool = False) -> None:
            rows = [[self._one(self.points, place(i / across, j / down)) for i in range(across + 1)] for j in range(down + 1)]
            flat = [
                [self._one(self.uvs, (left + wide * i / across, low + high * j / down)) for i in range(across + 1)]
                for j in range(down + 1)
            ]
            for j in range(down):
                for i in reversed(range(across)) if back else range(across):
                    for held, out in ((rows, self.faces), (flat, self.uv_faces)):
                        out.append([held[j][i], held[j][i + 1], held[j + 1][i + 1], held[j + 1][i]])

    @classmethod
    def _polyCube(cls, of):
        w, h, d = of("width", 1.0) / 2, of("height", 1.0) / 2, of("depth", 1.0) / 2
        sw, sh, sd = (int(of(f"subdivisions{n}", 1)) for n in ("Width", "Height", "Depth"))
        left, front, right, rows = 0.33, 1 / 3, 1 - 0.33 - 1 / 3, (0.25,) * 4
        edge = 0.0
        if int(of("createUVs", 3)) == 4:  # each side in proportion
            unit = 1 / max(2 * (2 * h + 2 * d), 2 * w + 4 * d)
            left = right = 2 * d * unit
            front, rows = 2 * w * unit, (2 * h * unit, 2 * d * unit) * 2
            edge = (1 - left - front - right) / 2
        flat, low = cls._Sides(), 0.0
        for down, high, place in (
            (sh, rows[0], lambda u, v: (w * (2 * u - 1), h * (2 * v - 1), d)),
            (sd, rows[1], lambda u, v: (w * (2 * u - 1), h, d * (1 - 2 * v))),
            (sh, rows[2], lambda u, v: (w * (2 * u - 1), h * (1 - 2 * v), -d)),
            (sd, rows[3], lambda u, v: (w * (2 * u - 1), -h, d * (2 * v - 1))),
        ):
            flat.add(sw, down, place, edge + left, low, front, high)
            low += high
        flat.add(sd, sh, lambda u, v: (w, h * (2 * v - 1), d * (1 - 2 * u)), edge + left + front, 0.0, right, rows[0], back=True)
        flat.add(sd, sh, lambda u, v: (-w, h * (2 * v - 1), d * (2 * u - 1)), edge, 0.0, left, rows[0])
        sides = [{k for k, (v, e) in enumerate(zip(p, (w, h, d))) if abs(abs(v) - e) < 1e-9} for p in flat.points]
        same = lambda a, b: {k for k in sides[a] & sides[b] if flat.points[a][k] * flat.points[b][k] >= 0}  # noqa: E731
        return flat.points, flat.faces, flat.uvs, flat.uv_faces, lambda a, b: len(same(a, b)) < 2

    @classmethod
    def _polyPlane(cls, of):
        w, h = of("width", 1.0) / 2, of("height", 1.0) / 2
        flat = cls._Sides()
        across, down = int(of("subdivisionsWidth", 10)), int(of("subdivisionsHeight", 10))
        flat.add(across, down, lambda u, v: (w * (2 * u - 1), 0.0, h * (1 - 2 * v)), 0.0, 0.0, 1.0, 1.0)
        return flat.points, flat.faces, flat.uvs, flat.uv_faces, lambda a, b: True

    class _Lathe:
        """Rings about Y, from the bottom up, closed by a face, a fan or nothing."""

        def __init__(self, around: int):
            self.around = around
            self.points: List[Point] = []
            self.uvs: List[Point] = []
            self.faces: List[List[int]] = []
            self.uv_faces: List[List[int]] = []

        def ring(self, radius: float, height: float) -> int:
            first, step = len(self.points), 2 * math.pi / self.around
            self.points += [(radius * math.cos(step * k), height, -radius * math.sin(step * k)) for k in range(1, self.around + 1)]
            return first

        def flat_ring(self, center: Point, wide: float, high: float) -> int:
            """A ring's UVs on a cap."""
            first, step = len(self.uvs), 2 * math.pi / self.around
            self.uvs += [
                (center[0] + wide * math.cos(step * k), center[1] - high * math.sin(step * k)) for k in range(1, self.around + 1)
            ]
            return first

        def row(self, low: float, high: float, v: float) -> int:
            """A ring's UVs on the side: one more than its points."""
            first = len(self.uvs)
            self.uvs += [(low + (high - low) * i / self.around, v) for i in range(self.around + 1)]
            return first

        def band(self, lower: int, upper: int, low_uv, high_uv) -> None:
            """The faces between two rings; each UV end ``corner -> UV``."""
            for i in range(self.around):
                k = (i + 1) % self.around
                self.faces.append([lower + i, lower + k, upper + k, upper + i])
                self.uv_faces.append([low_uv(i), low_uv(i + 1), high_uv(i + 1), high_uv(i)])

        def close(self, ring: int, top: bool, uv, pole: Optional[int] = None, pole_uv=None) -> None:
            """Over *ring* one face, or a fan to point *pole*."""
            n = self.around
            if pole is None:
                turn = range(n) if top else [-k % n for k in range(n)]
                self.faces.append([ring + k for k in turn])
                self.uv_faces.append([uv(k) for k in turn])
                return
            for i in range(n):
                ends = (i, i + 1) if top else (i + 1, i)
                self.faces.append([ring + k % n for k in ends] + [pole])
                self.uv_faces.append([uv(k) for k in ends] + [pole_uv(i)])

    @classmethod
    def _polyCylinder(cls, of):
        radius, height = of("radius", 1.0), of("height", 2.0)
        around, up, caps = int(of("subdivisionsAxis", 20)), int(of("subdivisionsHeight", 1)), int(of("subdivisionsCaps"))
        if int(of("createUVs", 2)) == 3:
            across, low, wide, high, sides, stop = 0.5, 0.15625, 0.15625, 0.15625, (0.375, 0.625), (0.3125, 0.6875)
        else:
            across, low, wide, high, sides, stop = 0.50188, 0.125, 0.5, 0.125, (0.0, 1.0), (0.25, 0.75)
        turned, rows = cls._Lathe(around), max(caps, 1)
        shares = [(k + 1) / rows for k in range(rows)]
        under = [turned.flat_ring((across, low), wide * s, high * s) for s in shares]
        walls = [turned.row(*sides, stop[0] + (stop[1] - stop[0]) * j / up) for j in range(up + 1)]
        over = [turned.flat_ring((across, 1 - low), wide * s, high * s) for s in reversed(shares)]
        rings = [turned.ring(radius * s, -height / 2) for s in shares[:-1]]
        rings += [turned.ring(radius, height * (j / up - 0.5)) for j in range(up + 1)]
        rings += [turned.ring(radius * s, height / 2) for s in reversed(shares[:-1])]
        under_at = [lambda k, f=first: f + k % around for first in under]
        walls_at = [lambda k, f=first: f + k for first in walls]
        over_at = [lambda k, f=first: f + (around - 2 - k) % around for first in over]
        uv_rows = [*zip(under_at, under_at[1:]), *zip(walls_at, walls_at[1:]), *zip(over_at, over_at[1:])]
        for (a, b), (low_uv, high_uv) in zip(zip(rings, rings[1:]), uv_rows):
            turned.band(a, b, low_uv, high_uv)
        if caps:
            poles, first = (len(turned.points), len(turned.points) + 1), len(turned.uvs)
            turned.points += [(0.0, -height / 2, 0.0), (0.0, height / 2, 0.0)]
            turned.uvs += [(0.5, low), (0.5, 1 - low)]
            turned.close(rings[0], False, under_at[0], poles[0], lambda _i: first)
            turned.close(rings[-1], True, over_at[-1], poles[1], lambda _i: first + 1)
        else:
            turned.close(rings[0], False, under_at[0])
            turned.close(rings[-1], True, over_at[-1])
        rims = [range(rings[rows - 1 + j], rings[rows - 1 + j] + around) for j in (0, up)]
        walls, steep = range(rims[0][0], rims[1][-1] + 1), 360 / around > 30  # an edge Maya makes hard
        hard = lambda a, b: any(a in r and b in r for r in rims) or (steep and a in walls and b in walls and abs(a - b) == around)  # noqa: E731
        return turned.points, turned.faces, turned.uvs, turned.uv_faces, lambda a, b: not hard(a, b)

    @classmethod
    def _polyCone(cls, of):
        radius, height = of("radius", 1.0), of("height", 2.0)
        around, up, caps = int(of("subdivisionsAxis", 20)), int(of("subdivisionsHeight", 1)), int(of("subdivisionsCap"))
        turned, rows = cls._Lathe(around), max(caps, 1)
        shares = [(k + 1) / rows for k in range(rows)]
        under = [turned.flat_ring((0.50188, 0.25), 0.5 * s, 0.25 * s) for s in shares]
        walls = [turned.row(0.5 * j / up, 1 - 0.5 * j / up, 0.5 + 0.5 * j / up) for j in range(up)]
        rings = [turned.ring(radius * s, -height / 2) for s in shares[:-1]]
        rings += [turned.ring(radius * (1 - j / up), height * (j / up - 0.5)) for j in range(up)]
        under_at = [lambda k, f=first: f + k % around for first in under]
        walls_at = [lambda k, f=first: f + k for first in walls]
        for (a, b), (low_uv, high_uv) in zip(zip(rings, rings[1:]), [*zip(under_at, under_at[1:]), *zip(walls_at, walls_at[1:])]):
            turned.band(a, b, low_uv, high_uv)
        if caps:
            turned.points.append((0.0, -height / 2, 0.0))
            turned.uvs.append((0.5, 0.25))
            turned.close(rings[0], False, under_at[0], len(turned.points) - 1, lambda _i, f=len(turned.uvs) - 1: f)
        else:
            turned.close(rings[0], False, under_at[0])
        turned.points.append((0.0, height / 2, 0.0))
        turned.uvs.append((0.5, 1.0))
        turned.close(rings[-1], True, walls_at[-1], len(turned.points) - 1, lambda _i, f=len(turned.uvs) - 1: f)
        rim = range(rings[rows - 1], rings[rows - 1] + around)
        tip, steep = len(turned.points) - 1, 360 / around > 30  # an edge Maya makes hard
        return turned.points, turned.faces, turned.uvs, turned.uv_faces, lambda a, b: not (a in rim and b in rim or steep and tip in (a, b))

    @classmethod
    def _polySphere(cls, of):
        radius, around, up = of("radius", 1.0), int(of("subdivisionsAxis", 20)), int(of("subdivisionsHeight", 20))
        turned = cls._Lathe(around)
        angles = [math.pi * (j / up - 0.5) for j in range(1, up)]
        rings = [turned.ring(radius * math.cos(a), radius * math.sin(a)) for a in angles]
        rows_at = [lambda k, f=turned.row(0.0, 1.0, j / up): f + k for j in range(1, up)]
        for (a, b), (low_uv, high_uv) in zip(zip(rings, rings[1:]), zip(rows_at, rows_at[1:])):
            turned.band(a, b, low_uv, high_uv)
        for ring, row, top in ((rings[0], rows_at[0], False), (rings[-1], rows_at[-1], True)):
            first = len(turned.uvs)
            turned.points.append((0.0, radius if top else -radius, 0.0))
            turned.uvs += [((i + 0.5) / around, float(top)) for i in range(around)]
            turned.close(ring, top, row, len(turned.points) - 1, lambda i, f=first: f + i)
        return turned.points, turned.faces, turned.uvs, turned.uv_faces, lambda a, b: 360 / around <= 30

    @classmethod
    def _polyTorus(cls, of):
        radius, section, twist = of("radius", 1.0), of("sectionRadius", 0.5), of("twist")
        around, up = int(of("subdivisionsAxis", 20)), int(of("subdivisionsHeight", 20))
        turned = cls._Lathe(around)
        turns = [2 * math.pi * j / up + twist for j in range(up)]
        rings = [turned.ring(radius - section * math.cos(t), section * math.sin(t)) for t in turns]
        rows = [turned.row(0.0, 1.0, 1 - j / up) for j in range(up + 1)]
        for j in range(up):
            a, b = rings[j], rings[(j + 1) % up]
            for i in range(around):
                k = (i + 1) % around
                turned.faces.append([a + k, a + i, b + i, b + k])
                turned.uv_faces.append([rows[j] + i + 1, rows[j] + i, rows[j + 1] + i, rows[j + 1] + i + 1])
        return turned.points, turned.faces, turned.uvs, turned.uv_faces, lambda a, b: 360 / around <= 30

# !/usr/bin/python
# coding=utf-8
"""The shapes a ``.ma`` holds: a mesh's faces, a curve's points, a skin's weights.

A shape is read as the file stores it. Modeling history is not run: a mesh whose last
state the file leaves to its history is taken from the nearest state stored upstream,
or made where the history starts from a primitive, and :attr:`MaMesh.behind` names
what was not applied.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from copy import copy
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_blend_shape import MaBlendShape
from pythontk.file_utils.ma_file.ma_mesh_steps import MaMeshSteps
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_text import MaNode
from pythontk.math_utils._math_utils import MathUtils

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval

Point = Tuple[float, ...]


class MaSkin:
    """What a ``skinCluster`` holds.

    A point of its mesh stands at ``point * geometry * (what its joints make of it) * the
    inverse of counted * the mesh's own world`` (rows, measured in Maya 2025): where
    :attr:`counted` is not that world, the mesh's own transforms move it on top of its skin.
    """

    #: What a skin counts what its joints make of a mesh from (*Relative Space*): where the
    #: mesh was bound (``geomMatrix``), where it stands now, a matrix of the skin's own.
    WORLD, LOCAL, CUSTOM = range(3)
    #: *Normalize Weights: Post*, under which a skin takes a point's weights as shares of their
    #: sum as it draws. Under any other it takes them as they are: a point whose weights do not
    #: add up to 1 is drawn toward the origin, or away from it (measured in 2025).
    POST = 2

    def __init__(self, values: MaEval, node: MaNode):
        self.node = node
        self.shares = int(values.number(node, "normalizeWeights")) == self.POST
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
        #: The matrix indices of the joints whose weights painting leaves as they are.
        self.locked = {i for i in self.joints if values.number(node, f"lockWeights[{i}]")}
        self.geometry: Matrix = values.matrix(node, "geomMatrix")
        #: The node whose world the skin counts from, where a wire (or *Local*, the mesh) says
        #: one; ``None`` where that is a matrix the skin holds.
        self.space: Optional[MaNode] = self._space(values)
        self.counted: Matrix = self.counts_from(values)
        #: ``(the node, where it stood then)`` where the skin takes its mesh as that stands over
        #: the node at each frame, by a wire (:meth:`_over`), as an Armature modifier
        #: does; no node for the world. ``None`` where it takes it as it was bound.
        self.over: Optional[Tuple[Optional[MaNode], Matrix]] = self._over(values)
        self.method = int(values.number(node, "skinningMethod"))
        self.envelope = values.number(node, "envelope", 1.0)
        self.weights = self.held(values, node)
        self._kept = values.still
        #: ``{point: how much of dual quaternions it takes}``, where the skin mixes the two.
        self.mixed: Dict[int, float] = {at: float(w) for at, (w,) in values.run(node, self.MIXED, 1).items()} if self.method > 1 else {}

    #: The attribute that holds :attr:`mixed`.
    MIXED = "blendWeights"

    #: The plug that holds what a skin counts from, by its *Relative Space*.
    COUNTED = {WORLD: "geomMatrix", CUSTOM: "relativeSpaceMatrix"}

    def counts_from(self, values: MaEval) -> Matrix:
        """What this skin counts what its joints make of its mesh from, at this frame."""
        if self.space is not None:
            return values.world(self.space)
        return values.matrix(self.node, self.COUNTED.get(int(values.number(self.node, "relativeSpaceMode")), "geomMatrix"))

    def _space(self, values: MaEval) -> Optional[MaNode]:
        mode = int(values.number(self.node, "relativeSpaceMode"))
        if mode == self.LOCAL:
            return next(self.drawn(values), None)
        source = values.source(self.node, self.COUNTED.get(mode, "geomMatrix"))
        return source[0] if source is not None and source[1].startswith("worldMatrix") else None

    def _over(self, values: MaEval) -> Optional[Tuple[Optional[MaNode], Matrix]]:
        """What :attr:`over` says: such a skin counts from its own mesh, and its ``geomMatrix``
        is that mesh's world, or a ``multMatrix`` takes that out of a node's and into where the
        node stood."""
        shape = next(self.drawn(values), None)
        own = {shape.id, *shape.parents} if shape is not None else set()
        stands = lambda held: held is not None and held[0].id in own and held[1].startswith("worldMatrix")  # noqa: E731
        source = values.source(self.node, "geomMatrix")
        if source is None or self.space is None or self.space.id not in own:
            return None
        if stands(source):
            return None, MaMatrix.IDENTITY
        made, *_plug = source
        if made.type != "multMatrix" or values.indices(made, "matrixIn") != [0, 1, 2]:
            return None
        mesh, over, then = (values.source(made, f"matrixIn[{i}]") for i in range(3))
        if not stands(mesh) or over is None or not over[1].startswith("worldInverseMatrix") or then is not None:
            return None
        return over[0], values.matrix(made, "matrixIn[2]")

    def drawn(self, values: MaEval) -> Iterator[MaNode]:
        """The shapes this skin ends in."""
        going, seen = [self.node], set()
        while going:
            node = going.pop(0)
            if node.id not in seen and values.scene.is_a(node, "shape"):
                yield node
            elif node.id not in seen:
                going += [values.scene.nodes[uid] for plug, ends in node.outs.items() if plug.rpartition(".")[2].startswith("outputGeometry") for uid, _into in ends]
            seen.add(node.id)

    @classmethod
    def held(cls, values: MaEval, node: MaNode) -> Dict[int, Dict[int, float]]:
        """``{point: {matrix index: weight}}`` of the skin *node*, read once."""
        key = (node.id, "weights")
        if key not in values.still:
            values.still[key] = cls._weights(values, node)
        return values.still[key]

    @classmethod
    def sizes(cls, values: MaEval, node: MaNode) -> bool:
        """Whether a joint the skin *node* takes a point by is of another size than it was bound
        at, now or as the scene plays, but for one size all of them take from what holds the
        skeleton. It is what Maya blends first of dual quaternions, about where the mesh counts
        from, and another app about where each joint is."""
        held = cls(values, node)
        weighing = {index for row in held.weights.values() for index, weight in row.items() if weight and index in held.joints}
        chain: Dict[int, MaNode] = {}
        for index in weighing:
            above = [values.scene.nodes[uid] for uid in values.scene.chains(held.joints[index].id)[0]]
            top = next((at for at, one in enumerate(above) if one.type == "joint"), 0)
            chain.update((one.id, one) for one in above[top:])
        for one in chain.values():
            for plug in ("scale", "scaleX", "scaleY", "scaleZ"):
                if values.source(one, plug) is not None:
                    curve = values.keyed(one, plug)
                    if curve is None or np.ptp(values.curve(curve).ys) > 1e-6:
                        return True
        steps = [MaMatrix.parts(MaMatrix.mul(held.binds[index], held.moves[index])) for index in weighing]
        if not steps:
            return False
        sizes = np.array([part[0] for part in steps])
        if np.ptp(sizes) > 1e-5 or max(abs(v) for part in steps for v in part[1]) > 1e-5:
            return True
        return abs(sizes.flat[0] - 1.0) > 1e-5 and any(abs(v - 1.0) > 1e-5 for one in chain.values() for v in values.three(one, "scale"))

    @classmethod
    def merge(cls, values: MaEval, node: MaNode, into: Mapping[int, int]) -> None:
        """Have what the joint at each matrix index *into* names moves of the skin *node* be moved
        by the one at the index it gives, from here on (:meth:`held`)."""
        for row in cls.held(values, node).values() if into else ():
            for index in [index for index in row if index in into]:
                row[into[index]] = row.get(into[index], 0.0) + row.pop(index)

    @staticmethod
    def loose(rows: Iterable[Iterable[float]]) -> bool:
        """Whether the weights of any point, a row each, do not add up to 1. One no joint
        moves has none."""
        return any(total and abs(total - 1.0) > 1e-5 for total in map(sum, rows))

    @classmethod
    def bound(cls, volume: bool, loose: bool = False) -> Dict[str, Any]:
        """``{setting: value}`` of a skin as Maya's own Bind Skin makes one, and as a writer
        does (``MaParts.skin``): keeping its *volume* or not (dual quaternions, and what the
        joints stretch blended apart from how they turn: without that a joint that stretches
        takes the mesh off its rig), and its weights taken as shares where they are *loose*
        (:meth:`loose`), as the app that painted them so draws them."""
        said = {"bindMethod": 1, "useComponentsMatrix": True, "skinningMethod": int(volume), "dqsSupportNonRigid": volume}
        return {**said, "normalizeWeights": cls.POST} if loose else said

    @classmethod
    def settings(cls, values: MaEval, node: MaNode) -> Dict[str, Any]:
        """``{setting: value}`` of the skin *node* that is not as a bind makes it
        (:meth:`bound`): how many joints may move a point, how its weights are evened."""
        made = cls.bound(int(values.number(node, "skinningMethod")) == 1, cls.loose(row.values() for row in cls.held(values, node).values()))
        rows = values.settings(node)
        said = {name: values.get(node, name) for name in dict.fromkeys((*rows, *made)) if name not in node.sources}
        return {name: value for name, value in said.items() if value is not None and value != made.get(name)}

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
            alone = re.match(r"weightList\[(\d+)\]\.weights$", name)
            if alone and isinstance(value, tuple):  # ``.wl[500].w`` 2 0 0.25 1 0.75
                out.setdefault(int(alone.group(1)), {}).update({int(at): float(w) for at, w in zip(value[1::2], value[2::2])})
        for name, runs in node.bulk.items():
            hit = re.match(r"weightList\[(\d+)\]\.weights\[\*\]$", name)
            for first, _last, words in runs if hit else ():
                out.setdefault(int(hit.group(1)), {}).update({first + i: float(w) for i, w in enumerate(words)})
        return out

    def _row(self, at: int) -> Dict[int, float]:
        """``{matrix index: how much of it moves point *at*}``."""
        row = {i: w for i, w in self.weights.get(at, {}).items() if i in self.joints and w}
        total = sum(row.values()) if self.shares else 1.0
        return row if total in (0.0, 1.0) else {i: w / total for i, w in row.items()}

    def _pairs(self, count: int) -> Tuple[Any, Any, Any, Any]:
        """``(each of the first *count* points that a joint moves, where its run of pairs starts,
        each pair's joint, by its place in order, its weight)``, which no frame changes."""
        key = self.node.id, f"pairs[{count}]", tuple(self.joints)
        if key not in self._kept:
            self._kept[key] = self._paired(count)
        return self._kept[key]

    def _paired(self, count: int) -> Tuple[Any, Any, Any, Any]:
        order = {i: at for at, i in enumerate(self.joints)}
        rows = [(at, [(order[i], w) for i, w in self._row(at).items()]) for at in self.weights if at < count]
        rows = [(at, row) for at, row in rows if row]
        sizes = np.cumsum([0, *(len(row) for _at, row in rows)])
        flat = np.array([pair for _at, row in rows for pair in row], "f8").reshape(-1, 2)
        return np.array([at for at, _row in rows], "i8"), sizes[:-1].astype("i8"), flat[:, 0].astype("i8"), flat[:, 1]

    def moved(self, points: Any) -> Any:
        """Where *points* (a row each, in the mesh's own space) stand as the joints carry them:
        blended in the world, which of dual quaternions is another place than in a mesh's own
        space of any size but 1 (measured in Maya 2025)."""
        points = np.array([point[:3] for point in points] if isinstance(points, list) else points, "f8").reshape(-1, 3)
        stands, back = (np.reshape(m, (4, 4)) for m in (self.geometry, MaMatrix.inverse(self.counted)))
        steps = {i: MaMatrix.product(self.binds[i], self.moves[i]) for i in self.joints}
        which, starts, joints, weights = self._pairs(len(points))
        if not len(which) or not self.envelope:
            return points
        at, held = points[which] @ stands[:3, :3] + stands[3, :3], (starts, joints, weights)
        stood = self._turned(at, steps, *held) if self.method == 1 else self._blended(at, steps, *held)
        out = points.copy()
        if self.method > 1:  # linear, and as much of the other as is painted
            share = np.array([self.mixed.get(point, 0.0) for point in which.tolist()])[:, None]
            stood = stood + share * (self._turned(at, steps, *held) - stood) if share.any() else stood
        out[which] += self.envelope * (stood @ back[:3, :3] + back[3, :3] - out[which])
        return out

    @staticmethod
    def _blended(points: Any, steps: Dict[int, Matrix], starts: Any, joints: Any, weights: Any) -> Any:
        """*points*, each a run of pairs of *joints* and *weights*, blended linearly."""
        rows = np.add.reduceat(weights[:, None, None] * np.reshape(list(steps.values()), (-1, 4, 4))[joints], starts)
        return np.einsum("ni,nij->nj", points, rows[:, :3, :3]) + rows[:, 3, :3]

    def _turned(self, points: Any, steps: Dict[int, Matrix], starts: Any, joints: Any, weights: Any) -> Any:
        """*points* blended by dual quaternions: what the joints stretch blends first, then
        how they turn and move, whatever *Support Non-Rigid* says (measured in Maya 2025)."""
        parts = [MaMatrix.parts(m) for m in steps.values()]
        turns = np.array([MaMatrix.quaternion(p[2]) for p in parts])
        sizes = np.array([np.reshape(MaMatrix.mul(MaMatrix.scaling(p[0]), MaMatrix.shearing(p[1])), (4, 4))[:3, :3] for p in parts])
        (x, y, z, s), (a, b, c) = turns.T, np.array([p[3] for p in parts]).T
        halves = 0.5 * np.stack([a * s + b * z - c * y, b * s + c * x - a * z, c * s + a * y - b * x, -(a * x + b * y + c * z)], 1)
        count = np.diff([*starts, len(joints)])
        most = np.repeat(np.maximum.reduceat(weights, starts), count)
        at = np.flatnonzero(weights == most)  # a run's first heaviest leads which way the rest turn
        leads = joints[at[np.searchsorted(at, starts)]]
        way = np.where((turns[joints] * turns[np.repeat(leads, count)]).sum(1) < 0.0, -weights, weights)[:, None]
        real, dual = np.add.reduceat(way * turns[joints], starts), np.add.reduceat(way * halves[joints], starts)
        long = np.linalg.norm(real, axis=1)[:, None]
        long[long == 0.0] = 1.0
        (x, y, z, s), (a, b, c, d) = (real / long).T, (dual / long).T
        move = 2.0 * np.stack([a * s - d * x + c * y - b * z, b * s - d * y + a * z - c * x, c * s - d * z + b * x - a * y], 1)
        points = np.einsum("ni,nij->nj", points, np.add.reduceat(weights[:, None, None] * sizes[joints], starts))
        spin = np.stack([x, y, z], 1)
        once = 2.0 * np.cross(spin, points)
        return points + s[:, None] * once + np.cross(spin, once) + move


class _History:
    """The way from a shape up to what it is made of."""

    #: Nodes that hand their geometry on as it is (what they add is not geometry).
    THROUGH = {
        "groupParts": "inputGeometry", "tweak": "input[{i}].inputGeometry", "polyTweakUV": "inputPolymesh",
        "polySoftEdge": "inputPolymesh", "createColorSet": "inputGeometry", "polyColorPerVertex": "inputPolymesh",
        "polyNormalPerVertex": "inputPolymesh", "polyAutoProj": "inputPolymesh", "polyPlanarProj": "inputPolymesh",
        "polyMapSew": "inputPolymesh", "polyMapSewMove": "inputPolymesh", "polyMapCut": "inputPolymesh", "polyLayoutUV": "inputPolymesh",
        "polyCylProj": "inputPolymesh", "polySphProj": "inputPolymesh", "polyCopyUV": "inputPolymesh", "polyMapDel": "inputPolymesh",
        "polyCreateUVSet": "inputPolymesh", "uvSetEditor": "inputGeometry", "polyFlipUV": "inputPolymesh",
        "polyNormalizeUV": "inputPolymesh", "polyMoveUV": "inputPolymesh", "polyMoveFacetUV": "inputPolymesh",
        "polyMergeUV": "inputPolymesh", "polyOptUvs": "inputPolymesh", "polyPinUV": "inputPolymesh",
        "polyStraightenUVBorder": "inputPolymesh", "polyUVRectangle": "inputPolymesh", "polyContourProj": "inputPolymesh",
        "polyProj": "inputPolymesh", "copyUVSet": "inputGeometry", "createUVSet": "inputGeometry", "deleteUVSet": "inputGeometry",
    }  # fmt: skip
    #: What of a mesh those change, each by the kinds of node that do.
    LAYS = {
        "UVs": (
            "polyTweakUV", "polyAutoProj", "polyPlanarProj", "polyMapSew", "polyMapSewMove", "polyMapCut", "polyLayoutUV", "polyCylProj",
            "polySphProj", "polyCopyUV", "polyMapDel", "polyCreateUVSet", "uvSetEditor", "polyFlipUV", "polyNormalizeUV", "polyMoveUV",
            "polyMoveFacetUV", "polyMergeUV", "polyOptUvs", "polyPinUV", "polyStraightenUVBorder", "polyUVRectangle", "polyContourProj",
            "polyProj", "copyUVSet", "createUVSet", "deleteUVSet",
        ),
        "hard edges": ("polySoftEdge", "polyNormalPerVertex"),
        "colors": ("createColorSet", "polyColorPerVertex"),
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
    """A NURBS curve: its points, and where it runs.

    Parameters:
        degree: Its degree.
        form: 0 open, 1 closed, 2 periodic.
        knots: Its knots as Maya counts them, one fewer at each end than the textbooks.
        points: Its points, each where it stands (a weight is no part of it).
        weights: How hard each point pulls; ``None`` where all pull alike.

    Example:
        >>> line = MaCurveShape.bezier([(0, 0, 0), (0, 1, 0), (1, 2, 0), (2, 2, 0)])
        >>> MaCurveShape.read(line.words()).points == line.points
        True
    """

    #: How far a point may stand from where a rule puts it and still be the rule's, of the
    #: curve's reach: what single precision leaves.
    NEAR = 1e-5

    def __init__(self, degree: int, form: int, knots: List[float], points: List[Point], weights: Optional[Sequence[float]] = None):
        self.degree, self.form, self.knots, self.points = degree, form, knots, points
        self.weights = list(weights) if weights is not None and len(set(weights)) > 1 else None
        self._ends = [*knots[:1], *knots, *knots[-1:]]  # as the textbooks count them: one more at each end
        #: Whether it is one drawn by its handles (Maya's ``bezierCurve``).
        self.by_handles = False
        #: What its history is of that was not worked out, by its kind (:class:`MaUnread`).
        self.behind: List[str] = []

    #: The deformers that leave a curve as it comes: a delta mush smooths over faces, and a
    #: curve has none (measured in Maya 2025, of the 1st and the 3rd degree).
    IDLE = ("deltaMush",)

    @classmethod
    def even(cls, degree: int, points: Sequence[Point], closed: bool = False, weights: Optional[Sequence[float]] = None) -> "MaCurveShape":
        """The curve of *points* whose knots stand evenly: it starts and ends on its end points;
        *closed*, it is periodic, and its first points are repeated here."""
        points, weights = list(points), list(weights) if weights is not None else None
        if closed:
            again = [at % len(points) for at in range(degree)]
            points, weights = [*points, *(points[at] for at in again)], weights and [*weights, *(weights[at] for at in again)]
        knots = [float(k) for k in range(len(points) + degree - 1)]
        if closed:  # Maya's own count for a periodic one: its domain starts at 0
            knots = [k - degree + 1 for k in knots]
        else:
            knots = [min(max(k - degree + 1, 0.0), float(len(points) - degree)) for k in knots]
        return cls(degree, 2 if closed else 0, knots, points, weights)

    @staticmethod
    def going(count: int, degree: int, form: int) -> Any:
        """Which point of its own each of the *count* points a way of a curve or a surface states goes
        with: itself, or, at the end of one that comes round (*form* 2), that whose place it has. A point
        there a third time or more, as one that comes round on fewer spans than its *degree* has, is -1:
        in Maya no deformer, key or hand moves it, and the way is drawn torn open there (measured in Maya
        2025, of curves and of surfaces).

        Example:
            >>> [MaCurveShape.going(spans + 3, 3, 2).tolist() for spans in (4, 2)]
            [[0, 1, 2, 3, 0, 1, 2], [0, 1, 0, 1, -1]]
        """
        at, own = np.arange(count), count - degree if form == 2 else count
        return np.where(at < 2 * own, at % own, -1)

    @property
    def goes(self) -> Optional[Any]:
        """:meth:`going` of its points; ``None`` where each is its own."""
        return self.going(len(self.points), self.degree, self.form) if self.form == 2 else None

    #: What says how the handle before a Bezier's point, and the one after it, is held there, by another
    #: application's own numbers, and by which a handle goes with the points beside it (*Automatic*,
    #: *Vector*), wherever it is put.
    HANDLES, FOLLOWS = ("handle_left_type", "handle_right_type"), (1, 2)

    @classmethod
    def follow(cls, values: MaEval, node: MaNode) -> Set[int]:
        """The points of the Bezier curve *node* that are handles which go with the points beside them
        (:attr:`HANDLES`): the other application puts them where the file does."""
        kinds = [values.scene.array_of(node, name) or [] for name in cls.HANDLES]
        rows = {3 * at + 2 * side for side, held in enumerate(kinds) for at, kind in enumerate(held) if kind in cls.FOLLOWS}
        count = 3 * max(map(len, kinds))
        return {(row - 1) % count for row in rows} if count else set()

    def nudge(self, moves: Dict[int, Point]) -> None:
        """Move its points by *moves*, ``{a point: how far a hand moved it}``, each with those that go with it."""
        if any(any(move) for move in moves.values()):
            moves = MaMesh.spread(self.goes, moves)
            self.points = [tuple(a + b for a, b in zip(point, moves.get(at, (0.0, 0.0, 0.0)))) for at, point in enumerate(self.points)]

    @classmethod
    def bezier(cls, points: Sequence[Point], closed: bool = False) -> "MaCurveShape":
        """The curve of joined cubic Bezier pieces: *points* are the first piece's, then each next
        one's but its first, which is the end of the one before. *closed*: it ends where it
        starts, its last point the first again."""
        knots = [float(stop) for stop in range((len(points) - 1) // 3 + 1) for _ in range(3)]
        return cls(3, int(closed), knots, list(points))

    @classmethod
    def smooth(cls, passes: Sequence[Point], closed: bool = False) -> "MaCurveShape":
        """The Catmull-Rom curve through *passes*, exactly: each piece a Bezier one, whose
        handles run along the line between the points on either side, a sixth of its length;
        past an open end stands the end itself."""
        count = len(passes)

        def at(i: int) -> Point:
            return passes[i % count] if closed else passes[min(max(i, 0), count - 1)]

        rows: List[Point] = [passes[0]]
        for i in range(count if closed else count - 1):
            before, start, end, after = (at(i + step) for step in (-1, 0, 1, 2))
            rows += [
                tuple(a + (c - b) / 6 for a, b, c in zip(start, before, end)),
                tuple(a - (c - b) / 6 for a, b, c in zip(end, start, after)),
                tuple(end),
            ]
        return cls.bezier(rows, closed)

    @property
    def is_bezier(self) -> bool:
        """Whether it is joined Bezier pieces: it stops at each of its knots, its ends too."""
        inner = {k: self.knots.count(k) for k in set(self.knots)}
        return self.form != 2 and self.degree > 1 and all(many == self.degree for many in inner.values())

    @property
    def is_even(self) -> bool:
        """Whether its knots stand evenly, but for ends that are held."""
        steps = [b - a for a, b in zip(self.knots, self.knots[1:])]
        edge = self.degree - 1
        inner = steps[edge : len(steps) - edge]
        ends = [*steps[:edge], *steps[len(steps) - edge :]] if edge else []
        reach = max(map(abs, inner), default=0.0)

        def like(rows: Sequence[float], value: float) -> bool:
            return all(abs(row - value) <= self.NEAR * reach for row in rows)

        return bool(inner) and like(inner, inner[0]) and (like(ends, 0.0) or like(ends, inner[0]))

    @property
    def plain(self) -> bool:
        """Whether another app draws it by these very points: its knots stand evenly, or it is joined
        Bezier pieces. Any other arrives as its :meth:`pieces`."""
        return self.is_bezier or self.is_even

    @property
    def rounds(self) -> bool:
        """Whether another app has it come round on its points, each there once: it takes a point more than
        its degree for that, and one of Maya's may have two, all of whose points it has as an open one's."""
        return self.form == 2 and len(self.knots) >= 3 * self.degree

    def pieces(self) -> "MaCurveShape":
        """The same curve as joined Bezier pieces, exactly: a knot is added wherever it does
        not stop yet (Boehm), which moves no place on it; a span of no length at an end goes, with
        the points only that has."""
        if self.is_bezier:
            return self
        weights = self.weights or [1.0] * len(self.points)
        rows = [[*(v * w for v in point), w] for point, w in zip(self.points, weights)]
        d, knots, (low, high) = self.degree, list(self._ends), self.domain
        stops = sorted({k for k in knots if low <= k <= high})
        for stop in stops:
            while knots.count(stop) < d:
                k = bisect_right(knots, stop) - 1
                made = []
                for i in range(k - d + 1, k + 1):
                    t = (stop - knots[i]) / (knots[i + d] - knots[i])
                    made.append([(1 - t) * a + t * b for a, b in zip(rows[i - 1], rows[i])] if t else list(rows[i - 1]))
                rows[k - d + 1 : k] = made
                knots.insert(k + 1, stop)
        first = bisect_right(knots, low) - 1 - d  # the one that stands where the domain starts
        rows = rows[first : first + (len(stops) - 1) * d + 1]
        points = [tuple(v / row[-1] for v in row[:-1]) for row in rows]
        return MaCurveShape(d, int(self.form != 0), [stop for stop in stops for _ in range(d)], points, [row[-1] for row in rows] if self.weights else None)

    def holds_whole(self, points: Iterable[int]) -> bool:
        """Whether each of its points as another app has them is one of *points* whole, or none of
        it: one that is not :attr:`plain` arrives in joined :meth:`pieces`, whose points are each a mix."""
        if self.plain:
            return True
        count, taken = len(self.points), set(points)
        shares = MaCurveShape(self.degree, self.form, self.knots, [(float(at in taken), 0.0, 0.0) for at in range(count)], self.weights).pieces()
        return all(min(abs(share), abs(share - 1.0)) < 1e-9 for share, *_rest in shares.points)

    def passes(self) -> Optional[List[Point]]:
        """The points it is the Catmull-Rom curve through (:meth:`smooth`), a closed one's
        first said once; ``None`` where it is no such curve."""
        if self.degree != 3 or self.weights or not self.is_bezier:
            return None
        rows, closed = self.points[::3], self.form != 0
        rows = rows[:-1] if closed else rows
        if closed and len(rows) < 2:
            return None
        reach = max(math.dist(self.points[0], point) for point in self.points)
        like = self.smooth(rows, closed).points
        return rows if all(math.dist(a, b) <= self.NEAR * reach for a, b in zip(like, self.points)) else None

    def words(self) -> List[Any]:
        """What a file states it by, as :meth:`read` takes it."""
        points = self.points if self.weights is None else [(*point, weight) for point, weight in zip(self.points, self.weights)]
        head = [self.degree, len(points) - self.degree, self.form, self.weights is not None, 3]
        return [*head, len(self.knots), *self.knots, len(points), *(v for point in points for v in point)]

    @classmethod
    def of(cls, values: MaEval, node: MaNode, plug: str = "local") -> Optional["MaCurveShape"]:
        """The curve *plug* of *node* gives; ``None`` where it is not known."""
        made = cls._of(values, node, plug, set(), None)
        if made is not None:
            made.by_handles = node.type == "bezierCurve"
        return made

    @classmethod
    def _of(cls, values: MaEval, node: MaNode, plug: str, seen: set, shape: Optional[MaNode]) -> Optional["MaCurveShape"]:
        """*shape*: the curve shape it is worked out for, whose place its deformers meet it at."""
        if node.id in seen:
            return None
        seen = seen | {node.id}
        if node.type in ("nurbsCurve", "bezierCurve"):
            fed = values.source(node, "create")
            curve = cls._of(values, *fed, seen, node) if fed else None
            if curve is None:
                key, stated = (node.id, "curve"), node.values.get("cached")
                if key not in values.still:
                    held = values.still[key] = cls.read(stated[1]) if isinstance(stated, tuple) and len(stated) == 2 else None
                    if held is not None:  # in the unit of its file, as every shape's points are (``MaEval.points``)
                        by = values.scales(node.units)["distance"]
                        held.points = [tuple(v * by for v in point) for point in held.points]
                held = values.still[key]
                curve = held and cls(held.degree, held.form, held.knots, held.points, held.weights)
            played = MaMesh.keyed(node, len(curve.points)) if curve else ()
            if curve and (MaMesh.takes(values, node) if fed else played):
                # a number something sets is where the point stands of a curve no history makes, whatever the file
                # states of it beside that, and else how far it is moved (measured in Maya 2025)
                moves = values.points(node, "controlPoints") if fed else {}
                for at, axis, _node, wired in played:
                    at = at if curve.goes is None else int(curve.goes[at])
                    move = [values.number(node, wired) - (0.0 if fed else curve.points[at][axis]) if i == axis else v for i, v in enumerate(moves.get(at, (0.0, 0.0, 0.0)))]
                    moves.update({at: move} if at >= 0 else {})
                curve.nudge(moves)
            if curve and plug.startswith("worldSpace"):
                which = int(plug.rpartition("[")[2].rstrip("]") or 0) if "[" in plug else 0
                return curve.through(values.world(node, which))
            return curve
        if node.type == "makeNurbCircle":
            return cls._circle(values, node)
        above = _History.up(values, node, plug)
        if above and values.scene.is_a(node, "geometryFilter") and above[1].startswith("worldSpace"):
            # A deformer moves its input's own points, the shape's place riding as its geomMatrix.
            above = (above[0], "local", *above[2:])
        curve = cls._of(values, above[0], above[1], seen, shape) if above else None
        if curve is None:
            return None
        if node.type == "transformGeometry":
            m = values.matrix(node, "transform")
            return curve.through(MaMatrix.inverse(m) if values.get(node, "invertTransform") else m)
        if not (above[2] or cls._idles(values, node)) and not curve._deform(values, node, plug, shape):
            curve.behind.append(node.type)
        return curve

    @classmethod
    def _idles(cls, values: MaEval, node: MaNode) -> bool:
        """Whether *node* is a deformer that gives a curve on as it comes: one that never does otherwise
        (:attr:`IDLE`), or whose envelope is none, but a cluster, which then carries all of it as what its
        handle hangs under (measured in Maya 2025); or one that is switched off."""
        from pythontk.file_utils.ma_file.ma_deforms import MaDeforms

        if node.type in cls.IDLE or not values.scene.is_a(node, "geometryFilter"):
            return node.type in cls.IDLE
        return not values.number(node, "envelope", 1.0) and node.type != "cluster" or MaDeforms.idle(values, node)

    def _deform(self, values: MaEval, step: MaNode, plug: str, shape: Optional[MaNode]) -> bool:
        """Move its points as the deformer *step* does what it gives at *plug*, by the law a
        mesh's are (``MaDeforms``), where *shape* stands, or with none the nearest curve above
        it: what makes a curve has no place. False, with none moved, of one only Maya works out."""
        from pythontk.file_utils.ma_file.ma_deforms import MaDeforms

        if step.type not in MaDeforms.LAWS:
            return False
        held = self.worn(values, step, plug)
        held.goes, above = self.goes, [node for node, _into, _plug in held.above]
        shape = shape or next((node for node in above if values.scene.is_a(node, "nurbsCurve")), above[-1])
        moved = MaDeforms(values, shape, held).through(step, np.array(self.points, "f8").reshape(-1, 3))
        if moved is not None:
            self.points = list(map(tuple, moved.tolist()))
        return moved is not None

    @classmethod
    def worn(cls, values: MaEval, node: MaNode, plug: str = "local") -> "MaMesh":
        """What stands between the points of the curve *node* gives at *plug*, as a file states
        them, and there (``MaMesh.worn``)."""
        return MaMesh.worn(values, node, plug, cls.IDLE)

    @classmethod
    def bends(cls, values: MaEval, node: MaNode) -> "MaMesh":
        """The curve shape *node* as a mesh of no faces, what deforms it and the points that
        come to the first of that: what :class:`MaDeforms` reads."""
        held = cls.worn(values, node)
        if held.first is None:
            rest = cls.rest(values, node) if held.deforms else None
            held.points = held.first = rest and rest.points
            held.goes = rest and rest.goes
        return held

    @classmethod
    def stands(cls, values: MaEval, node: MaNode) -> "MaMesh":
        """:meth:`bends` of the curve shape *node* as it is just now, whatever plays it, deformed or not; of no
        points where a step of its history is not worked out."""
        held, curve = copy(cls.worn(values, node)), cls.rest(values, node)
        held.first, held.points, held.goes = None, [] if curve is None or curve.behind else curve.points, curve and curve.goes
        return held

    @classmethod
    def rest(cls, values: MaEval, node: MaNode) -> Optional["MaCurveShape"]:
        """The curve shape *node* as it comes to the first of what deforms it."""
        held = cls.worn(values, node)
        for above, into, plug in held.above:
            if held.deforms and into is held.deforms[0]:
                source = values.source(into, plug)
                made = cls.of(values, above, "local" if source[1].startswith("worldSpace") else source[1])
                if made is not None:
                    made.by_handles = node.type == "bezierCurve"
                return made
        return cls.of(values, node)

    @classmethod
    def read(cls, words: Sequence[str]) -> "MaCurveShape":
        """The ``nurbsCurve`` data of a file: degree, spans, form, rational, dimension, the
        knots and the points, a rational one's weights beside them (each point where it
        stands, not multiplied by its weight)."""
        degree, form, rational, size = int(words[0]), int(words[2]), words[3] == "yes", int(words[4])
        count = int(words[5])
        knots = [float(w) for w in words[6 : 6 + count]]
        at = 6 + count
        total, wide = int(words[at]), size + (1 if rational else 0)
        numbers = [float(w) for w in words[at + 1 : at + 1 + total * wide]]
        rows = [numbers[i * wide : (i + 1) * wide] for i in range(total)]
        points = [tuple(row[:size]) + (0.0,) * (3 - size) for row in rows]
        return cls(degree, form, knots, points, [row[-1] for row in rows] if rational else None)

    @classmethod
    def _circle(cls, values: MaEval, node: MaNode) -> "MaCurveShape":
        """``makeNurbCircle``: a circle about the node's normal, or the arc of it its *Sweep*
        reaches, that goes through as many points as it has sections (each measured)."""
        degree, radius = 1 if values.number(node, "degree", 3) == 1 else 3, values.number(node, "radius", 1.0)
        sweep = min(values.number(node, "sweep", 2 * math.pi), 2 * math.pi)
        whole = sweep > 2 * math.pi - 1e-9
        sections = int(values.number(node, "sections", 8))
        if values.get(node, "useTolerance"):  # as many as keep each within it, of a radius of 1
            sections = math.ceil(abs(sweep) / math.acos(max(1.0 - values.number(node, "tolerance", 0.01), -1.0)) - 1e-9)
        sections = max(sections, 4 if degree == 3 else 3 if whole else 1)
        step = sweep / sections

        def on(i: float, out: float = radius) -> Point:
            return (-out * math.sin(step * i), out * math.cos(step * i), 0.0)

        chord = 2 * abs(math.sin(step / 2))
        if degree == 1:
            curve = cls(1, 0, [chord * i for i in range(sections + 1)], [on(i) for i in range(sections + 1)])
        elif whole:  # a cubic's points stand outside the circle its curve passes through
            curve = cls.even(3, [on(i - 1, radius * 3 / (2 + math.cos(step))) for i in range(sections)], closed=True)
        else:  # its ends leave along the circle, as fast as a section is long
            pace = math.copysign(chord / 3, sweep)
            ends = [on(0), (-pace * radius, radius, 0.0)]
            (x, y, _z), last = on(sections), on(sections)
            ends += [(x + pace * y, y - pace * x, 0.0), last]
            count = sections - 1
            grid, goal = np.zeros((count, count + 4)), np.array([on(i) for i in range(1, sections)])
            for i in range(count):
                grid[i, i + 1 : i + 4] = (1 / 6, 2 / 3, 1 / 6)
            grid[0, 1:4], grid[-1, -4:-1] = (1 / 4, 7 / 12, 1 / 6), (1 / 6, 7 / 12, 1 / 4)
            goal = goal - grid[:, [0, 1, -2, -1]] @ np.array(ends)
            inner = np.linalg.solve(grid[:, 2:-2], goal)
            curve = cls.even(3, [*ends[:2], *(tuple(p) for p in inner.tolist()), *ends[2:]])
        turn, center = MaMatrix.between((0.0, 0.0, 1.0), values.three(node, "normal")), values.three(node, "center")
        return curve.through(MaMatrix.mul(turn, MaMatrix.translation(center)))

    def through(self, m: Matrix) -> "MaCurveShape":
        out = MaCurveShape(self.degree, self.form, self.knots, [MaMatrix.point(p, m) for p in self.points], self.weights)
        out.behind = list(self.behind)
        return out

    @property
    def spans(self) -> int:
        return len(self.points) - self.degree

    @property
    def domain(self) -> Tuple[float, float]:
        return self.knots[self.degree - 1], self.knots[len(self.knots) - self.degree]

    def at(self, u: float, slope: bool = False) -> Point:
        """The point at parameter *u*; with *slope*, the derivative there."""
        if self.weights is not None:
            held = self._weighed
            *here, under = held.at(u)
            here = [v / under for v in here]
            if not slope:
                return tuple(here)
            *runs, by = held.at(u, slope=True)
            return tuple((run - by * v) / under for run, v in zip(runs, here))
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

    def bend(self, u: float) -> List[float]:
        """How it bends at parameter *u*: its curvature there, a vector toward the inside of
        the bend, one over the radius long (from its slopes a hair to each side)."""
        low, high = self.domain
        step = 1e-4 * (high - low)
        u = min(max(u, low + step), high - step)
        before, here, after = (self.at(at, slope=True) for at in (u - step, u, u + step))
        run = [(b - a) / (2.0 * step) for a, b in zip(before, after)]
        size = sum(v * v for v in here) or 1.0
        along = sum(a * b for a, b in zip(run, here)) / size
        return [(a - along * b) / size for a, b in zip(run, here)]

    #: How little of a way, as a share of it, runs aside from the world's Y where it runs along that.
    UPRIGHT = 1e-4

    def normal(self, u: float) -> List[float]:
        """Its own normal at parameter *u*, as Maya turns what follows a curve by it: toward
        the inside of its bend; where it runs straight, to its side of the world's Y, or of X
        where it runs along Y (measured in Maya 2025)."""
        bend, slope = self.bend(u), self.at(u, slope=True)
        pace = math.sqrt(MaMatrix.dot(slope, slope)) or 1.0
        if math.sqrt(MaMatrix.dot(bend, bend)) * pace > 1e-6:
            return bend
        aside = MaMatrix.cross(slope, (0.0, 1.0, 0.0))
        upright = math.sqrt(MaMatrix.dot(aside, aside)) < self.UPRIGHT * pace
        return list(MaMatrix.cross(slope, (1.0, 0.0, 0.0)) if upright else aside)

    @property
    def breaks(self) -> List[float]:
        """The parameter each of its spans begins at, and where the last one ends."""
        return sorted(set(self.knots[self.degree - 1 : len(self.knots) - self.degree + 1]))

    @property
    def _weighed(self) -> "MaCurveShape":
        """It over its weights: a curve of four numbers a point, the last its weight."""
        return MaCurveShape(self.degree, self.form, self.knots, [(*(v * w for v in p), w) for p, w in zip(self.points, self.weights)])

    #: Gauss-Legendre, 5 points: exact to the 9th degree on a span.
    GAUSS = (
        (0.0, 0.5688888888888889), (0.5384693101056831, 0.47862867049936647), (-0.5384693101056831, 0.47862867049936647),
        (0.9061798459386640, 0.23692688505618908), (-0.9061798459386640, 0.23692688505618908),
    )  # fmt: skip

    @staticmethod
    @lru_cache(maxsize=256)
    def _speeds(degree: int, knots: Tuple[float, ...], count: int) -> Tuple[Any, Any, List[float]]:
        """``(the rows that give a curve's derivative at each point its length is read at,
        off its points; each one's share of the length; where each is)``: the same at every frame."""
        rows, shares, places = [], [], []
        own = MaCurveShape(degree, 1, list(knots), [tuple(float(i == j) for j in range(count)) for i in range(count)])
        low, high = own.domain
        stops = sorted({k for k in knots if low <= k <= high} | {low, high})
        # One of few spans in finer parts: where a curve turns back on itself its pace has a corner.
        parts = 1 if degree == 1 else max(4, 32 // max(len(stops) - 1, 1))
        for a, b in zip(stops, stops[1:]):
            half = (b - a) / parts / 2
            for i in range(parts):
                for node, weight in MaCurveShape.GAUSS:
                    places.append(a + half * (2 * i + 1 + node))
                    rows.append(own.at(places[-1], slope=True))
                    shares.append(weight * half)
        return np.array(rows), np.array(shares), places

    def _paces(self) -> Tuple[Any, Any]:
        """``(how fast it runs at each point its length is read at, each one's share of it)``."""
        rows, shares, places = self._speeds(self.degree, tuple(self.knots), len(self.points))
        if not len(rows):
            return np.zeros(0), shares
        runs = rows @ np.array(self.points) if self.weights is None else np.array([self.at(u, slope=True) for u in places])
        return np.sqrt((runs**2).sum(axis=1)), shares

    def length(self, until: Optional[float] = None) -> float:
        """How long it is, or how long up to the parameter *until*."""
        paces, shares = self._paces()
        if until is None or not len(paces):
            return float(paces @ shares) if len(paces) else 0.0
        low, high = self.domain
        until, wide = min(max(until, low), high), len(self.GAUSS)
        ends = [low, *(low + np.cumsum(shares.reshape(-1, wide).sum(axis=1)))]
        at = min(int(np.searchsorted(ends, until, side="right")), len(ends) - 1) - 1  # the part it is in
        return float(paces[: at * wide] @ shares[: at * wide]) + self._run(ends[at], until)

    def _run(self, start: float, end: float) -> float:
        """How far it runs between two parameters of one of the parts its length is read in."""
        half = (end - start) / 2
        speeds = (self.at(start + half * (1 + node), slope=True) for node, _weight in self.GAUSS)
        return half * sum(weight * math.sqrt(MaMatrix.dot(s, s)) for s, (_node, weight) in zip(speeds, self.GAUSS))

    def along(self, share: float) -> float:
        """The parameter at *share* (0..1) of the curve's length."""
        paces, shares = self._paces()
        (low, high), wide = self.domain, len(self.GAUSS)
        if not len(paces) or share <= 0.0 or share >= 1.0:
            return high if share >= 1.0 else low
        parts = (paces * shares).reshape(-1, wide).sum(axis=1)
        halves = shares.reshape(-1, wide).sum(axis=1)  # how much of the domain each part spans
        want = share * parts.sum()
        at = int(np.searchsorted(np.cumsum(parts), want))
        start, end = low + halves[:at].sum(), low + halves[: at + 1].sum()
        want -= parts[:at].sum()
        near, far = start, end
        for _ in range(50):
            middle = (near + far) / 2
            near, far = (middle, far) if self._run(start, middle) < want else (near, middle)
        return (near + far) / 2

    def nearest(self, point: Sequence[float]) -> float:
        """The parameter where the curve comes nearest *point*: a knot's own at a corner, past
        which it runs as its later span does."""
        start, end = self.domain
        steps = 32 * max(self.spans, 1)
        size = (end - start) / steps

        def gap(u: float) -> float:
            return math.dist(self.at(u), point)

        best = min((start + size * i for i in range(steps + 1)), key=gap)
        low, high = max(best - size, start), min(best + size, end)
        for _ in range(60):  # one low point between them: thirds close in on it
            if high - low < 1e-12:
                break
            a, b = low + (high - low) / 3, high - (high - low) / 3
            low, high = (low, b) if gap(a) <= gap(b) else (a, high)
        found = (low + high) / 2
        return min((start, end, *(knot for knot in self.knots if abs(knot - found) < 1e-9), found), key=gap)

    def rows(self, us: Any) -> Tuple[Any, Any]:
        """``(where it is at each of the parameters *us*, its slope there)``, a row of each: what
        :meth:`at` says of one, for many at once."""
        us, d, knots = np.asarray(us, "f8"), self.degree, np.array(self._ends)
        points = np.array([(*p, 1.0) for p in self.points], "f8")
        if self.weights is not None:
            points *= np.array(self.weights)[:, None]
        k = np.clip(np.searchsorted(knots, us, side="right"), d + 1, max(len(points), d + 1)) - 1
        held = [points[k - d + j] for j in range(d + 1)]

        def blend(rows: List[Any], degree: int, ends: Any, k: Any) -> Any:
            for r in range(1, degree + 1):
                for j in range(degree, r - 1, -1):
                    low = ends[j + k - degree]
                    span = ends[j + 1 + k - r] - low
                    t = ((us - low) / np.where(span > 0.0, span, np.inf))[:, None]
                    rows[j] = (1.0 - t) * rows[j - 1] + t * rows[j]
            return rows[degree]

        slopes = [d * (b - a) / np.where((wide := knots[j + 1 + k] - knots[j + 1 + k - d]) > 0.0, wide, 1.0)[:, None] for j, (a, b) in enumerate(zip(held, held[1:]))]
        here, runs = blend(held, d, knots, k), blend(slopes, d - 1, knots[1:-1], k - 1)
        places = here[:, :3] / here[:, 3:]
        return places, (runs[:, :3] - runs[:, 3:] * places) / here[:, 3:]

    def nearest_all(self, points: Any) -> Any:
        """The parameter where the curve comes nearest each of *points*: :meth:`nearest` of many."""
        points = np.asarray(points, "f8").reshape(-1, 3)
        start, end = self.domain
        steps = 32 * max(self.spans, 1)
        size, stops = (end - start) / steps, np.linspace(start, end, steps + 1)
        drawn, best = self.rows(stops)[0], np.zeros(len(points), int)
        for at in range(0, len(points), 4096):
            best[at : at + 4096] = ((points[at : at + 4096, None] - drawn[None]) ** 2).sum(axis=-1).argmin(axis=1)

        def gap(us: Any) -> Any:
            return ((self.rows(us)[0] - points) ** 2).sum(axis=1)

        low, high = np.maximum(stops[best] - size, start), np.minimum(stops[best] + size, end)
        for _ in range(40):  # one low point between them: thirds close in on it
            a, b = low + (high - low) / 3.0, high - (high - low) / 3.0
            less = gap(a) <= gap(b)
            low, high = np.where(less, low, a), np.where(less, b, high)
        found = (low + high) / 2.0
        knots = np.array(self.breaks)
        corner = knots[np.abs(found[:, None] - knots[None]).argmin(axis=1)]
        return np.where((np.abs(corner - found) < 1e-6 * (end - start)) & (gap(corner) <= gap(found) + 1e-18), corner, found)

    def stride(self, u: float, reach: float, here: Optional[Sequence[float]] = None) -> Tuple[Optional[float], Point]:
        """``(parameter, point)`` of the first place past *u* that stands *reach* from *here*
        (where the curve is at *u*, unless given); past the end, ``None`` and the point
        straight on from it."""
        here, end = self.at(u) if here is None else here, self.domain[1]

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
                slope, way = self.at(end, slope=True), [b - a for a, b in zip(here, point)]
                size = math.sqrt(MaMatrix.dot(slope, slope)) or 1.0
                along = MaMatrix.dot(way, slope) / size
                on = math.sqrt(max(along * along + reach * reach - MaMatrix.dot(way, way), 0.0)) - along
                return None, tuple(p + s / size * on for p, s in zip(point, slope))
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

    #: What an app with a place, and a color, for every corner marks those with that a set leaves out (of a UV
    #: set a face's all), after the set's name and a dot: a face laid on one point on purpose is another.
    UNMAPPED = "unmapped"
    #: The plug a shape of points and no faces takes what its history gives it on.
    FED = {"nurbsCurve": "create", "bezierCurve": "create", "nurbsSurface": "create", "lattice": "latticeInput"}

    def __init__(self) -> None:
        self.points: List[Point] = []
        self.faces: List[List[int]] = []  # each face's points, in order
        self.edges: List[Tuple[int, int, bool]] = []  # (from, to, hard)
        self.face_edges: List[List[int]] = []
        #: ``[(name, its points, each face's points of it or None)]``.
        self.uv_sets: List[Tuple[str, List[Point], List[Optional[List[int]]]]] = []
        self.color_sets: List[Tuple[str, List[Point], List[Optional[List[int]]]]] = []
        self.blank: List[Tuple[str, str]] = []  # ``("UV" or "color", the name)`` of each set made with none in it (:meth:`bare`)
        #: Each face corner's locked normal, face by face; empty where none is.
        self.normals: List[Optional[Point]] = []
        self.method = 3  # how faces that share a normal are weighed for it (:attr:`WEIGHED`)
        self.behind: List[str] = []  # the history that was not applied
        #: Of what hands its geometry on as it is, each node whose change was not: ``(what of a mesh
        #: that is, its kind, the set it is of or none)`` (``_History.LAYS``).
        self.unlaid: List[Tuple[str, str, str]] = []
        #: The UV sets some of whose UVs have a number the file does not say: a projection round an axis
        #: parts those of the faces its seam runs through, in an order of Maya's own.
        self.loose: Set[str] = set()
        #: Whether two faces that run the same way hold their edge hard; ``None`` where it is not known (``MaMeshSteps.LETS``).
        self.holds: Optional[bool] = True
        self.holed: Set[int] = set()  # the faces with a hole, read without it
        #: ``{the edge, or the point: how many levels of a subdivision it stays sharp}``.
        self.edge_creases: Dict[int, float] = {}
        self.point_creases: Dict[int, float] = {}
        #: Each node above it, nearest first: ``(it, the node its geometry goes into, the
        #: plug it goes in on)``.
        self.above: List[Tuple[MaNode, MaNode, str]] = []
        #: What deforms it, in order, and the skin among them.
        self.deforms: List[MaNode] = []
        self.skin: Optional[MaNode] = None
        #: Its points as they come to the first of what deforms it (its own where nothing does),
        #: and from there on every step that moves them, in order; ``None`` where the file does
        #: not say those points, or something plays them.
        self.first: Optional[List[Point]] = None
        self.order: List[MaNode] = []
        #: Those of them that move points by hand after something bent the mesh, or drew it to
        #: another: what they do is no part of :attr:`points`.
        self.late: List[MaNode] = []
        #: The faces that start a corner on from where the file starts them (:meth:`turn`).
        self.turned: Optional[List[int]] = None
        #: How many points it has along each axis, where it is a lattice's (``MaLattice``).
        self.divisions: Optional[Tuple[int, int, int]] = None
        #: The surface whose points these are, where it is a NURBS surface's (``MaNurbsSurface``).
        self.surface: Any = None
        #: Which of its own points each of them goes with, -1 one that nothing moves, where it is a
        #: curve's or a surface's that comes round (``MaCurveShape.going``); ``None`` where each is its own.
        self.goes: Optional[Any] = None
        #: What plays where its points stand before anything deforms them: ``(a point, its axis,
        #: the node and the plug that hold how far it goes from :attr:`first`)``.
        self.played: List[Tuple[int, int, MaNode, str]] = []

    @classmethod
    def worn(cls, values: MaEval, node: MaNode, plug: str, idle: Sequence[str] = ()) -> "MaMesh":
        """What stands between the points of the shape of no faces (a curve, a lattice) *node*
        gives at *plug*, as a file states them, and there, told as a mesh's is: :attr:`above`,
        and what ``deforms`` it, less those of a type of *idle*, which leave it as it comes."""
        key = node.id, plug
        if key not in values.worn:
            held, at, out, seen = cls(), node, plug, set()
            while at.id not in seen:
                seen.add(at.id)
                if at.type in cls.FED:
                    into = cls.FED[at.type]
                    fed = values.source(at, into)
                else:
                    fed, _through, into = (lambda up: (up[:2], *up[2:]) if up else (None, False, ""))(_History.up(values, at, out))
                    if at.type not in ("tweak", *idle) and values.scene.is_a(at, "geometryFilter"):
                        held.deforms.insert(0, at)
                if fed is None:
                    break
                held.above.append((fed[0], at, into))
                at, out = fed
            held.skin = next((step for step in held.deforms if step.type == "skinCluster"), None)
            values.worn[key] = held
        return values.worn[key]

    def sent(self, values: MaEval, node: MaNode, points: List[Point]) -> None:
        """Take *points* for those the shape *node*, of no faces, starts from (:meth:`worn`), and
        sort what stands from there on: what moves them by hand is part of them, until something
        bends them. The first step that does something else leaves them unsaid
        (:attr:`behind`)."""
        steps = [node, *(above for above, _into, _plug in self.above)][-2::-1] if self.above else []
        self.points, bent = points, False
        for step in steps:
            if step in self.deforms:
                bent = True
                self.order.append(step)
            elif bent and self.nudges(values, step):
                self.order.append(step)
                self.late.append(step)
            elif not bent and step.type != "groupParts" and not self._worked(values, step):
                self.behind.append(step.name)
        plays = any(plug.startswith(self.MOVES.get(step.type, "?")) for step in steps for plug in step.sources)
        self.first = None if plays or self.behind else self.points

    @staticmethod
    def keyed(shape: MaNode, count: int) -> List[Tuple[int, int, MaNode, str]]:
        """What plays each of the *count* points the *shape* of no faces states, one by one
        (:attr:`played`)."""
        found = (re.match(r"controlPoints\[(\d+)\](?:\.([xyz])Value)?$", plug) for plug in sorted(shape.sources))
        rows = [(int(hit[1]), axis, f"controlPoints[{hit[1]}].{name}Value") for hit in found if hit for axis, name in enumerate("xyz") if hit[2] in (None, name)]
        return [(at, axis, shape, plug) for at, axis, plug in sorted(rows) if at < count]

    @staticmethod
    def spread(goes: Optional[Any], rows: Dict[int, Any]) -> Dict[int, Any]:
        """*rows*, ``{a point: what a file says of it}``, as each point has it that *goes* with one
        (:attr:`goes`)."""
        return rows if goes is None else {at: rows[own] for at, own in enumerate(goes.tolist()) if own in rows}

    def settled(self, rows: Any, stays: Any) -> Any:
        """*rows*, one for each point, as each has it by which it goes with (:attr:`goes`), one that
        nothing moves as *stays* has it, a number or a row for each."""
        if self.goes is None:
            return rows
        still = self.goes < 0
        return np.where(still.reshape(-1, *[1] * (np.ndim(rows) - 1)), stays, np.asarray(rows)[self.goes])

    def named(self, word: str) -> List[int]:
        """The points of a lattice (:attr:`divisions`) the component *word* names
        (``"pt[0:1][2][0]"``: along ``S``, ``T`` and ``U``), ``S`` counted first, or of a NURBS
        surface (:attr:`surface`); none of any other shape's, or by any other word."""
        if self.surface is not None:
            return self.surface.named(word)
        found = re.match(r"pt((?:\[[\d:*]+\])+)$", word) if self.divisions is not None else None
        spans = [span.partition(":") for span in re.findall(r"\[([\d:*]+)\]", found[1])] if found else []
        if not spans:
            return []
        rows = [range(n) if first == "*" else range(int(first), min(int(last or first) + 1, n)) for (first, _colon, last), n in zip(spans, self.divisions)]
        rows += [range(n) for n in self.divisions[len(rows) :]]
        s, t, _u = self.divisions
        return [a + s * (b + t * c) for c in rows[2] for b in rows[1] for a in rows[0]]

    def index(self, step: MaNode) -> int:
        """Which of the geometries that go into *step* of its history it is."""
        plug = next((plug for _node, into, plug in self.above if into is step), "")
        return int(plug[plug.index("[") + 1 : plug.index("]")]) if "[" in plug else 0

    def turn(self, faces: Iterable[int]) -> None:
        """Start each of *faces* at its next corner: the same face, parted along its other
        diagonal by an application that parts one from the corner it starts at."""
        self.turned = list(faces)
        first = np.cumsum([0, *map(len, self.faces)]).tolist()
        for face in self.turned:
            for loops in (self.faces, self.face_edges, *(loops for _name, _points, loops in (*self.uv_sets, *self.color_sets))):
                if loops[face]:
                    loops[face] = [*loops[face][1:], loops[face][0]]
            if self.normals:
                corners = slice(first[face], first[face + 1])
                self.normals[corners] = [*self.normals[corners][1:], self.normals[corners][0]]

    @classmethod
    def of(cls, values: MaEval, node: MaNode, given: Optional[Tuple[MaNode, "MaMesh"]] = None) -> Optional["MaMesh"]:
        """*node*'s mesh as the file stores it, before any skin or blend shape, but for the
        points moved by hand over its blend shapes alone, which add to them; ``None`` where the
        file stores none. Of a ``nurbsSurface``, its points as one (``MaNurbsSurface.worn``).

        *given*: a step above it that nothing deforms the mesh before, and the mesh it gives, where
        that is worked out: only what stands past the step is worked out then."""
        if node.type == "nurbsSurface":
            from pythontk.file_utils.ma_file.ma_nurbs_surface import MaNurbsSurface

            return MaNurbsSurface.worn(values, node)
        at, plug, seen = node, "outMesh", set()
        mesh: Optional[MaMesh] = None
        steps: List[Tuple[MaNode, str]] = []  # what stands between the mesh found and *node*
        deforms: List[MaNode] = []
        way: List[Tuple[MaNode, MaNode, str]] = []
        lays: Set[int] = set()  # what stands there that changes no geometry
        holder: Optional[MaNode] = None  # the mesh node *mesh* is stated on
        while at.id not in seen:
            seen.add(at.id)
            if given is not None and at is given[0]:
                mesh, holder = given[1]._again(), None
                break
            if at.type == "mesh":
                fed, stated = values.source(at, "inMesh"), cls._stored(values, at)
                if stated is not None:
                    mesh, holder = stated, at
                    if at is not node:
                        break
                if fed is None:
                    break
                steps.append((at, "pnts"))
                way.append((fed[0], at, "inMesh"))
                at, plug = fed
                continue
            mesh_made = _Primitives.make(values, at)
            if mesh_made is not None:
                mesh, holder = mesh_made, None
                break
            above = _History.up(values, at, plug)
            if values.scene.is_a(at, "geometryFilter"):
                steps.append((at, plug))
                if at.type != "tweak":
                    deforms.append(at)
            else:
                steps.append((at, plug))
                lays |= {at.id} if above and above[2] else set()
            if above is None:
                break
            way.append((above[0], at, above[3]))
            at, plug = above[0], above[1]
        if mesh is None:
            return None
        whole = given is None or at is not given[0]
        mesh.above = way if whole else [*way, *given[1].above]
        if node.type == "mesh":  # the one that is drawn says how
            mesh.method = int(values.number(node, "vertexNormalMethod", 3.0))
        bent, maps = False, MaMeshSteps(values, mesh)
        if holder is None and whole and cls.gives(values, at) is False:
            mesh.behind.append(at.name)  # what makes one makes it with its node state at no effect too
        for step, plug in reversed(steps):
            on = None if step in deforms else cls.gives(values, step)
            if on is not None:
                mesh.behind += [] if on else [step.name]
                continue
            if step.id in lays:
                if holder is not node and not mesh.behind:
                    mesh._laid(values, maps, step)
                continue
            if step in deforms:
                bent = bent or step.type != "blendShape" or bool(cls.gone_to(values, step, cls.place(plug), mesh.first is None))
                mesh.first = list(mesh.points) if mesh.first is None else mesh.first
                mesh.order.append(step)
                continue
            if mesh.first is not None:
                mesh.order.append(step)
            if step is holder:
                continue
            if bent and step.type in cls.MOVES and not mesh.behind:
                mesh.late += [step] if cls.nudges(values, step) else []
            elif not mesh._worked(values, step, maps) and step.type != "mesh":
                mesh.behind.append(step.name)
        if mesh.behind:
            mesh.unlaid = []  # it is told of as a mesh that is not what its history gives at all
        if mesh.first is None:
            mesh.first = mesh.points
        if deforms and holder is node or not whole and given[1].first is None or any(plug.startswith(cls.MOVES.get(step.type, "?")) for step, _plug in steps for plug in step.sources):
            mesh.first = None  # stated as Maya last had it, all it goes through done, or played
        mesh.deforms = deforms[::-1]
        mesh.skin = next((d for d in deforms if d.type == "skinCluster"), None)
        return mesh

    def _again(self) -> "MaMesh":
        """Another like it, for the steps past it to change."""
        mesh = copy(self)
        for name in ("points", "edges", "uv_sets", "color_sets", "blank", "normals", "behind", "unlaid", "loose", "order", "late"):
            setattr(mesh, name, copy(getattr(self, name)))
        mesh.first = None
        return mesh

    def _laid(self, values: MaEval, maps: MaMeshSteps, step: MaNode) -> None:
        """Do what *step*, which changes no geometry, changes of the mesh, or say that it does."""
        what = next((what for what, kinds in _History.LAYS.items() if step.type in kinds), "")
        if what and not maps.lay(step):
            self.unlaid.append((what, step.type, maps.lays(step) if what == "UVs" else ""))

    def bare(self) -> Dict[str, str]:
        """``{a UV or a color set that has none in it: which of the two it is}``, which no app but Maya holds; not the
        ``map1`` Maya makes each mesh with, of one that has no UVs."""
        held = {"UV": {name for name, *_rest in self.uv_sets}, "color": {name for name, *_rest in self.color_sets}}
        return {name: f"{kind} set" for kind, name in self.blank if name not in held[kind] and (held["UV"] or name != "map1")}

    def welded(self) -> List[str]:
        """The UV sets with a seam that is cut and not moved apart: a point of the mesh has two UVs in one place there."""
        return [name for name, points, loops in self.uv_sets if self._doubled(points, loops)]

    def _doubled(self, points: Sequence[Point], loops: Sequence[Optional[Sequence[int]]]) -> bool:
        """Whether a point of the mesh has two of *points* that stand in one place, by each face's *loops* of them."""
        ends = [(point, uv) for face, loop in zip(self.faces, loops) if loop for point, uv in zip(face, loop)]
        ends = np.unique(np.asarray(ends, "i8").reshape(-1, 2), axis=0)
        places = np.asarray(points, "f4")[ends[:, 1]] + 0.0
        return len(np.unique(np.column_stack((ends[:, 0], places)), axis=0)) < len(ends)

    def unsure_of(self, uv_set: str) -> bool:
        """Whether a step that was not applied lays the map *uv_set*, or says of none which it is."""
        return any(what == "UVs" and of in (uv_set, "") for what, _kind, of in self.unlaid)

    @staticmethod
    def _above(values: MaEval, node: MaNode) -> Iterator[Tuple[MaNode, str, str]]:
        """``(a node that gives, or changes, the mesh, or the shape of no faces (:attr:`FED`), *node*, the plug that gives
        it on, the one it takes it on, empty where it takes none)``, from that itself up, none of its points read."""
        at, plug, seen = node, "outMesh", set()
        while at.id not in seen:
            seen.add(at.id)
            into = MaMesh.FED.get(at.type, "inMesh" if at.type == "mesh" else "")
            above = (*(values.source(at, into) or (None, "")), False, into) if into else _History.up(values, at, plug)
            yield at, plug, above[3] if above and above[0] else ""
            if not above or not above[0]:
                break
            at, plug = above[:2]

    @staticmethod
    def deformers(values: MaEval, node: MaNode) -> List[Tuple[MaNode, int]]:
        """``(what deforms it, which of what that deforms it is)`` of the mesh, or the shape of no faces
        (:attr:`FED`), *node*, the last first, none of its points read."""
        return [(at, MaMesh.place(plug)) for at, plug, _into in MaMesh._above(values, node) if at.type != "tweak" and values.scene.is_a(at, "geometryFilter")]

    @staticmethod
    def steps(values: MaEval, node: MaNode) -> List[Tuple[MaNode, str]]:
        """``(a modeling step of such a shape *node*: what makes it or changes it, itself too, and deforms
        it not; the plug it takes it on)``, the last first, none of its points read."""
        return [(at, into) for at, _plug, into in MaMesh._above(values, node) if at.type == "tweak" or not values.scene.is_a(at, "geometryFilter")]

    @classmethod
    def gone_to(cls, values: MaEval, step: MaNode, index: int = 0, rests: bool = True) -> Dict[str, Dict[int, MaNode]]:
        """``{the weight of a target of the blend shape *step*: {a step of it: the mesh wired to
        it}}`` of each target on its geometry *index* that brings that to a mesh as it stands
        now: one something deforms, one counted in the world, or any where what comes to *step*
        is not a mesh at rest (*rests*), for then how far that is moves too. A target wired to
        any other mesh is a shape as good as a stated one."""
        blend, out = MaBlendShape(values, step, index), {}
        for target in blend.targets():
            wired = {item: source[0] for item in target.items for source in (values.source(step, f"{target.step(item)}inputGeomTarget"),) if source is not None}
            if wired and not (rests and blend.is_local and not any(cls.deformers(values, held) for held in wired.values())):
                out[target.plug] = wired
        return out

    @staticmethod
    def place(plug: str) -> int:
        """Which of what a deformer deforms its *plug* is of."""
        found = re.search(r"\[(\d+)\]", plug)
        return int(found[1]) if found else 0

    def _worked(self, values: MaEval, step: MaNode, maps: Optional[MaMeshSteps] = None) -> bool:
        """Apply the modeling node *step*, where it only moves points or, by *maps*, which does this
        mesh's other steps, turns faces."""
        if self.behind:
            return False  # what is under it is not what Maya gave it
        moved = self.nudged(values, step, np.array([point[:3] for point in self.points], "f8").reshape(-1, 3))
        if moved is None:
            return maps is not None and maps.lay(step)
        self.points = list(map(tuple, moved.tolist()))
        return True

    @staticmethod
    def least(step: MaNode, plug: str) -> float:
        """The least the number *plug* of the modeling node *step* may be that Maya makes as it says
        (``_Primitives.LEAST``); any may where it holds none to one."""
        return _Primitives.LEAST if plug in _Primitives.INSTEAD.get(step.type, ()) else -math.inf

    #: What holds how far each node that only moves points moves them: a ``tweak``, a mesh's
    #: points and, apart, those of any shape without faces.
    MOVES = {"polyTweak": ("tweak",), "mesh": ("pnts",), "lattice": ("controlPoints",), "nurbsSurface": ("controlPoints",), "tweak": ("vlist[0].vertex", "plist[0].controlPoints")}

    @staticmethod
    def gives(values: MaEval, step: MaNode) -> Optional[bool]:
        """What the node state of the modeling node *step* has it do: ``None``, its work; ``True``, give the
        mesh on as it comes (*No Effect*); ``False``, give none on (*Blocking*), so Maya draws nothing, but
        of a ``tweak``, a deformer, which then gives it on as well (measured in Maya 2025)."""
        state = int(values.number(step, "nodeState")) if step.type not in ("mesh", "lattice", "nurbsSurface") else 0
        return {1: True, 2: step.type == "tweak"}.get(state)

    @classmethod
    def nudged(cls, values: MaEval, step: MaNode, points: Any) -> Optional[Any]:
        """Where *points*, a row each, stand after the modeling node *step*; ``None`` of one
        that does more than move them."""
        if cls.gives(values, step):
            return points
        if step.type == "transformGeometry":
            m = values.matrix(step, "transform")
            m = np.reshape(MaMatrix.inverse(m) if values.get(step, "invertTransform") else m, (4, 4))
            return points @ m[:3, :3] + m[3, :3]
        moves = cls.nudges(values, step)
        if moves is None:
            return None if step.type not in cls.MOVES else points
        which, moved = moves
        if len(which):
            held = which < len(points)
            points = points.copy()
            points[which[held]] += moved[held] * values.number(step, "envelope", 1.0)
        return points

    @classmethod
    def nudges(cls, values: MaEval, step: MaNode) -> Optional[Tuple[Any, Any]]:
        """``(the points, how far each goes)`` of the modeling node *step*, one that only moves
        points (:attr:`MOVES`); ``None`` of any other, and where it moves none."""
        plugs, key = cls.MOVES.get(step.type) if cls.takes(values, step) and not cls.gives(values, step) else None, (step.id, "moves")
        if plugs is None:
            return None
        if key not in values.still:
            moves, plays = {}, False
            for plug in plugs:
                said, wired = dict(values.points(step, plug)), [name for name in step.sources if name.startswith(f"{plug}[")]
                for name in wired:
                    i = int(name[len(plug) + 1 : name.index("]", len(plug))])
                    axes = [axis for axis, part in enumerate(values.parts(step, f"{plug}[{i}]")) if part.startswith(name)]
                    there = values.three(step, f"{plug}[{i}]")
                    said[i] = [there[axis] if axis in axes else held for axis, held in enumerate(said.get(i, (0.0,) * 3))]
                moves.update((i, move) for i, move in said.items() if any(move))
                plays = plays or bool(wired)
            held = np.array(list(moves), "i8"), np.array(list(moves.values()), "f8").reshape(-1, 3)
            if plays:  # as they are now
                return held if len(moves) else None
            values.still[key] = held
        held = values.still[key]
        return held if len(held[0]) else None

    #: The shapes that add the moves of their points to what they are given only where a switch of
    #: their own (*Tweak*) says so, or something plays one; any other always does (measured in Maya 2025).
    SWITCHED = ("nurbsCurve", "bezierCurve", "nurbsSurface")

    @classmethod
    def takes(cls, values: MaEval, step: MaNode) -> bool:
        """Whether *step* adds the moves it says of its points (:attr:`SWITCHED`)."""
        return step.type not in cls.SWITCHED or bool(values.get(step, "tweak")) or any(plug.startswith("controlPoints[") for plug in step.sources)

    def _move(self, moves: Dict[int, Point]) -> None:
        for i, move in moves.items():
            if any(move) and i < len(self.points):
                self.points[i] = tuple(a + b for a, b in zip(self.points[i], move))

    @classmethod
    def _stored(cls, values: MaEval, node: MaNode) -> Optional["MaMesh"]:
        faces = [run for run in node.bulk.get("face[*]", ())]
        single = [(int(name[5:-1]), value) for name, value in node.values.items() if re.match(r"face\[\d+\]$", name)]
        if not faces and not single:
            return None
        mesh = cls()
        mesh.points = [tuple(v) for _i, v in sorted(values.points(node, "vrts").items())]
        mesh._move(values.points(node, "pnts"))
        mesh.edges = [(int(a), int(b), not int(c)) for _i, (a, b, c) in sorted(values.run(node, "edge", 3).items())]
        mesh._read_faces([w for _f, _l, words in sorted(faces, key=lambda r: r[0]) for w in words] + [w for _i, v in sorted(single) for w in v[1]])
        for i in values.indices(node, "uvSet"):
            name = values.get(node, f"uvSet[{i}].uvSetName") or f"map{i + 1}"
            held = [tuple(v) for _i, v in sorted(values.run(node, f"uvSet[{i}].uvSetPoints", 2).items())]
            ids = mesh._uv_ids.get(i, {})
            if held:
                mesh.uv_sets.append((name, held, [ids.get(f) for f in range(len(mesh.faces))]))
            else:
                mesh.blank.append(("UV", name))
        for i in values.indices(node, "colorSet"):
            name = values.get(node, f"colorSet[{i}].colorName") or f"colorSet{i + 1}"
            wide = int(values.get(node, f"colorSet[{i}].representation"))  # numbers a point: 1 an alpha alone (over black), 3 a color with none
            before, after = (0.0,) * 3 if wide == 1 else (), (1.0,) if wide == 3 else ()
            held = [(*before, *v, *after) for _i, v in sorted(values.run(node, f"colorSet[{i}].colorSetPoints", wide).items())]
            ids = mesh._color_ids.get(i, {})
            if held:
                mesh.color_sets.append((name, held, [ids.get(f) for f in range(len(mesh.faces))]))
            else:
                mesh.blank.append(("color", name))
        stated = {i: tuple(v) for i, v in values.run(node, "normals", 3).items() if v[0] < 1e19}  # one Maya works out holds more (``MaParts.UNLOCKED``)
        if stated:
            mesh.normals = [stated.get(i) for i in mesh.corner_fans()]
        mesh.edge_creases, mesh.point_creases = (cls._creased(node.values.get(name)) for name in ("creaseData", "creaseVertexData"))
        return mesh

    @staticmethod
    def _creased(held: Any) -> Dict[int, float]:
        """What *held*, a mesh's creases as the file states them (``dataPolyComponent
        Index_Data Edge 2 0 3 5 1.5``), says of each edge or point."""
        words = held[1] if isinstance(held, tuple) and len(held) == 2 and held[0] == "dataPolyComponent" else ()
        rows = words[3:]
        return {int(at): float(level) for at, level in zip(rows[::2], rows[1::2]) if float(level) > 0.0}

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
        beside: Dict[Tuple[int, int], List[int]] = {}  # (edge, point) -> corners there
        at = 0
        for loop, edges in zip(self.faces, self.face_edges):
            for i, point in enumerate(loop):
                for edge in (edges[i], edges[i - 1]):
                    beside.setdefault((edge, point), []).append(at)
                at += 1
        soft = [
            (held[0], other)
            for (edge, _point), held in beside.items()
            if not self.edges[edge][2]
            for other in held[1:]
        ]
        return MathUtils.connected_components(at, soft)

    #: How Maya weighs each face about a point for the normal they share there, by a mesh's
    #: ``vertexNormalMethod``: ``(by its angle there, by its area)`` (each measured exact).
    WEIGHED = ((False, False), (True, False), (False, True), (True, True))

    def corner_normals(self) -> Any:
        """Each face corner's normal as Maya shows it, a row of each: the locked one, else
        what the faces about it that no hard edge parts give (:meth:`smoothed`)."""
        totals = [len(loop) for loop in self.faces]
        corners = np.concatenate(self.faces).astype("i8") if self.faces else np.zeros(0, "i8")
        out = self.smoothed([p[:3] for p in self.points], corners, totals, self.corner_fans(), self.method)
        for at, stated in enumerate(self.normals):
            size = math.sqrt(MaMatrix.dot(stated, stated)) if stated else 0.0
            if size:
                out[at] = [v / size for v in stated]
        return out

    @classmethod
    def smoothed(cls, points: Any, corners: Any, totals: Any, fans: Any, method: int = 3) -> Any:
        """The normal faces give each of their corners, a row of each.

        Parameters:
            points: A row of each.
            corners: The point at each face corner, face by face.
            totals: How many corners each face has.
            fans: A number for each corner, the same where they share a normal.
            method: How a face counts there (:attr:`WEIGHED`).
        """
        corners, totals, fans = (np.asarray(held, "i8") for held in (corners, totals, fans))
        if not len(corners):
            return np.zeros((0, 3))
        by_angle, by_area = cls.WEIGHED[method]
        first, width = np.repeat(np.cumsum(totals) - totals, totals), np.repeat(totals, totals)
        place = np.arange(len(corners)) - first
        here = np.asarray(points, "f8").reshape(-1, 3)[corners]
        after, before = here[first + (place + 1) % width], here[first + (place - 1) % width]
        faces = np.add.reduceat(np.cross(here, after), np.cumsum(totals) - totals)
        sizes = np.linalg.norm(faces, axis=1, keepdims=True)
        flat = np.repeat(np.divide(faces, sizes, out=np.zeros_like(faces), where=sizes > 0.0), totals, axis=0)
        weight = np.repeat(sizes[:, 0], totals) if by_area else np.ones(len(corners))
        if by_angle:
            a, b = before - here, after - here
            size = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            weight = weight * np.arccos(np.clip(np.divide((a * b).sum(axis=1), size, out=np.ones(len(size)), where=size > 0.0), -1.0, 1.0))
        sums = np.column_stack([np.bincount(fans, flat[:, axis] * weight) for axis in range(3)])[fans]
        size = np.linalg.norm(sums, axis=1, keepdims=True)
        return np.divide(sums, size, out=flat.copy(), where=size > 0.0)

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
    point, edge for edge, face for face and UV for UV as Maya numbers them.

    Each kind's UVs lie by the node's ``createUVs``: 0 none, 1 as they are cut (the
    square 0..1 may not hold them), 2 filling that square, 3 filling it in proportion;
    a cube counts one further, its 2 being each side over the whole square, and a plane
    one less."""

    #: How small a size Maya still makes, where a wire gives less than the channel takes by hand, and what
    #: it makes in place of one below that, one below zero too, by its kind: of these a radius is half of 1
    #: then, as it is of what stands on a side of that size (measured in Maya 2025). Any other size below
    #: zero turns the mesh over.
    LEAST, INSTEAD = 1e-5, {
        "polyPlane": {"width": 1.0, "height": 1.0}, "polyCube": {"width": 1.0, "height": 1.0, "depth": 1.0}, "polyCylinder": {"radius": 0.5},
        "polyCone": {"radius": 0.5}, "polySphere": {"radius": 0.5}, "polyTorus": {"radius": 0.5, "sectionRadius": 0.25},
    }  # fmt: skip

    @classmethod
    def make(cls, values: MaEval, node: MaNode) -> Optional[MaMesh]:
        build = getattr(cls, f"_{node.type}", None)
        if build is None:
            return None

        instead = cls.INSTEAD.get(node.type, {})

        def of(name: str, default: float = 0.0) -> float:
            size = values.number(node, name, default)
            return instead[name] if name in instead and size < cls.LEAST else size

        mesh, half = cls._built(*build(of)), cls._half(node.type, of)
        shift = -of("heightBaseline") * half  # -1 stands it on the origin, 1 hangs it there
        if shift:
            mesh.points = [(x, y + shift, z) for x, y, z in mesh.points]
        if not int(of("createUVs", 1)):
            mesh.uv_sets = []
        axis = values.three(node, "axis")
        if any((axis[0], axis[1] < 0, axis[2])):
            turn = MaMatrix.between((0.0, 1.0, 0.0), axis, (0.0, 0.0, 1.0))
            if node.type in ("polyPlane", "polyPipe"):  # those stand along Z first
                turn = MaMatrix.mul(MaMatrix.rotation((math.pi / 2, 0.0, 0.0)), MaMatrix.between((0.0, 0.0, 1.0), axis))
            mesh.points = [MaMatrix.point(p, turn) for p in mesh.points]
        return mesh

    @classmethod
    def _half(cls, kind: str, of) -> float:
        """Half the height a kind's *Height Baseline* counts by."""
        if kind in ("polyCylinder", "polyPipe"):
            _wide, wall, dome = cls._domed(of, kind == "polyPipe")
            return wall / 2 + dome
        return {
            "polyCube": lambda: of("height", 1.0) / 2,
            "polyCone": lambda: of("height", 2.0) / 2,
            "polyPrism": lambda: of("length", 2.0) / 2,
            "polyPyramid": lambda: cls._pyramid(of)[1] / 2,
            "polySphere": lambda: of("radius", 1.0),
            "polyTorus": lambda: of("sectionRadius", 0.5),
        }.get(kind, lambda: 0.0)()

    @staticmethod
    def _domed(of, pipe: bool = False) -> Tuple[float, float, float]:
        """``(the radius, or a pipe's thickness; the wall's height; how far a cap stands
        out)``: a round cap is half a ball on top of the height or, with *Round Cap Height
        Compensation*, taken out of it, the wall no lower than a hundredth. A pipe's height
        is half what its node says."""
        round_cap, least, wide, height = bool(of("roundCap")), 0.01, of("radius", 1.0), of("height", 2.0)
        both = 1 if pipe else 2  # how many times the two caps take of it
        if pipe:  # which always has a hole through it
            wide, height = min(of("thickness", 0.5), wide - 1e-5), height / 2
        if round_cap and of("roundCapHeightCompensation"):
            wide = min(wide, (height - least) / both)
            height -= both * wide
        return wide, height, (wide * both / 2 if round_cap else 0.0)

    @staticmethod
    def _built(points, edges, faces, uvs, uv_faces, soft) -> MaMesh:
        mesh = MaMesh()
        mesh.points, mesh.faces = points, faces
        mesh.edges = [(a, b, not soft(a, b)) for a, b in edges]
        counts, start, end = np.array([len(loop) for loop in faces]), *np.array(edges, "i8").reshape(-1, 2).T
        here = np.array([point for loop in faces for point in loop], "i8")
        there, last = np.roll(here, -1), np.cumsum(counts) - 1
        there[last] = here[last - counts + 1]
        held, asked = (np.minimum(a, b) * len(points) + np.maximum(a, b) for a, b in ((start, end), (here, there)))
        order = np.argsort(held, kind="stable")
        found = order[np.searchsorted(held[order], asked, side="right") - 1].tolist()
        mesh.face_edges = [found[at - count + 1 : at + 1] for at, count in zip(last.tolist(), counts.tolist())]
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

        def apart(self) -> None:
            """Share no UV with what stands so far."""
            self._at = {key: at for key, at in self._at.items() if key[0] != id(self.uvs)}

        def add(self, down: int, place, us: Sequence[float], low: float, high: float, back: bool = False, uvs_back: bool = False) -> List[List[int]]:
            """One more grid, a point at each *place*, given back row by row, *us* being how far across the
            map each of its columns lies. *back*: Maya numbers what is new of each row, and its faces, from the
            other end; *uvs_back*, its UVs too."""
            across = len(us) - 1
            columns, laid = (range(across + 1)[:: -1 if turned else 1] for turned in (back, uvs_back))
            rows = [[self._one(self.points, place(i / across, j / down)) for i in columns][:: -1 if back else 1] for j in range(down + 1)]
            flat = [[self._one(self.uvs, (us[i], low + high * j / down)) for i in laid][:: -1 if uvs_back else 1] for j in range(down + 1)]
            for j in range(down):
                for i in reversed(range(across)) if back else range(across):
                    for held, out in ((rows, self.faces), (flat, self.uv_faces)):
                        out.append([held[j][i], held[j][i + 1], held[j + 1][i + 1], held[j + 1][i]])
            return [row[:: -1 if back else 1] for row in rows]

    @classmethod
    def _polyCube(cls, of):
        w, h, d = of("width", 1.0) / 2, of("height", 1.0) / 2, of("depth", 1.0) / 2
        sw, sh, sd = (int(of(f"subdivisions{n}", 1)) for n in ("Width", "Height", "Depth"))
        # Where the left, the front and the right column start, where the last ends, and how
        # high a row is: the sides unfold as a cross.
        mode = int(of("createUVs", 3))
        columns, high = {1: ((-1.0, 0.0, 1.0, 2.0), 1.0), 4: ((0.125, 0.375, 0.625, 0.875), 0.25)}.get(mode, ((0.0, 0.33, 0.33 + 1 / 3, 1.0), 0.25))
        flat = cls._Sides()

        def add(across: int, down: int, place, column: int, row: int, back: bool = False) -> List[List[int]]:
            shares = [i / across for i in range(across + 1)]
            if mode == 2:  # each side fills the square
                flat.apart()
                return flat.add(down, place, shares, 0.0, 1.0, back)
            start, end = columns[column], columns[column + 1]
            us = [start + (end - start) * share for share in shares]
            if mode not in (1, 4) and column != 1:  # a side is cut as if a quarter wide, from its free end
                us = [start, *(0.75 + 0.25 * share for share in shares[1:])] if column else [*(0.25 * share for share in shares[:-1]), end]
            return flat.add(down, place, us, row * high, high, back, back)

        around = add(sw, sh, lambda u, v: (w * (2 * u - 1), h * (2 * v - 1), d), 1, 0)
        around += add(sw, sd, lambda u, v: (w * (2 * u - 1), h, d * (1 - 2 * v)), 1, 1)[1:]
        around += add(sw, sh, lambda u, v: (w * (2 * u - 1), h * (1 - 2 * v), -d), 1, 2)[1:]
        around += add(sw, sd, lambda u, v: (w * (2 * u - 1), -h, d * (2 * v - 1)), 1, 3)[1:]
        right = add(sd, sh, lambda u, v: (w, h * (2 * v - 1), d * (1 - 2 * u)), 2, 0, back=True)
        left = add(sd, sh, lambda u, v: (-w, h * (2 * v - 1), d * (2 * u - 1)), 0, 0)
        edges: Dict[FrozenSet[int], Tuple[int, int]] = {}  # of the four sides about X first, then of each end: along its rows, then up its columns
        for rows in (around, right, left):
            for ends in (*(pair for row in rows for pair in zip(row, row[1:])), *(pair for pair_of in zip(rows, rows[1:]) for pair in zip(*pair_of))):
                edges.setdefault(frozenset(ends), ends)
        sides = [{k for k, (v, e) in enumerate(zip(p, (w, h, d))) if abs(abs(v) - e) < 1e-9} for p in flat.points]
        same = lambda a, b: {k for k in sides[a] & sides[b] if flat.points[a][k] * flat.points[b][k] >= 0}  # noqa: E731
        return flat.points, list(edges.values()), flat.faces, flat.uvs, flat.uv_faces, lambda a, b: len(same(a, b)) < 2

    @classmethod
    def _polyPlane(cls, of):
        w, h = of("width", 1.0) / 2, of("height", 1.0) / 2
        flat = cls._Sides()
        across, down = int(of("subdivisionsWidth", 10)), int(of("subdivisionsHeight", 10))
        long = max(w, h) or 1.0
        wide, high = (w / long, h / long) if int(of("createUVs", 1)) == 2 else (1.0, 1.0)
        along = of("heightBaseline") * h  # a plane's height lies along Z
        rows = flat.add(down, lambda u, v: (w * (2 * u - 1), 0.0, h * (1 - 2 * v) + along), [wide * i / across for i in range(across + 1)], 0.0, high)
        edges = [(row[i], end) for row, over in zip(rows, [*rows[1:], None]) for i in range(across + 1) for end in (*row[i + 1 : i + 2], *(over or ())[i : i + 1])]
        rim = [{side for side, on in (("left", i % (across + 1) == 0), ("right", i % (across + 1) == across), ("near", i <= across), ("far", i > across * down + down - 1)) if on} for i in range(len(flat.points))]
        return flat.points, edges, flat.faces, flat.uvs, flat.uv_faces, lambda a, b: not rim[a] & rim[b]

    class _Lathe:
        """Rings about Y, from the bottom up, closed by a face, a fan or nothing."""

        def __init__(self, around: int):
            self.around = around
            self.points: List[Point] = []
            self._rounds: List[Tuple[int, int]] = []  # the edges of its rings, those from one to the next, and those to a pole
            self._ups: List[Tuple[int, int]] = []
            self._spokes: List[Tuple[int, int]] = []
            self.uvs: List[Point] = []
            self.faces: List[List[int]] = []
            self.uv_faces: List[List[int]] = []

        @property
        def edges(self) -> List[Tuple[int, int]]:
            return [*self._rounds, *self._ups, *self._spokes]

        @property
        def steep(self) -> bool:
            """Whether two sides meet at an edge Maya makes hard."""
            return self.is_steep(self.around)

        @staticmethod
        def is_steep(count: int) -> bool:
            """Whether a full turn in *count* steps bends at each by 30 degrees or more."""
            return count <= 12

        def ring(self, radius: float, height: float, lead: int = 1) -> int:
            first, step = len(self.points), 2 * math.pi / self.around
            self.points += [(radius * math.cos(step * k), height, -radius * math.sin(step * k)) for k in range(lead, self.around + lead)]
            self._rounds += [(first + k, first + (k + 1) % self.around) for k in range(self.around)]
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
            self._ups += [(lower + i, upper + i) for i in range(self.around)]
            for i in range(self.around):
                k = (i + 1) % self.around
                self.faces.append([lower + i, lower + k, upper + k, upper + i])
                self.uv_faces.append([low_uv(i), low_uv(i + 1), high_uv(i + 1), high_uv(i)])

        def loop(self, rings: Sequence[int], back: bool = False) -> None:
            """The faces that join each ring to the next and the last to the first, their UVs
            a row a ring, down from 1 or, with *back*, up from 0."""
            rows = [self.row(0.0, 1.0, j / len(rings) if back else 1 - j / len(rings)) for j in range(len(rings) + 1)]
            for j, a in enumerate(rings):
                b = rings[(j + 1) % len(rings)]
                self._ups += [(a + i, b + i) for i in range(self.around)]
                for i in range(self.around):
                    k = (i + 1) % self.around
                    self.faces.append([a + k, a + i, b + i, b + k])
                    self.uv_faces.append([rows[j] + i + 1, rows[j] + i, rows[j + 1] + i, rows[j + 1] + i + 1])

        def soft(self, walls: Sequence[Sequence[int]], rims: Sequence[int]):
            """``(a point, another) -> whether the edge between them is soft``: hard are the
            rings of *rims*, and where the sides meet steeply those up each of *walls*, a run
            of rings."""
            up = {pair for wall in walls if self.steep for pair in zip(wall, wall[1:])}

            def soft(a: int, b: int) -> bool:
                (a, i), (b, j) = ((at - at % self.around, at % self.around) for at in sorted((a, b)))
                return not (a in rims if a == b else i == j and (a, b) in up)

            return soft

        def close(self, ring: int, top: bool, uv, pole: Optional[int] = None, pole_uv=None) -> None:
            """Over *ring* one face, or a fan to point *pole*."""
            n = self.around
            if pole is None:
                turn = range(n) if top else [-k % n for k in range(n)]
                self.faces.append([ring + k for k in turn])
                self.uv_faces.append([uv(k) for k in turn])
                return
            self._spokes += [(ring + k, pole) if top else (pole, ring + k) for k in range(n)]
            for i in range(n):
                ends = (i, i + 1) if top else (i + 1, i)
                self.faces.append([ring + k % n for k in ends] + [pole])
                self.uv_faces.append([uv(k) for k in ends] + [pole_uv(i)])

    #: By ``createUVs``: a cap's middle across and up (the upper one's as far from 1), its
    #: two radii, then the wall's ends across and up.
    _CYLINDER = {
        1: (0.5, -0.5, 0.5, 0.5, (0.0, 1.0), (0.0, 1.0)),
        2: (0.50188, 0.125, 0.5, 0.125, (0.0, 1.0), (0.25, 0.75)),
        3: (0.5, 0.15625, 0.15625, 0.15625, (0.375, 0.625), (0.3125, 0.6875)),
    }

    @staticmethod
    def _caps(rows: int, radius: float, dome: float) -> List[Tuple[float, float]]:
        """Each ring of a cap's from the middle out: ``(its radius, how far it stands out)``."""
        if not dome:
            return [(radius * (k + 1) / rows, 0.0) for k in range(rows)]
        turns = [math.pi / 2 * (k + 1) / rows for k in range(rows)]
        return [(radius * math.sin(t), dome * math.cos(t)) for t in turns[:-1]] + [(radius, 0.0)]

    @classmethod
    def _polyCylinder(cls, of):
        return cls._column(of, int(of("subdivisionsAxis", 20)), *cls._domed(of))

    @classmethod
    def _polyPrism(cls, of):
        around = int(of("numberOfSides", 3))
        radius = of("sideLength", 1.0) / (2 * math.sin(math.pi / around))
        return cls._column(of, around, radius if radius >= cls.LEAST else 0.5, of("length", 2.0), 0.0)

    @classmethod
    def _column(cls, of, around: int, radius: float, height: float, dome: float):
        """A wall of *around* sides between two caps."""
        up, caps = int(of("subdivisionsHeight", 1)), int(of("subdivisionsCaps"))
        mode = int(of("createUVs", 2))
        across, low, wide, high, sides, stop = cls._CYLINDER.get(mode, cls._CYLINDER[2])
        poles = low, 1 - low
        if mode == 3 and of("maya2022UVs"):  # what that release made of it
            stop, poles = (0.3125, 0.68844), (0.15, 0.8375)
        turned, rows = cls._Lathe(around), max(caps, 1)
        shares, cap = [(k + 1) / rows for k in range(rows)], cls._caps(rows, radius, dome)
        under = [turned.flat_ring((across, low), wide * s, high * s) for s in shares]
        walls = [turned.row(*sides, stop[0] + (stop[1] - stop[0]) * j / up) for j in range(up + 1)]
        over = [turned.flat_ring((across, 1 - low), wide * s, high * s) for s in reversed(shares)]
        rings = [turned.ring(r, -height / 2 - out) for r, out in cap[:-1]]
        rings += [turned.ring(radius, height * (j / up - 0.5)) for j in range(up + 1)]
        rings += [turned.ring(r, height / 2 + out) for r, out in reversed(cap[:-1])]
        under_at = [lambda k, f=first: f + k % around for first in under]
        walls_at = [lambda k, f=first: f + k for first in walls]
        over_at = [lambda k, f=first: f + (around - 2 - k) % around for first in over]
        uv_rows = [*zip(under_at, under_at[1:]), *zip(walls_at, walls_at[1:]), *zip(over_at, over_at[1:])]
        for (a, b), (low_uv, high_uv) in zip(zip(rings, rings[1:]), uv_rows):
            turned.band(a, b, low_uv, high_uv)
        if caps:
            foot, first = len(turned.points), len(turned.uvs)
            turned.points += [(0.0, -height / 2 - dome, 0.0), (0.0, height / 2 + dome, 0.0)]
            turned.uvs += [(across, poles[0]), (across, poles[1])]
            turned.close(rings[0], False, under_at[0], foot, lambda _i: first)
            turned.close(rings[-1], True, over_at[-1], foot + 1, lambda _i: first + 1)
        else:
            turned.close(rings[0], False, under_at[0])
            turned.close(rings[-1], True, over_at[-1])
        walls = rings[rows - 1 : rows + up]
        return turned.points, turned.edges, turned.faces, turned.uvs, turned.uv_faces, turned.soft([walls], () if of("roundCap") else (walls[0], walls[-1]))

    @classmethod
    def _polyPipe(cls, of):
        radius, around = of("radius", 1.0), int(of("subdivisionsAxis", 20))
        up, rows = int(of("subdivisionsHeight", 1)), max(int(of("subdivisionsCaps", 1)), 1)
        thick, height, dome = cls._domed(of, pipe=True)
        turned = cls._Lathe(around)
        wall = [height * (j / up - 0.5) for j in range(up + 1)]
        turns = [math.pi * k / rows for k in range(1, rows)]
        over = [
            (radius - thick / 2 - math.cos(t) * thick / 2, height / 2 + dome * math.sin(t)) if dome else (radius - thick * (1 - k / rows), height / 2)
            for k, t in enumerate(turns, 1)
        ]
        inner, outer = [(radius - thick, y) for y in wall], [(radius, y) for y in reversed(wall)]
        rings = [turned.ring(r, y, lead=0) for r, y in [*inner, *over, *outer, *((r, -y) for r, y in reversed(over))]]
        turned.loop(rings)
        inside, outside = rings[: up + 1], rings[up + rows : 2 * up + rows + 1]
        rims = () if of("roundCap") else (inside[0], inside[-1], outside[0], outside[-1])
        return turned.points, turned.edges, turned.faces, turned.uvs, turned.uv_faces, turned.soft([inside, outside], rims)

    #: As the cylinder's: its cap's middle and radii, then the wall's ends across and its foot.
    _CONE = {
        1: (0.5, -0.5, 0.5, 0.5, (0.0, 1.0), 0.0),
        2: (0.50188, 0.25, 0.5, 0.25, (0.0, 1.0), 0.5),
        3: (0.5, 0.25, 0.25, 0.25, (0.25, 0.75), 0.5),
    }

    @classmethod
    def _polyCone(cls, of):
        radius = of("radius", 1.0)
        return cls._spike(of, int(of("subdivisionsAxis", 20)), int(of("subdivisionsCap")), radius, of("height", 2.0), radius if of("roundCap") else 0.0)

    @classmethod
    def _polyPyramid(cls, of):
        return cls._spike(of, int(of("numberOfSides", 4)), int(of("subdivisionsCaps")), *cls._pyramid(of), 0.0)

    @classmethod
    def _pyramid(cls, of) -> Tuple[float, float]:
        """``(its radius, its height)``: every edge is as long as a side; one below zero stands on its tip."""
        side = of("sideLength", 1.0)
        radius = abs(side) / (2 * math.sin(math.pi / int(of("numberOfSides", 4))))
        return radius if radius >= cls.LEAST else 0.5, math.copysign(math.sqrt(max(side * side - radius * radius, 0.0)), side)

    @classmethod
    def _spike(cls, of, around: int, caps: int, radius: float, height: float, dome: float):
        """A wall of *around* sides from a cap to a tip."""
        up, rows = int(of("subdivisionsHeight", 1)), max(caps, 1)
        across, low, wide, high, (left, right), foot = cls._CONE.get(int(of("createUVs", 2)), cls._CONE[2])
        turned = cls._Lathe(around)
        shares = [(k + 1) / rows for k in range(rows)]
        under = [turned.flat_ring((across, low), wide * s, high * s) for s in shares]
        walls = [turned.row(left + (0.5 - left) * j / up, right + (0.5 - right) * j / up, foot + (1 - foot) * j / up) for j in range(up)]
        rings = [turned.ring(r, -height / 2 - out) for r, out in cls._caps(rows, radius, dome)[:-1]]
        rings += [turned.ring(radius * (1 - j / up), height * (j / up - 0.5)) for j in range(up)]
        under_at = [lambda k, f=first: f + k % around for first in under]
        walls_at = [lambda k, f=first: f + k for first in walls]
        for (a, b), (low_uv, high_uv) in zip(zip(rings, rings[1:]), [*zip(under_at, under_at[1:]), *zip(walls_at, walls_at[1:])]):
            turned.band(a, b, low_uv, high_uv)
        if caps:
            turned.points.append((0.0, -height / 2 - dome, 0.0))
            turned.uvs.append((0.5, low))
            turned.close(rings[0], False, under_at[0], len(turned.points) - 1, lambda _i, f=len(turned.uvs) - 1: f)
        else:
            turned.close(rings[0], False, under_at[0])
        turned.points.append((0.0, height / 2, 0.0))
        turned.uvs.append((0.5, 1.0))
        turned.close(rings[-1], True, walls_at[-1], len(turned.points) - 1, lambda _i, f=len(turned.uvs) - 1: f)
        # Maya makes the wall's own edges hard only where the cap is subdivided; the tip's always.
        soft = turned.soft([rings[rows - 1 :]] if caps > 1 else [], rings[rows - 1 : rows])
        tip, steep = len(turned.points) - 1, turned.steep
        return turned.points, turned.edges, turned.faces, turned.uvs, turned.uv_faces, lambda a, b: soft(a, b) and not (steep and tip in (a, b))

    @classmethod
    def _polySphere(cls, of):
        radius, around, up = of("radius", 1.0), int(of("subdivisionsAxis", 20)), int(of("subdivisionsHeight", 20))
        turned = cls._Lathe(around)
        angles = [math.pi * (j / up - 0.5) for j in range(1, up)]
        rings = [turned.ring(radius * math.cos(a), radius * math.sin(a)) for a in angles]
        rows_at = [lambda k, f=turned.row(0.0, 1.0, j / up): f + k for j in range(1, up)]
        for (a, b), (low_uv, high_uv) in zip(zip(rings, rings[1:]), zip(rows_at, rows_at[1:])):
            turned.band(a, b, low_uv, high_uv)
        each = int(of("createUVs", 2)) != 1  # a pole's UV for each face there, or one for all
        for ring, row, top in ((rings[0], rows_at[0], False), (rings[-1], rows_at[-1], True)):
            first = len(turned.uvs)
            turned.points.append((0.0, radius if top else -radius, 0.0))
            turned.uvs += [((i + 0.5) / around, float(top)) for i in range(around)] if each else [(0.5, float(top))]
            turned.close(ring, top, row, len(turned.points) - 1, lambda i, f=first: f + i * each)
        poles, rims = range(len(turned.points) - 2, len(turned.points)), rings if turned.is_steep(up) else ()
        soft, steep = turned.soft([rings], rims), turned.steep
        return turned.points, turned.edges, turned.faces, turned.uvs, turned.uv_faces, lambda a, b: soft(a, b) and not (steep and (a in poles or b in poles))

    @classmethod
    def _polyTorus(cls, of):
        radius, section, twist = of("radius", 1.0), of("sectionRadius", 0.5), of("twist")
        around, up = int(of("subdivisionsAxis", 20)), int(of("subdivisionsHeight", 20))
        turned = cls._Lathe(around)
        turns = [2 * math.pi * j / up + twist for j in range(up)]
        rings = [turned.ring(radius - section * math.cos(t), section * math.sin(t)) for t in turns]
        turned.loop(rings, back=bool(of("reverseTexture")))
        rims = rings if turned.is_steep(up) else ()
        return turned.points, turned.edges, turned.faces, turned.uvs, turned.uv_faces, turned.soft([[*rings, rings[0]], rings[:1] + rings[-1:]], rims)

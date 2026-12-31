# !/usr/bin/python
# coding=utf-8
"""A ``.ma``'s lattice deformer (``ffd``): the points that bend what it deforms.

Maya keeps an ``ffd``'s rest as a ``baseLattice`` (a unit cube its transform places) and
its bend as a ``lattice`` shape (its points, in a unit cube of their own, which its
transform places). A point of a shape it deforms is found in the rest cube, and stands
where the lattice's points carry it: along each axis, by Bernstein's polynomials over all
its points (global mode), or over the few about the cell it stands in (local mode, as many
as ``localInfluence`` says; 2 blend a cell's own points linearly). A point beyond the rest
is left alone, bent as the blend runs on, or bent less the farther it stands (each axis by
``1 - how far / outsideFalloffDist``, in the rest's unit). Measured in Maya to its single
precision.

A lattice's points are a shape's as a mesh's are: what deforms them (a cluster, a skin, a blend
shape, another lattice) moves them by its own law (``MaDeforms``), and the ``ffd`` bends by where
they stand then, against a rest that stays (:meth:`MaLattice.worn`).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_math import Matrix
from pythontk.file_utils.ma_file.ma_shapes import MaMesh
from pythontk.file_utils.ma_file.ma_text import MaNode

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval

Point = Tuple[float, ...]


class MaLattice:
    """What an ``ffd`` node holds.

    Parameters:
        node: The ``ffd``; ``None`` of a lattice that bends nothing (:meth:`alone`).
        lattice: Its ``lattice`` shape, whose points bend.
        base: Its ``baseLattice`` shape, its rest.
        divisions: Its points along each axis (``S``, ``T``, ``U``).
        points: Its points, in its lattice's own unit cube, ``S`` counted first, then ``T``.

    Example:
        >>> held = MaLattice.of(values, ffd)
        >>> held.piecewise_linear     # a cell's 8 points alone bend a point in it
        >>> held.deform(point, held_world, rest_world)
    """

    #: How far a point of an even lattice may stand from where its axes put it, of the
    #: lattice's size: what single precision, which Maya keeps them in, leaves.
    EVEN = 1e-6
    #: How far past its rest a point is still inside it, of the rest's size (Maya's own).
    FACE = 5e-4

    def __init__(self, node: Optional[MaNode], lattice: MaNode, base: Optional[MaNode], divisions: Tuple[int, int, int], points: Sequence[Point]):
        self.node, self.lattice, self.base = node, lattice, base
        self.divisions, self.points = tuple(divisions), [tuple(p) for p in points]
        #: Its points as they come to the first of what deforms them (its own where nothing does).
        self.first: List[Point] = self.points
        #: What plays them one by one from there, before what deforms them (``MaMesh.played``).
        self.played: List[Tuple[int, int, MaNode, str]] = []
        #: What deforms them, in order (:meth:`worn`).
        self.deforms: List[MaNode] = []
        self.local = False
        #: How many points along each axis bend a point in local mode.
        self.reach: Tuple[int, int, int] = (2, 2, 2)
        #: Which points it bends: 0 those inside its rest, 1 all, 2 those inside and near.
        self.outside = 0
        #: How far beyond its rest, in the rest's unit, a point is still bent (:attr:`outside` 2).
        self.falloff = 1.0
        self.envelope = 1.0
        #: How much wider its rest is than its lattice's own cube along each axis, where the
        #: rest always stands with it (``MaNodes`` says so); ``None`` where the two stand apart.
        self.spread: Optional[Tuple[float, ...]] = None
        #: The keyed lattice it was told from, where it says so (``LatticeKeys``).
        self.keys: Any = None

    @classmethod
    def of(cls, values: MaEval, node: MaNode, part: bool = False) -> Optional["MaLattice"]:
        """The lattice of the ``ffd`` *node* as it stands now; ``None`` where its lattice or rest
        is not wired or placed, its points are not known (:meth:`alone`), or it bends some of a
        shape's points alone (weights, a part of them) and *part* does not say that it may."""
        bent, rest = values.source(node, "deformedLatticePoints"), values.source(node, "baseLatticeMatrix")
        if bent is None or rest is None or bent[0].type != "lattice" or rest[0].type != "baseLattice":
            return None
        if not rest[0].parents:
            return None
        if values.get(node, "bindToOriginalGeometry") if part else not cls.bends_all(values, node):
            return None
        held = cls.alone(values, bent[0])
        if held is None:
            return None
        held.node, held.base = node, rest[0]
        held.local = bool(values.get(node, "local"))
        held.reach = tuple(int(values.number(node, f"localInfluence{a}", 2.0)) for a in "STU")
        held.outside = int(values.number(node, "outsideLattice", 0.0))
        held.falloff = values.number(node, "outsideFalloffDist", 1.0)
        held.envelope = values.number(node, "envelope", 1.0)
        return held

    @classmethod
    def alone(cls, values: MaEval, shape: MaNode) -> Optional["MaLattice"]:
        """The ``lattice`` *shape* by itself, bending nothing, its points where they stand now;
        ``None`` where it is not placed, its points are not stated, or only Maya works out what
        moves them (:meth:`left`)."""
        from pythontk.file_utils.ma_file.ma_deforms import MaDeforms

        worn = cls.worn(values, shape)
        if not shape.parents or worn.first is None or worn.played and cls._shaped(worn):
            return None
        points = MaDeforms.points(values, shape, worn) if worn.deforms or worn.played else worn.first
        if points is None:
            return None
        held = cls(None, shape, None, worn.divisions, np.asarray(points).tolist())
        held.first, held.played, held.deforms = worn.first, worn.played, worn.deforms
        return held

    @classmethod
    def worn(cls, values: MaEval, shape: MaNode) -> MaMesh:
        """The ``lattice`` *shape* as a mesh of no faces: what deforms its points, and where those
        come to the first of that (``first``; ``None`` where the file does not state them), as
        :class:`MaDeforms` reads a mesh."""
        held = MaMesh.worn(values, shape, "latticeOutput")
        if held.divisions is None:
            source = held.above[-1][0] if held.above else shape
            stated = source.values.get("cached") if source.type == "lattice" else None
            if isinstance(stated, tuple) and len(stated) == 2 and stated[0] == "lattice":
                held.divisions, points = cls.read(stated[1])
                held.played = held.keyed(source, len(points))
                wired = {row[:2] for row in held.played}
                for i, move in values.points(source, "controlPoints").items():
                    if i < len(points):
                        points[i] = tuple(a + (0.0 if (i, axis) in wired else b) for axis, (a, b) in enumerate(zip(points[i], move)))
                held.sent(values, shape, points)
        return held

    @staticmethod
    def plays(step: MaNode) -> bool:
        """Whether something plays how far *step* moves points by hand."""
        return any(plug.startswith(MaMesh.MOVES.get(step.type, "?")) for plug in step.sources)

    @staticmethod
    def _shaped(worn: MaMesh) -> bool:
        """Whether a blend shape moves points :attr:`played`: another app's keys on a point end
        where shapes of it start."""
        return any(step.type == "blendShape" for step in worn.deforms)

    @classmethod
    def left(cls, values: MaEval, shape: MaNode) -> str:
        """Why :meth:`alone` answers nothing of the ``lattice`` *shape*, as its author knows it."""
        from pythontk.file_utils.ma_file.ma_deforms import MaDeforms

        worn = cls.worn(values, shape)
        if any(map(cls.plays, [shape, *(node for node, _into, _plug in worn.above)][:-1])):
            return "keys on its own points, over what moves those"
        if worn.played and cls._shaped(worn):
            return "keys on its own points, under a blend shape"
        over, points = MaDeforms(values, shape, worn), None if worn.first is None else np.array(worn.first, "f8")
        for step in worn.deforms if points is not None else ():
            points = over.through(step, points)
            if points is None:
                return f"{step.type} on its points"
        return "points the file does not state"

    @staticmethod
    def spans(points: Sequence[int], divisions: Sequence[int]) -> List[str]:
        """*points* of a lattice of *divisions* as the components that name them, a run of them
        along ``S`` as one, in their order (``MaMesh.named``)."""
        (s, t, _u), out = divisions, []
        for at in points:
            a, b, c = at % s, at // s % t, at // (s * t)
            if out and out[-1][1:] == [a - 1, b, c]:
                out[-1][1] = a
            else:
                out.append([a, a, b, c])
        return [f"pt[{first if first == last else f'{first}:{last}'}][{b}][{c}]" for first, last, b, c in out]

    def idle(self, values: MaEval) -> bool:
        """Whether its ``ffd`` has nothing to bend, as the one Maya copies with a lattice."""
        return self.node is not None and not any(values.source(self.node, f"input[{i}].inputGeometry") for i in values.indices(self.node, "input"))

    @staticmethod
    def bends_all(values: MaEval, node: MaNode) -> bool:
        """Whether the deformer *node* bends every point of what goes into it, each whole."""
        if any(plug.startswith("weightList") for plug in node.sources) or values.get(node, "bindToOriginalGeometry"):
            return False
        for i in values.indices(node, "input"):
            if values.get(node, f"input[{i}].componentTagExpression") not in (None, "*"):
                return False
            if any(share != 1.0 for (share,) in values.run(node, f"weightList[{i}].weights", 1).values()):
                return False
            fed = values.source(node, f"input[{i}].inputGeometry")
            if fed is not None and fed[0].type == "groupParts":
                held = values.stored(fed[0], "inputComponents")
                if isinstance(held, tuple) and [str(word) for word in held[1][1:]] not in ([], ["vtx[*]"]):
                    return False
        return True

    @staticmethod
    def read(words: Sequence[str]) -> Tuple[Tuple[int, int, int], List[Point]]:
        """A ``lattice`` shape's stated data: its divisions, then its points."""
        divisions = (int(words[0]), int(words[1]), int(words[2]))
        count = int(words[3])
        numbers = [float(w) for w in words[4 : 4 + 3 * count]]
        return divisions, [tuple(numbers[3 * i : 3 * i + 3]) for i in range(count)]

    @staticmethod
    def rest_name(name: str) -> str:
        """What Maya names the rest of the lattice it named *name* (``ffd1Lattice``, ``ffd1Base``)."""
        return f"{name[: -len('Lattice')] if name.endswith('Lattice') else name}Base"

    @staticmethod
    def even(divisions: Sequence[int]) -> List[Point]:
        """The points of an unbent lattice of *divisions*: a unit cube about its center, in the middle of
        which a single division stands."""
        s, t, u = divisions
        axis = [[i / (n - 1) - 0.5 for i in range(n)] if n > 1 else [0.0] for n in (s, t, u)]
        return [(axis[0][a], axis[1][b], axis[2][c]) for c in range(u) for b in range(t) for a in range(s)]

    @property
    def piecewise_linear(self) -> bool:
        """Whether only the 8 points of the cell a point stands in bend it, each by how near
        it stands (a cell's trilinear blend): local mode reaching 2 points each way; or all
        points (global mode) where there are 2 along each axis, or they stand as an even
        lattice moved, turned, sized or sheared, which every blend carries alike (where nothing
        moves them: else they may stand another way next)."""
        return max(self.window) <= 2 or not (self.deforms or self.played) and self._affine()

    @property
    def window(self) -> Tuple[int, ...]:
        """How many of its points bend a point along each axis."""
        return tuple(self._window(n, r) for n, r in zip(self.divisions, self.reach))

    @property
    def faces_stand(self) -> bool:
        """Whether every point on a face of it stands where it rests: what is left alone
        beyond its rest is then where the bend, run on from the nearest face, puts it. Not said
        of one whose points something moves."""
        if self.deforms or self.played:
            return False
        s, t, u = self.divisions
        moves = np.abs(np.array(self.points, "f8") - np.array(self.even(self.divisions)) * (self.spread or (1.0, 1.0, 1.0)))
        grid = moves.max(axis=1).reshape(u, t, s)
        return all(np.take(grid, at, axis=axis).max() <= self.EVEN for axis in range(3) for at in (0, -1))

    def _window(self, n: int, reach: int) -> int:
        """How many of an axis's *n* points bend a point along it."""
        return max(1, min(reach, n) if self.local else n)

    def _affine(self) -> bool:
        rest = np.array(self.even(self.divisions), dtype="f8")
        held = np.array(self.points, dtype="f8")
        rows = np.hstack([rest, np.ones((len(rest), 1))])
        fit, *_ = np.linalg.lstsq(rows, held, rcond=None)
        size = max(float(np.ptp(held, axis=0).max()), 1.0)
        return float(np.abs(rows @ fit - held).max()) <= self.EVEN * size

    def shares(self, at: Any) -> Any:
        """How much of its bend each of *at*, points of the rest's unit cube (a row each), takes:
        all inside the rest, and beyond it as :attr:`outside` says."""
        beyond = np.maximum(np.abs(at) - 0.5, 0.0)
        inside = beyond.max(axis=1, initial=0.0) <= self.FACE
        if self.outside == 1:
            return np.ones(len(at))
        if self.outside == 0 or self.falloff <= 0.0:
            return inside.astype("f8")
        return np.where(inside, 1.0, np.maximum(1.0 - beyond / self.falloff, 0.0).prod(axis=1))

    def share(self, at: Point) -> float:
        """:meth:`shares` of one point."""
        return float(self.shares(np.array([at], "f8"))[0])

    def bends(self, at: Any) -> Any:
        """Where each of *at*, points of the rest's unit cube (a row each), stands in the
        lattice's, its blend run on beyond the rest."""
        (a, wa), (b, wb), (c, wc) = (self._weights(at[:, i] + 0.5, n, r) for i, (n, r) in enumerate(zip(self.divisions, self.reach)))
        s, t, _u = self.divisions
        points, out = np.array(self.points, "f8"), np.zeros((len(at), 3))
        for k in range(wc.shape[1]):
            for j in range(wb.shape[1]):
                for i in range(wa.shape[1]):
                    out += (wa[:, i] * wb[:, j] * wc[:, k])[:, None] * points[a + i + s * (b + j + t * (c + k))]
        return out

    def bend(self, at: Point) -> Optional[Point]:
        """:meth:`bends` of one point; ``None`` where it takes none of its bend (:meth:`share`)."""
        return tuple(self.bends(np.array([at], "f8"))[0].tolist()) if self.share(at) else None

    def _weights(self, t: Any, n: int, reach: int) -> Tuple[Any, Any]:
        """``(the first of an axis's *n* points that bends it, how much that and each next one
        do)`` at each of *t* of its length: Bernstein's over the *reach* points about the cell
        it falls in (all of them, in global mode), the cell's own point and the next
        ``(reach - 1) // 2`` below it first."""
        k = self._window(n, reach)
        if k == 1:
            return np.zeros(len(t), "i8"), np.ones((len(t), 1))
        x = t * (n - 1)
        cell = np.clip(np.floor(x), 0, n - 2).astype("i8")
        first = np.clip(cell - (k - 1) // 2, 0, n - k)
        u, d = (x - first) / (k - 1), k - 1
        return first, np.stack([math.comb(d, i) * u**i * (1.0 - u) ** (d - i) for i in range(k)], 1)

    def deformed(self, points: Any, held: Matrix, rest: Matrix) -> Any:
        """Where *points* (a row each, in the world) stand, bent: *rest* is the world of the
        rest's transform, *held* the lattice's."""
        points, lattice, base = np.asarray(points, "f8"), np.reshape(held, (4, 4)), np.linalg.inv(np.reshape(rest, (4, 4)))
        at = points @ base[:3, :3] + base[3, :3]
        part = self.envelope * self.shares(at)
        return points + part[:, None] * (self.bends(at) @ lattice[:3, :3] + lattice[3, :3] - points)

    def deform(self, point: Point, held: Matrix, rest: Matrix) -> Point:
        """:meth:`deformed` of one point."""
        return tuple(self.deformed([point], held, rest)[0].tolist())

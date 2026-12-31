# !/usr/bin/python
# coding=utf-8
"""A NURBS surface of a scene (:class:`MaNurbsSurface`): its points, how its two ways run over
them, where a place of it is, and what bends it."""

from __future__ import annotations

import copy
import itertools
import re
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaMesh
from pythontk.math_utils._math_utils import MathUtils

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval
    from pythontk.file_utils.ma_file.ma_text import MaNode


class MaNurbsSurface:
    """A NURBS surface as a file states it.

    Parameters:
        degrees: Its degree along U and along V.
        forms: 0 open, 1 closed, 2 periodic, along each.
        knots: Its knots along each as Maya counts them, one fewer at each end than the
            textbooks.
        points: Its points, a row of them along V for each along U, each where it stands (a
            weight is no part of it). A periodic way's first points are there again at its end.
        weights: How hard each point pulls; ``None`` where all pull alike.
        trimmed: Whether the file cuts parts of it away, which are here still.

    Example:
        >>> square = MaNurbsSurface((1, 1), (0, 0), ([0, 1], [0, 1]), [(0, 0, 0), (0, 0, 2), (4, 0, 0), (4, 0, 2)])
        >>> [float(v) for v in square.at(0.25, 0.5)[0]]
        [1.0, 0.0, 1.0]
    """

    OPEN, CLOSED, PERIODIC = range(3)
    #: The deformers that leave a surface as it comes, as they do a curve (measured in Maya 2025).
    IDLE = MaCurveShape.IDLE

    def __init__(
        self, degrees: Sequence[int], forms: Sequence[int], knots: Sequence[Sequence[float]], points: Any, weights: Optional[Sequence[float]] = None, trimmed: bool = False
    ):  # fmt: skip
        self.degrees, self.knots = tuple(degrees), tuple([float(knot) for knot in way] for way in knots)
        self.forms = tuple(self.OPEN if form == self.PERIODIC and not self._comes_round(*way) else form for form, *way in zip(forms, self.degrees, self.knots))
        self.points = np.asarray(points, "f8").reshape(-1, 3)
        held = None if weights is None else np.asarray(weights, "f8")
        self.weights = None if held is None or (held == held[0]).all() else held
        self.trimmed = trimmed
        self._nets: Dict[int, Any] = {}
        self._ends = tuple(np.array([*way[:1], *way, *way[-1:]]) for way in self.knots)  # as the textbooks count them

    # ------------------------------------------------------------------ how its points lie
    @staticmethod
    def _comes_round(degree: int, knots: Sequence[float]) -> bool:
        """Whether the *knots* of a way a file calls periodic go on past its end as they did from its
        start. Maya makes no others, but draws one that a file has by what it holds: open, the points
        it has there twice each one of its own (measured in Maya 2025)."""
        turn = np.array(knots[len(knots) - 2 * degree + 1 :]) - knots[: 2 * degree - 1]
        return bool(np.ptp(turn) <= MaCurveShape.NEAR * abs(turn[0]))

    @property
    def counts(self) -> Tuple[int, int]:
        """How many points it has along U and along V, those of a periodic way that are there
        twice too."""
        return tuple(len(knots) - degree + 1 for knots, degree in zip(self.knots, self.degrees))

    @property
    def goes(self) -> Optional[Any]:
        """Which of its own points each of its points goes with (``MaCurveShape.going``, along both
        ways); ``None`` where each is its own."""
        if self.PERIODIC not in self.forms:
            return None
        across, down = (MaCurveShape.going(*way) for way in zip(self.counts, self.degrees, self.forms))
        return np.where((across[:, None] < 0) | (down < 0), -1, across[:, None] * len(down) + down).ravel()

    @property
    def folds(self) -> Tuple[bool, bool]:
        """Whether each way comes round on points that may be told once: on as many spans as its
        degree or more. Of fewer some stay where they are as those they are again move."""
        return tuple(form == self.PERIODIC and count >= 2 * degree for form, count, degree in zip(self.forms, self.counts, self.degrees))

    @property
    def single(self) -> Tuple[int, int]:
        """:attr:`counts`, each point of a way that :attr:`folds` once."""
        return tuple(count - (degree if folds else 0) for count, degree, folds in zip(self.counts, self.degrees, self.folds))

    @property
    def own(self) -> Any:
        """The numbers of its points, each once (:attr:`single`), in order."""
        (across, down), (_all, full) = self.single, self.counts
        return (np.arange(across)[:, None] * full + np.arange(down)).ravel()

    @property
    def folded(self) -> Any:
        """Which of its points, each once (:attr:`own`), each of all of them is."""
        (across, down), (all_across, full) = self.single, self.counts
        return ((np.arange(all_across) % across)[:, None] * down + np.arange(full) % down).ravel()

    @property
    def faces(self) -> List[List[int]]:
        """The four points of each cell of the net its points are, turned so that its normal is
        on the side the surface's own is."""
        (across, down), (_all, full), rows = self.single, self.counts, []
        for a in range(across if self.folds[0] and across > 2 else across - 1):
            for b in range(down if self.folds[1] and down > 2 else down - 1):
                (a2, b2) = (a + 1) % across, (b + 1) % down
                rows.append([a * full + b, a2 * full + b, a2 * full + b2, a * full + b2])
        return rows

    def named(self, word: str) -> List[int]:
        """The numbers of the points the component *word* names (``"cv[0:2][3]"``, ``"cv[*]"``);
        none by any other word."""
        hit = re.match(r"cv((?:\[[\d:*]+\]){1,2})$", word)
        if hit is None:
            return []
        rows = []
        for said, count in zip([*re.findall(r"\[([\d:*]+)\]", hit[1]), "*"], self.counts):
            first, _colon, last = said.partition(":")
            rows.append(range(count) if first == "*" else range(int(first), min(int(last or first) + 1, count)))
        return [a * self.counts[1] + b for a in rows[0] for b in rows[1]]

    def spans(self, points: Sequence[int]) -> List[str]:
        """The points numbered *points* as the components that name them (:meth:`named`), a run
        of them along V as one."""
        out: List[List[int]] = []
        for at in sorted(points):
            a, b = divmod(int(at), self.counts[1])
            if out and out[-1][0] == a and out[-1][2] == b - 1:
                out[-1][2] = b
            else:
                out.append([a, b, b])
        return [f"cv[{a}][{first if first == last else f'{first}:{last}'}]" for a, first, last in out]

    # ------------------------------------------------------------------ the one a scene has
    @classmethod
    def of(cls, values: MaEval, shape: MaNode) -> Optional["MaNurbsSurface"]:
        """The ``nurbsSurface`` *shape* as it stands now, in its own space; ``None`` where only
        Maya works that out."""
        from pythontk.file_utils.ma_file.ma_deforms import MaDeforms

        def made() -> Optional["MaNurbsSurface"]:
            held, points = cls.worn(values, shape), MaDeforms.points(values, shape)
            return None if points is None else held.surface.bent(points)

        return values.shaped(shape, "nurbs", made)

    @classmethod
    def read_by(cls, values: MaEval, node: MaNode, plug: str = "inputSurface") -> Optional["MaNurbsSurface"]:
        """The surface *node* reads at its *plug*, in the space it is handed on in."""
        source = values.source(node, plug)
        held = cls.of(values, source[0]) if source is not None and source[0].type == "nurbsSurface" else None
        return held.through(values.world(source[0])) if held is not None and source[1].startswith("worldSpace") else held

    def bent(self, points: Any) -> "MaNurbsSurface":
        """The same surface with its points where *points* are."""
        out = copy.copy(self)
        out.points = np.asarray(points, "f8").reshape(-1, 3)
        return out

    def through(self, matrix: Sequence[float]) -> "MaNurbsSurface":
        """It as *matrix* takes its points: the world's has it as it stands there."""
        rows = np.reshape(matrix, (4, 4))
        return self.bent(self.points @ rows[:3, :3] + rows[3, :3])

    @classmethod
    def worn(cls, values: MaEval, shape: MaNode) -> MaMesh:
        """The ``nurbsSurface`` *shape* as a mesh of its points: what deforms them, and where they
        come to the first of that (``first``; ``None`` where the file does not say), as
        ``MaDeforms`` reads a mesh. Its faces are the cells of the net the points are. Those of a
        periodic way that are there twice are counted twice, as Maya counts them, and are on no
        face the second time where that way :attr:`folds`."""
        held = MaMesh.worn(values, shape, "local", cls.IDLE)
        if held.surface is None and not held.behind:
            source = held.above[-1][0] if held.above else shape
            held.surface = cls.stated(values, source)
            if held.surface is None:
                held.behind.append(source.name)
                return held
            points, held.goes = held.surface.points.copy(), held.surface.goes
            held.played = held.keyed(source, len(points)) if source.type == "nurbsSurface" else []
            for at, axis, _node, _plug in held.played:
                points[at, axis] = 0.0  # what plays a point says where it stands, not how far it goes
            held.sent(values, shape, list(map(tuple, points.tolist())))
            held.faces = held.surface.faces
            found: Dict[Tuple[int, int], int] = {}
            for loop in held.faces:
                held.face_edges.append([found.setdefault((min(a, b), max(a, b)), len(found)) for a, b in zip(loop, [*loop[1:], loop[0]])])
            held.edges = [(a, b, False) for a, b in found]
        return held

    @classmethod
    def stated(cls, values: MaEval, node: MaNode) -> Optional["MaNurbsSurface"]:
        """The surface *node* holds, or makes (:attr:`MAKERS`), before anything after it moves
        it; ``None`` where the file does not say it."""
        maker = cls.MAKERS.get(node.type)
        if maker is not None:
            return getattr(cls, maker)(values, node)
        held = node.values.get("cached")
        if node.type != "nurbsSurface" or not isinstance(held, tuple) or len(held) != 2 or not held[1]:
            return None
        out = cls.read(held[1])
        out.points *= values.scales(node.units)["distance"]  # in the unit of its file
        out.trimmed = any(plug.startswith("trimFace") for plug in (*node.values, *node.sources))
        return out

    #: ``{the type of a node that makes a surface: the method that says which}``: a file holds
    #: none of what its history makes yet.
    MAKERS = {"makeNurbPlane": "_plane"}

    @classmethod
    def _plane(cls, values: MaEval, node: MaNode) -> "MaNurbsSurface":
        """What ``makeNurbPlane`` makes: a flat one about its pivot, its U and V as its axis turns
        X and Y from Z, its points as far along as makes it run evenly (measured in Maya 2025)."""
        degree, wide = int(values.number(node, "degree", 3.0)), values.number(node, "width", 1.0)
        turn = np.reshape(MaMatrix.between((0.0, 0.0, 1.0), values.three(node, "axis")), (4, 4))[:3, :3]
        ways, knots = [], []
        for plug, size in (("patchesU", wide), ("patchesV", wide * values.number(node, "lengthRatio", 1.0))):
            stops = np.linspace(0.0, 1.0, max(int(values.number(node, plug, 1.0)), 1) + 1)
            knots.append([*[0.0] * (degree - 1), *stops.tolist(), *[1.0] * (degree - 1)])
            ways.append([(sum(knots[-1][at : at + degree]) / degree - 0.5) * size for at in range(len(knots[-1]) - degree + 1)])
        flat = np.array([(a, b, 0.0) for a in ways[0] for b in ways[1]])
        return cls((degree, degree), (0, 0), knots, flat @ turn + np.array(values.three(node, "pivot")))

    # ------------------------------------------------------------------ as another app has it
    #: The highest degree another app's own surface object is of.
    PLAIN_DEGREE = 5

    @property
    def ways(self) -> Optional[Tuple[Tuple[bool, bool, bool], ...]]:
        """How it runs along U and along V, each by the three switches another app's own surface object
        has: whether it comes round, starts and ends at its end points, and stops at each Bezier
        piece. ``None`` where those do not say it whole: its knots stand unevenly, it comes round on
        fewer points than that takes (``MaCurveShape.rounds``), or it is of a higher degree
        (:attr:`PLAIN_DEGREE`)."""
        out = []
        for at, (degree, form, knots) in enumerate(zip(self.degrees, self.forms, self.knots)):
            way, held, stops = MaCurveShape(degree, form, knots, []), knots[0] == knots[degree - 1], np.diff(sorted(set(knots)))
            pieces = bool(not way.is_even and way.is_bezier and np.ptp(stops) <= MaCurveShape.NEAR * stops[0])
            if degree > self.PLAIN_DEGREE or not (way.is_even or pieces) or form == self.PERIODIC and (not way.rounds or degree > 1 and held):
                return None
            round_ = way.rounds or pieces and len(stops) > 1 and self._meets(at)
            out.append((round_, held and degree > 1 and form != self.PERIODIC, pieces))  # of degree 1 it is at its ends either way
        return tuple(out)

    @property
    def _rows(self) -> Any:
        """Its points, how hard each pulls the fourth number of it, by where each is along U and V."""
        return np.column_stack([self.points, np.ones(len(self.points)) if self.weights is None else self.weights]).reshape(*self.counts, 4)

    def _meets(self, way: int) -> bool:
        """Whether it is one that ends along U (0) or V (1) at the very points it starts with."""
        rows = self._rows.swapaxes(0, way)
        return self.forms[way] == self.CLOSED and np.allclose(rows[0], rows[-1], rtol=0.0, atol=MaCurveShape.NEAR)

    @property
    def patch(self) -> Any:
        """Its points as another app's own surface object has them (:attr:`ways`), each once: ``[along
        U][along V]``, how hard each pulls the fourth number of it."""
        rows = self._rows
        for way, (form, degree, (round_, _held, _stops)) in enumerate(zip(self.forms, self.degrees, self.ways)):
            again = degree if form == self.PERIODIC else int(round_)
            rows = rows.take(range(rows.shape[way] - again), axis=way)
        return rows

    def along(self, way: int, change: Callable[[MaCurveShape], MaCurveShape]) -> "MaNurbsSurface":
        """The surface *change* makes of it along U (0) or V (1), given that way as one curve of all
        the points beside each other: the same one told otherwise (``MaCurveShape.pieces``),
        or itself where *change* gives the very curve back."""
        weights = np.ones(len(self.points)) if self.weights is None else self.weights
        net = np.column_stack([self.points * weights[:, None], weights]).reshape(*self.counts, 4).swapaxes(0, way)
        curve = MaCurveShape(self.degrees[way], self.forms[way], self.knots[way], [tuple(row) for row in net.reshape(len(net), -1)])
        held = change(curve)
        if held is curve:
            return self
        net = np.array(held.points).reshape(-1, net.shape[1], 4).swapaxes(0, way).reshape(-1, 4)
        degrees, forms, knots = ([own[0], own[1]] for own in (self.degrees, self.forms, self.knots))
        degrees[way], forms[way], knots[way] = held.degree, held.form, held.knots
        return type(self)(degrees, forms, knots, net[:, :3] / net[:, 3:], net[:, 3], self.trimmed)

    @classmethod
    def caged(cls, values: MaEval, shape: MaNode) -> bool:
        """Whether another app has the ``nurbsSurface`` *shape* by a cage of its points, dressed as a
        mesh is: where something moves them or reads the surface they give, or that app's own
        surface object cannot say it (:attr:`ways`). Told from the file alone; either goes home as
        the same shape."""
        held = cls.worn(values, shape)
        reads = any(plug.startswith(("local", "worldSpace")) for plug, ends in shape.outs.items() if ends)
        return bool(reads or held.deforms or held.order or held.played or held.first is None) or held.surface.ways is None

    # ------------------------------------------------------------------ where a place is
    def domain(self, way: int) -> Tuple[float, float]:
        """What its parameter along U (0) or V (1) runs from and to."""
        return self.knots[way][self.degrees[way] - 1], self.knots[way][len(self.knots[way]) - self.degrees[way]]

    def parameter(self, way: int, share: float) -> float:
        """The parameter *share* (0..1) of the way along U (0) or V (1)."""
        low, high = self.domain(way)
        return low + min(max(share, 0.0), 1.0) * (high - low)

    def _basis(self, way: int, at: float, order: int = 1, ahead: bool = True) -> Tuple[int, List[Any]]:
        """``(the first of the points along *way* that say where the parameter *at* is, [how much
        of each, how that changes there, ... as often as *order* says])``; on a knot, as it goes on
        from there where *ahead*, else as it comes to it."""
        ends, degree = self._ends[way], self.degrees[way]
        span = min(max(int(np.searchsorted(ends, at, side="right" if ahead else "left")) - 1, degree), self.counts[way] - 1)
        while span > degree and ends[span + 1] <= ends[span]:  # at its end: the last span that has a length
            span -= 1

        def rows(degree: int, order: int) -> List[Any]:
            out = [np.array(MathUtils.bspline_basis(ends, span, degree, at))]
            if order and degree:
                low = span - degree
                size = np.array([1.0, *(ends[span + 1 : span + degree + 1] - ends[low + 1 : span + 1]), 1.0])
                for under in rows(degree - 1, order - 1):
                    under = np.array([0.0, *under, 0.0]) / size
                    out.append(degree * (under[:-1] - under[1:]))
            return out + [np.zeros(degree + 1)] * (order + 1 - len(out))

        return span - degree, rows(degree, order)

    def at(self, u: float, v: float) -> Tuple[Any, Any, Any]:
        """``(where it is at the parameters *u*, *v*, how that goes along U, and along V)``."""
        return self._told(u, v, 1)

    def _told(self, u: float, v: float, order: int, ahead: Sequence[bool] = (True, True)) -> Tuple[Any, ...]:
        """As :meth:`at`; of the *order* 2, how each of the two goes on too: along U twice, U and
        V, V twice. On a knot of either, *ahead* of it or before (:meth:`_basis`)."""
        (first, across), (start, down) = self._basis(0, u, order, ahead[0]), self._basis(1, v, order, ahead[1])
        rows = (first + np.arange(len(across[0])))[:, None] * self.counts[1] + start + np.arange(len(down[0]))
        points = np.concatenate([self.points[rows], np.ones((*rows.shape, 1))], axis=2)
        if self.weights is not None:
            points = points * self.weights[rows][:, :, None]
        sums = {(a, b): np.einsum("i,j,ijk->k", across[a], down[b], points) for a in range(order + 1) for b in range(order + 1 - a)}
        size = sums[0, 0][3]
        at = sums[0, 0][:3] / size
        along, beside = ((sums[way][:3] - sums[way][3] * at) / size for way in ((1, 0), (0, 1)))
        if order < 2:
            return at, along, beside
        bends = (((2, 0), (1, 0), along, (1, 0), along), ((1, 1), (1, 0), beside, (0, 1), along), ((0, 2), (0, 1), beside, (0, 1), beside))
        return at, along, beside, *((sums[way][:3] - sums[a][3] * one - sums[b][3] * other - sums[way][3] * at) / size for way, a, one, b, other in bends)

    def told(self, spot: Sequence[float], shares: bool = False) -> Dict[str, float]:
        """What ``pointOnSurfaceInfo`` says of it at the parameters *spot* (measured in Maya 2025): a
        share (*shares*) past an end is held there, a parameter goes on round a periodic way, and
        past an end that is one all is nothing."""
        ats, on = [], True
        for way, at in enumerate(spot):
            low, high = self.domain(way)
            at = self.parameter(way, at) if shares else at
            at = low + (at - low) % (high - low) if self.forms[way] == self.PERIODIC and not low <= at <= high else at
            on = on and low - 1e-9 <= at <= high + 1e-9
            ats.append(min(max(at, low), high))
        place, *ways = self.at(*ats) if on else np.zeros((3, 3))
        units = [way / (np.linalg.norm(way) or 1.0) for way in (*ways, np.cross(*ways))]
        rows = {"position": place, "normal": units[2], **dict(zip(("normalizedTangentU", "normalizedTangentV", "normalizedNormal"), units))}
        out = {f"{name}{axis}": float(v) for name, row in rows.items() for axis, v in zip("XYZ", row)}
        return {**out, **{f"tangent{way}{axis}": float(v) for way, row in zip("UV", ways) for axis, v in zip("xyz", row)}}  # as Maya spells these six

    def drawn(self, steps: int = 8) -> Tuple[Any, Any, Any]:
        """``(the parameters along U, those along V, where it is at each pair)`` of a net over
        it, each span of either way in *steps*."""
        if steps not in self._nets:
            ways = []
            for way in range(2):
                low, high = self.domain(way)
                stops = np.unique(np.clip(self.knots[way], low, high))
                ways.append(np.concatenate([*(np.linspace(a, b, steps, endpoint=False) for a, b in zip(stops, stops[1:])), [high]]))
            rows = []
            for way, stops in enumerate(ways):
                held = np.zeros((len(stops), self.counts[way]))
                for row, at in zip(held, stops):
                    first, (shares,) = self._basis(way, at, 0)
                    row[first : first + len(shares)] = shares
                rows.append(held)
            self._nets[steps] = *ways, *rows
        us, vs, across, down = self._nets[steps]
        points = np.column_stack([self.points, np.ones(len(self.points))]) * (1.0 if self.weights is None else self.weights[:, None])
        net = np.einsum("ai,bj,ijk->abk", across, down, points.reshape(*self.counts, 4))
        return us, vs, net[:, :, :3] / net[:, :, 3:]

    def nearest(self, point: Sequence[float]) -> Tuple[float, float]:
        """The parameters of the place of it nearest to *point*."""
        us, vs, net = self.drawn()
        point, apart = np.asarray(point, "f8"), ((net - np.asarray(point, "f8")) ** 2).sum(axis=2)
        best: Tuple[float, Tuple[float, float]] = (np.inf, (0.0, 0.0))
        near = np.pad(apart, 1, constant_values=np.inf)
        least = np.min([near[1 + a : near.shape[0] - 1 + a, 1 + b : near.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], axis=0)
        starts = sorted(zip(*np.nonzero(apart <= least)), key=lambda at: apart[at])[: self.STARTS]
        pieces = [self._pieces(way) for way in range(2)]
        for a, b in starts:
            spot = float(us[a]), float(vs[b])
            for ends in itertools.product(*([piece for piece in held if piece[0] <= at <= piece[1]] for held, at in zip(pieces, spot))):
                found = self._closer(*spot, point, ends)
                best = min(best, (((self.at(*found)[0] - point) ** 2).sum(), found))
        return best[1]

    def _pieces(self, way: int) -> List[Tuple[float, float]]:
        """The parts of the way along U (0) or V (1) that run smoothly, by where each starts and ends:
        it may bend sharply at a knot as many times over as it has degrees."""
        low, high = self.domain(way)
        stops, times = np.unique(self.knots[way], return_counts=True)
        inside = [float(at) for at, many in zip(stops, times) if many >= self.degrees[way] and low < at < high]
        return list(zip([low, *inside], [*inside, high]))

    @property
    def sought(self) -> bool:
        """Whether the place of it Maya takes for the nearest to another is told: on one that bends
        sharply along a line across it Maya at times misses the nearest, and what is left of one that is
        cut only Maya knows (each measured in Maya 2025)."""
        sharp = any(len(self._pieces(way)) > 1 or self.forms[way] == self.PERIODIC and self.degrees[way] == 1 for way in range(2))
        return not sharp and not self.trimmed

    #: How many places of the net are gone on from, the nearest first, to find the nearest of all.
    STARTS = 6

    def _closer(self, u: float, v: float, point: Any, ends: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
        """The parameters of the place nearest to *point* in the hollow *u*, *v* lies in, in the
        piece of each way that runs between *ends*: along the way straight down as far as it goes down
        (Gauss and Newton's), a periodic way that is smooth all round past its end, any other held at it."""
        wraps = [form == self.PERIODIC and piece == self.domain(way) and self.degrees[way] > 1 for way, (form, piece) in enumerate(zip(self.forms, ends))]

        def held(at: Any) -> Any:
            return np.array([low + (x - low) % (high - low) if wrap else min(max(x, low), high) for x, (low, high), wrap in zip(at, ends, wraps)])

        def told_at(at: Any) -> Tuple[Any, ...]:
            return self._told(*at, 2, [wrap or x < high for x, (_low, high), wrap in zip(at, ends, wraps)])

        here = np.array([u, v])
        told = told_at(here)
        for _turn in range(40):
            off, slopes = point - told[0], np.array(told[1:3])
            down = slopes @ off
            free = [wrap or not (x <= low and way < 0.0 or x >= high and way > 0.0) for x, way, (low, high), wrap in zip(here, down, ends, wraps)]
            if not any(free):
                break
            flat = slopes @ slopes.T
            bent = flat - np.array([[told[3] @ off, told[4] @ off], [told[4] @ off, told[5] @ off]])
            hollow = [held[np.ix_(free, free)] for held in (bent, flat)]
            step = np.zeros(2)
            step[free] = np.linalg.lstsq(hollow[int(np.linalg.eigvalsh(hollow[0]).min() <= 0.0)], down[free], rcond=None)[0]
            size, there = 1.0, held(here + step)
            while size > 1e-9 and ((self.at(*there)[0] - point) ** 2).sum() >= off @ off:
                size *= 0.25
                there = held(here + size * step)
            moved = np.abs(there - here).max()
            if size <= 1e-9:
                break
            here, told = there, told_at(there)
            if moved < 1e-13:
                break
        return float(here[0]), float(here[1])

    # ------------------------------------------------------------------ as a file has it
    @classmethod
    def read(cls, words: Sequence[str]) -> "MaNurbsSurface":
        """The ``nurbsSurface`` data of a file: the degree along each way, the form of each,
        rational or not, the knots of each, counted, and the points, counted, a rational one's
        weight after each."""
        degrees, forms, rational = [int(word) for word in words[:2]], [int(word) for word in words[2:4]], words[4] == "yes"
        at, knots = 5, []
        for _way in range(2):
            count = int(words[at])
            knots.append([float(word) for word in words[at + 1 : at + 1 + count]])
            at += 1 + count
        total, wide = int(words[at]), 4 if rational else 3
        rows = np.array(words[at + 1 : at + 1 + total * wide], "f8").reshape(-1, wide)
        return cls(degrees, forms, knots, rows[:, :3], rows[:, 3] if rational else None)

    def words(self) -> List[Any]:
        """What a file states it by, as :meth:`read` takes it."""
        rows = self.points if self.weights is None else np.column_stack([self.points, self.weights])
        out: List[Any] = [*self.degrees, *self.forms, self.weights is not None]
        for knots in self.knots:
            out += [len(knots), *knots]
        return [*out, len(rows), *rows.ravel().tolist()]


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

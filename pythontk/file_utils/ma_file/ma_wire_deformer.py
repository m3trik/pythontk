# !/usr/bin/python
# coding=utf-8
"""A ``.ma``'s wire deformer (``wire``): curves that take the points of a shape along (:class:`MaWireDeformer`)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape
from pythontk.file_utils.ma_file.ma_text import MaNode

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval


class Wire(NamedTuple):
    """One of the curves of a :class:`MaWireDeformer`, all of it in the world."""

    #: The curve as it is bent, and its *Base Wire*, what it is bent from.
    bent: MaCurveShape
    base: MaCurveShape
    #: How far from the base it reaches (*Dropoff Distance*), and how much farther from the wire
    #: than from the base it takes a point (*Scale*).
    reach: float
    scale: float = 1.0


class MaWireDeformer:
    """What a ``wire`` node holds, as measured in Maya 2025 to its single precision.

    Each wire moves a point of the world by where its base comes nearest that: along with the
    wire at the same parameter, turned about there as the wire is turned from its base, and set
    farther off by the scale, each by a share that falls from 1 on the base to 0 at the reach
    (``1 - (how far / reach) ** 2``). Where several reach a point it goes the mean of their ways,
    each weighed by how long that is (*Tension* its power) or, by the *Local Influence*, by its
    share, and one it does not go none; by the *Crossing Effect* their sum instead, of which what is
    painted on the node takes nothing off.

    Parameters:
        wires: Its curves.
        rotation: How much of each wire's turn a point takes.
        crossing: The *Crossing Effect*: 0 the mean of the ways, 1 their sum.
        local: The *Local Influence*: 0 weighs each by its length, 1 by its share.
        tension: The *Tension*.
        envelope: How much of its way each point goes.

    Example:
        >>> line = MaCurveShape.even(1, [(0, 0, 0), (4, 0, 0)])
        >>> up = line.through((1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1))
        >>> MaWireDeformer([Wire(up, line, reach=2.0)]).moved([(1.0, 0.0, 1.0)]).tolist()
        [[1.0, 0.75, 1.0]]
    """

    #: The square of a way that is none, and what all the weights come to that are none.
    NONE = 1e-10

    def __init__(self, wires: Sequence[Wire], rotation: float = 1.0, crossing: float = 0.0, local: float = 0.0, tension: float = 1.0, envelope: float = 1.0):
        self.wires, self.rotation, self.crossing, self.local, self.tension, self.envelope = list(wires), rotation, crossing, local, tension, envelope

    @classmethod
    def of(cls, values: MaEval, node: MaNode) -> Optional["MaWireDeformer"]:
        """The ``wire`` *node* as it stands now; ``None`` where only Maya works it out: a curve or
        a base that is not known, a *Dropoff Locator*, a *Tension* below 0; with *Freeze Geometry*
        what it bends or bends from plays, for no file holds where that was found frozen."""
        if any(plug.startswith("wireLocator") for plug in (*node.sources, *node.values)):
            return None
        if values.get(node, "freezeGeometry") and any(values.plays(values.scene.nodes[uid]) for plug, (uid, _out) in node.sources.items() if not plug.startswith(("deformedWire", "envelope", "scale"))):
            return None
        wires: List[Wire] = []
        for index in sorted({int(hit[1]) for hit in (re.match(r"deformedWire\[(\d+)\]", plug) for plug in node.sources) if hit}):
            bent, base = (cls._curve(values, node, f"{plug}[{index}]") for plug in ("deformedWire", "baseWire"))
            if bent is None or base is None or len(bent.points) != len(base.points) or bent.degree != base.degree:
                return None
            wires.append(Wire(bent, base, values.number(node, f"dropoffDistance[{index}]", 1.0), values.number(node, f"scale[{index}]", 1.0)))
        tension = values.number(node, "tension", 1.0)
        if tension < 0.0:
            return None
        return cls(wires, *(values.number(node, plug, by) for plug, by in (("rotation", 1.0), ("crossingEffect", 0.0), ("localInfluence", 0.0))), tension, values.number(node, "envelope", 1.0))

    #: What the node is set by, beside its envelope.
    SETTINGS = ("dropoffDistance", "scale", "rotation", "crossingEffect", "localInfluence", "tension")

    @classmethod
    def ends(cls, values: MaEval, node: MaNode) -> Optional[List[Tuple[MaNode, MaNode]]]:
        """``[(the shape that is a wire of *node*, the one that is its base)]``, each the one curve a
        transform draws; ``None`` where one is made some other way, or a setting plays."""
        if any(plug.startswith(cls.SETTINGS) for plug in node.sources):
            return None
        out = []
        for index in sorted({int(hit[1]) for hit in map(re.compile(r"deformedWire\[(\d+)\]").match, node.sources) if hit}):
            both = [values.source(node, f"{plug}[{index}]") for plug in ("deformedWire", "baseWire")]
            if None in both or not all(cls._alone(values, shape) and out_.startswith("worldSpace") for shape, out_ in both):
                return None
            out.append((both[0][0], both[1][0]))
        return out

    @staticmethod
    def _alone(values: MaEval, shape: MaNode) -> bool:
        """Whether *shape* is the one curve of the one transform that draws it."""
        if shape.type not in ("nurbsCurve", "bezierCurve") or len(shape.parents) != 1:
            return False
        above = values.scene.nodes[shape.parents[0]]
        beside = [node for node in values.scene.nodes.values() if above.id in node.parents and values.scene.is_a(node, "nurbsCurve")]
        return above.type == "transform" and [node for node in beside if not values.get(node, "intermediateObject")] == [shape]

    @staticmethod
    def _curve(values: MaEval, node: MaNode, plug: str) -> Optional[MaCurveShape]:
        """The curve wired into *plug*, in the world; ``None`` where it is not known."""
        fed = values.source(node, plug)
        curve = MaCurveShape.of(values, *fed) if fed is not None else None
        return None if curve is None or curve.behind else curve

    def moved(self, points: Any, found: Optional[Dict[int, Any]] = None, painted: Any = 1.0) -> Any:
        """Where *points* of the world, a row of each, go, *painted* as much of each. *found*: what the last call left of
        where each base comes nearest them, used where neither has moved, and filled."""
        points = np.asarray(points, "f8").reshape(-1, 3)
        ways, shares = [], []
        for index, wire in enumerate(self.wires):
            way, share = self._way(points, wire, *self._near(points, wire, index, {} if found is None else found))
            ways.append(way)
            shares.append(share)
        if not ways:
            return points.copy()
        way, share = np.array(ways), np.array(shares)
        long = (way**2).sum(axis=-1)
        weights = (1.0 - self.local) * long**self.tension + self.local * share**2
        weights[(share <= 0.0) | (long <= self.NONE)] = 0.0
        total = weights.sum(axis=0)
        mean = (weights / np.where(total > self.NONE, total, np.inf))[..., None]
        by = (1.0 - self.crossing) * np.broadcast_to(painted, len(points))[:, None]
        return points + self.envelope * (by * (mean * way).sum(axis=0) + self.crossing * way.sum(axis=0))

    @staticmethod
    def _near(points: Any, wire: Wire, index: int, found: Dict[int, Any]) -> Any:
        """The parameter where the base of *wire* comes nearest each of *points*."""
        base, held = np.array(wire.base.points), found.get(index)
        if held is None or not np.array_equal(held[0], base) or not np.array_equal(held[1], points):
            held = found[index] = base, points, MaWireDeformer.nearest(wire.base, points)
        return (held[2],)

    #: In how many parts Maya looks along each span of a wire for where that comes nearest, and how
    #: often it is brought nearer from there along a polyline: none measured took more to come to rest.
    PARTS, TURNS = 10, 6
    #: How near its two ends are one, for Maya to go round a base there: 1e-8 off they are not.
    MEET = 1e-9

    @classmethod
    def nearest(cls, base: MaCurveShape, points: Any) -> Any:
        """The parameter where a node finds that *base* comes nearest each of *points*, as measured in Maya 2025.

        It takes the nearest of ten places in each span, the first of those as near, and goes on from there by the
        curve's slope (Newton's search): on a curve of more than the 1st degree to the nearest place there is. A
        polyline has another slope past each corner, so it goes to where the line of the piece it is at comes nearest,
        and from the piece that is on so again, until it stays. By a corner it may never, going from one piece to the
        other and back: there, and where it comes to no nearer place, it is where it set out. An open base ends the way, and
        one nearest at its last place stays there. Where the ends of a base meet, whatever its form, it goes on past
        them, by one round a turn: what is before the start even so is where it set out, and what is past the end
        even so runs on along the line of the last piece."""
        points = np.asarray(points, "f8").reshape(-1, 3)
        if base.degree != 1:
            return base.nearest_all(points)
        knots, (corners, slopes) = np.array(base.breaks), base.rows(base.breaks[:-1])
        low, high, long = knots[0], knots[-1], (slopes**2).sum(axis=1)
        meets = float(np.abs(np.subtract(base.points[0], base.points[-1])).max()) <= cls.MEET
        stops = np.concatenate([one + (two - one) * np.arange(cls.PARTS) / cls.PARTS for one, two in zip(knots, knots[1:])] + [knots[-1:]])
        drawn, best = base.rows(stops)[0], np.zeros(len(points), int)
        if base.form:  # its last point is the first again, whatever hair the file has them apart
            drawn[-1] = drawn[0]
        for at in range(0, len(points), 4096):
            best[at : at + 4096] = ((points[at : at + 4096, None] - drawn[None]) ** 2).sum(axis=-1).argmin(axis=1)

        def off(us: Any) -> Tuple[Any, Any]:  # the way from there to each point, and the piece it is on
            piece = np.clip(np.searchsorted(knots, us, side="right") - 1, 0, len(corners) - 1)
            return points - corners[piece] - (us - knots[piece])[:, None] * slopes[piece], piece

        us = start = stops[best]
        rests = np.zeros(len(points), bool)
        for _ in range(cls.TURNS):
            way, piece = off(us)
            on = us + np.divide((way * slopes[piece]).sum(axis=1), long[piece], out=np.zeros(len(points)), where=long[piece] > 0.0)
            if meets:
                on = on + (high - low) * ((on < low) * 1.0 - (on > high))
                on = np.where(on < low, start, on)
            else:
                on = np.clip(on, low, high)
            rests |= np.abs(on - us) < 1e-9 * (high - low)
            us = np.where(rests, us, on)
        nearer = (off(us)[0] ** 2).sum(axis=1) < (off(start)[0] ** 2).sum(axis=1)
        return np.where(rests & nearer & (meets | (start < high)), us, start)

    def _way(self, points: Any, wire: Wire, near: Any) -> Any:
        """``(how far *wire* moves each of *points*, how much of it reaches each)``."""
        stands, runs = wire.base.rows(near)
        goes, turned = wire.bent.rows(near)
        off = points - stands
        share = np.maximum(1.0 - (off**2).sum(axis=1) / max(wire.reach, 1e-12) ** 2, 0.0)[:, None]
        out = off * (1.0 + (wire.scale - 1.0) * share)
        axis = np.cross(runs, turned)
        size = np.sqrt((axis**2).sum(axis=1, keepdims=True))
        angle = np.arctan2(size, (runs * turned).sum(axis=1, keepdims=True)) * share * self.rotation
        axis = axis / np.where(size > 0.0, size, 1.0)
        out = out * np.cos(angle) + np.cross(axis, out) * np.sin(angle) + axis * (axis * out).sum(axis=1, keepdims=True) * (1.0 - np.cos(angle))
        return np.where(share > 0.0, stands + out + (goes - stands) * share - points, 0.0), share[:, 0]

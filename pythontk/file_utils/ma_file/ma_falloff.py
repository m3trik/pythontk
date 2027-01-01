# !/usr/bin/python
# coding=utf-8
"""How much of a point a ``.ma``'s soft modification takes, by how far that is (:class:`MaFalloff`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_ramp import MaStops
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.math_utils.triangle_tree import TriangleTree

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval


class MaFalloff(NamedTuple):
    """The part of a ``softMod`` that is no cluster's (``MaCluster``), as measured in Maya 2025 to its
    single precision: a point of the world is taken by what its *Falloff Curve* is at how far that
    stands from the *Falloff Center*, of the *Falloff Radius*, and not at all from there on.

    Example:
        >>> held = MaFalloff((0.0, 0.0, 0.0), 2.0, MaStops([(0.0, 1.0, MaStops.LINEAR), (1.0, 0.0, MaStops.LINEAR)]))
        >>> held.shares([(1.0, 0.0, 0.0), (0.0, 3.0, 0.0)]).tolist()
        [0.5, 0.0]
    """

    #: A place of the world, whatever the handle hangs under or is bound to.
    center: Tuple[float, float, float]
    radius: float
    stops: MaStops
    #: Whether each axis counts (*Falloff In*): along one of the world that does not, a point is no
    #: farther, and along the same of its geometry's own it does not move.
    along: Tuple[bool, bool, bool] = (True, True, True)
    #: *Falloff Around Selection*: each point is as far as from the nearest it is given.
    around: bool = False
    #: *Falloff Masking*: whether it takes only what it is given.
    masked: bool = True

    #: The least *Falloff Radius* that reaches the point at its center.
    LEAST = 1e-5

    #: *Falloff Mode*: by the straight way, or along the surface.
    VOLUME, SURFACE = range(2)

    @classmethod
    def of(cls, values: MaEval, node: MaNode) -> Optional["MaFalloff"]:
        """That of the ``softMod`` *node* now; ``None`` along the *Surface*, whose lengths Maya
        finds by a way of its own."""
        if values.number(node, "falloffMode") != cls.VOLUME:
            return None
        center = tuple(float(v) for v in values.three(node, "falloffCenter"))
        along = tuple(bool(values.number(node, f"falloffIn{axis}", 1.0)) for axis in values.AXES)
        stops = [(float(np.float32(place)), *how) for place, *how in MaStops.of(values, node, "falloffCurve").stops]
        return cls(center, values.number(node, "falloffRadius", 5.0), MaStops(stops), along, bool(values.number(node, "falloffAroundSelection")), cls.masks(values, node))

    #: What of the node only stands still where another app has it (:meth:`unplain`).
    HELD = ("falloffCurve", "falloffIn", "falloffAroundSelection", "falloffMasking")

    @classmethod
    def unplain(cls, values: MaEval, node: MaNode) -> str:
        """What keeps another app from having the ``softMod`` *node* take a point as it does here,
        as a person knows it; empty where nothing does."""
        if values.source(node, "falloffMode") is not None or values.number(node, "falloffMode") != cls.VOLUME:
            return "Falloff Mode: Surface"
        plays = [plug for plug in node.sources if plug.startswith(cls.HELD)] + ["falloffCenter"] * (cls.about(values, node) is None)
        if plays:
            return f"{plays[0].split('[')[0]} plays"
        stops = cls.of(values, node).stops.stops
        if not stops:
            return "falloffCurve with no key"
        return "" if all(0.0 <= value <= 1.0 for _place, value, _how in stops) else "falloffCurve past 0 or 1"

    @classmethod
    def about(cls, values: MaEval, node: MaNode) -> Optional[Tuple[Optional[MaNode], Tuple[float, float, float]]]:
        """``(the transform the center of the ``softMod`` *node* goes with, that place in its own
        space)``, where the place of a locator, of a matrix, of a point through one or of a transform
        at the top is wired in; no transform and a place of the world where nothing is. ``None`` of
        one that plays otherwise."""
        fed = [values.source(node, f"falloffCenter{axis}") for axis in values.AXES]
        if not any(fed):
            return None, values.three(node, "falloffCenter")
        if None in fed or len({by.id for by, _plug in fed}) > 1:
            return None
        by, reads = fed[0][0], [plug.rsplit(".", 1)[-1] for _by, plug in fed]
        if values.scene.is_a(by, "transform"):
            tells = reads == [f"translate{axis}" for axis in values.AXES] and cls._tells_its_place(values, by)
            return (by, (0.0, 0.0, 0.0)) if tells else None
        point, through = next((how for what, *how in cls.PLACES.get(by.type, ()) if reads == [f"{what}{axis}" for axis in values.AXES]), (None, None))
        if point is None or point and any(plug.startswith(point) for plug in by.sources):
            return None
        if by.type == "vectorProduct" and values.number(by, "operation") != 4 or by.type == "pointMatrixMult" and values.number(by, "vectorMultiply"):
            return None
        end = (values.scene.nodes[by.parents[0]], "worldMatrix") if through is None else values.source(by, through)
        stands = end is not None and end[1].startswith("worldMatrix")
        return (end[0], tuple(values.three(by, point)) if point else (0.0, 0.0, 0.0)) if stands else None

    #: ``{the type of what tells a place of the world: ((its output, the point it is told of, the matrix
    #: that takes that there), ...)}``: a locator's own is its transform's.
    PLACES = {
        "locator": (("worldPosition", "localPosition", None),),
        "decomposeMatrix": (("outputTranslate", "", "inputMatrix"),),
        "pointMatrixMult": (("output", "inPoint", "inMatrix"),),
        "vectorProduct": (("output", "input1", "matrix"),),
    }

    #: What stands the origin of a transform at the top elsewhere than its translate says.
    APART = ("rotatePivot", "scalePivot", "offsetParentMatrix")

    @classmethod
    def _tells_its_place(cls, values: MaEval, node: MaNode) -> bool:
        """Whether the translate of the transform *node* is where its origin is in the world."""
        if node.parents or any(plug.startswith(cls.APART) for plug in node.sources):
            return False
        moved = any(any(values.three(node, f"{pivot}{more}")) for pivot in cls.APART[:2] for more in ("", "Translate"))
        return not moved and np.allclose(values.matrix(node, cls.APART[2]), MaMatrix.IDENTITY, rtol=0.0, atol=1e-9)

    @staticmethod
    def masks(values: MaEval, node: MaNode) -> bool:
        """Whether the ``softMod`` *node* takes only what it is given (*Falloff Masking*)."""
        return bool(values.number(node, "falloffMasking", 1.0))

    def say(self, ma: MaText, node: MaNode, about: Optional[MaNode] = None) -> None:
        """Have the ``softMod`` *node* of *ma* fall off so, its center told in the space of the
        transform *about* where it goes with one; its radius is a number of it like its envelope."""
        ma.say(node, self.stops.said("fc"))
        if about is not None:
            through = ma.make("pointMatrixMult", f"{node.name}_center#")
            ma.put(through, "ip", *map(float, self.center), kind="double3")
            ma.wire(about, "wm", through, "im")
            ma.wire(through, "o", node, "falloffCenter")
        elif any(self.center):
            ma.put(node, "falloffCenter", *map(float, self.center), kind="double3")
        for axis, counts in zip("xyz", self.along):
            if not counts:
                ma.put(node, f"fi{axis}", False)
        for plug, said, unset in (("fas", self.around, False), ("fm", self.masked, True)):
            if said != unset:
                ma.put(node, plug, said)

    def shares(self, points: Any, given: Any = None) -> Any:
        """How much it takes of each of *points* of the world, a row of each. *given*: which of
        them it is given, all where that is not said."""
        points = np.asarray(points, "f8").reshape(-1, 3) * self.along
        radius = self.radius if self.around else abs(self.radius) * (abs(self.radius) >= self.LEAST)
        if not radius > 0.0:
            return np.zeros(len(points))
        if self.around:
            far = self._from(points, np.ones(len(points), bool) if given is None else np.asarray(given, bool))
        else:
            far = np.sqrt(((points - np.multiply(self.center, self.along)) ** 2).sum(axis=1))
        far = (far / radius).astype("f4").astype("f8")  # as Maya counts it, to a stop's very place (:meth:`of`)
        apart, which = np.unique(far, return_inverse=True)
        return np.array([self.stops.at(place) if place < 1.0 else 0.0 for place in apart.tolist()], "f8")[which.ravel()]

    @staticmethod
    def _from(points: Any, given: Any) -> Any:
        """How far each of *points* is from the nearest of those *given*, a flag of each."""
        far = np.zeros(len(points))
        if not given.all():
            near = points[given]
            far[~given] = TriangleTree(near, np.repeat(np.arange(len(near)), 3)).nearest(points[~given]).distances
        return far


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

# !/usr/bin/python
# coding=utf-8
"""What a ``geometryConstraint`` lays a node on (:class:`MaSurface`): a mesh's faces, a curve or a
NURBS surface, asked for its point nearest another."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_nurbs_surface import MaNurbsSurface
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaMesh
from pythontk.file_utils.ma_file.ma_text import MaNode
from pythontk.geo_utils.polyline import Polyline
from pythontk.math_utils._math_utils import MathUtils

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval


class MaSurface:
    """A shape as it stands at one frame, in its own space.

    Example:
        >>> square = [(0, 0, 0), (2, 0, 0), (2, 0, 2), (0, 0, 2)]
        >>> MaSurface(square, MaSurface.triangles(square, [[0, 1, 2, 3]])).nearest((1, 5, 0.5))
        [1.0, 0.0, 0.5]
    """

    #: How much shorter its first diagonal is than its second, as a share of the squares of
    #: the two, before Maya parts a face of four corners along it (measured in Maya 2025).
    SHORTER = 1e-3
    #: How far apart, of its size, the diagonals of a face of four corners pass that is flat.
    FLAT = 1e-5
    #: The attribute that says between which corners a mesh has its faces of four parted, and
    #: its words by their numbers: the second and the last, the first and the third, or, as
    #: Maya makes a mesh, whichever two are the nearer (:meth:`across`).
    SPLIT, SPLITS = "quadSplit", ("Left", "Right", "Best Shape")
    #: How Maya cuts the corners off a face of more than four (:meth:`cut`; measured in Maya
    #: 2025): how many steps of a cosine it tells one corner's angle from another's by, for it
    #: holds one in 16 bits and looks at the first six; the step from which a corner is a blunt
    #: one at first, 120 degrees; the share of the face a cut leaves that is too little, a
    #: quarter but for rounding; and how near the sides of a triangle, as a share of the
    #: product of two, what lies on one is.
    STEPS, BLUNT, LEFT, ON = 65535 / 2048, 48, 0.25 - 1e-6, 1e-6

    def __init__(self, points: Sequence[Sequence[float]], triangles: Sequence[Sequence[int]] = (), curve: Optional[MaCurveShape] = None, net: Optional[MaNurbsSurface] = None):
        self.points, self.rows, self.curve, self.net = points, triangles, curve, net

    @classmethod
    def of(cls, values: MaEval, shape: MaNode) -> Optional["MaSurface"]:
        """*shape* as it stands now; ``None`` where only Maya works that out: a mesh or a NURBS
        surface behind a modeling step or a deformer whose law is not said here
        (``MaDeforms``), a mesh with no face, a surface only Maya looks for a place on
        (``MaNurbsSurface.sought``)."""
        if values.scene.is_a(shape, "nurbsCurve"):
            curve = MaCurveShape.of(values, shape)
            return None if curve is None else cls(curve.points, curve=curve)
        if shape.type == "nurbsSurface":
            net = MaNurbsSurface.of(values, shape)
            return None if net is None or not net.sought else cls(net.points, net=net)
        mesh, still = cls._stated(values, shape)
        return still if mesh is None or not mesh.order else values.shaped(shape, "surface", lambda: cls._bent(values, shape, mesh))

    @classmethod
    def _bent(cls, values: MaEval, shape: MaNode, mesh: MaMesh) -> Optional["MaSurface"]:
        """*mesh*, the one *shape* is, where all that deforms it has it now."""
        points = MaDeforms.points(values, shape, mesh)
        return None if points is None else cls(points, cls.triangles(points, mesh.faces, cls.split(values, shape)))

    @classmethod
    def mesh(cls, values: MaEval, shape: MaNode) -> Optional[MaMesh]:
        """The mesh *shape* is before anything deforms it; ``None`` where the file does not say
        it, and for a curve."""
        return cls._stated(values, shape)[0]

    @classmethod
    def _stated(cls, values: MaEval, shape: MaNode) -> Tuple[Optional[MaMesh], Optional["MaSurface"]]:
        return values.still.get((shape.id, "surface")) or values.shaped(shape, "stated", lambda: cls._read(values, shape))

    @classmethod
    def is_played(cls, values: MaEval, shape: MaNode) -> bool:
        """Whether frames change the mesh *shape*, how it is made or what deforms it."""
        mesh = cls.mesh(values, shape)
        return mesh is not None and bool(mesh.order or (shape.id, "surface") not in values.still)

    @classmethod
    def _read(cls, values: MaEval, shape: MaNode) -> Tuple[Optional[MaMesh], Optional["MaSurface"]]:
        """``(the mesh *shape* is, that as a surface before anything deforms it)``, kept where no
        frame changes how it is made; two ``None`` where the file does not say it."""
        mesh = MaMesh.of(values, shape) if shape.type == "mesh" else None
        if mesh is None or mesh.behind or mesh.holed or not mesh.faces or mesh.first is None:
            return None, None
        points = [point[:3] for point in mesh.points]
        held = mesh, cls(points, cls.triangles(points, mesh.faces, cls.split(values, shape)))
        if not any(values.plays(step) for step, _into, _plug in mesh.above if step not in mesh.deforms):
            values.still[shape.id, "surface"] = held
        return held

    @classmethod
    def split(cls, values: MaEval, shape: MaNode) -> int:
        """How what reads the mesh *shape* finds its faces of four corners parted: as it says
        (:attr:`SPLIT`) where Maya works it out anew, its points moved or something feeding
        it; else by whichever two are the nearer (measured in Maya 2025: a mesh that is only
        read from the file is given out as such)."""
        said = int(values.number(shape, cls.SPLIT, 2.0))
        if said == 2 or values.source(shape, "inMesh") is not None or any(map(any, values.run(shape, "pnts", 3).values())):
            return said
        return 2

    @classmethod
    def across(cls, points: Any, quads: Any, split: int = 2) -> Any:
        """Whether Maya parts each of *quads*, a row of points each, from its first corner to
        its third, by its mesh's *split* (:attr:`SPLIT`): 2 has it so where that diagonal is
        the shorter (:attr:`SHORTER`)."""
        if split != 2:
            return np.full(len(quads), split == 1)
        a, b, c, d = np.asarray(points, "f8")[np.asarray(quads, "i8").T]
        return ((a - c) ** 2).sum(axis=1) < ((b - d) ** 2).sum(axis=1) * (1.0 - cls.SHORTER)

    @classmethod
    def bent(cls, points: Any, quads: Any) -> Any:
        """Whether each of *quads* is one surface parted one way and another parted the other."""
        a, b, c, d = np.asarray(points, "f8")[np.asarray(quads, "i8").T]
        normal = np.cross(c - a, d - b)
        return np.abs(((b - a) * normal).sum(axis=1)) > cls.FLAT * np.linalg.norm(normal, axis=1) ** 1.5

    @classmethod
    def cut(cls, points: Sequence[Sequence[float]]) -> Optional[List[Tuple[int, int, int]]]:
        """The triangles Maya has a face of more than four corners at *points* in, each by its
        corners; ``None`` for one that crosses itself, has a side of no length or no area.

        Seen along its normal, the sharpest corner is cut off first, the first of those as sharp
        (:attr:`STEPS`), a blunt one or one whose cut leaves too little (:attr:`LEFT`) only once
        no other is left. A corner that turns inward is not cut, nor one whose triangle holds
        another, on a side of it too (:attr:`ON`), that is not where one of its own three is.
        What was told of a corner stands until one beside it is cut off. As only blunt ones are
        left, all are told anew by their angles alone, once, and from there on one is blunt
        that is told to be blunter than the sharpest of those."""
        flat = cls._seen(np.asarray(points, "f8"))
        if cls._is_tangled(flat):
            return None
        ring, rows, blunt, anew = list(range(len(flat))), [], cls.BLUNT, False
        told = {corner: cls._ear(flat, ring, at, blunt) for at, corner in enumerate(ring)}
        while len(ring) > 3:
            if not anew and min(told[corner] for corner in ring)[0]:
                anew, told = True, {corner: cls._ear(flat, ring, at, math.inf, 0.0) for at, corner in enumerate(ring)}
                blunt = min(told.values())[1] + 1
            at = min(range(len(ring)), key=lambda i: told[ring[i]])
            if told[ring[at]][0] == 2:
                return None
            rows.append((ring[at], ring[(at + 1) % len(ring)], ring[at - 1]))
            del ring[at]
            for beside in (at - 1, at % len(ring)):
                told[ring[beside]] = cls._ear(flat, ring, beside, blunt)
        return [*rows, tuple(ring)]

    @classmethod
    def _is_tangled(cls, flat: Any) -> bool:
        """Whether two sides of a face seen *flat* cross each other, which they do not where
        they only touch, or one of them has no length."""
        ends = np.roll(flat, -1, axis=0)
        sides, off = ends - flat, flat[None] - flat[:, None]
        long = (sides * sides).sum(axis=1)
        one = sides[:, None, 0] * off[..., 1] - sides[:, None, 1] * off[..., 0]  # each corner off each side
        two, near = np.roll(one, -1, axis=1), cls.FLAT * float(long.sum())
        apart = (np.minimum(one, two) < -near) & (np.maximum(one, two) > near)
        return bool((apart & apart.T).any() or long.min() <= cls.FLAT * near)

    @staticmethod
    def _off(points: Any) -> Any:
        """The normal of the face whose corners are at *points*, as long as it is large."""
        held = points - points[0]
        return np.cross(held, np.roll(held, -1, axis=0)).sum(axis=0)

    @classmethod
    def _is_flat(cls, points: Any) -> bool:
        """Whether a face whose corners are at *points* is flat (:attr:`FLAT`)."""
        normal = cls._off(points)
        return bool(np.abs((points - points[0]) @ normal).max() <= cls.FLAT * np.linalg.norm(normal) ** 1.5)

    @classmethod
    def _seen(cls, points: Any) -> Any:
        """*points* of a face as they are seen along its normal, a row of two each."""
        normal = cls._off(points)
        across = np.cross(np.eye(3)[np.abs(normal).argmin()], normal)
        ways = np.stack([across, np.cross(normal, across)], axis=1)
        size = np.linalg.norm(ways, axis=0)
        return (points - points[0]) @ (ways / np.where(size, size, 1.0))

    @classmethod
    def _ear(cls, flat: Any, ring: List[int], at: int, blunt: float, left: float = LEFT) -> Tuple[int, int]:
        """When Maya cuts the corner *at* a place of the *ring* left of a face seen *flat*, the
        least first: ``(0 in its turn, 1 after those, 2 never, its step)``. After those comes
        one from the step *blunt* on, or that leaves less than the share *left*."""
        here, held = flat[ring[at]], flat[ring]
        (x, y), (z, w) = ahead, behind = flat[ring[(at + 1) % len(ring)]] - here, flat[ring[at - 1]] - here
        size, off, reach = x * w - y * z, held - here, math.sqrt(float(ahead @ ahead) * float(behind @ behind))
        shares = np.stack([off[:, 0] * w - off[:, 1] * z, off[:, 1] * x - off[:, 0] * y])
        none, least = cls.ON * reach, np.minimum(shares.min(axis=0), size - shares.sum(axis=0))
        other = np.min([((off - own) ** 2).sum(axis=1) for own in (0.0, ahead, behind)], axis=0) > none * cls.ON
        if size <= none or (other & (least > -none)).any():
            return 2, 0
        turned = np.roll(off, -1, axis=0)
        whole = (off[:, 0] * turned[:, 1] - off[:, 1] * turned[:, 0]).sum()
        step = math.floor(cls.STEPS * (1.0 - float(ahead @ behind) / reach))
        return int(step >= blunt or whole - size < whole * left), step

    @staticmethod
    def laid_on(values: MaEval, shape: MaNode) -> bool:
        """Whether Maya lays a node on *shape*."""
        return any(values.scene.nodes[uid].type == "geometryConstraint" for ends in shape.outs.values() for uid, _plug in ends)

    @classmethod
    def turned(cls, mesh: MaMesh, split: int) -> Optional[List[int]]:
        """The faces of *mesh* to start at their next corner (``MaMesh.turn``), so that an
        application that parts each from its first to its third has the surface Maya has by
        *split*: those Maya parts from their second to their last and that are bent, or may
        come to be. ``None`` where Maya parts each as such an application does."""
        which = [face for face, loop in enumerate(mesh.faces) if len(loop) == 4]
        points, quads = [point[:3] for point in mesh.points], np.asarray([mesh.faces[face] for face in which], "i8").reshape(-1, 4)
        apart = ~cls.across(points, quads, split) & (bool(mesh.deforms) | cls.bent(points, quads))
        return [which[i] for i in np.flatnonzero(apart)] if apart.any() or mesh.deforms and split != 1 else None

    @classmethod
    def triangles(cls, points: Sequence[Sequence[float]], faces: Sequence[Sequence[int]], split: int = 2) -> Any:
        """The triangles Maya draws *faces* by, a row of each one's points: a face of four
        corners is parted by its mesh's *split* (:meth:`across`), one of more is cut
        (:meth:`cut`), or where that says nothing, or it is flat, in any way."""
        at = np.asarray(points, "f8")
        rows = [np.asarray([face for face in faces if len(face) == 3], "i8").reshape(-1, 3)]
        quads = np.asarray([face for face in faces if len(face) == 4], "i8").reshape(-1, 4)
        if len(quads):
            across = cls.across(at, quads, split)[:, None]
            rows += [np.where(across, quads[:, [0, 1, 2]], quads[:, [0, 1, 3]]), np.where(across, quads[:, [0, 2, 3]], quads[:, [1, 2, 3]])]
        for face in (face for face in faces if len(face) > 4):
            held = at[face]
            cut = None if cls._is_flat(held) else cls.cut(held)
            rows.append(np.asarray(face, "i8")[np.asarray(cut or Polyline.triangulate(held.tolist()), "i8")])
        return np.concatenate(rows)

    def nearest(self, point: Sequence[float]) -> List[float]:
        """The point of it nearest *point*."""
        if self.curve is not None:
            return [float(v) for v in self.curve.at(self.curve.nearest(point))[:3]]
        if self.net is not None:
            return self.net.at(*self.net.nearest(point))[0].tolist()
        return MathUtils.nearest_triangles([point], self.points, self.rows, spots=True)[2][0].tolist()

    def beside(self, place: Sequence[float], space: Matrix) -> List[float]:
        """The point of it a ``geometryConstraint`` lays the *place* on, both the world's, where
        its node stands at *space*: the nearest of a curve and of a NURBS surface as the world has
        them, of a mesh as its own space has it, whatever its node sizes it by (each measured in
        Maya 2025)."""
        if self.curve is not None:
            return MaSurface((), curve=self.curve.through(space)).nearest(place)
        if self.net is not None:
            return MaSurface((), net=self.net.through(space)).nearest(place)
        return MaMatrix.point(self.nearest(MaMatrix.point(place, MaMatrix.inverse(space))), space)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

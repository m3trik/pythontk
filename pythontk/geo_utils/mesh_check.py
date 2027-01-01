# !/usr/bin/python
# coding=utf-8
"""``MeshCheck``: whether a game can take a mesh as it is.

The other checks hold a changed mesh to the one it was made from. This one needs no original: it
reads one mesh and counts what costs a game something or breaks a bake.

- **Stacked**: how much of its surface lies inside another of its closed pieces, where nobody sees
  it. Parts pushed through each other look whole and are not: the buried faces take triangles and
  lightmap space, and no level of detail or unwrap made from them is clean. A few percent is how
  bolts and brackets are seated; most of it is a pile of parts nobody joined.
- **Crossed**: how much of its surface lies on the wrong side of its own piece. A skin given a
  thickness it has no room for comes out through its own front, a hose bent too tightly runs into
  itself: one closed piece with no open edge, and a patch of it shows its back.
- **Open**: the edges with a face on one side only. A UV seam is none.
- **Crowded**: the edges more than two faces share, which most tools split or refuse.
- **Needles**: the triangles narrower than a pixel where the object fills a screen a thousand pixels
  wide, and more than twenty times as long. Long and thin alone is no fault: so is a clean pole's side.
- **Dense**: more triangles than a budget of the caller's.
- **Pieces**: more separate shells than the caller expects. A part joined into one skin is one: a
  second is a leftover, or a hollow closed up inside it.

Each is held to a limit of the caller's (:class:`MeshLimits`), and what passes one is an
:class:`~pythontk.core_utils.operation_catalog.outcome.Issue`. Plain values in and out: a host reads
its mesh into it.

What it does not say: whether the mesh has the right shape (:class:`~pythontk.geo_utils.shape_check.ShapeCheck`,
or a review by eye, :class:`~pythontk.core_utils.review.issue_review.IssueReview`), whether an open
piece runs through itself, or whether two lie exactly on each other.
"""

import math
from typing import List, NamedTuple, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.core_utils.operation_catalog.outcome import Issue
from pythontk.geo_utils.shape_check import _Surface

Edge = Tuple[int, int]


class MeshLimits(NamedTuple):
    """The most of each fault a mesh may have. ``None`` leaves a fault unread, which costs nothing;
    ``math.inf`` reads it and lets any amount pass."""

    #: How much of its surface may lie inside another piece, in percent of it.
    stacked: Optional[float] = 5.0
    #: How much of its surface may lie on the wrong side of its own piece, in percent of it.
    crossed: Optional[float] = 0
    #: Open edges. ``math.inf`` where sheets are meant (leaves, cloth, a face left off where none looks).
    open_edges: Optional[float] = 0
    #: Edges more than two faces share.
    crowded_edges: Optional[float] = 0
    #: Faces that hold a needle, in percent of the faces. Read and let pass by default: good low meshes of exact
    #: parts have them too, on flat faces, where they do not show.
    needles: Optional[float] = math.inf
    #: Triangles.
    triangles: Optional[float] = None
    #: Separate shells.
    pieces: Optional[float] = None


class MeshReport(NamedTuple):
    """What :meth:`MeshCheck.read` found. A fault whose limit is ``None`` is ``None``."""

    limits: MeshLimits
    triangles: int
    faces: int
    #: Its separate shells.
    pieces: int
    #: How much of its surface lies inside another piece, in percent, to about one.
    stacked: Optional[float]
    #: How much of it lies on the wrong side of its own closed piece, in percent, to about one.
    crossed: Optional[float]
    #: Faces found in either place: those with a spot looked at, not each one.
    hidden: Optional[List[int]]
    #: Each two vertex numbers.
    open_edges: Optional[List[Edge]]
    crowded_edges: Optional[List[Edge]]
    #: The faces that hold one.
    needles: Optional[List[int]]
    #: Faces with a corner that is no finite number: they fail any limits.
    broken: List[int]

    @property
    def ok(self) -> bool:
        """Whether nothing passes its limit."""
        return not self.issues

    @property
    def issues(self) -> List[Issue]:
        """Each fault past its limit, its code one of ``mesh.broken``, ``mesh.stacked``, ``mesh.crossed``,
        ``mesh.open``, ``mesh.crowded``, ``mesh.needles``, ``mesh.dense``, ``mesh.pieces``."""
        found = []

        def add(code: str, message: str) -> None:
            found.append(Issue(code=f"mesh.{code}", message=message))

        def count(items: list, one: str, many: str) -> str:
            return f"{len(items):,} {one if len(items) == 1 else many}"

        limits = self.limits
        if self.broken:
            add("broken", f"{count(self.broken, 'face has', 'faces have')} a corner that is no finite number.")
        if self.stacked is not None and self.stacked > limits.stacked:
            add(
                "stacked",
                f"{self.stacked:.0f}% of the surface lies inside another of its {self.pieces:,} pieces, past "
                f"{limits.stacked:g}%: join them into one skin.",
            )
        if self.crossed is not None and self.crossed > limits.crossed:
            add("crossed", f"{self.crossed:.2g}% of the surface runs through its own piece and shows its back.")
        if self.open_edges is not None and len(self.open_edges) > limits.open_edges:
            add("open", f"{count(self.open_edges, 'edge is', 'edges are')} open.")
        if self.crowded_edges is not None and len(self.crowded_edges) > limits.crowded_edges:
            add("crowded", f"{count(self.crowded_edges, 'edge is', 'edges are')} shared by more than two faces.")
        if self.needles is not None and 100 * len(self.needles) > limits.needles * self.faces:
            add("needles", f"{count(self.needles, 'face holds', 'faces hold')} a triangle too thin to show.")
        if limits.triangles is not None and self.triangles > limits.triangles:
            add("dense", f"{self.triangles:,} triangles, past {limits.triangles:,g}.")
        if limits.pieces is not None and self.pieces > limits.pieces:
            add("pieces", f"{self.pieces:,} separate pieces, past {limits.pieces:,g}.")
        return found


class _MeshCheckInternal(HelpMixin):
    """The parts of :class:`MeshCheck` no caller needs."""

    #: Spots looked at for what lies buried: the share they tell is good to about one percent.
    SPOTS = 4000
    #: A needle is narrower than this share of the object's size, and this many times as long.
    THIN, LONG = 0.001, 20.0
    #: How far off the surface a spot is looked at from, in sizes of the object: where two pieces
    #: touch, neither face is seen.
    OFF = 1e-5
    #: How far each spot is drawn in from its triangle's edges, as a share of the way to its middle: on
    #: the edge of a sharp groove, one step off a side is inside the other side.
    CLEAR = 0.02

    @classmethod
    def _spots(cls, surface: _Surface) -> Tuple[np.ndarray, np.ndarray]:
        """Spots just off the side of the surface that looks out, and the solid triangle of each: ``SPOTS`` evenly
        by area, so a large triangle half in is half counted, then one in each piece, however small it is. The
        outside of a piece whose faces look in (a room) is behind them."""
        part, areas = surface.parts(), surface.areas
        steps = (np.arange(cls.SPOTS) + 0.5) / cls.SPOTS * areas.sum()
        even = np.minimum(np.searchsorted(np.cumsum(areas), steps), len(areas) - 1)
        order = np.lexsort((-areas, part))
        rows = np.r_[even, order[np.unique(part[order], return_index=True)[1]]]
        spread = (np.arange(len(rows))[:, None] + 0.5) * (0.7548776662466927, 0.5698402909980532) % 1.0
        spread = np.where(spread.sum(axis=1, keepdims=True) > 1, 1 - spread, spread)
        spread += cls.CLEAR * (1 / 3 - spread)
        a, b, c = surface.corners[rows].transpose(1, 0, 2)
        spots = a + spread[:, :1] * (b - a) + spread[:, 1:] * (c - a)
        shells = surface.groups[1]
        outward = np.where(shells.volume[shells.of[rows]] < 0, -1.0, 1.0)[:, None]
        return spots + cls.OFF * outward * surface.normals[rows], rows

    @classmethod
    def _inside(cls, surface: _Surface, own: bool) -> Tuple[float, np.ndarray]:
        """The percent of the surface inside another piece (with *own*, on the wrong side of its own), and the
        solid triangles found there."""
        part = surface.parts()
        if not own and part.max(initial=0) == 0:
            return 0.0, np.zeros(0, dtype=np.int64)
        spots, rows = cls._spots(surface)
        inside = surface.inside(spots, part[rows], outward=not own, own=own)
        return 100.0 * float(inside[: cls.SPOTS].mean()), np.unique(rows[inside])

    @staticmethod
    def _edges(surface: _Surface) -> List[Edge]:
        """The edges more than two faces share. A triangle of no width lying on an edge is none of them."""
        rows = surface.links.welded[surface.rows[surface.solid]]
        edges = np.sort(rows[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        edges, uses = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0, return_counts=True)
        return [tuple(edge) for edge in edges[uses > 2].tolist()]

    @classmethod
    def _needles(cls, surface: _Surface) -> List[int]:
        """The faces that hold a needle, those with no width among them."""
        sides = np.linalg.norm(surface.corners - np.roll(surface.corners, -1, axis=1), axis=2)
        longest = sides.max(axis=1)
        width = 2 * surface.areas / longest
        thin = surface.solid[(width < cls.THIN) & (longest > cls.LONG * width)]
        return sorted({*surface.owner[thin].tolist(), *surface.collapsed})


class MeshCheck(_MeshCheckInternal):
    """Whether a game can take a mesh as it is (see the module docstring)."""

    @classmethod
    def read(
        cls,
        points: ArrayLike,
        faces: ArrayLike,
        of_face: Optional[ArrayLike] = None,
        limits: MeshLimits = MeshLimits(),
    ) -> MeshReport:
        """Count what costs a game something.

        Parameters:
            points: Its vertices, ``(x, y, z)`` each.
            faces: Its faces, each its vertex numbers: triangles or polygons.
            of_face: Where *faces* are triangles, the face each is of, which the report then names.
            limits: The most of each fault it may have.

        Raises:
            ValueError: The mesh has no surface.
        """
        surface = _Surface(points, faces, of_face)
        if not (surface.size > 0 and len(surface.solid)):
            raise ValueError("The mesh has no surface to check.")
        stacked = crossed = hidden = None
        if limits.stacked is not None:
            stacked, rows = cls._inside(surface, own=False)
            hidden = set(surface.owner[surface.solid[rows]].tolist())
        if limits.crossed is not None:
            crossed, rows = cls._inside(surface, own=True)
            hidden = (hidden or set()) | set(surface.owner[surface.solid[rows]].tolist())
        return MeshReport(
            limits=limits,
            triangles=len(surface.rows),
            faces=len(np.unique(surface.owner)),
            pieces=int(surface.parts().max()) + 1,
            stacked=stacked,
            crossed=crossed,
            hidden=None if hidden is None else sorted(hidden),
            open_edges=None if limits.open_edges is None else [tuple(row[1:]) for row in surface.links.border.tolist()],
            crowded_edges=None if limits.crowded_edges is None else cls._edges(surface),
            needles=None if limits.needles is None else cls._needles(surface),
            broken=surface.broken,
        )

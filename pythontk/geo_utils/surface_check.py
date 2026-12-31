# !/usr/bin/python
# coding=utf-8
"""``SurfaceCheck``: whether a mesh still carries what its original does besides its shape.

A tool that edits, reduces, cuts, joins or freezes a mesh, or sends it through a file, asks the same
question of its result, and this is the one place it is answered:

- **Normals**: how far a corner's normal leans from the one the original has there, in degrees.
- **Values**: how far any named value a corner holds is off, in its own unit: a color set, a mask, an
  ambient occlusion layer. One color more to compare is one more row of ``values``, not a change here.
- **Lines**: the edges marked some way (hard) that are marked no more, and those newly marked.
- **Materials**: the faces that wear another than the original does there, told by its name.
- **Missing**, **added** and **new**: what only one of the two carries, and faces that stand where the
  original has none.

Each is held to a limit of the caller's (:class:`~pythontk.geo_utils.surface_report.SurfaceLimits`), and
what passes one is an :class:`~pythontk.core_utils.operation_catalog.outcome.Issue`, the faces at fault
beside it. Plain values in and out: an application, or a file's reader, hands its triangles in.

Compared at each face's corner, as drawn: by face and vertex where both have the same, wherever an edit put
them and however each face is cut into triangles; else by place, and so are like parts that a join numbered
in another order (``PointCloud.traded``). A corner is then looked up a little inside its own face, so that
it stands on its own side of a hard edge or of a border between colors, where the nearest place is either.

What it does not say: whether the shape held (``ShapeCheck``), or the UVs (``UvCheck``); of faces that are
gone, only that ``report.area``, how much of the original's surface was held to it, is less. A mesh that was
both moved as a whole and renumbered cannot be matched; one only turned is held as it stands, so its
normals read as turned. Of two layers at the very same place, either may be the one a corner was of. The
soft normals of two vertices in one place, joined by an edge, are not judged: they are weighed by an angle
that is rounding. Nor is a material itself, only its name, or how an engine weighs normals of its own.

Weighed, and not used: ``polyCompare`` says yes or no for a whole mesh of one numbering, not where or how
much; ``unit_test_compare`` calls a mesh the same that got normals of its own or a color
attribute more; ``transferAttributes`` and Data Transfer carry such data, and do not check it.
"""

from typing import Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.geo_utils._surface_carried import BROKEN, MATERIALS, Key, SurfaceCarried
from pythontk.geo_utils._surface_placed import SurfacePlaced
from pythontk.geo_utils.mesh_corners import MeshCorners
from pythontk.geo_utils.pointcloud import PointCloud
from pythontk.geo_utils.surface_report import SurfaceLimits, SurfaceLines, SurfaceReport, SurfaceStray
from pythontk.math_utils.triangle_tree import TriangleTree


class SurfaceReading(NamedTuple):
    """What a mesh's surface carries, a row a triangle, each row its three corners."""

    #: Where each corner stands, ``(n, 3, 3)``.
    points: np.ndarray
    #: The vertex each corner is of, ``(n, 3)``, and the face each triangle is of, ``(n,)``: the mesh's own
    #: numbers.
    vertices: np.ndarray
    of_face: np.ndarray
    #: The normal at each corner, ``(n, 3, 3)``, of any length.
    normals: Optional[np.ndarray] = None
    #: Name to value at each corner, ``(n, 3, k)``: ``nan`` where a corner has none, which is not the same
    #: as black. A color of three numbers is one whose alpha is 1.
    values: Mapping[str, np.ndarray] = {}
    #: Name to the edges marked so, ``(m, 2)`` vertex numbers. A border counts as unmarked.
    lines: Mapping[str, np.ndarray] = {}
    #: The name of the material each triangle wears, ``(n,)``; empty for none.
    materials: Optional[Sequence[str]] = None
    #: Whether the normal at each corner is one an author set, ``(n, 3)``: locked, or a custom one. None is
    #: where ``None``.
    locked: Optional[np.ndarray] = None

    def placed(self, matrix: np.ndarray) -> "SurfaceReading":
        """The surface where *matrix* puts it: ``(4, 4)``, for column vectors. A mirroring one leaves it
        facing out, as an application draws it."""
        matrix = np.asarray(matrix, dtype=float).reshape(4, 4)
        turn = matrix[:3, :3]
        way = -1 if np.linalg.det(turn) < 0 else 1
        normals = None if self.normals is None else MeshCorners.turned(np.asarray(self.normals)[:, ::way], matrix)
        return self._replace(
            points=np.asarray(self.points, dtype=float)[:, ::way] @ turn.T + matrix[:3, 3],
            vertices=np.asarray(self.vertices)[:, ::way],
            normals=normals,
            values={name: np.asarray(value)[:, ::way] for name, value in self.values.items()},
            locked=None if self.locked is None else np.asarray(self.locked)[:, ::way],
        )

    @classmethod
    def joined(cls, readings: Iterable["SurfaceReading"]) -> "SurfaceReading":
        """Several as one, each already numbered on from the one before. Where one lacks a value another
        has, its corners have none. A reading of no triangle where there are none.

        Raises:
            ValueError: A value is not as wide in all of them.
        """
        parts = list(readings)
        if not parts:
            return cls(np.zeros((0, 3, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64))

        def together(rows: List[Optional[np.ndarray]]) -> Optional[np.ndarray]:
            wide = max((np.shape(row)[2] for row in rows if row is not None), default=0)
            if not wide:
                return None
            none = [np.full((len(part.points), 3, wide), np.nan) for part in parts]
            filled = [gap if row is None else SurfaceCarried.widened(row, wide) for row, gap in zip(rows, none)]
            return np.concatenate(filled)

        def edges(rows: ArrayLike) -> np.ndarray:
            return np.asarray(rows, dtype=np.int64).reshape(-1, 2)

        def each(name: str, none: ArrayLike) -> Optional[np.ndarray]:
            """The rows *name* of all; *none* for each triangle of one that has none, where another has."""
            rows = [getattr(part, name) for part in parts]
            if all(row is None for row in rows):
                return None
            gaps = [np.array([none] * len(part.points)) for part in parts]
            return np.concatenate([gap if row is None else np.asarray(row) for row, gap in zip(rows, gaps) if len(gap)])

        names = dict.fromkeys(name for part in parts for name in part.values)
        marks = dict.fromkeys(name for part in parts for name in part.lines)
        return cls(
            points=np.concatenate([part.points for part in parts]),
            vertices=np.concatenate([part.vertices for part in parts]),
            of_face=np.concatenate([part.of_face for part in parts]),
            normals=together([part.normals for part in parts]),
            values={name: together([part.values.get(name) for part in parts]) for name in names},
            lines={name: np.concatenate([edges(part.lines.get(name, ())) for part in parts]) for name in marks},
            materials=each("materials", ""),
            locked=each("locked", [False] * 3),
        )


class SurfaceCheck(HelpMixin):
    """What a mesh's surface carries, read once, to hold any number of changed ones to (:meth:`compare`).

    Parameters:
        reading: The original's :class:`SurfaceReading`. A value from elsewhere rides along as one more
            row of its ``values`` (``check.reading._replace(values=...)``).

    Raises:
        ValueError: It holds no surface, or its rows do not describe the same triangles.

    Example:
        report = SurfaceCheck(before).compare(after, SurfaceLimits(normals=5, faces=3))
        if not report.ok:
            print(report)
    """

    def __init__(self, reading: SurfaceReading):
        self.reading = reading
        self._original = SurfaceCarried(reading)
        if not self._original.solid.any():
            raise ValueError("The original holds no surface to compare with.")

    def compare(self, reading: SurfaceReading, limits: Optional[SurfaceLimits] = None) -> SurfaceReport:
        """Whether the surface of *reading* carries what the original's does, at the same corners or the
        same places.

        Parameters:
            reading: The changed mesh, in the original's space and unit.
            limits: The most of each fault that passes; ``SurfaceLimits()`` when ``None``.

        Raises:
            ValueError: *limits* is no ``SurfaceLimits``, or one of them is no limit; or a value is not as
                wide in both.
        """
        limits = SurfaceLimits() if limits is None else limits
        if getattr(limits, "_fields", None) != SurfaceLimits._fields:  # a reloaded module's passes
            raise ValueError(f"limits is a SurfaceLimits, not {limits!r}.")
        limits.checked()
        old, new = self._original, SurfaceCarried(reading)
        rows = self._numbered(new)
        if rows is None:
            return self._judge(new, limits, rows, np.ones(new.wide, dtype=bool))
        spots = old.at, new.at, new.vertices, 8 * max(old.near, new.near)
        ways = [PointCloud.traded(*spots, own=True)]
        if ways[0].any():  # one on its own places was turned, or numbered anew: what it carries tells which
            ways.insert(0, PointCloud.traded(*spots))
            ways = ways[: 1 + (ways[0] != ways[1]).any()]
        return min((self._judge(new, limits, rows, way) for way in ways), key=lambda report: len(report.issues))

    def _judge(
        self, new: SurfaceCarried, limits: SurfaceLimits, rows: Optional[np.ndarray], renumbered: np.ndarray
    ) -> SurfaceReport:
        """The report on *new*, by the original's corner of each of its own (*rows*, where the faces are the
        same), the vertices *renumbered* by where they stand."""
        old, others, solid = self._original, renumbered[new.vertices[:, 0]], np.flatnonzero(new.solid)
        placed = SurfacePlaced(old, new, limits, rows is not None) if others[solid].any() else None
        same = rows is not None or placed is not None and placed.same
        off = {key: np.zeros(3 * len(new.points)) for key in self._shared(new, limits, same)}
        if rows is not None:
            # A face that had no width had no normal.
            asked = np.flatnonzero(np.repeat(new.solid & ~others, 3) & old.whole[rows // 3])
            for key, far in off.items():
                far[asked] = SurfaceCarried.apart(key, old.corner(key)[rows[asked]], new.corner(key)[asked])
        alone = placed.hold(solid[others[solid]], off) if placed else solid[:0]
        matched = "" if len(alone) == len(solid) else "place" if placed else "number"
        lines = self._lines(new, limits, same, None if rows is None else renumbered) if matched else []
        broken = new.nowhere  # which of them were so before, only their numbers tell
        if rows is not None:
            broken = np.setdiff1d(broken, old.nowhere)
        elif len(broken) <= len(old.nowhere):
            broken = broken[:0]
        return self._report(new, limits, matched, same, off, lines, alone, broken)

    def _numbered(self, new: SurfaceCarried) -> Optional[np.ndarray]:
        """The original's corner for each of *new*'s; ``None`` where they have not the same faces."""
        keys, first = np.unique(self._original.corners, return_index=True)
        if self._original.wide != new.wide or not np.array_equal(keys, np.unique(new.corners)):
            return None
        return first[np.searchsorted(keys, new.corners)]

    def _shared(self, new: SurfaceCarried, limits: SurfaceLimits, same: bool) -> List[Key]:
        """What both carry, and the limits read."""

        def read(key: Key) -> bool:
            return bool(new.layers[key].any()) if key == BROKEN else SurfaceCarried.limit(limits, key, same) is not None

        return [key for key in self._original.layers if key in new.layers and read(key)]

    # ------------------------------------------------------------ marked edges
    def _lines(
        self, new: SurfaceCarried, limits: SurfaceLimits, same: bool, traded: Optional[np.ndarray]
    ) -> List[SurfaceLines]:
        """The marked edges of the two: by their vertices, or, of those that *traded* their numbers (all of
        them when ``None``), by how much of each lies along the other's. So one cut in two is still the one
        it was, and one that is a border now, or was, is neither lost nor new."""
        told = []
        for name in self._original.lines:
            if name not in new.lines or limits.of("lines", name, same) is None:
                continue
            off = []
            for mine, other in ((self._original, new), (new, self._original)):
                rows = mine.lines[name]
                far = np.ones(len(rows))
                if traded is not None:
                    far[np.isin(rows @ [mine.wide, 1], other.lines[name] @ [other.wide, 1])] = 0
                asked = np.arange(len(rows)) if traded is None else np.flatnonzero(traded[rows[:, 0]])
                if len(asked):
                    far[asked] = self._beside(mine, rows[asked], other, name, same)
                off.append(far)
            told.append(self._told(name, new, *off))
        return told

    @staticmethod
    def _beside(mine: SurfaceCarried, rows: np.ndarray, other: SurfaceCarried, name: str, same: bool) -> np.ndarray:
        """How much of each of the edges *rows* of *mine* lies along none of *other*'s marked *name*, nor
        along a border of it."""
        share, theirs = np.array([1, 3, 5])[:, None] / 6, other.at[np.concatenate([other.lines[name], other.borders])]
        if not len(theirs):
            return np.ones(len(rows))
        spots = (mine.at[rows[:, None, 0]] * (1 - share) + mine.at[rows[:, None, 1]] * share).reshape(-1, 3)
        tree = TriangleTree(theirs.reshape(-1, 3), np.arange(2 * len(theirs)).reshape(-1, 2)[:, [0, 1, 1]])
        near = 8 * other.near  # and on a mesh made anew, as near as the surfaces are there
        near = near if same else near + 2 * other.pins.pin(spots).away
        return (tree.nearest(spots, within=near).triangles < 0).reshape(-1, 3).mean(axis=1)

    def _told(self, name: str, new: SurfaceCarried, lost: np.ndarray, fresh: np.ndarray) -> SurfaceLines:
        """What is told of *name*, given how much of each edge of the two is not the other's."""
        sides = []
        for carried, off in ((self._original, lost), (new, fresh)):
            rows = carried.lines[name]
            long = np.linalg.norm(carried.at[rows[:, 1]] - carried.at[rows[:, 0]], axis=1)
            sides.append(([tuple(row) for row in rows[off > 0].tolist()], float(long @ off), float(long.sum())))
        whole = max(sides[0][2], sides[1][2], 1e-300)
        return SurfaceLines(name, sides[0][0], sides[1][0], *(100 * side[1] / whole for side in sides))

    # ------------------------------------------------------------ what is reported
    def _report(
        self,
        new: SurfaceCarried,
        limits: SurfaceLimits,
        matched: str,
        same: bool,
        off: Dict[Key, np.ndarray],
        lines: List[SurfaceLines],
        alone: np.ndarray,
        broken: np.ndarray,
    ) -> SurfaceReport:
        old, strays = self._original, []
        areas = np.bincount(new.of_face, new.areas) if len(new.of_face) else np.zeros(1)
        for key, far in off.items():
            if not len(far):  # nothing is left to be off
                continue
            worst = int(far.argmax())
            faces = np.unique(new.of_face[np.flatnonzero(far > SurfaceCarried.limit(limits, key, same)) // 3])
            if key == BROKEN:
                broken = np.union1d(broken, faces)
                continue
            stray = SurfaceStray(
                *key,
                worst=float(far[worst]),
                face=int(new.of_face[worst // 3]),
                at=tuple(new.points.reshape(-1, 3)[worst].tolist()),
                faces=faces.tolist(),
                share=100 * float(areas[faces].sum() / max(areas.sum(), 1e-300)),
                wears=self._wears(new, worst, far[worst]) if key == MATERIALS and len(faces) else (),
            )
            strays.append(stray)

        def lacks(one: SurfaceCarried, other: SurfaceCarried) -> List[str]:
            """Whether a value is there is asked apart from how far it is off (``missing``, ``added``)."""
            gone = [k for k in one.keys if k not in other.keys]
            return [k[1] or k[0] for k in gone if k[0] == "values" or limits.of(*k, same) is not None]

        return SurfaceReport(
            limits=limits,
            matched=matched,
            same=same,
            area=100 * float((new.areas.sum() - new.areas[alone].sum()) / old.areas.sum()),
            strays=strays,
            lines=lines,
            missing=lacks(old, new),
            added=lacks(new, old),
            new=np.unique(new.of_face[alone]).tolist(),
            broken=broken.tolist(),
        )

    def _wears(self, new: SurfaceCarried, corner: int, far: float) -> Tuple[str, str]:
        """The material at *corner*, and the original's there: the one whose number is as *far* from its."""
        here = new.corner(MATERIALS)[corner, 0]
        was = next(name for number, name in self._original.names.items() if abs(abs(number - here) - far) < 0.5)
        return new.names[int(here)], was


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

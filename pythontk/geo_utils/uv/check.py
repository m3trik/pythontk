# !/usr/bin/python
# coding=utf-8
"""``UvCheck``: whether a UV layout is sound, and whether it survived an edit.

A tool that makes, packs, bakes through or carries a layout asks the same few questions of it. This
is the one place they are answered, each held to a limit of the caller's (:class:`UvLimits`), any of
which may be left out:

- **Unmapped**: the faces with no UVs.
- **Collapsed**: the faces the map gives next to nothing, for the surface they cover.
- **Outside**: the faces that reach out of the 0-1 square, and how far.
- **Overlap**: the faces that lie on others, and how wide. Found on the triangles themselves, never
  on a picture of them: sharing an edge or a corner is no overlap, and one of a millionth of the map
  is. *How wide* is the area two triangles share over its length, so a long strip reads as its
  width, a square as 0.7 of its side and a triangle as about a third. A place cut into faces finer
  than the limit reads as the disc that fits in it. Neither is ever more than the place is wide.

And of a layout made from another (:meth:`UvCheck.compare`): the faces whose UVs **moved**, and
those that **lost** them, whether the faces kept their numbers or were renumbered, cut or added to.

What passes a limit is an :class:`~pythontk.core_utils.operation_catalog.outcome.Issue`, and the
faces at fault are on the report, for a tool to select. Plain values in and out: an application, or
a file's reader, hands its triangles in.

What it does not say: whether a layout is a good one (stretch, density, seams, the room between
islands); and, of a changed mesh, whether a new corner inside an old face has the right UV, since
that depends on how the face was cut into triangles, or whether a mesh that was both moved and
renumbered kept its own.
"""

from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.core_utils.operation_catalog.outcome import Issue
from pythontk.geo_utils.pointcloud import PointCloud
from pythontk.geo_utils.uv._overlap import FlatTriangles
from pythontk.geo_utils.uv._placed import FaceVerdicts, PlacedUvs


class UvLimits(NamedTuple):
    """The most of each fault a layout may have and still pass. ``None`` leaves one unread."""

    #: Faces with no UVs.
    unmapped: Optional[int] = 0
    #: Faces with next to no area on the map (:attr:`UvCheck.SHARE`).
    collapsed: Optional[int] = 0
    #: How far a corner may lie out of the 0-1 square.
    outside: Optional[float] = None
    #: How wide a place faces may lie on each other in, in UV units; 0 for none at all.
    overlap: Optional[float] = None

    @classmethod
    def lightmap(cls, map_size: int = 1024) -> "UvLimits":
        """What a layout light is baked through is held to: every face has a place of its own inside
        the square, none on another by more than a texel of a map *map_size* pixels a side."""
        return cls(outside=1e-4, overlap=1.0 / map_size)


class UvOverlap(NamedTuple):
    """The faces that lie on others."""

    faces: List[int]
    #: The widest place found, and the least the widest there is can be: a face known to be at fault
    #: is looked at no further.
    width: float
    #: The middle of that place, as a UV.
    at: Optional[Tuple[float, float]]


class _UvCheckInternal:
    """How faces are counted and named."""

    @staticmethod
    def _said(faces: Sequence[int], one: str, many: str) -> str:
        return f"{len(faces):,} {'face ' + one if len(faces) == 1 else 'faces ' + many}"


class UvReport(NamedTuple):
    """What :meth:`UvCheck.report` read. A fault whose limit is ``None`` is ``None``."""

    limits: UvLimits
    #: How many faces the layout is of, and how many of them have UVs.
    faces: int
    mapped: int
    unmapped: Optional[List[int]]
    collapsed: Optional[List[int]]
    outside: Optional[List[int]]
    #: How far the farthest corner lies out of the 0-1 square; 0 where none does.
    reach: Optional[float]
    overlap: Optional[UvOverlap]

    @property
    def ok(self) -> bool:
        """Whether nothing passes its limit."""
        return not self.issues

    @property
    def issues(self) -> List[Issue]:
        """Each fault past its limit, its code one of ``uvs.missing``, ``uvs.unmapped``,
        ``uvs.collapsed``, ``uvs.outside``, ``uvs.overlap``."""
        found, limits, said = [], self.limits, _UvCheckInternal._said

        def add(code: str, message: str, location: Optional[str] = None) -> None:
            found.append(Issue(code=f"uvs.{code}", message=message, location=location))

        if not self.mapped:
            add("missing", "There are no UVs.")
        elif self.unmapped is not None and len(self.unmapped) > limits.unmapped:
            add("unmapped", f"{said(self.unmapped, 'has', 'have')} no UVs.")
        if self.collapsed is not None and len(self.collapsed) > limits.collapsed:
            add("collapsed", f"{said(self.collapsed, 'has', 'have')} next to no area on the map.")
        if self.outside:
            add(
                "outside",
                f"{said(self.outside, 'reaches', 'reach')} outside the 0-1 square, by up to {self.reach:.3g}.",
            )
        if self.overlap is not None and self.overlap.faces:
            width, (u, v) = self.overlap.width, self.overlap.at
            add(
                "overlap",
                f"{said(self.overlap.faces, 'lies', 'lie')} on others, by at least {width:.2g} of the map "
                f"({width * 1024:,.3g} texels of 1024).",
                f"UV ({u:.4g}, {v:.4g})",
            )
        return found


class UvChange(NamedTuple):
    """What :meth:`UvCheck.compare` read. Its faces are the changed layout's."""

    #: The faces whose UVs are not the original's.
    moved: List[int]
    #: How far the farthest corner was found to have moved, in UV units.
    drift: float
    #: The faces that have no UVs, where the original's had some.
    lost: List[int]
    #: The faces with a corner nothing of the original says a UV for: they are not judged.
    new: List[int]
    #: How the two were matched: by ``"number"``, by ``"place"``, or ``""`` where neither could be.
    matched: str

    @property
    def ok(self) -> bool:
        """Whether every UV that could be judged is the original's, and any could."""
        return not self.issues

    @property
    def issues(self) -> List[Issue]:
        """Each fault, its code one of ``uvs.unmatched``, ``uvs.lost``, ``uvs.moved``."""
        if not self.matched:
            return [
                Issue(
                    code="uvs.unmatched",
                    message="No face is where one of the original's was, so whether the UVs held cannot be said.",
                )
            ]
        found, said = [], _UvCheckInternal._said
        if self.lost:
            found.append(Issue(code="uvs.lost", message=f"{said(self.lost, 'has lost its', 'have lost their')} UVs."))
        if self.moved:
            found.append(
                Issue(
                    code="uvs.moved",
                    message=f"{said(self.moved, 'has', 'have')} other UVs than the original, by up to {self.drift:.3g}.",
                )
            )
        return found


class UvCheck(_UvCheckInternal, HelpMixin):
    """A UV layout, read once, to ask whether it is sound and to hold changed ones to.

    Parameters:
        uvs: The layout's triangles, ``(n, 3, 2)``: the UV at each corner, not a number (``nan``)
            where the face has none. Cut the faces as the application draws them: a concave face cut
            as a fan lies on its neighbors where the face itself does not.
        points: Where each corner stands on the surface, ``(n, 3, 3)``, in any one space and unit.
            Without them two faces that lay one spot of the surface on one spot of the map count as
            an overlap, every face is due the same room, and :meth:`compare` goes by number alone.
        of_face: The face each triangle is of; each is a face of its own when ``None``. What is
            reported is told by face.
        vertices: The mesh's own number for the vertex at each corner, ``(n, 3)``. With them
            :meth:`compare` holds a face to itself however it was cut or turned over, wherever the
            mesh went, and tells like parts that a join lists in another order; without them, by the
            order its corners come in.

    Raises:
        ValueError: The arrays do not describe the same triangles.

    Example:
        report = UvCheck(uvs, points, of_face).report(UvLimits(outside=0, overlap=0))
        if not report.ok:
            print("\n".join(issue.message for issue in report.issues))
    """

    #: How far a corner's UV may lie from the original's and still be it: under the texel of a map
    #: 64,000 pixels a side, and far over the noise of a 32-bit float.
    TOLERANCE = 1e-5
    #: A face with less of the map than this share of what its surface is due has collapsed.
    SHARE = 1e-4
    #: How near two spots of a surface lie to be one, as a share of the surface's size.
    SPOT = 1e-4

    def __init__(
        self,
        uvs: ArrayLike,
        points: Optional[ArrayLike] = None,
        of_face: Optional[Sequence[int]] = None,
        vertices: Optional[ArrayLike] = None,
    ):
        self.uvs = np.asarray(uvs, dtype=float).reshape(-1, 3, 2)
        count = len(self.uvs)
        self.points = None if points is None else np.asarray(points, dtype=float).reshape(-1, 3, 3)
        self.of_face = np.arange(count, dtype=np.int64) if of_face is None else np.asarray(of_face, dtype=np.int64)
        if len(self.of_face) != count or (self.points is not None and len(self.points) != count):
            raise ValueError(
                f"{count} UV triangles, but {len(self.of_face)} say their face"
                + ("." if self.points is None else f" and {len(self.points)} stand on the surface.")
            )
        self.vertices = None if vertices is None else np.asarray(vertices, dtype=np.int64).reshape(-1, 3)
        if self.vertices is not None and len(self.vertices) != count:
            raise ValueError(f"{count} UV triangles, but {len(self.vertices)} number their vertices.")
        self._mapped = np.isfinite(self.uvs).all(axis=(1, 2))
        if self.points is not None and not np.isfinite(self.points).all():
            self.points = np.nan_to_num(self.points, posinf=0.0, neginf=0.0)
        self._flat = self._placed = None

    @property
    def faces(self) -> int:
        """How many faces the layout is of."""
        return int(self.of_face.max()) + 1 if len(self.of_face) else 0

    # ---------------------------------------------------------------- the layout by itself
    def report(self, limits: Optional[UvLimits] = None) -> UvReport:
        """Hold the layout to *limits*.

        Parameters:
            limits: The most of each fault it may have; ``UvLimits()`` when ``None``, which asks
                only that every face has a place on the map.

        Raises:
            ValueError: *limits* is no ``UvLimits``, or a limit is not a number of 0 or more.
        """
        limits = UvLimits() if limits is None else limits
        if getattr(limits, "_fields", None) != UvLimits._fields:  # a reloaded module's passes
            raise ValueError(f"limits is a UvLimits, not {limits!r}.")
        for name, limit in limits._asdict().items():
            if limit is not None and not limit >= 0:
                raise ValueError(f"The most a layout may have of {name!r} is 0 or more, or None, not {limit!r}.")
        outside = reach = None
        if limits.outside is not None:
            past = np.maximum(-self._laid, self._laid - 1).max(axis=(1, 2), initial=0.0)
            outside, reach = self._named(past > limits.outside), float(past.max(initial=0.0))
        return UvReport(
            limits=limits,
            faces=self.faces,
            mapped=len(np.unique(self.of_face[self._mapped])),
            unmapped=None if limits.unmapped is None else self._named(~self._mapped),
            collapsed=None if limits.collapsed is None else self._collapsed(),
            outside=outside,
            reach=reach,
            overlap=None if limits.overlap is None else self.overlap(limits.overlap),
        )

    def overlap(self, limit: float = 0.0, groups: Optional[Sequence[int]] = None) -> UvOverlap:
        """The faces that lie on others in a place wider than *limit*, and the widest place.

        Two faces that lay one spot of the surface on one spot of the map, facing the same way, do
        not count: what is painted or baked there is the same for both. A front and a back do.

        Parameters:
            limit: In UV units: ``1 / 2048`` for a texel of a 2048 map. 0 finds every place wider
                than a millionth.
            groups: A number a triangle, where only faces of different numbers are held against
                each other: the islands of a page, whose own folds are none of its packer's doing.
        """
        flat, points, apart = self._triangles, self.points, None
        if groups is not None:
            groups = np.asarray(groups).reshape(-1)
            if len(groups) != len(self.uvs):
                raise ValueError(f"{len(self.uvs)} UV triangles, but {len(groups)} say their group.")
        if points is not None and len(points):
            near = self.SPOT * float(np.linalg.norm(np.ptp(points.reshape(-1, 3), axis=0)))

            def apart(i, j):
                return ~flat.one_spot(points, near, i, j)

        found = flat.overlap(limit, apart, groups)
        return UvOverlap(np.unique(self.of_face[found.rows]).tolist(), found.width, found.at)

    @property
    def _laid(self) -> np.ndarray:
        """The triangles, those with no UVs on one point of the square: they lie on nothing."""
        return np.where(self._mapped[:, None, None], self.uvs, 0.0)

    @property
    def _triangles(self) -> FlatTriangles:
        if self._flat is None:
            self._flat = FlatTriangles(self._laid)
        return self._flat

    def _named(self, rows: np.ndarray) -> List[int]:
        return np.unique(self.of_face[rows]).tolist()

    def _collapsed(self) -> List[int]:
        """The faces under :attr:`SHARE` of their due. One whose surface has no area is due none: no more
        than the rounding of its corners, held in 32 bits, would give three in a line."""
        rows, flat = np.flatnonzero(self._mapped), self._triangles
        if self.points is None:
            due = np.ones(len(self.uvs))
        else:
            p = self.points
            area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
            long = np.linalg.norm(np.roll(p, -1, axis=1) - p, axis=2).max(axis=1)
            due = np.where(area > long * 4 * 2.0**-23 * np.abs(p).max(axis=(1, 2)), area, 0.0)
            due = due if due.any() else area  # so far out that nothing is certain: nothing is let off
        have, due = (np.bincount(self.of_face[rows], part[rows]) for part in (np.abs(flat.signed), due))
        return np.flatnonzero((due > 0) & (have * due.sum() <= self.SHARE * due * have.sum())).tolist()

    # ---------------------------------------------------------------- held to another
    def compare(self, changed: "UvCheck", tolerance: Optional[float] = None) -> UvChange:
        """Whether *changed*, a layout made from this one, still has its UVs.

        Asked by number first: the same vertices of the same faces, or the same faces in the same
        order. Where these differ, or say that some moved, a face that stands where it did is still
        held to its number; the others are asked by place: each edge must have the UVs of the edge it
        lies along, of the face on its own side. Of the two readings of those others, the one that
        leaves fewer to explain is reported. The numbers of like parts that traded places (joined in
        another order) say nothing, whatever they read: those go by place alone.

        Parameters:
            changed: The other layout, its points in this one's space.
            tolerance: The farthest a UV may move and still be the same; :attr:`TOLERANCE` when
                ``None``.
        """
        tolerance = self.TOLERANCE if tolerance is None else tolerance
        told, rest, traded = self._by_number(changed, tolerance)
        if told is not None and not (told.moved | told.lost).any():
            rest = traded
        placed = self._by_place(changed, rest, tolerance)
        if told is None or placed is None:
            return self._change(placed if told is None else told, "place" if told is None else "number")
        others = rest & ~traded
        if placed.faults(others) >= told.faults(others):
            rest = traded
        return self._change(told.but(rest, placed), "place" if rest.any() else "number")

    @classmethod
    def between(
        cls, original: Any, changed: Any, read: Callable[[Any], Optional["UvCheck"]], tolerance: Optional[float] = None
    ) -> UvChange:
        """:meth:`compare`, for an application: each side a ``UvCheck`` taken before, or what *read*
        makes one of.

        Raises:
            ValueError: *read* finds no UVs in one of them.
        """
        one, two = (given if isinstance(given, UvCheck) else read(given) for given in (original, changed))
        for role, check in (("original", one), ("changed", two)):
            if check is None:
                raise ValueError(f"The {role} mesh has no such UVs to read.")
        return one.compare(two, tolerance)

    @staticmethod
    def _change(told: Optional[FaceVerdicts], matched: str) -> UvChange:
        if told is None:
            return UvChange([], 0.0, [], [], "")
        moved, lost, new = (np.flatnonzero(part).tolist() for part in (told.moved, told.lost, told.new))
        return UvChange(moved, float(told.drift.max(initial=0.0)), lost, new, matched)

    def _by_number(
        self, changed: "UvCheck", tolerance: float
    ) -> Tuple[Optional[FaceVerdicts], np.ndarray, np.ndarray]:
        """What the numbers say of each face, ``None`` where they say nothing; which faces do not stand
        where their number did, looking the same way; and which of these have another's number."""
        corners, faces = self._paired(changed), changed.faces
        if corners is None:
            return None, np.ones(faces, dtype=bool), np.zeros(faces, dtype=bool)
        (one, before), (two, after) = (
            (check._laid.reshape(-1, 2)[rows], check._mapped[rows // 3]) for check, rows in zip((self, changed), corners)
        )
        off, face = np.abs(one - two).max(axis=1), changed.of_face[corners[1] // 3]
        off[~(before & after)] = 0.0
        told = FaceVerdicts.none(faces)
        np.maximum.at(told.drift, face, off)
        for part, rows in ((told.moved, off > tolerance), (told.lost, before & ~after), (told.new, after & ~before)):
            part[face[rows]] = True
        rest, traded = np.ones(faces, dtype=bool), np.zeros(faces, dtype=bool)
        if self.points is not None and changed.points is not None:
            near = PlacedUvs.near(self.points, changed.points)
            (one, way), (two, other) = (
                (check.points.reshape(-1, 3)[rows], PlacedUvs.normals(check.points, check.of_face)[rows // 3])
                for check, rows in zip((self, changed), corners)
            )
            stands = (np.abs(one - two).max(axis=1) <= near) & (np.einsum("ij,ij->i", way, other) >= 0)
            rest = np.bincount(face, ~stands, faces) > 0
            if self.vertices is not None and rest.any():
                used, first, vertex = np.unique(
                    self.vertices.reshape(-1)[corners[0]], return_index=True, return_inverse=True
                )
                of = PointCloud.traded(one[first], two[first], np.searchsorted(used, self.vertices), near)
                traded[face[of[vertex]]] = True
        return told, rest, traded

    def _paired(self, changed: "UvCheck") -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The corners of each that are one corner by their numbers; ``None`` where these differ."""
        if self.vertices is not None and changed.vertices is not None:
            span = 1 + max(int(check.vertices.max(initial=0)) for check in (self, changed))
            (one, rows), (two, others) = (
                np.unique((check.of_face[:, None] * span + check.vertices).reshape(-1), return_index=True)
                for check in (self, changed)
            )
            if np.array_equal(one, two):
                return rows, others
        if not np.array_equal(self.of_face, changed.of_face):
            return None
        rows = np.arange(3 * len(self.uvs))
        return rows, rows

    def _by_place(self, changed: "UvCheck", faces: np.ndarray, tolerance: float) -> Optional[FaceVerdicts]:
        """What stands where each of *faces* (booleans) does says of it; ``None`` where nothing does."""
        rows = np.flatnonzero(faces[changed.of_face])
        if self.points is None or changed.points is None or not len(self.uvs) or not len(rows):
            return None
        if self._placed is None:
            self._placed = PlacedUvs(self._told, self.points, self.of_face)
        near = PlacedUvs.near(self.points, changed.points)
        told = self._placed.judge(
            changed._told[rows], changed.points[rows], changed.of_face[rows], len(faces), tolerance, near
        )
        return told if told.heard.any() else None

    @property
    def _told(self) -> np.ndarray:
        """The triangles, those with no UVs saying so."""
        return np.where(self._mapped[:, None, None], self.uvs, PlacedUvs.NONE)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

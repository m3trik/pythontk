# !/usr/bin/python
# coding=utf-8
"""What rides a mesh at a place of it (:class:`MaRivet`): Maya's ``follicle``, its
``pointOnPolyConstraint``, its ``uvPin`` and its ``proximityPin``."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pythontk.core_utils.engines.rig_graph.rig_matrix import RigMatrix
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph
from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_nurbs_surface import MaNurbsSurface
from pythontk.file_utils.ma_file.ma_shapes import MaMesh
from pythontk.file_utils.ma_file.ma_surface import MaSurface
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.geo_utils.polyline import Polyline

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval


class MaPin(NamedTuple):
    """Where a pin stands on a mesh, in the mesh's own space."""

    at: Any
    run: Any  # the way U runs over the triangle it is in; back along it on a mirrored map
    normal: Any


class MaRide(NamedTuple):
    """One place of a mesh a node rides."""

    weight: float
    shape: MaNode
    map: str  # its name; empty: the first
    spot: Tuple[float, float]
    space: Matrix


class MaRivet:
    """A mesh as it stands at one frame, asked where a place of its UV map is, or the place of it
    nearest to a point, and how the mesh faces there. Maya reads that off the triangles it draws,
    parted anew as the mesh bends, and off its own normals, soft across a soft edge (each
    measured exact in Maya 2025).

    Example:
        >>> square = MaMesh()
        >>> square.points = [(0, 0, 0), (0, 0, 2), (2, 0, 2), (2, 0, 0)]
        >>> square.edges = [(0, 1, False), (1, 2, False), (2, 3, False), (3, 0, False)]
        >>> square.faces, square.face_edges = [[0, 1, 2, 3]], [[0, 1, 2, 3]]
        >>> square.uv_sets = [("map1", [(0, 1), (0, 0), (1, 0), (1, 1)], [[0, 1, 2, 3]])]
        >>> pin = MaRivet(square, square.points).pin(0.5, 0.25)
        >>> [[float(round(v, 6)) + 0.0 for v in way] for way in pin]
        [[1.0, 0.0, 1.5], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    """

    #: The nodes that ride one, and whether each takes the last face that holds its place, where
    #: the map lies over itself or it is on an edge, or the first (measured).
    LAST = {"follicle": False, "pointOnPolyConstraint": True}
    #: The pin of a place the map does not lay a face on.
    OFF = MaPin(None, None, None)
    #: The most a constraint's weights come to that it takes for none (measured: 1e-9 holds, 1e-11 does not).
    NONE = 1e-10
    #: How far outside a triangle, as a share of it, a place still counts as in it.
    NEAR = 1e-5
    #: How near an edge of its face, as a share of it, a ``uvPin``'s place is on that edge (measured).
    EDGE = 1e-3
    #: How small, of its longest side squared, the area of a triangle that is a line is, squared.
    THIN = 1e-20
    #: How far apart, in centimeters, a point of two meshes may be that are one; and how far
    #: two frames, a number of each.
    SAME, APART = 1e-6, 1e-4
    #: The nodes that give the frame a mesh carries at each of some places, and what tells them.
    PLACES = {"uvPin": "coordinate", "proximityPin": "inputMatrix"}
    #: The axes a ``uvPin``'s ``normalAxis`` and ``tangentAxis`` name, by their numbers.
    AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1))
    #: The two it has as Maya makes it.
    USUAL = (0, 2)
    #: The first edge of each triangle Maya parts a face of four into, by its corners in order.
    STARTS = {(0, 1, 2): (1, 2), (0, 2, 3): (0, 2), (0, 1, 3): (0, 1), (1, 2, 3): (3, 1)}
    #: What a ``proximityPin`` that takes a thing along whole says, all as Maya makes it.
    WHOLE = ("envelope", "offsetTranslation", "offsetOrientation")

    def __init__(self, mesh: MaMesh, points: Sequence[Sequence[float]], split: int = 2):
        """
        Parameters:
            mesh: The mesh, its faces and its maps.
            points: Where its points stand.
            split: Which way its faces of four are parted (``MaSurface.SPLIT``).
        """
        self.mesh, self.split = mesh, split
        # What no bend changes, worked out when first asked for and shared by each stand of the
        # mesh (:meth:`bent`): each map's corners, by its name; the point at each corner, and
        # which corners share a normal.
        self._laid: Dict[Optional[str], Any] = {}
        self._kept: Dict[Any, Any] = {}
        self._stand(points)

    @property
    def first_map(self) -> str:
        """The name of its first UV map."""
        return self.mesh.uv_sets[0][0]

    @property
    def normals(self) -> Optional[Dict[str, Any]]:
        """How it has its normals, as ``MaTextScene.faces`` tells it."""
        locked = any(self.mesh.normals)
        return None if locked and self.mesh.skin is not None else {"split": self.split, "normals": self.mesh.method, "locked": locked}

    # ------------------------------------------------------------- the mesh it is on
    @classmethod
    def of(cls, values: MaEval, shape: MaNode) -> Optional["MaRivet"]:
        """The mesh *shape* as it stands now; ``None`` where only Maya works that out: one
        behind a modeling step or a deformer whose law is not said here (``MaDeforms``). Of a
        ``nurbsSurface``, that (:class:`MaNurbsRivet`)."""
        read = MaNurbsRivet.read if shape.type == "nurbsSurface" else cls._read
        return values.shaped(shape, "rivet", lambda: read(values, shape))

    @classmethod
    def _read(cls, values: MaEval, shape: MaNode) -> Optional["MaRivet"]:
        kept = cls.unbent(values, shape)
        if kept is None or not kept.mesh.order:
            return kept
        points = MaDeforms.points(values, shape, kept.mesh)
        return None if points is None else kept.bent(points)

    @classmethod
    def unbent(cls, values: MaEval, shape: MaNode) -> Optional["MaRivet"]:
        """The mesh *shape* before anything bends it; ``None`` where the file does not say it. Of a
        ``nurbsSurface``, that."""
        if shape.type == "nurbsSurface":
            return MaNurbsRivet.unbent(values, shape)
        mesh = MaSurface.mesh(values, shape)
        if mesh is None:
            return None
        kept = values.still.get((shape.id, "rivet"))
        if kept is None or kept.mesh is not mesh:  # what no frame changes is read once
            kept = values.still[shape.id, "rivet"] = cls(mesh, mesh.points, MaSurface.split(values, shape))
        return kept

    def bent(self, points: Sequence[Sequence[float]]) -> "MaRivet":
        """The same mesh with its points where *points* are."""
        out = copy.copy(self)
        out._stand(points)
        return out

    def _stand(self, points: Sequence[Sequence[float]]) -> None:
        self.points = self._rows(points)
        # What each bend changes, worked out once for all that ride it there.
        self._soft: Any = None
        self._even: Any = None
        # The triangles of each map, by its name; whether Maya's own are known of a face of more
        # than four corners in one, by the two.
        self._cut: Dict[Any, Any] = {}

    @staticmethod
    def _rows(points: Sequence[Sequence[float]]) -> Any:
        return points if isinstance(points, np.ndarray) else np.asarray([point[:3] for point in points], "f8").reshape(-1, 3)

    # ------------------------------------------------------------------- a place on it
    def pin(self, u: float, v: float, uv_set: str = "", last: bool = False) -> Optional[MaPin]:
        """Where the place *u*, *v* of the map *uv_set* (its first by default) is, on the
        *last* face that holds it or the first; :attr:`OFF` where none does. ``None`` where only
        Maya knows: it has no such map, a deformer turns normals that are locked, or the face
        crosses itself (``MaSurface.cut``)."""
        found = None if self.mesh.order and any(self.mesh.normals) else self._found(u, v, uv_set)
        if not found:
            return None if found is None else self.OFF
        face, corners, shares, uvs = found[-last]
        return self._stood(corners, shares, uvs) if self._cut.get((uv_set, face), True) else None

    def _plain(self, face: int, uvs: Any = None, facing: bool = True) -> bool:
        """Whether a place of *face* is the same however that is cut into triangles: nothing bends
        the mesh, the face is flat, its corners face one way, where how it is *facing* counts,
        and its map, where *uvs* tell one, lies evenly on it."""
        if self.mesh.order:
            return False
        held = slice(*self._starts()[face : face + 2])
        points = self.points[self._ends()[held]]
        if uvs is None:
            off = self._unit(np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0))
            apart = (points - points[0]) @ off
        else:
            spots = np.column_stack([uvs[held], np.ones(len(points))])
            apart = spots @ np.linalg.lstsq(spots, points, rcond=None)[0] - points
        ways = self._normals()[held] if facing else points[:1]
        return bool(max(np.abs(apart).max(), np.abs(ways - ways[0]).max()) <= self.APART)

    def told(self, facing: bool = True) -> bool:
        """Whether each place of it is told, how it is *facing* there too: no face has more than
        four corners but one that is the same however it is cut (:meth:`_plain`)."""
        key = "told", facing
        if key not in self._kept:
            self._kept[key] = all(len(loop) <= 4 or self._plain(face, None, facing) for face, loop in enumerate(self.mesh.faces))
        return self._kept[key]

    def cornered(self) -> bool:
        """Whether a face of it has more than four corners."""
        if "cornered" not in self._kept:
            self._kept["cornered"] = max(map(len, self.mesh.faces), default=0) > 4
        return self._kept["cornered"]

    def _found(self, u: float, v: float, uv_set: str) -> Optional[List[Tuple[int, Any, Any, Any]]]:
        """``(the face, the corners of the triangle of it, its shares of them, every corner's
        place in the map)`` of each face that holds a place, first to last; ``None`` where the
        mesh has no such map."""
        if uv_set not in self._laid:
            self._laid[uv_set] = self._corners(uv_set)
        if self._laid[uv_set] is None:
            return None
        near = self._about(uv_set, u, v)
        uvs, which = self._laid[uv_set][2], self._laid[uv_set][1][near]
        for face in {face for face in which.tolist() if len(self.mesh.faces[face]) > 4}:
            self._part(uv_set, face)
        rows = self._parted(uv_set)[near]
        shares = self._shares(rows, uvs, u, v)
        first = {int(which[at]): at for at in np.flatnonzero(shares.min(axis=1) >= -self.NEAR)[::-1]}  # of a face's two, the first
        return [(face, rows[first[face]], shares[first[face]], uvs) for face in sorted(first)]

    @classmethod
    def _shares(cls, rows: Any, uvs: Any, u: float, v: float) -> Any:
        """How much each corner of the triangles *rows* has of the place *u*, *v* of the map
        that lays the corners at *uvs*; none is all of one that has no area there."""
        (a, b, c), spot = (uvs[rows[:, at]] for at in range(3)), np.array([u, v], "f8")
        shares = np.column_stack([cls._cross(b - spot, c - spot), cls._cross(c - spot, a - spot), cls._cross(a - spot, b - spot)])
        whole = shares.sum(axis=1)
        return np.divide(shares, whole[:, None], out=np.full_like(shares, -1.0), where=(np.abs(whole) > 1e-12)[:, None])

    def _about(self, uv_set: str, u: float, v: float) -> Any:
        """The triangles of each face whose reach in the map *uv_set* holds the place *u*, *v*."""
        key = uv_set, "reach"
        if key not in self._kept:
            which, held = self._laid[uv_set][1], self._laid[uv_set][2][self._laid[uv_set][0]]
            starts = np.flatnonzero(np.diff(which, prepend=-1))
            counts = np.diff([*starts, len(which)])
            low, high = (np.repeat(way.reduceat(way.reduce(held, axis=1), starts), counts, axis=0) for way in (np.minimum, np.maximum))
            past = 4.0 * self.NEAR * (high - low) + 1e-9
            self._kept[key] = low - past, high + past
        (low, high), spot = self._kept[key], (u, v)
        return np.flatnonzero(((low <= spot) & (high >= spot)).all(axis=1))

    @staticmethod
    def _cross(a: Any, b: Any) -> Any:
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    def _nearest(self, point: Sequence[float]) -> List[Tuple[int, Any, Any]]:
        """``(the face, the corners of the triangle of it, its shares of them)`` of the place of
        the mesh nearest to *point*, on each face that has one as near, first to last."""
        if None not in self._laid:
            self._laid[None] = self._corners(None)
        spot = np.asarray(point, "f8")
        for face in self._near(spot):
            self._part(None, face)
        faces = self._parted(None)
        ends = [self.points[self._ends()[faces[:, at]]] for at in range(3)]
        sides = [ends[at - 1] - ends[at - 2] for at in range(3)]
        off = np.cross(sides[1], sides[2])
        sized, long = (off * off).sum(axis=1), np.max([(side * side).sum(axis=1) for side in sides], axis=0)
        line = sized <= self.THIN * long * long
        inside = np.stack([(np.cross(sides[at], spot - ends[at - 2]) * off).sum(axis=1) / np.where(line, 1.0, sized) for at in range(3)], axis=1)
        ways = [np.where((~line & (inside.min(axis=1) >= 0.0))[:, None], inside, np.nan)]  # straight under it, else on an edge
        for at in range(3):
            side = ends[at - 2] - ends[at]
            along = np.clip(((spot - ends[at]) * side).sum(axis=1) / np.maximum((side * side).sum(axis=1), 1e-300), 0.0, 1.0)
            ways.append(np.zeros_like(inside))
            ways[-1][:, at], ways[-1][:, at - 2] = 1.0 - along, along
        apart = np.stack([((sum(way[:, at, None] * ends[at] for at in range(3)) - spot) ** 2).sum(axis=1) for way in ways], axis=1)
        apart = np.where(np.isnan(apart) | line[:, None] & ~line.all(), np.inf, apart)  # a line is the edge of what is beside it
        least, which = apart.min(axis=1), self._laid[None][1]
        first = {int(which[at]): at for at in np.flatnonzero(least <= least.min() + self.SAME**2)[::-1]}
        return [(face, faces[first[face]], ways[int(apart[first[face]].argmin())][first[face]]) for face in sorted(first)]

    def _near(self, spot: Any) -> List[int]:
        """The faces of more than four corners that may have the place nearest to *spot*, however
        each is cut: those whose box is no farther off than the nearest corner of all."""
        held, starts = self.points[self._ends()], self._starts()[:-1]
        low, high = np.minimum.reduceat(held, starts), np.maximum.reduceat(held, starts)
        apart = np.linalg.norm(np.maximum(np.maximum(low - spot, spot - high), 0.0), axis=1)
        near = np.flatnonzero(apart <= np.linalg.norm(held - spot, axis=1).min() + self.SAME)
        return [face for face in near.tolist() if len(self.mesh.faces[face]) > 4]

    def faces(self, point: Sequence[float]) -> Optional[List[float]]:
        """How the mesh faces at the place of it nearest to *point*: its own normal, as Maya's
        ``normalConstraint`` reads one, of the first face with a place as near (on a hard edge
        Maya takes either, by its own rounding: measured). ``None`` as :meth:`pin` has none."""
        if self.mesh.skin is not None and any(self.mesh.normals):
            return None
        face, corners, shares = self._nearest(point)[0]
        if not self._cut.get((None, face), True):
            return None
        return self._unit(shares @ self._normals()[corners]).tolist()

    def _corners(self, uv_set: Optional[str]) -> Optional[Tuple[Any, Any, Any, Any, Any]]:
        """``(the corners of each face's triangles, its fan or, where that does not cover it, its
        ears, the face each is of, each corner's place in the map *uv_set*, in the single precision
        Maya holds it in, which of the fans are a face of four's, its points)``, of the faces it
        lays out, or for ``None`` of all; ``None`` where the mesh has no such map, or only Maya
        works out a step that lays it (``MaMesh.unlaid``)."""
        whole = ("", [(0.0, 0.0)], [[0] * len(corners) for corners in self.mesh.faces])
        held = whole if uv_set is None else next((row for row in self.mesh.uv_sets if row[0] == uv_set or not uv_set), None)
        if held is None or uv_set is not None and self.mesh.unsure_of(held[0]):
            return None
        _name, points, loops = held
        rows, which, uvs, quads, first = [], [], [], [], 0
        for face, (corners, ids) in enumerate(zip(self.mesh.faces, loops)):
            uvs += [points[i][:2] for i in ids] if ids else [(0.0, 0.0)] * len(corners)
            if ids:
                quads += [len(rows)] if len(corners) == 4 else []
                cut = Polyline.triangulate([self.mesh.points[i][:3] for i in corners]) if len(corners) > 4 else [(0, i, i + 1) for i in range(1, len(corners) - 1)]
                rows += [tuple(first + i for i in row) for row in cut]
                which += [face] * (len(corners) - 2)
            first += len(corners)
        fans, fours = np.asarray(rows, "i8").reshape(-1, 3), np.asarray(quads, "i8")
        return fans, np.asarray(which, "i8"), np.asarray(uvs, "f4").astype("f8").reshape(-1, 2), fours, self._ends()[fans[fours][:, :1] + np.arange(4)]

    def _parted(self, uv_set: Optional[str]) -> Any:
        """The fans of :meth:`_corners`, each face of four parted as Maya parts it where the
        points now stand (``MaSurface.across``)."""
        if uv_set not in self._cut:
            rows, _which, _uvs, quads, ends = self._laid[uv_set]
            out = self._cut[uv_set] = rows.copy()
            if len(quads):
                other = quads[~MaSurface.across(self.points, ends, self.split)]
                first = rows[other][:, :1]
                out[other], out[other + 1] = first + (0, 1, 3), first + (1, 2, 3)
        return self._cut[uv_set]

    def _part(self, uv_set: Optional[str], face: int) -> None:
        """Have :meth:`_parted` give a *face* of more than four corners as Maya cuts it where
        the points now stand (``MaSurface.cut``), if it shows (:meth:`_plain`)."""
        if (uv_set, face) in self._cut:
            return
        _rows, which, uvs, _quads, _ends = self._laid[uv_set]
        first, past = self._starts()[face : face + 2]
        plain = self._plain(face, None if uv_set is None else uvs)
        cut = None if plain else MaSurface.cut(self.points[self._ends()[first:past]])
        if cut:
            at = np.searchsorted(which, face)
            self._parted(uv_set)[at : at + len(cut)] = np.asarray(cut, "i8") + first
        self._cut[uv_set, face] = plain or cut is not None

    def _starts(self) -> Any:
        """The place of each face's first corner among them all, and after them how many there are."""
        if "starts" not in self._kept:
            self._kept["starts"] = np.cumsum([0, *map(len, self.mesh.faces)])
        return self._kept["starts"]

    def _ends(self) -> Any:
        """The point at each face corner, face by face."""
        if "ends" not in self._kept:
            self._kept["ends"] = np.concatenate(self.mesh.faces).astype("i8")
        return self._kept["ends"]

    def _stood(self, corners: Any, shares: Any, uvs: Any) -> MaPin:
        """The pin that stands in the triangle of *corners* by its *shares* of them."""
        return MaPin(shares @ self.points[self._ends()[corners]], self._unit(self._run(corners, uvs)), self._unit(shares @ self._normals()[corners]))

    def _run(self, corners: Any, uvs: Any) -> Any:
        """The way U runs over the triangle of *corners*, turned back where the map is mirrored."""
        a, b, c = self.points[self._ends()[corners]]
        (_u, right), (_v, up) = uvs[corners[1]] - uvs[corners[0]], uvs[corners[2]] - uvs[corners[0]]
        return up * (b - a) - right * (c - a)

    @staticmethod
    def _unit(way: Any) -> Any:
        size = np.linalg.norm(way)
        return way / size if size else way

    def _normals(self) -> Any:
        """Each face corner's normal, as Maya has it where the points now stand."""
        if self._soft is None:
            mesh = self.mesh
            if mesh.normals:
                self._soft = mesh.corner_normals()
            else:
                if "fans" not in self._kept:
                    self._kept["fans"] = mesh.corner_fans(), [len(loop) for loop in mesh.faces]
                fans, totals = self._kept["fans"]
                self._soft = MaMesh.smoothed(self.points, self._ends(), totals, fans, mesh.method)
        return self._soft

    # ------------------------------------------------------------ as a uvPin stands on it
    def matrices(self, u: float, v: float, uv_set: str = "", rest: Optional["MaRivet"] = None) -> List[Matrix]:
        """The frame a ``uvPin`` has at the place *u*, *v* of the map *uv_set*, in the mesh's own
        space: its X off the mesh, its Z the way U runs. None as :meth:`pin` has none.

        The place is found on *rest*, the same faces before anything bends them, where one is
        told, and carried from there by all the corners of its face (:meth:`_carried`). A point
        faces the mean of the faces about it, hard edge or none, each counted once; and U runs
        as it does over the first three corners of the face, the first that holds the place.
        After it the frame on each other face that does, where not all are of four: Maya takes
        one of them then by a walk of its own (measured, and not found out)."""
        on = rest or self
        found, sizes = on._found(u, v, uv_set), [len(loop) for loop in self.mesh.faces]
        if not found or sizes[found[0][0]] > 4:
            return []
        return [self._framed(on, *held) for held in (found[:1] if all(sizes[face] == 4 for face, *_rest in found) else found)]

    def carried(self, matrix: Matrix, rest: "MaRivet", uv_set: Optional[str] = None) -> List[Matrix]:
        """*matrix*, in the own space of the mesh as it is at *rest*, as a ``proximityPin`` has
        this one take it along: by what becomes of the frame (:meth:`_framed`) at the place of
        *rest* nearest to it, along the first edge of its face or as U runs in the map *uv_set*.
        One for each face that has a place as near, last to first, as Maya takes the last but
        where its own rounding has another nearer; none on a face of more than four corners, or
        one the map does not lay out."""
        if uv_set is not None and uv_set not in self._laid:
            self._laid[uv_set] = self._corners(uv_set)
        laid, out = self._laid.get(uv_set) if uv_set is not None else None, []
        for face, corners, shares in reversed(rest._nearest(matrix[12:15])):
            if len(self.mesh.faces[face]) > 4 or uv_set is not None and (laid is None or face not in laid[1]):
                return []
            was, now = (on._framed(rest, face, corners, shares, laid and laid[2]) for on in (rest, self))
            out.append(MaMatrix.product(matrix, MaMatrix.inverse(was), now))
        return out

    def _framed(self, on: "MaRivet", face: int, corners: Any, shares: Any, uvs: Any) -> Matrix:
        """The frame of :meth:`matrix` at the *shares* the *corners* of a *face* of *on* have; its
        Z along the first edge of the face for no *uvs*, or of the triangle where that alone has
        the place."""
        first = sum(map(len, self.mesh.faces[:face]))
        held = np.arange(first, first + len(self.mesh.faces[face]))
        flat = np.zeros(len(held))
        flat[corners - first] = shares
        weights = self._carried(on.points[self._ends()[held]], flat)
        if self._even is None:
            self._even = MaMesh.smoothed(self.points, self._ends(), [len(loop) for loop in self.mesh.faces], self._ends(), 0)
        normal = self._unit(weights @ self._even[held])
        if uvs is None:
            start, end = self.points[self._ends()[first + np.array(self.STARTS.get(tuple(corners - first), (0, 1)) if weights is flat and len(flat) == 4 else (0, 1))]]
            run = end - start
        else:
            run = self._run(corners if weights is flat else held[:3], uvs)
        along = self._unit(run - normal * (run @ normal))
        rows = (normal, np.cross(along, normal), along, weights @ self.points[self._ends()[held]])
        return [v for row, last in zip(rows, (0.0, 0.0, 0.0, 1.0)) for v in (*map(float, row), last)]

    @classmethod
    def _carried(cls, points: Any, flat: Any) -> Any:
        """How much each of a face's corners, at *points*, has of the place its *flat* shares
        say: those shares on a face of three, on one that turns inward at a corner, and on an
        edge (:attr:`EDGE`), else each corner by the cotangents at it between the place and the
        corners beside it, over how far off it is squared (the barycentric coordinates of Meyer
        and others, 2002)."""
        if len(flat) == 3 or np.maximum(flat, np.roll(flat, -1)).min() < cls.EDGE:
            return flat
        ahead, behind = np.roll(points, -1, axis=0) - points, np.roll(points, 1, axis=0) - points
        turns = np.cross(behind, ahead)
        if (turns @ np.cross(points, points + ahead).sum(axis=0)).max() > 0.0:
            return flat
        ways = flat @ points - points  # from each corner to the place
        weights = sum((edges * ways).sum(axis=1) / np.linalg.norm(np.cross(edges, ways), axis=1) for edges in (ahead, behind))
        weights /= (ways * ways).sum(axis=1)
        return weights / weights.sum()

    @classmethod
    def placed(cls, values: MaEval, node: MaNode) -> Optional[Tuple[MaNode, "MaRivet", str, bool]]:
        """``(the mesh, that as its places are found on it, the name of its map, whether the
        mesh's own node moves it)`` of the ``uvPin`` or ``proximityPin`` *node*. ``None`` where
        it is on no mesh the file says, faces by a curve, or is told in a space of its own; and
        where something bends the mesh and the pin is told no original: Maya then finds a place
        on the mesh as it first happens to see it, each time the file is opened (measured in
        Maya 2025)."""
        end, first = values.source(node, "deformedGeometry"), values.source(node, "originalGeometry")
        space = int(values.number(node, "relativeSpaceMode"))
        if end is None or end[0].type != "mesh" or first is not None and first[0].type != "mesh" or space == 2 or values.number(node, "normalOverride"):
            return None
        own = cls.unbent(values, end[0])
        rest = cls.unbent(values, first[0]) if first is not None else own
        if own is None or rest is None or rest.mesh.faces != own.mesh.faces or rest.mesh.order or first is None and own.mesh.order:
            return None
        return end[0], rest, cls._map(values, end[0], own.mesh, str(values.get(node, "uvSetName") or "")), end[1].startswith("worldMesh") and not space

    @staticmethod
    def _map(values: MaEval, shape: MaNode, mesh: MaMesh, name: str) -> str:
        """The map Maya takes for *name* on *mesh*: where it has none so called, the one in force."""
        return name if not name or name in (row[0] for row in mesh.uv_sets) else str(values.get(shape, "currentUVSet") or "")

    @classmethod
    def _standing(cls, values: MaEval, node: MaNode, held: Tuple[MaNode, "MaRivet", str, bool]) -> Dict[int, List[Matrix]]:
        """``{place: its matrix before the mesh's node moves it}`` of the pin *node* now, as it is
        :meth:`placed`: the one it is taken to have, then each other Maya may give it; none for
        one only Maya works out."""
        shape, rest, name, _moved = held
        on = cls.of(values, shape)
        if node.type == "uvPin":
            turn = cls.turned(*cls._axes(values, node))
            at = {index: [values.number(node, f"coordinate[{index}].coordinate{way}") for way in "UV"] for index in values.indices(node, cls.PLACES[node.type])}
            return {index: [MaMatrix.product(turn, frame) for frame in on.matrices(*place, name, rest)] if turn is not None else [] for index, place in at.items()}
        first = values.source(node, "originalGeometry")
        whole = all(values.number(node, plug, 1.0) == 1.0 for plug in cls.WHOLE) and first is not None
        space = [MaMatrix.inverse(values.world(first[0]))] if whole and first[1].startswith("worldMesh") else []
        along = name if values.number(node, "coordMode") else None
        given = {index: MaMatrix.product(values.matrix(node, f"inputMatrix[{index}]"), *space) for index in values.indices(node, cls.PLACES[node.type])}
        return {index: on.carried(matrix, rest, along) if whole else [] for index, matrix in given.items()}

    @classmethod
    def _axes(cls, values: MaEval, node: MaNode) -> Tuple[int, int]:
        return tuple(int(values.number(node, plug, usual)) for plug, usual in zip(("normalAxis", "tangentAxis"), cls.USUAL))

    @classmethod
    def pins(cls, values: MaEval, node: MaNode) -> Dict[str, Matrix]:
        """``{output: its matrix now}`` of the ``uvPin`` or ``proximityPin`` *node*, each place
        only Maya works out left out."""
        if MaNurbsRivet.holds(values, node):
            return MaNurbsRivet.pins(values, node)
        held = cls.placed(values, node)
        if held is None:
            return {}
        space = [values.world(held[0])] if held[3] else []
        return {f"outputMatrix[{index}]": MaMatrix.product(rows[0], *space) for index, rows in cls._standing(values, node, held).items() if rows}

    @classmethod
    def pinned(cls, values: MaEval, node: MaNode) -> Optional[Dict[str, Any]]:
        """What the ``uvPin`` or ``proximityPin`` *node* rides (``MaTextScene.pinned``); ``None`` too
        where its original is another mesh than its own as that rests, a place of it is on none,
        or it takes only a share of a thing along, or one that is driven."""
        if MaNurbsRivet.holds(values, node):
            return MaNurbsRivet.pinned(values, node)
        held = cls.placed(values, node)
        rows = list(cls._standing(values, node, held).values()) if held is not None else []
        if not rows or not all(rows) or any(values.source(node, plug) for plug in cls.WHOLE):
            return None
        shape, rest, name, moved = held
        own, first = cls.unbent(values, shape), values.source(node, "originalGeometry")
        if rest is not own and np.abs(rest.points - own.points).max() > cls.SAME:
            return None
        unsure = any(max(abs(a - b) for a, b in zip(row[0], other)) > cls.APART for row in rows for other in row)
        said = {"mesh": shape, "map": "" if name in [row[0] for row in own.mesh.uv_sets[:1]] else name, "split": rest.split, "moved": moved, "unsure": unsure}
        if node.type == "uvPin":
            return {**said, "turn": cls.turned(*cls._axes(values, node))}
        along = RigMatrix.ALONG[int(values.number(node, "coordMode"))]
        return {**said, "map": said["map"] if along == "u" else "", "along": along, "first": first[0] if first[1].startswith("worldMesh") else None}

    @classmethod
    def turned(cls, normal: int, tangent: int) -> Optional[Matrix]:
        """What stands before the frame of a ``uvPin`` for the axes it has off the mesh and
        along U (:attr:`AXES`); ``None`` where they are one line."""
        rows = np.zeros((3, 3))
        for axis, row in ((normal, (1.0, 0.0, 0.0)), (tangent, (0.0, 0.0, 1.0))):
            rows[axis % 3] = np.multiply(row, sum(cls.AXES[axis]))
        if normal % 3 == tangent % 3:
            return None
        third = 3 - normal % 3 - tangent % 3
        rows[third] = np.cross(rows[(third + 1) % 3], rows[(third + 2) % 3])
        return [v for row in rows for v in (*map(float, row), 0.0)] + [0.0, 0.0, 0.0, 1.0]

    @classmethod
    def axes(cls, turn: Sequence[float]) -> Optional[Tuple[int, int]]:
        """The ``normalAxis`` and the ``tangentAxis`` that make *turn* (:meth:`turned`); ``None``
        where none do.

        Example:
            >>> MaRivet.axes(MaRivet.turned(1, 3))
            (1, 3)
        """
        ways = ((normal, tangent) for normal in range(6) for tangent in range(6) if normal % 3 != tangent % 3)
        return next((way for way in ways if np.allclose(cls.turned(*way), turn, rtol=0.0, atol=cls.SAME)), None)

    # ---------------------------------------------------------------- what rides it
    @classmethod
    def frame(cls, kind: str, pins: Sequence[Tuple[float, MaPin, Matrix]], flip: bool = False) -> Tuple[List[float], Matrix]:
        """``(where it stands, its turn)`` in the world of what rides *pins*, each ``(its weight, the
        pin, its mesh's own space)``, as a node of *kind* (:attr:`LAST`) does. A follicle has its Z
        off the mesh and its X back along U, turned over about that where told to *flip*; off the
        map it is where the mesh is, turned by nothing. A constraint has its Y off it and its X
        along U, as a normal is taken there; on several, the place at the mean by weight, and each
        way as their sum by weight points, turned round where the weights come to less than none."""
        ((_weight, pin, space), *_more), total = pins, sum(weight for weight, _pin, _space in pins)
        if kind == "follicle":
            space = np.asarray(space, "f8").reshape(4, 4)
            if pin is cls.OFF:
                return space[3, :3].tolist(), list(MaMatrix.IDENTITY)
            way, normal = space[:3, :3], cls._unit(pin.normal @ np.linalg.inv(space[:3, :3]).T)
            along, normal = -cls._unit(cls._squared(pin.run, pin.normal) @ way), -normal if flip else normal
            along = along + 0.0  # none of it is no less than none: by that sign Maya tells a half turn forward
            at, rows = np.append(pin.at, 1.0) @ space[:, :3], (along, np.cross(normal, along), normal)
        else:
            at, run, normal = np.zeros(3), np.zeros(3), np.zeros(3)
            for weight, pin, space in pins:
                space = np.asarray(space, "f8").reshape(4, 4)
                off = np.linalg.inv(space[:3, :3]).T
                at += np.append(pin.at, 1.0) @ space[:, :3] * (weight / total)
                for whole, way in ((run, pin.run), (normal, pin.normal)):
                    whole += cls._unit(way @ off) * weight
            normal = cls._unit(normal)
            along = cls._unit(cls._squared(run, normal))
            rows = (along, normal, np.cross(along, normal))
        turn = [v for row in rows for v in (*map(float, row), 0.0)]
        return at.tolist(), [*turn, 0.0, 0.0, 0.0, 1.0]

    @staticmethod
    def _squared(way: Any, normal: Any) -> Any:
        """The *way*, less what of it runs along the *normal*."""
        return way - normal * (way @ normal)

    @classmethod
    def ridden(cls, values: MaEval, node: MaNode) -> Optional[List[MaRide]]:
        """Each place *node*, one of :attr:`LAST`, rides, in the order it takes them, those it
        gives no weight too; ``None`` where one is on no mesh."""
        if node.type == "follicle":
            end, at = values.source(node, "inputSurface") or values.source(node, "inputMesh"), ("parameterU", "parameterV")
            space = values.matrix(node, "inputWorldMatrix")  # what is wired there alone places it
            name = str(values.get(node, "mapSetName") or "") if end is not None and end[0].type == "mesh" else ""
            mesh = MaSurface.mesh(values, end[0]) if name else None
            if mesh is not None:
                name = cls._map(values, end[0], mesh, name)
            rows = [(1.0, end, name, at, space)]
        else:
            rows = []
            for target in (f"target[{index}].target" for index in values.indices(node, "target")):
                end = values.source(node, f"{target}Mesh")
                space = values.world(end[0]) if end is not None and end[1].startswith("worldMesh") else list(MaMatrix.IDENTITY)
                rows.append((values.number(node, f"{target}Weight", 1.0), end, "", (f"{target}U", f"{target}V"), space))
        if any(end is None or end[0].type != "mesh" and (end[0].type != "nurbsSurface" or node.type != "follicle") for _weight, end, *_rest in rows):
            return None
        return [MaRide(weight, end[0], name, tuple(values.number(node, plug) for plug in at), space) for weight, end, name, at, space in rows]

    @classmethod
    def carries(cls, values: MaEval, node: MaNode) -> bool:
        """Whether *node*, one of :attr:`LAST`, stands what rides it at a place worked out here:
        a follicle that does is that object's rig, not something it draws."""
        return node.type in cls.LAST and bool(values._made(node))

    @classmethod
    def _held_in(cls, values: MaEval, node: MaNode, rivet: "MaRivet", ride: MaRide) -> Optional[MaPin]:
        """The pin of the follicle *node*, whose place is off its map: Maya then holds that within
        0 to 1 each way (:attr:`OFF` where it is off the map even so). One that nothing plays
        loses its turn once anything else about it changes: only Maya knows what last did
        (each measured in Maya 2025)."""
        within = tuple(min(max(number, 0.0), 1.0) for number in ride.spot)
        pin = rivet.pin(*within, ride.map) if within != ride.spot else cls.OFF
        ends = [values.source(node, plug) for plug in ("parameterU", "parameterV")]
        return pin if pin is cls.OFF or any(end is not None and values.plays(end[0]) for end in ends) else None

    @classmethod
    def stands(cls, values: MaEval, node: MaNode) -> Optional[Tuple[List[float], Matrix]]:
        """Where *node*, one of :attr:`LAST`, puts what rides it (:meth:`frame`) now, empty where a
        constraint holds it at none and it rests; ``None`` where only Maya works that out
        (:meth:`_held_by`)."""
        pins = cls._held_by(values, node, cls.of)
        return pins and cls.frame(node.type, pins, bool(node.type == "follicle" and values.get(node, "flipDirection")))

    @classmethod
    def strays(cls, values: MaEval, node: MaNode) -> Optional[bool]:
        """Whether *node*, a follicle, stands off its map now, whatever bends what it rides;
        ``None`` for one, of either kind, only Maya knows where, which the bend has a part in
        where Maya cuts the face it is on (:meth:`cuts`)."""
        pins = cls._held_by(values, node, lambda values, shape: cls.of(values, shape) if cls.cuts(values, node, shape) else cls.unbent(values, shape))
        return None if pins is None else any(pin is cls.OFF for _weight, pin, _space in pins)

    @classmethod
    def cuts(cls, values: MaEval, node: MaNode, shape: Optional[MaNode] = None, moves: bool = False) -> bool:
        """Whether *node* rides a face of more than four corners something moves, a deformer or
        a modeling step that plays, which Maya cuts anew as it goes, on *shape* or on any it
        rides; where it *moves* there, whether the mesh has one."""
        for ride in cls.ridden(values, node) or ():
            own = cls.unbent(values, ride.shape) if shape in (None, ride.shape) else None
            if own is None or not own.cornered() or not MaSurface.is_played(values, ride.shape):
                continue
            within = tuple(min(max(number, 0.0), 1.0) for number in ride.spot)  # where a follicle off its map is held
            if moves or any(len(own.mesh.faces[found[0]]) > 4 for spot in {ride.spot, within} for found in own._found(*spot, ride.map) or ()):
                return True
        return False

    #: The leaves of the plugs that say where one rides, and by how much.
    DIALS = ("parameterU", "parameterV", "targetU", "targetV", "targetWeight")

    @classmethod
    def moves(cls, values: MaEval, node: MaNode) -> bool:
        """Whether something plays where *node* rides, or by how much (:attr:`DIALS`). A constraint
        wires what it says of itself to those: what plays that is meant."""
        for plug in (plug for plug in node.sources if MaText.leaf(plug) in cls.DIALS):
            end = values.source(node, plug)
            for _own in node.sources:
                end = values.source(*end) if end is not None and end[0] is node else end
            if end is not None and end[0] is not node and values.plays(end[0]):
                return True
        return False

    @classmethod
    def _held_by(cls, values: MaEval, node: MaNode, of: Callable[[MaEval, MaNode], Optional["MaRivet"]]) -> Optional[List[Tuple[float, MaPin, Matrix]]]:
        """``(its weight, the pin, its mesh's own space)`` of each place that holds what rides
        *node* now, on its mesh as *of* gives it; none where it rests, ``None`` where only Maya
        knows.

        A constraint takes its places in turn up to the first that is off its map, whatever that
        weighs, and rests where their weights come to none (measured in Maya 2025). One told not to rest
        then stays wherever it last stood: only Maya knows."""
        rides, pins = cls.ridden(values, node), []
        for ride in rides or ():
            rivet = of(values, ride.shape)
            pin = rivet.pin(*ride.spot, ride.map, cls.LAST[node.type]) if rivet is not None else None
            if pin is cls.OFF and node.type == "follicle":
                pin = cls._held_in(values, node, rivet, ride)
            if pin is None:
                return None
            if pin is cls.OFF and node.type != "follicle":
                break
            pins.append((ride.weight, pin, ride.space))
        if pins and abs(sum(weight for weight, _pin, _space in pins)) > cls.NONE:
            return pins
        return [] if rides is not None and values.number(node, "enableRestPosition", 1.0) else None


class MaNurbsRivet:
    """A NURBS surface as it stands at one frame, asked as a :class:`MaRivet` is of a mesh: a place
    is how far along each of its ways it is, from 0 to 1, whatever its knots count.

    Example:
        >>> square = MaNurbsSurface((1, 1), (0, 0), ([0, 1], [0, 1]), [(0, 0, 0), (0, 0, 2), (4, 0, 0), (4, 0, 2)])
        >>> [[float(v) + 0.0 for v in way] for way in MaNurbsRivet(square).pin(0.25, 0.5)]
        [[1.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    """

    #: It has one map, its own two ways, and faces by its own shape alone.
    first_map, normals = "", {**RigGraph.RIVET_MESH, "locked": False}

    def __init__(self, surface: MaNurbsSurface):
        self.surface = surface

    @classmethod
    def read(cls, values: MaEval, shape: MaNode) -> Optional["MaNurbsRivet"]:
        held = MaNurbsSurface.of(values, shape)
        return None if held is None else cls(held)

    @classmethod
    def unbent(cls, values: MaEval, shape: MaNode) -> Optional["MaNurbsRivet"]:
        held = MaNurbsSurface.worn(values, shape).surface
        return None if held is None else cls(held)

    def pin(self, u: float, v: float, uv_set: str = "", last: bool = False) -> MaPin:
        """As ``MaRivet.pin``: never off it, for a place past its end is held there; U runs
        against the way it does over a mesh's triangle, as a follicle has it (measured)."""
        return self._pinned(*(self.surface.parameter(way, share) for way, share in enumerate((u, v))))

    def cornered(self) -> bool:
        """As ``MaRivet.cornered``: never, for it has no face Maya cuts."""
        return False

    def _pinned(self, u: float, v: float) -> MaPin:
        at, along, beside = self.surface.at(u, v)
        return MaPin(at, -MaRivet._unit(along), MaRivet._unit(np.cross(along, beside)))

    def faces(self, point: Sequence[float]) -> List[float]:
        """How it faces at the place of it nearest to *point*."""
        return self._pinned(*self.surface.nearest(point)).normal.tolist()

    @staticmethod
    def holds(values: MaEval, node: MaNode) -> bool:
        """Whether what the pin *node* is on is a NURBS surface."""
        end = values.source(node, "deformedGeometry")
        return end is not None and end[0].type == "nurbsSurface"

    @classmethod
    def pins(cls, values: MaEval, node: MaNode) -> Dict[str, Matrix]:
        """As ``MaRivet.pins``, of a ``uvPin`` on a surface: its X off it, its Z the way U runs. One
        handed the surface as it stands in the world has its frame square there, whatever sizes the
        surface's node, and off the side it faces there (each measured in Maya 2025)."""
        space, turn = int(values.number(node, "relativeSpaceMode")), MaRivet.turned(*MaRivet._axes(values, node))
        (shape, plug), surface = values.source(node, "deformedGeometry"), MaNurbsSurface.read_by(values, node, "deformedGeometry")
        if node.type != "uvPin" or space == 2 or turn is None or surface is None:
            return {}
        back = [MaMatrix.inverse(values.world(shape))] if space and plug.startswith("worldSpace") else []
        out, shares = {}, bool(values.number(node, "normalizedIsoParms", 1.0))
        for index in values.indices(node, MaRivet.PLACES[node.type]):
            spot = [values.number(node, f"coordinate[{index}].coordinate{way}") for way in "UV"]
            ends = [(0.0, 1.0) if shares else surface.domain(way) for way in range(2)]
            if all(low <= at <= high for at, (low, high) in zip(spot, ends)):  # past an end Maya leaves what it last had
                held = cls(surface)._pinned(*(surface.parameter(way, at) if shares else at for way, at in enumerate(spot)))
                rows = (held.normal, np.cross(-held.run, held.normal), -held.run, held.at)
                out[f"outputMatrix[{index}]"] = MaMatrix.product(turn, [v for row, last in zip(rows, (0.0, 0.0, 0.0, 1.0)) for v in (*map(float, row), last)], *back)
        return out

    @classmethod
    def pinned(cls, values: MaEval, node: MaNode) -> Optional[Dict[str, Any]]:
        """As ``MaRivet.pinned``; ``None`` too where its places are no shares of the surface's ways, or
        it has its frame square in the world on a surface whose node is sized or mirrored."""
        (shape, plug), places = values.source(node, "deformedGeometry"), values.indices(node, MaRivet.PLACES[node.type])
        squared = plug.startswith("worldSpace") and not cls.square(values, shape)
        if not places or len(cls.pins(values, node)) < len(places) or squared:
            return None
        surface = MaNurbsSurface.of(values, shape)
        if not values.number(node, "normalizedIsoParms", 1.0) and any(surface.domain(way) != (0.0, 1.0) for way in range(2)):
            return None
        moved = plug.startswith("worldSpace") and not int(values.number(node, "relativeSpaceMode"))
        return {"mesh": shape, "map": "", "split": RigGraph.RIVET_MESH["split"], "moved": moved, "unsure": False, "turn": MaRivet.turned(*MaRivet._axes(values, node))}

    @staticmethod
    def square(values: MaEval, shape: MaNode) -> bool:
        """Whether the frame of the surface *shape* is the same worked out in its own space and in the
        world: nothing sizes or mirrors it there, nor comes to."""
        space, above, sized = values.world(shape), shape, False
        while above.parents:
            above = values.scene.nodes[above.parents[0]]
            sized = sized or any(values.source(above, f"scale{axis}") is not None for axis in values.AXES)
        return not sized and MaMatrix.is_turn(space) and MaMatrix.dot(MaMatrix.cross(space[0:3], space[4:7]), space[8:11]) > 0.0

    def told(self, facing: bool = True) -> bool:
        """Whether each place of it is told: all are."""
        return True


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

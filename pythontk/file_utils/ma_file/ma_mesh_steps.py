# !/usr/bin/python
# coding=utf-8
"""What each step of a mesh's history that keeps its points and faces makes of it
(:class:`MaMeshSteps`)."""

from __future__ import annotations

import math
import re
from functools import cached_property
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_text import MaNode

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval
    from pythontk.file_utils.ma_file.ma_shapes import MaMesh


def unit(rows: Any) -> Any:
    """Each of *rows* as long as one; one of no length as it is."""
    size = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, size, out=np.zeros_like(rows), where=size > 0.0)


class _Unsaid(Exception):
    """A step meets what its measured law does not cover: the mesh stays as it was, and is told of."""


class _Faces:
    """The corners of a mesh's faces, numbered face by face, and how they meet along its edges."""

    def __init__(self, mesh: MaMesh):
        self.widths = np.array([len(face) for face in mesh.faces], "i8")
        self.starts = np.concatenate([[0], np.cumsum(self.widths)]).astype("i8")
        self.of = np.repeat(np.arange(len(self.widths)), self.widths)  # each corner's face
        self.points = np.array([v for face in mesh.faces for v in face], "i8")
        self.edges = np.array([e for face in mesh.face_edges for e in face], "i8")  # the one that leaves it
        self.ends = [(int(a), int(b)) for a, b, _hard in mesh.edges]
        at, first = np.arange(len(self.points)), np.repeat(self.starts[:-1], self.widths)
        width = np.repeat(self.widths, self.widths)
        self.after, self.before = first + (at - first + 1) % width, first + (at - first - 1) % width
        self._count = len(mesh.points)
        self.met = np.bincount(self.edges, minlength=len(self.ends))  # how many faces each edge has

    @cached_property
    def sides(self) -> List[List[int]]:
        """The corners each edge leaves."""
        return self._by(self.edges, len(self.ends))

    @cached_property
    def at(self) -> List[List[int]]:
        """The corners at each point."""
        return self._by(self.points, self._count)

    @staticmethod
    def _by(held: Any, count: int) -> List[List[int]]:
        """The corners of each of *count* things, *held* being each corner's."""
        out: List[List[int]] = [[] for _ in range(count)]
        for corner, at in enumerate(held.tolist()):
            out[at].append(corner)
        return out

    def across(self, corner: int, leaving: bool = True) -> Tuple[int, Optional[int]]:
        """``(the edge that leaves *corner*, or comes to it, the corner at its point on the
        other side)``, ``None`` where the mesh ends there."""
        side = corner if leaving else int(self.before[corner])
        edge = int(self.edges[side])
        others = [other for other in self.sides[edge] if other != side]
        if len(others) > 1:
            raise _Unsaid
        if not others:
            return edge, None
        return edge, others[0] if self.points[others[0]] == self.points[corner] else int(self.after[others[0]])

    def ring(self, point: int) -> Tuple[List[Tuple[int, int]], bool]:
        """``[(the edge crossed to it, a corner at *point*)]``, across the edge that leaves each,
        from where the mesh ends or from the corner that the last of the edges comes to, and
        whether they close."""
        corners = self.at[point]
        first = next((c for c in corners if self.across(c, False)[1] is None), None)
        if first is None:
            first = max(corners, key=lambda c: self.edges[self.before[c]])
        rows, closed = [(self.across(first, False)[0], first)], False
        while True:
            by, corner = self.across(rows[-1][1])
            closed = corner == first
            if corner is None or closed:
                break
            if len(rows) == len(corners):
                raise _Unsaid
            rows.append((by, corner))
        if len(rows) != len(corners):  # two fans that meet in the point alone
            raise _Unsaid
        return rows, closed

    @cached_property
    def beside(self) -> Any:
        """The corners that leave each edge, edge by edge, and the place of its first among them."""
        return np.argsort(self.edges, kind="stable"), np.cumsum(self.met) - self.met

    def flat(self, points: Any) -> Any:
        """The way each face goes, its corners where *points* say, a row each, as long as one."""
        here = points[self.points]
        sums = np.add.reduceat(np.cross(here, here[self.after]), self.starts[:-1]) if len(here) else here
        return unit(sums)

    def rim(self, chosen: Any) -> List[int]:
        """The edges around the faces *chosen* tells of (a word a face), the mesh's own ends too."""
        sides = np.zeros((len(self.ends), 2), "i8")
        np.add.at(sides, self.edges, np.column_stack([chosen[self.of], np.ones(len(self.of), "i8")]))
        return np.nonzero((sides[:, 0] > 0) & ((sides[:, 0] < sides[:, 1]) | (sides[:, 1] < 2)))[0].tolist()


class _Map:
    """One UV set: its points, and which of them each face corner goes by (-1: none)."""

    def __init__(self, faces: _Faces, points: Sequence[Sequence[float]] = (), loops: Sequence[Optional[List[int]]] = ()):
        self.faces = faces
        self.points = np.array([p[:2] for p in points], "f8").reshape(-1, 2)
        self.ids = np.full(len(faces.points), -1, "i8")
        for at, loop in enumerate(loops):
            if loop:
                self.ids[faces.starts[at] : faces.starts[at + 1]] = loop

    def held(self) -> Tuple[List[Tuple[float, float]], List[Optional[List[int]]]]:
        starts, ids = self.faces.starts.tolist(), self.ids.tolist()
        return list(map(tuple, self.points.tolist())), [ids[a:b] if ids[a] >= 0 else None for a, b in zip(starts, starts[1:])]

    def pack(self) -> None:
        """Drop the points that no corner goes by, the others in their order."""
        kept = np.zeros(len(self.points), bool)
        kept[self.ids[self.ids >= 0]] = True
        at = np.where(kept, np.cumsum(kept) - 1, -1)
        self.points, self.ids = self.points[kept], np.where(self.ids >= 0, at[self.ids], -1)

    def lay(self, corners: Any, by: Any, last: bool = False) -> None:
        """Give *corners* new UVs, one for all that are alike in *by* (a number each), in the order
        they come: in the place of those that only these went by, then after the last, and where places
        are left over, the last UV there is moves into each; or, by *last*, all of them after the
        others, those closed up in their order."""
        points, first, back = np.unique(by, return_index=True, return_inverse=True)
        order, count = np.argsort(np.argsort(first)), len(self.points)
        rest = np.ones(len(self.ids), bool)
        rest[corners] = False
        free = np.arange(0) if last else np.setdiff1d(np.arange(count), self.ids[rest])
        more = max(0, len(points) - len(free))
        self.points = np.vstack([self.points, np.zeros((more, 2))])
        self.ids[corners] = np.concatenate([free, np.arange(count, count + more)])[order][back.ravel()]
        left, held, to = free[len(points) :], np.setdiff1d(np.arange(count), free)[::-1], np.arange(len(self.points))
        both = min(len(left), len(held))
        filled = held[:both] > left[:both]
        holes, fillers = left[:both][filled], held[:both][filled]
        self.points[holes], to[fillers] = self.points[fillers], holes
        self.ids = np.where(self.ids >= 0, to[self.ids], -1)
        self.pack()

    def part(self, corners: Any) -> None:
        """Have *corners* go by UVs of their own, together where they went by the same."""
        if len(corners):
            old, back = np.unique(self.ids[corners], return_inverse=True)
            self.ids[corners] = len(self.points) + back.ravel()
            self.points = np.vstack([self.points, self.points[old]])
            self.pack()

    def _parted(self) -> Set[int]:
        """The edges whose two faces go by other UVs, at one end or both, or that have not two."""
        faces, there = self.faces, self.faces.after
        ends = np.column_stack([self.ids, self.ids[there]])
        ends = np.where((faces.points < faces.points[there])[:, None], ends, ends[:, ::-1])
        order, first = faces.beside
        paired = np.nonzero(faces.met == 2)[0]
        alike = (ends[order[first[paired]]] == ends[order[first[paired] + 1]]).all(axis=1)
        return set(range(len(faces.met))) - set(paired[alike].tolist())

    def cut(self, edges: Iterable[int]) -> None:
        """Part the map along *edges*: about each end of theirs, the last edge first, the corners
        up to the first cut keep their UV, and those after each get one of their own."""
        edges = sorted(set(edges), reverse=True)
        parts, done, new = {*edges, *self._parted()}, set(), []
        for point in (point for edge in edges for point in self.faces.ends[edge]):
            if point in done:
                continue
            done.add(point)
            rows, closed = self.faces.ring(point)
            pieces: List[Tuple[int, List[int]]] = []
            for by, corner in rows:
                at = int(self.ids[corner])
                if pieces and by not in parts and at == pieces[-1][0]:
                    pieces[-1][1].append(corner)
                else:
                    pieces.append((at, [corner]))
            if closed and len(pieces) > 1 and rows[0][0] not in parts and pieces[0][0] == pieces[-1][0]:
                pieces[0][1].extend(pieces.pop()[1])
            met = set()
            for at, corners in pieces:
                if at in met and at >= 0:
                    self.ids[corners] = len(self.points) + len(new)
                    new.append(at)
                met.add(at)
        self.points = np.vstack([self.points, self.points[new]]) if new else self.points

    def sew(self, edges: Iterable[int]) -> None:
        """Have both faces of each of *edges* go by the same UVs there: one midway between all
        that come together, each counted once."""
        up: Dict[int, int] = {}

        def top(at: int) -> int:
            while at in up:
                at = up[at]
            return at

        points, ids = self.faces.points, self.ids
        for edge in edges:
            sides = self.faces.sides[edge]
            if len(sides) > 2:
                raise _Unsaid
            ends = [{int(points[c]): int(ids[c]) for c in (side, self.faces.after[side])} for side in sides]
            for point, at in ends[0].items() if len(ends) == 2 else ():
                a, b = top(at), top(ends[1][point])
                if a != b and min(a, b) >= 0:
                    up[max(a, b)] = min(a, b)
        to = np.array([top(at) for at in range(len(self.points))], "i8")
        if len(to):
            count = np.bincount(to, minlength=len(to))
            met = np.column_stack([np.bincount(to, self.points[:, axis], len(to)) for axis in (0, 1)])
            self.points = np.where(count[:, None] > 1, met / np.maximum(count, 1)[:, None], self.points)
            self.ids = np.where(self.ids >= 0, to[self.ids], -1)
            self.pack()


class MaMeshSteps:
    """What each step of a mesh's history that keeps its points and faces makes of it, by Maya's own
    laws: where the points it is on go, which way its faces do, which edges are hard, and where each UV
    is, and which of them, for a later step may tell it by its number.

    A step is worked out whole or not at all (:meth:`lay`), and only from what the file says: what
    a law here does not cover leaves the mesh as it was, and it is told of.

    Example:
        >>> steps = MaMeshSteps(values, mesh)
        >>> steps.lay(step)   # True: the step is in mesh.uv_sets, or in mesh.points
    """

    #: How each is done, by its type.
    LAWS = {
        "polyTweakUV": "_tweaked", "polyMoveUV": "_moved", "polyPlanarProj": "_projected", "polyCylProj": "_projected",
        "polySphProj": "_projected", "polyMapCut": "_cut", "polyMapSew": "_sewn", "polyMapDel": "_dropped", "polyFlipUV": "_flipped",
        "polyNormalizeUV": "_filled", "polyCopyUV": "_taken", "copyUVSet": "_copied",
        "createUVSet": "_made", "deleteUVSet": "_deleted", "polySoftEdge": "_softened", "polyNormal": "_reversed",
        "polyMoveVertex": "_shifted", "polyMoveEdge": "_shifted", "polyMoveFace": "_shifted",
    }  # fmt: skip
    #: Two faces that run the same way along an edge, as one turned round has them beside its neighbor,
    #: hold that hard at any angle, till one of these kinds of step comes after the turning (a flip only
    #: where it cuts): from there on Maya takes them for a right angle apart, whatever they are. One of a
    #: kind neither here nor in :attr:`LAWS` leaves that unsaid (measured in Maya 2025).
    LETS = frozenset((
        "polyTweakUV", "polyCylProj", "polySphProj", "polyMapCut", "polyNormalizeUV", "polyFlipUV", "polySoftEdge", "polyMoveVertex",
        "polyColorPerVertex", "polyAutoProj", "polyLayoutUV", "polyMapSewMove",
    ))  # fmt: skip
    #: What each that moves points is on, and what else moves them there, by no law here: scattered,
    #: along a way of its own, drawn in, or pulled.
    SHIFTS = {"polyMoveVertex": "vtx", "polyMoveEdge": "e", "polyMoveFace": "f"}
    #: From where on a part faces along X.
    ALONG_X = 1.0 - 1e-11
    ELSE = {"random": 0.0, "gain": 1.0, "offset": 0.0, "weight": 0.0, "attraction": 0.0, "localDirectionY": 0.0, "localDirectionZ": 0.0}
    #: How far back about Y Maya turns what it projects round an axis, for what stands right at the
    #: back to be on one side of the seam.
    NUDGE = 1e-4
    #: How near its axis a point is on it, how much two angles, or two places on a map, have to differ
    #: by to do so for Maya too, which rounds to seven digits, and what is alike to the last digit here.
    ON_AXIS, SAME, EXACT = 1e-10, 1e-6, 1e-12

    def __init__(self, values: MaEval, mesh: MaMesh):
        self.values, self.mesh = values, mesh
        self._faces: Optional[_Faces] = None

    def lay(self, step: MaNode) -> bool:
        """Do what *step* does to the mesh as it stands; whether that is all it does."""
        law = self.LAWS.get(step.type)
        if self.mesh.holed:
            return False
        try:
            return law is not None and getattr(self, law)(step) is not False
        except _Unsaid:
            return False
        finally:
            if step.type in self.LETS and (step.type != "polyFlipUV" or self.values.get(step, "cutUV")):
                self.mesh.holds = False
            elif law is None:
                self.mesh.holds = None if self.mesh.holds else self.mesh.holds
            elif law == "_reversed":
                self.mesh.holds = True

    # ------------------------------------------------------------------ what a step names
    @property
    def faces(self) -> _Faces:
        if self._faces is None:
            self._faces = _Faces(self.mesh)
        return self._faces

    def named(self, step: MaNode, plug: str = "uvSetName") -> str:
        """The set *step* lays; empty where the file does not say which."""
        name = str(self.values.get(step, plug) or "")
        return name or (self.mesh.uv_sets[0][0] if len(self.mesh.uv_sets) == 1 else "")

    def lays(self, step: MaNode) -> str:
        """The set *step* changes: of one that copies a set, that it copies it to."""
        return str(self.values.get(step, "uvSetName2") or "") if step.type == "copyUVSet" else self.named(step)

    def _at(self, name: str) -> Optional[int]:
        return next((at for at, (held, _points, _loops) in enumerate(self.mesh.uv_sets) if held == name), None)

    def _map(self, step: MaNode, numbered: bool = False) -> _Map:
        """The set *step* lays, known whole; and with *numbered*, each UV's number too."""
        name = self.named(step)
        at = self._at(name)
        if at is None or self.mesh.unsure_of(name) or numbered and name in self.mesh.loose:
            raise _Unsaid
        return _Map(self.faces, *self.mesh.uv_sets[at][1:])

    def _put(self, name: str, laid: _Map) -> None:
        at, held = self._at(name), (name, *laid.held())
        if at is None:
            self.mesh.uv_sets.append(held)
        else:
            self.mesh.uv_sets[at] = held

    def _chosen(self, step: MaNode, kind: str, count: int) -> Any:
        """Which of the *count* faces, edges, points or UVs (*kind*: ``f``, ``e``, ``vtx``, ``map``)
        *step* is on, a word each."""
        stated = self.values.stored(step, "inputComponents")
        if not stated or not self.values.number(step, "useInputComp", 1.0):
            raise _Unsaid
        out = np.zeros(count, bool)
        for word in stated[1][1:]:
            found = re.match(r"(\w+)\[(\d+|\*)(?::(\d+))?\]$", str(word))
            if found is None or found[1] != kind:
                raise _Unsaid
            first = 0 if found[2] == "*" else int(found[2])
            out[first : count if found[2] == "*" else int(found[3] or first) + 1] = True
        return out

    def _corners(self, step: MaNode) -> Tuple[Any, Any]:
        """``(a word a face: whether *step* is on it, the corners of those)``."""
        chosen = self._chosen(step, "f", len(self.mesh.faces))
        return chosen, np.nonzero(chosen[self.faces.of])[0]

    # ------------------------------------------------------------------ sets
    def _copied(self, step: MaNode) -> None:
        source, name = self._at(str(self.values.get(step, "uvSetName") or "map1")), str(self.values.get(step, "uvSetName2") or "")
        if source is None or not name or self.mesh.unsure_of(self.mesh.uv_sets[source][0]):
            raise _Unsaid
        held, points, loops = self.mesh.uv_sets[source]
        self._clear(name)
        if self._at(name) is None:
            self.mesh.uv_sets.append((name, points, loops))
        else:
            self.mesh.uv_sets[self._at(name)] = name, points, loops
        self.mesh.loose |= {name} if held in self.mesh.loose else set()

    def _clear(self, name: str) -> None:
        """Hold nothing against the set *name*, which is laid anew."""
        self.mesh.unlaid = [row for row in self.mesh.unlaid if row[0] != "UVs" or row[2] != name]
        self.mesh.loose.discard(name)

    def _made(self, step: MaNode) -> None:
        """A set with no UV in it yet, which is told of where none is laid in it (``MaMesh.bare``)."""
        self.mesh.blank.append(("UV", self.named(step)))

    def _deleted(self, step: MaNode) -> None:
        name = str(self.values.get(step, "uvSetName") or "")
        if not name:
            raise _Unsaid
        self.mesh.uv_sets = [held for held in self.mesh.uv_sets if held[0] != name]
        self.mesh.blank = [held for held in self.mesh.blank if held != ("UV", name)]
        self._clear(name)

    # ------------------------------------------------------------------ UVs, by their numbers
    def _tweaked(self, step: MaNode) -> None:
        laid = self._map(step, numbered=True)
        moves = self.values.run(step, "uvTweak", 2)
        for plug in (plug for plug in step.sources if plug.startswith("uvTweak[")):
            index, _close, axis = plug[len("uvTweak[") :].partition("]")
            if axis:
                moves.setdefault(int(index), [0.0, 0.0])[axis.endswith("V")] = self.values.number(step, plug)
        at = [i for i in moves if i < len(laid.points)]
        laid.points[at] += np.array([moves[i] for i in at], "f8").reshape(-1, 2)
        self._put(self.named(step), laid)

    def _moved(self, step: MaNode) -> None:
        laid, number = self._map(step), self.values.number
        chosen = self._chosen(step, "map", len(laid.points))
        if number(step, "random") or self.named(step) in self.mesh.loose and not chosen.all():
            raise _Unsaid
        about = np.array([number(step, "pivotU", 0.5), number(step, "pivotV", 0.5)])
        size = [number(step, "scaleU", 1.0), number(step, "scaleV", 1.0)]
        laid.points[chosen] = self._turned((laid.points[chosen] - about) * size, number(step, "rotationAngle")) + about + [number(step, "translateU"), number(step, "translateV")]
        self._put(self.named(step), laid)

    @staticmethod
    def _turned(points: Any, angle: float) -> Any:
        c, s = math.cos(angle), math.sin(angle)
        return points @ np.array([[c, s], [-s, c]])

    # ------------------------------------------------------------------ along edges
    def _cut(self, step: MaNode) -> None:
        if self.values.number(step, "moveRatio"):
            raise _Unsaid
        laid = self._map(step)
        laid.cut(np.nonzero(self._chosen(step, "e", len(self.mesh.edges)))[0].tolist())
        self._put(self.named(step), laid)

    def _sewn(self, step: MaNode) -> None:
        laid = self._map(step, numbered=True)
        laid.sew(np.nonzero(self._chosen(step, "e", len(self.mesh.edges)))[0].tolist())
        self._put(self.named(step), laid)

    # ------------------------------------------------------------------ by faces
    def _dropped(self, step: MaNode) -> None:
        laid = self._map(step)
        laid.ids[self._corners(step)[1]] = -1
        laid.pack()
        self._put(self.named(step), laid)

    def _taken(self, step: MaNode) -> None:
        """Lay the faces *step* is on as another set of the mesh has them."""
        source, name = self._at(self.named(step, "uvSetNameInput")), self.named(step)
        if source is None or not name or self.mesh.unsure_of(self.mesh.uv_sets[source][0]):
            raise _Unsaid
        other, laid = _Map(self.faces, *self.mesh.uv_sets[source][1:]), self._map(step)
        corners = self._corners(step)[1]
        by = other.ids[corners]
        if len(by) and by.min() < 0:
            raise _Unsaid
        laid.lay(corners, by, last=True)
        laid.points[laid.ids[corners]] = other.points[by]
        self.mesh.loose |= {name} & {name for held in (self.mesh.uv_sets[source][0],) if held in self.mesh.loose}
        self._put(name, laid)

    def _flipped(self, step: MaNode) -> None:
        """Mirror the faces *step* is on, parted from the others: in the middle of what they fill,
        at its pivot, or, none of the two, where the map starts."""
        laid, get = self._map(step), self.values.get
        chosen, corners = self._corners(step)
        axis = int(self.values.number(step, "flipType"))
        if axis not in (0, 1):
            raise _Unsaid
        if get(step, "cutUV"):
            laid.cut(self.faces.rim(chosen))
        at = np.unique(laid.ids[corners])
        at = at[at >= 0]
        if len(at):
            here = laid.points[at, axis]
            about = self.values.number(step, "pivotV" if axis else "pivotU") if get(step, "usePivot") else (here.min() + here.max()) / 2
            laid.points[at, axis] = 2 * about * bool(get(step, "local")) - here
        self._put(self.named(step), laid)

    def _filled(self, step: MaNode) -> None:
        """Size the faces *step* is on, all together or each by itself, to fill the square they
        lie in, or the first one: along both axes or one, in proportion or not."""
        laid, get = self._map(step), self.values.get
        chosen, corners = self._corners(step)
        along = {0: [True, True], 1: [True, False], 2: [False, True]}[int(self.values.number(step, "normalizeDirection"))]
        if self.values.number(step, "normalizeType", 1.0) == 1.0:
            laid.cut(self.faces.rim(chosen))
            pieces = [corners]
        else:
            laid.cut(self.faces.edges[corners].tolist())
            pieces = np.split(corners, np.cumsum(self.faces.widths[chosen])[:-1])
        for piece in pieces:
            at = np.unique(laid.ids[piece])
            at = at[at >= 0]
            if not len(at):
                continue
            least, most = laid.points[at].min(axis=0), laid.points[at].max(axis=0)
            wide, middle = most - least, (least + most) / 2
            size = wide[along].max() if get(step, "preserveAspectRatio") else np.where(along, wide, 1.0)
            if not np.all(size):
                raise _Unsaid
            to = np.where(along, 0.5, middle - self._tile(np.where(along, 0.0, middle))) + (self._tile(laid.points[at].astype("f4").mean(axis=0, dtype="f8")) if get(step, "centerOnTile") else 0.0)
            laid.points[at] = (laid.points[at] - middle) / size + to
        self._put(self.named(step), laid)

    @classmethod
    def _tile(cls, point: Any) -> Any:
        """The tile of the map *point* is on, where that does not hang on how Maya rounds."""
        near = np.round(point)
        if ((point != near) & (np.abs(point - near) < cls.SAME)).any():
            raise _Unsaid
        return np.floor(point)

    # ------------------------------------------------------------------ hard edges
    def _softened(self, step: MaNode) -> None:
        """Make each edge *step* is on hard where its faces turn as far as its angle or farther, and soft
        where not; one with a single face stays, and one between two that run the same way is a matter of
        what came before (:attr:`LETS`)."""
        mesh, faces = self.mesh, self.faces
        chosen = self._chosen(step, "e", len(mesh.edges))
        if mesh.normals or (faces.met[chosen] > 2).any():
            raise _Unsaid
        flat, (beside, first) = faces.flat(self._points(step)), faces.beside
        at = np.nonzero(chosen & (faces.met == 2))[0]
        one, other = (beside[first[at] + side] for side in (0, 1))
        least = math.cos(self.values.number(step, "angle"))
        alike = faces.points[one] == faces.points[other]  # both run along it the same way
        if alike.any() and self.mesh.holds is None:
            raise _Unsaid
        turned = np.where(alike, self.mesh.holds or least > self.SAME, (flat[faces.of[one]] * flat[faces.of[other]]).sum(axis=1) <= least + self.SAME)
        for edge, hard in zip(at.tolist(), turned.tolist()):
            mesh.edges[edge] = (*mesh.edges[edge][:2], hard)

    # ------------------------------------------------------------------ which way the faces go
    def _reversed(self, step: MaNode) -> None:
        """Have the faces *step* is on go the other way, each from the corner it starts at; where
        one that does meets one that does not, the edge is hard."""
        mesh, faces = self.mesh, self.faces
        if mesh.normals or self.values.number(step, "normalMode"):
            raise _Unsaid
        chosen = self._chosen(step, "f", len(mesh.faces))
        told = chosen.tolist()
        sides = np.bincount(faces.edges[chosen[faces.of]], minlength=len(mesh.edges))

        def back(loops: Sequence[Any]) -> List[Any]:
            return [[loop[0], *loop[:0:-1]] if loop and on else loop for loop, on in zip(loops, told)]

        mesh.faces, mesh.face_edges = back(mesh.faces), [edges[::-1] if on else edges for edges, on in zip(mesh.face_edges, told)]
        for held in ("uv_sets", "color_sets"):
            setattr(mesh, held, [(name, points, back(loops)) for name, points, loops in getattr(mesh, held)])
        for edge in np.nonzero((sides > 0) & (sides < faces.met))[0].tolist():
            mesh.edges[edge] = (*mesh.edges[edge][:2], True)
        self._faces = None

    # ------------------------------------------------------------------ points
    def _shifted(self, step: MaNode) -> None:
        """Move the points of the parts *step* is on: each part (a point, an edge, a face) in axes of its
        own about its middle, then all of them about its pivot; a point of several parts goes midway
        between where each takes it."""
        number, three = self.values.number, self.values.three
        faces, kind = self.faces, self.SHIFTS[step.type]
        if any(number(step, plug, rest) != rest for plug, rest in self.ELSE.items()):
            raise _Unsaid
        points, world = self._there(step)
        chosen = self._chosen(step, kind, len({"vtx": self.mesh.points, "e": self.mesh.edges, "f": self.mesh.faces}[kind]))
        if kind == "vtx":
            at = np.nonzero(chosen)[0]
            of = np.arange(len(at))
        elif kind == "e":
            at, of = np.array(faces.ends, "i8").reshape(-1, 2)[chosen].ravel(), np.repeat(np.arange(chosen.sum()), 2)
        else:
            at, of = faces.points[chosen[faces.of]], np.repeat(np.arange(chosen.sum()), faces.widths[chosen])
        if not len(at):
            return
        size, turn = (np.eye(3), np.eye(3)) if kind == "vtx" else (np.diag(three(step, "localScale")), self._turn(three(step, "localRotate")))
        own, far = size @ turn, np.array(three(step, "localTranslate"))
        rows = points[at]
        if far.any() or not np.array_equal(own, np.eye(3)):
            axes, middles = self._axes(step, kind, points, chosen)
            rows = np.einsum("ni,nij->nj", np.einsum("nj,nij->ni", rows - middles[of], axes[of]) @ own + far, axes[of]) + middles[of]
        about = np.array(three(step, "pivot"))
        rows = (rows - about + three(step, "translate")) @ np.diag(three(step, "scale")) @ self._turn(three(step, "rotate")) + about
        met = np.bincount(at, minlength=len(points))
        out = np.column_stack([np.bincount(at, rows[:, axis], len(points)) for axis in range(3)])
        moved = met > 0
        out = (out[moved] / met[moved][:, None] - world[3, :3]) @ np.linalg.inv(world[:3, :3])
        if not np.isfinite(out).all():
            raise _Unsaid
        for point, row in zip(np.nonzero(moved)[0].tolist(), out.tolist()):
            self.mesh.points[point] = tuple(row)

    def _axes(self, step: MaNode, kind: str, points: Any, chosen: Any) -> Tuple[Any, Any]:
        """``(the axes, a row each, the middle)`` of each part *step* is on: the last of its axes the way
        it faces, the first as near to X as that allows (Z, where it faces along X), or along an edge,
        against its face where it has one alone."""
        faces, flat = self.faces, self.faces.flat(points)
        if kind == "e":
            a, b = np.array(faces.ends, "i8")[chosen].T
            (beside, first), met = faces.beside, faces.met[chosen]
            if ((met < 1) | (met > 2)).any():
                raise _Unsaid
            sides = [beside[first[chosen] + side] for side in (0, met - 1)]
            with_it, other = (faces.points[side] == a for side in sides)
            if ((met == 2) & (with_it == other)).any():  # two faces that face apart
                raise _Unsaid
            along = unit(points[b] - points[a]) * np.where((met == 1) & with_it, -1.0, 1.0)[:, None]
            up = sum(flat[faces.of[side]] for side in sides)
            up = self._way(up - along * (up * along).sum(axis=1, keepdims=True))
            start = int(self.values.number(step, "localCenter"))
            middles = (points[a] + points[b]) / 2 if not start else points[a if start == 1 else b]
        else:
            if kind == "vtx":
                if self.mesh.normals:
                    raise _Unsaid
                corners = points[faces.points]
                out, back = (unit(points[faces.points[way]] - corners) for way in (faces.after, faces.before))
                wide = np.arccos(np.clip((out * back).sum(axis=1), -1.0, 1.0))[:, None] * flat[faces.of]
                up = self._way(np.column_stack([np.bincount(faces.points, wide[:, axis], len(points)) for axis in range(3)])[chosen])
                middles = points[chosen]
            else:
                corners = chosen[faces.of]
                here, there = points[faces.points[corners]], points[faces.points[faces.after[corners]]]
                long, of = np.linalg.norm(there - here, axis=1), faces.of[corners]
                around = [np.bincount(of, long * held, len(chosen))[chosen] for held in (*((here + there) / 2).T, np.ones(len(of)))]
                up, middles = flat[chosen], np.column_stack(around[:3]) / around[3][:, None]
            level = np.abs(up[:, :1]) < self.ALONG_X
            along = unit(np.where(level, np.array([1.0, 0.0, 0.0]) - up * up[:, :1], np.array([0.0, 0.0, 1.0])))
        return np.stack([along, np.cross(up, along), up], axis=1), middles

    @classmethod
    def _way(cls, rows: Any) -> Any:
        """:func:`unit` of the ways some faces go, added up: where they cancel out, what is left is how
        Maya rounds."""
        if (np.linalg.norm(rows, axis=1) < cls.SAME).any():
            raise _Unsaid
        return unit(rows)

    # ------------------------------------------------------------------ projections
    def _points(self, step: MaNode) -> Any:
        """Where the points of the mesh stand as *step* sees them."""
        return self._there(step)[0].astype("f4").astype("f8")

    def _there(self, step: MaNode) -> Tuple[Any, Any]:
        """``(where the points of the mesh stand in the space *step* works in, that space)``."""
        if self.mesh.first is not None:
            raise _Unsaid  # something bends it before, which a file says nothing of
        points = np.array([p[:3] for p in self.mesh.points], "f8").reshape(-1, 3)
        m = np.reshape(self.values.matrix(step, "inputMatrix"), (4, 4)) if self.values.get(step, "worldSpace") else np.eye(4)
        return points @ m[:3, :3] + m[3, :3], m

    @staticmethod
    def _turn(angles: Sequence[float]) -> Any:
        return np.reshape(MaMatrix.rotation(tuple(angles)), (4, 4))[:3, :3]

    def _projected(self, step: MaNode) -> None:
        """Lay the faces *step* is on by where their points stand from its center: on a plane by how
        far, round an axis by the angle, up a sphere by the height's; then its image is sized
        and turned."""
        number, name, mesh = self.values.number, self.named(step), self.mesh
        if not name or number(step, "isPerspective") or number(step, "useOldPolyProjection"):
            raise _Unsaid
        chosen, corners = self._corners(step)
        at = self._at(name)
        if not chosen.all() and mesh.unsure_of(name):
            raise _Unsaid
        laid = _Map(self.faces, *(mesh.uv_sets[at][1:] if at is not None and not chosen.all() else ()))
        points = self._points(step)
        x, y, z = self.values.three(step, "rotate")
        turn = self._turn((x, y - (step.type != "polyPlanarProj") * self.NUDGE, z))
        points = (points - np.array(self.values.three(step, "projectionCenter"), "f4")) @ turn.T
        sizes = [number(step, "projectionWidth" if step.type == "polyPlanarProj" else "projectionHorizontalSweep", 1.0)]
        sizes.append(number(step, "projectionVerticalSweep" if step.type == "polySphProj" else "projectionHeight", 1.0))
        if not all(sizes):
            raise _Unsaid
        raw, over = points[self.faces.points[corners]], np.zeros(len(corners), bool)
        if step.type == "polyPlanarProj":
            raw = raw[:, :2]
        else:
            raw, on = self._around(raw, step.type == "polySphProj")
            over = self._seam(raw[:, 0], on, chosen)
            raw[over, 0] += 2 * math.pi
            sizes = [math.radians(sizes[0]), math.radians(sizes[1]) if step.type == "polySphProj" else sizes[1]]
        laid.lay(corners, self.faces.points[corners])
        laid.part(corners[over])
        image = np.array([number(step, "imageScaleU", 1.0), number(step, "imageScaleV", 1.0)])
        center = [number(step, "imageCenterX", 0.5), number(step, "imageCenterY", 0.5)]
        laid.points[laid.ids[corners]] = self._turned(raw / sizes * image, number(step, "rotationAngle")) + center
        if chosen.all():
            self._clear(name)
        if over.any():
            self.mesh.loose.add(name)
        self._put(name, laid)

    @classmethod
    def _around(cls, points: Any, ball: bool) -> Tuple[Any, Any]:
        """``(how far round the Y axis and how high each of *points* stands, whether on the axis
        itself)``: up a *ball*, by its angle over the equator; on the axis, as far round as not at all."""
        x, y, z = points.T
        far = np.hypot(x, z)
        on = np.maximum(np.abs(x), np.abs(z)) < cls.ON_AXIS
        return np.column_stack([np.where(on, 0.0, np.arctan2(x, z)), np.arctan2(y, far) if ball else y]), on

    def _seam(self, angles: Any, on: Any, chosen: Any) -> Any:
        """Which of the corners of the faces *chosen*, by how far round each stands and whether *on*
        the axis, belong a whole turn on: a face that the seam runs through lies on one side of it,
        the upper one. Of the two sides that its first edge to cross it parts, that of its lower end
        goes; the corners change sides at each edge that crosses, one along the axis among them, and
        those on the axis stay."""
        widths, out = self.faces.widths[chosen], np.zeros(len(angles), bool)
        starts = np.cumsum(widths) - widths
        at, first, width = np.arange(len(angles)), np.repeat(starts, widths), np.repeat(widths, widths)
        after = first + (at - first + 1) % width
        turned = np.abs(angles[after] - angles)
        if ((np.abs(turned - math.pi) < self.SAME) & (np.abs(turned - math.pi) > self.EXACT) & ~(on | on[after])).any():
            raise _Unsaid  # an edge right through the axis, on a mesh that is turned: how Maya rounds decides
        over = (turned > math.pi + self.SAME) | (on & on[after])
        for start, wide in {(int(first[c]), int(width[c])) for c in np.nonzero(over)[0]}:
            here, still, crossed = (held[start : start + wide] for held in (angles, on, over))
            to = int(np.argmax(crossed))
            sides = np.roll(np.cumsum(np.roll(crossed, -to)) % 2, to + 1)
            sides[to] = 0
            out[start : start + wide] = ((sides == 1) == (here[(to + 1) % wide] <= here[to])) & ~still
        return out

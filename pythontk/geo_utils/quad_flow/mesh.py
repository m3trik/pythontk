# !/usr/bin/python
# coding=utf-8
"""A mesh of quads, read: its tubes, its panels and the edge lines through its crossings."""

from collections import defaultdict
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from pythontk.geo_utils.quad_flow.loops import LoopGeometry
from pythontk.math_utils._math_utils import MathUtils

Edge = Tuple[int, int]


class QuadTube(NamedTuple):
    """A run of closed edge loops, joined one to one."""

    #: Vertex ids, ``(loops, sides)``: column *j* is one lengthwise edge run.
    rings: np.ndarray
    #: Whether the last loop joins the first (a torus).
    closed: bool
    #: Whether the first and the last loop join faces beyond the tube, so must stay.
    joined: Tuple[bool, bool]
    #: The center vertex of the triangle fan closing each end, if one does.
    poles: Tuple[Optional[int], Optional[int]]
    #: The faces it is made of, caps included.
    faces: Set[int]


class QuadPanel(NamedTuple):
    """A grid of open rows and columns."""

    #: Vertex ids, ``(rows, columns)``.
    grid: np.ndarray
    faces: Set[int]


class QuadMesh(LoopGeometry):
    """The tubes and panels of a mesh, and the surface about each of its vertices.

    Parameters: as :class:`~pythontk.geo_utils.quad_flow.flow.QuadFlow` states them, and

        lines: Edges no quad was cut along (seams, splits): the triangles on either side are read apart.
    """

    #: How far a corner of the quad two triangles make may be from square, in degrees.
    _SQUARE = 75.0
    #: What tells a patch of cut quads from a mesh made of triangles (a scan, a reduction): the
    #: least share of its vertices the quads leave with four edges; how far from square the worst
    #: corner of its middle quad may be, in degrees; and the share from which that is no matter
    #: (quads that a twist or a shear leans).
    _REGULAR, _SKEW, _WHOLE = 0.75, 20.0, 0.95
    #: How far off flat, or off straight, still reads as it, in degrees.
    _FLAT = 1.0

    def __init__(
        self,
        points: Sequence[Sequence[float]],
        faces: Sequence[Sequence[int]],
        region: Optional[Iterable[int]] = None,
        vertices: Optional[Iterable[int]] = None,
        lines: Iterable[Sequence[int]] = (),
    ):
        self._apart = {self._edge(int(a), int(b)) for a, b in lines}
        self.points = np.asarray(points, dtype=float).reshape(-1, 3)
        self.faces = [tuple(int(v) for v in f) for f in faces]
        self.free: Optional[Set[int]] = None
        if vertices is not None:
            self.free = {int(v) for v in vertices}
            region = [
                i for i, f in enumerate(self.faces) if not self.free.isdisjoint(f)
            ]
        self.region = frozenset(
            range(len(self.faces)) if region is None else (int(f) for f in region)
        )
        #: The faces as they are read: two triangles that one quad was cut into are that quad.
        self._cells, self._made_of = self._paired()
        self._asked = frozenset(
            i for i, made in enumerate(self._made_of) if made[0] in self.region
        )
        self._quads = {
            i
            for i in self._asked
            if len(self._cells[i]) == 4 and len(set(self._cells[i])) == 4
        }
        #: Every face of the mesh at each edge, asked for or not: what an end joins.
        self._at_edge: Dict[Edge, List[int]] = defaultdict(list)
        #: Every face of the mesh at each vertex.
        self._at_vertex: Dict[int, List[int]] = defaultdict(list)
        for i, face in enumerate(self._cells):
            for v in set(face):
                self._at_vertex[v].append(i)
            for a, b in zip(face, face[1:] + face[:1]):
                self._at_edge[self._edge(a, b)].append(i)
        self._facings: Optional[np.ndarray] = None
        self._seen: Optional[np.ndarray] = None
        self._read: Optional[Tuple[List[QuadTube], List[QuadPanel]]] = None

    @property
    def tubes(self) -> List[QuadTube]:
        """The region's tubes."""
        return [t._replace(faces=self._given(t.faces)) for t in self._shapes()[0]]

    @property
    def panels(self) -> List[QuadPanel]:
        """The region's panels: what is left once the tubes are read."""
        return [p._replace(faces=self._given(p.faces)) for p in self._shapes()[1]]

    @property
    def _normals(self) -> np.ndarray:
        """The unit normal of each face as read, where the mesh stood."""
        if self._facings is None:
            self._facings = self._facing(self.points, self._cells)
        return self._facings

    @property
    def _looks(self) -> np.ndarray:
        """The way each vertex is looked at (:meth:`_views`), where the mesh stood."""
        if self._seen is None:
            self._seen = self._views(self.points, self._normals)
        return self._seen

    def _given(self, cells: Iterable[int]) -> Set[int]:
        """The faces, as they were given, that *cells* are made of."""
        return {f for cell in cells for f in self._made_of[cell]}

    @staticmethod
    def _facing(x: np.ndarray, faces: Sequence[Sequence[int]]) -> np.ndarray:
        """Each face's unit normal, by the area it bounds."""
        out = np.zeros((len(faces), 3))
        sizes: Dict[int, List[int]] = defaultdict(list)
        for i, face in enumerate(faces):
            sizes[len(face)].append(i)
        for size, rows in sizes.items():
            if size < 3:
                continue
            ring = x[np.array([faces[i] for i in rows])]
            ring = ring - ring.mean(1, keepdims=True)
            out[rows] = LoopGeometry._crosses(ring, np.roll(ring, -1, axis=1)).sum(1)
        return out / np.maximum(np.linalg.norm(out, axis=1), 1e-300)[:, None]

    def _paired(self) -> Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]:
        """``(faces, the given ones each is made of)``, with each two triangles that one quad was
        cut into read as that quad. Two that touch no other triangle are; in a patch of them the
        squarest pairs come first, and stand only where they make up a mesh of quads."""
        threes = [
            i for i in self.region if len(set(self.faces[i])) == len(self.faces[i]) == 3
        ]
        alone = self.faces, [(i,) for i in range(len(self.faces))]
        if len(threes) < 2:
            return alone
        uses: Dict[Edge, List[int]] = defaultdict(list)
        for i, face in enumerate(self.faces):
            for a, b in zip(face, face[1:] + face[:1]):
                uses[self._edge(a, b)].append(i)
        among = set(threes)
        shared = [
            (e, fs)
            for e, fs in uses.items()
            if len(fs) == 2 and among.issuperset(fs) and e not in self._apart
        ]
        if not shared:
            return alone
        normals = self._facing(self.points, self.faces)
        found = []
        for (a, b), (i, j) in shared:
            face = self.faces[i]
            k = next(k for k in range(3) if face[k] not in (a, b))
            tip, on, back = face[k], face[(k + 1) % 3], face[(k + 2) % 3]
            other = self.faces[j]
            far = next(v for v in other if v not in (a, b))
            if far == tip or other[(other.index(far) + 1) % 3] != back:
                continue  # one triangle twice, or wound the other way
            quad = (tip, on, far, back)
            x = self.points[list(quad)]
            corners = [
                self._angle(
                    self._unit(x[c - 1] - x[c]), self._unit(x[(c + 1) % 4] - x[c])
                )
                for c in range(4)
            ]
            off = max(abs(corner - 90) for corner in corners)
            fold = self._angle(normals[i], normals[j])
            if off < self._SQUARE and fold < self._HARD:
                found.append((off + fold, off, i, j, quad))
        patch = dict(
            zip(threes, threes)
        )  # each triangle's patch, by any one of its triangles

        def root(i):
            while patch[i] != i:
                patch[i] = patch[patch[i]]
                i = patch[i]
            return i

        for _edge, (i, j) in shared:
            patch[root(i)] = root(j)
        mates: Dict[int, Tuple[int, Tuple[int, ...]]] = {}
        skews: Dict[int, float] = {}
        for _cost, off, i, j, quad in sorted(found):
            if i not in mates and j not in mates:
                mates[i], mates[j] = (j, quad), (i, quad)
                skews[i] = skews[j] = off
        self._part_fans(mates, skews, uses)
        members: Dict[int, List[int]] = defaultdict(list)
        for i in threes:
            members[root(i)].append(i)
        degrees: Dict[int, int] = defaultdict(int)
        border = set()
        for edge, fs in uses.items():
            for v in edge:
                degrees[v] += 1
            if len(fs) == 1 or not among.issuperset(fs) or edge in self._apart:  # open, or on a face that is no triangle
                border.update(edge)
        for patched in members.values():
            if len(patched) == 2:
                continue  # one quad's two halves, among other faces
            paired = [i for i in patched if i in mates]
            ends = defaultdict(int)
            for i in paired:
                if i < mates[i][0]:
                    for v in set(self.faces[i]) & set(self.faces[mates[i][0]]):
                        ends[v] += 1
            inside = {v for i in patched for v in self.faces[i]} - border
            if inside:
                whole = sum(degrees[v] - ends[v] == 4 for v in inside) / len(inside)
            else:
                whole = len(paired) / len(patched)
            skew = float(np.median([skews[i] for i in paired])) if paired else 0.0
            sheared = skew > self._SKEW and whole < self._WHOLE
            if whole < self._REGULAR or sheared or (not inside and self._one_face(patched, normals)):
                for i in paired:
                    del mates[i]
        cells, made = [], []
        for i, face in enumerate(self.faces):
            if i not in mates:
                cells.append(face)
                made.append((i,))
            elif i < mates[i][0]:
                cells.append(mates[i][1])
                made.append((i, mates[i][0]))
        return cells, made

    def _one_face(self, patched: Sequence[int], normals: np.ndarray) -> bool:
        """Whether the triangles *patched*, none of whose vertices is inside them, are one face cut up that a
        line they are read apart by goes about: a tube's cap, split off its wall. It is flat, and bulges at
        more than four corners, where a strip of quads runs straight or bends one way."""
        if not self._apart:
            return False
        turns: Dict[int, float] = defaultdict(float)
        sides: Set[Edge] = set()
        for i in patched:
            face = self.faces[i]
            for k, v in enumerate(face):
                before, after = (self._unit(self.points[face[(k + step) % 3]] - self.points[v]) for step in (-1, 1))
                turns[v] += self._angle(before, after)
                sides.add(self._edge(v, face[(k + 1) % 3]))
        if len(turns) != len(patched) + 2 or self._apart.isdisjoint(sides):
            return False
        if any(self._angle(normals[i], normals[patched[0]]) > self._FLAT for i in patched):
            return False
        bulges = sum(turn < 180.0 - self._FLAT for turn in turns.values())
        return bulges > 4 and max(turns.values()) <= 180.0 + self._FLAT

    def _part_fans(self, mates, skews, uses) -> None:
        """Take out of *mates* the triangles of each fan about one vertex (a tube's cap): two of them
        side by side make a kite, which four edges meet at the wrong way."""
        at: Dict[int, List[int]] = defaultdict(list)
        for i, face in enumerate(self.faces):
            for v in face:
                at[v].append(i)
        for v, around in at.items():
            paired = [i for i in around if i in mates]
            if len(around) < 5 or not paired or any(len(self.faces[i]) != 3 for i in around):
                continue
            if any(v not in self.faces[mates[i][0]] for i in paired):
                continue  # one quad at least is cut the other way: no fan
            if len(paired) == len(around) == 8 and max(skews[i] for i in paired) <= self._SKEW:
                continue  # four quads, each cut to the corner they share
            spokes = {self._edge(v, w) for i in around for w in self.faces[i] if w != v}
            if self._apart.isdisjoint(spokes) and all(len(uses[spoke]) == 2 for spoke in spokes):
                for i in paired:
                    del mates[i], skews[i]

    def _shapes(self) -> Tuple[List[QuadTube], List[QuadPanel]]:
        if self._read is None:
            tubes = self._find_tubes()
            taken = set().union(*(t.faces for t in tubes)) if tubes else set()
            self._read = tubes, self._find_panels(self._quads - taken)
        return self._read

    @staticmethod
    def _edge(a: int, b: int) -> Edge:
        return (a, b) if a < b else (b, a)

    def _table(self, quads: Set[int]):
        """``(edge -> its quads, vertex -> its edges, vertex -> how many quads)`` of *quads*."""
        at_edge: Dict[Edge, List[int]] = defaultdict(list)
        edges_at: Dict[int, Set[Edge]] = defaultdict(set)
        count: Dict[int, int] = defaultdict(int)
        for q in sorted(quads):
            face = self._cells[q]
            for a, b in zip(face, face[1:] + face[:1]):
                edge = self._edge(a, b)
                at_edge[edge].append(q)
                edges_at[a].add(edge)
                edges_at[b].add(edge)
                count[a] += 1
        return at_edge, edges_at, count

    @staticmethod
    def _onward(vertex: int, edge: Edge, table) -> Optional[Edge]:
        """The edge an edge loop leaves *vertex* by, having come in by *edge*; None where it ends
        (a pole, a corner, a border met head on)."""
        at_edge, edges_at, count = table
        edges = edges_at[vertex]
        if len(at_edge[edge]) == 1:  # along a border
            if count[vertex] != 2 or len(edges) != 3:
                return None
            on = [e for e in edges if e != edge and len(at_edge[e]) == 1]
        else:
            if count[vertex] != 4 or len(edges) != 4:
                return None
            beside = set(at_edge[edge])
            on = [e for e in edges if e != edge and beside.isdisjoint(at_edge[e])]
        return on[0] if len(on) == 1 else None

    def _closed_loops(self, table) -> List[List[int]]:
        """Every edge loop of the table that closes on itself, the shortest first."""
        loops = []
        seen: Set[Edge] = set()
        for start in table[0]:
            if start in seen:
                continue
            walked, path, edge, vertex = [start], [start[0]], start, start[1]
            while True:
                edge = self._onward(vertex, edge, table)
                if edge is None or edge == start or edge in seen:
                    break
                walked.append(edge)
                path.append(vertex)
                vertex = edge[0] if edge[1] == vertex else edge[1]
            seen.update(walked)
            if edge == start and len(path) >= 3 and len(set(path)) == len(path):
                loops.append(path)

        def length(loop):
            ring = self.points[loop]
            return float(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).sum())

        sizes = [length(loop) for loop in loops]
        fine = max(sizes, default=0.0) * 1e-6 or 1.0
        order = sorted(
            range(len(loops)), key=lambda i: (round(sizes[i] / fine), min(loops[i]))
        )
        return [loops[i] for i in order]

    def _across(self, ring: List[int], quad: int, at_edge, *taken: Set[int]):
        """``(next loop, quads crossed)`` from *ring* over the side *quad* lies on, vertex for
        vertex; None where quads in none of *taken* do not run all the way round."""
        out: List[int] = []
        quads: Dict[int, None] = {}
        ahead = None
        for j, a in enumerate(ring):
            b = ring[(j + 1) % len(ring)]
            if j:
                beside = [
                    q for q in at_edge[self._edge(a, b)] if ahead in self._cells[q]
                ]
                if len(beside) != 1:
                    return None
                quad = beside[0]
            if quad in quads or any(quad in used for used in taken):
                return None
            face = self._cells[quad]
            i = face.index(a)
            step = 1 if face[(i + 1) % 4] == b else -1
            over_a, over_b = face[(i - step) % 4], face[(i + 2 * step) % 4]
            if j and over_a != ahead:
                return None
            out.append(over_a)
            quads[quad] = None
            ahead = over_b
        if (
            ahead != out[0]
            or len(set(out)) != len(out)
            or not set(out).isdisjoint(ring)
        ):
            return None
        return out, list(quads)

    def _find_tubes(self) -> List[QuadTube]:
        table = self._table(self._quads)
        at_edge = table[0]
        taken: Set[int] = set()
        passed: Set[Edge] = (
            set()
        )  # the loops of the runs that are no tube: each is read once
        tubes = []
        for seed in self._closed_loops(table):
            first = self._edge(seed[0], seed[1])
            if first in passed:
                continue
            sides = [q for q in at_edge[first] if q not in taken]
            if not sides:
                continue
            rings, faces, held, closed = [seed], set(), set(seed), False
            for side in sides:
                ring, quad = rings[-1], side
                while quad is not None and quad not in faces:
                    crossed = self._across(ring, quad, at_edge, taken, faces)
                    if crossed is None:
                        break
                    ring, quads = crossed
                    if ring == rings[0] and len(rings) > 2:
                        faces.update(quads)
                        closed = True
                        break
                    if not held.isdisjoint(ring):
                        break
                    faces.update(quads)
                    held.update(ring)
                    rings.append(ring)
                    on = [
                        q
                        for q in at_edge[self._edge(ring[0], ring[1])]
                        if q != quads[0]
                    ]
                    quad = on[0] if len(on) == 1 else None
                rings.reverse()  # the other side goes on from the seed
                if closed:
                    break
            if len(rings) < 2 or not self._is_tubular(rings, closed):
                passed.update(
                    self._edge(a, b) for r in rings for a, b in zip(r, r[1:] + r[:1])
                )
                continue
            taken |= faces
            rings = self._oriented(np.array(rings), closed).tolist()
            ends = (
                [(False, None, set())] * 2
                if closed
                else [
                    self._end(rings[0], rings[1], faces),
                    self._end(rings[-1], rings[-2], faces),
                ]
            )
            tubes.append(
                QuadTube(
                    np.array(rings),
                    closed,
                    (ends[0][0], ends[1][0]),
                    (ends[0][1], ends[1][1]),
                    faces | ends[0][2] | ends[1][2],
                )
            )
        return tubes

    @staticmethod
    def _oriented(grid: np.ndarray, closed: bool) -> np.ndarray:
        """The loops *grid* in the order their vertices have in the mesh, so that nothing turns on
        which face they were read from."""
        if closed:
            grid = np.roll(grid, -int(grid.min(1).argmin()), axis=0)
            if grid[1].min() > grid[-1].min():
                grid = np.roll(grid[::-1], 1, axis=0)
        elif grid[0].min() > grid[-1].min():
            grid = grid[::-1]
        grid = np.roll(grid, -int(grid[0].argmin()), axis=1)
        return grid if grid[0, 1] < grid[0, -1] else np.roll(grid[:, ::-1], 1, axis=1)

    def _is_tubular(self, rings: List[List[int]], closed: bool) -> bool:
        """Whether loops stand one behind the other for at least half their run, rather than one
        inside the other (the loops round a hole in a plate have no path to stand square to)."""
        lengths, walls = self._bands(self.points[np.array(rings)], closed)
        return bool(lengths[walls].sum() >= lengths.sum() / 2 > 0)

    def _end(self, ring: List[int], inner: List[int], faces: Set[int]):
        """``(joined, pole, cap faces)`` of a tube's end: an open end and one closed by nothing
        but its own loop (an n-gon, or a fan about one vertex) are free to turn."""
        own = set(ring)
        beyond: Set[int] = set()
        for a, b in zip(ring, ring[1:] + ring[:1]):
            beyond.update(f for f in self._at_edge[self._edge(a, b)] if f not in faces)
        extra = (
            set().union(*(set(self._cells[f]) for f in beyond)) - own
            if beyond
            else set()
        )
        if beyond and not extra:  # an n-gon in triangles has some that touch the loop at their corners alone
            beyond.update(f for v in ring for f in self._at_vertex[v] if f not in faces and own.issuperset(self._cells[f]))
        if not beyond.issubset(self._asked):
            return True, None, set()  # faces not asked for: a border, which stays
        if not extra:
            return False, None, beyond
        if len(extra) == 1 and len(beyond) == len(ring) and not extra & set(inner):
            pole = extra.pop()
            touching = {f for f in beyond if pole in self._cells[f]}
            if len(touching) == len(ring) == len(self._at_vertex[pole]):
                return False, pole, beyond
        return True, None, set()

    def _find_panels(self, quads: Set[int]) -> List[QuadPanel]:
        """The grids of *quads*, parted along the lines that run out of every pole and inner corner."""
        table = self._table(quads)
        at_edge, edges_at, count = table
        cuts: Set[Edge] = set()
        for vertex, edges in edges_at.items():
            border = any(len(at_edge[e]) != 2 for e in edges)
            shape = (count[vertex], len(edges))
            if shape in ((1, 2), (2, 3)) if border else shape == (4, 4):
                continue
            for edge in edges:
                at = vertex
                while edge is not None and len(at_edge[edge]) == 2 and edge not in cuts:
                    cuts.add(edge)
                    at = edge[0] if edge[1] == at else edge[1]
                    edge = self._onward(at, edge, table)
        panels = []
        left = set(quads)
        while left:
            seed = min(left)
            left.discard(seed)
            corners = dict(zip(self._cells[seed], ((0, 0), (0, 1), (1, 1), (1, 0))))
            members, queue, regular = {seed}, [(seed, corners)], True
            places = dict(corners)
            while queue:
                quad, at = queue.pop()
                face = self._cells[quad]
                for i in range(4):
                    a, b, over_b, over_a = (face[(i + k) % 4] for k in range(4))
                    edge = self._edge(a, b)
                    if edge in cuts or len(at_edge[edge]) != 2:
                        continue
                    other = next((q for q in at_edge[edge] if q != quad), None)
                    if other is None or other in members:
                        continue
                    members.add(other)
                    left.discard(other)
                    step = (at[a][0] - at[over_a][0], at[a][1] - at[over_a][1])
                    nearby = self._cells[other]
                    k = nearby.index(a)
                    way = 1 if nearby[(k + 1) % 4] == b else -1
                    found = {
                        a: at[a],
                        b: at[b],
                        nearby[(k - way) % 4]: (at[a][0] + step[0], at[a][1] + step[1]),
                        nearby[(k + 2 * way) % 4]: (
                            at[b][0] + step[0],
                            at[b][1] + step[1],
                        ),
                    }
                    regular &= all(
                        places.setdefault(v, p) == p for v, p in found.items()
                    )
                    queue.append((other, found))
            low = [min(p[k] for p in places.values()) for k in (0, 1)]
            rows, columns = (
                max(p[k] for p in places.values()) - low[k] + 1 for k in (0, 1)
            )
            if (
                not regular
                or len(places) != rows * columns
                or len(members) != (rows - 1) * (columns - 1)
                or len(set(places.values())) != len(places)
            ):
                continue
            grid = np.empty((rows, columns), dtype=int)
            for vertex, (i, j) in places.items():
                grid[i - low[0], j - low[1]] = vertex
            # As for a tube's loops: the same whichever face it was read from.
            at = np.unravel_index(grid[[0, 0, -1, -1], [0, -1, 0, -1]].argmin(), (2, 2))
            grid = grid[:: -1 if at[0] else 1, :: -1 if at[1] else 1]
            grid = grid if grid[0, -1] < grid[-1, 0] else grid.T
            panels.append(QuadPanel(grid, members))
        return panels

    def _lines(self) -> Dict[int, List[Tuple[int, int, int]]]:
        """The two edge lines through each vertex where four edges and four faces meet, ``(from,
        vertex, to)`` each: none at a pole or a border, or among triangles."""
        around: Dict[int, List[int]] = defaultdict(list)
        for a, b in self._at_edge:
            around[a].append(b)
            around[b].append(a)
        lines = {}
        for v, ends in around.items():
            cells = [set(self._at_edge[self._edge(v, w)]) for w in ends]
            if (
                len(ends) == len(self._at_vertex[v]) == 4
                and all(len(c) == 2 for c in cells)
                and sum(len(self._cells[c]) > 3 for c in self._at_vertex[v]) >= 2
            ):
                over = [k for k in (1, 2, 3) if cells[0].isdisjoint(cells[k])]
                if len(over) == 1:
                    rest = [k for k in (1, 2, 3) if k != over[0]]
                    lines[v] = [
                        (ends[0], v, ends[over[0]]),
                        (ends[rest[0]], v, ends[rest[1]]),
                    ]
        return lines

    def _stays(self, vertex: int, faces: Set[int]) -> bool:
        """Whether *vertex* of a shape made of *faces* must stay: it is not free to move, or a face
        beyond the shape stands on it."""
        if self.free is not None and vertex not in self.free:
            return True
        return not faces.issuperset(self._at_vertex[vertex])

    def _views(self, x: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """The way each vertex is looked at to tell sideways from up: its normal, evened with those
        around it, so that a line over a small relief is read as the one beside it is."""
        out = np.zeros_like(x)
        for v, cells in self._at_vertex.items():
            out[v] = normals[cells].sum(0)
        pairs = np.array(list(self._at_edge))
        for _ in range(2):
            out /= np.maximum(np.linalg.norm(out, axis=1), 1e-300)[:, None]
            wide = out.copy()
            np.add.at(wide, pairs[:, 0], out[pairs[:, 1]])
            np.add.at(wide, pairs[:, 1], out[pairs[:, 0]])
            out = wide
        return out / np.maximum(np.linalg.norm(out, axis=1), 1e-300)[:, None]

    def _surface_near(self, x: np.ndarray, vertices: Sequence[int]) -> np.ndarray:
        """The triangles about each of *vertices*, ``(vertices, triangles, 3, 3)``: those of its
        faces and of the faces round them. A short row repeats its first."""
        cut: Dict[int, List[Tuple[int, int, int]]] = {}
        rows = []
        for v in vertices:
            cells = {
                c
                for near in self._at_vertex[v]
                for w in self._cells[near]
                for c in self._at_vertex[w]
            }
            row = []
            for cell in self._at_vertex[v] + sorted(
                cells.difference(self._at_vertex[v])
            ):
                if cell not in cut:
                    cut[cell] = [
                        (face[0], face[k], face[k + 1])
                        for face in (
                            self._from_corner(x, self.faces[i])
                            for i in self._made_of[cell]
                        )
                        for k in range(1, len(face) - 1)
                    ]
                row += cut[cell]
            rows.append(row)
        most = max(map(len, rows))
        return x[np.array([row + row[:1] * (most - len(row)) for row in rows])]

    @staticmethod
    def _from_corner(x: np.ndarray, face: Sequence[int]) -> Sequence[int]:
        """*face* from the corner its triangles fan out of, whichever it was given from: a quad's
        shorter diagonal, else its first vertex in the mesh."""
        k = min(range(len(face)), key=face.__getitem__)
        face = face[k:] + face[:k]
        if len(face) == 4:
            one, other = (np.linalg.norm(x[face[i]] - x[face[i + 2]]) for i in (0, 1))
            if other < one * (1 - 1e-6):
                return face[1:] + face[:1]
        return face

    def _corners_at(self, vertices: Sequence[int]) -> np.ndarray:
        """``(before, corner, after, face)`` of every corner of the faces about *vertices*."""
        cells = sorted({cell for v in vertices for cell in self._at_vertex[v]})
        return np.array(
            [
                (face[k - 1], face[k], face[(k + 1) % len(face)], cell)
                for cell in cells
                for face in (self._cells[cell],)
                for k in range(len(face))
            ]
        )

    @classmethod
    def _hold_faces(cls, out, start, normals, corners, moving, before) -> None:
        """Put back the vertices of *out*, *moving* from *before*, whose step turned over a face,
        or a corner of one, that was not in *start*. *normals* are the faces' there."""
        a, v, c, cell = corners.T
        rows = np.unique(cell, return_inverse=True)[1]

        def upright(x):
            sizes = np.einsum(
                "ij,ij->i", cls._crosses(x[c] - x[v], x[a] - x[v]), normals[cell]
            )
            return sizes > 0, np.bincount(rows, sizes)[rows] > 0

        sound = upright(start)
        row = np.full(len(out), -1)
        row[moving] = np.arange(len(moving))
        for _ in range(8):
            turned, over = (was & ~now for was, now in zip(sound, upright(out)))
            back = np.unique(np.concatenate([corners[turned][:, :3].ravel(), v[over]]))
            back = back[row[back] >= 0]
            back = back[(out[back] != before[row[back]]).any(1)]
            if not len(back):
                break
            out[back] = before[row[back]]

    @staticmethod
    def _nearest_on(x: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """The point nearest each of *x* on its own triangles, ``(points, triangles, 3, 3)``."""
        weights = MathUtils._triangle_weights(
            x[:, None], *(corners[:, :, k] for k in range(3))
        )
        spots = (weights[..., None] * corners).sum(2)
        best = np.linalg.norm(spots - x[:, None], axis=2).argmin(1)
        return spots[np.arange(len(x)), best]

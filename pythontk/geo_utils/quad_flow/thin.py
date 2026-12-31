# !/usr/bin/python
# coding=utf-8
"""``QuadThin``: a mesh's tubes with fewer loops and fewer sides, whatever stays where it was."""

from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from pythontk.geo_utils.quad_flow.mesh import Edge, QuadMesh, QuadTube


class ThinForm(NamedTuple):
    """A mesh with its tubes made lighter (:meth:`QuadThin.forms`)."""

    #: The edges to dissolve, and with them each vertex they leave between two edges. Those of
    #: the mesh as given: a quad cut into triangles has its cut among them.
    edges: List[Edge]
    #: What is left, in triangles, by the vertex ids of the mesh as given.
    triangles: np.ndarray
    #: The furthest a vertex that goes stood from the lines that stay, or what is drawn there slips.
    strays: float
    #: How many of the triangles are of no tube, and as they were.
    rest: int = 0


class _Lines(NamedTuple):
    """A tube's vertices as lines, all of which lose the same rows, and what is drawn along either side of each."""

    #: ``(rows, lines, 3)``.
    x: np.ndarray
    #: What is drawn, each as its values where a quad begins and where it ends, ``(rows, sides of lines, channels)``,
    #: the line each side is on, and how far a value off by 1 counts (``None``: a picture, by how far it slips).
    drawn: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[float]]] = ()

    def only(self, stay: np.ndarray) -> "_Lines":
        """The lines *stay* alone."""
        drawn = []
        for begin, end, on, reach in self.drawn:
            kept = np.isin(on, stay)
            drawn.append((begin[:, kept], end[:, kept], np.searchsorted(stay, on[kept]), reach))
        return _Lines(self.x[:, stay], drawn)

    def away(self, a: int, b: int) -> np.ndarray:
        """How far each row between *a* and *b* (which may run on past the last) is from the lines between
        those two, by the furthest of its vertices or of what is drawn there."""
        rows = len(self.x)
        start, run = self.x[a % rows], self.x[b % rows] - self.x[a % rows]
        between = self.x[np.arange(a + 1, b) % rows]
        length = np.maximum((run * run).sum(-1), 1e-300)
        share = np.clip(((between - start) * run).sum(-1) / length, 0.0, 1.0)
        away = np.linalg.norm(between - start - share[..., None] * run, axis=-1).max(-1)
        steps = np.linalg.norm(np.diff(self.x[np.arange(a, b + 1) % rows], axis=0), axis=-1).sum(0)
        for begin, end, on, reach in self.drawn:
            quads = np.arange(a, b) % rows
            first, last = begin[quads[0]], end[quads[-1]]
            off = np.linalg.norm(begin[quads[1:]] - first - share[:, on, None] * (last - first), axis=-1)
            if reach is None:
                run = np.linalg.norm(end[quads] - begin[quads], axis=-1).sum(0)
                off = off * np.where(run > 1e-5, steps[on] / np.maximum(run, 1e-5), 0.0)
            else:
                off = off * reach
            away = np.maximum(away, np.nan_to_num(off).max(-1, initial=0.0))
        return away

    def off(self, stay: np.ndarray, closed: bool) -> float:
        """How far the furthest row that goes stands from the lines between those that *stay*."""
        ends = stay.tolist()
        runs = zip(ends, ends[1:] + ([ends[0] + len(self.x)] if closed else []))
        return max((float(self.away(a, b).max()) for a, b in runs if b - a > 1), default=0.0)


class QuadThin(QuadMesh):
    """The tubes of a mesh made lighter by whole loops and whole sides.

    A reducer takes a tube's vertices one at a time, each end of a pipe on its own, so its sides no
    longer run from end to end: measured on a straight pipe of 432 triangles, it took three times as many
    to hold the shape as the sides and the loops that shape needs. Here a side goes along its whole length,
    and a loop all the way round. Nothing moves, so a UV, a normal and a material on what stays are the
    ones that were there; between them a picture slips no further than the surface strays.

    Parameters:
        points: Vertex positions, ``(n, 3)``.
        faces: Each face's vertex ids, in order.
        held: Edges that must stay (a UV seam, a border between materials), each as its two
            vertices: the loop or the side one is on does.
        split: Those that two borders of the mesh meet along, held too: the faces on either side are read apart,
            so a cap split off its wall is no part of the wall's quads.
        fixed: Vertices that must stay (something else stands at them): the loop and the side one is on do.
        uvs: What pictures lie on it, each as the ``(u, v)`` of every corner of every face.
        colors: What it is painted with, each as the channels, 0 to 1, of every corner of every face.

    Example:
        >>> thin = QuadThin(points, faces)
        >>> [len(form.triangles) for form in thin.forms()]
    """

    #: How much further a vertex may stand from the lines that stay, from one form to the next. Its square root
    #: is about the share of a round tube's sides the next one has.
    STEP = 1.5
    #: The first form's reach, as a share of the widest tube's radius: a loop on a straight run is
    #: worth nothing, and goes at once.
    FIRST = 1e-3
    #: The last's: a tube of three sides stands half its radius in.
    LAST = 0.5
    #: The way the first side kept faces, as near as there is one, so that a sleeve and the pipe in
    #: it keep the same sides, and the flats of one do not sink into the other. No axis a scene is built
    #: along: two sides would be as near.
    _WAY = np.array([0.36, 0.86, 0.36])

    def __init__(
        self,
        points,
        faces,
        held: Iterable[Sequence[int]] = (),
        fixed: Iterable[int] = (),
        uvs: Sequence[Any] = (),
        colors: Sequence[Any] = (),
        split: Iterable[Sequence[int]] = (),
    ):
        super().__init__(points, faces, lines=split)
        self._held = self._apart | {self._edge(int(a), int(b)) for a, b in held}
        self._fixed = {int(v) for v in fixed}
        self._drawn = [(values, True) for values in uvs] + [(values, False) for values in colors]

    def forms(self) -> List[ThinForm]:
        """The mesh with its tubes ever lighter, the heaviest form first; none where it has no tube a
        loop or a side of which can go.

        A tube's ends stay, and its sides too where faces beyond it join an end. A closed tube
        keeps three loops, and any tube three sides.
        """
        tubes = [tube for tube in self.tubes if self._free(tube)]
        if not tubes:
            return []
        for tube in tubes:
            self._held -= self._gathered(tube)
        reach = max(self._radius(tube) for tube in tubes)
        found: List[ThinForm] = []
        last, strays = len(self._cut(self.faces)), self.FIRST * reach
        while strays <= self.LAST * reach * self.STEP:
            kept = [self._kept(tube, strays) for tube in tubes]
            form = self._form(tubes, kept)
            if len(form.triangles) < last:
                last = len(form.triangles)
                found.append(form)
            strays *= self.STEP
        return found

    # ------------------------------------------------------------- a tube
    def _radius(self, tube: QuadTube) -> float:
        rings = self.points[tube.rings]
        return float(np.linalg.norm(rings - rings.mean(1, keepdims=True), axis=2).mean(1).max())

    def _kept(self, tube: QuadTube, strays: float) -> Tuple[np.ndarray, np.ndarray, float]:
        """``(the loops, the sides)`` *tube* keeps for none of its vertices to stand further than *strays*
        from the lines between those kept, nor what is drawn there to slip further, and how far the furthest does."""
        rows, sides = tube.rings.shape
        held, fixed = self._held, self._fixed
        loops = {i for i in range(rows) if any(e in held for e in self._round(tube.rings[i]))}
        columns = {j for j in range(sides) if any(e in held for e in self._along(tube, j))}
        loops |= {i for i in range(rows) if not fixed.isdisjoint(tube.rings[i].tolist())}
        columns |= {j for j in range(sides) if not fixed.isdisjoint(tube.rings[:, j].tolist())}
        x, stay = self.points[tube.rings], np.arange(sides)
        down, across = self._runs(tube, x)
        if not any(tube.joined) and not self._parted(tube):
            stay = self._sides(across, sorted(columns), strays)
        down = down.only(stay)
        rings = self._loops(down, sorted(loops), strays, tube.closed)
        return rings, stay, max(across.off(stay, True), down.off(rings, tube.closed))

    def _free(self, tube: QuadTube) -> bool:
        """Whether nothing held runs across its quads."""
        rows, sides = tube.rings.shape
        for i in range(rows if tube.closed else rows - 1):
            ring, over = tube.rings[i], tube.rings[(i + 1) % rows]
            for one, other in ((over[np.arange(1, sides + 1) % sides], ring), (over, np.roll(ring, -1))):
                if any(self._edge(int(a), int(b)) in self._held for a, b in zip(one, other)):
                    return False
        return True

    def _gathered(self, tube: QuadTube) -> Set[Edge]:
        """The edges to the middle of an end of *tube*, where every one is held: a picture that gathers there,
        as on a sphere, has a point for each side. They are no seams."""
        found: Set[Edge] = set()
        for end, pole in zip((0, -1), tube.poles):
            spokes = set() if pole is None else {self._edge(int(v), pole) for v in tube.rings[end]}
            if spokes <= self._held:
                found |= spokes
        return found

    def _parted(self, tube: QuadTube) -> bool:
        """Whether an edge held runs from side to side of an end closed about no vertex."""
        if tube.closed or not self._held:
            return False
        for end in (0, -1):
            ring, rim = set(tube.rings[end].tolist()), set(self._round(tube.rings[end]))
            for face in (self.faces[i] for i in tube.faces):
                if ring.issuperset(face):
                    if any(e in self._held and e not in rim for e in self._round(face)):
                        return True
        return False

    def _runs(self, tube: QuadTube, x: np.ndarray) -> Tuple[_Lines, _Lines]:
        """The tube's vertices *x* as lines down it and as lines across, and what is drawn on it along each."""
        down, over = [], []
        if self._drawn:
            rows, sides = tube.rings.shape
            spot = {v: divmod(k, sides) for k, v in enumerate(tube.rings.reshape(-1).tolist())}
            at = []
            for f in tube.faces:
                places = [spot.get(v) for v in self.faces[f]]
                if None in places:
                    continue  # it stands on a cap's middle
                i, j = (self._before({place[k] for place in places}, count) for k, count in ((0, rows), (1, sides)))
                if i is not None and j is not None:  # else it is of a cap
                    at += [(f, k, i, j, int(row != i), int(side != j)) for k, (row, side) in enumerate(places)]
            strips = rows if tube.closed else rows - 1
            beside = np.concatenate([np.arange(sides), (np.arange(sides) + 1) % sides])
            by = np.concatenate([np.arange(strips), (np.arange(strips) + 1) % rows])
            width = 2 * self._radius(tube)
            for values, picture in self._drawn:
                own = np.array([values[f][k] for f, k, *_ in at], dtype=float)
                grid = np.full((rows, sides, 2, 2, own.shape[-1]), np.nan)
                grid[tuple(np.array(at)[:, 2:].T)] = own
                reach = None if picture else width
                down.append((*(np.concatenate([grid[:, :, end, 0], grid[:, :, end, 1]], axis=1) for end in (0, 1)), beside, reach))
                grid = grid[:strips].transpose(1, 0, 3, 2, 4)
                over.append((*(np.concatenate([grid[:, :, end, 0], grid[:, :, end, 1]], axis=1) for end in (0, 1)), by, reach))
        return _Lines(x, down), _Lines(np.swapaxes(x, 0, 1), over)

    @staticmethod
    def _before(two: Set[int], count: int) -> Optional[int]:
        """The first of *two* neighbors among *count* that go round; ``None`` where they are no two."""
        if len(two) != 2:
            return None
        low, high = sorted(two)
        return low if high - low == 1 else high if (low, high) == (0, count - 1) else None

    def _round(self, ring: Sequence[int]) -> List[Edge]:
        return [self._edge(int(a), int(b)) for a, b in zip(ring, np.roll(ring, -1))]

    def _along(self, tube: QuadTube, column: int) -> List[Edge]:
        line = tube.rings[:, column].tolist()
        ends = [self._edge(a, b) for a, b in zip(line, line[1:] + line[:1] * tube.closed)]
        return ends + [self._edge(line[k], pole) for k, pole in zip((0, -1), tube.poles) if pole is not None]

    def _sides(self, across: _Lines, held: List[int], strays: float) -> np.ndarray:
        """The fewest sides, evenly round the loops *across* from one that must stay, that hold them."""
        sides = len(across.x)
        if not held:
            out = (across.x - across.x.mean(0, keepdims=True)).mean(1)
            held = [int(np.argmax(np.round(out @ self._WAY / max(np.abs(out).max(), 1e-300), 6)))]
        for count in range(max(3, len(held)), sides):
            stay = set(held)
            for a, b in zip(held, held[1:] + [held[0] + sides]):
                parts = max(1, int(round((b - a) * count / sides)))
                stay.update((a + int(round(k * (b - a) / parts))) % sides for k in range(parts))
            row = np.array(sorted(stay))
            if len(row) >= 3 and across.off(row, True) <= strays:
                return row
        return np.arange(sides)

    def _loops(self, down: _Lines, held: List[int], strays: float, closed: bool) -> np.ndarray:
        """The loops of the lines *down* that stay: the ends, those held, and between two of them the one that
        stands furthest off, for as long as it stands further than *strays*."""
        rows = len(down.x)
        stay = {*held} if closed and held else {0, *held} if closed else {0, rows - 1, *held}
        while closed and len(stay) < 3:  # a ring of three at least
            first = min(stay)
            stay.update((first + (k * rows) // 3) % rows for k in range(3))
        ends = sorted(stay)
        runs = list(zip(ends, ends[1:] + ([ends[0] + rows] if closed else [])))
        while runs:
            a, b = runs.pop()
            if b - a < 2:
                continue
            away = down.away(a, b)
            worst = int(np.argmax(away))
            if away[worst] > strays:
                middle = a + 1 + worst
                stay.add(middle % rows)
                runs += [(a, middle), (middle, b)]
        return np.array(sorted(stay))

    # ------------------------------------------------------------- a form
    def _form(self, tubes: List[QuadTube], kept: List[Tuple[np.ndarray, np.ndarray, float]]) -> ThinForm:
        stay: Set[Edge] = set(self._held)
        rows: List[Tuple[int, ...]] = []
        thinned: Set[int] = set()
        for tube, (loops, sides, _off) in zip(tubes, kept):
            thinned |= tube.faces
            for i in loops:
                stay.update(self._round(tube.rings[i]))
            for j in sides:
                stay.update(self._along(tube, int(j)))
            rows += self._walls(tube, loops, sides) + self._caps(tube, sides)
        uses: Dict[Edge, List[int]] = {}
        for i, face in enumerate(self.faces):
            for a, b in zip(face, face[1:] + face[:1]):
                uses.setdefault(self._edge(a, b), []).append(i)
        edges = [e for e, on in uses.items() if len(on) == 2 and thinned.issuperset(on) and e not in stay]
        rest = self._cut([face for i, face in enumerate(self.faces) if i not in thinned])
        triangles = np.array(rest + rows, dtype=np.int64).reshape(-1, 3)
        return ThinForm(edges, triangles, max(off for *_, off in kept), len(rest))

    @staticmethod
    def _cut(faces: Iterable[Sequence[int]]) -> List[Tuple[int, ...]]:
        """*faces* in triangles, each fanned out of its first corner."""
        return [(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)]

    def _winding(self, a: int, b: int, among: Iterable[int]) -> bool:
        """Whether the one of the faces *among* on the edge from *a* to *b* runs that way."""
        for i in among:
            face = self.faces[i]
            if a in face and face[(face.index(a) + 1) % len(face)] == b:
                return True
        return False

    def _walls(self, tube: QuadTube, loops: np.ndarray, sides: np.ndarray) -> List[Tuple[int, ...]]:
        """The tube's walls between the loops and sides kept, in triangles, each quad cut along its shorter way."""
        grid = tube.rings[np.ix_(loops, sides)]
        a, b = grid if tube.closed else grid[:-1], np.roll(grid, -1, axis=0) if tube.closed else grid[1:]
        quads = np.stack([a, np.roll(a, -1, axis=1), np.roll(b, -1, axis=1), b], axis=-1).reshape(-1, 4)
        ring, over = tube.rings[0], set(tube.rings[1].tolist())
        wall = [i for i in self._given(self._at_edge[self._edge(int(ring[0]), int(ring[1]))]) if over & set(self.faces[i])]
        if not wall:  # its first wall is a cut quad, whose other half is on this edge
            wall = self._given(self._at_edge[self._edge(int(ring[0]), int(ring[1]))]) & tube.faces
        if not self._winding(int(ring[0]), int(ring[1]), wall):
            quads = quads[:, ::-1]
        x = self.points[quads]
        turned = np.linalg.norm(x[:, 1] - x[:, 3], axis=1) < np.linalg.norm(x[:, 0] - x[:, 2], axis=1) * (1 - 1e-6)
        quads[turned] = np.roll(quads[turned], -1, axis=1)
        return self._cut([tuple(q) for q in quads.tolist()])

    def _caps(self, tube: QuadTube, sides: np.ndarray) -> List[Tuple[int, ...]]:
        """What closes the tube's free ends, about the sides kept."""
        rows = []
        for end, inner, pole, joined in zip((0, -1), (1, -2), tube.poles, tube.joined):
            if tube.closed or joined:
                continue
            ring = tube.rings[end]
            first = self._edge(int(ring[0]), int(ring[1]))
            wall = set(tube.rings[inner].tolist())
            beyond = {
                f for cell in self._at_edge[first] if not wall & set(self._cells[cell]) for f in self._made_of[cell]
            } & tube.faces
            if not beyond:
                continue  # an open end
            around = ring[sides].tolist()
            if not self._winding(int(ring[0]), int(ring[1]), beyond):
                around.reverse()
            rows += self._cut([around] if pole is None else [(pole, a, b) for a, b in zip(around, around[1:] + around[:1])])
        return rows


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

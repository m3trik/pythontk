# !/usr/bin/python
# coding=utf-8
"""Which triangles of a flat layout lie on others, and how wide: the search under
:class:`~pythontk.geo_utils.uv.check.UvCheck`.

Two triangles overlap when each reaches past every edge of the other (the separating axis test), so
a shared edge or corner is a reach of nothing and needs no rule of its own. Which pairs to ask is a
sweep: the triangles in rows, each row in order from the left.

Weighed before it was built: an application's own overlap command (one host alone, up to ten times
slower, and it names faces that only touch), the picture of the map this replaces (blind to what is
thinner than a pixel, and to how wide what it sees is), and a tree of boxes (``TriangleTree`` finds
the nearest one, not every one a triangle meets; ``shapely`` and ``rtree`` ship with no host).
"""

from typing import Callable, Iterator, NamedTuple, Optional, Tuple

import numpy as np


class FlatOverlap(NamedTuple):
    """What :meth:`FlatTriangles.overlap` found."""

    #: The triangles at fault, by row.
    rows: np.ndarray
    #: The widest place found: every place was looked at where nothing is at fault, else this is the
    #: least it can be.
    width: float
    at: Optional[Tuple[float, float]]


class FlatTriangles:
    """Triangles in a plane, ``(n, 3, 2)`` finite numbers, each edge held as a line."""

    #: How far two may reach into each other and still only touch: the noise of a 32-bit float, near
    #: the origin and as a share of how far out they lie.
    NOISE, FAR_NOISE = 1e-6, 1.2e-7
    #: The points a side of the grid that thin places are seen on, at the most.
    _FINEST = 1 << 16
    #: The pairs looked at in one go.
    _CHUNK = 1 << 18

    def __init__(self, corners: np.ndarray):
        side = np.roll(corners, -1, axis=1) - corners
        #: Each one's area, below zero where it is wound clockwise.
        self.signed = (side[:, 0, 0] * side[:, 1, 1] - side[:, 0, 1] * side[:, 1, 0]) / 2
        long = np.sqrt((side**2).sum(axis=2))
        with np.errstate(divide="ignore", invalid="ignore"):
            #: How wide each is, across its longest side.
            self.width = np.nan_to_num(2 * np.abs(self.signed) / long.max(axis=1))
            normal = np.stack([-side[..., 1], side[..., 0]], axis=-1) / long[..., None]
        self._normal = normal * np.where(self.signed < 0, -1.0, 1.0)[:, None, None]
        self._line = (self._normal * corners).sum(axis=2)
        self._noise = np.maximum(self.NOISE, self.FAR_NOISE * np.abs(corners).max(axis=(1, 2)))
        self.corners = corners

    def overlap(
        self,
        limit: float = 0.0,
        apart: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        groups: Optional[np.ndarray] = None,
    ) -> FlatOverlap:
        """The triangles that lie on others in a place wider than *limit*.

        What two share is as wide as its area over its length (its box's diagonal): never more than
        the narrowest gap it fits through. Where that is within the limit, what they share may still
        be part of a wider place, cut into fine triangles: it is looked at together with what others
        share, on a grid of points (:class:`_Grid`), which says how far that can be off.

        *apart*, given the rows of pairs that overlap, says which of them count. *groups*, a number a
        triangle, has only those of different numbers asked."""
        spots = self.corners.reshape(-1, 2)
        low = spots.min(axis=0) if len(spots) else np.zeros(2)
        span = float(np.ptp(spots, axis=0).max()) if len(spots) else 0.0
        grid = _Grid(low, max(limit / _Grid.FINE, span / self._FINEST), span) if limit else None
        bad, best = np.zeros(len(self.corners), dtype=bool), (0.0, None)

        def widest(width, at):
            nonlocal best
            if width > best[0]:
                best = (float(width), tuple(np.asarray(at).tolist()))

        def meet(i, j):
            k = self._deep(i, j)
            if apart is not None and len(k):
                k = k[apart(i[k], j[k])]
            if not len(k):
                return None
            i, j = i[k], j[k]
            area, long, middle = self._shared(i, j)
            width = area / np.maximum(long, 1e-300)
            widest(width.max(), middle[width.argmax()])
            past = width > limit
            bad[i[past]] = bad[j[past]] = True
            if grid is not None:
                thin = np.flatnonzero(~past)
                a, b = i[thin], j[thin]
                past[thin] = seen = grid.add(self, a, b, ~(bad[a] & bad[b]))
                bad[a[seen]] = bad[b[seen]] = True
            return k[past]

        self._pairs(meet, groups)
        if grid is not None:
            rows, width, at = grid.places()
            bad[rows] = True
            widest(width, at)
        return FlatOverlap(np.flatnonzero(bad), *best)

    def one_spot(self, points: np.ndarray, near: float, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """The pairs that lay one spot of a surface on one spot of the plane, the same way up:
        *points* are the triangles' corners on the surface, which may lie *near* apart."""
        first, base = self.corners[i], self.corners[i][:, :1]
        e1, e2 = first[:, 1] - first[:, 0], first[:, 2] - first[:, 0]
        det = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])[:, None]
        to = self.corners[j] - base
        b = (to[..., 0] * e2[:, None, 1] - to[..., 1] * e2[:, None, 0]) / det
        c = (e1[:, None, 0] * to[..., 1] - e1[:, None, 1] * to[..., 0]) / det
        there = np.einsum("nck,nkd->ncd", np.stack([1 - b - c, b, c], axis=-1), points[i])
        same = (self.signed[i] > 0) == (self.signed[j] > 0)
        return same & (np.abs(there - points[j]).max(axis=(1, 2)) <= near)

    def _deep(self, i, j):
        """The pairs that overlap, as positions in *i* and *j*."""
        k = np.flatnonzero(self._into(i, j) > self._noise[i])
        return k[self._into(j[k], i[k]) > self._noise[i[k]]]

    def _into(self, i, j):
        """How far triangles *j* reach into *i*, past the edge of it they pass least."""
        far = np.matmul(self._normal[i], self.corners[j].transpose(0, 2, 1))
        return (far.max(axis=2) - self._line[i]).min(axis=1)

    def _shared(self, i, j):
        """Of each pair: the area both cover, how long it is and its middle. *i* is cut to the
        inner side of each edge of *j*."""
        shape = self.corners[i]
        for k in range(3):
            line = self._normal[j, k][:, None]
            above = (shape * line).sum(axis=2) - self._line[j, k][:, None]
            after, above_after = np.roll(shape, -1, axis=1), np.roll(above, -1, axis=1)
            out, over = above < 0, (above < 0) != (above_after < 0)
            share = np.where(over, above / np.where(over, above - above_after, 1), 0.0)
            cross = np.where(over[..., None], shape + share[..., None] * (after - shape), shape)
            # A convex shape leaves through one point: every corner outside goes there, which adds
            # no area and no length.
            leaves = cross[np.arange(len(i)), (over & ~out).argmax(axis=1)][:, None]
            kept = np.where(out[..., None], leaves, shape)
            cross = np.where(over[..., None], cross, kept)
            shape = np.stack([kept, cross], axis=2).reshape(len(i), -1, 2)
        about = shape - shape[:, :1]
        after = np.roll(about, -1, axis=1)
        twice = about[..., 0] * after[..., 1] - about[..., 1] * after[..., 0]
        whole = twice.sum(axis=1)
        middle = (twice[..., None] * (about + after)).sum(axis=1) / (
            3 * np.where(whole == 0, 1, whole)[:, None]
        )
        long = np.linalg.norm(np.ptp(shape, axis=1), axis=1)
        return np.abs(whole) / 2, long, middle + shape[:, 0]

    def _pairs(self, meet, groups=None):
        """Every two triangles whose boxes meet, once, some at a time: ``meet(i, j)`` takes their
        rows and answers the positions of those pairs both of which need no further look. Of
        *groups*, only two of different ones."""
        ids = np.flatnonzero(self.width > self._noise)
        if len(ids) < 2:
            return
        low, high = self.corners[ids].min(axis=1) + self.NOISE, self.corners[ids].max(axis=1)
        first, last = self._rows(low[:, 1], high[:, 1])
        times = last - first + 1
        who = np.repeat(np.arange(len(ids)), times)
        row = first[who] + self._count(times)
        # Each by its place from the left among all: whole numbers, which no size of layout blurs.
        lefts, many = np.sort(low[:, 0]), len(ids) + 1
        left = np.searchsorted(lefts, low[:, 0])
        order = np.argsort(row * many + left[who], kind="stable")
        who, row = who[order], row[order]
        end = np.searchsorted(row * many + left[who], row * many + np.searchsorted(lefts, high[:, 0])[who])
        at, size, done = np.arange(len(who)), 8, np.zeros(len(ids), dtype=bool)
        group = np.arange(len(who)) if groups is None else np.asarray(groups)[ids][who]
        # The next place from each on that holds another group: a run of one's own is stepped over.
        turns = np.r_[np.flatnonzero(group[1:] != group[:-1]) + 1, len(who)]
        other = np.r_[turns[np.searchsorted(turns, at, side="right").clip(max=len(turns) - 1)], len(who)]
        group, to = np.r_[group, -1], at + 1  # none is past the last
        while True:
            to = np.where(group[to] == group[at], other[to], to)
            open_ = np.r_[0, np.cumsum(~done[who])]
            more = (to < end[at]) & (~done[who[at]] | (open_[end[at]] > open_[to]))
            at, to = at[more], to[more]
            if not len(at):
                return
            take = np.minimum(end[at] - to, size)
            for some in self._parts(take):
                i = np.repeat(at[some], take[some])
                j = np.repeat(to[some], take[some]) + self._count(take[some])
                a, b = who[i], who[j]
                near = (low[a, 1] < high[b, 1]) & (low[b, 1] < high[a, 1]) & ~(done[a] & done[b])
                near &= row[i] == np.maximum(first[a], first[b])  # two that share rows meet in one
                near &= group[i] != group[j]
                a, b = a[near], b[near]
                settled = meet(ids[a], ids[b])
                if settled is not None:
                    done[a[settled]] = done[b[settled]] = True
            to, size = to + take, size * 4

    @staticmethod
    def _rows(low, high):
        """The first and the last of the rows each triangle crosses: rows about two triangles tall,
        fewer where many triangles are far taller than most."""
        bottom, span = float(low.min()), max(float(high.max() - low.min()), 1e-300)
        rows = int(max(span / max(2 * float(np.median(high - low)), span / 4096), 1))
        while True:
            first, last = (
                np.minimum((y - bottom) * (rows / span), rows - 1).astype(np.int64) for y in (low, high)
            )
            if rows == 1 or int((last - first + 1).sum()) <= 8 * len(low):
                return first, last
            rows //= 2

    @classmethod
    def _parts(cls, times) -> Iterator[slice]:
        """The rows of *times* in runs that add up to no more than is looked at in one go."""
        total, start = np.cumsum(times), 0
        while start < len(times):
            seen = total[start - 1] if start else 0
            stop = max(int(np.searchsorted(total, seen + cls._CHUNK, side="right")), start + 1)
            yield slice(start, stop)
            start = stop

    @staticmethod
    def _count(times):
        """0, 1, 2... for each of *times*, one after another."""
        return np.arange(times.sum()) - np.repeat(np.cumsum(times) - times, times)


class _Grid:
    """Points in rows, *step* apart, that what thin pairs share is looked at together on.

    A place counts as wide where all the points of a small disc lie in it: 21 of them, 4 steps across
    whichever way it is measured, and those 4 are just over the limit. So a strip within the limit is
    never one, however long it is, however it lies and however many triangles share it: a point is in
    a place or it is not. What the points do not see is a gap thinner than a step. A place is sure to
    be found where a disc of 1.6 limits fits in it.

    Parameters:
        low: The corner of the layout the rows are counted from.
        step: How far apart they are.
        span: How far the layout reaches.
    """

    #: The steps in a limit: 4 steps are 1.026 of one, more than the points' own slack takes away.
    FINE = 3.9
    #: How far outside a triangle a point still lies in it, in steps: none falls between two that touch.
    _SLACK = 0.01
    #: The first row and the first column, in points: a disc about any point stays on the grid.
    _EDGE = 4
    #: Which points are in a place is held in tiles of 64 by 64, only those that have any.
    _BITS = 6
    #: The most points looked at in one go to say how wide a place is: enough for one of 250 limits.
    _LOOKS = 1 << 20

    def __init__(self, low: np.ndarray, step: float, span: float):
        self._low, self._step = low - self._EDGE * step, step
        self._side = int(span / step) + 3 * self._EDGE
        #: Which tile each part of the grid is, 0 for one with no point; and where each starts.
        self._tiles = np.zeros(((self._side >> self._BITS) + 2,) * 2, dtype=np.int64)  # the last stay bare
        self._starts = np.zeros((1, 2), dtype=np.int64)
        self._there = np.zeros(1 << 2 * self._BITS, dtype=bool)
        #: Points not known to be in a wide place, with their pairs; and some of the middles of such.
        self._held, self._some = [], []

    def add(self, flat: FlatTriangles, i: np.ndarray, j: np.ndarray, asked: np.ndarray) -> np.ndarray:
        """Takes what the pairs *i* and *j* share, and says which of those *asked* about (booleans) are
        seen to lie in a wide place already."""
        wide, held = np.zeros(len(i), dtype=bool), []
        for spots, pairs in self._points(flat, i, j):
            self._mark(spots)
            mine = asked[pairs]
            held.append((spots[:, mine], pairs[mine]))
        if held:
            spots, pairs = (np.concatenate(part, axis=-1) for part in zip(*held))
            wide[pairs[self._wide(spots)]] = True
            left = ~wide[pairs]
            self._held.append((spots[:, left], i[pairs[left]], j[pairs[left]]))
        return wide

    def places(self) -> Tuple[np.ndarray, float, np.ndarray]:
        """The triangles that turn out to lie in wide places now all was added; how wide the widest looked
        at is at least, and its middle."""
        rows = np.zeros(0, dtype=np.int64)
        if self._held:
            spots, i, j = (np.concatenate(part, axis=-1) for part in zip(*self._held))
            wide = self._wide(spots)
            rows = np.r_[i[wide], j[wide]]
        return (rows, *self._widest())

    def _widest(self) -> Tuple[float, np.ndarray]:
        """How wide the widest place known is at least, and its middle: by discs twice as large in turn
        about some of the middles, fewer as the discs grow."""
        some, half = np.concatenate([np.zeros((2, 0), dtype=np.int64), *self._some], axis=1), 2
        if not some.shape[1]:
            return 0.0, self._low
        while 4 * (2 * half) ** 2 <= self._LOOKS:
            disc = self._disc(2 * half)
            some = some[:, :: some.shape[1] * disc.shape[1] // self._LOOKS + 1]
            spots = np.clip(some[:, None] + disc[:, :, None], 0, self._side)
            whole = self._there[self._place(spots)].all(axis=0)
            if not whole.any():
                break
            some, half = some[:, whole], 2 * half
        # A disc of points is up to 0.6% short of its size in some direction, and by the slack in all.
        return 0.99 * 2 * half * self._step, self._low + some[::-1, some.shape[1] // 2] * self._step

    @staticmethod
    def _disc(half: int) -> np.ndarray:
        """The points of a disc *half* steps to each side of its middle, ``(rows, columns)``, the farthest
        first. Whichever way it is measured, no strip under twice that holds them all (but for 0.6%)."""
        side = np.arange(-half, half + 1)
        disc = np.stack(np.meshgrid(side, side, indexing="ij")).reshape(2, -1)
        away = (disc**2).sum(axis=0)
        return disc[:, np.argsort(-away, kind="stable")][:, np.sort(-away) >= -half * (half + 1)]

    def _place(self, spots: np.ndarray) -> np.ndarray:
        """Where in the tiles each of *spots* is, ``(rows, columns)``."""
        (row, column), last = spots, (1 << self._BITS) - 1
        tile = self._tiles[row >> self._BITS, column >> self._BITS]
        return (((tile << self._BITS) + (row & last)) << self._BITS) + (column & last)

    def _mark(self, spots: np.ndarray) -> None:
        """Holds that *spots* are in a place."""
        used = np.zeros_like(self._tiles, dtype=bool)
        used[tuple(spots >> self._BITS)] = True
        bare = np.argwhere(used & (self._tiles == 0))
        if len(bare):
            self._tiles[tuple(bare.T)] = len(self._starts) + np.arange(len(bare))
            self._starts = np.concatenate([self._starts, bare << self._BITS])
            self._there = np.r_[self._there, np.zeros(len(bare) << 2 * self._BITS, dtype=bool)]
        self._there[self._place(spots)] = True

    def _wide(self, spots: np.ndarray) -> np.ndarray:
        """Which of *spots* are in a small disc whose points all lie in a place."""
        size, disc = 1 << self._BITS, self._disc(2).T + 2
        tile, inner = np.divmod(self._place(spots), size * size)
        asked = np.flatnonzero(np.bincount(tile, minlength=len(self._starts)))
        order = np.zeros(len(self._starts), dtype=np.int64)
        order[asked] = np.arange(len(asked))
        wide = np.zeros((len(asked), size, size), dtype=bool)
        for first in range(0, len(asked), 1024):
            some = slice(first, first + 1024)
            rimmed = self._rimmed(asked[some])
            middles = np.ones((len(rimmed), size + 4, size + 4), dtype=bool)
            for row, column in disc:
                middles &= rimmed[:, row : row + size + 4, column : column + size + 4]
            for row, column in disc:
                wide[some] |= middles[:, row : row + size, column : column + size]
            found = np.flatnonzero(middles)
            which, row, column = np.unravel_index(found[:: len(found) // 64 + 1], middles.shape)
            self._some.append(self._starts[asked[some][which]].T + (row - 2, column - 2))
        return wide.reshape(-1)[order[tile] * size * size + inner]

    def _rimmed(self, tiles: np.ndarray) -> np.ndarray:
        """Which points of *tiles* are in a place, each with the 4 rows and columns about it."""
        there = self._there.reshape(len(self._starts), 1 << self._BITS, -1)
        rimmed = np.empty((len(tiles), *(size + 8 for size in there.shape[1:])), dtype=bool)
        sides = ((-1, slice(4), slice(-4, None)), (0, slice(4, -4), slice(None)), (1, slice(-4, None), slice(4)))
        at = self._starts[tiles].T >> self._BITS
        for row, to_rows, rows in sides:
            for column, to_columns, columns in sides:
                rimmed[:, to_rows, to_columns] = there[self._tiles[at[0] + row, at[1] + column], rows, columns]
        return rimmed

    def _points(self, flat, i, j) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """The points in both of each pair, ``(rows, columns)``, and the pair each is of; some at a time."""
        low = np.maximum(*(flat.corners[k].min(axis=1) for k in (i, j)))
        high = np.minimum(*(flat.corners[k].max(axis=1) for k in (i, j)))
        first = np.ceil((low - self._low) / self._step - self._SLACK).astype(np.int64)
        times = np.maximum(np.floor((high - self._low) / self._step + self._SLACK).astype(np.int64) - first + 1, 0)
        some, rows = times.all(axis=1), times[:, 1] <= times[:, 0]
        # Gone through by rows or by columns, whichever are fewer: a tall thin piece is in one or two.
        for by, those in ((1, np.flatnonzero(some & rows)), (0, np.flatnonzero(some & ~rows))):
            for part in flat._parts(times[those, by]):
                pair, many = those[part], times[those[part], by]
                line, pair = np.repeat(first[pair, by], many) + flat._count(many), np.repeat(pair, many)
                start, many = self._along(flat, i[pair], j[pair], line, by)
                for run in flat._parts(many):
                    along = np.repeat(start[run], many[run]) + flat._count(many[run])
                    spots = np.repeat(line[run], many[run]), along
                    yield np.stack(spots if by else spots[::-1]).astype(np.int32), np.repeat(pair[run], many[run])

    def _along(self, flat, i, j, line, by):
        """The first point in both of each pair on its *line* (a row where *by* is 1, else a column), and
        how many there are: each edge of the two bounds them on one side."""
        most, least = np.full(len(i), np.inf), np.full(len(i), -np.inf)
        for k in (i, j):
            for normal, past in zip(flat._normal[k].transpose(1, 0, 2), flat._line[k].T):
                room = (past - normal @ self._low) / self._step - self._SLACK - normal[:, by] * line
                across = normal[:, 1 - by]
                with np.errstate(divide="ignore", invalid="ignore"):
                    bound = room / across
                least = np.where(across > 0, np.maximum(least, bound), least)
                most = np.where(across < 0, np.minimum(most, bound), most)
        none = ~(least <= most)
        start = np.ceil(np.where(none, 1, least)).astype(np.int64)
        return start, np.maximum(np.floor(np.where(none, 0, most)).astype(np.int64) - start + 1, 0)

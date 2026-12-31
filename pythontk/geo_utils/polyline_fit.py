# !/usr/bin/python
# coding=utf-8
"""``PolylineFit``: the clean line a drawn, traced or sampled one was meant to be.

A smoothing that treats a whole line alike rounds its corners off or leaves its wobble in. Here each kind
of stretch is held by a strength of its own, in one linear solve:

- from point to point, exactly straight;
- a long slow curve, smooth over a long way;
- a round corner, smooth over a short way, so it keeps its radius;
- a sharp corner, not smoothed at all: it is where its two sides, drawn on, cross.

One value says how much is smoothed. Reached as :meth:`pythontk.Polyline.fit`. Needs scipy.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np


class LineSpan(NamedTuple):
    """One stretch of a fitted line.

    Attributes:
        start, end: Its first and last place, as numbers into ``PolylineFit.places`` (a closed line's last
            stretch may run past the end: count on from 0).
        straight: Whether it is a straight side; else it is a curve.
    """

    start: int
    end: int
    straight: bool


class PolylineFit:
    """A line told as straight sides, curves and sharp corners.

    Parameters:
        points: Places along it in order, (k, 2). A closed line's first is not repeated at the end.
        smooth: How much is smoothed, in the line's own unit: about how wide the wobble is that has to go.
            What is told apart grows with it, so a round corner of less than about three times this radius
            becomes a sharp one. 0: the line as it is.
        closed: Whether its end runs on into its start.

    Attributes:
        places: The clean line, evenly spaced, (n, 2).
        spans: Its stretches in turn.
        sharp: The numbers of the places that are sharp corners.
    """

    #: Places for each ``smooth`` of length. Every length below counts in places.
    FINE = 3
    #: How far from the line a stretch may lie and still be told as one straight line or one arc.
    TRUE = 0.5
    #: How far a round corner may be drawn in by the smoothing.
    DRAWN_IN = 0.15
    #: The most a straight side bows, as a share of its length.
    BOW = 0.012
    #: The shortest straight side.
    SIDE = 10
    #: How near a sharp corner the line is not believed: ink and blur have rounded it there.
    BLUNT = 6
    #: A sharp corner turns by this much, in degrees, and this share of it within a few places.
    TURN, AT_ONCE = 20.0, 0.8
    #: And by this many times what the line's own roughness makes it turn.
    ROUGH = 6.0
    #: How much further apart the places that tell a curve may stand, for each unit away from a tighter bend.
    WIDER = 0.5
    #: The longest way a curve is smoothed over.
    REACH = 80.0

    def __init__(self, points: Sequence[Sequence[float]], smooth: float = 1.5, closed: bool = False):
        line = np.asarray([tuple(p)[:2] for p in points], dtype=float)
        if len(line) < (3 if closed else 2):
            raise ValueError(f"A line of {len(line)} places cannot be fitted")
        self.closed, self.smooth = bool(closed), float(smooth)
        self.spans: List[LineSpan] = []
        self.sharp: List[int] = []
        if self.smooth <= 0:
            self.places = line
            return
        step = self.smooth / self.FINE
        self._line = self._even(line, step) / step
        if len(self._line) < 12:  # nothing to tell apart
            self.places = line
            return
        self.places = self._solved() * step

    # ---------------------------------------------------------------- what comes out
    def corners(self, stray: float = 0.5, turn: float = 30.0) -> np.ndarray:
        """The line told by few corners, (k, 3): x, y and a radius each.

        The radius is 0 where it turns sharply and at the end of a straight side, that of a round corner
        between two straight sides (the place is then where the two cross), and infinite for a place a
        curve runs through without a corner.

        Parameters:
            stray: How far a round corner told by its radius, and straight pieces between a curve's places,
                may leave the line.
            turn: The most a curve may turn from one of its places to the next, in degrees.
        """
        if not self.spans:
            return np.c_[self.places, np.zeros(len(self.places))]
        n, count = len(self.places), len(self.spans)
        rounds = {}
        for i, span in enumerate(self.spans):
            if not span.straight and (self.closed or 0 < i < count - 1):
                told = self._round(self.spans[i - 1], span, self.spans[(i + 1) % count], stray)
                if told is not None:
                    rounds[i] = told
        out: List[Tuple[float, float, float]] = []
        for i, span in enumerate(self.spans):
            if i in rounds:
                out.append(rounds[i])
                continue
            before = (i - 1) % count if self.closed or i else None
            if before not in rounds:
                out.append((*self.places[span.start % n], np.inf if self._endless else 0.0))
            if not span.straight:
                out += [(*self.places[k % n], np.inf) for k in self._shared_out(span, stray, turn)]
        if not self.closed:
            out.append((*self.places[self.spans[-1].end], 0.0))
        return np.array(out, dtype=float)

    @property
    def _endless(self) -> bool:
        """Whether it is one curve all round, without a straight side or a corner."""
        return self.closed and len(self.spans) == 1 and not self.spans[0].straight and not self.sharp

    def _shared_out(self, span: LineSpan, stray: float, turn: float) -> List[int]:
        """The places inside a curve that tell it, shared out by its bend."""
        n = len(self.places)
        more = n if self._endless else 0  # what lies beyond its start counts as well
        at = np.arange(span.start - more, span.end + more + 1)
        ways = np.diff(self.places[at % n], axis=0)
        if len(ways) < 3:
            return []
        long = np.maximum(np.linalg.norm(ways, axis=1), 1e-9)
        by = np.abs(self._turns(ways))
        by = np.convolve(np.pad(by, 2, "edge"), np.ones(5) / 5, "valid")
        each = (long[:-1] + long[1:]) / 2
        bend = by / each
        gap = 1 / np.maximum(np.maximum(bend / np.radians(turn), np.sqrt(bend / (8 * max(stray, 1e-6)))), 1e-9)
        gap = np.maximum(gap, self.smooth)  # what is finer was smoothed away
        way = np.r_[0, np.cumsum(each[1:])]
        for _ in range(2):  # from a tight bend on they stand wider bit by bit: a smooth line swings out else
            gap = np.minimum.accumulate(gap - self.WIDER * way) + self.WIDER * way
            gap, way = gap[::-1], way[-1] - way[::-1]
        need = each / gap
        total = np.r_[0, np.cumsum(need), need.sum()][more : len(at) - more]
        total = total - total[0]
        count = max(int(np.ceil(total[-1] - 0.05)), 1)
        count = min(count, max(int(long[more : len(long) - more].sum() / self.smooth), 1))
        return [int(span.start + k) for k in np.searchsorted(total, total[-1] * np.arange(1, count) / count)]

    def _round(self, one: LineSpan, curve: LineSpan, two: LineSpan, stray: float) -> Optional[Tuple[float, float, float]]:
        """A curve between two straight sides as one round corner: where they cross, and its radius; None:
        it is no arc that touches both."""
        if not (one.straight and two.straight) or one is two:
            return None
        n = len(self.places)
        a, p, q, b = (self.places[k % n] for k in (one.start, one.end, two.start, two.end))
        u, v = a - p, b - q
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        cross = u[0] * v[1] - u[1] * v[0]
        half = float(np.arccos(np.clip(u @ v, -1, 1))) / 2
        if abs(cross) < 0.26 or half < np.radians(15):  # nearly one line, or a turn back
            return None
        d = q - p
        corner = p + u * (d[0] * v[1] - d[1] * v[0]) / cross
        middle = (u + v) / np.linalg.norm(u + v)
        run = self.places[np.arange(curve.start, curve.end + 1) % n]
        out = run - corner
        ahead = out @ middle
        aside = np.abs(out @ np.array([-middle[1], middle[0]]))
        radius = float(ahead[aside.argmin()] / (1 / np.sin(half) - 1))
        reach = radius / np.tan(half)
        if ahead[aside.argmin()] <= 0 or reach > (corner - a) @ -u + 1e-6 or reach > (corner - b) @ -v + 1e-6:
            return None
        center = corner + middle * radius / np.sin(half)
        on = np.arccos(np.clip((run - center) @ -middle / np.maximum(np.linalg.norm(run - center, axis=1), 1e-9), -1, 1))
        off = np.abs(np.linalg.norm(run - center, axis=1) - radius)
        off = np.where(on < np.pi / 2 - half, off, np.minimum(np.abs(out @ [-u[1], u[0]]), np.abs(out @ [-v[1], v[0]])))
        return (float(corner[0]), float(corner[1]), radius) if off.max() <= stray else None

    # ---------------------------------------------------------------- the solve
    def _solved(self) -> np.ndarray:
        """The clean line, one place for each of the even line's."""
        from scipy.sparse import coo_matrix, diags
        from scipy.sparse.linalg import splu

        n = len(self._line)
        cuts = self._sharp(self._line)
        first = cuts[0][0] if cuts else self._joint() if self.closed else 0
        if self.closed:  # it begins at a corner, or where two of its stretches meet
            self._line = np.roll(self._line, -first, axis=0)
            cuts = [((k - first) % n, place) for k, place in cuts]
        else:
            cuts = [(0, self._line[0])] + [c for c in cuts if 6 < c[0] < n - 7] + [(n - 1, self._line[-1])]
        goal, near = self._line.copy(), np.ones(n)
        fixed = np.zeros(n, bool)
        for k, place in cuts:
            goal[k], fixed[k] = place, True
        ends = [k for k, _ in cuts] or [0]
        ends = ends + [n] if self.closed else ends
        side, reach = np.zeros(n, int), np.full(n, 6.0)
        for a, b in zip(ends, ends[1:]):
            self._told(a, b, bool(cuts), side, reach, near)
        near[fixed] = 1e5

        i = np.arange(n)
        wrap = np.ones(n, bool) if self.closed else (i > 0) & (i < n - 1)
        two = coo_matrix((np.repeat([1.0, -2.0, 1.0], n), (np.tile(i, 3), np.r_[i - 1, i, i + 1] % n)), (n, n)).tocsc()
        three = coo_matrix(
            (np.repeat([-1.0, 3.0, -3.0, 1.0], n), (np.tile(i, 4), np.r_[i - 1, i, i + 1, i + 2] % n)), (n, n)
        ).tocsc()
        same = (side > 0) & (np.roll(side, 1) == side) & (np.roll(side, -1) == side)
        hold = np.where(same & ~fixed & wrap, 1e8, 0.0)
        hold += np.where((np.roll(fixed, 1) | np.roll(fixed, -1)) & ~fixed & wrap, 1e3, 0.0)
        across = self._window(fixed, 0, 1, np.any)
        if not self.closed:
            across |= (i == 0) | (i >= n - 2)
        for _ in range(5):  # it is loosened where it has left the line
            way = self._window(np.where(side > 0, np.inf, np.minimum(reach, self.REACH)), -1, 2, np.min)
            bend = np.where(np.isfinite(way) & ~across, np.where(np.isfinite(way), way, 0.0) ** 6, 0.0)
            system = diags(near) + two.T @ diags(hold) @ two + three.T @ diags(bend) @ three
            out = splu(system.tocsc()).solve(near[:, None] * goal)
            far = np.linalg.norm(out - goal, axis=1) * ((near > 0) & ~fixed)
            far = self._window(far, -4, 4, np.mean)
            left = (far > 1.4 * self.TRUE) & (side == 0)
            if not left.any():
                break
            reach = np.where(self._window(left, -6, 6, np.any), np.maximum(reach * 0.72, 1.0), reach)
        self.sharp = sorted(k for k, _ in cuts if self.closed or 0 < k < n - 1)
        self.spans = self._spans(side, sorted({k for k, _ in cuts}))
        return out

    def _told(self, a: int, b: int, cut: bool, side: np.ndarray, reach: np.ndarray, near: np.ndarray):
        """Write how each place from one corner to the next is held: on which straight side it is, or over
        how long a way its curve is smoothed."""
        n = len(self._line)
        m = min(self.BLUNT, (b - a) // 4) if cut else 0
        at = np.arange(a + m, b - m + 1)
        if len(at) < 4:
            reach[np.arange(a, b + 1) % n] = 1.0
            return
        run = self._line[at % n]
        for i, j, arc, radius in self._stretches(run):
            these = np.arange(a + m + i, a + m + j + 1)
            if arc:
                tight = self.DRAWN_IN / max(radius, 2 * self.DRAWN_IN)
                reach[these % n] = max(radius * tight ** (1 / 6), 1.0)
                continue
            reach[these % n] = 6.0
            i0 = a + 1 if i == 0 and cut else a + m + i + 3
            j0 = b - 1 if j == len(run) - 1 and cut else a + m + j - 3
            if j0 - i0 <= self.SIDE:
                continue
            k = np.arange(i0, j0 + 1)
            low, high = self._straight_from(self._line[k % n])
            i0 += low + 2 if low and not (i == 0 and cut) else 0
            j0 = k[high] - 2 if high < len(k) - 1 and not (j == len(run) - 1 and cut) else j0
            if j0 - i0 > self.SIDE:
                side[np.arange(i0, j0 + 1) % n] = i0 + 1
        if m:
            for ends, like in ((np.arange(a, a + m), a + m), (np.arange(b - m, b + 1), b - m)):
                reach[ends % n] = reach[like % n]
                near[ends % n] = 0.0

    def _straight_from(self, places: np.ndarray) -> Tuple[int, int]:
        """The first and the last of the places that lie on the straight line their middle part tells."""
        k = len(places)
        middle = places[k // 5 : k - k // 5]
        center = middle.mean(0)
        way = np.linalg.svd(middle - center, full_matrices=False)[2][0]
        off = (places - center) @ np.array([-way[1], way[0]])
        off = np.convolve(np.pad(off, 3, "edge"), np.ones(7) / 7, "valid")
        calm = np.flatnonzero(np.convolve(np.abs(off) <= self.TRUE, np.ones(9), "valid") > 8.5)
        return (int(calm[0]), int(calm[-1]) + 8) if len(calm) else (0, k - 1)

    def _joint(self) -> int:
        """A place of a closed line without a sharp corner where two of its stretches meet."""
        told = self._stretches(np.r_[self._line, self._line[:1]])
        return told[len(told) // 2][0]

    def _spans(self, side: np.ndarray, cuts: List[int]) -> List[LineSpan]:
        """The stretches: straight sides, and the curves between them and the sharp corners."""
        n = len(side)
        last = n if self.closed else n - 1
        out: List[LineSpan] = []
        for a, b in zip([0] + [c for c in cuts if 0 < c < last], [c for c in cuts if 0 < c < last] + [last]):
            at = a
            for number in dict.fromkeys(int(s) for s in side[a + 1 : b] if s):
                on = np.flatnonzero(side[a + 1 : b] == number) + a + 1
                i, j = int(on[0]), int(on[-1])
                i, j = a if i - a <= 1 else i, b if b - j <= 1 else j
                if i > at:
                    out.append(LineSpan(at, i, False))
                out.append(LineSpan(i, j, True))
                at = j
            if at < b:
                out.append(LineSpan(at, b, False))
        if self.closed and not cuts and len(out) > 1 and not (out[0].straight or out[-1].straight):
            out = [*out[1:-1], LineSpan(out[-1].start, n + out[0].end, False)]  # one curve, over its start
        return out

    # ---------------------------------------------------------------- what the line is made of
    def _sharp(self, line: np.ndarray) -> List[Tuple[int, np.ndarray]]:
        """The sharp corners: nearly all the turning of the stretch round one is done within a few places,
        where a round corner spreads it; and its sides, drawn on, cross close to the line."""
        n, i = len(line), np.arange(len(line))
        lap = (lambda k: k % n) if self.closed else (lambda k: np.clip(k, 0, n - 1))

        def side(a: int, b: int) -> Tuple[np.ndarray, np.ndarray]:
            q = line[lap(i[:, None] + np.arange(a, b + 1))]
            middle = q.mean(1)
            x, y = np.moveaxis(q - middle[:, None], 2, 0)
            t = 0.5 * np.arctan2(2 * (x * y).sum(1), (x * x).sum(1) - (y * y).sum(1))
            way = np.c_[np.cos(t), np.sin(t)]
            return middle, way * np.where((way * (q[:, -1] - q[:, 0])).sum(1) < 0, -1, 1)[:, None]

        def bend(half: int) -> np.ndarray:
            (_, u), (_, v) = side(-half - 6, -half), side(half, half + 6)
            return np.degrees(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1)))

        close, wide = bend(4), bend(14)
        most = self._window(np.abs(close), -8, 8, np.max)
        # on a rough line its steps turn as well: a corner stands well out of them
        rough = 1.48 * float(np.median(np.abs(close - self._window(close, -8, 8, np.mean))))
        good = (np.abs(close) >= max(self.TURN, self.ROUGH * rough)) & (np.abs(close) >= most - 1e-9)
        good &= np.abs(close) >= self.AT_ONCE * np.abs(wide)
        (m1, w1), (m2, w2) = side(-22, -9), side(9, 22)
        out: List[Tuple[int, np.ndarray]] = []
        for k in np.flatnonzero(good):
            if any(min(abs(k - j), n - abs(k - j)) < 8 for j, _ in out):
                continue
            place = line[k]
            cross = w1[k, 0] * w2[k, 1] - w1[k, 1] * w2[k, 0]
            if abs(cross) > 0.05:
                d = m2[k] - m1[k]
                at = m1[k] + w1[k] * (d[0] * w2[k, 1] - d[1] * w2[k, 0]) / cross
                away = np.linalg.norm(line[lap(k + np.arange(-8, 9))] - at, axis=1).min()
                # a pointed corner is cut back further by the same blur than a square one
                point = 0.704 / np.sqrt(max(1 - abs(np.radians(close[k])) / np.pi, 0.1))
                if away > 4.6 * max(1.0, point):
                    continue
                place = at
            out.append((int(k), place))
        return out

    def _stretches(self, line: np.ndarray, most: int = 170) -> List[Tuple[int, int, bool, float]]:
        """The fewest straight lines and arcs that stay on a line: (first place, last place, whether it is an
        arc, its radius) each.

        Parameters:
            line: Places along it, (k, 2).
            most: How many of them are tried as the end of a stretch.
        """
        n = len(line)
        knots = np.unique(np.linspace(0, n - 1, min(max(n // 3, 2), most)).round().astype(int))
        k = len(knots)
        center = line.mean(0)
        size = max(float(np.abs(line - center).max()), 1.0)
        x, y = ((line - center) / size).T
        z = x * x + y * y
        terms = np.stack([np.ones(n), x, y, x * x, y * y, x * y, z, x * z, y * z, z * z], 1)
        summed = np.r_[np.zeros((1, 10)), np.cumsum(terms, axis=0)]
        i, j = np.triu_indices(k, 1)
        c, sx, sy, sxx, syy, sxy, sz, sxz, syz, szz = (summed[knots[j] + 1] - summed[knots[i]]).T
        mx, my = sx / c, sy / c
        a, b, d = sxx / c - mx * mx, syy / c - my * my, sxy / c - mx * my
        straight = np.sqrt(np.maximum((a + b) / 2 - np.hypot((a - b) / 2, d), 0)) * size
        # a circle as x2 + y2 = p x + q y + s, by least squares
        m = np.stack([np.stack([sxx, sxy, sx], 1), np.stack([sxy, syy, sy], 1), np.stack([sx, sy, c], 1)], 1)
        right = np.stack([sxz, syz, sz], 1)
        p = np.linalg.solve(m + np.eye(3) * 1e-9 * c[:, None, None], right[..., None])[..., 0]
        radius = np.sqrt(np.maximum(p[:, 2] + (p[:, 0] ** 2 + p[:, 1] ** 2) / 4, 1e-9))
        arc = np.sqrt(np.maximum(szz - (p * right).sum(1), 0) / c) / (2 * radius) * size
        radius = radius * size
        chord = np.hypot(*(line[knots[j]] - line[knots[i]]).T)
        # an arc has to be one: enough places, a bend that shows, no more than most of a circle
        arc = np.where((c >= 7) & (radius < 12 * chord), arc, np.inf)
        # a line that bows by a share of its length is a slow curve, however little that is; by less it was
        # meant straight, and may stray a little more
        bow = chord / (8 * radius)
        meant = np.where((bow < self.BOW) & (chord > 6 * self.SIDE), 1.25, 1.0) * self.TRUE
        by_line = np.where(straight < meant, 1.0 + 0.4 * straight / meant, np.inf)
        by_line = by_line + np.where((bow > self.BOW) & (arc < 0.7 * straight), 1.0, 0.0)
        by_arc = np.where(arc < self.TRUE, 1.5 + 0.4 * arc / self.TRUE, np.inf)
        cost = np.minimum(by_line, by_arc)
        table, which = np.full((k, k), np.inf), np.zeros((k, k), int)
        table[i, j] = np.where(j == i + 1, np.minimum(cost, 4.0), cost)
        which[i, j] = np.arange(len(i))
        best, back = np.full(k, np.inf), np.zeros(k, int)
        best[0] = 0
        for at in range(1, k):
            total = best[:at] + table[:at, at]
            back[at] = int(total.argmin())
            best[at] = total[back[at]]
        ends = [k - 1]
        while ends[-1]:
            ends.append(int(back[ends[-1]]))
        ends = ends[::-1]
        picked = [(s, e, which[s, e]) for s, e in zip(ends, ends[1:])]
        return [(int(knots[s]), int(knots[e]), bool(by_arc[t] < by_line[t]), float(radius[t])) for s, e, t in picked]

    # ---------------------------------------------------------------- places
    def _even(self, line: np.ndarray, step: float) -> np.ndarray:
        """The line with its places evenly spaced, about *step* apart."""
        run = np.r_[line, line[:1]] if self.closed else line
        way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(run, axis=0), axis=1))]
        count = max(int(round(way[-1] / step)), 2)
        at = way[-1] * np.arange(count if self.closed else count + 1) / count
        return np.stack([np.interp(at, way, run[:, k]) for k in (0, 1)], 1)

    def _window(self, values: np.ndarray, a: int, b: int, by) -> np.ndarray:
        """For each place what *by* says of the values from *a* to *b* places on."""
        if self.closed:
            return by(np.stack([np.roll(values, -k) for k in range(a, b + 1)]), 0)
        i = np.arange(len(values))
        return by(np.stack([values[np.clip(i + k, 0, len(values) - 1)] for k in range(a, b + 1)]), 0)

    @staticmethod
    def _turns(ways: np.ndarray) -> np.ndarray:
        """How much each way turns to the next, in radians."""
        u, v = ways[:-1], ways[1:]
        return np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))

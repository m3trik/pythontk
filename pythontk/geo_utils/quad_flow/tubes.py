# !/usr/bin/python
# coding=utf-8
"""The rule for a tube: each loop square to the path, the twist out, the lines run straight."""

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from pythontk.geo_utils.quad_flow.loops import LoopGeometry
from pythontk.geo_utils.quad_flow.mesh import QuadMesh, QuadTube


class TubeRule(LoopGeometry):
    """Straightens the tubes of *mesh*, one at a time."""

    def __init__(self, mesh: QuadMesh):
        self.mesh = mesh

    #: How far a loop may stand outside the two directions it joins and still be kept, in degrees.
    _KEEP_TILT = 5.0
    #: A loop this close to an end (in radii) and parallel to it supports it, so keeps its tilt.
    _SUPPORT = 0.25
    #: How far a tube's profile turns at a loop (a step, a shoulder), and its path (a miter), for the
    #: loop to keep its place along the tube, in degrees.
    _FOLD, _MITER = 20.0, 40.0
    #: How many times closer loops stand where a tube bends about a point on its own wall.
    _BEND = 4.0
    #: How far two loops that would cross lean to each other at a time, and how often at most.
    _EASE, _FITS = 0.15, 24
    #: How far a wall may be from straight, in radii, for a vertex to slide along it.
    _TRUE = 0.005
    #: How much more one lengthwise edge run turns at a loop than another, in degrees, where the
    #: loops run round something that is no tube: a plate's corner, across from its round hole.
    _CORNER = 40.0
    #: The part of a loop's lean that those beside it must not share for it to be out of order.
    _ALONE = 0.2
    #: How much nearer one shape is to another than a third is for it to be that shape.
    _LIKE = 0.6
    #: How much longer than wide a loop is for its long axis to say which way it stands.
    _LONG = 1.15
    #: How far a vertex may stand round its loop from where its line runs, in degrees; and how
    #: often the ones furthest out are put back at most.
    _PUSHED, _PUSHES = 0.5, 32
    #: How much more the edge lines of a limb may turn sideways once run straight, in degrees.
    _WORSE = 0.1

    def _is_limb(self, tube: QuadTube) -> bool:
        """Whether nothing says the loops of *tube* were ever a pipe's: most are not flat."""
        return bool(
            np.median(self._off_flat(self.mesh.points[tube.rings])) > self._FLAT
        )

    def _is_worse(self, x: np.ndarray, tube: QuadTube) -> bool:
        """Whether the lengthwise edge lines of a limb turn sideways on its surface more in *x* than
        they did. (A pipe's may, where a pinch is taken out: its loops are its shape.)"""
        rings, count = tube.rings, len(tube.rings)
        inner = np.arange(count) if tube.closed else np.arange(1, count - 1)
        if not len(inner) or not self._is_limb(tube):
            return False
        lines = np.stack(
            [rings[inner - 1], rings[inner], rings[(inner + 1) % count]], -1
        )
        was, now = (
            np.abs(self._turns(x, self.mesh._looks, lines.reshape(-1, 3))[1]).mean()
            for x in (self.mesh.points, x)
        )
        return bool(now > was + math.radians(self._WORSE))

    def run(
        self,
        out: np.ndarray,
        tube: QuadTube,
        turn: str,
        circularize: float,
        spacing: float,
    ) -> Optional[float]:
        """Write *tube* straightened into *out*, as :meth:`QuadFlow.straighten` states the options;
        returns the twist it held, in degrees, or None where its loops turn out to be no tube's. A
        limb whose lines would run worse stays as it was."""
        own = [
            *tube.rings.ravel().tolist(),
            *(pole for pole in tube.poles if pole is not None),
        ]
        before = out[own]
        held = self._straighten(out, tube, turn, circularize, spacing)
        if (
            held is not None
            and not (circularize or spacing)
            and self._is_worse(out, tube)
        ):
            out[own], held = before, 0.0
        return held

    def _straighten(
        self,
        out: np.ndarray,
        tube: QuadTube,
        turn: str,
        circularize: float,
        spacing: float,
    ) -> Optional[float]:
        """What :meth:`run` does, whichever way the lines come out."""
        x, closed = self.mesh.points[tube.rings], tube.closed
        count = len(x)
        parts = [self._center(ring) for ring in x]
        areas = [area for _, _, area in parts]
        if min(areas) <= 1e-9 * max(areas):
            return None  # a loop bounding nothing has no plane to turn
        centers = np.array([p[0] for p in parts])
        normals = np.array([p[1] for p in parts])
        offsets = x - centers[:, None]
        held = [
            any(self.mesh._stays(v, tube.faces) for v in ring)
            for ring in tube.rings.tolist()
        ]
        walls = self._bands(x, closed)[1]
        # From loop to loop along the wall, not along its edges: a twist makes those longer.
        radii = np.linalg.norm(offsets, axis=2).mean(1)
        lengths = np.hypot(
            np.linalg.norm(np.roll(centers, -1, axis=0) - centers, axis=1),
            np.roll(radii, -1) - radii,
        )[: count if closed else -1]
        ways = self._ways(centers, normals, closed)
        limb = self._is_limb(tube)
        if not limb:
            offsets = self._in_line(
                offsets, normals, ways, lengths, walls, held, closed
            )
            x = centers[:, None] + offsets
        aims, keep = self._aims(centers, normals, offsets, held, lengths, walls, closed)
        before = self._crossed(x, ways, walls, closed)

        def solve(aims, keep, tolerance=0.0):
            """The loops facing *aims*, the twist out: ``(offsets, axes, tilts, spins, twist)``."""
            for attempt in range(self._FITS + 1):
                tilts = [self._between(n, t) for n, t in zip(normals, aims)]
                axes = np.array([r @ n for r, n in zip(tilts, normals)])
                level = np.array([q @ r.T for q, r in zip(offsets, tilts)])
                if tolerance > 0:
                    beside = [self._beside(ways, i, closed) for i in range(count)]
                    level = np.array(
                        [
                            q if stays else self._rounded(q, axis, along, tolerance)
                            for q, axis, along, stays in zip(level, axes, beside, held)
                        ]
                    )
                rings, spins, twist = self._untwisted(
                    level, centers, axes, ways, held, lengths, turn, closed
                )
                crossed = (
                    self._crossed(centers[:, None] + rings, ways, walls, closed)
                    & ~before
                )
                if not crossed.any() or attempt == self._FITS or all(keep):
                    return rings, axes, tilts, spins, twist
                # Loops squared inside a tight bend can cross: the two share the bend between them,
                # and their neighbors after them, until each fits.
                eased = aims.copy()
                for band in np.flatnonzero(crossed):
                    pair = (band, (band + 1) % count)
                    for i, j in (pair, pair[::-1]):
                        if not keep[i]:
                            eased[i] = self._unit(eased[i] + self._EASE * aims[j])
                aims = eased

        own = [k or self._angle(n, a) < 1e-6 for k, n, a in zip(keep, normals, aims)]
        kept = centers[:, None] + solve(normals, [True] * count)[0]
        slants = self._slanted(
            own, offsets, normals, aims, np.array(areas), ways, closed
        )
        chosen = np.where(slants[:, None], normals, aims)
        keep = [k or bool(slant) for k, slant in zip(keep, slants)]
        rings, axes, tilts, spins, twist = solve(chosen, keep, circularize)
        placed = centers[:, None] + rings
        if (
            self._corners(kept, ways, walls, closed)
            & self._corners(placed, ways, walls, closed)
        ).any():
            return None  # they go round a plate with a hole, say: its outline is its own shape
        turned = [not o and not slant for o, slant in zip(own, slants)]
        for i, ring in self._squared(
            placed, centers, aims, held, turned, walls, ways, closed
        ):
            placed[i] = ring
            centers[i], axes[i], _area = self._center(ring)
            rings[i] = ring - centers[i]
        if spacing > 0:
            placed = self._spaced(
                centers, axes, rings, held, lengths, walls, min(spacing, 1.0), closed
            )
        if limb:  # its shape is the surface it has
            onto = self._on_surface(placed, tube)
            for i, ring in enumerate(rings):
                if not (
                    circularize > 0 and self._is_round(np.linalg.norm(ring, axis=1))
                ):
                    placed[i] = onto[i]
        for i in range(count):
            if not held[i]:
                out[tube.rings[i]] = placed[i]
        for i, pole in ((0, tube.poles[0]), (count - 1, tube.poles[1])):
            if pole is not None and not held[i] and not limb:
                turn_by = self._about(axes[i], spins[i]) @ tilts[i]
                out[pole] = centers[i] + turn_by @ (self.mesh.points[pole] - centers[i])
        if (
            limb
        ):  # where the surface folds tightly, a vertex may land past its neighbors
            free = np.array(
                [v for ring, stays in zip(tube.rings, held) if not stays for v in ring]
            )
            if len(free):
                old, corners = self.mesh.points, self.mesh._corners_at(free)
                self.mesh._hold_faces(
                    out, old, self.mesh._normals, corners, free, old[free]
                )
        return math.degrees(twist)

    def _on_surface(self, x: np.ndarray, tube: QuadTube) -> np.ndarray:
        """The loops *x* of *tube* brought back onto the surface it had: each vertex to the point
        nearest it, about the old vertex nearest it among the loops beside its own."""
        old, count = self.mesh.points[tube.rings], len(x)
        near = np.empty(x.shape[:2], dtype=int)
        for i, ring in enumerate(x):
            beside = (
                range(i - 4, i + 5)
                if tube.closed
                else range(max(i - 4, 0), min(i + 5, count))
            )
            loops = sorted({k % count for k in beside})
            away = np.linalg.norm(old[loops].reshape(1, -1, 3) - ring[:, None], axis=2)
            near[i] = tube.rings[loops].ravel()[away.argmin(1)]
        spots = self.mesh._nearest_on(
            x.reshape(-1, 3), self.mesh._surface_near(self.mesh.points, near.ravel())
        )
        return spots.reshape(x.shape)

    @staticmethod
    def _beside(ways: np.ndarray, i: int, closed: bool) -> List[np.ndarray]:
        """The directions of the steps before and after loop *i*."""
        if closed:
            return [ways[i - 1], ways[i]]
        return [ways[k] for k in (i - 1, i) if 0 <= k < len(ways)]

    @staticmethod
    def _drawn(offsets: np.ndarray, way: np.ndarray) -> np.ndarray:
        """A loop as seen along *way*: its vertices as complex numbers, turned any way round."""
        u = np.eye(3)[np.argmin(np.abs(way))]
        u = LoopGeometry._unit(u - (u @ way) * way)
        flat = offsets @ u + 1j * (offsets @ LoopGeometry._crosses(way, u))
        return flat / max(float(np.linalg.norm(flat)), 1e-300)

    @staticmethod
    def _unlike(a: np.ndarray, b: np.ndarray) -> float:
        """How far two loops are from one shape, whatever their sizes and however far one is spun."""
        return math.sqrt(max(0.0, 1 - abs(np.vdot(a, b)) ** 2))

    @classmethod
    def _slanted(
        cls, own, offsets, normals, aims, areas, ways, closed: bool
    ) -> np.ndarray:
        """Which of the loops that are not their *own* aim are cut on a slant through a wall that
        runs straight already, so must not be turned.

        Told by the areas from one loop to the next. As seen along the step between them, a cut
        shows the area the wall has there, though its own is larger; a loop turned as a whole has
        kept its own, and shows less (the pinch). In a run with a pinch the shape has the last word,
        since the areas mislead where the tube narrows too: a turned loop has kept its shape as well,
        where a cut is drawn out. (That one was turned it says only of a tube that at least half
        stands square: one square loop is no measure of forty that lean.) One that leans as those
        beside it do tells nothing, and goes with the nearest loop that does; a run that leans all
        one way (a sheared duct, a swept wing) stays."""
        count, bands = len(own), len(ways)
        facing = np.abs(np.einsum("ij,ij->i", normals[:bands], ways))
        ahead = np.abs(
            np.einsum("ij,ij->i", np.roll(normals, -1, axis=0)[:bands], ways)
        )
        after = np.roll(areas, -1)[:bands]
        floor = 1e-6 * areas.max()

        def change(a, b):
            return np.log(np.maximum(b, floor) / np.maximum(a, floor))

        def step_out(changes):
            """How far a loop stands out from those beside it: from each, or from the trend through
            them, which tells more where the tube narrows."""
            return np.array([np.abs(changes).sum(), np.abs(changes[0] - changes[-1])])

        # What a loop alone in its lean would show less than those beside it.
        alone = -2 * np.log(np.maximum(np.einsum("ij,ij->i", normals, aims), 1e-6))
        shown, held = (
            change(facing * areas[:bands], ahead * after),
            change(areas[:bands], after),
        )
        out = np.zeros(count, dtype=bool)
        for run in cls._runs([not o for o in own], closed):
            says = []
            for i in run:
                beside = (
                    [i - 1, i] if closed or 0 < i < count - 1 else [min(i, bands - 1)]
                )
                more = step_out(shown[beside]) - step_out(held[beside])
                pinch, cut = more.max(), -more.min()
                pinched = pinch > max(1e-3, cls._ALONE * alone[i], cut)
                says.append(1 if pinched else -1 if cut > 1e-3 else 0)
            ends = [
                i % count for i in (run[0] - 1, run[-1] + 1) if closed or 0 <= i < count
            ]
            models = [cls._drawn(offsets[i], normals[i]) for i in ends if own[i]]
            if 1 in says and models:
                for k, i in enumerate(run):
                    whole, seen = (
                        min(
                            cls._unlike(cls._drawn(offsets[i], way), model)
                            for model in models
                        )
                        for way in (normals[i], aims[i])
                    )
                    if says[k] and seen < cls._LIKE * whole:
                        says[k] = -1
                    elif says[k] and whole < cls._LIKE * seen and 2 * sum(own) >= count:
                        says[k] = 1
            told = [k for k, say in enumerate(says) if say]
            for k, i in enumerate(run):
                # Of two as near, the one that would leave it: the same from either end.
                nearest = min((abs(t - k) for t in told), default=None)
                out[i] = nearest is None or any(
                    says[t] < 0 for t in told if abs(t - k) == nearest
                )
        return out

    @classmethod
    def _corners(cls, x: np.ndarray, ways, walls, closed: bool) -> np.ndarray:
        """At which loops one lengthwise edge run turns a corner where another runs on, by more
        than a hose's own path turns there: outside its knee they turn with it, inside they run
        on. (A plate's section has corners. At a shoulder set off to one side they do too, on a
        tube with ends.)"""
        steps = (np.roll(x, -1, axis=0) if closed else x[1:]) - (
            x if closed else x[:-1]
        )
        sizes = np.linalg.norm(steps, axis=2)
        # The shorter an edge is beside the rest of its band, the less its direction says: on the
        # inside of a tight bend a small wobble turns it far.
        shares = sizes / np.maximum(sizes.mean(1, keepdims=True), 1e-12)
        out = np.zeros(len(x), dtype=bool)
        for i in range(0 if closed else 1, len(steps)):
            if not (closed or (walls[i - 1] and walls[i])):
                continue
            a, b = steps[i - 1], steps[i]
            turns = np.degrees(
                np.arctan2(np.linalg.norm(cls._crosses(a, b), axis=1), (a * b).sum(1))
            )
            spread = np.ptp(
                turns * np.minimum(1, 2 * np.minimum(shares[i - 1], shares[i]))
            )
            if spread > cls._CORNER:
                knee = cls._angle(ways[i - 1], ways[i]) if cls._is_smooth(x[i]) else 0.0
                out[i] = spread > cls._CORNER + knee
        return out

    @classmethod
    def _squared(cls, x, centers, aims, held, turned, walls, ways, closed):
        """``(loop, its points)`` of each loop of *x* that a slide along the wall squares to the
        path: only where the wall runs straight there, so that no edge leaves it."""
        count, sides = len(x), x.shape[1]
        radii = np.linalg.norm(x - centers[:, None], axis=2).mean(1)
        # How far each vertex stands off the line between those before and after it.
        before, after = np.roll(x, 1, axis=0), np.roll(x, -1, axis=0)
        chord = after - before
        chord = chord / np.maximum(np.linalg.norm(chord, axis=2), 1e-12)[..., None]
        off = np.linalg.norm(cls._crosses(x - before, chord), axis=2)
        out = x.copy()
        moved = []
        for i in range(count):
            inner = closed or 0 < i < count - 1
            if held[i] or turned[i] or not inner or not (walls[i - 1] and walls[i]):
                continue
            heights = (x[i] - centers[i]) @ aims[i]
            if np.abs(heights).max() <= cls._ROUND * radii[i]:
                continue  # square already
            ring = np.empty((sides, 3))
            for j in range(sides):
                limit = cls._TRUE * radii[i]
                point = cls._met(
                    x[:, j], i, centers[i], aims[i], off[:, j], limit, closed
                )
                if point is None:
                    break
                ring[j] = point
            else:
                out[i] = ring
                moved.append(i)
        crossed_before = cls._crossed(x, ways, walls, closed)
        while moved:
            crossed = cls._crossed(out, ways, walls, closed) & ~crossed_before
            back = [i for i in moved if crossed[i % len(crossed)] or crossed[i - 1]]
            if not back:
                break
            out[back] = x[back]
            moved = [i for i in moved if i not in back]

        def uneven(x, bands):
            """How much the edges of a band differ in length: not at all between parallel loops."""
            steps = (np.roll(x, -1, axis=0) if closed else x[1:]) - (
                x if closed else x[:-1]
            )
            sizes = np.linalg.norm(steps[bands], axis=2)
            return np.abs(sizes - sizes.mean(1, keepdims=True)).sum()

        # Loops parallel to those beside them (a sheared duct) are in order as they are.
        done = []
        for run in cls._runs([i in moved for i in range(count)], closed):
            bands = cls._bands_at(run, count, closed)
            if uneven(out, bands) < 0.9 * uneven(x, bands):
                done += [(i, out[i]) for i in run]
        return done

    @staticmethod
    def _runs(marked: Sequence[bool], closed: bool) -> List[List[int]]:
        """The runs of neighboring loops that are *marked*; round the start too where *closed*."""
        marked, count = list(marked), len(marked)
        start = marked.index(False) if closed and False in marked else 0
        runs: List[List[int]] = [[]]
        for i in ((start + k) % count for k in range(count)):
            if marked[i]:
                runs[-1].append(i)
            elif runs[-1]:
                runs.append([])
        return [run for run in runs if run]

    @staticmethod
    def _bands_at(run: List[int], count: int, closed: bool) -> List[int]:
        """The steps from loop to loop that the loops of *run* are at either end of."""
        return sorted(
            {b % count for i in run for b in (i - 1, i) if closed or 0 <= b < count - 1}
        )

    @staticmethod
    def _met(line, i, center, normal, off, limit, closed) -> Optional[np.ndarray]:
        """Where the polyline *line* meets the plane at *center*, going out from its vertex *i*;
        None where it bends (*off* its neighbors by more than *limit*) or ends on the way."""
        count = len(line)
        height = float((line[i] - center) @ normal)
        if abs(height) < 1e-9 * max(limit, 1e-12):
            return line[i]
        for step in (1, -1):
            at, here = i, height
            for _ in range(count - 1):
                then = at + step
                if off[at] > limit or not (closed or 0 <= then < count):
                    break
                then %= count
                there = float((line[then] - center) @ normal)
                if abs(there) >= abs(here) and there * here > 0:
                    break  # leading away
                if there * here <= 0:
                    return line[at] + (line[then] - line[at]) * (here / (here - there))
                at, here = then, there
        return None

    @classmethod
    def _in_line(
        cls, offsets, axes, ways, lengths, walls, held, closed: bool
    ) -> np.ndarray:
        """The loops with each vertex that stands off its lengthwise edge line slid back to it,
        round its own loop. Only so far as the line turns the other way beside it, so one that
        curves stays; and the furthest out first, so that it goes back and not those beside it.
        What a loop is turned by as a whole is twist, and left; and over a flat face, between a
        hole and an outline say, a line has no one way to run."""
        count = len(offsets)
        rounds = [cls._is_round(np.linalg.norm(ring, axis=1)) for ring in offsets]
        free = [
            not stays and (is_round or cls._slides(ring))
            for ring, stays, is_round in zip(offsets, held, rounds)
        ]
        inner = np.arange(count) if closed else np.arange(1, count - 1)
        stuck = ~(np.array(free)[inner] & walls[inner - 1] & walls[inner])
        if len(inner) < (3 if closed else 1) or stuck.all() or offsets.shape[1] < 6:
            return offsets

        def round_from(a, b, axis):
            """How far round *axis* each vertex of *b* stands from its own of *a*, but for what the
            whole loop does."""
            a = a @ cls._about(axis, cls._spin(a, b, axis)).T
            stands = np.arctan2(
                cls._crosses(a, b) @ axis, (a * b).sum(1) - (a @ axis) * (b @ axis)
            )
            return stands - np.median(stands)

        steps = []  # how far round each vertex stands from the one before it on its line
        for i, over in enumerate(cls._frames(offsets, axes, ways, closed)):
            a, b, axis = offsets[i], offsets[(i + 1) % count], axes[(i + 1) % count]
            # Each in its own plane; or as seen along the step, where one is cut on a slant.
            looks = round_from(a @ over.T, b, axis), round_from(a, b, ways[i])
            steps.append(min(looks, key=lambda stands: np.abs(stands).sum()))
        steps = np.array(steps)
        widths = np.asarray(lengths)[:, None]
        before, after = widths[inner - 1], widths[inner]
        moves = np.zeros(offsets.shape[:2])
        none = np.full((1, offsets.shape[1]), np.nan)

        def beside(rows):
            if closed:
                return np.roll(rows, 1, axis=0), np.roll(rows, -1, axis=0)
            return np.concatenate([none, rows[:-1]]), np.concatenate([rows[1:], none])

        for _ in range(cls._PUSHES):
            off = (steps[inner - 1] * after - steps[inner] * before) / np.maximum(
                before + after, 1e-12
            )
            against = np.array([-side * np.sign(off) for side in beside(off)])
            ends = np.isnan(against).all(0)
            far = np.where(
                ends, np.abs(off), 2 * np.nan_to_num(against, nan=-1.0).max(0)
            )
            far = np.clip(far, 0, np.abs(off))
            far[stuck] = 0
            far[far < math.radians(cls._PUSHED)] = 0
            back, on = (np.nan_to_num(side) for side in beside(far))
            go = np.where((far > back) & (far >= on), -np.sign(off) * far, 0)
            if not go.any():
                break
            moves[inner] += go
            steps[inner - 1] += go
            steps[inner] -= go
        out = offsets.copy()
        for i in np.flatnonzero(moves.any(1)):
            out[i] = cls._pushed(offsets[i], axes[i], moves[i], rounds[i])
        return out

    @classmethod
    def _untwisted(cls, level, centers, axes, ways, held, lengths, turn, closed):
        """``(the loops with the twist out, how far each turned, the twist they held)``. Where the
        edges get no shorter there is no twist to take out."""
        count = len(level)

        def length(rings):
            x = centers[:, None] + rings
            steps = (np.roll(x, -1, axis=0) if closed else x[1:]) - (
                x if closed else x[:-1]
            )
            return np.linalg.norm(steps, axis=2).sum()

        def turned(rings, spins, slides):
            return np.array(
                [
                    q
                    if abs(s) <= 1e-9
                    else cls._slid(q, a, s)
                    if slide
                    else q @ cls._about(a, s).T
                    for q, a, s, slide in zip(rings, axes, spins, slides)
                ]
            )

        carried = cls._frames(level, axes, ways, closed)
        spins, twist = cls._spins(level, axes, carried, held, lengths, turn, closed)
        slides = [cls._slides(q) for q in level]
        rings, total = level, np.zeros(count)
        if any(slides):
            # An oval that corkscrews as a shape turns back as a whole; the rest is slid.
            whole = cls._shape_spins(
                level, axes, carried, slides, held, lengths, turn, closed
            )
            if whole is not None:
                trial = turned(level, whole, [False] * count)
                if length(trial) < length(level) * (1 - 1e-6):
                    rings, total = trial, whole
                    spins, _ = cls._spins(
                        rings, axes, carried, held, lengths, turn, closed
                    )
        # A loop slid along an oval turns by its shape too: what that leaves is measured again.
        for _ in range(5):
            rings = turned(rings, spins, slides)
            total = total + spins
            if not any(slides):
                break
            still = [stays or abs(s) <= 1e-9 for stays, s in zip(held, total)]
            spins, _twist = cls._spins(
                rings, axes, carried, still, lengths, turn, closed
            )
            if np.abs(spins).max() < 1e-5:
                break
        if length(rings) >= length(level) * (1 - 1e-9):
            return level, np.zeros(count), 0.0
        return rings, total, twist

    @classmethod
    def _ways(
        cls, centers: np.ndarray, normals: np.ndarray, closed: bool
    ) -> np.ndarray:
        """The unit direction from each loop to the next, told along the loops' own normals: a tube
        that folds back into itself (a lip) runs on, it does not turn round."""
        after = np.roll(centers, -1, axis=0) if closed else centers[1:]
        facing = normals + np.roll(normals, -1, axis=0)
        ways = np.array([cls._unit(b - a) for a, b in zip(centers, after)]).reshape(
            -1, 3
        )
        back = (ways * facing[: len(ways)]).sum(1) < 0
        ways[back] *= -1
        return ways

    @classmethod
    def _aims(cls, centers, normals, offsets, held, lengths, walls, closed):
        """``(the direction each loop should face, which must keep their own)``: square to the
        path where a loop stands off it; its own where it is already between the two directions
        it joins, and always where it is held, an end, or supports one."""
        count = len(centers)
        ways = cls._ways(centers, normals, closed)
        radii = np.linalg.norm(offsets, axis=2).mean(1)

        def band(i):  # the step after loop i, or None past an end
            return i % count if closed else (i if 0 <= i < count - 1 else None)

        def is_wall(i):
            return band(i) is not None and walls[band(i)]

        keep = [held[i] or not (is_wall(i - 1) and is_wall(i)) for i in range(count)]
        keep = cls._with_support(keep, normals, radii, lengths, closed)
        aims = normals.copy()
        for i in range(count):
            if keep[i]:
                continue
            a, b = ways[band(i - 1)], ways[band(i)]
            outside = (
                cls._angle(normals[i], a) + cls._angle(normals[i], b) - cls._angle(a, b)
            )
            middle = cls._unit(a + b)
            if outside > cls._KEEP_TILT and middle.any():
                aims[i] = middle
        return aims, keep

    @classmethod
    def _with_support(cls, keep, normals, radii, lengths, closed) -> List[bool]:
        """*keep* with the loops that support a kept one: beside it, and facing as it does."""
        keep, count = list(keep), len(keep)
        for order, back in ((range(count), -1), (range(count - 1, -1, -1), 1)):
            for i in order:
                j = i + back
                if keep[i] or not (closed or 0 <= j < count) or not keep[j % count]:
                    continue
                gap = lengths[min(i, j) % count]
                parallel = cls._angle(normals[i], normals[j % count]) < cls._KEEP_TILT
                keep[i] = parallel and gap < cls._SUPPORT * radii[i]
        return keep

    @classmethod
    def _spaced(
        cls, centers, axes, offsets, held, lengths, walls, amount, closed
    ) -> np.ndarray:
        """The loops slid *amount* of the way along their path to an even spacing, each carried
        there square to the path with the profile the tube has at that place."""
        count = len(centers)
        placed = centers[:, None] + offsets
        ways = cls._ways(centers, axes, closed)
        radii = np.linalg.norm(offsets, axis=2).mean(1)
        gaps = np.linalg.norm(
            np.diff(np.vstack([centers, centers[:1]]), axis=0), axis=1
        )
        flare = np.degrees(np.arctan2(np.roll(radii, -1) - radii, gaps))  # of each band
        stay = []
        for i in range(count):
            inner = closed or 0 < i < count - 1
            stay.append(
                held[i]
                or not inner
                or not (walls[i - 1] and walls[i])
                or abs(flare[i] - flare[i - 1]) > cls._FOLD
                or cls._angle(ways[i - 1], ways[i]) > cls._MITER
            )
        stay = cls._with_support(stay, axes, radii, lengths, closed)
        stops = [i for i in range(count) if stay[i]]
        if closed:
            stops = stops or [0]
            stops.append(stops[0] + count)
        for a, b in zip(stops, stops[1:]):
            if b - a < 2:
                continue
            run = [i % count for i in range(a, b + 1)]
            # Loops face by their vertex order, which may be back along the run.
            ahead = centers[run[1]] - centers[run[0]]
            onward = 1.0 if ahead @ ways[run[0]] >= 0 else -1.0
            faced = onward * axes[run]
            # Where a loop is slanted (a cut end) the path runs on, not the way the loop faces.
            tangents = faced.copy()
            slanted = np.zeros(len(run), dtype=bool)
            for k, i, on, by in (
                (0, run[0], run[0], run[0] - 1),
                (-1, run[-1], run[-2], run[-1]),
            ):
                way, beyond = onward * ways[on], onward * ways[by % len(ways)]
                if (closed or 0 < i < count - 1) and cls._angle(
                    way, beyond
                ) <= cls._MITER:
                    way = cls._unit(way + beyond)  # the path runs on through this loop
                slanted[k] = cls._angle(tangents[k], way) > 15
                if slanted[k]:
                    tangents[k] = way
            ends = placed[[run[0], run[-1]]]
            for share in (amount, amount / 2, amount / 4):
                at, facing, profile = cls._along(
                    centers[run], tangents, faced, offsets[run], slanted, share
                )
                between = np.diff(
                    np.vstack([centers[run[:1]], at, centers[run[-1:]]]), axis=0
                )
                for _attempt in range(cls._FITS):
                    moved = at[:, None] + np.array(
                        [profile(k, way) for k, way in enumerate(facing)]
                    )
                    rows = np.concatenate([ends[:1], moved, ends[1:]])
                    crossed = (
                        np.einsum("ijk,ik->ij", np.diff(rows, axis=0), between) <= 0
                    ).any(1)
                    if not crossed.any():
                        break
                    # As where they were squared: loops that would cross share the bend.
                    wide = np.vstack([tangents[:1], facing, tangents[-1:]])
                    for band in np.flatnonzero(crossed):
                        for i, j in ((band, band + 1), (band + 1, band)):
                            if 0 < i <= len(facing):
                                facing[i - 1] = cls._unit(
                                    facing[i - 1] + cls._EASE * wide[j]
                                )
                if not crossed.any():
                    placed[run[1:-1]] = moved
                    break
        return placed

    @classmethod
    def _along(cls, centers, tangents, axes, offsets, slanted, amount):
        """``(centers, directions, profile)`` of the loops between the first and the last, *amount*
        of the way to an even spacing on the path through *centers* along *tangents*;
        ``profile(k, way)`` is the *k*-th one's offsets as it faces *way*."""
        bands = len(centers) - 1
        fine = 32  # path samples a band
        t = np.linspace(0, 1, fine + 1)[:, None]
        chords = np.linalg.norm(np.diff(centers, axis=0), axis=1)

        def path(i, t):
            """The path in band *i*, at *t* (a column) of the way."""
            u, v = tangents[i] * chords[i], tangents[i + 1] * chords[i]
            return (
                (2 * t**3 - 3 * t**2 + 1) * centers[i]
                + (t**3 - 2 * t**2 + t) * u
                + (3 * t**2 - 2 * t**3) * centers[i + 1]
                + (t**3 - t**2) * v
            )

        samples = np.concatenate(
            [path(i, t[:-1]) for i in range(bands)] + [centers[-1:]]
        )
        along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))]
        now = along[::fine]
        # Loops are wanted where the path is long and where it turns; the turn is eased over about
        # a radius each way, so the spacing opens gradually out of a bend.
        radius = float(np.linalg.norm(offsets, axis=2).mean())
        turns = [cls._angle(a, b) for a, b in zip(tangents, tangents[1:])]
        even = np.linspace(0, along[-1], 64 * bands + 1)
        band_of = np.clip(np.searchsorted(now, even, side="right") - 1, 0, bands - 1)
        turning = np.radians(turns)[band_of] / np.diff(now)[band_of] * radius
        reach = int(min(3 * radius / even[1], len(even) - 1))
        kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) * even[1] / radius) ** 2)
        turning = np.convolve(
            np.pad(turning, reach, mode="edge"), kernel / kernel.sum(), "valid"
        )
        wanted = 1 + cls._BEND * turning
        filled = np.r_[0.0, np.cumsum((wanted[1:] + wanted[:-1]) / 2 * np.diff(even))]
        target = np.interp(np.linspace(0, filled[-1], bands + 1), filled, even)
        spots = []
        for place in ((1 - amount) * now + amount * target)[1:-1]:
            i = int(
                np.clip(np.searchsorted(now, place, side="right") - 1, 0, bands - 1)
            )
            within = slice(i * fine, (i + 1) * fine + 1)
            spots.append((i, float(np.interp(place, along[within], t[:, 0]))))

        def profile(k, way):
            """From the loops either side; not from a slanted one, which is stretched."""
            i, f = spots[k]
            sides = [(1 - f, i), (f, i + 1)]
            sides = [side for side in sides if not slanted[side[1]]] or sides
            total = sum(weight for weight, _ in sides)
            if total < 1e-9:
                sides, total = [(1.0, sides[0][1])], 1.0
            return sum(
                weight / total * offsets[j] @ cls._between(axes[j], way).T
                for weight, j in sides
            )

        at = np.array([path(i, np.array([[f]]))[0] for i, f in spots])
        facing = np.array(
            [cls._unit((1 - f) * tangents[i] + f * tangents[i + 1]) for i, f in spots]
        )
        return at, facing, profile

    @classmethod
    def _frames(cls, level, axes, ways, closed) -> List[np.ndarray]:
        """The rotation that takes each loop's frame to the next one's: what a loop is twisted
        against. Over the step between them, as a pipe's wall runs; straight from one to the next,
        for sections that stand slanted to their path (a swept wing's); or the way the plane the
        path bends in turns, for a coil's, which keep their place to it. The one the loops
        themselves turn least against."""
        count = len(level)
        direct = [
            cls._between(axes[i], axes[(i + 1) % count]) for i in range(len(ways))
        ]
        straight = [
            cls._carried(axes[i], way, axes[(i + 1) % count])
            for i, way in enumerate(ways)
        ]
        planes: List[Optional[np.ndarray]] = [None] * count
        inner = range(count) if closed else range(1, count - 1)
        for i in inner:
            off = cls._crosses(ways[i - 1], ways[i])
            off = off - (off @ axes[i]) * axes[i]
            if np.linalg.norm(off) > math.sin(math.radians(1)):
                planes[i] = cls._unit(off)
        bends = [i for i in inner if planes[i] is not None]
        found = [straight, direct]
        if len(bends) >= max(3, 0.8 * len(inner)):
            steps = cls._standing(planes, axes, straight, closed)
            if (
                not closed
            ):  # past the first and the last bend it goes on turning as it did
                steps[: bends[0]] = steps[bends[0]]
                steps[bends[-1] :] = steps[bends[-1] - 1]
            found.append(
                [
                    cls._about(axes[(i + 1) % count], step) @ over
                    for i, (step, over) in enumerate(zip(steps, straight))
                ]
            )

        def turning(carried):
            return sum(
                abs(
                    cls._spin(
                        level[i] @ over.T, level[(i + 1) % count], axes[(i + 1) % count]
                    )
                )
                for i, over in enumerate(carried)
            )

        return min(found, key=lambda carried: round(turning(carried), 6))

    @classmethod
    def _spins(
        cls, level, axes, carried, held, lengths, turn, closed
    ) -> Tuple[np.ndarray, float]:
        """``(how far each loop turns about its axis, the twist the tube held)``, in radians.
        *carried* takes each loop's frame to the next one's."""
        count = len(level)
        steps = [
            cls._spin(level[i] @ over.T, level[(i + 1) % count], axes[(i + 1) % count])
            for i, over in enumerate(carried)
        ]
        return cls._evened(steps, held, lengths, turn, closed)

    @classmethod
    def _shape_spins(cls, level, axes, carried, slides, held, lengths, turn, closed):
        """As :meth:`_spins`, of the loops' shapes in place of their vertices: how far each one's
        long axis turns. None where they have none, or it does not turn."""
        long: List[Optional[np.ndarray]] = []
        for ring, axis, slide in zip(level, axes, slides):
            edges = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
            weights = edges + np.roll(edges, 1)
            spread, ways = np.linalg.eigh((ring * weights[:, None]).T @ ring)
            long.append(
                ways[:, 2] if slide and spread[2] > cls._LONG**2 * spread[1] else None
            )
        if sum(way is not None for way in long) < 2:
            return None
        steps = cls._standing(long, axes, carried, closed)
        spins, twist = cls._evened(steps, held, lengths, turn, closed)
        return spins if twist > math.radians(1) else None

    @staticmethod
    def _standing(marks, axes, carried, closed: bool) -> np.ndarray:
        """How far the line each loop is marked with (None where it has none) stands round from
        the one before, in radians, at each step: between two marked loops, evenly. A line has two
        ends, so it never stands more than a quarter round."""
        count, steps = len(marks), np.zeros(len(carried))
        over, since = np.eye(3), None
        first = next(i for i, mark in enumerate(marks) if mark is not None)
        for i in range(first, first + count + 1 if closed else count):
            if i > first:
                over = carried[(i - 1) % count] @ over
            mark = marks[i % count]
            if mark is None:
                continue
            if since is not None:
                at, last = axes[i % count], over @ marks[since % count]
                angle = math.atan2(
                    float(LoopGeometry._crosses(last, mark) @ at), float(last @ mark)
                )
                angle -= math.pi * round(angle / math.pi)
                for k in range(since, i):
                    steps[k % count] = angle / (i - since)
            over, since = np.eye(3), i
        return steps

    @staticmethod
    def _evened(steps, held, lengths, turn, closed) -> Tuple[np.ndarray, float]:
        """``(how far each loop turns, the twist held)`` for loops that stand *steps* round from
        one to the next: to where the end that stays does, or evenly between those that must."""
        count = len(steps) if closed else len(steps) + 1
        stands = np.r_[
            0.0, np.cumsum(steps)
        ]  # how far each loop stands round from the first
        along = np.r_[0.0, np.cumsum(lengths)]
        if (
            closed
        ):  # what is left once round has nowhere to go: every step takes its share
            stands = (stands - stands[-1] * along / max(along[-1], 1e-12))[:-1]
            along = along[:-1]
        twist = float(np.ptp(stands))
        fixed = [i for i in range(count) if held[i]]
        if turn == "neither" and not closed:
            fixed = sorted({0, count - 1, *fixed})
        if fixed and closed:
            whole = float(np.sum(lengths))
            wide = [along[i] + k * whole for k in (-1, 0, 1) for i in fixed]
            aims = np.interp(along, wide, [stands[i] for _ in range(3) for i in fixed])
        elif fixed:
            aims = np.interp(along, along[fixed], stands[fixed])
        else:
            middle = float(np.median(stands))
            if closed:
                aim = middle
            else:
                ends = [stands[0], stands[-1]]
                # As many in line with either (an even twist): the first stays, by its vertices.
                if abs(ends[1] - middle) < abs(ends[0] - middle) - math.radians(1):
                    ends.reverse()
                aim = {"auto": ends[0], "other": ends[1], "both": sum(ends) / 2}[turn]
            aims = np.full(count, aim)
        return aims - stands, twist

    @staticmethod
    def _crossed(x: np.ndarray, ways, walls, closed: bool) -> np.ndarray:
        """Which wall bands have an edge running back against the path: loops that cross."""
        steps = (np.roll(x, -1, axis=0) if closed else x[1:]) - (
            x if closed else x[:-1]
        )
        ahead = np.einsum("ijk,ik->ij", steps, ways)
        signs = np.sign(ahead.mean(1))[:, None]
        return walls & ((ahead * signs) <= 0).any(1)

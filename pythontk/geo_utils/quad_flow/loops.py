# !/usr/bin/python
# coding=utf-8
"""Loops of vertices as shapes: where one stands and faces, how far it is turned, its outline as a
curve. What every rule of :class:`~pythontk.geo_utils.quad_flow.flow.QuadFlow` measures with."""

import math
from typing import Optional, Sequence, Tuple

import numpy as np


class LoopGeometry:
    """Rotations, and closed loops ``(vertices, 3)`` as shapes."""

    #: The least share of a band's edge length that runs one way for the band to give the path a
    #: direction: 1 is a straight wall, 0 a flat washer, whose edges point every way.
    _WALL = 0.5
    #: The radius spread up to which a loop counts as round, and may turn as a whole.
    _ROUND = 0.02
    #: How far the surface folds over an edge, in degrees, for that edge to be a feature: what
    #: stands on it stays, and no quad was cut in two along it.
    _HARD = 40.0
    #: How far a loop may be from flat, in edges: a pipe's loops are, a limb's are not.
    _FLAT = 0.05

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        length = math.sqrt(float(v @ v))
        return v / length if length > 1e-12 else np.zeros(3)

    @staticmethod
    def _crosses(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """``np.cross`` along the last axis, without the checks that make up most of its time on
        the few rows of a loop."""
        a, b = np.broadcast_arrays(a, b)
        ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
        bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
        return np.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], -1)

    @staticmethod
    def _cross(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float, float]:
        """The cross product of two vectors, and its length: ``np.cross`` takes ten times as long
        on two, and this is asked for every loop."""
        (ax, ay, az), (bx, by, bz) = a.tolist(), b.tolist()
        x, y, z = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        return x, y, z, math.sqrt(x * x + y * y + z * z)

    @classmethod
    def _angle(cls, a: np.ndarray, b: np.ndarray) -> float:
        """The angle between two unit vectors, in degrees."""
        return math.degrees(math.atan2(cls._cross(a, b)[3], float(a @ b)))

    @staticmethod
    def _about(axis: Sequence[float], angle: float) -> np.ndarray:
        """The rotation by *angle* (radians) about a unit *axis*."""
        x, y, z = (float(v) for v in axis)
        s, c = math.sin(angle), math.cos(angle)
        k = 1 - c
        return np.array(
            [
                [c + k * x * x, k * x * y - s * z, k * x * z + s * y],
                [k * x * y + s * z, c + k * y * y, k * y * z - s * x],
                [k * x * z - s * y, k * y * z + s * x, c + k * z * z],
            ]
        )

    @classmethod
    def _between(cls, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The least rotation taking unit *a* to unit *b*."""
        x, y, z, size = cls._cross(a, b)
        if size < 1e-12:
            return np.eye(3)
        return cls._about(
            (x / size, y / size, z / size), math.atan2(size, float(a @ b))
        )

    @classmethod
    def _carried(cls, a: np.ndarray, way: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The rotation taking a loop that faces *a* to the next, facing *b*, by the direction *way*
        of the step between them. Straight from *a* to *b* would roll it where a path of mitered
        runs turns out of its plane: the walls run along the step."""
        if not way.any():
            return cls._between(a, b)
        return cls._between(way, b) @ cls._between(a, way)

    @classmethod
    def _center(cls, ring: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """``(center, normal, area)`` of a closed loop, by the area it bounds: vertices crowded on
        one side pull neither. A round loop's center is its circle's. The normal follows the
        vertex order."""
        middle = ring.mean(0)
        a = ring - middle
        b = np.roll(a, -1, axis=0)
        cross = cls._crosses(a, b)
        total = cross.sum(0)
        size = np.linalg.norm(total)
        if size < 1e-12:
            return middle, np.zeros(3), 0.0
        normal = total / size
        center = ((cross @ normal)[:, None] * (a + b)).sum(0) / (3 * size)
        if len(ring) >= 8:
            flat = a - np.outer(a @ normal, normal)
            u = cls._unit(flat[np.argmax((flat**2).sum(1))])
            xy = np.stack([flat @ u, flat @ cls._crosses(normal, u)], -1)
            fit = np.linalg.lstsq(
                np.c_[2 * xy, np.ones(len(xy))], (xy**2).sum(1), rcond=None
            )[0]
            if cls._is_round(np.linalg.norm(xy - fit[:2], axis=1)):
                center = fit[0] * u + fit[1] * cls._crosses(normal, u)
        return middle + center, normal, size / 2

    @classmethod
    def _off_flat(cls, rings: np.ndarray) -> np.ndarray:
        """How far the vertices of each loop of *rings* stand off its plane at most, in edges."""
        x = rings - rings.mean(1, keepdims=True)
        after = np.concatenate([x[:, 1:], x[:, :1]], 1)
        normals = cls._crosses(x, after).sum(1)
        normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-300)[:, None]
        edges = np.linalg.norm(after - x, axis=2).mean(1)
        return np.abs(np.einsum("ijk,ik->ij", x, normals)).max(1) / np.maximum(
            edges, 1e-300
        )

    @classmethod
    def _is_round(cls, radii: np.ndarray) -> bool:
        return bool(np.ptp(radii) <= 2 * cls._ROUND * radii.mean())

    @staticmethod
    def _spin(a: np.ndarray, b: np.ndarray, axis: np.ndarray) -> float:
        """The turn about *axis* (radians) that best takes the offsets *a* to *b*."""
        # The offsets' summed cross products, read off their one 3x3 product.
        m = a.T @ b
        off = np.array([m[1, 2] - m[2, 1], m[2, 0] - m[0, 2], m[0, 1] - m[1, 0]])
        return math.atan2(float(off @ axis), float(np.trace(m)))

    @classmethod
    def _is_smooth(cls, ring: np.ndarray) -> bool:
        """Whether a loop is round or an oval, with no corner."""
        offsets = ring - cls._center(ring)[0]
        return len(ring) > 5 and (
            cls._is_round(np.linalg.norm(offsets, axis=1)) or cls._slides(offsets)
        )

    @classmethod
    def _slides(cls, offsets: np.ndarray) -> bool:
        """Whether a loop turns by sliding along its own outline: an oval's shape must not turn
        with its vertices. A round loop turns as a whole, and so does one with corners, whose
        vertices are its shape: one that turns far more sharply than the vertices beside it, or
        has edges crowded about it (a bevel)."""
        if len(offsets) < 8 or cls._is_round(np.linalg.norm(offsets, axis=1)):
            return False
        edges = np.roll(offsets, -1, axis=0) - offsets
        lengths = np.linalg.norm(edges, axis=1)
        if lengths.min() < 1e-9 * lengths.sum():
            return False
        after = edges / lengths[:, None]
        before = np.roll(after, 1, axis=0)
        turns = np.degrees(
            np.arctan2(
                np.linalg.norm(cls._crosses(before, after), axis=1),
                (before * after).sum(1),
            )
        )
        beside = (np.roll(turns, 1) + np.roll(turns, -1)) / 2
        if ((turns > 30) & (turns > 3 * beside)).any():
            return False
        uneven = lengths / np.roll(lengths, 1)
        return bool(max(uneven.max(), 1 / uneven.min()) <= 2.5)

    @staticmethod
    def _curve(
        points: np.ndarray, closed: bool = False, knots: Optional[np.ndarray] = None
    ):
        """``(shares, at)`` of a smooth curve through *points*: where each stands along it (its
        share of the length, or as *knots* say), and the function giving the curve's points at an
        array of such places."""
        x = np.vstack([points, points[:1]]) if closed else points
        if knots is None:
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
            s = s / max(s[-1], 1e-12)
        else:
            s = knots
        if np.diff(s).min() < 1e-9 * (s[-1] - s[0]) or s[-1] - s[0] < 1e-12:
            return None, None  # vertices on one spot: no way along it
        if closed:
            wide_s = np.r_[s[-2] - 1, s, 1 + s[1]]
            wide = np.vstack([x[-2], x, x[1]])
            slopes = np.gradient(wide, wide_s, axis=0)[1:-1]
        else:
            slopes = np.gradient(x, s, axis=0)

        def at(shares: np.ndarray) -> np.ndarray:
            place = np.mod(shares, 1.0) if closed else np.clip(shares, s[0], s[-1])
            i = np.clip(np.searchsorted(s, place, side="right") - 1, 0, len(s) - 2)
            h = (s[i + 1] - s[i])[:, None]
            t = ((place - s[i]) / (s[i + 1] - s[i]))[:, None]
            return (
                (2 * t**3 - 3 * t**2 + 1) * x[i]
                + (t**3 - 2 * t**2 + t) * h * slopes[i]
                + (3 * t**2 - 2 * t**3) * x[i + 1]
                + (t**3 - t**2) * h * slopes[i + 1]
            )

        return (s[:-1] if closed else s), at

    @classmethod
    def _slid(cls, offsets: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
        """The loop's vertices slid along its outline until they stand *angle* further round."""
        shares, at = cls._curve(offsets, closed=True)
        if at is None:
            return offsets @ cls._about(axis, angle).T
        step = angle / (2 * math.pi)
        moved = offsets
        for _ in range(12):
            moved = at(shares + step)
            # What is left to turn, told from the asked angle so a half turn or more stays whole.
            left = cls._spin(moved, offsets @ cls._about(axis, angle).T, axis)
            if abs(left) < 1e-6:
                break
            step += left / (2 * math.pi)
        return moved

    @classmethod
    def _rounded(
        cls, offsets, normal: np.ndarray, ways, tolerance: float
    ) -> np.ndarray:
        """The loop as a true circle where every vertex is within *tolerance* (a share of the
        radius) of one, else as it is. Each vertex keeps its angle. A slanted loop (a miter, a
        cut) is a circle as seen along the tube, so along one of *ways*, and stays slanted."""
        best = None
        for way in (normal, *ways):
            lean = float(way @ normal)
            if abs(lean) < 0.2:
                continue
            flat = offsets - np.outer(offsets @ way, way)
            radii = np.linalg.norm(flat, axis=1)
            radius = radii.mean()
            if radii.min() < 1e-9 * max(radius, 1e-12):
                continue
            off = np.abs(radii - radius).max() / radius
            if best is None or off < best[0] - 1e-9:
                circle = flat * (radius / radii)[:, None]
                best = off, circle - np.outer(circle @ normal / lean, way), radius
        if best is None or best[0] > tolerance:
            return offsets
        return (
            best[1]
            if np.abs(offsets @ normal).max() <= tolerance * best[2]
            else offsets
        )

    @classmethod
    def _pushed(
        cls, ring: np.ndarray, axis: np.ndarray, moves: np.ndarray, is_round: bool
    ) -> np.ndarray:
        """The loop *ring* with each vertex moved round its own outline, *moves* (radians) about
        *axis*; as it is where the outline runs back about it, or two would change places."""
        shares, at = cls._curve(ring, closed=True)
        if at is None:
            return ring
        u = cls._unit(ring[0] - (ring[0] @ axis) * axis)
        v = cls._crosses(axis, u)
        fine = np.linspace(0, 1, 16 * len(ring) + 1)
        samples = at(fine)
        angles = np.unwrap(np.arctan2(samples @ v, samples @ u))
        way = 1.0 if angles[-1] > angles[0] else -1.0
        now = np.interp(shares, fine, angles)
        aims = now + moves
        if (way * np.diff(angles) <= 0).any() or (
            way * np.diff(np.r_[aims, aims[0] + way * 2 * math.pi]) <= 0
        ).any():
            return ring
        if is_round:
            return np.array(
                [q @ cls._about(axis, move).T for q, move in zip(ring, moves)]
            )
        wide = np.r_[
            way * angles[:-1] - 2 * math.pi,
            way * angles,
            way * angles[1:] + 2 * math.pi,
        ]
        places = np.interp(way * aims, wide, np.r_[fine[:-1] - 1, fine, fine[1:] + 1])
        return at(places)

    @classmethod
    def _bands(cls, x: np.ndarray, closed: bool) -> Tuple[np.ndarray, np.ndarray]:
        """``(mean edge length, whether a wall)`` of each step from one loop to the next: a wall
        runs on the way its loops face, where a flat face's loops lie beside or inside each other."""
        after = np.roll(x, -1, axis=0) if closed else x[1:]
        steps = after - (x if closed else x[:-1])
        lengths = np.linalg.norm(steps, axis=2).mean(1)
        flat = x - x.mean(1, keepdims=True)
        facing = cls._crosses(flat, np.roll(flat, -1, axis=1)).sum(1)
        facing /= np.maximum(np.linalg.norm(facing, axis=1), 1e-12)[:, None]
        facing = facing[: len(steps)] + np.roll(facing, -1, axis=0)[: len(steps)]
        facing /= np.maximum(np.linalg.norm(facing, axis=1), 1e-12)[:, None]
        one_way = np.abs((steps.mean(1) * facing).sum(1))
        return lengths, one_way > cls._WALL * np.maximum(lengths, 1e-12)

    @staticmethod
    def _turns(x: np.ndarray, off: np.ndarray, lines: np.ndarray):
        """``(sideways, turn, arm)`` of each line ``a, v, c`` of *lines* at its middle vertex, as
        seen square to *off*: the unit direction it bends to, how far it turns (radians, for a
        small one), and how far a unit of turn moves the vertex."""
        a, v, c = lines.T
        back, on = x[a] - x[v], x[c] - x[v]
        sizes = [np.maximum(np.linalg.norm(e, axis=1), 1e-12) for e in (back, on)]
        side = LoopGeometry._crosses(off[v], x[c] - x[a])
        side /= np.maximum(np.linalg.norm(side, axis=1), 1e-12)[:, None]
        turn = (side * (back / sizes[0][:, None] + on / sizes[1][:, None])).sum(1)
        return side, turn, 1 / (1 / sizes[0] + 1 / sizes[1])

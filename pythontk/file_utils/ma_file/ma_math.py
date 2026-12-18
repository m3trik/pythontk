# !/usr/bin/python
# coding=utf-8
"""The math a ``.ma``'s values take: matrices as Maya orders them, and key curves.

A matrix is 16 numbers, row by row, points as rows. Angles are in radians.
"""

import math
from bisect import bisect_right
from typing import List, Optional, Sequence, Set, Tuple

Matrix = List[float]


class MaMatrix:
    """4x4 matrices as 16 numbers, a row after another, as a file has them, and turns in
    radians. ``ptk.Quaternion`` holds nested rows and degrees, and turns where Maya's own
    decompose does not (a matrix on its side, angles a whole turn apart)."""

    IDENTITY: Matrix = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    ORDERS = ("xyz", "yzx", "zxy", "xzy", "yxz", "zyx")

    @staticmethod
    def mul(a: Sequence[float], b: Sequence[float]) -> Matrix:
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15 = a
        b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 = b
        return [
            a0 * b0 + a1 * b4 + a2 * b8 + a3 * b12, a0 * b1 + a1 * b5 + a2 * b9 + a3 * b13,
            a0 * b2 + a1 * b6 + a2 * b10 + a3 * b14, a0 * b3 + a1 * b7 + a2 * b11 + a3 * b15,
            a4 * b0 + a5 * b4 + a6 * b8 + a7 * b12, a4 * b1 + a5 * b5 + a6 * b9 + a7 * b13,
            a4 * b2 + a5 * b6 + a6 * b10 + a7 * b14, a4 * b3 + a5 * b7 + a6 * b11 + a7 * b15,
            a8 * b0 + a9 * b4 + a10 * b8 + a11 * b12, a8 * b1 + a9 * b5 + a10 * b9 + a11 * b13,
            a8 * b2 + a9 * b6 + a10 * b10 + a11 * b14, a8 * b3 + a9 * b7 + a10 * b11 + a11 * b15,
            a12 * b0 + a13 * b4 + a14 * b8 + a15 * b12, a12 * b1 + a13 * b5 + a14 * b9 + a15 * b13,
            a12 * b2 + a13 * b6 + a14 * b10 + a15 * b14, a12 * b3 + a13 * b7 + a14 * b11 + a15 * b15,
        ]  # fmt: skip

    @classmethod
    def product(cls, *matrices: Sequence[float]) -> Matrix:
        out: Sequence[float] = cls.IDENTITY
        for m in matrices:
            if m is not cls.IDENTITY:
                out = m if out is cls.IDENTITY else cls.mul(out, m)
        return list(out)

    @classmethod
    def inverse(cls, m: Sequence[float]) -> Matrix:
        """The inverse; identity where there is none."""
        if not (m[3] or m[7] or m[11]) and m[15] == 1.0:  # a place, as nearly all are
            a, b, c, _, d, e, f, _, g, h, i, _, x, y, z, _ = m
            p, q, r = e * i - f * h, f * g - d * i, d * h - e * g
            size = a * p + b * q + c * r
            if abs(size) > 1e-300:
                p, q, r = p / size, q / size, r / size
                s, t, u = (c * h - b * i) / size, (a * i - c * g) / size, (b * g - a * h) / size
                v, w, o = (b * f - c * e) / size, (c * d - a * f) / size, (a * e - b * d) / size
                return [
                    p, s, v, 0.0, q, t, w, 0.0, r, u, o, 0.0,
                    -(x * p + y * q + z * r), -(x * s + y * t + z * u), -(x * v + y * w + z * o), 1.0,
                ]  # fmt: skip
        rows = [list(m[r * 4 : r * 4 + 4]) + [1.0 if c == r else 0.0 for c in range(4)] for r in range(4)]
        for c in range(4):
            pivot = max(range(c, 4), key=lambda r: abs(rows[r][c]))
            if abs(rows[pivot][c]) < 1e-300:
                return list(cls.IDENTITY)
            rows[c], rows[pivot] = rows[pivot], rows[c]
            d = rows[c][c]
            rows[c] = [v / d for v in rows[c]]
            for r in range(4):
                if r != c and rows[r][c]:
                    f = rows[r][c]
                    rows[r] = [a - f * b for a, b in zip(rows[r], rows[c])]
        return [v for row in rows for v in row[4:]]

    @classmethod
    def translation(cls, t: Sequence[float]) -> Matrix:
        return cls.IDENTITY if not any(t) else [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, t[0], t[1], t[2], 1.0]

    @classmethod
    def scaling(cls, s: Sequence[float]) -> Matrix:
        return cls.IDENTITY if s[0] == s[1] == s[2] == 1.0 else [s[0], 0, 0, 0, 0, s[1], 0, 0, 0, 0, s[2], 0, 0, 0, 0, 1.0]

    @classmethod
    def shearing(cls, s: Sequence[float]) -> Matrix:
        return cls.IDENTITY if not any(s) else [1.0, 0, 0, 0, s[0], 1.0, 0, 0, s[1], s[2], 1.0, 0, 0, 0, 0, 1.0]

    @classmethod
    def rotation(cls, r: Sequence[float], order: int = 0) -> Matrix:
        if not any(r):
            return cls.IDENTITY
        if not order:
            cx, sx, cy, sy, cz, sz = math.cos(r[0]), math.sin(r[0]), math.cos(r[1]), math.sin(r[1]), math.cos(r[2]), math.sin(r[2])
            return [
                cy * cz, cy * sz, -sy, 0.0, sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy, 0.0,
                cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]  # fmt: skip
        turns = {}
        for axis, angle in zip("xyz", r):
            if not angle:
                turns[axis] = cls.IDENTITY
                continue
            c, s = math.cos(angle), math.sin(angle)
            turns[axis] = {
                "x": [1.0, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1.0],
                "y": [c, 0, -s, 0, 0, 1.0, 0, 0, s, 0, c, 0, 0, 0, 0, 1.0],
                "z": [c, s, 0, 0, -s, c, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0],
            }[axis]
        return cls.product(*(turns[axis] for axis in cls.ORDERS[int(order)]))

    @staticmethod
    def point(p: Sequence[float], m: Sequence[float]) -> Tuple[float, ...]:
        x, y, z = p[:3]
        return tuple(x * m[c] + y * m[4 + c] + z * m[8 + c] + m[12 + c] for c in range(3))

    @staticmethod
    def vector(p: Sequence[float], m: Sequence[float]) -> Tuple[float, ...]:
        x, y, z = p[:3]
        return tuple(x * m[c] + y * m[4 + c] + z * m[8 + c] for c in range(3))

    @staticmethod
    def dot(a: Sequence[float], b: Sequence[float]) -> float:
        return sum(p * q for p, q in zip(a, b))

    @staticmethod
    def cross(p: Sequence[float], q: Sequence[float]) -> List[float]:
        return [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]

    @classmethod
    def parts(cls, m: Sequence[float]) -> Tuple[List[float], List[float], Matrix, List[float]]:
        """``(scale, shear, rotation matrix, translation)`` of *m*."""
        x, y, z = list(m[0:3]), list(m[4:7]), list(m[8:11])
        sx = math.sqrt(cls.dot(x, x)) or 1e-12
        x = [v / sx for v in x]
        xy = cls.dot(x, y)
        y = [b - xy * a for a, b in zip(x, y)]
        sy = math.sqrt(cls.dot(y, y)) or 1e-12
        y = [v / sy for v in y]
        xz, yz = cls.dot(x, z), cls.dot(y, z)
        z = [c - xz * a - yz * b for a, b, c in zip(x, y, z)]
        sz = math.sqrt(cls.dot(z, z)) or 1e-12
        z = [v / sz for v in z]
        shear = [xy / sy, xz / sz, yz / sz]
        if cls.dot(cls.cross(x, y), z) < 0:  # mirrored: every size and axis turns round, and the shear stays
            sx, sy, sz = -sx, -sy, -sz
            x, y, z = ([-v for v in a] for a in (x, y, z))
        turn = [*x, 0.0, *y, 0.0, *z, 0.0, 0.0, 0.0, 0.0, 1.0]
        return [sx, sy, sz], shear, turn, list(m[12:15])

    @classmethod
    def euler(cls, m: Sequence[float], order: int = 0) -> List[float]:
        """The angles of rotation matrix *m* in *order*, as Maya's decompose gives."""
        i, j, k = ("xyz".index(a) for a in cls.ORDERS[int(order)])
        sign = 1.0 if (j - i) % 3 == 1 else -1.0

        def at(r: int, c: int) -> float:
            return m[r * 4 + c]

        flat = math.hypot(at(i, i), at(i, j))
        out = [0.0, 0.0, 0.0]
        out[j] = math.atan2(-sign * at(i, k), flat)
        if flat > 1e-9:
            out[i] = math.atan2(sign * at(j, k), at(k, k))
            out[k] = math.atan2(sign * at(i, j), at(i, i))
        else:
            out[i] = math.atan2(-sign * at(k, j), at(j, j))
        return out

    @classmethod
    def nearest(cls, angles: Sequence[float], to: Sequence[float], order: int = 0) -> List[float]:
        """The same turn as *angles*, turned in *order*, by the angles that stand nearest *to*."""
        out = None
        middle = "xyz".index(cls.ORDERS[int(order)][1])
        other = [math.pi - v if axis == middle else v + math.pi for axis, v in enumerate(angles)]
        for spelled in (angles, other):
            held = [v + 2 * math.pi * round((t - v) / (2 * math.pi)) for v, t in zip(spelled, to)]
            far = sum((v - t) ** 2 for v, t in zip(held, to))
            if out is None or far < out[0] - 1e-12:
                out = (far, held)
        return out[1]

    @staticmethod
    def quaternion(m: Sequence[float]) -> List[float]:
        """``(x, y, z, w)`` of rotation matrix *m*."""
        t = m[0] + m[5] + m[10]
        if t > 0:
            s = math.sqrt(t + 1.0) * 2
            return [(m[6] - m[9]) / s, (m[8] - m[2]) / s, (m[1] - m[4]) / s, s / 4]
        i = max(range(3), key=lambda a: m[a * 5])
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(m[i * 5] - m[j * 5] - m[k * 5] + 1.0, 0.0)) * 2 or 1e-12
        out = [0.0] * 4
        out[i] = s / 4
        out[j] = (m[i * 4 + j] + m[j * 4 + i]) / s
        out[k] = (m[i * 4 + k] + m[k * 4 + i]) / s
        out[3] = (m[j * 4 + k] - m[k * 4 + j]) / s
        return out

    @staticmethod
    def from_quaternion(q: Sequence[float]) -> Matrix:
        n = math.sqrt(sum(v * v for v in q)) or 1.0
        x, y, z, w = (v / n for v in q)
        return [
            1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0.0,
            2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0.0,
            2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]  # fmt: skip

    @classmethod
    def between(cls, a: Sequence[float], b: Sequence[float]) -> Matrix:
        """The least turn that takes direction *a* to *b* (about X where they oppose)."""
        size = math.sqrt(cls.dot(a, a) * cls.dot(b, b))
        half = size + cls.dot(a, b)
        return cls.from_quaternion([*cls.cross(a, b), half] if half > 1e-9 * (size or 1.0) else [1.0, 0.0, 0.0, 0.0])

    @classmethod
    def blend(cls, turns: Sequence[Tuple[float, Matrix]]) -> Matrix:
        """Rotation matrices averaged by weight, the short way around."""
        if len(turns) == 1:
            return turns[0][1]
        total, first = [0.0] * 4, None
        for weight, m in turns:
            q = cls.quaternion(m)
            first = first or q
            if cls.dot(first, q) < 0:
                q = [-v for v in q]
            total = [a + weight * b for a, b in zip(total, q)]
        return cls.from_quaternion(total)

    @classmethod
    def slerp(cls, a: Matrix, b: Matrix, t: float) -> Matrix:
        p, q = cls.quaternion(a), cls.quaternion(b)
        dot = cls.dot(p, q)
        if dot < 0:
            q, dot = [-v for v in q], -dot
        if dot > 1 - 1e-9:
            return cls.from_quaternion([x + t * (y - x) for x, y in zip(p, q)])
        angle = math.acos(min(dot, 1.0))
        one, two = math.sin((1 - t) * angle), math.sin(t * angle)
        return cls.from_quaternion([one * x + two * y for x, y in zip(p, q)])

    @classmethod
    def _frame(cls, aim: Sequence[float], up: Sequence[float]) -> Matrix:
        def unit(v):
            n = math.sqrt(cls.dot(v, v))
            return [c / n for c in v] if n > 1e-12 else None

        x = unit(aim) or [1.0, 0.0, 0.0]
        z = unit(cls.cross(x, up)) or unit(cls.cross(x, [0.0, 1.0, 0.0])) or unit(cls.cross(x, [1.0, 0.0, 0.0]))
        y = cls.cross(z, x)
        return [*x, 0.0, *y, 0.0, *z, 0.0, 0.0, 0.0, 0.0, 1.0]

    @classmethod
    def aimed(cls, own_aim, own_up, aim, up) -> Matrix:
        """The turn that takes *own_aim* to *aim*, with *own_up* toward *up*."""
        return cls.mul(cls.inverse(cls._frame(own_aim, own_up)), cls._frame(aim, up))


class MaCurve:
    """One ``animCurve``: its keys, and its value at any input."""

    FIXED, LINEAR, FLAT, STEP, SPLINE, CLAMPED, PLATEAU, STEP_NEXT, AUTO = 1, 2, 3, 5, 9, 10, 16, 17, 18
    STEEP = 5729577.9  # the slope Maya gives a tangent that stands upright

    def __init__(self, xs, ys, kinds_in, kinds_out, stated_in, stated_out, weighted: bool, infinity):
        #: Inputs in seconds (a time curve's) or as driven; values as Maya holds them.
        self.xs, self.ys = xs, ys
        self.kinds_in, self.kinds_out = kinds_in, kinds_out
        #: ``(dx, dy)`` of each key's tangent where the file states it, else ``None``.
        self.stated_in, self.stated_out = stated_in, stated_out
        self.weighted, self.infinity = weighted, infinity
        self._tangents: Optional[Tuple[list, list]] = None

    def _slope(self, i: int, kind: int) -> float:
        xs, ys, last = self.xs, self.ys, len(self.xs) - 1
        before = (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1]) if i else None
        after = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) if i < last else None
        if kind in (self.FLAT, self.STEP, self.STEP_NEXT):
            return 0.0
        if before is None or after is None:
            return 0.0 if kind in (self.AUTO, self.PLATEAU) else (after if before is None else before) or 0.0
        through = (ys[i + 1] - ys[i - 1]) / (xs[i + 1] - xs[i - 1])
        if kind == self.CLAMPED and min(abs(ys[i] - ys[i - 1]), abs(ys[i + 1] - ys[i])) < 1e-3:
            return 0.0
        if kind in (self.PLATEAU, self.AUTO):
            if before * after <= 0:
                return 0.0
            return math.copysign(min(abs(through), 3 * min(abs(before), abs(after))), through)
        return through

    def tangents(self) -> Tuple[list, list]:
        """``([(dx, dy) into each key], [(dx, dy) out of it])``."""
        if self._tangents is None:
            xs, ys, last = self.xs, self.ys, len(self.xs) - 1
            sides: Tuple[list, list] = ([], [])
            for i in range(last + 1):
                for side, kind, stated in ((0, self.kinds_in[i], self.stated_in[i]), (1, self.kinds_out[i], self.stated_out[i])):
                    other = i - 1 if side == 0 else i + 1
                    run = xs[other] - xs[i] if 0 <= other <= last else 0.0
                    if kind != self.LINEAR and stated:
                        vector = stated
                    else:
                        slope = self._slope(i, kind) if kind != self.LINEAR else (ys[other] - ys[i]) / run if run else 0.0
                        reach = abs(run) or 1.0 if self.weighted else 1.0  # one worked out reaches a third of its span
                        vector = (reach, slope * reach)
                    sides[side].append(vector)
            self._tangents = sides
        return self._tangents

    @classmethod
    def slope_of(cls, vector: Tuple[float, float]) -> float:
        dx, dy = vector
        return dy / dx if abs(dx) > 1e-9 else math.copysign(cls.STEEP, dy) if dy else 0.0

    def moves(self, rate: float) -> Tuple[Set[int], bool]:
        """``(the whole frames, at *rate* a second, between which and the next its value
        changes, whether it goes on past its keys)``."""
        found: Set[int] = set()
        into, out = self.tangents()
        for i in range(len(self.xs) - 1):
            a, b = self.xs[i] * rate, self.xs[i + 1] * rate
            kind, level = self.kinds_out[i], self.ys[i] == self.ys[i + 1]
            if kind in (self.STEP, self.STEP_NEXT):
                if not level:
                    found.add(math.ceil(b - 1e-6) - 1 if kind == self.STEP else math.floor(a + 1e-6))
            elif not level or any(abs(self.slope_of(v)) > 1e-9 for v in (out[i], into[i + 1])):
                found.update(range(math.floor(a + 1e-6), math.ceil(b - 1e-6)))
        return found, len(self.xs) > 1 and any(int(mode) for mode in self.infinity)

    def at(self, x: float) -> float:
        xs, ys = self.xs, self.ys
        if not xs:
            return 0.0
        i = bisect_right(xs, x) - 1
        if i >= 0 and x == xs[i]:
            return ys[i]
        if not xs[0] < x < xs[-1]:
            return self._outside(x)
        kind = self.kinds_out[i]
        if kind == self.STEP:
            return ys[i]
        if kind == self.STEP_NEXT:
            return ys[i + 1]
        into, out = self.tangents()
        a, b = out[i], into[i + 1]
        if self.weighted:
            return self._weighted(x, xs[i], ys[i], xs[i + 1], ys[i + 1], a, b)
        span = xs[i + 1] - xs[i]
        t = (x - xs[i]) / span
        t2, t3 = t * t, t * t * t
        return (
            (2 * t3 - 3 * t2 + 1) * ys[i]
            + (t3 - 2 * t2 + t) * span * self.slope_of(a)
            + (3 * t2 - 2 * t3) * ys[i + 1]
            + (t3 - t2) * span * self.slope_of(b)
        )

    @staticmethod
    def _weighted(x, x0, y0, x3, y3, a, b) -> float:
        x1, y1, x2, y2 = x0 + a[0] / 3, y0 + a[1] / 3, x3 - b[0] / 3, y3 - b[1] / 3
        low, high, t = 0.0, 1.0, 0.5
        for _ in range(52):
            t = (low + high) / 2
            u = 1 - t
            at = u * u * u * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t * x3
            low, high = (t, high) if at < x else (low, t)
        u = 1 - t
        return u * u * u * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y3

    def _outside(self, x: float) -> float:
        """Before the first key or past the last: 0 constant, 1 linear, 3 cycle, 4
        cycle with offset, 5 oscillate."""
        xs, ys = self.xs, self.ys
        before = x < xs[0]
        mode = int(self.infinity[0 if before else 1])
        edge = 0 if before else -1
        span = xs[-1] - xs[0]
        if mode == 0:
            return ys[edge]
        if mode == 1:
            into, out = self.tangents()
            return ys[edge] + (x - xs[edge]) * self.slope_of(into[0] if before else out[-1])
        if span > 0:
            turns = math.floor((x - xs[0]) / span)
            at = x - turns * span
            if mode == 5 and turns % 2:
                at = xs[0] + xs[-1] - at
            return self.at(min(max(at, xs[0]), xs[-1])) + (turns * (ys[-1] - ys[0]) if mode == 4 else 0.0)
        return ys[edge]

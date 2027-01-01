# !/usr/bin/python
# coding=utf-8
"""The math a ``.ma``'s values take: matrices as Maya orders them, and key curves.

A matrix is 16 numbers, row by row, points as rows. Angles are in radians.
"""

import math
from bisect import bisect_right
from ctypes import c_float
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pythontk.math_utils._math_utils import MathUtils

Matrix = List[float]


class MaMatrix:
    """4x4 matrices as 16 numbers, a row after another, as a file has them, and turns in
    radians. ``ptk.Quaternion`` holds nested rows and degrees, and turns where Maya's own
    decompose does not (a matrix on its side, angles a whole turn apart)."""

    IDENTITY: Matrix = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    #: The quaternion of no turn.
    STILL = (0.0, 0.0, 0.0, 1.0)
    ORDERS = ("xyz", "yzx", "zxy", "xzy", "yxz", "zyx")
    #: Of each order, its axes by number and which way they go round.
    _ORDERED = tuple((*at, 1.0 if (at[1] - at[0]) % 3 == 1 else -1.0) for at in (tuple(map("xyz".index, axes)) for axes in ORDERS))

    @staticmethod
    def mul(a: Sequence[float], b: Sequence[float]) -> Matrix:
        """*a*, then *b*."""
        return MathUtils.flat_matrix_product(a, b)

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
        try:
            return MathUtils.flat_matrix_inverse(m)
        except ZeroDivisionError:
            return list(cls.IDENTITY)

    #: How near a place is to another, of its size, to be the same: an app of single precision
    #: holds seven digits of a number, and a place is a product of a few.
    ALIKE = 1e-6

    @classmethod
    def alike(cls, one: Sequence[float], other: Sequence[float]) -> bool:
        """Whether two matrices place a thing alike to the digits an app of single precision holds
        (:attr:`ALIKE`): its axes, and where it is, each by their own size.

        Example:
            >>> MaMatrix.alike(MaMatrix.scaling((120.0,) * 3), MaMatrix.scaling((120.00000476837158,) * 3))
            True
        """
        return all(abs(one[i] - other[i]) <= cls.ALIKE * max(1.0, *(abs(other[k]) for k in part)) for part in ((0, 1, 2, 4, 5, 6, 8, 9, 10), (12, 13, 14)) for i in part)

    @classmethod
    def translation(cls, t: Sequence[float]) -> Matrix:
        return cls.IDENTITY if not any(t) else [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, t[0], t[1], t[2], 1.0]

    #: The least size Maya makes a matrix of, in place of 0 or anything nearer it: what is flat there keeps the
    #: way it had, so it has an inverse, and a joint that takes its parent's size off is whole again.
    LEAST = 1e-12
    #: What an object with no size along any axis lands as in an app whose frames are singles: they hold the inverse of one
    #: this small, in meters and under others down to a thousandth, where :attr:`LEAST` has no number. No size a person
    #: sets, however small, is this one (:meth:`unsized`).
    LANDED = 2.0**-27
    #: How near :attr:`LANDED` a size is, a share of it, to be that one: past what singles lose of it on its way back.
    AS_LANDED = 3e-5

    @classmethod
    def sizes(cls, s: Sequence[float]) -> List[float]:
        """The sizes *s* as Maya makes a matrix of them: none under :attr:`LEAST` (measured in Maya 2025, of
        a transform, a joint, its ``inverseScale`` and a ``composeMatrix``).

        Example:
            >>> MaMatrix.sizes((0.0, -1.0, -1e-15))
            [1e-12, -1.0, 1e-12]
        """
        return [v if abs(v) >= cls.LEAST else cls.LEAST for v in s]

    @classmethod
    def landed(cls, s: Sequence[float]) -> List[float]:
        """The sizes *s* of an object as it lands: :meth:`sizes`, so what hangs in it or goes by it stands as in Maya,
        but where it has none along any axis, which an app takes the inverse of to draw what it bends (:attr:`LANDED`).

        Example:
            >>> MaMatrix.landed((0.0, 2.0, 0.0)), MaMatrix.landed((0.0, 0.0, 1e-12)) == [MaMatrix.LANDED] * 3
            ([1e-12, 2.0, 1e-12], True)
        """
        return [cls.LANDED] * 3 if max(map(abs, s)) <= cls.LEAST else cls.sizes(s)

    @classmethod
    def unsized(cls, sizes: Any) -> Any:
        """Which of *sizes*, as an app that holds singles has them, are none: no more than Maya makes one of 0 of
        (:attr:`LEAST`), or what one lands as (:attr:`LANDED`). Any other is a size, however small.

        Example:
            >>> MaMatrix.unsized([0.0, 1e-12, 2.0**-27, 1e-8, 1e-9]).tolist()
            [True, True, True, False, False]
        """
        import numpy as np

        sizes = np.abs(np.asarray(sizes, "f8"))
        return (sizes <= cls.LEAST * (1.0 + cls.AS_LANDED)) | (np.abs(sizes - cls.LANDED) <= cls.LANDED * cls.AS_LANDED)

    @classmethod
    def scaling(cls, s: Sequence[float], back: bool = False) -> Matrix:
        """The matrix of the sizes *s* (:meth:`sizes`), or of what takes them off again (*back*)."""
        x, y, z = cls.sizes(s) if not back else (1.0 / v for v in cls.sizes(s))
        return cls.IDENTITY if x == y == z == 1.0 else [x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1.0]

    @classmethod
    def shearing(cls, s: Sequence[float]) -> Matrix:
        return cls.IDENTITY if not any(s) else [1.0, 0, 0, 0, s[0], 1.0, 0, 0, s[1], s[2], 1.0, 0, 0, 0, 0, 1.0]

    @staticmethod
    def shear_beneath(shear: Sequence[float], scale: Sequence[float]) -> List[List[float]]:
        """What *shear* (``shearXY``, ``shearXZ``, ``shearYZ``) does to a point a node draws,
        before the node's *scale*: Maya scales, then shears, so a node with no shear of its
        own (scale, turn, move) places its points as Maya does after this. A 3 x 3, its rows
        acting on a column (a point ``(x, y, z)`` goes to ``(x + a y + b z, y + c z, z)``).

            >>> MaMatrix.shear_beneath((0.5, 0.0, 0.0), (2.0, 1.0, 1.0))
            [[1.0, 0.25, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        """
        (xy, xz, yz), (sx, sy, sz) = shear, scale
        a = xy * sy / sx if sx else 0.0
        b = xz * sz / sx if sx else 0.0
        c = yz * sz / sy if sy else 0.0
        return [[1.0, a, b], [0.0, 1.0, c], [0.0, 0.0, 1.0]]

    @classmethod
    def rotation(cls, r: Sequence[float], order: int = 0) -> Matrix:
        """The turn by the angles *r* in Maya's *order*, by their quaternion as Maya makes it,
        to its last digit (measured, 19968 of 19968): that tells the sign of a half turn, whose
        sine is none but for it (:meth:`euler`)."""
        return cls.from_quaternion(cls.spun(r, int(order))) if any(r) else cls.IDENTITY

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
        return [*MathUtils.cross_product(p, q)]

    @classmethod
    def sized(cls, m: Sequence[float]) -> float:
        """How many times longer *m* makes a length, over all: the cube root of what it does to
        a volume, for no one size where it is not even. 1 for a matrix that flattens.

        Example:
            >>> round(MaMatrix.sized(MaMatrix.scaling((2.0, -2.0, 2.0))), 6)
            2.0
        """
        return abs(math.prod(cls.parts(m)[0])) ** (1.0 / 3.0) or 1.0

    #: How long an axis of a matrix is that Maya's nodes take for one of no way of its own.
    NO_WAY = 1e-10

    @classmethod
    def parts(cls, m: Sequence[float], alone: bool = False) -> Tuple[List[float], List[float], Matrix, List[float]]:
        """``(scale, shear, rotation matrix, translation)`` of *m*, as Maya's nodes take one apart, in their
        order: each axis less what of it lies along each before it, where that is more than :attr:`NO_WAY`.
        What is left no longer than that stays so, neither made one long nor its shear a share of it; and
        where one is far longer than the others rounding leaves them out of square. The turn is what the XYZ
        angles of the three make, which tells there (measured in Maya 2025). A mirrored one has every size and
        axis turned round, or its z *alone* (:meth:`upright`)."""
        units, sizes, shares = [], [], []
        for stated in (list(m[0:3]), list(m[4:7]), list(m[8:11])):
            axis, along = stated, [cls.dot(unit, stated) for unit in units]
            for at, unit in enumerate(units):
                if abs(along[at]) > cls.NO_WAY:
                    axis = [v - along[at] * u for v, u in zip(axis, unit)]
                else:
                    along[at] = 0.0
            size = math.sqrt(cls.dot(axis, axis))
            by = 1.0 / size if size > cls.NO_WAY else 1.0  # as Maya: a share times that, to its last digit
            units.append([v * by for v in axis])
            sizes.append(size or cls.LEAST)
            shares += [v * by for v in along]
        (x, y, z), (sx, sy, sz), shear = units, sizes, shares
        if cls.dot(cls.cross(x, y), z) < 0:
            way = (1.0, 1.0, -1.0) if alone else (-1.0, -1.0, -1.0)
            sx, sy, sz = (v * by for v, by in zip(sizes, way))
            x, y, z = ([v * by for v in a] for a, by in zip(units, way))
            shear = [shares[0], -shares[1], -shares[2]] if alone else shares
        turn = [*x, 0.0, *y, 0.0, *z, 0.0, 0.0, 0.0, 0.0, 1.0]
        if min(map(abs, (sx, sy, sz))) <= cls.NO_WAY or max(abs(cls.dot(x, y)), abs(cls.dot(x, z)), abs(cls.dot(y, z))) > 1e-12:
            turn = cls.rotation(cls.euler(turn))
        return [sx, sy, sz], shear, turn, list(m[12:15])

    @classmethod
    def upright(cls, m: Sequence[float]) -> Tuple[List[float], List[float], Matrix, List[float]]:
        """:meth:`parts` of *m* as the nodes that take a matrix apart tell a mirrored one: by its
        z alone."""
        return cls.parts(m, alone=True)

    @classmethod
    def euler(cls, m: Sequence[float], order: int = 0, gimbal: float = 1e-5) -> List[float]:
        """The angles of rotation matrix *m* in *order*, as Maya's nodes tell them: where
        the middle angle's cosine is *gimbal* or less, split as locked, the last angle 0 (measured in Maya 2025, of a
        ``decomposeMatrix``, a ``quatToEuler``, an orient and a parent constraint). An outer
        half turn is told forward or back by the last digit of *m*, as Maya tells it: hand it a turn made
        as Maya makes it (:meth:`rotation`)."""
        i, j, k, sign = cls._ORDERED[int(order)]

        def at(r: int, c: int) -> float:
            return m[r * 4 + c]

        flat = math.hypot(at(i, i), at(i, j))
        out = [0.0, 0.0, 0.0]
        out[j] = math.atan2(-sign * at(i, k), flat)
        if flat > gimbal:
            out[i] = math.atan2(sign * at(j, k), at(k, k))
            out[k] = math.atan2(sign * at(i, j), at(i, i))
        else:
            out[i] = math.atan2(-sign * at(k, j), at(j, j))
        return out

    @classmethod
    def picked(cls, m: Sequence[float], order: int = 0, through: bool = False) -> List[float]:
        """:meth:`euler` as a constraint of several targets gives it: the other spelling of the turn, each
        outer angle a half turn on and the middle one mirrored, where its angles sum to less
        (measured: 6000 turns in every order). An outer angle that is a half turn counts as one
        back, so its other is none (measured: 744 of 744 that lie along the axes or between).
        *through*, in another order than ``xyz``: of the turn its angles in that one make, as a
        ``decomposeMatrix`` and a ``motionPath`` have it, which tells a half turn by its own last digit."""
        if through and order:
            m = cls.rotation(cls.picked(m))
        angles, middle = cls.euler(m, order), cls._ORDERED[int(order)][1]
        other = [math.pi - v if axis == middle else 0.0 if v > math.pi - 1e-9 else v + math.pi for axis, v in enumerate(angles)]
        return min(angles, other, key=lambda spelled: sum(map(abs, spelled)))

    @staticmethod
    def room(angles: Sequence[float], order: str = "xyz") -> float:
        """How far a turn told by the *angles* picked of it (:meth:`picked`, turned in *order*) may turn on, any
        way, before an outer one of them could be a half turn, or the other spelling be told: no more than
        that, in radians, and none where it stands there.

        A number of its matrix goes no further than the turn does, and the sines and the cosines of the outer
        angles, each times the middle one's cosine, are such numbers.

        Example:
            >>> [round(MaMatrix.room((math.radians(angle), 0.0, 0.0)), 3) for angle in (0, 60, 180)]
            [1.0, 0.5, 0.0]
        """
        first, middle, last = (angles["xyz".index(axis)] for axis in order)
        other = abs(middle) > math.pi / 2.0
        if other:  # the one whose middle angle is within a quarter turn: Euler's
            first, middle, last = first - math.pi, math.pi - middle, last - math.pi
        steep = max(math.cos(middle), 0.0)
        across, ahead = ([steep * turn(angle) for angle in (first, last)] for turn in (lambda v: abs(math.sin(v)), math.cos))
        ahead = [0.0, 0.0] if other else ahead
        tie = abs(3.0 * math.pi + first + last - middle - sum(map(abs, (first, middle, last)))) / 2.0
        by = steep + 2.0 + tie  # an outer angle goes as much further than the turn as that middle one is steep
        tied = (by - math.sqrt(max(by * by - 4.0 * tie * steep, 0.0))) / 2.0
        return max(min(ahead), min(*map(max, across, ahead), tied))  # neither past a quarter turn, no other is told

    @classmethod
    def nearest(cls, angles: Sequence[float], to: Sequence[float], order: int = 0, power: int = 2) -> List[float]:
        """The same turn as *angles*, turned in *order*, by the angles that stand nearest *to*: by
        the least sum of how far each does, to the *power*. One a half turn off either way stands
        ahead, and of two sets alike far it is *angles* (measured in Maya 2025, 2538 of 2682
        turns under a mirror; the rest go by the last digit of its own math). Where the middle one
        is a quarter turn, and :meth:`euler` has the last none, no other set is asked."""
        out = None
        middle = cls._ORDERED[int(order)][1]
        other = [math.pi - v if axis == middle else v + math.pi for axis, v in enumerate(angles)]
        for spelled in (angles, other)[: 1 if abs(math.cos(angles[middle])) <= 1e-9 else 2]:
            held = [v + 2 * math.pi * math.floor((t - v) / (2 * math.pi) + 0.5 + 1e-9) for v, t in zip(spelled, to)]
            far = sum(abs(v - t) ** power for v, t in zip(held, to))
            if out is None or far < out[0] - 1e-9:
                out = (far, held)
        return out[1]

    # ------------------------------------------------------------------ many at once
    @staticmethod
    def split_each(turns: Any, gimbal: float = 1e-9) -> Tuple[Any, Any]:
        """``(the angles, whether they are split as locked)`` of each of the rotation matrices *turns* (an
        ``(n, 3, 3)`` array, rows as :meth:`euler` reads one) in XYZ, as :meth:`euler` tells one: many at
        once with numpy, each by itself (:meth:`euler_each`: as a play of them turns).

        Example:
            >>> MaMatrix.split_each(np.eye(3)[None])[0].tolist()
            [[0.0, 0.0, 0.0]]
        """
        import numpy as np

        turn = np.asarray(turns, "f8")
        flat = np.hypot(turn[:, 0, 0], turn[:, 0, 1])
        locked = flat <= gimbal
        first = np.where(locked, np.arctan2(-turn[:, 2, 1], turn[:, 1, 1]), np.arctan2(turn[:, 1, 2], turn[:, 2, 2]))
        return np.stack((first, np.arctan2(-turn[:, 0, 2], flat), np.where(locked, 0.0, np.arctan2(turn[:, 0, 1], turn[:, 0, 0]))), 1), locked

    @classmethod
    def picked_each(cls, turns: Any) -> Any:
        """:meth:`picked`, in XYZ, of each of the rotation matrices *turns* (an ``(n, 3, 3)`` array,
        rows as :meth:`euler` reads one), many at once with numpy.

        Example:
            >>> MaMatrix.picked_each(np.diag((-1.0, 1.0, -1.0))[None]).tolist() == [[0.0, math.pi, 0.0]]
            True
        """
        import numpy as np

        angles = cls.split_each(turns)[0]
        other = np.where(angles > math.pi - 1e-9, 0.0, angles + math.pi)
        other[:, 1] = math.pi - angles[:, 1]
        return np.where((np.abs(other).sum(1) < np.abs(angles).sum(1))[:, None], other, angles)

    @classmethod
    def apart_each(cls, turns: Any, to: Any) -> Any:
        """How far the angles of each of the rotation matrices *turns* (an ``(n, 3, 3)`` array, rows
        as :meth:`euler` reads one) are in XYZ from its row of *to*, all three told together, spelled
        as they stand :meth:`nearest` to that by the first power, many at once with numpy.

        Example:
            >>> MaMatrix.apart_each(np.eye(3)[None], [(2.0 * math.pi, 0.0, 0.5)]).tolist()
            [0.5]
        """
        import numpy as np

        angles, locked = cls.split_each(turns)
        whole = 2.0 * math.pi
        other = np.stack((angles[:, 0] + math.pi, math.pi - angles[:, 1], angles[:, 2] + math.pi), 1)
        own, twin = np.abs((np.stack((angles, other)) - np.asarray(to, "f8") + math.pi) % whole - math.pi).sum(-1)
        return np.where(locked, own, np.minimum(own, twin))

    #: How much of an axis lies across those before it, of its length, where rounding alone leaves it.
    ACROSS = 1e-14

    @classmethod
    def parts_each(cls, frames: Any, across: float = ACROSS) -> Tuple[Any, Any, Any]:
        """``(scale, shear, turn)`` of each of *frames*, an ``(n, 3, 3)`` array of 3 x 3s whose
        rows are their axes, as :meth:`parts` reads one: :meth:`parts` over many at once,
        with numpy (a place read at every frame of a play). But where that has the turn Maya's nodes
        read off a frame with no size along an axis, this has the one a node that stands so was given: the
        axis goes across the other two. Of two there is no telling: the one left turns the least way
        to where it is. No such frame is a mirrored one. What leans in the plane of the others, with
        nothing across it but what rounding leaves (*across*, of its length), is told of a size of 0 too, its shear by
        the matrix Maya makes of that (:attr:`LEAST`).

        Example:
            >>> scale, shear, turn = MaMatrix.parts_each(np.eye(3)[None] * 2.0)
        """
        import numpy as np

        frames = np.asarray(frames, dtype=np.float64).transpose(0, 2, 1)  # each axis a column
        columns: List[Any] = []
        sizes: List[Any] = []
        for at in range(3):
            column = frames[:, :, at] - sum((unit * frames[:, :, at]).sum(1)[:, None] * unit for unit in columns)
            size = np.linalg.norm(column, axis=1)
            size[size <= across * np.linalg.norm(frames[:, :, at], axis=1)] = 0.0
            columns.append(np.where(size == 0.0, 0.0, column.T / np.where(size == 0.0, 1.0, size)).T)
            sizes.append(size)
        turn, size = np.stack(columns, 2), np.stack(sizes, 1)
        along = turn.transpose(0, 2, 1) @ frames  # each axis' share of each column
        shear = np.stack((along[:, 0, 1], along[:, 0, 2], along[:, 1, 2]), 1) / np.where(size == 0.0, cls.LEAST, size)[:, [1, 2, 2]]
        none = size == 0.0
        if none.any():
            count = none.sum(1)
            turn[count == 3] = np.eye(3)
            for at in range(3):
                gone = (count == 1) & none[:, at]
                turn[gone, :, at] = np.cross(turn[gone][:, :, (at + 1) % 3], turn[gone][:, :, (at + 2) % 3])
                for row in np.flatnonzero((count == 2) & ~none[:, at]):
                    onto = cls.between(np.eye(3)[at], turn[row, :, at], over=(0.0, 1.0, 0.0) if at == 2 else (0.0, 0.0, 1.0))
                    turn[row] = np.reshape(onto, (4, 4))[:3, :3].T
        mirrored = np.linalg.det(turn) < 0.0  # every size and axis turns round, as :meth:`parts` has it
        turn[mirrored] *= -1.0
        size[mirrored] *= -1.0
        return size, shear, turn.transpose(0, 2, 1)

    #: Angles make the turn a matrix holds where their own matrix is this near it: what
    #: single precision leaves of a place read through its parents (:meth:`euler_each`).
    SAME_TURN = 1e-4

    @classmethod
    def euler_each(cls, turns: Any, order: int = 0, near: Optional[Sequence[float]] = None) -> Any:
        """The angles, an ``(n, 3)`` array, of each of the rotation matrices *turns* (an
        ``(n, 3, 3)`` array, rows as :meth:`euler` reads one) in *order*: :meth:`euler` over
        many at once, with numpy, each spelled nearest the last (of :meth:`nearest`'s two
        spellings, whole turns aside), as a play of them turns. The first is spelled as
        *near* where those angles make its turn, else the least way from zero. With a row of
        *near* for each turn, each is those angles where they make every one. Another
        order is XYZ's with its axes relabeled, each angle's sense turned where the
        relabeling mirrors.

        Example:
            >>> MaMatrix.euler_each(np.eye(3)[None])
            array([[0., 0., 0.]])
        """
        import numpy as np

        turn = np.asarray(turns, dtype=np.float64).transpose(0, 2, 1)  # each axis a column
        letters = cls.ORDERS[int(order)]
        if letters == "xyz":
            return cls._euler_xyz(turn, near)
        at = ["xyz".index(axis) for axis in letters]
        relabel = np.eye(3)[at]
        sense = round(np.linalg.det(relabel))
        angles = cls._euler_xyz(relabel @ turn @ relabel.T, None if near is None else np.asarray(near)[..., at] * sense) * sense
        out = np.empty_like(angles)
        out[:, at] = angles
        return out

    @classmethod
    def _euler_xyz(cls, turn: Any, near: Optional[Any] = None) -> Any:
        """:meth:`euler_each` in XYZ, of 3 x 3s whose columns are their axes."""
        import numpy as np

        if near is not None and np.ndim(near) == 2:
            near = np.asarray(near, "f8")
            if len(near) == len(turn) and np.abs(cls._turns_xyz(near) - turn).max(initial=0.0) <= cls.SAME_TURN:
                return near.copy()
            near = near[0]
        one, locked = cls.split_each(turn.transpose(0, 2, 1), 16.0 * np.finfo("f4").eps)
        other = np.where(locked[:, None], one, np.stack((one[:, 0] + math.pi, math.pi - one[:, 1], one[:, 2] + math.pi), 1))
        whole = 2.0 * math.pi
        both = np.stack((one, (other + math.pi) % whole - math.pi), 1)  # (frame, spelling, axis)
        steps = (both[1:, None] - both[:-1, :, None] + math.pi) % whole - math.pi  # (frame, from, to, axis)
        nearest = np.abs(steps).sum(-1).argmin(-1)
        held = [int(np.abs(both[0]).sum(-1).argmin())]
        if near is not None:
            near = np.asarray(near, "f8")
            made = np.array(cls.rotation([float(v) for v in near])).reshape(4, 4)[:3, :3].T
            if np.abs(made - turn[0]).max() <= cls.SAME_TURN:
                apart = (both[0] - near + math.pi) % whole - math.pi  # each spelling from it, whole turns aside
                held = [int(np.abs(apart).sum(-1).argmin())]
            else:
                near = None
        if (nearest[:, held[0]] == held[0]).all():
            held *= len(both)
        else:
            for to in nearest.tolist():
                held.append(to[held[-1]])
        row = np.arange(len(both))
        spelled = both[row, held]
        went = spelled[0] + np.cumsum(steps[row[:-1], held[:-1], held[1:]], axis=0)
        spelled[1:] += np.round((went - spelled[1:]) / whole) * whole
        if near is not None:  # as it is held: a whole turn more is the node's own too
            spelled += np.round((near - spelled[0]) / whole) * whole
            spelled[0] = near
        return spelled

    @staticmethod
    def _turns_xyz(angles: Any) -> Any:
        """The rotation matrix, its columns its axes, of each row of *angles* in XYZ."""
        import numpy as np

        (cx, cy, cz), (sx, sy, sz) = np.cos(angles).T, np.sin(angles).T
        rows = (cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz, cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz, -sy, sx * cy, cx * cy)
        return np.stack(rows, 1).reshape(-1, 3, 3)

    @staticmethod
    def quaternion(m: Sequence[float]) -> List[float]:
        """``(x, y, z, w)`` of rotation matrix *m*, on either side: a turn has two, one the
        other's negative (the one Maya reads: :meth:`spun_of`)."""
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
    def _sine(angle: float) -> float:
        """The sine of *angle*, of 45 degrees its cosine, as in Maya: they are one number, and two
        systems' libraries of math tell the sine a last digit apart, by which a mix of 90 and -90
        degrees would go the other way round on another system (:meth:`slerp`)."""
        return math.copysign(math.cos(angle), angle) if abs(angle) == math.pi / 4 else math.sin(angle)

    @classmethod
    def spun(cls, angles: Sequence[float], order: int = 0) -> List[float]:
        """``(x, y, z, w)`` of the turn by *angles* in Maya's *order*, on the side those angles
        give it: one a whole turn further is the same turn and its negative
        (:meth:`quaternion` tells no such two apart). An angle too small for the cosine of its
        half to be less than 1 is none, as in Maya."""
        i, j, k, way = cls._ORDERED[order]
        ci, cj, ck = math.cos(angles[i] / 2), math.cos(angles[j] / 2), math.cos(angles[k] / 2)
        si, sj, sk = (0.0 if c == 1.0 else cls._sine(angles[at] / 2) for c, at in ((ci, i), (cj, j), (ck, k)))
        sj *= way
        out = [0.0, 0.0, 0.0, ci * cj * ck + si * sj * sk]
        out[i], out[j], out[k] = si * cj * ck - ci * sj * sk, way * (ci * sj * ck + si * cj * sk), ci * cj * sk - si * sj * ck
        return out

    @classmethod
    def spun_of(cls, m: Sequence[float]) -> List[float]:
        """``(x, y, z, w)`` of a turn only its rotation matrix *m* says, as Maya reads one: of the XYZ
        angles it picks (:meth:`picked`), a ``decomposeMatrix``, a ``blendMatrix`` and a constraint, of
        what its target hangs in, alike (measured in Maya 2025)."""
        return cls.spun(cls.picked(m))

    @staticmethod
    def turned_by(*turns: Sequence[float]) -> List[float]:
        """The quaternion of *turns*, the first of them first, each on the side it is given, summed as
        Maya sums it: two a half turn apart go by its last digit (:meth:`slerp`)."""
        x, y, z, w = turns[0]
        for a, b, c, d in turns[1:]:
            x, y, z, w = d * x + a * w + b * z - c * y, d * y + b * w + c * x - a * z, d * z + c * w + a * y - b * x, d * w - (a * x + b * y + c * z)
        return [x, y, z, w]

    @classmethod
    def sided(cls, offset: Sequence[float], own: Sequence[float], orient: Sequence[float], above: Matrix) -> List[float]:
        """The turn a constraint's target gives, as Maya's *average* takes it: a quaternion on
        the side the angles give it that it is made of. *offset*, *own* and *orient*, the
        constraint's and the target's, as :meth:`spun`; *above*, the frame the target hangs in,
        seen from the one the driven node does, as the XYZ angles that spell it (measured in Maya
        2025, 900 of 900)."""
        return cls.turned_by(offset, own, orient, cls.spun_of(cls.parts(above)[2]))

    @classmethod
    def is_turn(cls, m: Sequence[float], near: float = 1e-4) -> bool:
        """Whether the matrix *m* turns, or mirrors, and sizes nothing: its three axes one long and
        square to each other, within *near*."""
        rows = [m[at : at + 3] for at in (0, 4, 8)]
        return all(abs(cls.dot(a, b) - (at == to)) <= near for at, a in enumerate(rows) for to, b in enumerate(rows))

    @staticmethod
    def transposed(m: Sequence[float]) -> Matrix:
        """Matrix *m* with its rows for its columns, all four."""
        return [m[column * 4 + row] for row in range(4) for column in range(4)]

    @staticmethod
    def from_quaternion(q: Sequence[float]) -> Matrix:
        """The turn of the quaternion *q*, of any length, to the last digit as Maya makes it."""
        x, y, z, w = q
        xx, yy, zz = x * x, y * y, z * z
        s = 1.0 / ((w * w + xx + yy + zz) or 1.0)
        return [
            1 - 2 * (yy + zz) * s, 2 * (x * y + z * w) * s, 2 * (x * z - y * w) * s, 0.0,
            2 * (x * y - z * w) * s, 1 - 2 * (xx + zz) * s, 2 * (y * z + x * w) * s, 0.0,
            2 * (x * z + y * w) * s, 2 * (y * z - x * w) * s, 1 - 2 * (xx + yy) * s, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]  # fmt: skip

    @classmethod
    def about(cls, axis: Sequence[float], angle: float) -> Matrix:
        """The turn by *angle* about direction *axis*."""
        return cls.from_quaternion(cls.spun_about(axis, angle))

    @classmethod
    def spun_about(cls, axis: Sequence[float], angle: float) -> List[float]:
        """The quaternion of :meth:`about`."""
        s = math.sin(angle / 2) / (math.sqrt(cls.dot(axis, axis)) or 1.0)
        return [axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2)]

    @classmethod
    def rolled(cls, axis: Sequence[float], a: Sequence[float], b: Sequence[float]) -> List[float]:
        """The quaternion of the turn about direction *axis* that takes *a* as near *b* as it can (none
        where either lies along it)."""
        size = math.sqrt(cls.dot(axis, axis)) or 1.0
        n = [v / size for v in axis]
        return cls.spun_about(n, math.atan2(cls.dot(n, cls.cross(a, b)), cls.dot(a, b) - cls.dot(a, n) * cls.dot(b, n)))

    @classmethod
    def swept(cls, a: Sequence[float], b: Sequence[float], t: float) -> List[float]:
        """The direction *t* of the way from direction *a* to *b*, at an even turn."""
        (p, q) = ([v / (math.sqrt(cls.dot(way, way)) or 1.0) for v in way] for way in (a, b))
        angle = math.acos(min(max(cls.dot(p, q), -1.0), 1.0))
        size = math.sin(angle)
        if size < 1e-9:
            return p
        return [(math.sin((1.0 - t) * angle) * x + math.sin(t * angle) * y) / size for x, y in zip(p, q)]

    @classmethod
    def between(cls, a: Sequence[float], b: Sequence[float], over: Sequence[float] = (1.0, 0.0, 0.0), straight: float = 1e-9) -> Matrix:
        """The least turn that takes direction *a* to *b*: about *over* where they oppose, as
        near as *straight* (one plus their cosine)."""
        return cls.from_quaternion(cls.spun_between(a, b, over, straight))

    @classmethod
    def spun_between(cls, a: Sequence[float], b: Sequence[float], over: Sequence[float] = (1.0, 0.0, 0.0), straight: float = 1e-9) -> List[float]:
        """The quaternion of :meth:`between`."""
        half = math.sqrt(cls.dot(a, a) * cls.dot(b, b)) + cls.dot(a, b)
        q = [*over, 0.0] if cls.opposed(a, b, straight) else [*cls.cross(a, b), half]
        size = math.sqrt(cls.dot(q, q)) or 1.0
        return [v / size for v in q]

    @classmethod
    def opposed(cls, a: Sequence[float], b: Sequence[float], straight: float = 1e-9) -> bool:
        """Whether directions *a* and *b* oppose, as near as *straight* (one plus their cosine)."""
        size = math.sqrt(cls.dot(a, a) * cls.dot(b, b))
        return size + cls.dot(a, b) <= straight * (size or 1.0)

    @classmethod
    def angle(cls, a: Sequence[float], b: Sequence[float]) -> float:
        """The angle between directions *a* and *b*, in radians, as exact near none as anywhere."""
        across = cls.cross(a, b)
        return math.atan2(math.sqrt(cls.dot(across, across)), cls.dot(a, b))

    @classmethod
    def aside(cls, a: Sequence[float]) -> List[float]:
        """The direction across *a* Maya's ``aimMatrix`` turns it over by where it must face
        about: across the axis before the one it lies along most, and it (measured, its sign by a
        share of that turn)."""
        most = max(range(3), key=lambda i: (abs(a[i]), i))
        return cls.cross([float(i == (most - 1) % 3) for i in range(3)], a)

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
    def slerp(cls, p: Sequence[float], q: Sequence[float], t: float, far: bool = False) -> List[float]:
        """The turn *t* of the way from turn *p* to *q*, quaternions all three, at an even speed: the
        short way around, or the long (*far*); *p* where the two are one, which no long way joins.

        Which way is the short one of two turns just half a turn apart, the last digit of the two says.
        So each is to be made as Maya makes it, of the angles that say it (:meth:`spun`), and never read back
        out of a matrix they were made; where a matrix is all that says it, :meth:`spun_of` (measured in
        Maya 2025: 1800 such pairs, on every axis)."""
        (x, y, z, w), (a, b, c, d) = p, q  # four numbers each: a matrix is no turn here
        dot = x * a + y * b + z * c + w * d
        if far and abs(dot) > 1.0 - 1e-14:
            return list(p)
        if (dot < 0) != far:
            q, dot = [-v for v in q], -dot
        angle = math.acos(max(min(dot, 1.0), -1.0))
        if not angle > 0.0:  # the same turn: no angle to weigh by (RigProgramWriter.slerp)
            return [x + t * (y - x) for x, y in zip(p, q)]
        whole = math.sin(angle) or 1.0
        one, two = cls._sine((1 - t) * angle) / whole, cls._sine(t * angle) / whole
        return [one * x + two * y for x, y in zip(p, q)]

    @classmethod
    def slerp_each(cls, p: Sequence[float], q: Sequence[float], shares: Any, far: Any = False) -> Any:
        """The rotation matrix of :meth:`slerp` at each of *shares* at once, an ``(n, 3, 3)`` array;
        *q* and *far* are one for all, or each one's own.

        Example:
            >>> turn = (0.0, math.pi / 2, 0.0)
            >>> bool(np.allclose(MaMatrix.slerp_each(MaMatrix.spun((0, 0, 0)), MaMatrix.spun(turn), [1.0])[0], np.reshape(MaMatrix.rotation(turn), (4, 4))[:3, :3]))
            True
        """
        import numpy as np

        shares, start = np.asarray(shares, "f8").ravel(), np.reshape(cls.from_quaternion(p), (4, 4))[:3, :3]
        (x, y, z, w), q = p, np.reshape(q, (-1, 4)).T
        *axis, w = cls.turned_by([-x, -y, -z, w], q)
        size = np.sqrt(cls.dot(axis, axis))
        turns, side = size > 0.0, np.where(cls.dot(p, q) >= 0.0, 1.0, -1.0)
        x, y, z = (v / np.where(turns, size, 1.0) * side for v in axis)
        angle = 2.0 * np.arctan2(size, np.abs(w))
        by, none = shares * np.where(np.logical_and(far, turns), angle - 2.0 * math.pi, angle), np.zeros(len(x))  # one turn: no long way joins it
        across = np.array([[none, z, -y], [-z, none, x], [y, -x, none]]).transpose(2, 0, 1)
        return start @ (np.eye(3) + np.sin(by)[:, None, None] * across + (1.0 - np.cos(by))[:, None, None] * (across @ across))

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
    """One ``animCurve``: its keys, and its value at any input, by the law its maker publishes (Autodesk's
    AnimX, checked against Maya 2025) and in its order of arithmetic, for the last bit tells which way a
    half rounds."""

    FIXED, LINEAR, FLAT, STEP, SLOW, FAST, SPLINE, CLAMPED, PLATEAU, STEP_NEXT, AUTO = 1, 2, 3, 5, 6, 7, 9, 10, 16, 17, 18
    AUTO_MIX, AUTO_EASE, AUTO_CUSTOM = 27, 28, 29
    #: The slopes of the kinds that ask no neighbor, in a curve's own units a second, as single precision holds them.
    GIVEN = {FLAT: 0.0, STEP: 0.0, STEP_NEXT: 0.0, SLOW: c_float(0.5772).value, FAST: c_float(1.732).value}
    #: The kinds that lie level at an end of the curve, and never leave the values beside a key.
    EASED = (PLATEAU, AUTO, AUTO_MIX, AUTO_EASE, AUTO_CUSTOM)
    #: How near a neighbor's value is to a key's, in a curve's own units, for a clamped tangent to lie level.
    LEVEL = 0.05
    #: How many of its clock's ticks a second has: a time is a whole number of them.
    CLOCK = 141120000
    THIRD = 1.0 / 3.0
    #: A tangent no longer than this along its curve stands upright, as far as what goes on past an end asks.
    UPRIGHT = 1e-10

    def __init__(self, xs, ys, kinds_in, kinds_out, stated_in, stated_out, weighted: bool, infinity, clocked: bool = True, every: int = AUTO):
        #: Inputs in seconds (a time curve's, *clocked*) or as driven, as finely as Maya holds either; its values.
        self.xs, self.ys = [self._tick(x) if clocked else c_float(x).value for x in xs], ys
        self.told = list(xs)  # its inputs as they were given, to tell a key by
        self.void = 0  # how many more keys its file has, whose time or value is no number
        self.kinds_in, self.kinds_out = kinds_in, kinds_out
        #: ``(dx, dy)`` of each key's tangent where the file states it, else ``None``.
        self.stated_in, self.stated_out = stated_in, stated_out
        #: *every*: the kind a key of its is made with, whatever it is given after.
        self.weighted, self.infinity, self.clocked, self.every = weighted, infinity, clocked, every
        self._tangents: Optional[Tuple[list, list]] = None
        self._spans: Dict[int, Tuple[float, ...]] = {}
        #: Whether it holds one value between its keys whatever way their tangents point: a stated one may bend it.
        self._level = len(set(ys)) == 1 and self.FIXED not in (*kinds_in, *kinds_out)

    @classmethod
    def _tick(cls, x: float) -> float:
        """The time *x*, in seconds, on the clock's nearest tick."""
        return round(x * cls.CLOCK) / cls.CLOCK

    def _slope(self, i: int, kind: int, side: int) -> float:
        """The slope a tangent of *kind* gives key *i* on *side* (0 into it, 1 out of it), from the keys beside it."""
        if kind == self.FIXED:  # stated: as it was before that, by the kind every key is made with
            kind = self.every
        if kind in self.GIVEN or kind == self.FIXED:
            return self.GIVEN.get(kind, 0.0)
        xs, ys, last, other = self.xs, self.ys, len(self.xs) - 1, i + 2 * side - 1
        if kind == self.LINEAR:
            return self._chord(min(i, other)) if 0 <= other <= last else 0.0
        if kind == self.CLAMPED and any(abs(ys[i] - ys[at]) < self.LEVEL for at in (i - 1, i + 1) if 0 <= at <= last):
            return 0.0
        if i in (0, last):
            return 0.0 if kind in self.EASED or not last else self._chord(min(i, last - 1))
        before, after, through = self._chord(i - 1), self._chord(i), (ys[i + 1] - ys[i - 1]) / (xs[i + 1] - xs[i - 1])
        if kind == self.PLATEAU:
            return through if self._keeps(i - 1, through, (i - 1, 1)) and self._keeps(i, through, (i + 1, 0)) else 0.0
        if kind not in self.EASED:
            return through
        if kind != self.AUTO:
            share = (xs[i] - xs[i - 1]) / (xs[i + 1] - xs[i - 1])
            if kind != self.AUTO_MIX:  # a custom one too, as Maya ships it: nothing in a file tells of a script put in its place
                off = share - 0.5
                share = 0.5 + off * (1.5 - 2.0 * (off * off))
            through = (1.0 - share) * before + share * after
        if (before < 0.0) != (after < 0.0) or (through < 0.0) != (after < 0.0):
            return 0.0
        return min(through, 3.0 * after, 3.0 * before) if after >= 0.0 else max(through, 3.0 * after, 3.0 * before)

    def _chord(self, i: int) -> float:
        """The slope of the straight way from key *i* to the next."""
        return (self.ys[i + 1] - self.ys[i]) / (self.xs[i + 1] - self.xs[i])

    def _keeps(self, i: int, slope: float, facing: Tuple[int, int]) -> bool:
        """Whether the span from key *i* stays between its keys' values where a plateau has *slope* at one of them and the
        other has its own, the *facing* ``(key, side)``: neither away from the way across, nor more than three times it."""
        at, side = facing
        kind = (self.kinds_out if side else self.kinds_in)[at]
        chord, slopes = 3.0 * self._chord(i) * (1.0 + 1e-9), [slope]
        if self.PLATEAU not in (kind, self.every if kind == self.FIXED else kind):  # that one keeps to it by itself
            slopes.append(self._slope(at, kind, side))
        return all(min(chord, 0.0) <= slope <= max(chord, 0.0) for slope in slopes)

    def _vector(self, slope: float, reach: float) -> Tuple[float, float]:
        """A tangent of *slope* as Maya holds one it works out: *reach* along on a weighted curve, else one long."""
        if self.weighted:
            return reach, slope * reach
        size = math.sqrt(1.0 + slope * slope)
        return 1.0 / size, slope / size

    def tangents(self) -> Tuple[list, list]:
        """``([(dx, dy) into each key], [(dx, dy) out of it])``."""
        if self._tangents is None:
            xs, last = self.xs, len(self.xs) - 1
            sides: Tuple[list, list] = ([], [])
            kinds, states = (self.kinds_in, self.kinds_out), (self.stated_in, self.stated_out)
            for i in range(last + 1):
                for side in (0, 1):
                    kind, vector, other = kinds[side][i], states[side][i], i + 2 * side - 1
                    run = abs(xs[other] - xs[i]) if 0 <= other <= last else 0.0
                    met = kinds[1 - side][other] if run else 0
                    if not vector or kind == met == self.LINEAR:  # a span straight at both its ends is, whatever is stated
                        if not run and last and kind in (self.CLAMPED, self.PLATEAU):  # past an end: on, as the other side came
                            kind, at = kinds[1 - side][i], 1 - side
                            stated = states[at][i]
                            slope = self.slope_of(stated) if stated and kind != self.FIXED else self._slope(i, kind, at)
                        else:
                            slope = self._slope(i, kind, side)
                        vector = self._vector(slope, run or 1.0)
                        if self.weighted and run and slope == self._chord(min(i, other)):  # along the way across: no digit lost
                            vector = run, self.ys[max(i, other)] - self.ys[min(i, other)]
                    sides[side].append(vector)
            self._tangents = sides
        return self._tangents

    @staticmethod
    def slope_of(vector: Tuple[float, float]) -> float:
        """The slope a span leaves or meets a key by; none where *vector* does not go along."""
        return vector[1] / vector[0] if vector[0] else 0.0

    @classmethod
    def goes_on(cls, vector: Tuple[float, float]) -> float:
        """The slope a curve goes on by past an end."""
        dx, dy = vector
        return math.tan(math.atan(dy / dx) if abs(dx) > cls.UPRIGHT else math.copysign(math.pi / 2.0, dy) if abs(dy) > cls.UPRIGHT else 0.0)

    def span(self, i: int) -> Tuple[float, ...]:
        """The span from key *i* that no kind holds or draws straight, as numbers: ``(a, b, c, d, first, second)``, its value
        being ``((a * t + b) * t + c) * t + d``. On an unweighted curve *t* is how far it is past the key; on a weighted
        one how far along its way, *first* and *second* being where its two control points stand, as shares of the span."""
        if i not in self._spans:
            x0, y0, x3, y3 = self.xs[i], self.ys[i], self.xs[i + 1], self.ys[i + 1]
            if self.weighted:
                first, second, y1, y2 = self._along(i)
                a, b, c = y1 - y0, y2 - y1, y3 - y2
                d = b - a
                self._spans[i] = c - b - d, d + d + d, a + a + a, y0, first, second
            else:
                run, rise, (leaves, meets) = x3 - x0, y3 - y0, self._over(i)
                by, a, b = 1.0 / (run * run), run * leaves, run * meets
                bends = ((a + b - rise - rise) * by / run, (rise + rise + rise - a - a - b) * by) if leaves != meets or leaves != rise / run else (0.0, 0.0)
                self._spans[i] = *bends, leaves, y0, 0.0, 0.0
        return self._spans[i]

    def handles(self, i: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """The control points the span from key *i* plays by, ``(dx, dy)`` each: the one after that key, from it, and the
        one before the next, to that. Either may stand up to a third of the span past its other end."""
        run = self.xs[i + 1] - self.xs[i]
        if not self.weighted:
            leaves, meets = self._over(i)
            return (run * self.THIRD, run * self.THIRD * leaves), (run * self.THIRD, run * self.THIRD * meets)
        first, second, y1, y2 = self._along(i)
        return (run * first, y1 - self.ys[i]), (run * (1.0 - second), self.ys[i + 1] - y2)

    def _points(self, i: int) -> Tuple[float, ...]:
        """The control points the tangents of the span from key *i* state: ``(x1, y1, x2, y2)``."""
        x0, y0, x3, y3 = self.xs[i], self.ys[i], self.xs[i + 1], self.ys[i + 1]
        if self._level:
            return x0 + (x3 - x0) * self.THIRD, y0, x3 - (x3 - x0) * self.THIRD, y3
        into, out = self.tangents()
        x1, y1 = x0 + out[i][0] * self.THIRD, y0 + out[i][1] * self.THIRD
        return x1, y1, x3 - into[i + 1][0] * self.THIRD, y3 - into[i + 1][1] * self.THIRD

    def _over(self, i: int) -> Tuple[float, float]:
        """The slopes the unweighted span from key *i* starts and ends by: those of its tangents, or of the way
        across where both lie along that (or are none)."""
        x0, y0, x3, y3 = self.xs[i], self.ys[i], self.xs[i + 1], self.ys[i + 1]
        x1, y1, x2, y2 = self._points(i)
        run, rise, ends = x3 - x0, y3 - y0, ((x1 - x0, y1 - y0), (x3 - x2, y3 - y2))
        if all(abs(run * dy - rise * dx) <= abs(2e-7 * run * dy) for dx, dy in ends):
            return rise / run, rise / run
        return self.slope_of(ends[0]), self.slope_of(ends[1])

    def _along(self, i: int) -> Tuple[float, float, float, float]:
        """The control points of the weighted span from key *i*: ``(how far along it the first stands, the second, their
        values)``. Two that would have it play backward are shortened, each along its own slope, until it does not."""
        x0, y0, x3, y3 = self.xs[i], self.ys[i], self.xs[i + 1], self.ys[i + 1]
        x1, y1, x2, y2 = self._points(i)
        first, second = was = (x1 - x0) / (x3 - x0), (x2 - x0) / (x3 - x0)
        first, second = max(first, 0.0), min(second, 1.0)
        if first > 1.0 or second < 0.0:
            first, second = self._forward(first, 1.0 - second)
        if first != was[0] and abs(was[0]) > 1e-10:
            y1 = y0 + (y1 - y0) * first / was[0]
        if second != was[1] and abs(was[1] - 1.0) > 1e-10:
            y2 = y3 - (y3 - y2) * (1.0 - second) / (1.0 - was[1])
        return first, second, y1, y2

    @staticmethod
    def _forward(first: float, last: float) -> Tuple[float, float]:
        """How far along a span its control points may stand, *first* from its start and *last* from its end
        (one past the whole of it), for it to play forward: both in an ellipse, *first* kept where it can be."""
        near = 1e-10
        if first * (first - 2.0 + last) + last * (last - 2.0) + 1.0 + near > 0.0:
            if first + near < 4.0 / 3.0:
                b, c = first - 2.0, first - 1.0
                off = math.sqrt(max(b * b - 4.0 * c * c, 0.0))
                high, low = (off - b) * 0.5, (-b - off) * 0.5
                last = high - near if last + near > high else max(last, low + near)
            else:
                first, last = 4.0 / 3.0 - near, 1.0 / 3.0 - near
        return first, 1.0 - last

    def moves(self, rate: float) -> Tuple[Set[int], bool]:
        """``(the whole frames, at *rate* a second, between which and the next its value
        changes, whether it goes on past its keys)``."""
        found: Set[int] = set()
        for i in range(len(self.xs) - 1):
            kind, level = self.kinds_out[i], self.ys[i] == self.ys[i + 1]
            if level and kind == self.kinds_in[i + 1] == self.LINEAR:
                continue  # as most of a baked curve's
            a, b = self.xs[i] * rate, self.xs[i + 1] * rate
            if kind in (self.STEP, self.STEP_NEXT):
                if not level:
                    found.add(math.ceil(b - 1e-6) - 1 if kind == self.STEP else math.floor(a + 1e-6))
            elif not level or any(abs(side[at][1]) > 1e-9 for side, at in zip(self.tangents(), (i + 1, i))):
                found.update(range(math.floor(a + 1e-6), math.ceil(b - 1e-6)))
        return found, len(self.xs) > 1 and any(int(mode) for mode in self.infinity)

    def at(self, x: float) -> float:
        xs, ys = self.xs, self.ys
        if not xs:
            return 0.0
        x = self._tick(x) if self.clocked else float(x)
        if not xs[0] <= x <= xs[-1]:
            return self._outside(x)
        on = x if self.clocked else c_float(x).value  # a driven one stands on a key by what single precision tells
        i = bisect_right(xs, on) - 1
        if xs[i] == on:
            return ys[i]
        kind = self.kinds_out[i]
        if kind == self.STEP:
            return ys[i]
        if kind == self.STEP_NEXT:
            return ys[i + 1]
        if kind == self.kinds_in[i + 1] == self.LINEAR:
            return self._straight(x, xs[i], ys[i], xs[i + 1], ys[i + 1])
        return self._bent(x, xs[i], xs[i + 1], self.span(i))

    def at_each(self, xs: Iterable[float]) -> List[float]:
        """:meth:`at` for many inputs at once: those between two keys no step holds by arrays, any other by itself.

        Example:
            >>> bends = MaCurve([1.0, 2.0, 4.0], [0.0, 5.0, 1.0], [9] * 3, [9] * 3, [(1.0, 2.0)] * 3, [None] * 3, True, (3, 1))
            >>> at = [n / 7 for n in range(40)]
            >>> max(abs(a - bends.at(x)) for a, x in zip(bends.at_each(at), at)) < 1e-12
            True
        """
        import numpy as np

        xs, last = list(xs), len(self.xs) - 1
        if last < 1 or len(xs) <= last:  # as many spans as inputs: nothing to share
            return [self.at(x) for x in xs]
        at, keys, held = np.asarray(xs, "f8"), np.asarray(self.xs, "f8"), np.asarray(self.ys, "f8")
        at = np.rint(at * self.CLOCK) / self.CLOCK if self.clocked else at
        on = at if self.clocked else at.astype("f4").astype("f8")
        i = np.searchsorted(keys, on, "right") - 1
        bent = (at > keys[0]) & (at < keys[-1]) & (i >= 0) & (i < last)
        bent[bent] = (on[bent] > keys[i[bent]]) & ~np.isin(np.asarray(self.kinds_out)[i[bent]], (self.STEP, self.STEP_NEXT))
        out = np.empty(len(at))
        out[~bent] = [self.at(x) for x in at[~bent].tolist()]
        leaves, meets = (np.asarray(kinds) == self.LINEAR for kinds in (self.kinds_out, self.kinds_in))
        straight = bent.copy()
        straight[bent] = leaves[i[bent]] & meets[i[bent] + 1]
        x, on = at[straight], i[straight]
        out[straight] = self._straight(x, keys[on], held[on], keys[on + 1], held[on + 1])
        bent &= ~straight
        if bent.any():
            spans, which = np.unique(i[bent], return_inverse=True)
            out[bent] = self._bent(at[bent], keys[i[bent]], keys[i[bent] + 1], np.array([self.span(n) for n in spans.tolist()], "f8")[which].T)
        return out.tolist()

    @staticmethod
    def _straight(x: Any, x0: Any, y0: Any, x3: Any, y3: Any) -> Any:
        """The value at *x* on the straight way between two keys: numbers, or arrays."""
        return y0 + (x - x0) / (x3 - x0) * (y3 - y0)

    def _bent(self, x: Any, x0: Any, x3: Any, span: Any) -> Any:
        """The value at *x* between two keys at *x0* and *x3*, by :meth:`span`: numbers, or arrays."""
        a, b, c, d, first, second = span
        t = self._reached((x - x0) / (x3 - x0), first, second) if self.weighted else x - x0
        return t * (t * (t * a + b) + c) + d

    @staticmethod
    def _reached(share: Any, first: Any, second: Any) -> Any:
        """How far along its way a weighted span is at *share* of its input, its control points at *first* and
        *second* of it: numbers, or arrays."""
        low, high, t = 0.0, 1.0, share
        across = first, second - first, 1.0 - second
        cubic, square, line = across[2] - 2.0 * across[1] + across[0], 3.0 * (across[1] - across[0]), 3.0 * first
        for _ in range(53):
            t = (low + high) / 2
            past = t * (t * (t * cubic + square) + line) >= share
            low, high = low + (1 - past) * (t - low), high - past * (high - t)
        even = (abs(first - 1.0 / 3.0) < 1e-6) & (abs(second - 2.0 / 3.0) < 1e-6)  # each a third of the way: as far along as the input is
        return even * share + (1 - even) * t

    def _outside(self, x: float) -> float:
        """Before the first key or past the last: 0 constant, 1 linear, 3 cycle, 4
        cycle with offset, 5 oscillate."""
        xs, ys = self.xs, self.ys
        before = x < xs[0]
        mode, edge, span = int(self.infinity[0 if before else 1]), 0 if before else -1, xs[-1] - xs[0]
        if mode == 0 or not span:  # one key alone holds, whatever it states
            return ys[edge]
        if mode == 1:
            into, out = self.tangents()
            return ys[edge] + (x - xs[edge]) * self.goes_on(into[0] if before else out[-1])
        share, whole = math.modf(abs((x - xs[edge]) / span))
        at, turns = span * share, whole + 1.0
        back = before if mode != 5 else (turns % 2.0 != 0.0) != before  # from the last key, against its way
        at = xs[-1] - at if back else xs[0] + at
        return self.at(min(max(at, xs[0]), xs[-1])) + ((-turns if before else turns) * (ys[-1] - ys[0]) if mode == 4 else 0.0)

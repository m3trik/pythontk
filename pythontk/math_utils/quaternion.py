# !/usr/bin/python
# coding=utf-8
"""Rotation math on plain tuples -- quaternions, rotation matrices and Euler
angles in ONE convention, the one every consumer here shares.

- A quaternion is ``(x, y, z, w)`` -- the glTF, engine and ``MQuaternion``
  layout.
- ``multiply(a, b)`` is ``a (x) b``: ``b`` applied first, so a child's world
  rotation is ``multiply(parent, local)``.
- A matrix is a 3 x 3 list of ROWS for COLUMN vectors: ``v' = M v``.
- Euler angles are degrees per axis, ``(x, y, z)``, in Maya's rotate order:
  ``"xyz"`` applies x first, so the rotation is ``Rz Ry Rx`` -- FBX's
  ``eEulerXYZ`` too.

Zero-dependency and written to port: the articulated rig's web and engine
runtimes carry ports of the same arithmetic, pinned by golden cases, so a step
changed here is a step changed in every port. :meth:`Quaternion.decompose`
and :meth:`Quaternion.turning_axes` alone take whole clips, on numpy, and no
runtime ports them.
"""

import math
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

Quat = Tuple[float, float, float, float]
Vec = Tuple[float, float, float]


class Quaternion:
    """Unit-quaternion rotation math on ``(x, y, z, w)`` tuples (module
    docstring: the convention).

    Example:
        >>> q = Quaternion.from_euler("zxy", (10.0, 20.0, 30.0))
        >>> m = Quaternion.to_matrix(q)
        >>> [round(v, 9) for v in Quaternion.matrix_euler("zxy", m)]
        [10.0, 20.0, 30.0]
    """

    IDENTITY: Quat = (0.0, 0.0, 0.0, 1.0)
    #: An Euler order's letters -> axis index.
    AXES = {"x": 0, "y": 1, "z": 2}
    #: Under this norm a quaternion is no rotation (:meth:`normalize`).
    DEGENERATE = 1.0e-12
    #: Above this ``|dot|`` two rotations are interpolated linearly
    #: (:meth:`slerp`): ``sin(theta)`` is too small to divide by.
    PARALLEL = 0.9995
    #: Under this ``cos`` of the middle angle an Euler triple is at gimbal
    #: lock (:meth:`matrix_euler`).
    GIMBAL = 1.0e-6
    #: Under this ``sin`` of the angle between them a forward runs along an
    #: up (:meth:`look_rotation`): the up then gives no way to turn.
    ALONG = 1.0e-9
    #: At or under this share of its longest axis a transform's axis is flat
    #: (:meth:`decompose`): it has no direction of its own.
    FLAT = 1.0e-9

    @staticmethod
    def multiply(a: Sequence[float], b: Sequence[float]) -> Quat:
        """``a (x) b``: the rotation *b* followed by *a*."""
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )

    @staticmethod
    def conjugate(q: Sequence[float]) -> Quat:
        """The inverse of the unit quaternion *q*."""
        return (-q[0], -q[1], -q[2], q[3])

    @classmethod
    def normalize(cls, q: Sequence[float]) -> Quat:
        """*q* at unit length; :attr:`IDENTITY` for one too short to be a
        rotation (under :attr:`DEGENERATE`)."""
        n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        if n < cls.DEGENERATE:
            return cls.IDENTITY
        return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)

    @staticmethod
    def rotate(q: Sequence[float], v: Sequence[float]) -> Vec:
        """*v* rotated by the unit quaternion *q*."""
        ux, uy, uz, w = q[0], q[1], q[2], q[3]
        tx = (uy * v[2] - uz * v[1]) * 2.0
        ty = (uz * v[0] - ux * v[2]) * 2.0
        tz = (ux * v[1] - uy * v[0]) * 2.0
        return (
            (v[0] + tx * w) + (uy * tz - uz * ty),
            (v[1] + ty * w) + (uz * tx - ux * tz),
            (v[2] + tz * w) + (ux * ty - uy * tx),
        )

    @classmethod
    def from_axis_angle(cls, axis: Union[int, Sequence[float]], degrees: float) -> Quat:
        """A rotation of *degrees* about *axis*: an axis index (0, 1, 2 for
        x, y, z -- the other components exactly 0) or a 3-vector (normalized
        here; a zero one is no rotation)."""
        half = math.radians(degrees) * 0.5
        s = math.sin(half)
        if isinstance(axis, int):
            return (
                s if axis == 0 else 0.0,
                s if axis == 1 else 0.0,
                s if axis == 2 else 0.0,
                math.cos(half),
            )
        n = math.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
        if n < cls.DEGENERATE:
            return cls.IDENTITY
        return (axis[0] / n * s, axis[1] / n * s, axis[2] / n * s, math.cos(half))

    @classmethod
    def from_euler(cls, order: str, degrees: Sequence[float]) -> Quat:
        """The rotation of Euler *degrees* ``(x, y, z)`` in Maya's *order*:
        ``"xyz"`` applies x first, so it is ``Rz (x) Ry (x) Rx``. *order* may
        name fewer axes (``"z"``): those it leaves out do not turn."""
        q = cls.IDENTITY
        for c in order:  # innermost first; each later one is applied after
            axis = cls.AXES[c]
            q = cls.multiply(cls.from_axis_angle(axis, degrees[axis]), q)
        return q

    @staticmethod
    def to_matrix(q: Sequence[float]) -> List[List[float]]:
        """The rotation matrix of the unit quaternion *q* (rows, column
        vectors). Normalize a quaternion read from a file first."""
        x, y, z, w = q
        return [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]

    @staticmethod
    def from_matrix(m: Sequence[Sequence[float]]) -> Quat:
        """The unit quaternion of rotation matrix *m* (rows, column vectors);
        Shepperd's method, so no branch divides by a small number."""
        trace = m[0][0] + m[1][1] + m[2][2]
        if trace > 0.0:
            s = 2.0 * math.sqrt(trace + 1.0)
            return (
                (m[2][1] - m[1][2]) / s,
                (m[0][2] - m[2][0]) / s,
                (m[1][0] - m[0][1]) / s,
                0.25 * s,
            )
        i = max(range(3), key=lambda k: m[k][k])
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + m[i][i] - m[j][j] - m[k][k])
        q = [0.0, 0.0, 0.0, (m[k][j] - m[j][k]) / s]
        q[i], q[j], q[k] = 0.25 * s, (m[j][i] + m[i][j]) / s, (m[k][i] + m[i][k]) / s
        return (q[0], q[1], q[2], q[3])

    @classmethod
    def decompose(cls, matrices: Any) -> Tuple[Any, Any, Any, float]:
        """Transforms as translation, rotation and scale -- the parts a glTF
        node or an engine's transform holds -- read in time order.

        Each is ``T R S`` (column vectors). A mirror is a negative X scale. A
        transform flat on one axis keeps its rotation, the axis restored from
        the other two; one with no two axes left (scaled away) holds the
        rotation of the one before it, else after it. Each rotation has the
        sign nearest the one before, so interpolating between two takes the
        shorter arc. A sheared transform is no ``T R S``: the rotation is the
        one its X and XY plane give, and the shear is returned.

        Weighed: pxr's ``Gf.Matrix4d.Factor`` factors one matrix at a time,
        keeps no sign nearest the one before and refuses a flat one (measured:
        it returns ``False``), and pxr is no base dependency of this package
        (the ``usd`` extra); numpy is.

        Parameters:
            matrices: ``(N, 4, 4)``, rows for column vectors.

        Returns:
            ``(translations (N, 3), rotations (N, 4), scales (N, 3), shear)``,
            numpy arrays, *shear* the largest cosine between two axes of one
            transform (0 = every one is ``T R S``).
        """
        import numpy as np

        m = np.asarray(matrices, float).reshape(-1, 4, 4)
        axes = np.swapaxes(m[:, :3, :3], 1, 2).copy()  # (N, axis, 3)
        scale = np.linalg.norm(axes, axis=2)
        flat = scale <= np.maximum(scale.max(axis=1, keepdims=True) * cls.FLAT, np.finfo(float).tiny)
        axes /= np.where(flat, 1.0, scale)[:, :, None]
        gone = flat.sum(axis=1) > 1
        axes[gone] = np.eye(3)
        for i in range(3):
            one = flat[:, i] & ~gone
            axes[one, i] = np.cross(axes[one, (i + 1) % 3], axes[one, (i + 2) % 3])

        held = ~(flat.any(axis=1))
        leans = [np.abs((axes[held, i] * axes[held, (i + 1) % 3]).sum(axis=1)).max(initial=0.0) for i in range(3)]
        for i in range(3):  # a flat axis' other two
            one = flat[:, i] & ~gone
            leans.append(np.abs((axes[one, (i + 1) % 3] * axes[one, (i + 2) % 3]).sum(axis=1)).max(initial=0.0))

        mirrored = np.linalg.det(axes) < 0.0
        axes[mirrored, 0] *= -1.0
        scale = np.where(flat, 0.0, scale)
        scale[mirrored, 0] *= -1.0

        def unit(v: Any) -> Any:
            length = np.linalg.norm(v, axis=1, keepdims=True)
            return v / np.where(length > 0.0, length, 1.0)

        x = unit(axes[:, 0])
        y = unit(axes[:, 1] - x * (axes[:, 1] * x).sum(axis=1, keepdims=True))
        r = np.stack([x, y, np.cross(x, y)], axis=2)

        # Shepperd's method: each row is 4 * one component * the quaternion,
        # the row of the largest component dividing by no small number.
        d = r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]
        sums = r[:, 0, 1] + r[:, 1, 0], r[:, 0, 2] + r[:, 2, 0], r[:, 1, 2] + r[:, 2, 1]
        turns = r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]
        rows = np.array([
            [1.0 + d[0] - d[1] - d[2], sums[0], sums[1], turns[0]],
            [sums[0], 1.0 - d[0] + d[1] - d[2], sums[2], turns[1]],
            [sums[1], sums[2], 1.0 - d[0] - d[1] + d[2], turns[2]],
            [turns[0], turns[1], turns[2], 1.0 + d[0] + d[1] + d[2]],
        ])  # (4, 4, N)
        largest = np.argmax(np.stack([rows[k, k] for k in range(4)]), axis=0)
        q = unit(rows[largest, :, np.arange(len(m))])

        if gone.any() and not gone.all():
            kept = np.where(~gone)[0]
            before = np.searchsorted(kept, np.arange(len(m)), side="right") - 1
            q = q[kept[np.maximum(before, 0)]]
        if len(q):
            q[0] *= -1.0 if q[0, 3] < 0.0 else 1.0
            flips = np.where((q[1:] * q[:-1]).sum(axis=1) < 0.0, -1.0, 1.0)
            q[1:] *= np.cumprod(flips)[:, None]
        return m[:, :3, 3].copy(), q + 0.0, scale + 0.0, float(max(leans))

    @classmethod
    def turning_axes(cls, order: str, angles: Any, within: float) -> List[int]:
        """The axes of keyed Euler *angles* that turn: the fewest whose motion,
        the others held at their first row, leaves every rotation within
        *within* of its own (the largest change of a matrix entry: about
        radians). Near gimbal lock single precision spreads the inner and outer
        angles together, far past any threshold of one angle, while the turn
        they make stands; held together they leave it where it was. Of the
        sets held alike, the least spread is held.

        Parameters:
            order: Maya's rotate order of *angles*.
            angles: ``(N, 3)`` degrees ``(x, y, z)``, one row a key.
            within: How far a matrix entry may move and still stand: what the
                precision the angles were read in leaves.

        Returns:
            The axes that turn, in ascending order; numpy, like :meth:`decompose`.
        """
        import itertools

        import numpy as np

        rows = np.asarray(angles, float).reshape(-1, 3)

        def turned(degrees: Any) -> Any:
            out = np.broadcast_to(np.eye(3), (len(degrees), 3, 3)).copy()
            radians = np.radians(degrees)
            for letter in order:  # innermost first; each later one is applied after
                i = cls.AXES[letter]
                j, k = (i + 1) % 3, (i + 2) % 3
                about = np.broadcast_to(np.eye(3), (len(degrees), 3, 3)).copy()
                about[:, j, j] = about[:, k, k] = np.cos(radians[:, i])
                about[:, k, j] = np.sin(radians[:, i])
                about[:, j, k] = -about[:, k, j]
                out = about @ out
            return out

        spread = np.ptp(rows, axis=0) if len(rows) else np.zeros(3)
        moving = [axis for axis in range(3) if spread[axis] > 0.0]
        turns = turned(rows)
        for size in range(len(moving), 0, -1):
            for held in sorted(itertools.combinations(moving, size), key=lambda held: spread[list(held)].sum()):
                still = rows.copy()
                still[:, list(held)] = rows[0, list(held)]
                if np.abs(turned(still) - turns).max() <= within:
                    return [axis for axis in moving if axis not in held]
        return moving

    @classmethod
    def look_rotation(
        cls,
        forward: Sequence[float],
        up: Sequence[float] = (0.0, 1.0, 0.0),
        fallback_up: Optional[Sequence[float]] = None,
    ) -> Quat:
        """The rotation turning ``+Z`` to *forward* with ``+Y`` as near *up* as
        that leaves it (an engine's look rotation): its ``X`` is
        ``Y x Z``. Where *forward* runs along *up* (an arrow straight down),
        *fallback_up* stands in for *up* -- else the world axis least along
        *forward* -- so the rotation never spins about it. Neither vector
        need be of unit length. A frame's axes are the columns of
        :meth:`to_matrix` of the result.

        Raises:
            ValueError: *forward* has no length.
        """

        def unit(v: Sequence[float]) -> Optional[List[float]]:
            n = math.sqrt(sum(c * c for c in v))
            return None if n < cls.DEGENERATE else [c / n for c in v]

        z = unit(forward)
        if z is None:
            raise ValueError("a rotation looks along a forward with a length")

        def level(u: Sequence[float]) -> Optional[List[float]]:
            u = unit(u)
            if u is None:
                return None
            d = sum(a * b for a, b in zip(u, z))
            rest = [a - d * b for a, b in zip(u, z)]
            return unit(rest) if math.sqrt(sum(c * c for c in rest)) >= cls.ALONG else None

        y = level(up)
        if y is None and fallback_up is not None:
            y = level(fallback_up)
        if y is None:
            least = min(range(3), key=lambda i: abs(z[i]))
            y = level([1.0 if i == least else 0.0 for i in range(3)])
        x = [y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0]]
        return cls.from_matrix([[x[r], y[r], z[r]] for r in range(3)])

    @classmethod
    def matrix_euler(cls, order: str, m: Sequence[Sequence[float]]) -> Vec:
        """Euler degrees ``(x, y, z)`` of rotation matrix *m* in Maya's
        *order* -- :meth:`from_euler` composes them back to *m*.

        *order* ``o0 o1 o2`` composes ``M = R_o2 R_o1 R_o0``. With ``a, b, c =
        o2, o1, o0`` and ``s`` the parity of ``(a, b, c)`` (+1 cyclic), the
        middle angle is ``asin(s M[a][c])`` -- always in [-90, 90] -- and the
        outer two come from the row and column it leaves. At gimbal lock
        (``cos`` of the middle under :attr:`GIMBAL`) the innermost is 0 and
        the outermost takes the whole turn. Of a rotation's two triples this
        is the one with the middle in range; the other is ``(A + 180, 180 -
        B, C + 180)`` in order.
        """
        a, b, c = cls.AXES[order[2]], cls.AXES[order[1]], cls.AXES[order[0]]
        s = 1.0 if (b - a) % 3 == 1 else -1.0
        sin_b = max(-1.0, min(1.0, s * m[a][c]))
        angle_b = math.asin(sin_b)
        if math.cos(angle_b) > cls.GIMBAL:
            angle_a = math.atan2(-s * m[b][c], m[c][c])
            angle_c = math.atan2(-s * m[a][b], m[a][a])
        else:
            angle_c = 0.0
            angle_a = math.atan2(s * m[c][b], m[b][b])
        out = [0.0, 0.0, 0.0]
        out[a] = math.degrees(angle_a)
        out[b] = math.degrees(angle_b)
        out[c] = math.degrees(angle_c)
        return (out[0], out[1], out[2])

    @classmethod
    def euler_near(
        cls,
        order: str,
        euler: Sequence[float],
        previous: Optional[Sequence[float]] = None,
    ) -> Vec:
        """The spelling of Euler *euler* (degrees, Maya's *order*) nearest
        *previous*: the filter a keyed rotation needs, so a curve built from
        per-key decompositions never flips.

        Each rotation has a second triple (``A + 180, 180 - B, C + 180`` in
        order) and every angle is good to a multiple of 360; of those, the
        one nearest *previous* (summed degrees) is taken. At gimbal lock
        (``cos`` of the middle under :attr:`GIMBAL`) only the inner and outer
        angles' sum or difference is fixed, and a reader puts the whole turn
        on one of them (:meth:`matrix_euler` on the outer, Maya's
        ``MEulerRotation`` on the inner): of the splits as near *previous* as
        any, the one nearest the reader's is taken, so a key carries the turn
        as the key before it did -- a fixed split spiked whichever curve a
        sweep through the lock did not ride by the whole turn for one frame.
        With no *previous* (a first key) *euler* is returned as given.
        """
        e = [float(v) for v in euler]
        if previous is None:
            return (e[0], e[1], e[2])
        prev = [float(v) for v in previous]

        def wrapped(degrees: float) -> float:  # the shortest way round
            return degrees - 360.0 * round(degrees / 360.0)

        inner, middle, outer = (cls.AXES[axis] for axis in order)
        if math.cos(math.radians(e[middle])) <= cls.GIMBAL:
            # Moving the pair (t, k t) keeps the rotation: k is the middle
            # angle's sign times the order's parity (+1 cyclic).
            k = (1.0 if e[middle] > 0.0 else -1.0) * (
                1.0 if (middle - inner) % 3 == 1 else -1.0
            )
            lo, hi = sorted(
                (wrapped(prev[inner] - e[inner]), wrapped(k * (prev[outer] - e[outer])))
            )
            shift = min(max(0.0, lo), hi)
            e[inner] += shift
            e[outer] += k * shift
        twin = [v + 180.0 for v in e]
        twin[middle] = 180.0 - e[middle]
        best, best_cost = None, None
        for candidate in (e, twin):
            near = [v + 360.0 * round((p - v) / 360.0) for v, p in zip(candidate, prev)]
            cost = sum(abs(v - p) for v, p in zip(near, prev))
            if best_cost is None or cost < best_cost:
                best, best_cost = near, cost
        return (best[0], best[1], best[2])

    @classmethod
    def arc(cls, a: Sequence[float], b: Sequence[float]) -> Callable[[float], Quat]:
        """The shorter arc from *a* to *b*, as ``u -> rotation``: :meth:`slerp`
        with the work of the pair done once, for a caller reading one pair at
        many *u* (measured: a third off each read)."""
        dot = sum(x * y for x, y in zip(a, b))
        if dot < 0.0:
            b = tuple(-x for x in b)
            dot = -dot
        if not dot <= cls.PARALLEL:  # nearly parallel, or not a number: lerp, then renormalize

            def at(u: float) -> Quat:
                out = tuple(x + (y - x) * u for x, y in zip(a, b))
                norm = math.sqrt(sum(x * x for x in out)) or 1.0
                return tuple(x / norm for x in out)  # type: ignore[return-value]

            return at
        theta = math.acos(max(-1.0, min(1.0, dot)))
        sin_theta = math.sin(theta)

        def at(u: float) -> Quat:
            wa = math.sin((1.0 - u) * theta) / sin_theta
            wb = math.sin(u * theta) / sin_theta
            out = tuple(x * wa + y * wb for x, y in zip(a, b))
            norm = math.sqrt(sum(x * x for x in out)) or 1.0
            return tuple(x / norm for x in out)  # type: ignore[return-value]

        return at

    @classmethod
    def slerp(cls, a: Sequence[float], b: Sequence[float], u: float) -> Quat:
        """The rotation *u* of the way from *a* to *b* along the shorter arc,
        unit length -- glTF's LINEAR rule for a rotation channel. Nearly
        parallel rotations (``|dot|`` over :attr:`PARALLEL`) interpolate
        linearly, then normalize."""
        return cls.arc(a, b)(u)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

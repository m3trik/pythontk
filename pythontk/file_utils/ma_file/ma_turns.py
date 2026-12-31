# !/usr/bin/python
# coding=utf-8
"""A turn keyed by quaternion: as Maya plays one, and as the curves another app keys it by.

Maya keys a turn by three angles, and may play them as one quaternion (an ``animCurve``'s
``rotationInterpolation``): :class:`MaTurns`. Blender keys the quaternion's four numbers, or
an axis and an angle, each a curve of its own. Neither app has the other's shape between two
keys, so :class:`TurnFit` finds the curves of the one that play what the other does, on the
keys a person set, with a key more only where no curve on those alone does. Such a key says
so (``CurveKey.generated``), and a reader leaves out each it does not need.

A quaternion here is ``(x, y, z, w)``, many of them an ``(n, 4)`` array; angles are Maya's.
"""

import bisect
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from pythontk.file_utils.ma_file.ma_math import MaCurve, MaMatrix
from pythontk.math_utils.key_curve import CurveKey, KeyCurve

#: ``turns(times) -> (n, 4)``: a turn at any frame.
Turning = Callable[[Any], Any]


class _Turns:
    """Quaternions, many at once."""

    @staticmethod
    def product(a: Any, b: Any) -> Any:
        """*b*, then *a*, of each row."""
        import numpy as np

        (x, y, z, w), (i, j, k, r) = np.moveaxis(np.asarray(a, "f8"), -1, 0), np.moveaxis(np.asarray(b, "f8"), -1, 0)
        return np.stack((w * i + x * r + y * k - z * j, w * j - x * k + y * r + z * i, w * k + x * j - y * i + z * r, w * r - x * i - y * j - z * k), -1)

    @staticmethod
    def back(q: Any) -> Any:
        """The turn that undoes each."""
        import numpy as np

        return np.asarray(q, "f8") * (-1.0, -1.0, -1.0, 1.0)

    @staticmethod
    def one_long(q: Any) -> Any:
        """Each put to length one; one of no length is no turn, as Blender reads it."""
        import numpy as np

        q = np.array(q, "f8")
        size = np.linalg.norm(q, axis=-1, keepdims=True)
        return np.where(size > 1e-12, q / np.where(size > 1e-12, size, 1.0), (0.0, 0.0, 0.0, 1.0))

    @staticmethod
    def apart(a: Any, b: Any) -> Any:
        """How far each of *a* turns from that of *b*, in degrees, whichever side each is on."""
        import numpy as np

        near = np.minimum(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))
        return np.degrees(4.0 * np.arcsin(np.clip(near / 2.0, 0.0, 1.0)))

    @staticmethod
    def one_side(q: Any) -> Any:
        """Each on the side of the one before it: a play of them never jumps to the other."""
        import numpy as np

        q = np.array(q, "f8")
        return q * np.concatenate(([1.0], np.cumprod(np.where((q[1:] * q[:-1]).sum(-1) < 0.0, -1.0, 1.0))))[:, None]

    @staticmethod
    def swept(a: Any, b: Any, t: Any) -> Any:
        """From *a* to *b* by the share *t*, the way round they stand."""
        import numpy as np

        dot = np.clip((a * b).sum(-1), -1.0, 1.0)
        angle = np.arccos(dot)
        sine = np.where(dot < 1.0 - 1e-12, np.sin(angle), 1.0)
        first, last = (np.where(dot < 1.0 - 1e-12, np.sin(share * angle) / np.where(sine == 0.0, 1.0, sine), alone) for share, alone in ((1.0 - t, 1.0), (t, 0.0)))
        return first[..., None] * a + last[..., None] * b

    @classmethod
    def of_angles(cls, angles: Any, order: int = 0) -> Any:
        """The turn of each row of *angles* (radians) in *order*."""
        import numpy as np

        half, out = np.asarray(angles, "f8") / 2.0, None
        for letter in MaMatrix.ORDERS[int(order)]:
            axis = "xyz".index(letter)
            one = np.zeros((len(half), 4))
            one[:, axis], one[:, 3] = np.sin(half[:, axis]), np.cos(half[:, axis])
            out = one if out is None else cls.product(one, out)
        return out

    @staticmethod
    def rows(q: Any) -> Any:
        """The ``(n, 3, 3)`` matrix of each, its rows its axes (``MaMatrix.euler_each``), as
        ``MaMatrix.from_quaternion`` makes one."""
        import numpy as np

        x, y, z, w = np.asarray(q, "f8").T
        xx, yy, zz = x * x, y * y, z * z
        s = 1.0 / (w * w + xx + yy + zz)
        cells = (
            1 - 2 * (yy + zz) * s, 2 * (x * y + z * w) * s, 2 * (x * z - y * w) * s, 2 * (x * y - z * w) * s, 1 - 2 * (xx + zz) * s, 2 * (y * z + x * w) * s,
            2 * (x * z + y * w) * s, 2 * (y * z - x * w) * s, 1 - 2 * (xx + yy) * s,
        )  # fmt: skip
        return np.stack(cells, 1).reshape(-1, 3, 3)

    @classmethod
    def of_matrices(cls, turns: Any) -> Any:
        """The turn of each of the ``(n, 3, 3)`` matrices *turns*, whose columns are its axes."""
        import numpy as np

        m = np.asarray(turns, "f8")
        xx, yy, zz = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
        a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
        d, e, f = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]
        ways = np.stack(
            (
                np.stack((1 + xx - yy - zz, d, e, a), 1), np.stack((d, 1 - xx + yy - zz, f, b), 1),
                np.stack((e, f, 1 - xx - yy + zz, c), 1), np.stack((a, b, c, 1 + xx + yy + zz), 1),
            ),
            1,
        )  # fmt: skip
        best = np.stack((xx - yy - zz, yy - xx - zz, zz - xx - yy, xx + yy + zz), 1).argmax(1)
        return cls.one_long(ways[np.arange(len(m)), best])


class MaTurns(_Turns):
    """The three key curves of one turn that Maya plays as a quaternion: those that drive the
    X, Y and Z of one turn, each with the same ``rotationInterpolation`` of :attr:`WAYS`.

    Measured on Maya 2025, to 1e-4 of a degree: the keys' angles are read as XYZ, whatever the
    order of the node they turn, and what is between them is told as XYZ again, by the angles a
    ``decomposeMatrix`` picks (``MaMatrix.picked``). *Slerp* sweeps
    the shortest way by the share of time gone; *squad* is Shoemake's Bezier of quaternions
    (*Animating rotation with quaternion curves*, 1985), each key's handles by the keys on
    either side; *tangent dependent* is one of the two a span at a time, or a hold, by how Z's
    curve leaves its first key. No tangent shapes any of them.

    Example:
        >>> held = [MaCurve([0.0, 1.0], [0.0, to], [2, 2], [2, 2], [None] * 2, [None] * 2, False, (0, 0)) for to in (0.0, 0.0, 1.0)]
        >>> [round(angle, 6) + 0.0 for angle in MaTurns(held, MaTurns.SLERP).at(0.25)]
        [0.0, 0.0, 0.25]
    """

    TANGENT, SLERP, SQUAD = 3, 4, 5
    SAME = 1e-9  #: How far an input worked out may stand from a key's and be it.
    #: The values of ``rotationInterpolation`` that play a quaternion. Any other (none, or
    #: synchronized Euler) plays each angle by its own curve.
    WAYS = (TANGENT, SLERP, SQUAD)

    def __init__(self, curves: Sequence[MaCurve], way: int):
        self.curves, self.way = tuple(curves), int(way)
        self._last: Tuple[Optional[float], List[float]] = (None, [])
        self.told: Dict[float, List[KeyCurve]] = {}  #: What each angle plays by itself (:meth:`MaTurnCurve.key_curve`), by its rate.
        #: Each key's input. Maya keys the three together: where a file does not, each has
        #: what its own curve plays at the others' keys.
        self.xs: List[float] = []
        for x in sorted(x for curve in self.curves for x in curve.xs):
            if not self.xs or x - self.xs[-1] > self.SAME * max(1.0, abs(x)):
                self.xs.append(x)
        self.angles = [[curve.at(x) for curve in self.curves] for x in self.xs]
        #: How each span is played, by its first key: :attr:`SLERP`, :attr:`SQUAD`, or 0, a hold.
        self.spans = [self._span(x) for x in self.xs]
        self._keyed: Any = None  # the quaternion of each key
        self._reach: Any = None

    def _span(self, x: float) -> int:
        if self.way != self.TANGENT:
            return self.way
        last = self.curves[-1]
        if not last.xs:
            return self.SQUAD
        at = bisect.bisect_right(last.xs, x + self.SAME * max(1.0, abs(x))) - 1
        return {MaCurve.LINEAR: self.SLERP, MaCurve.STEP: 0}.get(last.kinds_out[max(at, 0)], self.SQUAD)

    @classmethod
    def of(cls, times: Sequence[float], angles: Any, kinds: Sequence[str]) -> "MaTurns":
        """Those of *angles* (radians, a row a key) at *times* whose spans are of *kinds*
        (``CurveKey.interpolation``: linear is slerp, bezier squad)."""
        words = {"linear": MaCurve.LINEAR, "step": MaCurve.STEP}
        out = [words.get(kind, MaCurve.FIXED) for kind in kinds]
        none = [None] * len(times)
        moving = set(kinds[:-1]) or {"bezier"}
        way = cls.SLERP if moving == {"linear"} else cls.SQUAD if moving == {"bezier"} else cls.TANGENT
        return cls([MaCurve(list(times), [float(row[axis]) for row in angles], out, out, none, none, False, (0, 0)) for axis in range(3)], way)

    def at(self, x: float) -> List[float]:
        """The three angles at input *x*, as Maya tells them: X, Y, Z."""
        if self._last[0] != x:
            made = self.turns([x])[0]
            self._last = x, MaMatrix.picked(MaMatrix.from_quaternion(made.tolist()))
        return self._last[1]

    def told_at(self, xs: Any) -> Any:
        """:meth:`at` for many inputs at once, a row each."""
        return MaMatrix.picked_each(self.rows(self.turns(xs)))

    def turns(self, at: Any) -> Any:
        """The turn at each of the inputs *at*."""
        import numpy as np

        at, xs = np.array(at, "f8"), np.array(self.xs)
        if self._keyed is None:  # each as Maya makes it: two a half turn apart go by its last digit
            self._keyed = np.array([MaMatrix.spun(row) for row in self.angles], "f8").reshape(-1, 4)
        q = self._keyed
        if len(xs) < 2:
            return np.repeat(q[:1] if len(q) else np.array([(0.0, 0.0, 0.0, 1.0)]), len(at), axis=0)
        at, whole = self._folded(at, xs)
        i = np.clip(np.searchsorted(xs, at + self.SAME * np.maximum(1.0, np.abs(at)), side="right") - 1, 0, len(xs) - 2)
        t = np.clip((at - xs[i]) / (xs[i + 1] - xs[i]), 0.0, 1.0)
        a, b, kinds = q[i], q[i + 1], np.array(self.spans)[i]
        out = np.where((t >= 1.0)[:, None], b, a)
        some = (kinds == self.SLERP) & (t < 1.0)
        shorter = np.where((a * b).sum(-1) < 0.0, -1.0, 1.0)[:, None]
        out[some] = self.swept(a[some], (b * shorter)[some], t[some])
        some = (kinds == self.SQUAD) & (t < 1.0)
        if some.any():
            into, away = self._handles(q)
            points = [a[some], away[i[some]], into[i[some] + 1], b[some]]
            while len(points) > 1:
                points = [self.swept(p, r, t[some]) for p, r in zip(points, points[1:])]
            out[some] = points[0]
        if whole.any():  # cycled with offset: the turn the whole of it makes, once for each time round
            step = self.product(q[-1], self.back(q[0]))
            for way, more in ((step, whole), (self.back(step), -whole)):
                for left in range(int(more.max(initial=0))):
                    on = more > left
                    out[on] = self.product(np.broadcast_to(way, (int(on.sum()), 4)), out[on])
        return self.one_long(out)

    def _handles(self, q: Any) -> Tuple[Any, Any]:
        """``(into each key, out of it)``: the two points between the keys that shape a squad."""
        import numpy as np

        if self._reach is None:
            before, after = np.concatenate((q[:1], q[:-1])), np.concatenate((q[1:], q[-1:]))
            middle = 2.0 * (before * q).sum(-1)[:, None] * q - before + after
            size = np.linalg.norm(middle, axis=-1, keepdims=True)
            middle = np.where(size > 1e-9, middle / np.where(size > 1e-9, size, 1.0), q)
            third = np.full(len(q), 1.0 / 3.0)
            self._reach = self.swept(q, middle, -third), self.swept(q, middle, third)
        return self._reach

    def _folded(self, at: Any, xs: Any) -> Tuple[Any, Any]:
        """``(each input as one within the keys, how many times round one cycled with offset is)``."""
        import numpy as np

        whole, span = np.zeros(len(at), int), xs[-1] - xs[0]
        for past, mode in ((at < xs[0], self.curves[0].infinity[0]), (at > xs[-1], self.curves[0].infinity[1])):
            mode = int(mode)
            if mode in (3, 4, 5):
                round_ = np.floor((at - xs[0]) / span).astype(int)
                folded = at - round_ * span
                if mode == 5:
                    folded = np.where(round_ % 2 != 0, xs[0] + xs[-1] - folded, folded)
                at = np.where(past, folded, at)
                whole = np.where(past & (mode == 4), round_, whole)
        return np.clip(at, xs[0], xs[-1]), whole


class MaTurnCurve(MaCurve):
    """One of the three curves of a :class:`MaTurns`: its angle, as the three play it."""

    def __init__(self, own: MaCurve, turns: MaTurns, axis: int):
        super().__init__(own.xs, own.ys, own.kinds_in, own.kinds_out, own.stated_in, own.stated_out, own.weighted, own.infinity, own.clocked, own.every)
        self.turns, self.axis = turns, axis

    def at(self, x: float) -> float:
        return self.turns.at(x)[self.axis]

    def key_curve(self, rate: float, infinity: Mapping[int, str]) -> KeyCurve:
        """The angle, in degrees on frames, *rate* of them for one of its inputs, as a curve by
        itself: at its keys and as few more as that takes. *infinity*: what ``KeyCurve`` calls
        each of Maya's modes; one that goes straight on holds."""
        turns = self.turns
        if turns.told.get(rate) is None:
            words = {MaTurns.SLERP: "linear", MaTurns.SQUAD: "bezier"}
            keys = [(x * rate, words.get(kind, "step")) for x, kind in zip(turns.xs, turns.spans)]
            ends = [infinity.get(int(mode), "constant") for mode in turns.curves[0].infinity]
            ends = ["constant" if end == "linear" else end for end in ends]
            fit = TurnFit(lambda at: turns.turns([time / rate for time in at]), keys)
            turns.told[rate] = [curve.with_infinity(*ends) for curve in fit.angles()]
        return turns.told[rate][self.axis]

    def at_each(self, xs: Any) -> Any:
        """:meth:`at` for many inputs at once."""
        return self.turns.told_at(xs)[:, self.axis]

    def moves(self, rate: float) -> Tuple[Any, bool]:
        """As :meth:`MaCurve.moves`: an angle that ends a span where it began it may move within."""
        found, quats = set(), self.turns.of_angles(self.turns.angles)
        for i, kind in enumerate(self.turns.spans[:-1]):
            first, last = self.turns.xs[i] * rate, self.turns.xs[i + 1] * rate
            if kind == MaTurns.SQUAD and len(quats) > 2 or MaTurns.apart(quats[i], quats[i + 1]) > 1e-9:
                found.update((math.ceil(last - 1e-6) - 1,) if not kind else range(math.floor(first + 1e-6), math.ceil(last - 1e-6)))
        return found, len(self.xs) > 1 and any(int(mode) for mode in self.infinity)


class TurnFit(_Turns):
    """The curves that play one turn, in the shape an app keys it by: Blender's quaternion
    (:meth:`quaternion`) or axis and angle (:meth:`axis_angle`), or three angles in Maya's
    order (:meth:`angles`), with Maya's own quaternion curves where they play it (:meth:`own`).

    Example:
        >>> import numpy as np
        >>> spin = lambda at: np.stack([[0.0, 0.0, math.sin(t / 40.0), math.cos(t / 40.0)] for t in at])
        >>> x, y, z = TurnFit(spin, [(0.0, "bezier"), (10.0, "bezier")]).angles()
        >>> [round(key.value, 3) for key in z.keys], z.keys[0].generated
        ([0.0, 28.648], False)
    """

    #: How far a fit may play from the turn it stands for, in degrees: a tenth of what a curve
    #: editor shows of one, and what a key a frame, read in single precision, is near by.
    NEAR = 0.01
    #: How near two turns are told apart from one: what single precision leaves of a pose.
    SAME = 0.01
    #: How many times a span may be cut to be met.
    ROUNDS = 8
    #: How far ahead of a key that jumps the turn is held as it was, in frames.
    JUMP = 0.01

    def __init__(self, turns: Turning, keys: Sequence[Tuple[float, str]], near: float = NEAR, order: int = 0):
        """
        Parameters:
            turns: The turn at any frame.
            keys: ``(frame, the kind of the span after it)`` of each key a person set
                (``CurveKey.interpolation``), in order.
            near: How far a fit may play from it, in degrees.
            order: The order :meth:`angles` are told in (``MaMatrix.ORDERS``).
        """
        self._turns, self.near, self.order = turns, float(near), int(order)
        self._near: Any = None  # :meth:`angles`'s
        self.keys = [(float(time), "step" if kind == "step" else "linear" if kind == "linear" else "bezier") for time, kind in keys]

    # ------------------------------------------------------------------ reading
    @classmethod
    def reads(cls, curves: Sequence[KeyCurve], axis_angle: bool = False) -> Turning:
        """The turn the four *curves* play as Blender does: a quaternion's W, X, Y and Z, each
        by itself and the four put to length one, or an angle (radians) and its axis."""
        import numpy as np

        def turns(at: Any) -> Any:
            w, *axis = (curve.values_at(at) for curve in curves)
            axis = np.stack(axis, -1)
            if not axis_angle:
                return cls.one_long(np.concatenate((axis, w[:, None]), -1))
            size = np.linalg.norm(axis, axis=-1, keepdims=True)
            axis = np.where(size > 1e-12, axis / np.where(size > 1e-12, size, 1.0), (0.0, 1.0, 0.0))
            return np.concatenate((axis * np.sin(w / 2.0)[:, None], np.cos(w / 2.0)[:, None]), -1)

        return turns

    @staticmethod
    def keys_of(curves: Sequence[KeyCurve]) -> List[Tuple[float, str]]:
        """The keys a person set on any of *curves*, which play one turn together: a span holds
        where all of them do, and is straight where all are straight or hold. One a tool made
        (``CurveKey.generated``) is none, unless a tool made them all."""
        alone = all(key.generated for curve in curves for key in curve.keys)
        times: List[float] = []
        held = [(curve.times(), curve.keys) for curve in curves if len(curve.keys) > 1]
        for time in sorted(key.time for curve in curves for key in curve.keys if alone or not key.generated):
            if not times or time - times[-1] > 1e-3:
                times.append(time)
        out = []
        for time in times:
            kinds = set()
            for at_times, keys in held:
                at = bisect.bisect_right(at_times, time + 1e-3) - 1
                if 0 <= at < len(keys) - 1 or at >= 0 and time - at_times[at] <= 1e-3:  # past its last it plays nothing
                    kinds.add(keys[at].interpolation)
            out.append((time, "bezier" if kinds - {"step", "linear"} else "linear" if "linear" in kinds else "step" if kinds else "bezier"))
        return out

    @classmethod
    def between(cls, was: Any, now: Any) -> Optional[Tuple[Any, Any]]:
        """``(before, after)``, the two turns that take each of *was* to that of *now*, a row
        each: ``now = before * was * after``, as a turn is where what holds it, or what it
        carries, stands turned; ``None`` where no two do. Measured, never assumed."""
        import numpy as np

        was, now = cls.one_side(cls.one_long(was)), cls.one_side(cls.one_long(now))
        # Seen from the first, each is about an axis that only the turn before it moved.
        axes = [cls.one_side(np.concatenate(([(0.0, 0.0, 0.0, 1.0)], cls.product(q, cls.back(q[:1])))))[1:, :3] for q in (was, now)]
        u, _s, v = np.linalg.svd(axes[1].T @ axes[0])
        turn = u @ np.diag((1.0, 1.0, np.sign(np.linalg.det(u @ v)))) @ v
        before = cls.of_matrices(turn[None])
        after = cls.one_long(cls.one_side(cls.product(cls.back(cls.product(before, was)), now)).mean(0)[None])
        if cls.apart(cls.product(cls.product(before, was), after), now).max() > cls.SAME:
            return None
        return before, after

    def past(self, pair: Tuple[Any, Any]) -> "TurnFit":
        """This fit of the turn as *pair* takes it (:meth:`between`)."""
        turns, (before, after) = self._turns, pair
        return type(self)(lambda at: self.product(self.product(before, turns(at)), after), self.keys, self.near, self.order)

    # ------------------------------------------------------------------ the spans
    def _spans(self, knots: Sequence[Tuple[float, str, bool]]) -> Tuple[Any, Any]:
        """``(times, turns)``, each a row a span: the turn at each of its shares :attr:`_shares`."""
        import numpy as np

        first = np.array([knot[0] for knot in knots[:-1]])
        last = np.array([knot[0] for knot in knots[1:]])
        times = first[:, None] + (last - first)[:, None] * self._shares()
        times[:, -1] = last
        turns = self.one_long(self._turns(times.ravel())).reshape(*times.shape, 4)
        for i, knot in enumerate(knots[:-1]):
            if knot[1] == "step":
                turns[i, :-1] = turns[i, :1]
        return times, self.one_side(turns.reshape(-1, 4)).reshape(turns.shape)

    @staticmethod
    def _shares() -> Any:
        """Where in a span its turn is read: its ends, two beside each its slope there is of, and between."""
        import numpy as np

        return np.concatenate(([0.0, 1e-3, 2e-3], np.arange(1, 32) / 32.0, [1.0 - 2e-3, 1.0 - 1e-3, 1.0]))

    def _met(self, solve: Callable[[Any, Any, List[str], List[bool]], Tuple[List[KeyCurve], Any]]) -> List[KeyCurve]:
        """What *solve* makes of the spans between the keys, each span it cannot meet cut in two
        until it does or is a frame long. ``solve(times, turns, kinds, own)`` gives its curves
        and how far off each span is; *own*, by key, whether a person set it."""
        import numpy as np

        knots = [(time, kind, True) for time, kind in self.keys]
        if all(kind == "linear" and b[0] - a[0] <= 1.0 + 1e-3 for (*a, kind, _own), b in zip(knots, knots[1:])):  # keyed on every frame: nothing between
            return solve(np.empty((0, 0)), np.empty((0, 0, 4)), [], [True] * len(knots))[0]
        knots = self._held(knots)
        for turn in range(self.ROUNDS + 1):
            times, turns = self._spans(knots)
            made, off = solve(times, turns, [knot[1] for knot in knots], [knot[2] for knot in knots])
            cut = [i for i in range(len(off)) if off[i] > self.near and knots[i + 1][0] - knots[i][0] > 1.0 + 1e-3]
            if not cut or turn == self.ROUNDS:
                return made
            for i in reversed(cut):
                (a, kind, _own), b = knots[i], knots[i + 1][0]
                middle = float(round((a + b) / 2.0))
                knots.insert(i + 1, (middle if a + 1e-3 < middle < b - 1e-3 else (a + b) / 2.0, kind, False))
        return made

    def _held(self, knots: List[Tuple[float, str, bool]]) -> List[Tuple[float, str, bool]]:
        """*knots*, and one just before each whose turn it does not move to but jumps to (one
        of its numbers held, and another did not)."""
        import numpy as np

        at = np.array([knot[0] for knot in knots])
        reach = np.minimum(1e-3, np.diff(at) / 8.0)
        far, close, there = self.one_long(self._turns(np.concatenate((at[1:] - 2.0 * reach, at[1:] - reach, at[1:])))).reshape(3, -1, 4)
        jumps = self.apart(close, there) > self.near + 5.0 * self.apart(far, close)
        out = knots[:1]
        for knot, after, jump in zip(knots, knots[1:], jumps):
            if jump and knot[1] != "step":
                out.append((after[0] - min(self.JUMP, (after[0] - knot[0]) / 2.0), "step", False))
            out.append(after)
        return out

    @staticmethod
    def _beside(into: Any, out: Any, kinds: Sequence[str]) -> Tuple[Any, Any]:
        """The slopes *into* and *out* of each key, that on the side of a hold the other side's."""
        into, out = into.copy(), out.copy()
        for i, kind in enumerate(kinds[:-1]):
            if kind == "step":
                into[i + 1] = out[i + 1] if i + 2 < len(kinds) and kinds[i + 1] != "step" else 0.0
                out[i] = into[i] if i and kinds[i - 1] != "step" else 0.0
        return into, out

    @staticmethod
    def _curve(times: Sequence[float], values: Any, into: Any, out: Any, kinds: Sequence[str], own: Sequence[bool], reach: Any = None) -> KeyCurve:
        """A curve of *values* at *times* with the slopes *into* and *out* of each, each handle
        a third of its span long, or the part *reach* (a pair a span) has it."""
        keys, last = [], len(times) - 1
        for i, time in enumerate(times):
            before, after = (abs(times[at] - time) if 0 <= at <= last else 3.0 for at in (i - 1, i + 1))
            back = before * (reach[i - 1][1] if reach is not None and i else 1.0 / 3.0)
            ahead = after * (reach[i][0] if reach is not None and i < last else 1.0 / 3.0)
            ins, outs = (float(into[i]), float(out[i])) if 0 < i < last else (float(out[i] if not i else into[i]),) * 2
            broken = abs(ins - outs) > 1e-6 * max(1.0, abs(ins), abs(outs))
            keys.append(CurveKey(float(time), float(values[i]), (-back, -back * ins), (ahead, ahead * outs), kinds[i], broken=broken, generated=not own[i]))
        return KeyCurve(keys, weighted=reach is not None)

    # ------------------------------------------------------------------ angles
    def angles(self, near: Any = None) -> List[KeyCurve]:
        """Three curves, X, Y and Z in degrees, each key's slope the turn's own there. A curve's
        handles have lengths of their own only where a third of its span does not do. *near*:
        the angles (degrees) the turn is told by at first, of those that make it."""
        self._near = near
        return self._met(self._angles)

    def _spelled(self, turns: Any) -> Any:
        """The angles of *turns*, a play of them, in degrees, a row each, from :meth:`angles`'s
        *near* on: of a turn's two spellings, whole turns aside, the one it starts nearest."""
        import numpy as np

        out = np.degrees(MaMatrix.euler_each(self.rows(turns), self.order))
        if self._near is None:
            return out
        middle, near = "xyz".index(MaMatrix.ORDERS[self.order][1]), np.asarray(self._near, "f8")
        twin = np.where(np.arange(3) == middle, 180.0 - out, out + 180.0)
        both = [told + np.round((near - told[0]) / 360.0) * 360.0 for told in (out, twin)]
        return min(both, key=lambda told: float(np.abs(told[0] - near).sum()))

    def _told(self, times: Any, turns: Any) -> Any:
        """The angles of *turns*, a play of them, in degrees: spans x shares x 3."""
        return self._spelled(turns.reshape(-1, 4)).reshape(*times.shape, 3)

    def _angles(self, times: Any, turns: Any, kinds: List[str], own: List[bool]) -> Tuple[List[KeyCurve], Any]:
        import numpy as np

        if not len(times):
            at = np.array([time for time, _kind in self.keys])
            rows = self._spelled(self.one_long(self._turns(at)))
            return [self._curve(at, rows[:, axis], [0.0] * len(at), [0.0] * len(at), [kind for _time, kind in self.keys], own) for axis in range(3)], np.zeros(0)
        angles, shares, kinds = self._told(times, turns), self._shares(), list(kinds)
        span = (times[:, -1] - times[:, 0])[:, None]
        out = (-3.0 * angles[:, 0] + 4.0 * angles[:, 1] - angles[:, 2]) / (2e-3 * span)
        into = (3.0 * angles[:, -1] - 4.0 * angles[:, -2] + angles[:, -3]) / (2e-3 * span)
        first, last = angles[:, 0], angles[:, -1]
        chord = (last - first) / span
        straight = first[:, None] + (last - first)[:, None] * shares[:, None]
        # A key's two slopes are one where the turn runs on through it.
        level = np.abs(out[1:] - into[:-1]) <= 1e-3 * np.maximum(1.0, np.abs(out[1:]))
        for i, axis in zip(*np.nonzero(level)):
            if kinds[i] != "step" and kinds[i + 1] != "step":
                out[i + 1, axis] = into[i, axis] = (out[i + 1, axis] + into[i, axis]) / 2.0

        def off(made: Any) -> Any:
            return self.apart(self.of_angles(np.radians(made).reshape(-1, 3), self.order), turns.reshape(-1, 4)).reshape(times.shape).max(-1)

        plain = np.full((len(times), 3, 2), 1.0 / 3.0)
        by = off(self._drawn(shares, first, last, out * span, into * span, plain))
        for i, far in enumerate(off(straight)):
            if kinds[i] == "step":
                by[i] = 0.0
            elif kinds[i] == "linear":
                if far <= self.near:
                    by[i], out[i], into[i] = 0.0, chord[i], chord[i]
                else:
                    kinds[i] = "bezier"
        bent, reach = np.flatnonzero(by > self.near), None
        if len(bent):
            reach = plain.copy()
            reach[bent] = self._reaches(shares, angles[bent], first[bent], last[bent], out[bent] * span[bent], into[bent] * span[bent])
            by[bent] = off(self._drawn(shares, first, last, out * span, into * span, reach))[bent]
        at, values = np.append(times[:, 0], times[-1, -1]), np.concatenate((first, last[-1:]))
        ins, outs = np.concatenate((out[:1], into)), np.concatenate((out, into[-1:]))
        curves = []
        for axis in range(3):
            own_reach = reach[:, axis] if reach is not None and np.abs(reach[:, axis] - 1.0 / 3.0).max() > 1e-9 else None
            curves.append(self._curve(at, values[:, axis], *self._beside(ins[:, axis], outs[:, axis], kinds), kinds, own, own_reach))
        return curves, by

    @staticmethod
    def _along(shares: Any, reach: Any, s: Any = None, steps: int = 40) -> Any:
        """How far along a cubic whose handles reach the parts *reach* (... x 2) of its span
        stands at each of *shares*; from *s*, a guess at it, in that many *steps*."""
        import numpy as np

        a, b = reach[..., 0, None], 1.0 - reach[..., 1, None]
        if s is None:
            s = np.broadcast_to(shares, (*a.shape[:-1], len(shares)))
        low, high = np.zeros(s.shape), np.ones(s.shape)
        for _ in range(steps):
            r = 1.0 - s
            off = 3.0 * r * r * s * a + 3.0 * r * s * s * b + s * s * s - shares
            low, high = np.where(off < 0.0, s, low), np.where(off < 0.0, high, s)
            slope = 3.0 * r * r * a + 6.0 * r * s * (b - a) + 3.0 * s * s * (1.0 - b)
            tried = s - off / np.maximum(slope, 1e-9)
            tried = np.where((tried >= low) & (tried <= high), tried, (low + high) / 2.0)
            if np.abs(tried - s).max(initial=0.0) < 1e-13:
                break
            s = tried
        return s

    @classmethod
    def _drawn(cls, shares: Any, first: Any, last: Any, out: Any, into: Any, reach: Any) -> Any:
        """The cubic of each span and axis at *shares*: spans x shares x axes. A slope is of the
        whole span."""
        import numpy as np

        s = cls._along(shares, reach)
        y0, y3 = first[..., None], last[..., None]
        y1, y2 = y0 + (out * reach[..., 0])[..., None], y3 - (into * reach[..., 1])[..., None]
        return np.moveaxis((1 - s) ** 3 * y0 + 3 * (1 - s) ** 2 * s * y1 + 3 * (1 - s) * s * s * y2 + s**3 * y3, -1, -2)

    @classmethod
    def _reaches(cls, shares: Any, angles: Any, first: Any, last: Any, out: Any, into: Any) -> Any:
        """How long each handle of each span and axis is to run nearest *angles*, by its slope
        and its ends as they are: least squares, damped, a few steps from a third."""
        import numpy as np

        some = slice(2, None, 2)
        shares, angles = shares[some], np.moveaxis(angles[:, some], 1, -1)
        y0, y3, go, come = (v[..., None] for v in (first, last, out, into))

        def missed(reach: Any, s: Any, steps: int) -> Tuple[Any, Any, Any]:  # and how it changes with each handle
            s = cls._along(shares, reach, s, steps)
            a, b, r = reach[..., 0, None], reach[..., 1, None], 1.0 - s
            f, g = 3.0 * r * r * s, 3.0 * r * s * s
            y1, y2 = y0 + go * a, y3 - come * b
            rise = 3.0 * r * r * (y1 - y0) + 6.0 * r * s * (y2 - y1) + 3.0 * s * s * (y3 - y2)
            run = 3.0 * r * r * a + 6.0 * r * s * (1.0 - b - a) + 3.0 * s * s * b
            steep = rise / np.maximum(run, 1e-6)
            return r**3 * y0 + f * y1 + g * y2 + s**3 * y3 - angles, s, np.stack((f * (go - steep), g * (steep - come)), -1)

        reach = np.full((*first.shape, 2), 1.0 / 3.0)
        miss, s, slopes = missed(reach, None, 40)
        size, damp = (miss**2).sum(-1), np.full(first.shape, 1e-3)
        for _ in range(14):
            h = np.einsum("...ni,...nj->...ij", slopes, slopes)
            g = np.einsum("...ni,...n->...i", slopes, miss)
            p, q, r = h[..., 0, 0] * (1 + damp) + 1e-12, h[..., 1, 1] * (1 + damp) + 1e-12, h[..., 0, 1]
            det = np.maximum(p * q - r * r, 1e-24)
            tried = np.clip(reach - np.stack((q * g[..., 0] - r * g[..., 1], p * g[..., 1] - r * g[..., 0]), -1) / det[..., None], 0.02, 0.98)
            now = missed(tried, s, 12)
            by = (now[0] ** 2).sum(-1)
            better = by < size
            done = not (by < size * (1.0 - 1e-6)).any()
            reach = np.where(better[..., None], tried, reach)
            miss, s, slopes = (np.where(better[(...,) + (None,) * (new.ndim - better.ndim)], new, old) for new, old in zip(now, (miss, s, slopes)))
            size, damp = np.where(better, by, size), np.where(better, damp / 5.0, damp * 8.0)
            if done and damp.min() > 1.0:
                break
        return reach

    def own(self) -> Optional[Tuple[int, List[KeyCurve]]]:
        """``(rotationInterpolation, the three curves)`` where Maya's own quaternion curves play
        the turn on a person's keys alone; ``None`` where none of them does, or it is as good as
        still, which any curve plays."""
        import numpy as np

        if self.order or len(self.keys) < 2:
            return None
        knots = [(time, kind, True) for time, kind in self.keys]
        if len(self._held(knots)) > len(knots):
            return None
        times, turns = self._spans(knots)
        if self.apart(turns, turns[:, :1]).max() < 100.0 * self.near:
            return None
        angles = self._told(times, turns)
        rows = np.concatenate((angles[:, 0], angles[-1:, -1]))
        kinds = self._way(self.keys, rows, lambda made: self.apart(made.turns(times.ravel()).reshape(turns.shape), turns).max(-1), self.near)
        return None if kinds is None else self._keyed(self.keys, rows, kinds, self._angles(times, turns, kinds, [True] * len(knots))[0])

    @staticmethod
    def _way(keys: Sequence[Tuple[float, str]], rows: Any, off: Callable[[MaTurns], Any], near: float) -> Optional[List[str]]:
        """How each span of *keys*, at the angles *rows* (degrees), is to be played for Maya's
        quaternion curves to be within *near* (:meth:`MaTurns.of`), by its first key; ``None``
        where one is by neither. *off*: how far off each span of a :class:`MaTurns` is. What it
        is held to may itself be a fit, and that one read back."""
        import numpy as np

        at, rows = [time for time, _kind in keys], np.radians(rows)
        met = {way: off(MaTurns.of(at, rows, [way] * len(at))) <= 2.0 * near for way in ("linear", "bezier")}
        kinds: List[str] = []
        for i, (_time, kind) in enumerate(keys[:-1]):
            other = "bezier" if kind == "linear" else "linear"
            word = kind if kind == "step" or met[kind][i] else other if met[other][i] else ""
            if not word:
                return None
            kinds.append(word)
        for way in ("linear", "bezier"):  # one of them for all, where it does
            if "step" not in kinds and met[way].all():
                kinds = [way] * len(kinds)
                break
        return [*kinds, kinds[-1]]

    @staticmethod
    def _keyed(keys: Sequence[Tuple[float, str]], rows: Any, kinds: List[str], curves: List[KeyCurve]) -> Tuple[int, List[KeyCurve]]:
        """``(rotationInterpolation, curves)``, each span of *curves* of its kind."""
        for curve in curves:
            curve.weighted = False  # no tangent shapes it: the turn's own slopes, for who makes it plain angles
            for key, kind in zip(curve.keys, kinds):
                key.interpolation = kind
        return MaTurns.of([time for time, _kind in keys], rows, kinds).way, curves

    @classmethod
    def told(cls, curves: Sequence[KeyCurve], alone: bool = False, near: float = NEAR) -> Optional[Tuple[int, List[KeyCurve]]]:
        """:meth:`own` of three angles (X, Y and Z, in degrees), each a curve by itself, that
        take a tool's keys between a person's: where Maya's quaternion curves tell those angles
        on the person's own. ``None`` where they do not, or no tool made any. *alone*: one of
        the angles is read by itself, so a whole turn between the two counts."""
        import numpy as np

        keys = cls.keys_of(curves)
        ends = {(curve.pre_infinity, curve.post_infinity) for curve in curves}
        if len(keys) < 2 or not any(key.generated for curve in curves for key in curve.keys) or len(ends) > 1 or not {*next(iter(ends))} <= {"constant", "cycle", "oscillate"}:
            return None
        at, held = np.array([time for time, _kind in keys]), [curve.copy() for curve in curves]
        for curve in held:
            curve.keys = [key for key in curve.keys if not key.generated]
            if len(curve.keys) != len(at) or np.abs(np.subtract(curve.times(), at)).max() > 1e-3:
                return None
        times = at[:-1, None] + np.diff(at)[:, None] * cls._shares()[:-1]
        stated = np.stack([curve.values_at(times.ravel()) for curve in curves], -1)

        def off(made: MaTurns) -> Any:
            apart = np.degrees(made.told_at(times.ravel())) - stated
            apart = apart if alone else apart - np.round(apart / 360.0) * 360.0
            return np.abs(apart).max(-1).reshape(times.shape).max(-1)

        rows = np.stack([[key.value for key in curve.keys] for curve in held], -1)
        kinds = cls._way(keys, rows, off, near)
        return None if kinds is None else cls._keyed(keys, rows, kinds, held)

    # ------------------------------------------------------------------ a quaternion's numbers
    def quaternion(self) -> List[KeyCurve]:
        """Four curves, W, X, Y and Z, as Blender plays them: each by itself, the four then put
        to length one."""
        return self._met(self._quaternion)

    def _quaternion(self, times: Any, turns: Any, kinds: List[str], own: List[bool]) -> Tuple[List[KeyCurve], Any]:
        import numpy as np

        if not len(times):
            held = self.one_side(self.one_long(self._turns(np.array([time for time, _kind in self.keys]))))
            held = held * np.where(held[:1, 3:] < 0.0, -1.0, 1.0)
            return [self._still(held[:, at], own) for at in (3, 0, 1, 2)], np.zeros(0)
        turns = turns * (-1.0 if turns[0, 0, 3] < 0.0 else 1.0)
        values, into, out, kinds, by = self._headed(times, turns, kinds, lambda made: self.apart(self.one_long(made), turns).max(-1))
        at = np.append(times[:, 0], times[-1, -1])
        return [self._curve(at, values[:, n], *self._beside(into[:, n], out[:, n], kinds), kinds, own) for n in (3, 0, 1, 2)], by

    def _still(self, values: Any, own: List[bool]) -> KeyCurve:
        return self._curve([time for time, _kind in self.keys], values, [0.0] * len(values), [0.0] * len(values), [kind for _time, kind in self.keys], own)

    def _headed(self, times: Any, ways: Any, kinds: List[str], off: Callable[[Any], Any], counts: Any = 1.0) -> Tuple[Any, Any, Any, List[str], Any]:
        """``(values, slopes into and out of each key, kinds, how far off each span is)`` of
        cubics that point as *ways* (spans x shares x n, one long) do, whose length is their
        own: least squares on where they point, the slopes of a key one where that does.
        *off* measures what is played; *counts*: how much where each points does."""
        import numpy as np

        u, kinds = self._shares(), list(kinds)
        span = times[:, -1] - times[:, 0]
        first, last = ways[:, 0], ways[:, -1]
        chord = (last - first) / span[:, None]
        rise, go, come = u * u * (3 - 2 * u), u * (1 - u) ** 2, -u * u * (1 - u)
        base = first[:, None] + (last - first)[:, None] * rise[:, None]
        straight = first[:, None] + (last - first)[:, None] * u[:, None]
        by, whole = off(straight), off(np.broadcast_to(first[:, None], ways.shape))
        for i in range(len(kinds) - 1):
            if kinds[i] == "step":
                by[i] = 0.0
            else:  # one as good as still is as its curves have it
                kinds[i] = "linear" if by[i] <= self.near and (kinds[i] == "linear" or whole[i] > 5.0 * self.near) else "bezier"
        bent = [i for i in range(len(span)) if kinds[i] == "bezier"]
        into, out = np.concatenate((chord[:1], chord)), np.concatenate((chord, chord[-1:]))
        if bent:
            n, some = ways.shape[-1], np.array(bent)
            aside = np.eye(n) - ways[some][..., None] * ways[some][..., None, :]  # what of a move turns it
            size = np.broadcast_to(np.maximum(counts, 1e-3), ways.shape[:-1])[some] / np.maximum(np.linalg.norm(base[some], axis=-1), 0.2)
            m = np.concatenate((aside * (size * go)[..., None, None], aside * (size * come)[..., None, None]), -1) * span[some][:, None, None, None]
            r = -(aside @ base[some][..., None])[..., 0] * size[..., None]
            h = np.einsum("skia,skib->sab", m, m)
            g = np.einsum("skia,ski->sa", m, r)
            hold = 1e-10 * len(u) * span[some] ** 2  # a length nothing says: a straight one's
            h += hold[:, None, None] * np.eye(2 * n)
            g += hold[:, None] * np.concatenate((chord[some], chord[some]), -1)
            one = self._joined(h, g, bent, len(span) + 1, n)
            into[some + 1], out[some] = one[some + 1], one[some]

            def played() -> Any:
                return base + (go[:, None] * out[:-1][:, None] + come[:, None] * into[1:][:, None]) * span[:, None, None]

            by[some] = off(played())[some]
            apart = [k for k, i in enumerate(bent) if by[i] > self.near]
            if apart:  # a key whose curves break there
                each = np.linalg.solve(h[apart], g[apart][..., None])[..., 0]
                where = some[apart]
                was = out[where].copy(), into[where + 1].copy(), by[where].copy()
                out[where], into[where + 1] = each[:, :n], each[:, n:]
                now = off(played())[where]
                worse = now >= was[2]
                out[where[worse]], into[where[worse] + 1] = was[0][worse], was[1][worse]
                by[where] = np.minimum(now, was[2])
        return np.concatenate((first, last[-1:])), into, out, kinds, by

    @staticmethod
    def _joined(h: Any, g: Any, spans: Sequence[int], keys: int, n: int) -> Any:
        """The slope of each of *keys* that serves the *spans* on both its sides, their normal
        equations *h* and *g* a row a span: a chain of blocks, solved along it."""
        import numpy as np

        own, beside, to = np.zeros((keys, n, n)), np.zeros((keys, n, n)), np.zeros((keys, n))
        for k, i in enumerate(spans):
            own[i] += h[k, :n, :n]
            own[i + 1] += h[k, n:, n:]
            beside[i] = h[k, :n, n:]
            to[i] += g[k, :n]
            to[i + 1] += g[k, n:]
        held = {i for i in spans} | {i + 1 for i in spans}
        for i in range(keys):
            if i not in held:
                own[i] = np.eye(n)
        for i in range(1, keys):
            share = np.linalg.solve(own[i - 1], beside[i - 1]).T
            own[i] -= share @ beside[i - 1]
            to[i] -= share @ to[i - 1]
        out = np.zeros((keys, n))
        for i in reversed(range(keys)):
            out[i] = np.linalg.solve(own[i], to[i] - (beside[i] @ out[i + 1] if i + 1 < keys else 0.0))
        return out

    # ------------------------------------------------------------------ an axis and an angle
    def axis_angle(self) -> List[KeyCurve]:
        """Four curves, the angle in radians and its axis's X, Y and Z, as Blender plays them."""
        return self._met(self._axis_angle)

    @staticmethod
    def _split(turns: Any) -> Tuple[Any, Any]:
        """``(angles, axes)`` of *turns*, a play of them on one side: the axis goes on past no
        turn as it was, the angle then to the other side of none."""
        import numpy as np

        turns = turns * (-1.0 if turns[0, 3] < 0.0 else 1.0)
        size = np.linalg.norm(turns[:, :3], axis=-1)
        # Of a turn as small as a fit may be off by, the axis says nothing.
        clear = np.flatnonzero(size > max(1e-6, min(2e-3, 0.1 * size.max(initial=0.0))))
        if not len(clear):
            return np.zeros(len(turns)), np.tile((0.0, 0.0, 1.0), (len(turns), 1))
        axes = turns[clear, :3] / size[clear, None]
        side = np.concatenate(([1.0], np.cumprod(np.where((axes[1:] * axes[:-1]).sum(-1) < 0.0, -1.0, 1.0))))
        axes *= side[:, None]
        rows = np.arange(len(turns))
        full = np.stack([np.interp(rows, clear, axes[:, i]) for i in range(3)], -1)
        full /= np.maximum(np.linalg.norm(full, axis=-1, keepdims=True), 1e-9)
        return np.unwrap(2.0 * np.arctan2((turns[:, :3] * full).sum(-1), turns[:, 3]), period=4.0 * math.pi), full

    def _axis_angle(self, times: Any, turns: Any, kinds: List[str], own: List[bool]) -> Tuple[List[KeyCurve], Any]:
        import numpy as np

        if not len(times):
            angles, axes = self._split(self.one_side(self.one_long(self._turns(np.array([time for time, _kind in self.keys])))))
            return [self._still(row, own) for row in (angles, *axes.T)], np.zeros(0)
        angles, axes = self._split(turns.reshape(-1, 4))
        angles, axes = angles.reshape(times.shape), axes.reshape(*times.shape, 3)
        u, span = self._shares(), times[:, -1] - times[:, 0]
        out = (-3.0 * angles[:, 0] + 4.0 * angles[:, 1] - angles[:, 2]) / (2e-3 * span)
        into = (3.0 * angles[:, -1] - 4.0 * angles[:, -2] + angles[:, -3]) / (2e-3 * span)
        level = np.abs(out[1:] - into[:-1]) <= 1e-3 * np.maximum(1e-2, np.abs(out[1:]))
        out[1:][level] = into[:-1][level] = ((out[1:] + into[:-1]) / 2.0)[level]
        rise = angles[:, -1] - angles[:, 0]
        cubic = angles[:, :1] + rise[:, None] * u * u * (3 - 2 * u) + span[:, None] * (out[:, None] * u * (1 - u) ** 2 - into[:, None] * u * u * (1 - u))
        line = angles[:, :1] + rise[:, None] * u
        words = list(kinds)

        def off(made: Any) -> Any:
            made = made / np.maximum(np.linalg.norm(made, axis=-1, keepdims=True), 1e-9)
            rows = np.stack([line[i] if words[i] == "linear" else cubic[i] if words[i] != "step" else angles[i] for i in range(len(span))])
            return self.apart(np.concatenate((made * np.sin(rows / 2.0)[..., None], np.cos(rows / 2.0)[..., None]), -1), turns).max(-1)

        for i, straight in enumerate(np.degrees(np.abs(line - angles)).max(-1)):
            if words[i] == "linear" and straight > self.near:
                words[i] = "bezier"
        values, before, after, _kinds, by = self._headed(times, axes, words, off, np.abs(np.sin(angles / 2.0)))
        at, last = np.append(times[:, 0], times[-1, -1]), angles[-1, -1]
        shared = [kind if kind == "step" else word for kind, word in zip(_kinds, words)]
        ins, outs = np.concatenate((out[:1], into)), np.concatenate((out, into[-1:]))
        curves = [self._curve(at, np.append(angles[:, 0], last), *self._beside(ins, outs, words), words, own)]
        return [*curves, *(self._curve(at, values[:, n], *self._beside(before[:, n], after[:, n], shared), shared, own) for n in range(3))], by


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

# !/usr/bin/python
# coding=utf-8
"""Keyed 1-D animation curves: cubic Bezier spans, step holds and infinity.

A host-free reading of one animation curve -- a Maya animCurve, a Blender
FCurve -- that a curve editor draws and edits without asking the host on
every mouse move.  Each key carries its tangent HANDLES as vectors in curve
units (frames along, value up), so the two hosts meet in one shape:

* Blender's ``handle_left`` / ``handle_right`` are the vectors minus ``co``.
* Maya's angle and weight are ``weight * (cos a, sin a)`` on a weighted curve;
  on an unweighted one only the SLOPE ``tan a`` (value per frame) is stored,
  and the control point sits a third of the span out (measured against
  ``keyframe -q -eval`` at film/ntsc, cm/m, translate/rotate/scale: exact).

``segments()`` emits the span dicts the uitk sequencer's
``CurveUtils.build_curve_path`` draws, so a track row's mini curve and a
graph editor's full curve are one reading.  ``MathUtils.evaluate_hermite`` is
the vectorized cousin for dense sample runs (key reduction); this class
evaluates one curve at a time, with the host's infinity modes. numpy is needed only
where a curve is read at many times at once (:meth:`KeyCurve.values_at` and the fits).
"""

from __future__ import annotations

import bisect
import copy
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from pythontk.core_utils.schema_spec import SchemaSpec

if TYPE_CHECKING:
    import numpy as np

    from pythontk.math_utils.key_curve_changes import KeyChange
    from pythontk.math_utils.key_curve_gap import CurveGap

_field = SchemaSpec.spec_field

Vec = Tuple[float, float]

#: Shape of the span that STARTS at a key.
INTERPOLATIONS = ("bezier", "linear", "step", "stepnext")
#: What the curve does before its first key / after its last one.
INFINITY_MODES = ("constant", "linear", "cycle", "cycle_offset", "oscillate")

#: Two keys closer than this (frames) are one time.
TIME_EPS = 1e-3
#: Four steps of a 32-bit number, as a share of it: what may part two values an application keeps in one.
ROUNDING = 4 * 2.0**-23


@dataclass
class CurveKey:
    """One key of a :class:`KeyCurve`.

    Parameters:
        time: Frame.
        value: Value in the host's display units.
        in_handle: Vector from the key to its IN control point (``dx <= 0``).
        out_handle: Vector from the key to its OUT control point (``dx >= 0``).
        interpolation: Shape of the span after this key (:data:`INTERPOLATIONS`).
        in_type / out_type: The host's own tangent-type names (``"auto"``,
            ``"AUTO_CLAMPED"``...), carried for display and type edits.
        broken: The two handles move independently.
        breakdown: A breakdown key (Maya) -- drawn distinctly.
        generated: A key a tool had to add for the curve to play what it plays (Blender's
            ``GENERATED``), not one a person set.
        hidden: Part of the curve, but not a key the user works with (the shot
            system's claimed samples): drawn without a dot.
        samples: ``[(t, v), ...]`` strictly inside the span after this key,
            for an eased span neither a line nor one cubic draws (Blender's
            SINE / BACK / BOUNCE...).

    Raises:
        ValueError: An interpolation outside :data:`INTERPOLATIONS`.
    """

    time: float
    value: float
    in_handle: Vec = (-1.0, 0.0)
    out_handle: Vec = (1.0, 0.0)
    interpolation: str = "bezier"
    in_type: str = ""
    out_type: str = ""
    broken: bool = False
    breakdown: bool = False
    generated: bool = False
    hidden: bool = False
    samples: Optional[List[Vec]] = None

    def __post_init__(self):
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(
                f"interpolation must be one of {INTERPOLATIONS}, "
                f"got {self.interpolation!r}"
            )


@dataclass
class KeyCurveData(SchemaSpec):
    """A :class:`KeyCurve` as plain data, column by column, each key's value at
    its place in each: what :meth:`KeyCurve.to_dict` writes. The host's
    tangent-type names and hidden keys are a display's, not the curve's, and are
    left out."""

    TYPED = True

    times: List[float] = _field(help="Each key's frame, in order.", required=True)
    values: List[float] = _field(help="Each key's value, in the source's units.", required=True)
    in_: List[Vec] = _field(
        help="Each key's handle into it: the vector from the key, frames along and value up.", key="in", required=True
    )
    out: List[Vec] = _field(help="Each key's handle out of it, likewise.", required=True)
    interpolation: List[str] = _field(
        help="Each key's span after it: " + ", ".join(INTERPOLATIONS) + ". Absent: every span is bezier."
    )
    broken: List[int] = _field(help="The keys, by place, whose two handles move apart.")
    breakdown: List[int] = _field(help="The breakdown keys, by place.")
    generated: List[int] = _field(help="The keys, by place, a tool added for the curve to play as it does.")
    samples: Dict[str, List[Vec]] = _field(
        help="``[time, value]`` inside the span after a key, by the key's place, for one no cubic draws."
    )
    weighted: bool = _field(help="Whether a handle's length counts. Absent: its slope alone does.")
    pre: str = _field(help="What the curve does before its first key. Absent: constant.", choices=INFINITY_MODES)
    post: str = _field(help="What it does after its last one. Absent: constant.", choices=INFINITY_MODES)
    ends_by_tangent: bool = _field(help="Whether a linear end follows its key's outer handle whatever the key's kind. Absent: its kind decides.")


@dataclass
class KeyCurve:
    """An animation curve: keys, handle meaning and infinity, host-free.

    Parameters:
        keys: The keys; sorted by time on construction.
        curve_id: The host's opaque name for the curve (an animCurve node, an
            fcurve's ``obj|data_path|index``) -- what an edit names it by.
        label: Display name (``"pCube1.translateX"``).
        color: Display color, ``"#RRGGBB"``.
        weighted: True when a handle's LENGTH is meaningful (Blender, Maya
            weighted tangents); False when only its slope is (Maya's default).
        pre_infinity / post_infinity: :data:`INFINITY_MODES`.
        ends_by_tangent: True where a linear infinity follows an end key's outer
            handle whatever that key's kind (Maya's rule); False where its kind
            decides (Blender's, :meth:`_end_slope`).

    Raises:
        ValueError: An infinity mode outside :data:`INFINITY_MODES`.
    """

    keys: List[CurveKey] = field(default_factory=list)
    curve_id: str = ""
    label: str = ""
    color: Optional[str] = None
    weighted: bool = True
    pre_infinity: str = "constant"
    post_infinity: str = "constant"
    ends_by_tangent: bool = False

    def __post_init__(self):
        for side in (self.pre_infinity, self.post_infinity):
            if side not in INFINITY_MODES:
                raise ValueError(
                    f"infinity must be one of {INFINITY_MODES}, got {side!r}"
                )
        self.keys = sorted(self.keys, key=lambda k: k.time)

    # -- reading ---------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.keys)

    def times(self) -> List[float]:
        """Key times, ascending."""
        return [k.time for k in self.keys]

    def index_at(self, t: float, eps: float = TIME_EPS) -> int:
        """Index of the key at *t* (within *eps*), or -1.

        Parameters:
            t: The frame.
            eps: Frames within which a key is ON *t*.

        Returns:
            The key's index, or -1 when no key is there.
        """
        times = self.times()
        i = bisect.bisect_left(times, t - eps)
        return i if i < len(times) and abs(times[i] - t) <= eps else -1

    def control_points(self, i: int) -> Tuple[Vec, Vec, Vec, Vec]:
        """The cubic of span *i* (key *i* to key *i + 1*): ``(p0, p1, p2, p3)``.

        A weighted curve places each control point at the key plus its
        handle; a handle whose own reach passes the span is pulled in along
        itself to the span (Blender's ``BKE_fcurve_correct_bezpart``; Maya
        agrees while no single handle overreaches -- past that it follows
        its own rule, which its adapter says by one key more).  An
        unweighted curve pins them a third of the span out and keeps only
        each handle's slope.

        Parameters:
            i: The span's first key index (``0 <= i < len(self) - 1``).

        Returns:
            The four ``(time, value)`` control points.
        """
        k0, k1 = self.keys[i], self.keys[i + 1]
        span = k1.time - k0.time
        p0, p3 = (k0.time, k0.value), (k1.time, k1.value)
        if not self.weighted:
            third = span / 3.0
            s_out = self._slope(k0.out_handle)
            s_in = self._slope(k1.in_handle)
            return (
                p0,
                (k0.time + third, k0.value + third * s_out),
                (k1.time - third, k1.value - third * s_in),
                p3,
            )
        ox, oy = k0.out_handle
        ix, iy = k1.in_handle
        ox, ix = max(ox, 0.0), min(ix, 0.0)
        if span > 0 and ox > span:
            ox, oy = span, oy * span / ox
        if span > 0 and -ix > span:
            ix, iy = -span, iy * span / -ix
        return p0, (k0.time + ox, k0.value + oy), (k1.time + ix, k1.value + iy), p3

    def segments(
        self, lo: Optional[int] = None, hi: Optional[int] = None
    ) -> List[dict]:
        """Span dicts for keys *lo*..*hi* (indices, inclusive; default all).

        ``{t0, v0, t1, v1, out_type, cp1, cp2[, samples]}`` -- the shape
        ``CurveUtils.build_curve_path`` draws: ``out_type`` is the span's
        interpolation, and only a ``"bezier"`` span carries control points.

        Parameters:
            lo: First key index (clamped to the keys).
            hi: Last key index (clamped to the keys).

        Returns:
            One dict per span from key *lo* to key *hi*.
        """
        lo = 0 if lo is None else max(lo, 0)
        hi = len(self.keys) - 1 if hi is None else min(hi, len(self.keys) - 1)
        out = []
        for i in range(lo, hi):
            k0, k1 = self.keys[i], self.keys[i + 1]
            seg = {
                "t0": k0.time,
                "v0": k0.value,
                "t1": k1.time,
                "v1": k1.value,
                "out_type": k0.interpolation,
                "cp1": None,
                "cp2": None,
            }
            if k0.interpolation == "bezier":
                _p0, cp1, cp2, _p3 = self.control_points(i)
                seg["cp1"], seg["cp2"] = cp1, cp2
            if k0.samples:
                seg["samples"] = list(k0.samples)
            out.append(seg)
        return out

    def evaluate(self, t: float) -> float:
        """The curve's value at frame *t*, infinity included.

        Parameters:
            t: The frame.

        Returns:
            The value (0.0 for a curve with no keys).
        """
        if not self.keys:
            return 0.0
        first, last = self.keys[0], self.keys[-1]
        if t < first.time:
            return self._infinity(t, pre=True)
        if t > last.time:
            return self._infinity(t, pre=False)
        return self._inside(t)

    def values_at(self, times: Sequence[float]) -> "np.ndarray":
        """The curve's value at each of *times*: :meth:`evaluate` for many at once
        (numpy), a thousand frames in the time it reads a few.

        Parameters:
            times: The frames, in any order.

        Returns:
            One value per time (zeros for a curve with no keys).
        """
        import numpy as np

        at = np.asarray(times, float)
        if not self.keys:
            return np.zeros(at.shape)
        time, value = np.array([(k.time, k.value) for k in self.keys], float).T
        outside = (at < time[0]) | (at > time[-1])
        first = np.clip(np.searchsorted(time, at, side="right") - 1, 0, len(time) - 1)
        out = value[first]
        shapes = np.array([k.interpolation if not k.samples else "samples" for k in self.keys])[first]
        inside = ~outside & (first < len(time) - 1) & (at > time[first])
        for shape in set(shapes[inside].tolist()) - {"step"}:
            some = np.flatnonzero(inside & (shapes == shape))
            i, t = first[some], at[some]
            if shape == "samples":
                out[some] = [self._span_value(int(n), float(x)) for n, x in zip(i, t)]
                continue
            t0, t1, v0, v1 = time[i], time[i + 1], value[i], value[i + 1]
            if shape == "stepnext":
                out[some] = v1
            elif shape == "linear":
                out[some] = v0 + (v1 - v0) * (t - t0) / (t1 - t0)
            else:
                spans, where = np.unique(i, return_inverse=True)
                (x0, y0), (x1, y1), (x2, y2), (x3, y3) = np.array(
                    [self.control_points(int(n)) for n in spans], float
                ).transpose(1, 2, 0)[:, :, where]
                s = self._parameters(t, x0, x1, x2, x3) if self.weighted else (t - x0) / (x3 - x0)
                out[some] = self._bez(y0, y1, y2, y3, s)
        for n in np.flatnonzero(outside).tolist():
            early = at[n] < time[0]
            if (self.pre_infinity if early else self.post_infinity) == "constant":
                out[n] = value[0 if early else -1]
            else:
                out[n] = self._infinity(float(at[n]), pre=bool(early))
        return out

    def value_bounds(
        self,
        t0: Optional[float] = None,
        t1: Optional[float] = None,
        handles: bool = False,
    ) -> Tuple[float, float]:
        """``(lo, hi)`` of the curve's values over ``[t0, t1]`` (default: its keys).

        The curve itself, cubic extrema included -- what framing a curve
        means -- and, past its keys, every repeat a repeating infinity plays
        there.  *handles* also takes in the control points, what the track
        rows' normalized preview fits.

        Parameters:
            t0: Window start; default the first key.
            t1: Window end; default the last key.
            handles: Take in the Bezier control points too.

        Returns:
            ``(lo, hi)``; ``(0.0, 0.0)`` for a curve with no keys.
        """
        if not self.keys:
            return 0.0, 0.0
        t0 = self.keys[0].time if t0 is None else t0
        t1 = self.keys[-1].time if t1 is None else t1
        vals = [self.evaluate(t0), self.evaluate(t1)]
        vals.extend(self._repeat_bounds(t0, t1, handles))
        for i, k in enumerate(self.keys):
            if t0 - TIME_EPS <= k.time <= t1 + TIME_EPS:
                vals.append(k.value)
            if i + 1 >= len(self.keys):
                continue
            k1 = self.keys[i + 1]
            if k1.time < t0 or k.time > t1:
                continue
            if k.interpolation == "bezier":
                p0, p1, p2, p3 = self.control_points(i)
                if handles:
                    vals.extend((p1[1], p2[1]))
                for s in self._extrema_params(p0[1], p1[1], p2[1], p3[1]):
                    x = self._bez(p0[0], p1[0], p2[0], p3[0], s)
                    if t0 <= x <= t1:
                        vals.append(self._bez(p0[1], p1[1], p2[1], p3[1], s))
            for st, sv in k.samples or ():
                if t0 <= st <= t1:
                    vals.append(sv)
        return min(vals), max(vals)

    def reach(self) -> Tuple[float, float]:
        """``(the least, the most)`` the curve gives at any time, past its keys too: without end
        where it goes on along a slope, or climbs with each repeat.

        Example:
            >>> KeyCurve([CurveKey(0, 0.0), CurveKey(10, 4.0)], post_infinity="cycle_offset").reach()
            (0.0, inf)
        """
        from pythontk.math_utils.key_curve_range import CurveRange

        return CurveRange(self).reach()

    def within(self, low: float, high: float) -> "KeyCurve":
        """The curve that gives what this one does, held from *low* to *high* as an application
        clamps a value: a key more wherever it leaves the range or is back in it, so it is
        exact between its keys; itself where it reaches past neither.

        Raises:
            ValueError: It climbs with each repeat past an end (``cycle_offset``), or repeats past
                one and goes on along a slope past the other.

        Example:
            >>> ramp = KeyCurve([CurveKey(0, 0.0, interpolation="linear"), CurveKey(10, 2.0)])
            >>> [(key.time, key.value) for key in ramp.within(0.0, 1.0).keys]
            [(0, 0.0), (5.0, 1.0), (10, 1.0)]
        """
        from pythontk.math_utils.key_curve_range import CurveRange

        return CurveRange(self).within(low, high)

    def gap_from(
        self, was: "KeyCurve", start: Optional[float] = None, end: Optional[float] = None, limit: float = 0.0
    ) -> "CurveGap":
        """The farthest this curve plays from the one it was, at any time, and what of it is at fault.

        Between the frames too: the curves themselves are compared (tangents, weights, steps and
        infinity), not readings of them.

        Parameters:
            was: The original.
            start: First frame that counts; by default all of them do: from the first key of either and,
                where either does anything but hold before it, from as long again before that as the
                keys of the longer last.
            end: Last one, likewise.
            limit: How near is near enough: the farthest is found exactly only where it passes this,
                which is quicker on long weighted curves.

        Returns:
            The distance, its frame, both values there and the cause ("the out tangent of key 8").

        Example:
            >>> hill = KeyCurve([CurveKey(0, 0.0), CurveKey(10, 4.0), CurveKey(20, 0.0)], weighted=False)
            >>> gap = hill.with_handle(1, "out", (1.0, 0.9), unify=False).gap_from(hill)
            >>> f"{gap.distance:.3g} at frame {gap.time:.4g}: {gap.cause}"
            '1.33 at frame 13.33: the out tangent of key 10'
        """
        from pythontk.math_utils.key_curve_gap import CurveGapSearch

        return CurveGapSearch(was, self).farthest(start, end, limit)

    def changes_from(self, was: "KeyCurve", tolerance: float = 1e-4, rounding: float = 0.0) -> "List[KeyChange]":
        """What this curve's keys no longer say as those of the one it was: keys lost, added or moved,
        values, tangents and their types, interpolation, infinity.

        Two curves can differ here and play the same (a bake), which :meth:`gap_from` tells.

        Parameters:
            was: The original.
            tolerance: How far a key or the end of its handle may be off: in frames along, in the
                curve's own unit up.
            rounding: What its numbers may be off by besides, as a share of each: :data:`ROUNDING` of a
                curve kept in 32 bits.

        Returns:
            One per difference, in the original's order; ``str()`` of one says it in words.
        """
        from pythontk.math_utils.key_curve_changes import KeyChanges

        return KeyChanges(was, self).past(tolerance, rounding)

    def normalization(
        self, t0: Optional[float] = None, t1: Optional[float] = None
    ) -> Tuple[float, float]:
        """``(offset, scale)`` that maps the curve into ``[-1, 1]``:
        ``v_norm = (v - offset) * scale``.  A flat curve maps onto 0.

        Parameters:
            t0: Window start, as :meth:`value_bounds` reads it.
            t1: Window end.

        Returns:
            ``(offset, scale)``.
        """
        lo, hi = self.value_bounds(t0, t1)
        half = (hi - lo) / 2.0
        return (lo + hi) / 2.0, (1.0 / half if half > 1e-12 else 1.0)

    def to_preview(
        self, t_start: float, t_end: float, hidden_times: Iterable[float] = ()
    ) -> Optional[dict]:
        """The track rows' ``curve_preview`` dict over ``[t_start, t_end]``.

        The keys in range plus one bounding key on each side (the edge spans
        need them), or the two keys a span crossing the whole range runs
        between; ``None`` when the curve has nothing there.  A key on
        *hidden_times* (or flagged :attr:`CurveKey.hidden`) draws no dot.

        Parameters:
            t_start: The row's first frame.
            t_end: Its last frame.
            hidden_times: Frames whose keys draw no dot.

        Returns:
            ``{keys, segments, broken, hidden, weighted, val_min, val_max}``,
            or ``None``.
        """
        n = len(self.keys)
        if not n:
            return None
        times = self.times()
        inside = [
            i
            for i, t in enumerate(times)
            if t_start - TIME_EPS <= t <= t_end + TIME_EPS
        ]
        if inside:
            lo, hi = max(inside[0] - 1, 0), min(inside[-1] + 1, n - 1)
        else:
            before = [i for i, t in enumerate(times) if t < t_start]
            after = [i for i, t in enumerate(times) if t > t_end]
            if not before or not after:
                return None
            lo, hi = before[-1], after[0]
        hidden_times = list(hidden_times)
        keys = self.keys[lo : hi + 1]
        segments = self.segments(lo, hi)
        vals = [k.value for k in keys]
        for seg in segments:
            for cp in (seg["cp1"], seg["cp2"]):
                if cp is not None:
                    vals.append(cp[1])
            vals.extend(v for _t, v in seg.get("samples") or ())
        return {
            "keys": [(k.time, k.value) for k in keys],
            "segments": segments,
            "broken": [k.broken for k in keys],
            "hidden": [
                k.hidden or any(abs(k.time - h) <= TIME_EPS for h in hidden_times)
                for k in keys
            ],
            "weighted": self.weighted,
            "val_min": min(vals),
            "val_max": max(vals),
        }

    # -- as data (what a hand-off carries) --------------------------------------

    def to_dict(self) -> dict:
        """The curve as plain data (:class:`KeyCurveData`), a key with a
        default only where it differs. :meth:`from_dict` reads it back."""
        keys = self.keys
        out = {
            "times": [k.time for k in keys],
            "values": [k.value for k in keys],
            "in": [list(k.in_handle) for k in keys],
            "out": [list(k.out_handle) for k in keys],
        }
        if any(k.interpolation != "bezier" for k in keys):
            out["interpolation"] = [k.interpolation for k in keys]
        for word in ("broken", "breakdown", "generated"):
            said = [i for i, k in enumerate(keys) if getattr(k, word)]
            if said:
                out[word] = said
        samples = {str(i): [list(s) for s in k.samples] for i, k in enumerate(keys) if k.samples}
        if samples:
            out["samples"] = samples
        if self.weighted:
            out["weighted"] = True
        if self.pre_infinity != "constant":
            out["pre"] = self.pre_infinity
        if self.post_infinity != "constant":
            out["post"] = self.post_infinity
        if self.ends_by_tangent:
            out["ends_by_tangent"] = True
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "KeyCurve":
        """The curve :meth:`to_dict` made *data* of.

        Raises:
            ValueError: Columns of unequal length, or an unknown
                interpolation or infinity.
        """
        times, values = list(data["times"]), list(data["values"])
        ins, outs = list(data["in"]), list(data["out"])
        interps = list(data.get("interpolation") or ["bezier"] * len(times))
        if not len(times) == len(values) == len(ins) == len(outs) == len(interps):
            raise ValueError("a key curve's columns must be of one length")
        broken, breakdown, generated = ({int(i) for i in data.get(word) or ()} for word in ("broken", "breakdown", "generated"))
        samples = {int(i): [tuple(s) for s in run] for i, run in (data.get("samples") or {}).items()}
        return cls(
            [
                CurveKey(
                    float(t),
                    float(v),
                    in_handle=(float(i[0]), float(i[1])),
                    out_handle=(float(o[0]), float(o[1])),
                    interpolation=str(interp),
                    broken=n in broken,
                    breakdown=n in breakdown,
                    generated=n in generated,
                    samples=samples.get(n),
                )
                for n, (t, v, i, o, interp) in enumerate(zip(times, values, ins, outs, interps))
            ],
            weighted=bool(data.get("weighted", False)),
            pre_infinity=str(data.get("pre", "constant")),
            post_infinity=str(data.get("post", "constant")),
            ends_by_tangent=bool(data.get("ends_by_tangent", False)),
        )

    def mapped_onto(
        self, times: Sequence[float], values: Sequence[float], tolerance: Optional[float] = None
    ) -> Optional[Tuple[float, float]]:
        """``(scale, offset)`` taking this curve onto *values* at *times*, or
        None where no one scale and offset holds.

        How an import landed the curve, measured rather than assumed: a unit
        change is a scale, an axis it swapped a negative one, a rest it moved
        an offset. Where it holds at every frame it holds between them too,
        since an import converts every time alike, so the arrived curve is
        this one's keys scaled. A curve held over *times* (moving by less than
        a 32-bit value keeps of it) maps onto held values as ``(0.0, their
        value)``; a moving one never does (a scale of 0 would hold any curve).
        An offset the values cannot tell from none is none, so a value the
        curve holds at zero lands at zero: an aim straight along its up axis
        turns by whatever sign a stray 1e-9 gives it.

        Parameters:
            times: Frames the values were landed at, in this curve's time.
            values: The landed values, one per frame.
            tolerance: Largest allowed miss, in the values' units; None is a
                ten-thousandth of their range plus what a 32-bit value keeps.
        """
        if not len(values) or len(values) != len(times):
            return None
        return self._mapping(self.values_at(times), values, tolerance)

    def on_whole_numbers(self, times: Sequence[float], values: Sequence[float]) -> Iterator["KeyCurve"]:
        """This curve moved up or down by one amount, for a property that holds whole numbers
        alone, stands at *values* at *times*, and rounds what a curve gives it: each that does,
        the one with the plainest keys first. None where no one amount does.

        A caller holds each to what its app then shows: which way a half goes, and a value's
        last digit, are not the same everywhere.

        Example:
            >>> from pythontk.math_utils.key_curve import CurveKey
            >>> ramp = KeyCurve([CurveKey(1, 1.0, interpolation="linear"), CurveKey(9, 3.0, interpolation="linear")])
            >>> [key.value for key in next(ramp.on_whole_numbers(range(1, 10), [2, 2, 3, 3, 3, 3, 4, 4, 4])).keys]
            [2.0, 4.0]
        """
        import numpy as np

        xs, ys = np.asarray(self.values_at(times), float), np.asarray(values, float)
        if not self.keys or not len(ys) or len(xs) != len(ys):
            return

        def taken(moved: "np.ndarray") -> "np.ndarray":
            return self.rounded(np.round(moved, 6))  # a half to six digits is a half once written

        least, most = float((ys - 0.5 - xs).max()), float((ys + 0.5 - xs).min())
        if least > most + 1e-9:
            return
        first, tried = self.keys[0].value, set()
        plain = [math.ceil((first + least) / step - 1e-6) * step - first + at * step for step in (1.0, 0.5) for at in range(3)]
        for by in (*plain, (least + most) / 2.0):
            by = round(by, 9)
            if by not in tried and least - 1e-6 <= by <= most + 1e-6 and np.array_equal(taken(xs + by), ys):
                yield self.with_values_mapped(1.0, by) if by else self
            tried.add(by)

    @staticmethod
    def rounded(values: Any) -> "np.ndarray":
        """The whole number each of *values* is for a property that holds those alone: a half away from nothing."""
        import numpy as np

        size = np.abs(np.asarray(values, float))
        whole = np.floor(size)
        return np.copysign(whole + (size - whole >= 0.5), values)

    def switches(self, plays: Optional[Callable[[Sequence[float]], Any]] = None) -> Dict[int, List[Tuple[float, float]]]:
        """``{a key's index: [(when, the whole number from then on), ...]}``: where, between that key and the
        next, a property that holds whole numbers alone and rounds what this curve gives it comes to
        another. For an app that holds such a property from key to key (Blender's switches and choices).

        One less than a hair past a whole frame, which it does not change, is a hair past it
        (:meth:`_hair`): an app takes a key as near as that for that frame's.

        Parameters:
            plays: What gives the curve's value at each of a list of times, where another arithmetic than
                this one's, to six digits, is to tell which way a half goes.

        Example:
            >>> from pythontk.math_utils.key_curve import CurveKey
            >>> slope = [CurveKey(1, 0.0, interpolation="linear"), CurveKey(9, 2.0, interpolation="linear")]
            >>> KeyCurve(slope).switches()
            {0: [(3.0, 1.0), (7.0, 2.0)]}
        """
        import numpy as np

        out: Dict[int, List[Tuple[float, float]]] = {}
        plays = plays or (lambda times: np.round(self.values_at(times), 6))  # a half to six digits is one: an app holds no more
        taken = lambda times: self.rounded(plays(times)).tolist() if times else []  # noqa: E731
        differ = lambda points: [(one, other) for one, other in zip(points, points[1:]) if one[1] != other[1]]  # noqa: E731
        for i, (key, after) in enumerate(zip(self.keys, self.keys[1:])):
            if key.samples or key.interpolation not in ("linear", "bezier"):
                continue
            frames = list(map(float, range(math.floor(key.time) + 1, math.ceil(after.time))))
            first, last = self.rounded([key.value, after.value]).tolist()
            apart, found, hair = differ([(key.time, first), *zip(frames, taken(frames)), (after.time, last)]), [], self._hair(after.time)
            while apart:  # the earliest first, halved until it is as near as an app can tell
                (start, was), (end, now) = apart.pop(0)
                if end - start > hair / 16.0:
                    middle = (start + end) / 2.0
                    apart[:0] = differ([(start, was), (middle, *taken([middle])), (end, now)])
                    continue
                frame = math.floor(end)
                when = frame + hair if frame <= start and end - frame < hair else end
                if found and when - found[-1][0] < hair:  # an app takes the two for one
                    found.pop()
                if when < after.time - hair / 2.0:
                    found.append((when, now))
            if found:
                out[i] = found
        return out

    def without_switches(self, held: bool = False) -> "KeyCurve":
        """This curve as it was set on a property that holds whole numbers alone: without the keys that a tool
        put where it comes to another (:meth:`switches`: steps, ``generated``).

        Parameters:
            held: Whether its app holds the property from key to key. A slope is a step there, unless
                such keys tell that it is one: those of its two keys as they are by now.
        """
        sloped = lambda key: key.interpolation in ("linear", "bezier") and not key.samples  # noqa: E731
        added: Dict[int, List[CurveKey]] = {}  # by the key whose span they are in
        own: List[CurveKey] = []
        for key in self.keys:
            if own and key.generated and key.interpolation == "step" and sloped(own[-1]):
                added.setdefault(len(own) - 1, []).append(key)
            else:
                own.append(key)
        if not added and not (held and any(map(sloped, own[:-1]))):
            return self
        bare = replace(self, keys=own)
        due, keys = bare.switches(), []
        for i, key in enumerate(own):
            told, has = due.get(i, ()), added.get(i, ())
            alike = len(told) == len(has) and all(abs(when - one.time) <= 1.5 * self._hair(when) and value == one.value for (when, value), one in zip(told, has))
            keys.append(key if alike or not (held or has) else replace(key, interpolation="step"))
            keys += () if alike else has
        return replace(self, keys=keys)

    @staticmethod
    def _mapping(
        xs: "np.ndarray", values: Sequence[float], tolerance: Optional[float] = None
    ) -> Optional[Tuple[float, float]]:
        """:meth:`mapped_onto`, of a curve whose values there are *xs*."""
        import numpy as np

        from pythontk.math_utils._math_utils import MathUtils

        ys = np.asarray(values, float)
        y_lo, y_hi = float(ys.min()), float(ys.max())
        bound = (
            float(tolerance)
            if tolerance is not None
            else 1e-4 * (y_hi - y_lo) + 2e-6 * max(1.0, abs(y_lo), abs(y_hi))
        )
        if not math.isfinite(bound):
            return None  # a value that is no number is none of a curve's
        mx, my = float(xs.mean()), float(ys.mean())
        x_lo, x_hi = float(xs.min()), float(xs.max())
        x_range = x_hi - x_lo
        if x_range <= 2e-6 * max(1.0, abs(x_lo), abs(x_hi)):
            if y_hi - y_lo > bound:
                return None
            return 0.0, (0.0 if abs(my) <= bound else my)
        # The values were held in single precision, which tells no scale from the unit it is a step off.
        scale = MathUtils.unit_factor(float(((xs - mx) * (ys - my)).sum() / ((xs - mx) ** 2).sum()))
        offset = my - scale * mx
        if abs(scale) * x_range <= bound:
            return None  # this curve moves; the values do not
        if float(np.abs(scale * xs + offset - ys).max()) > bound:
            return None
        if abs(offset) <= bound:  # none it can tell: the scale alone, through zero
            through = MathUtils.unit_factor(float((xs * ys).sum() / (xs * xs).sum()))
            if float(np.abs(through * xs - ys).max()) <= bound:
                return through, 0.0
        return scale, offset

    @classmethod
    def fit(
        cls,
        times: Sequence[float],
        values: Sequence[float],
        key_times: Iterable[float],
        held: Iterable[float] = (),
        max_error: Optional[float] = None,
    ) -> "KeyCurve":
        """The curve keyed at *key_times* that plays these samples: the keys a
        curve was sampled from, put back (``MathUtils.fit_spans``, which needs
        numpy).

        Each span between two keys is one cubic, its slopes fitted to the
        samples, or a line where the samples make one; a span no one cubic
        holds within *max_error* is cut into the longest runs one does. A span
        from a *held* key steps where the samples hold: to the next key, where
        they jump.

        Parameters:
            times: Sample times, ascending; two or more.
            values: One value per sample.
            key_times: The keys' frames; each lands on its nearest sample (one
                outside the samples is dropped), and the first and the last
                samples are always keys.
            held: Key frames whose span to the next key holds.
            max_error: Largest allowed miss, in the values' units; None is a
                ten-thousandth of their range plus what a 32-bit value keeps.

        Returns:
            An unweighted curve (slopes at the span thirds), held past its ends.

        Raises:
            ValueError: Fewer than two samples, or a value count unlike the
                time count.
        """
        from pythontk.math_utils._math_utils import MathUtils

        ts, vs = [float(t) for t in times], [float(v) for v in values]
        n = len(ts)
        if n < 2 or len(vs) != n:
            raise ValueError("a fit needs two or more samples, one value per time")

        def nearest(t: float) -> Optional[int]:
            if t < ts[0] - 0.5 or t > ts[-1] + 0.5:
                return None
            i = bisect.bisect_left(ts, t)
            return min((j for j in (i - 1, i) if 0 <= j < n), key=lambda j: abs(ts[j] - t))

        asked = {i for i in map(nearest, key_times) if i is not None}
        keyed = sorted({0, n - 1} | asked)
        lo, hi = min(vs), max(vs)
        bound = (
            float(max_error)
            if max_error is not None
            else 1e-4 * (hi - lo) + 2e-6 * max(1.0, abs(lo), abs(hi))
        )
        # A held key steps where its samples hold to the next key, which jumps.
        after = dict(zip(keyed, keyed[1:]))
        holds = {
            i
            for i in map(nearest, held)
            if i in after and all(abs(vs[m] - vs[i]) <= bound for m in range(i, after[i]))
        }
        # The runs one fit spans: a held span ends one and the next key opens one.
        runs, run = [], [keyed[0]]
        for a, b in zip(keyed, keyed[1:]):
            if a in holds:
                runs.append(run)
                run = [b]
            else:
                run.append(b)
        runs.append(run)
        keys: List[CurveKey] = []
        for run in runs:
            first, last = run[0], run[-1]
            if first == last:
                kept, into, out = [0], [0.0], [0.0]
            else:
                kept, into, out = MathUtils.fit_spans(
                    ts[first : last + 1], vs[first : last + 1], [i - first for i in run], bound
                )
            for k, local in enumerate(kept):
                i = first + int(local)
                mode = "bezier"
                if k + 1 < len(kept):
                    j = first + int(kept[k + 1])
                    chord = (vs[j] - vs[i]) / (ts[j] - ts[i])
                    near = 1e-9 * max(1.0, abs(chord))
                    if abs(out[k] - chord) <= near and abs(into[k + 1] - chord) <= near:
                        mode = "linear"
                keys.append(
                    CurveKey(
                        ts[i],
                        vs[i],
                        in_handle=(-1.0, -float(into[k])),  # it points back
                        out_handle=(1.0, float(out[k])),
                        interpolation=mode,
                        generated=bool(asked) and i not in asked,
                        broken=abs(into[k] - out[k]) > 1e-12 * max(1.0, abs(into[k])),
                    )
                )
            if last in holds:
                keys[-1].interpolation = "step"
                keys[-1].out_handle = (1.0, 0.0)
        return cls(keys, weighted=False)

    @classmethod
    def land(
        cls,
        sources: Sequence[Tuple[int, "KeyCurve"]],
        channels: Sequence[Tuple[int, bool, Sequence[float], Sequence[float]]],
        write: Callable[[int, "KeyCurve"], bool],
    ) -> List[str]:
        """Put one family's curves back on the channels an import landed them
        on as a value per frame (a translate's three, a rotate's three or
        four): the source's keys, tangents and steps, where the arrived
        channel plays them.

        Each channel takes the source curve that maps onto it under a scale
        and offset measured at every frame (:meth:`mapped_onto`: the unit
        change, an axis the conversion swapped), its own axis first. A curve
        that holds maps onto any channel that holds, so it lands once. A
        moving channel no curve maps onto (a turn the conversion composed with
        another, a quaternion) is refit at the family's key frames, stepping
        where all of the family's curves step (:meth:`fit`); so is a composed
        channel that holds (a quaternion's part a turn about one axis leaves
        still), keyed where its moving parts are. A value is as near as 32
        bits keep of the family's largest: an import composes a channel from
        its siblings.

        Parameters:
            sources: ``(axis, curve)``: the family's curves as the source
                keyed them, on the receiver's frames, each with the
                receiver's axis it is keyed for: a caller whose crossing
                exchanges two says so, since a curve that holds is told from
                no other by its values.
            channels: ``(axis, mappable, frames, played)`` per arrived
                channel: its axis, whether one source curve may map onto it
                (False for a quaternion's or an axis-angle's), whole frames
                over its keys, and its value at each.
            write: ``write(channel index, curve)`` keys that channel with the
                curve; False where the host cannot state it (a step to the
                next key's value), which the channel is then refit for.

        Returns:
            Per channel: ``"keys"`` (a source curve's), ``"refit"`` or ``""``
            (it stays: a mappable channel that holds with no curve left for
            it, or one with no two frames to fit).
        """
        import numpy as np

        axes = {axis for axis, _curve in sources}
        unclaimed = [curve for _axis, curve in sources]
        reach = max((abs(v) for channel in channels for v in channel[3]), default=0.0)
        keyed = sorted({t for _axis, curve in sources for t in curve.times()})
        held = [t for t in keyed if all(curve._holds_from(t) for _axis, curve in sources)]
        landed = [""] * len(channels)
        read: Dict[Tuple[int, Tuple[float, ...]], "np.ndarray"] = {}  # a family's channels share their frames
        for index in sorted(range(len(channels)), key=lambda i: (channels[i][0] not in axes, i)):
            axis, mappable, frames, played = channels[index]
            frames, played = [float(f) for f in frames], [float(v) for v in played]
            if len(frames) < 2 or len(frames) != len(played):
                continue
            lo, hi = min(played), max(played)
            near = 1e-4 * (hi - lo) + 2e-6 * max(1.0, abs(lo), abs(hi), reach)
            if mappable:
                at = tuple(frames)
                for _axis, curve in sorted(sources, key=lambda source: source[0] != axis):
                    if (id(curve), at) not in read:
                        read[id(curve), at] = curve.values_at(frames)
                    apart = curve._seams(np.array(at)) if curve.keys else np.zeros(len(at), bool)
                    measured = cls._mapping(read[id(curve), at][~apart], np.array(played)[~apart], near) if not apart.all() else None
                    if measured is None:
                        continue
                    holds = measured[0] == 0.0
                    if holds and not any(other is curve for other in unclaimed):
                        continue  # landed on another held channel
                    if write(index, curve.with_values_mapped(*measured)):
                        if holds:
                            unclaimed[:] = [other for other in unclaimed if other is not curve]
                        landed[index] = "keys"
                    break  # mapped; a refusal is refit below
                if landed[index]:
                    continue
            if not keyed or (mappable and hi - lo <= near):
                continue  # it holds, and no curve of the family is its
            # Past the family's keys the source holds: the fit's ends are its keys.
            first = next((i for i, f in enumerate(frames) if f >= keyed[0] - 1e-3), 0)
            last = max((i for i, f in enumerate(frames) if f <= keyed[-1] + 1e-3), default=len(frames) - 1)
            if any(abs(v - played[first]) > near for v in played[:first]) or any(
                abs(v - played[last]) > near for v in played[last + 1 :]
            ):
                first, last = 0, len(frames) - 1
            if last - first < 1:
                continue
            fitted = cls.fit(frames[first : last + 1], played[first : last + 1], keyed, held=held)
            if write(index, fitted):
                landed[index] = "refit"
        return landed

    def _holds_from(self, t: float) -> bool:
        """Whether this curve holds from frame *t* to its next key: a step
        there, a span inside a step, or past its last key (held as it is)."""
        i = self._key_before(t + 1e-3)
        if i < 0:
            return self.pre_infinity == "constant"
        if i >= len(self.keys) - 1:
            return self.post_infinity == "constant"
        return self.keys[i].interpolation == "step"

    def without_samples(self) -> "KeyCurve":
        """This curve by keys alone, for a host that eases no span: each span *samples* draw is
        refit from what it plays at each whole frame (:meth:`fit`), a key more where no one cubic
        does; every other span, and what plays past the ends, is as it was. Itself where it has none."""
        if not any(key.samples for key in self.keys[:-1]):
            return self
        out = self.copy()
        keys = out.keys[:1]
        for at, after in enumerate(out.keys[1:]):
            key, more = keys[-1], []
            if key.samples:
                inside = [float(frame) for frame in range(math.floor(key.time) + 1, math.ceil(after.time))]
                times = [key.time, *(t for t in inside if key.time + 1e-3 < t < after.time - 1e-3), after.time]
                span = self.fit(times, self.values_at(times).tolist(), (key.time, after.time))
                ends = [key, *span.keys[1:-1], after]
                for i, (one, two) in enumerate(zip(ends, ends[1:])):
                    p0, p1, p2, p3 = span.control_points(i)
                    one.out_handle, two.in_handle = (p1[0] - p0[0], p1[1] - p0[1]), (p2[0] - p3[0], p2[1] - p3[1])
                    one.interpolation = span.keys[i].interpolation
                key.samples, key.broken, after.broken, more = None, True, True, ends[1:-1]
            keys += [*more, after]
        out.keys = keys
        return out

    # -- editing (previews: every edit returns a new curve) --------------------

    def copy(self) -> "KeyCurve":
        """A copy whose keys are its own -- what a live preview mutates."""
        # Key by key, for a baked curve holds thousands: ``copy.deepcopy`` visits
        # each key's every value (24 times slower, 20 s of a production import).
        out = copy.copy(self)
        out.keys = []
        for key in self.keys:
            own = object.__new__(type(key))
            own.__dict__.update(key.__dict__)
            if key.samples is not None:
                own.samples = list(key.samples)
            out.keys.append(own)
        return out

    def with_keys_moved(
        self, indices: Iterable[int], dt: float = 0.0, dv: float = 0.0
    ) -> "KeyCurve":
        """A copy with keys *indices* moved by ``(dt, dv)``.

        The time step is clamped so no moved key reaches an unmoved
        neighbor (both hosts refuse two keys on one frame); the handles
        ride along, being vectors from their key.

        Parameters:
            indices: The keys to move (out-of-range ones are ignored).
            dt: Frames to move them by, clamped as above.
            dv: Value to move them by.

        Returns:
            The moved copy; this curve is unchanged.
        """
        moved = sorted({i for i in indices if 0 <= i < len(self.keys)})
        out = self.copy()
        if not moved:
            return out
        dt = self._clamped_dt(moved, dt)
        for i in moved:
            k = out.keys[i]
            k.time += dt
            k.value += dv
        out.keys.sort(key=lambda k: k.time)
        return out

    def with_handle(
        self, index: int, side: str, vector: Vec, unify: Optional[bool] = None
    ) -> "KeyCurve":
        """A copy whose key *index* has its *side* (``"in"``/``"out"``) handle
        set to *vector*.

        An unbroken key (or ``unify=True``) swings its other handle opposite:
        a weighted curve keeps that handle's own length, an unweighted one
        its time offset (only the slope is stored).  ``unify=False`` leaves
        it -- a breaking drag.

        Parameters:
            index: The key.
            side: ``"in"`` or ``"out"``.
            vector: The handle, from the key, in frames and value; its time
                is clamped to its own side of the key.
            unify: Swing the other handle too; default: when unbroken.

        Returns:
            The edited copy; this curve is unchanged.

        Raises:
            ValueError: *side* is neither ``"in"`` nor ``"out"``.
        """
        if side not in ("in", "out"):
            raise ValueError(f"side must be 'in' or 'out', got {side!r}")
        out = self.copy()
        k = out.keys[index]
        vx, vy = vector
        if side == "out":
            vx = max(vx, 0.0)
        else:
            vx = min(vx, 0.0)
        setattr(k, f"{side}_handle", (vx, vy))
        if unify is None:
            unify = not k.broken
        if unify:
            other = "in" if side == "out" else "out"
            px, py = getattr(k, f"{other}_handle")
            if self.weighted:
                length = math.hypot(px, py)
                norm = math.hypot(vx, vy)
                if norm > 1e-12:
                    px, py = -vx / norm * length, -vy / norm * length
            elif abs(vx) > 1e-12:
                py = px * (vy / vx)
            setattr(k, f"{other}_handle", (px, py))
        return out

    def with_values_mapped(self, scale: float, offset: float = 0.0) -> "KeyCurve":
        """A copy whose every value is ``scale * value + offset``: the keys,
        the handles' rise and the span samples, so it plays this curve so
        mapped at every time (a unit change, a swapped axis; what
        :meth:`mapped_onto` measures). One held at *offset* needs no samples.

        Parameters:
            scale: The factor (negative flips the curve; 0 holds it at *offset*).
            offset: Added after the scale.

        Returns:
            The mapped copy; this curve is unchanged.
        """
        out = self.copy()
        for k in out.keys:
            k.value = scale * k.value + offset
            k.in_handle = (k.in_handle[0], scale * k.in_handle[1])
            k.out_handle = (k.out_handle[0], scale * k.out_handle[1])
            if k.samples:
                k.samples = [(t, scale * v + offset) for t, v in k.samples] if scale else None
        return out

    def with_times_mapped(self, scale: float, offset: float = 0.0) -> "KeyCurve":
        """A copy whose every time is ``scale * time + offset``: another frame rate, another start.

        Parameters:
            scale: The factor, above 0.
            offset: Frames added after it.

        Returns:
            The mapped copy, which plays the same values then; this curve is unchanged.

        Raises:
            ValueError: *scale* is not above 0.
        """
        if not scale > 0:
            raise ValueError(f"scale must be above 0, got {scale!r}")
        out = self.copy()
        for k in out.keys:
            k.time = scale * k.time + offset
            k.in_handle = (scale * k.in_handle[0], k.in_handle[1])
            k.out_handle = (scale * k.out_handle[0], k.out_handle[1])
            if k.samples:
                k.samples = [(scale * t + offset, v) for t, v in k.samples]
        return out

    def retimed(self, by: "KeyCurve", over: Sequence[float] = ()) -> "KeyCurve":
        """The curve as it plays by the time the curve *by* gives: a key on each whole frame
        from the first key of either to the last, straight from one to the next, or stepped
        where every span of it steps.

        Parameters:
            by: What time each frame plays.
            over: Frames it is to reach too, where either goes on past its keys (a cycle).
        """
        ends = [*over, *(time for curve in (self, by) for time in curve.times())]
        if not self.keys or not by.keys:
            return self.copy()
        frames = [float(frame) for frame in range(math.floor(min(ends)), math.ceil(max(ends)) + 1)]
        way = "step" if all(key.interpolation == "step" for key in self.keys[:-1]) else "linear"
        keys = [CurveKey(at, value, interpolation=way) for at, value in zip(frames, map(float, self.values_at(by.values_at(frames))))]
        return replace(self, keys=keys, weighted=False, pre_infinity="constant", post_infinity="constant")

    def with_infinity(
        self, pre: Optional[str] = None, post: Optional[str] = None
    ) -> "KeyCurve":
        """A copy with new infinity modes.

        Parameters:
            pre: The mode before the first key; ``None`` keeps it.
            post: The mode after the last key; ``None`` keeps it.

        Returns:
            The edited copy; this curve is unchanged.

        Raises:
            ValueError: A mode outside :data:`INFINITY_MODES`.
        """
        return replace(
            self.copy(),
            pre_infinity=self.pre_infinity if pre is None else pre,
            post_infinity=self.post_infinity if post is None else post,
        )

    @staticmethod
    def bezier_parameter(x: float, x0: float, x1: float, x2: float, x3: float) -> float:
        """The parameter at which a cubic Bezier span's TIME is *x*.

        A weighted span bends time itself, so a value at a time is read at
        this parameter, not at the time's fraction of the span.  The span's
        own evaluation and an FBX weighted tangent's (``FbxFile``) share it.

        Parameters:
            x: The time, inside ``[x0, x3]``.
            x0, x1, x2, x3: The span's time control points, inner ones inside
                the span (as :meth:`control_points` places them), so time
                only grows along it.

        Returns:
            The parameter in ``[0, 1]``, by bisection to double precision.
        """
        lo, hi = 0.0, 1.0
        for _ in range(60):
            s = (lo + hi) / 2.0
            if KeyCurve._bez(x0, x1, x2, x3, s) < x:
                lo = s
            else:
                hi = s
        return (lo + hi) / 2.0

    @staticmethod
    def bezier_piece(points: Sequence[Vec], start: float, end: float) -> List[Vec]:
        """The control points of the piece of the cubic *points* from parameter *start* to *end* (de Casteljau)."""

        def at(*steps: float) -> Vec:
            row = list(points)
            for s in steps:
                row = [(a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s) for a, b in zip(row, row[1:])]
            return row[0]

        return [at(start, start, start), at(start, start, end), at(start, end, end), at(end, end, end)]

    # -- internals -------------------------------------------------------------

    @staticmethod
    def _parameters(x: "np.ndarray", x0: Any, x1: Any, x2: Any, x3: Any) -> "np.ndarray":
        """:meth:`bezier_parameter` of many times, each on its own span."""
        import numpy as np

        lo, hi = np.zeros(x.shape), np.ones(x.shape)
        for _ in range(60):
            s = (lo + hi) / 2.0
            early = KeyCurve._bez(x0, x1, x2, x3, s) < x
            lo, hi = np.where(early, s, lo), np.where(early, hi, s)
        return (lo + hi) / 2.0

    @staticmethod
    def _slope(handle: Vec) -> float:
        dx, dy = handle
        if abs(dx) < 1e-12:
            return math.copysign(1e6, dy) if dy else 0.0
        return dy / dx

    @staticmethod
    def _bez(a: float, b: float, c: float, d: float, s: float) -> float:
        u = 1.0 - s
        return u * u * u * a + 3 * u * u * s * b + 3 * u * s * s * c + s * s * s * d

    @staticmethod
    def _extrema_params(a: float, b: float, c: float, d: float) -> List[float]:
        """Parameters in (0, 1) where the cubic's derivative is zero."""
        qa = -a + 3 * b - 3 * c + d
        qb = 2 * (a - 2 * b + c)
        qc = b - a
        roots = []
        if abs(qa) < 1e-12:
            if abs(qb) > 1e-12:
                roots.append(-qc / qb)
        else:
            disc = qb * qb - 4 * qa * qc
            if disc >= 0:
                r = math.sqrt(disc)
                roots.extend(((-qb + r) / (2 * qa), (-qb - r) / (2 * qa)))
        return [s for s in roots if 0.0 < s < 1.0]

    def _span_value(self, i: int, t: float) -> float:
        k0, k1 = self.keys[i], self.keys[i + 1]
        if t >= k1.time:
            return k1.value
        if t <= k0.time:
            return k0.value
        if k0.interpolation == "step":
            return k0.value
        if k0.interpolation == "stepnext":
            return k1.value if t > k0.time else k0.value
        if k0.samples:
            pts = [(k0.time, k0.value), *k0.samples, (k1.time, k1.value)]
            j = max(bisect.bisect_right([p[0] for p in pts], t) - 1, 0)
            (ta, va), (tb, vb) = pts[j], pts[min(j + 1, len(pts) - 1)]
            return va if tb <= ta else va + (vb - va) * (t - ta) / (tb - ta)
        if k0.interpolation == "linear":
            span = k1.time - k0.time
            return k0.value + (k1.value - k0.value) * (t - k0.time) / span
        p0, p1, p2, p3 = self.control_points(i)
        s = self.bezier_parameter(t, p0[0], p1[0], p2[0], p3[0])
        return self._bez(p0[1], p1[1], p2[1], p3[1], s)

    def _key_before(self, t: float) -> int:
        """The index of the last key at or before frame *t*, -1 before the
        first: ``bisect_right`` on the key times, searched on the keys
        themselves, so a read of a long curve costs log n, not a list of its
        every time."""
        lo, hi = 0, len(self.keys)
        while lo < hi:
            mid = (lo + hi) // 2
            if t < self.keys[mid].time:
                hi = mid
            else:
                lo = mid + 1
        return lo - 1

    def _inside(self, t: float) -> float:
        i = self._key_before(t)
        if i >= len(self.keys) - 1:
            return self.keys[-1].value
        return self._span_value(max(i, 0), t)

    def _repeat_bounds(self, t0: float, t1: float, handles: bool) -> List[float]:
        """The values a repeating infinity (``cycle``, ``cycle_offset``,
        ``oscillate``) plays over the parts of ``[t0, t1]`` outside the keys:
        each repeat's piece folded back onto the keyed span.  Only the first
        two and last two repeats are read -- those between are whole, and
        ``cycle_offset``'s shift is linear in the repeat, so the outer ones
        bound it."""
        first, last = self.keys[0], self.keys[-1]
        period = last.time - first.time
        if period <= 0:
            return []
        out: List[float] = []
        for pre, a, b in (
            (True, t0, min(t1, first.time)),
            (False, max(t0, last.time), t1),
        ):
            mode = self.pre_infinity if pre else self.post_infinity
            if a >= b or mode not in ("cycle", "cycle_offset", "oscillate"):
                continue
            n0 = math.floor((a - first.time) / period)
            n1 = math.floor((b - first.time) / period)
            for n in sorted({n0, min(n0 + 1, n1), max(n1 - 1, n0), n1}):
                start = first.time + n * period
                lo_t = max(a, start) - start + first.time
                hi_t = min(b, start + period) - start + first.time
                if lo_t > hi_t:
                    continue
                if mode == "oscillate" and n % 2:
                    lo_t, hi_t = (
                        first.time + last.time - hi_t,
                        (first.time + last.time - lo_t),
                    )
                lo, hi = self.value_bounds(lo_t, hi_t, handles)
                shift = n * (last.value - first.value) if mode == "cycle_offset" else 0
                out.extend((lo + shift, hi + shift))
        return out

    def _end_slope(self, pre: bool) -> float:
        """The slope linear infinity continues with at one end.

        Read off the END key's own interpolation (Blender's rule; Maya's
        reads the outer handle alone, ``ends_by_tangent``): a held
        end extends flat, a linear one along the line to its neighbor, a
        Bezier or a sampled one along its outer handle.  A degenerate end --
        its neighbor on the same frame, a vertical handle -- extends flat, as
        Blender's does.
        """
        if len(self.keys) < 2:
            return 0.0
        if pre:
            k, nxt = self.keys[0], self.keys[1]
            handle = k.in_handle
        else:
            k, nxt = self.keys[-1], self.keys[-2]
            handle = k.out_handle
        interp = "bezier" if self.ends_by_tangent else k.interpolation
        if interp in ("step", "stepnext"):
            return 0.0
        dx, dy = (
            (nxt.time - k.time, nxt.value - k.value)
            if interp == "linear" and not k.samples
            else handle
        )
        return dy / dx if abs(dx) > 1e-12 else 0.0

    def _with_end_slope(self, pre: bool, slope: float) -> "KeyCurve":
        """This curve, its linear infinity at one end along *slope*: itself where it is, else a
        copy whose end key says so by its outer handle. A first key that steps cannot, so it is
        level to one a hair after it (``generated``), which steps: no key stands before the
        first, where a repeat after the last would play it too (:meth:`_without_hairs` is the
        way back)."""
        if len(self.keys) < 2 or math.isclose(self._end_slope(pre), slope, rel_tol=1e-6, abs_tol=1e-9):
            return self
        curve = self.copy()
        key = curve.keys[0 if pre else -1]
        if pre and key.interpolation in ("step", "stepnext"):
            hair = min(self._hair(key.time), (curve.keys[1].time - key.time) / 4.0)
            curve.keys.insert(1, CurveKey(key.time + hair, key.value, (-hair / 3.0, 0.0), key.out_handle, key.interpolation, generated=True))
            key.in_handle, key.out_handle = (-1.0 / 3.0, -slope / 3.0), (hair / 3.0, 0.0)
            key.interpolation, key.broken = "bezier", True
            return curve
        turned = [(key, "in_handle" if pre else "out_handle", slope)]
        if pre and key.interpolation == "linear" and not key.samples:  # its span stays straight, by its handles
            after = curve.keys[1]
            along = (after.value - key.value) / (after.time - key.time)
            turned += [(key, "out_handle", along), (after, "in_handle", along)]
        if not key.samples:
            key.interpolation = "bezier"
        for end, side, wanted in turned:
            x = getattr(end, side)[0]
            if abs(x) <= 1e-12:
                x = -1.0 if side == "in_handle" else 1.0
            elif math.isclose(self._slope(getattr(end, side)), wanted, rel_tol=1e-9, abs_tol=1e-12):
                continue
            setattr(end, side, (x, x * wanted))
            end.broken = True
        return curve

    def _with_ends_of(self, was: "KeyCurve") -> "KeyCurve":
        """This curve, each end that goes on along a line doing so along *was*'s."""
        curve = self
        for pre, mode in ((True, self.pre_infinity), (False, self.post_infinity)):
            if mode == "linear":
                curve = curve._with_end_slope(pre, was._end_slope(pre))
        return curve

    #: How far after a key the one a tool adds for it stands, in frames: twice what Blender keeps
    #: apart (it joins two keys a hundredth of a frame apart), and far less than a frame's quarter.
    _HAIR = 0.02

    def _hair(self, time: float) -> float:
        """How far after a key at *time* the one a tool adds for it stands: :attr:`_HAIR`, or what single
        precision still tells apart there."""
        return max(self._HAIR, ROUNDING * abs(time))

    def _with_jumps(self) -> "Optional[KeyCurve]":
        """This curve for an app with no step to the next key's value: a step, and a key a hair
        after it, at that value (``generated``), so it plays the same but for that hair.
        Itself where no such span moves; ``None`` where two keys stand too near for it."""
        jumps = [
            i for i, (k, nxt) in enumerate(zip(self.keys, self.keys[1:]))
            if k.interpolation == "stepnext" and abs(nxt.value - k.value) > 1e-9 * max(1.0, abs(k.value))
        ]  # fmt: skip
        if not jumps:
            return self
        if any(self.keys[i + 1].time - self.keys[i].time < 2.0 * self._hair(self.keys[i].time) for i in jumps):
            return None
        curve = self.copy()
        for i in reversed(jumps):
            key, nxt = curve.keys[i : i + 2]
            hair = self._hair(key.time)
            third = hair / 3.0
            key.interpolation = "step"
            curve.keys.insert(i + 1, CurveKey(key.time + hair, nxt.value, (-third, 0.0), (third, 0.0), "step", generated=True))
        return curve

    def _with_reach(self) -> "KeyCurve":
        """This curve, each span one handle of which reaches past its far end parted by a key more
        (``generated``) where its time goes slowest, so that every handle ends within its own span
        (:meth:`control_points`) and plays what it did. For an app that lets one reach that far, as
        long as time only goes on (Maya)."""
        curve = self
        for i in reversed(range(len(self.keys) - 1)):
            key, after = curve.keys[i : i + 2]
            run = after.time - key.time
            near = 1e-6 * run + ROUNDING * abs(after.time)  # as far as single precision tells
            if key.interpolation != "bezier" or key.samples or max(key.out_handle[0], -after.in_handle[0]) <= run + near:
                continue
            curve = self.copy() if curve is self else curve
            key, after = curve.keys[i : i + 2]
            first, second = key.out_handle[0] / run, 1.0 + after.in_handle[0] / run
            slow, hair = (2.0 * first - second) / (3.0 * first - 3.0 * second + 1.0), self._hair(after.time) / run
            hair = hair if hair < 0.25 else 0.01  # so short a one is of another unit, which its app draws out
            at = self._bez(0.0, first, second, 1.0, slow)
            if not hair <= at <= 1.0 - hair:  # nearer, an app takes the two for one
                slow = self.bezier_parameter(min(max(at, hair), 1.0 - hair), 0.0, first, second, 1.0)
            ends = (key.time, key.value), (after.time, after.value)
            points = [ends[0], *((t + dx, v + dy) for (t, v), (dx, dy) in zip(ends, (key.out_handle, after.in_handle))), ends[1]]
            (_p, one, two, at), (_q, three, four, _r) = self.bezier_piece(points, 0.0, slow), self.bezier_piece(points, slow, 1.0)
            away = lambda point, end: (point[0] - end[0], point[1] - end[1])  # noqa: E731
            key.out_handle, after.in_handle = away(one, ends[0]), away(four, ends[1])
            curve.keys.insert(i + 1, CurveKey(*at, away(two, at), away(three, at), generated=True))
        return curve

    def _without_reach(self) -> "KeyCurve":
        """The way back of :meth:`_with_reach`, for an app that plays a handle past its span by a law of its own (Maya):
        without each key added for one, where it still lies on the one cubic it parts as near as single precision tells (one
        a person moved, or whose neighbors they did, is theirs); and every other handle past its span as long as it plays."""
        curve, i = self.copy() if self.weighted else self, len(self.keys) - 2 if self.weighted else -1
        while i >= 0:
            key, after = curve.keys[i : i + 2]
            before = curve.keys[i - 1] if i and key.generated else None
            if key.interpolation == "bezier" and not key.samples:
                handles = self._joined(before, key, after) if before and before.interpolation == "bezier" and not before.samples else None
                if handles is not None:
                    before.out_handle, after.in_handle = handles
                    del curve.keys[i]
                    i -= 1
                else:
                    (t, v), out, into, (u, w) = curve.control_points(i)
                    key.out_handle, after.in_handle = (out[0] - t, out[1] - v), (into[0] - u, into[1] - w)
            i -= 1
        return curve

    @classmethod
    def _joined(cls, key: CurveKey, part: CurveKey, after: CurveKey) -> Optional[Tuple[Vec, Vec]]:
        """``(the handle out of *key*, the one into *after*)`` of the one cubic *part* parts, one of
        them past its span; ``None`` where it lies on none."""
        import numpy as np

        run, ends = after.time - key.time, ((key.time, key.value), (after.time, after.value))
        out, into = key.out_handle, after.in_handle
        rise = max(abs(y) for y in (out[1], into[1], part.value - key.value, part.value - after.value)) or 1.0
        held = [(part.time + dx, part.value + dy) for dx, dy in (part.in_handle, (0.0, 0.0), part.out_handle)]
        a, b, at = out[0] / run, into[0] / run, (part.time - key.time) / run
        for root in np.roots((-2.0, 3.0 * (a + b + 1.0), -6.0 * a, 3.0 * a - at)):  # where along it *part* stands, by its time
            s = float(root.real)
            if abs(root.imag) > 1e-6 or not 0.0 < s < 1.0:
                continue
            handles = (out[0] / s, out[1] / s), (into[0] / (1.0 - s), into[1] / (1.0 - s))
            over = 6.0 * s * (1.0 - s) * ((handles[0][0] - handles[1][0]) / run - 1.0)  # how far time tells one place from the next there
            if max(handles[0][0], -handles[1][0]) <= run or over <= 0.0:
                continue
            points = [ends[0], *((t + dx, v + dy) for (t, v), (dx, dy) in zip(ends, handles)), ends[1]]
            (_p, _q, two, mid), (_r, three, _s, _t) = cls.bezier_piece(points, 0.0, s), cls.bezier_piece(points, s, 1.0)
            far = [max(abs(point[side]) for point in points) for side in (0, 1)]
            near = min(2.0 * ROUNDING * (far[0] / run + far[1] / rise) / min(1.0, over), 0.01)
            if max(max(abs(x - u) / run, abs(y - w) / rise) for (x, y), (u, w) in zip(held, (two, mid, three))) <= near:
                return handles
        return None

    def _without_hairs(self) -> "KeyCurve":
        """This curve without the keys :meth:`_with_jumps` and :meth:`_with_end_slope` add a hair
        after one: each step to one that is at the next key's value still is one to that value,
        and a first key level to one that steps is that step."""
        curve = self.copy() if any(key.generated for key in self.keys) else self
        for i in range(len(curve.keys) - 3, -1, -1):
            key, hair, nxt = curve.keys[i : i + 3]
            if not hair.generated or hair.time - key.time > 2.5 * self._hair(key.time):
                continue
            near = 1e-6 * max(1.0, abs(key.value), abs(nxt.value))  # what single precision leaves of them
            if key.interpolation == hair.interpolation == "step" and abs(hair.value - nxt.value) <= near:
                key.interpolation = "stepnext"
            elif not i and hair.interpolation in ("step", "stepnext") and abs(hair.value - key.value) <= near:
                key.interpolation, key.out_handle = hair.interpolation, hair.out_handle
            else:
                continue
            del curve.keys[i + 1]
        return curve

    def _seams(self, times: "np.ndarray") -> "np.ndarray":
        """Which of *times* are where a repeat past an end jumps from the last key's value back
        to the first's: an app gives either there (Maya one, Blender the other)."""
        import numpy as np

        first, last = self.keys[0], self.keys[-1]
        period = last.time - first.time
        if period <= 0.0 or first.value == last.value:
            return np.zeros(times.shape, bool)
        laps = (times - first.time) / period
        past = (times < first.time) & (self.pre_infinity == "cycle") | (times > last.time) & (self.post_infinity == "cycle")
        return past & (np.abs(laps - np.round(laps)) * period < 1e-3)

    def _infinity(self, t: float, pre: bool) -> float:
        first, last = self.keys[0], self.keys[-1]
        mode = self.pre_infinity if pre else self.post_infinity
        end = first if pre else last
        period = last.time - first.time
        if mode == "constant" or len(self.keys) < 2 or period <= 0:
            return end.value
        if mode == "linear":
            return end.value + (t - end.time) * self._end_slope(pre)
        cycles, offset = divmod(t - first.time, period)
        if mode == "oscillate" and int(cycles) % 2:
            local = last.time - offset
        else:
            local = first.time + offset
        value = self._inside(local)
        if mode == "cycle_offset":
            value += cycles * (last.value - first.value)
        return value

    def _clamped_dt(self, moved: Sequence[int], dt: float) -> float:
        moved_set = set(moved)
        times = self.times()
        for i in moved:
            j = i - 1
            while j >= 0 and j in moved_set:
                j -= 1
            # A neighbor already nearer than TIME_EPS stops the move; the
            # limit never turns it around.
            if j >= 0 and dt < 0:
                dt = max(dt, min(0.0, times[j] - times[i] + TIME_EPS))
            j = i + 1
            while j < len(times) and j in moved_set:
                j += 1
            if j < len(times) and dt > 0:
                dt = min(dt, max(0.0, times[j] - times[i] - TIME_EPS))
        return dt

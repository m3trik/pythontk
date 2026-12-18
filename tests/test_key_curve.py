# !/usr/bin/python
# coding=utf-8
"""KeyCurve: the host-free animation curve a graph editor draws and edits.

The hosts' own evaluation pins it from their side (mayatk / blendertk
``test_sequencer`` / ``test_shot_sequencer`` compare it with ``keyframe -eval``
and ``fcurve.evaluate``); these are the analytic cases.
"""

import math
import unittest

from pythontk import CurveKey, KeyCurve, MathUtils


def _curve(weighted=False, **kw):
    """0 -> 10 over frames 0..12, slope 1 out of the first key, 0 into the last."""
    return KeyCurve(
        [
            CurveKey(0.0, 0.0, in_handle=(-1.0, -1.0), out_handle=(1.0, 1.0)),
            CurveKey(12.0, 10.0, in_handle=(-1.0, 0.0), out_handle=(1.0, 0.0)),
        ],
        weighted=weighted,
        **kw,
    )


class TestKeyCurveEvaluate(unittest.TestCase):
    def test_keys_are_sorted_on_construction(self):
        c = KeyCurve([CurveKey(5.0, 1.0), CurveKey(1.0, 2.0)])
        self.assertEqual(c.times(), [1.0, 5.0])

    def test_an_unweighted_span_is_the_hermite_of_its_slopes(self):
        """A third-of-the-span Bezier IS the cubic Hermite with those slopes:
        the vectorized ``MathUtils.evaluate_hermite`` agrees everywhere."""
        c = _curve()
        at = [0.5 * i for i in range(25)]
        ref = MathUtils.evaluate_hermite(
            [0.0, 12.0], [0.0, 10.0], [0, 1], [1.0, 0.0], [1.0, 0.0], at
        )
        for t, want in zip(at, ref):
            self.assertAlmostEqual(c.evaluate(t), float(want), places=6)

    def test_many_times_read_at_once_as_one_by_one(self):
        shapes = ("bezier", "linear", "step", "stepnext", "bezier", "bezier", "bezier")
        keys = [
            CurveKey(
                10.0 * n,
                math.sin(n) * 7,
                in_handle=(-2.0 - n, 1.5),
                out_handle=(2.0 + 3 * n, -4.0),  # the last ones reach past their span
                interpolation=shape,
                samples=[(44.0, 9.0), (47.0, -3.0)] if n == 4 else None,
            )
            for n, shape in enumerate(shapes)
        ]
        times = [-35.0, -0.5, 0.0, 3.3, 10.0, 17.25, 20.0, 29.999, 30.0, 34.0, 45.5, 52.0, 58.0, 60.0, 61.0, 133.7]
        for weighted in (False, True):
            for mode in ("constant", "linear", "cycle", "cycle_offset", "oscillate"):
                curve = KeyCurve(keys, weighted=weighted, pre_infinity=mode, post_infinity=mode)
                with self.subTest(weighted=weighted, mode=mode):
                    for t, value in zip(times, curve.values_at(times)):
                        self.assertAlmostEqual(value, curve.evaluate(t), places=9, msg=t)
        self.assertEqual(list(KeyCurve([]).values_at([1.0, 2.0])), [0.0, 0.0])

    def test_keys_evaluate_to_their_values(self):
        c = _curve()
        self.assertEqual(c.evaluate(0.0), 0.0)
        self.assertEqual(c.evaluate(12.0), 10.0)

    def test_linear_step_and_stepnext_spans(self):
        def keys(interp):
            return [CurveKey(0.0, 0.0, interpolation=interp), CurveKey(10.0, 4.0)]

        self.assertAlmostEqual(KeyCurve(keys("linear")).evaluate(2.5), 1.0)
        self.assertEqual(KeyCurve(keys("step")).evaluate(9.9), 0.0)
        self.assertEqual(KeyCurve(keys("stepnext")).evaluate(0.1), 4.0)
        self.assertEqual(KeyCurve(keys("stepnext")).evaluate(0.0), 0.0)

    def test_a_read_on_a_long_curve_searches_its_keys(self):
        """A read finds its span by a search on the keys, never a list of every
        key's time: a bake keyed on every frame of a long shot read once a
        frame had built that list each time (a production pull spent 90 of
        its seconds there)."""
        c = KeyCurve([CurveKey(float(f), float(f % 7), interpolation="linear") for f in range(2000)])

        def listed(self):
            raise AssertionError("a read listed every key's time")

        original = KeyCurve.times
        KeyCurve.times = listed
        try:
            self.assertAlmostEqual(c.evaluate(10.5), 3.5)
            self.assertEqual(c.evaluate(1999.0), 1999 % 7)
            self.assertFalse(c._holds_from(10.0))
            self.assertTrue(c._holds_from(1999.0))
        finally:
            KeyCurve.times = original

    def test_a_sampled_span_is_drawn_through_its_samples(self):
        k0 = CurveKey(0.0, 0.0, interpolation="linear", samples=[(5.0, 8.0)])
        c = KeyCurve([k0, CurveKey(10.0, 0.0)])
        self.assertAlmostEqual(c.evaluate(2.5), 4.0)
        self.assertEqual(c.segments()[0]["samples"], [(5.0, 8.0)])

    def test_weighted_handles_follow_their_length(self):
        c = KeyCurve(
            [
                CurveKey(0.0, 0.0, out_handle=(4.0, 4.0)),
                CurveKey(12.0, 0.0, in_handle=(-4.0, 4.0)),
            ]
        )
        p0, p1, p2, p3 = c.control_points(0)
        self.assertEqual((p1, p2), ((4.0, 4.0), (8.0, 4.0)))
        self.assertAlmostEqual(c.evaluate(6.0), 3.0)  # 3/4 of the handle height

    def test_an_overreaching_weighted_handle_is_pulled_back_to_the_span(self):
        c = KeyCurve(
            [
                CurveKey(0.0, 0.0, out_handle=(9.0, 3.0)),
                CurveKey(6.0, 0.0, in_handle=(-9.0, 3.0)),
            ]
        )
        _p0, p1, p2, _p3 = c.control_points(0)
        self.assertEqual((p1, p2), ((6.0, 2.0), (0.0, 2.0)), "each along itself")
        reach = KeyCurve(
            [
                CurveKey(0.0, 0.0, out_handle=(5.0, 1.0)),
                CurveKey(6.0, 0.0, in_handle=(-5.0, 1.0)),
            ]
        )
        _p0, p1, p2, _p3 = reach.control_points(0)
        self.assertEqual((p1, p2), ((5.0, 1.0), (1.0, 1.0)), "together past: kept")


class TestKeyCurveDocument(unittest.TestCase):
    """A curve as plain data: what a hand-off carries where its file states
    no keys (``HandoffManifest.KEYS``)."""

    def _authored(self, weighted=False):
        return KeyCurve(
            [
                CurveKey(1.0, 0.0, in_handle=(-1.0, 0.0), out_handle=(1.0, 2.0)),
                CurveKey(7.0, 9.0, in_handle=(-2.0, -1.0), out_handle=(3.0, 4.0), broken=True),
                CurveKey(12.0, 4.0, interpolation="step"),
                CurveKey(20.0, 6.0, interpolation="linear"),
                CurveKey(26.0, 2.0),
            ],
            weighted=weighted,
            post_infinity="cycle",
        )

    def test_a_curve_crosses_as_plain_data_and_plays_the_same(self):
        import json

        for weighted in (False, True):
            curve = self._authored(weighted)
            document = json.loads(json.dumps(curve.to_dict()))
            back = KeyCurve.from_dict(document)
            for i in range(0, 90):
                t = 0.5 + i * 0.37
                self.assertAlmostEqual(back.evaluate(t), curve.evaluate(t), places=9, msg=(weighted, t))
            self.assertEqual([k.broken for k in back.keys], [k.broken for k in curve.keys])
            self.assertEqual(back.weighted, weighted)

    def test_the_document_states_a_default_by_leaving_it_out(self):
        plain = KeyCurve([CurveKey(0.0, 0.0), CurveKey(4.0, 1.0)], weighted=False).to_dict()
        self.assertEqual(sorted(plain), ["in", "out", "times", "values"])
        self.assertEqual(KeyCurve.from_dict(plain).weighted, False)
        full = self._authored().to_dict()
        self.assertEqual(full["interpolation"], ["bezier", "bezier", "step", "linear", "bezier"])
        self.assertEqual(full["broken"], [1])
        self.assertEqual(full["post"], "cycle")

    def test_a_document_of_unequal_columns_is_refused(self):
        with self.assertRaises(ValueError):
            KeyCurve.from_dict({"times": [0, 1], "values": [0], "in": [[-1, 0]] * 2, "out": [[1, 0]] * 2})


class TestKeyCurveMappedOnto(unittest.TestCase):
    """How a curve arrived: the scale and offset that take it onto the values
    an import landed (its units, an axis it swapped), measured."""

    def test_a_value_held_at_zero_lands_at_zero(self):
        """Bug (2026-12-15): the measured offset was a stray -1e-9 where the
        source keys 0, so a telescope standing straight up at its first frame
        aimed 11 degrees off in Blender (a degenerate aim takes any sign)."""
        frames = [float(f) for f in range(19)]
        noisy = [-0.01 * self.curve.evaluate(f) + (1e-9 if f % 2 else -1e-9) for f in frames]
        scale, offset = self.curve.mapped_onto(frames, noisy)
        self.assertEqual(offset, 0.0)
        self.assertEqual(self.curve.with_values_mapped(scale, offset).keys[0].value, 0.0)
        held = KeyCurve([CurveKey(0.0, 0.0), CurveKey(18.0, 0.0)])
        self.assertEqual(held.mapped_onto(frames, [3e-9] * len(frames)), (0.0, 0.0))

    def setUp(self):
        self.curve = KeyCurve(
            [
                CurveKey(0.0, 0.0, out_handle=(1.0, 3.0)),
                CurveKey(10.0, 20.0, in_handle=(-1.0, 0.0), out_handle=(1.0, 0.0)),
                CurveKey(18.0, 5.0),
            ],
            weighted=False,
        )
        self.frames = [float(f) for f in range(0, 19)]

    def test_units_and_a_swapped_axis_are_measured(self):
        for scale, offset in ((0.01, 0.0), (-0.01, 2.5), (math.pi / 180.0, 0.0), (1.0, 0.0)):
            values = [scale * self.curve.evaluate(t) + offset for t in self.frames]
            got = self.curve.mapped_onto(self.frames, values)
            self.assertIsNotNone(got, (scale, offset))
            self.assertAlmostEqual(got[0], scale, places=9)
            self.assertAlmostEqual(got[1], offset, places=9)

    def test_values_no_scale_reproduces_are_none(self):
        other = [0.01 * self.curve.evaluate(t) + (0.001 * t * t) for t in self.frames]
        self.assertIsNone(self.curve.mapped_onto(self.frames, other))

    def test_a_held_curve_maps_onto_held_values(self):
        held = KeyCurve([CurveKey(0.0, 3.0), CurveKey(9.0, 3.0)], weighted=False)
        self.assertEqual(held.mapped_onto([0.0, 4.0, 9.0], [0.5, 0.5, 0.5]), (0.0, 0.5))
        self.assertIsNone(held.mapped_onto([0.0, 4.0, 9.0], [0.5, 0.7, 0.5]))

    def test_the_mapped_curve_plays_the_landed_values(self):
        """What a receiver writes where the measure holds: the keys, their
        handles and their samples taken through the scale and offset."""
        sampled = self.curve.copy()
        sampled.keys[1].samples = [(12.0, 15.0), (14.0, 9.0)]
        for curve in (self.curve, sampled, KeyCurve(self.curve.copy().keys, weighted=True)):
            for scale, offset in ((0.01, 0.0), (-0.01, 2.5), (0.0, 0.5)):
                mapped = curve.with_values_mapped(scale, offset)
                for t in self.frames + [3.5, 11.25, 17.9]:
                    self.assertAlmostEqual(
                        mapped.evaluate(t), scale * curve.evaluate(t) + offset, places=9
                    )
                self.assertEqual(mapped.times(), curve.times())
        self.assertEqual(self.curve.keys[1].value, 20.0)  # the source is unchanged


    def test_a_moving_curve_never_maps_onto_held_values(self):
        """Scale 0 would hold any curve at any value: a move the values do not
        make is no landing of this curve."""
        held = [0.25] * len(self.frames)
        self.assertIsNone(self.curve.mapped_onto(self.frames, held))


class TestKeyCurveFit(unittest.TestCase):
    """Samples put back as the keys they were sampled from (``KeyCurve.fit``):
    what a receiver writes where a landed channel is no one curve mapped."""

    def setUp(self):
        self.source = KeyCurve(
            [
                CurveKey(1.0, 0.0),
                CurveKey(12.0, 0.0, interpolation="step"),
                CurveKey(90.0, -6.5, in_handle=(-1.0, 1.5), out_handle=(1.0, -4.0), broken=True),
                CurveKey(110.0, -3.0, in_handle=(-1.0, 0.25), out_handle=(1.0, 0.25), interpolation="linear"),
                CurveKey(118.0, 2.0),
            ],
            weighted=False,
        )
        self.frames = [float(f) for f in range(1, 119)]
        self.values = [0.01 * self.source.evaluate(t) for t in self.frames]

    def test_samples_refit_at_their_keys_play_the_curve(self):
        fitted = KeyCurve.fit(self.frames, self.values, self.source.times(), held=[12.0])
        self.assertEqual(fitted.times(), self.source.times())
        # The first span is flat: a line or a cubic, it plays the same.
        self.assertEqual([k.interpolation for k in fitted.keys][1:4], ["step", "bezier", "linear"])
        for t in self.frames + [5.5, 50.25, 89.5, 100.5, 117.5]:
            self.assertAlmostEqual(fitted.evaluate(t), 0.01 * self.source.evaluate(t), places=6)

    def test_a_span_no_cubic_holds_is_cut_within_the_bound(self):
        frames = [float(f) for f in range(0, 101)]
        values = [math.sin(f * 0.2) for f in frames]
        fitted = KeyCurve.fit(frames, values, [0.0, 100.0], max_error=1e-3)
        self.assertGreater(len(fitted), 2)
        self.assertIn(0.0, fitted.times())
        self.assertIn(100.0, fitted.times())
        self.assertLessEqual(max(abs(fitted.evaluate(t) - v) for t, v in zip(frames, values)), 1e-3)

    def test_a_held_key_steps_only_where_the_samples_hold(self):
        """*held* is what the source says; a channel that moves there anyway
        (a composed axis, a second motion) is fitted, never frozen."""
        moving = [v + 0.05 * math.sin(t * 0.3) for t, v in zip(self.frames, self.values)]
        fitted = KeyCurve.fit(self.frames, moving, self.source.times(), held=[12.0])
        self.assertNotEqual(fitted.keys[fitted.index_at(12.0)].interpolation, "step")
        self.assertLessEqual(
            max(abs(fitted.evaluate(t) - v) for t, v in zip(self.frames, moving)), 1e-4
        )

    def test_a_key_between_samples_lands_on_the_nearest(self):
        fitted = KeyCurve.fit(self.frames, self.values, [1.0, 12.4, 118.0])
        self.assertIn(12.0, fitted.times())


class TestKeyCurveLand(unittest.TestCase):
    """One family's curves put back on what an import landed per frame."""

    frames = [float(f) for f in range(0, 25)]

    def setUp(self):
        self.x = KeyCurve(
            [
                CurveKey(0.0, 0.0, in_handle=(-1.0, 0.0), out_handle=(4.0, 3.0)),
                CurveKey(12.0, 5.0, in_handle=(-2.0, 1.0), out_handle=(3.0, -1.0), broken=True),
                CurveKey(24.0, 1.0, in_handle=(-4.0, 0.0), out_handle=(1.0, 0.0)),
            ]
        )
        self.y = KeyCurve([CurveKey(0.0, 2.0), CurveKey(6.0, 2.0, interpolation="step"), CurveKey(18.0, -3.0)])
        self.written = {}

    def write(self, index, curve):
        self.written[index] = curve
        return True

    def played(self, curve, scale=1.0, offset=0.0):
        return [scale * curve.evaluate(f) + offset for f in self.frames]

    def test_each_channel_takes_the_curve_it_plays_axes_swapped_and_scaled(self):
        """A unit change and an axis swap are measured, never assumed: the
        channels land Y's and X's keys, tangents and step, mapped."""
        channels = [
            (0, True, self.frames, self.played(self.y, -0.01)),
            (1, True, self.frames, self.played(self.x, 0.01)),
        ]
        self.assertEqual(KeyCurve.land([(0, self.x), (1, self.y)], channels, self.write), ["keys", "keys"])
        self.assertEqual(self.written[0].times(), self.y.times())
        self.assertEqual(self.written[0].keys[1].interpolation, "step")
        self.assertAlmostEqual(self.written[1].evaluate(13.5), 0.01 * self.x.evaluate(13.5), places=9)
        self.assertTrue(self.written[1].keys[1].broken)

    def test_a_held_curve_lands_once_its_own_axis_first(self):
        held = KeyCurve([CurveKey(0.0, 1.0), CurveKey(24.0, 1.0)])
        still = [1.0] * len(self.frames)
        channels = [(0, True, self.frames, still), (2, True, self.frames, still)]
        self.assertEqual(KeyCurve.land([(2, held)], channels, self.write), ["", "keys"])

    def test_a_composed_channel_that_holds_is_keyed_with_its_family(self):
        """Bug (2026-12-15): a bone turned about one axis lands as a quaternion
        whose two other parts hold; they kept the import's key per frame."""
        landed = KeyCurve.land([(2, self.x)], [(1, False, self.frames, [0.5] * len(self.frames))], self.write)
        self.assertEqual(landed, ["refit"])
        self.assertEqual(self.written[0].times(), self.x.times())

    def test_a_curve_still_within_32_bits_holds(self):
        """Bug (2026-12-15): a file's still scale, stored 100 then 99.99999 (a
        32-bit step), was taken for a curve that moves, so it landed on no
        held channel and each kept the import's key per frame."""
        noisy = [KeyCurve([CurveKey(0.0, 100.0), CurveKey(24.0, 100.0 - 1e-5)]) for _axis in range(3)]
        still = [1.0 - 2e-7 * (f % 2) for f in range(len(self.frames))]
        channels = [(axis, True, self.frames, still) for axis in range(3)]
        landed = KeyCurve.land(list(enumerate(noisy)), channels, self.write)
        self.assertEqual(landed, ["keys"] * 3)
        self.assertEqual(self.written[1].times(), [0.0, 24.0])

    def test_a_composed_channel_is_refit_at_the_familys_keys_stepping_where_all_step(self):
        """No one curve plays a channel the import mixed from two: it is fit
        at every key of the family, and steps only where all of them hold."""
        a = KeyCurve(
            [CurveKey(0.0, 0.0, out_handle=(1.0, 0.5)), CurveKey(12.0, 5.0, interpolation="step"), CurveKey(24.0, 1.0)],
            weighted=False,
        )
        b = KeyCurve([CurveKey(0.0, 2.0), CurveKey(6.0, -1.0), CurveKey(12.0, 3.0, interpolation="step"), CurveKey(24.0, 0.0)], weighted=False)
        mixed = [x + y for x, y in zip(self.played(a), self.played(b))]
        landed = KeyCurve.land([(0, a), (1, b)], [(0, False, self.frames, mixed)], self.write)
        self.assertEqual(landed, ["refit"])
        fitted = self.written[0]
        self.assertEqual(fitted.times(), [0.0, 6.0, 12.0, 24.0])
        self.assertEqual([k.interpolation for k in fitted.keys][:3], ["bezier", "bezier", "step"])
        self.assertTrue(all(abs(fitted.evaluate(f) - v) < 1e-6 for f, v in zip(self.frames, mixed)))

    def test_a_curve_the_host_cannot_state_is_refit(self):
        landed = KeyCurve.land(
            [(0, self.x)], [(0, True, self.frames, self.played(self.x))], lambda i, c: c.weighted is False
        )
        self.assertEqual(landed, ["refit"])


class TestKeyCurveInfinity(unittest.TestCase):
    def _ramp(self, mode):
        return KeyCurve(
            [
                CurveKey(0.0, 0.0, interpolation="linear"),
                CurveKey(10.0, 5.0, in_handle=(-1.0, -0.5), out_handle=(1.0, 0.5)),
            ],
            pre_infinity=mode,
            post_infinity=mode,
        )

    def test_constant_holds_the_end_values(self):
        c = self._ramp("constant")
        self.assertEqual((c.evaluate(-5.0), c.evaluate(30.0)), (0.0, 5.0))

    def test_linear_continues_the_end_slopes(self):
        c = self._ramp("linear")
        self.assertAlmostEqual(c.evaluate(-4.0), -2.0)  # the linear span's slope
        self.assertAlmostEqual(c.evaluate(14.0), 7.0)  # the last key's handle

    def test_cycle_repeats_the_curve(self):
        c = self._ramp("cycle")
        self.assertAlmostEqual(c.evaluate(12.0), c.evaluate(2.0))
        self.assertAlmostEqual(c.evaluate(-8.0), c.evaluate(2.0))

    def test_cycle_offset_stacks_each_repeat(self):
        c = self._ramp("cycle_offset")
        self.assertAlmostEqual(c.evaluate(12.0), c.evaluate(2.0) + 5.0)
        self.assertAlmostEqual(c.evaluate(-8.0), c.evaluate(2.0) - 5.0)

    def test_oscillate_plays_every_other_repeat_backwards(self):
        c = self._ramp("oscillate")
        self.assertAlmostEqual(c.evaluate(12.0), c.evaluate(8.0))
        self.assertAlmostEqual(c.evaluate(22.0), c.evaluate(2.0))

    def test_linear_off_a_degenerate_end_continues_flat(self):
        """Bug (review 2026-10-12): two keys on one frame divided by zero, and
        a vertical end handle extended at 1e6 per frame (the stand-in slope a
        control point uses); Blender holds both ends flat."""
        stacked = KeyCurve(
            [
                CurveKey(0.0, 0.0, interpolation="linear"),
                CurveKey(0.0, 1.0),
                CurveKey(10.0, 5.0),
            ],
            pre_infinity="linear",
        )
        self.assertEqual(stacked.evaluate(-1.0), 0.0)
        vertical = KeyCurve(
            [CurveKey(0.0, 0.0), CurveKey(10.0, 5.0, out_handle=(0.0, 2.0))],
            post_infinity="linear",
        )
        self.assertEqual(vertical.evaluate(20.0), 5.0)

    def test_unknown_modes_are_refused(self):
        with self.assertRaises(ValueError):
            KeyCurve([], post_infinity="bounce")
        with self.assertRaises(ValueError):
            CurveKey(0.0, 0.0, interpolation="smooth")


class TestKeyCurveBoundsAndPreview(unittest.TestCase):
    def test_bounds_take_in_an_overshoot(self):
        c = KeyCurve(
            [
                CurveKey(0.0, 0.0, out_handle=(3.0, 9.0)),
                CurveKey(10.0, 0.0, in_handle=(-3.0, 9.0)),
            ]
        )
        lo, hi = c.value_bounds()
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 6.75)  # 3/4 of 9 at the midpoint
        self.assertEqual(c.value_bounds(handles=True)[1], 9.0)

    def test_bounds_past_the_keys_take_in_every_repeat(self):
        """Bug (review 2026-10-12): outside the keys the bounds read only the
        window's two ends, so a repeating curve framed past its keys (the
        graph editor's fit) read one value: a 0 -> 10 -> 0 tent cycled over
        12..18 read (4, 4) where it peaks at 10 (frame 15)."""
        keys = [
            CurveKey(0.0, 0.0, interpolation="linear"),
            CurveKey(5.0, 10.0, interpolation="linear"),
            CurveKey(10.0, 0.0),
        ]
        for mode in ("cycle", "oscillate"):
            tent = KeyCurve(keys, pre_infinity=mode, post_infinity=mode)
            self.assertEqual(tent.value_bounds(12.0, 18.0), (4.0, 10.0), mode)
            self.assertEqual(tent.value_bounds(-8.0, -2.0), (4.0, 10.0), mode)
            self.assertEqual(tent.value_bounds(103.0, 104.0), (6.0, 8.0), mode)
            self.assertEqual(tent.value_bounds(-100.0, 100.0), (0.0, 10.0), mode)
        ramp = KeyCurve(
            [CurveKey(0.0, 0.0, interpolation="linear"), CurveKey(10.0, 5.0)],
            pre_infinity="cycle_offset",
            post_infinity="cycle_offset",
        )
        self.assertEqual(ramp.value_bounds(-25.0, 32.0), (-12.5, 16.0))
        self.assertEqual(ramp.value_bounds(12.0, 18.0), (6.0, 9.0))

    def test_normalization_maps_onto_minus_one_one(self):
        c = _curve()
        offset, scale = c.normalization()
        lo, hi = c.value_bounds()
        self.assertAlmostEqual((lo - offset) * scale, -1.0)
        self.assertAlmostEqual((hi - offset) * scale, 1.0)
        flat = KeyCurve([CurveKey(0.0, 3.0), CurveKey(5.0, 3.0)])
        self.assertEqual(flat.normalization(), (3.0, 1.0))

    def test_preview_windows_the_keys_with_a_bounding_key_each_side(self):
        c = KeyCurve([CurveKey(float(t), float(t)) for t in range(0, 50, 10)])
        p = c.to_preview(15.0, 25.0, hidden_times=[20.0])
        self.assertEqual([k[0] for k in p["keys"]], [10.0, 20.0, 30.0])
        self.assertEqual(p["hidden"], [False, True, False])
        self.assertEqual(len(p["segments"]), 2)
        self.assertIsNone(c.to_preview(100.0, 120.0))
        crossing = c.to_preview(12.0, 18.0)
        self.assertEqual([k[0] for k in crossing["keys"]], [10.0, 20.0])

    def test_only_bezier_spans_carry_control_points(self):
        c = KeyCurve(
            [
                CurveKey(0.0, 0.0, interpolation="step"),
                CurveKey(5.0, 1.0),
                CurveKey(10.0, 0.0),
            ]
        )
        segs = c.segments()
        self.assertEqual(
            [(s["out_type"], s["cp1"] is None) for s in segs],
            [("step", True), ("bezier", False)],
        )


class TestKeyCurveEdits(unittest.TestCase):
    def _three(self, weighted=True):
        return KeyCurve(
            [
                CurveKey(0.0, 0.0, out_handle=(2.0, 0.0)),
                CurveKey(10.0, 5.0, in_handle=(-2.0, -1.0), out_handle=(4.0, 2.0)),
                CurveKey(20.0, 0.0, in_handle=(-2.0, 0.0)),
            ],
            weighted=weighted,
        )

    def test_a_move_returns_a_new_curve(self):
        c = self._three()
        moved = c.with_keys_moved([1], dt=2.0, dv=1.0)
        self.assertEqual((moved.keys[1].time, moved.keys[1].value), (12.0, 6.0))
        self.assertEqual(c.keys[1].time, 10.0, "the original is untouched")

    def test_a_move_never_crosses_an_unmoved_key(self):
        moved = self._three().with_keys_moved([1], dt=50.0)
        self.assertLess(moved.keys[1].time, 20.0)
        self.assertEqual(moved.times(), sorted(moved.times()))
        together = self._three().with_keys_moved([1, 2], dt=50.0)
        self.assertEqual(together.times(), [0.0, 60.0, 70.0])

    def test_a_move_against_a_crowding_key_never_reverses(self):
        """Bug (review 2026-10-12): a neighbor already nearer than the key
        tolerance turned the clamp's limit past zero, so a drag LEFT moved
        the key right (0.0005 -> 0.001)."""
        crowded = KeyCurve([CurveKey(0.0, 0.0), CurveKey(0.0005, 1.0)])
        self.assertEqual(crowded.with_keys_moved([1], dt=-1.0).times(), [0.0, 0.0005])
        self.assertEqual(crowded.with_keys_moved([0], dt=1.0).times(), [0.0, 0.0005])

    def test_a_unified_weighted_key_swings_its_partner_keeping_its_length(self):
        c = self._three().with_handle(1, "out", (3.0, 3.0))
        ix, iy = c.keys[1].in_handle
        self.assertAlmostEqual(math.hypot(ix, iy), math.hypot(2.0, 1.0))
        self.assertAlmostEqual(iy / ix, 1.0)

    def test_an_unweighted_partner_keeps_its_time_offset(self):
        c = self._three(weighted=False).with_handle(1, "out", (1.0, 3.0))
        self.assertEqual(c.keys[1].in_handle, (-2.0, -6.0))

    def test_a_broken_key_leaves_its_partner(self):
        c = self._three()
        c.keys[1].broken = True
        out = c.with_handle(1, "out", (3.0, 3.0))
        self.assertEqual(out.keys[1].in_handle, (-2.0, -1.0))
        forced = self._three().with_handle(1, "out", (3.0, 3.0), unify=False)
        self.assertEqual(forced.keys[1].in_handle, (-2.0, -1.0))

    def test_a_handle_cannot_point_across_its_key(self):
        c = self._three().with_handle(1, "out", (-3.0, 1.0), unify=False)
        self.assertEqual(c.keys[1].out_handle, (0.0, 1.0))

    def test_a_copy_is_whole_and_its_own(self):
        source = KeyCurve(
            [
                CurveKey(1.0, 2.0, samples=[(2.0, 3.0), (3.0, 1.0)]),
                CurveKey(5.0, 4.0, (-2.0, 1.0), (2.0, -1.0), "step", "auto", "flat", True, True, True),
            ],
            "node", "label", "#112233", False, "cycle", "linear",
        )
        twin = source.copy()
        self.assertEqual(twin, source)
        twin.keys[0].samples.append((4.0, 9.0))
        twin.keys[1].value, twin.keys[1].out_handle = 9.0, (1.0, 1.0)
        twin.keys.append(CurveKey(9.0, 0.0))
        twin.label = "other"
        self.assertEqual(source.keys[0].samples, [(2.0, 3.0), (3.0, 1.0)])
        self.assertEqual((source.keys[1].value, source.keys[1].out_handle), (4.0, (2.0, -1.0)))
        self.assertEqual((len(source.keys), source.label), (2, "label"))

    def test_infinity_edit(self):
        c = self._three().with_infinity(post="cycle")
        self.assertEqual((c.pre_infinity, c.post_infinity), ("constant", "cycle"))


if __name__ == "__main__":
    unittest.main()

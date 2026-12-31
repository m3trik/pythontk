# !/usr/bin/python
# coding=utf-8
"""KeyCurve: the host-free animation curve a graph editor draws and edits.

The hosts' own evaluation pins it from their side (mayatk / blendertk
``test_sequencer`` / ``test_shot_sequencer`` compare it with ``keyframe -eval``
and ``fcurve.evaluate``); these are the analytic cases.
"""

import math
import random
import unittest
from dataclasses import replace

import numpy as np

from pythontk import CurveKey, KeyCurve, MathUtils
from pythontk.math_utils.key_curve import INFINITY_MODES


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

    def test_whose_key_it_is_crosses_with_it(self):
        """A breakdown, and a key a tool had to add: a key all the same, which plays as any."""
        curve = KeyCurve([CurveKey(0.0, 0.0), CurveKey(4.0, 1.0, breakdown=True), CurveKey(6.0, 2.0, generated=True), CurveKey(9.0, 0.0)], weighted=False)
        said = curve.to_dict()
        self.assertEqual((said["breakdown"], said["generated"]), ([1], [2]))
        back = KeyCurve.from_dict(said)
        self.assertEqual([(key.breakdown, key.generated) for key in back.keys], [(False, False), (True, False), (False, True), (False, False)])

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

    def test_a_change_of_unit_is_exact_however_the_values_were_held(self):
        """Bug, fixed 2026-12-30: a unit measured on values of single precision was a step off, and with it
        every key: 90 degrees came home from Blender as 90.000008."""
        for scale in (1.0, 0.01, 100.0, -0.01, math.degrees(1.0), math.radians(1.0), 2.54):
            held = [float(np.float32(np.float32(scale) * np.float32(self.curve.evaluate(t)))) for t in self.frames]
            got, offset = self.curve.mapped_onto(self.frames, held)
            self.assertEqual(offset, 0.0)
            if scale == 2.54:  # no unit it knows: as measured
                self.assertAlmostEqual(got, scale, places=6)
            else:
                self.assertEqual(got, scale)
        self.assertNotEqual(self.curve.mapped_onto(self.frames, [1.0001 * self.curve.evaluate(t) for t in self.frames])[0], 1.0)

    def test_values_no_scale_reproduces_are_none(self):
        other = [0.01 * self.curve.evaluate(t) + (0.001 * t * t) for t in self.frames]
        self.assertIsNone(self.curve.mapped_onto(self.frames, other))

    def test_a_value_that_is_no_number_is_none(self):
        """Bug, fixed 2026-12-24: one landed nan gave a scale of nan, which passed every check."""
        for bad in (math.nan, math.inf):
            values = [bad, *(0.01 * self.curve.evaluate(t) for t in self.frames[1:])]
            self.assertIsNone(self.curve.mapped_onto(self.frames, values))

    def test_it_plays_by_the_time_another_gives(self):
        warp = KeyCurve([CurveKey(0.0, 0.0, interpolation="linear"), CurveKey(6.0, 12.0, interpolation="linear"), CurveKey(18.0, 18.0)], weighted=False)
        played = self.curve.retimed(warp)
        self.assertEqual(played.times(), self.frames)
        for t in self.frames:
            self.assertAlmostEqual(played.evaluate(t), self.curve.evaluate(warp.evaluate(t)), 9)
        around = self.curve.with_infinity("cycle", "cycle").retimed(warp.with_infinity(post="cycle_offset"), over=(-4.0, 40.0))
        self.assertEqual((around.times()[0], around.times()[-1]), (-4.0, 40.0))
        self.assertAlmostEqual(around.evaluate(23.0), self.curve.evaluate(10.0), 9)
        steps = KeyCurve([CurveKey(0.0, 1.0, interpolation="step"), CurveKey(12.0, 5.0)], weighted=False).retimed(warp)
        self.assertEqual([steps.evaluate(t) for t in (5.5, 6.0)], [1.0, 5.0])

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


class TestKeyCurveOnWholeNumbers(unittest.TestCase):
    """A curve on a number an app rounds (an image's, a count's) fit no other by scale and
    offset, so its keys were made anew at each step it plays. Added: 2026-12-23"""

    FRAMES = range(1, 12)

    def _ramp(self, first, last):
        return KeyCurve([CurveKey(1, float(first), interpolation="linear"), CurveKey(11, float(last), interpolation="linear")])

    def _keys(self, curve, values):
        moved = next(curve.on_whole_numbers(self.FRAMES, values), None)
        return None if moved is None else [key.value for key in moved.keys]

    def _rounded(self, curve, by=0.0):
        return [math.floor(curve.evaluate(frame) + by + 0.5) for frame in self.FRAMES]

    def test_one_that_plays_the_numbers_is_left_as_it_is(self):
        ramp = self._ramp(1, 5)
        self.assertEqual(self._keys(ramp, self._rounded(ramp)), [1.0, 5.0])

    def test_one_that_counts_from_elsewhere_moves_by_whole_numbers(self):
        self.assertEqual(self._keys(self._ramp(1, 7), self._rounded(self._ramp(2, 8))), [2.0, 8.0])

    def test_one_an_app_cuts_moves_by_a_half(self):
        ramp = self._ramp(1, 7)
        cut = [math.floor(ramp.evaluate(frame)) for frame in self.FRAMES]
        self.assertEqual(self._keys(ramp, cut), [0.5, 6.5])

    def test_numbers_no_one_amount_gives_are_none(self):
        self.assertIsNone(self._keys(self._ramp(1, 5), [1, 9, 1, 9, 1, 9, 1, 9, 1, 9, 1]))
        self.assertIsNone(self._keys(self._ramp(1, 5), []))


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
        # The keys asked for are a person's; each more it took says a tool made it.
        self.assertEqual([key.time for key in fitted.keys if not key.generated], [0.0, 100.0])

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


class TestKeyCurveWithoutSamples(unittest.TestCase):
    def test_an_eased_span_plays_by_keys_and_the_rest_is_as_it_was(self):
        bounce = [(t / 4.0, abs(math.cos(t / 4.0)) * 3.0) for t in range(41, 80)]
        keys = [CurveKey(0.0, 1.0, out_handle=(4.0, 2.0)), CurveKey(10.0, 3.0, in_handle=(-2.0, 1.0), interpolation="linear", samples=bounce), CurveKey(20.0, 5.0, out_handle=(3.0, 0.0)), CurveKey(30.0, 0.0)]
        eased = KeyCurve(keys, pre_infinity="linear", post_infinity="cycle")
        played = eased.without_samples()
        self.assertFalse(any(key.samples for key in played.keys))
        self.assertEqual([key.time for key in played.keys if not key.generated], [0.0, 10.0, 20.0, 30.0])
        for frame in range(31):
            self.assertAlmostEqual(played.evaluate(frame), eased.evaluate(frame), delta=2e-3)
        for time in (2.3, 7.9, 24.4):  # the spans no sample drew, between frames too
            self.assertAlmostEqual(played.evaluate(time), eased.evaluate(time), places=9)
        self.assertEqual((played.pre_infinity, played.post_infinity), ("linear", "cycle"))
        self.assertIsNotNone(eased.keys[1].samples)  # which is unchanged
        plain = KeyCurve([CurveKey(0.0, 0.0), CurveKey(5.0, 1.0)])
        self.assertIs(plain.without_samples(), plain)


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

    def test_an_end_that_goes_by_its_tangent(self):
        """A host's rule: past an end a line follows that key's own tangent, whatever its kind."""
        keys = [CurveKey(0, 0.0, (-1.0, -2.0), interpolation="step"), CurveKey(10, 5.0, interpolation="linear"), CurveKey(20, 9.0, interpolation="linear")]
        curve = KeyCurve(keys, pre_infinity="linear", post_infinity="linear", ends_by_tangent=True)
        self.assertEqual((curve.evaluate(-3), curve.evaluate(30)), (-6.0, 9.0))
        self.assertEqual(curve.reach(), (-math.inf, 9.0))
        back = KeyCurve.from_dict(curve.to_dict())
        self.assertEqual((back.evaluate(-3), back.evaluate(30)), (-6.0, 9.0))
        self.assertNotIn("ends_by_tangent", KeyCurve(keys).to_dict())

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

    def test_linear_off_a_sampled_end_continues_its_handle(self):
        """An eased span (no cubic: samples) is extended by its key's handle, not along the line to
        the next key."""
        eased = CurveKey(0.0, 0.0, in_handle=(-1.0, -3.0), interpolation="linear", samples=[(5.0, 4.0)])
        curve = KeyCurve([eased, CurveKey(10.0, 5.0)], pre_infinity="linear")
        self.assertAlmostEqual(curve.evaluate(-2.0), -6.0)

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



class TestKeyCurveGap(unittest.TestCase):
    """How far a curve plays from the one it was, at any time, against dense readings of both."""

    def _hill(self, **kw):
        return KeyCurve([CurveKey(0, 0.0), CurveKey(10, 4.0), CurveKey(20, 0.0)], weighted=False, **kw)

    def _reads(self, gap, was, now, start, end):
        """*gap* is what the curves play at its time, and nowhere are they farther apart."""
        at = np.linspace(start, end, 1201)
        apart = np.abs(now.values_at(at) - was.values_at(at)).max()
        self.assertLessEqual(apart, gap.distance + 1e-4)
        beside = [abs(now.evaluate(gap.time + d) - was.evaluate(gap.time + d)) for d in (-1e-7, 0, 1e-7)]
        self.assertLess(min(abs(b - gap.distance) for b in beside), 1e-4)

    def test_a_curve_plays_as_itself(self):
        gap = self._hill().gap_from(self._hill())
        self.assertEqual((gap.distance, gap.cause), (0.0, ""))

    def test_a_tangent_is_found_between_the_frames_where_it_shows_most(self):
        """A slope off by 3 on a span of 10 is a cubic whose farthest point is a third of the way in."""
        was, now = self._hill(), self._hill().with_handle(1, "out", (1.0, 3.0), unify=False)
        gap = now.gap_from(was)
        self.assertAlmostEqual(gap.time, 10 + 10 / 3)
        self.assertAlmostEqual(gap.distance, 3 * 10 * 4 / 27)
        self.assertEqual(gap.cause, "the out tangent of key 10")

    def test_what_is_at_fault_is_named(self):
        was = self._hill()
        self.assertEqual(was.with_keys_moved([1], 0, 1).gap_from(was).cause, "the value of key 10")
        below = was.with_keys_moved([1], 0, -9)
        self.assertEqual(below.with_keys_moved([1], 0, -1).gap_from(below).cause, "the value of key 10")
        self.assertEqual(was.with_keys_moved([1], 2, 0).gap_from(was).cause, "key 10 is at 12")
        self.assertEqual(was.with_handle(1, "in", (-1.0, 2.0), unify=False).gap_from(was).cause, "the in tangent of key 10")
        gone = KeyCurve([was.keys[0], was.keys[2]], weighted=False)
        self.assertEqual(gone.gap_from(was).cause, "key 10 is gone")
        self.assertEqual(was.gap_from(gone).cause, "the key added at 10")
        self.assertEqual(KeyCurve([], weighted=False).gap_from(was).cause, "it has no keys")
        held = was.copy()
        held.keys[0].interpolation = "step"
        self.assertEqual(held.gap_from(was).cause, "the span after key 0 is step, where it was bezier")
        cycled = was.with_infinity(post="cycle")
        self.assertEqual(cycled.gap_from(was, end=35).cause, "after its last key it is cycle, where it was constant")
        for ends in ((-10, 5), (30, 5)):  # beyond the original's own keys
            more = KeyCurve([*was.copy().keys, CurveKey(ends[0], ends[1])], weighted=False)
            self.assertEqual(more.gap_from(was).cause, f"the key added at {ends[0]}")

    def test_all_time_is_what_no_window_means(self):
        """What a curve does past its ends is over a run of its keys there."""
        was = self._hill()
        for side, frame in (("pre", -3.333), ("post", 23.333)):
            for mode in ("cycle", "cycle_offset", "oscillate"):
                gap = was.with_infinity(**{side: mode}).gap_from(was)
                self.assertGreater(gap.distance, 1, (side, mode))
                self.assertIn(f"it is {mode}, where it was constant", gap.cause)
        # Two that go on alike, from tangents that are not: nothing between the keys shows it.
        was = was.with_infinity(post="linear")
        gap = was.with_handle(2, "out", (1.0, 0.5), unify=False).gap_from(was)
        slope = was.keys[2].out_handle[1] / was.keys[2].out_handle[0]
        self.assertAlmostEqual(gap.distance, 20 * abs(0.5 - slope))
        self.assertEqual((gap.time, gap.cause), (40, "the out tangent of key 20"))
        raised = was.with_keys_moved([2], 0, 3)
        self.assertEqual(raised.gap_from(was, 30, 31).cause, "the value of key 20")

    def test_a_step_moved_by_less_than_a_frame_is_seen(self):
        """No reading at whole frames shows it."""
        was = KeyCurve([CurveKey(0, 0.0, interpolation="step"), CurveKey(5, 1.0, interpolation="step"), CurveKey(9, 1.0)])
        now = was.with_keys_moved([1], 0.4, 0)
        self.assertEqual(float(np.abs(now.values_at(range(10)) - was.values_at(range(10))).sum()), 1.0)
        late = was.with_keys_moved([1], -0.4, 0)
        self.assertFalse((late.values_at(range(10)) - was.values_at(range(10))).any())
        for moved in (now, late):
            self.assertEqual(moved.gap_from(was).distance, 1.0)

    def test_a_key_shown_for_an_instant_counts(self):
        """The last key after a step: no span plays its value, and it is there at its own frame."""
        was = KeyCurve([CurveKey(0, 0.0, interpolation="step"), CurveKey(5, 1.0)])
        gap = was.with_keys_moved([1], 0, 2).gap_from(was)
        self.assertEqual((gap.distance, gap.time, gap.cause), (2.0, 5.0, "the value of key 5"))

    def test_the_farther_of_two_hills_is_found_though_the_first_nearly_reaches_it(self):
        """The second peaks at 1.00038 away from its middle, the first at 1 in it."""
        third = 10 / 3
        was = KeyCurve([CurveKey(t, 0.0, (-third, 0), (third, 0)) for t in (0, 10, 20)])
        now = was.with_handle(0, "out", (3, 4 / 3), unify=False).with_handle(1, "in", (-3, 4 / 3), unify=False)
        now = now.with_handle(1, "out", (9, 2.2), unify=False).with_handle(2, "in", (-0.5, 0.1), unify=False)
        gap = now.gap_from(was)
        self.assertAlmostEqual(gap.distance, 1.00038, 5)
        self.assertAlmostEqual(gap.time, 16.58, 2)

    def test_the_window_is_kept(self):
        was = self._hill()
        now = was.with_handle(1, "out", (1.0, 3.0), unify=False)
        self.assertEqual(now.gap_from(was, 0, 10).distance, 0)
        self.assertAlmostEqual(now.gap_from(was, 0, 11).time, 11)

    def test_a_key_of_no_finite_number_is_the_farthest(self):
        gap = self._hill().with_keys_moved([1], 0, math.nan).gap_from(self._hill())
        self.assertEqual(gap.distance, math.inf)
        self.assertEqual(gap.cause, "its key at 10 holds no finite number")
        sampled = self._hill()
        sampled.keys[1].samples = [(15.0, math.nan)]
        gap = sampled.gap_from(self._hill())
        self.assertEqual((gap.distance, gap.cause), (math.inf, "its key at 10 holds no finite number"))

    def test_any_two_curves_against_dense_readings(self):
        """Weighted handles of any length, steps, samples and every infinity, a span long and more past the
        keys on both sides."""
        rnd = random.Random(5)
        shapes = ["bezier"] * 4 + ["linear", "step", "stepnext"]

        def curve(weighted):
            keys, t = [], rnd.uniform(-3, 3)
            for _ in range(rnd.randint(1, 4)):
                long = rnd.uniform(0.1, 6) if weighted else 1
                into, out = (-long, rnd.uniform(-5, 5)), (rnd.uniform(0, 6) if weighted else 1, rnd.uniform(-5, 5))
                keys.append(CurveKey(t, rnd.uniform(-5, 5), into, out, rnd.choice(shapes)))
                t += rnd.uniform(1, 8)
            if len(keys) > 2 and rnd.random() < 0.3:
                a, b = keys[:2]
                a.samples = [(a.time + (b.time - a.time) * f, rnd.uniform(-5, 5)) for f in (0.2, 0.6)]
            ends = dict(pre_infinity=rnd.choice(INFINITY_MODES), post_infinity=rnd.choice(INFINITY_MODES))
            return KeyCurve(keys, weighted=weighted, **ends)

        for n in range(20):
            was, now = curve(n % 3 > 0), curve(n % 2 > 0)
            times = was.times() + now.times()
            start, end = min(times) - 5, max(times) + 5
            with self.subTest(n=n):
                self._reads(now.gap_from(was, start, end), was, now, start, end)


class TestKeyCurveChanges(unittest.TestCase):
    """What was authored: each thing a key says, changed alone, is told alone."""

    def _curve(self, **kw):
        keys = [
            CurveKey(0, 0.0, out_handle=(2.0, 1.0), in_type="auto", out_type="auto"),
            CurveKey(10, 4.0, (-3.0, -1.0), (3.0, 1.0), in_type="auto", out_type="auto"),
            CurveKey(20, 0.0, in_handle=(-2.0, 1.0), in_type="auto", out_type="auto"),
        ]
        return KeyCurve(keys, **kw)

    def _said(self, now, was=None, tolerance=1e-4):
        return [str(change) for change in now.changes_from(self._curve() if was is None else was, tolerance)]

    def test_untouched_is_nothing(self):
        self.assertEqual(self._said(self._curve()), [])

    def test_each_thing_a_key_says_is_told_alone(self):
        for field, value, said in (
            ("time", 11.0, "key 10 is at 11"),
            ("value", 5.0, "key 10 is 5, where it was 4"),
            ("in_handle", (-3.0, -2.0), "the in tangent of key 10 changed"),
            ("out_handle", (6.0, 2.0), "the out tangent of key 10 changed"),  # its length alone
            ("in_type", "flat", "the in tangent of key 10 is flat, where it was auto"),
            ("out_type", "flat", "the out tangent of key 10 is flat, where it was auto"),
            ("interpolation", "step", "the span after key 10 is step, where it was bezier"),
            ("samples", [(15.0, 9.0)], "the span after key 10 plays otherwise"),
            ("broken", True, "the tangents of key 10 are broken"),
            ("breakdown", True, "key 10 is a breakdown"),
        ):
            with self.subTest(field=field):
                now = self._curve()
                setattr(now.keys[1], field, value)
                self.assertEqual(self._said(now), [said])
        now = self._curve()  # samples follow the keys they lie between
        now.keys[1].value, now.keys[1].samples = 5.0, [(15.0, 9.0)]
        self.assertEqual(self._said(now), ["key 10 is 5, where it was 4"])
        self.assertEqual(self._said(self._curve(pre_infinity="cycle")), ["before its first key it is cycle, where it was constant"])
        self.assertEqual(self._said(self._curve(post_infinity="cycle")), ["after its last key it is cycle, where it was constant"])

    def test_only_rounding_that_is_named_is_forgiven(self):
        was = KeyCurve([CurveKey(0, 0.0), CurveKey(10, 100000.0)])
        now = was.with_keys_moved([1], 0, 0.03125)
        self.assertEqual([c.what for c in now.changes_from(was)], ["value"])
        self.assertEqual(now.changes_from(was, rounding=1e-6), [])

    def test_keys_lost_added_and_moved_far_are_paired_in_order(self):
        was = self._curve()
        lost = KeyCurve([was.keys[0], was.keys[2]])
        self.assertEqual(self._said(lost), ["key 10 is gone"])
        self.assertEqual(self._said(was, lost), ["a key was added at 10"])
        self.assertEqual(self._said(was.with_keys_moved([0, 1, 2], 7, 0)), ["key 0 is at 7", "key 10 is at 17", "key 20 is at 27"])
        self.assertEqual(self._said(KeyCurve([])), ["its keys are gone"])
        self.assertEqual(self._said(was, KeyCurve([])), ["it has keys, where it had none"])

    def test_a_curve_that_keeps_slopes_alone_is_held_to_slopes(self):
        """Its handles say a direction: another length of one is no change, another slope is."""
        was = self._curve(weighted=False)
        longer = was.copy()
        longer.keys[1].out_handle = (6.0, 2.0)
        self.assertEqual(self._said(longer, was), [])
        longer.keys[1].out_handle = (6.0, 2.1)
        self.assertEqual(self._said(longer, was), ["the out tangent of key 10 changed"])
        self.assertIn("its tangents are weighted now", self._said(self._curve(), was))

    def test_the_tolerance_is_frames_along_and_units_up(self):
        now = self._curve().with_keys_moved([1], 0.05, 0.05)
        self.assertEqual(self._said(now, tolerance=0.06), [])
        self.assertEqual(len(self._said(now, tolerance=0.04)), 2)

    def test_the_times_of_a_curve_are_mapped_whole(self):
        """Another rate and start: it plays the same values then, and mapped back it is the one it was."""
        was = self._curve(pre_infinity="cycle")
        was.keys[1].interpolation, was.keys[1].samples = "linear", [(14.0, 3.0)]
        now = was.with_times_mapped(1.25, 100)
        at = np.linspace(-15, 25, 200)
        np.testing.assert_allclose(now.values_at(1.25 * at + 100), was.values_at(at), atol=1e-9)
        self.assertEqual(self._said(now.with_times_mapped(0.8, -80), was), [])
        with self.assertRaises(ValueError):
            was.with_times_mapped(0)


class TestJumps(unittest.TestCase):
    """A step to the next key's value, in an app that has none: a step, and a key a hair after it
    that a tool adds. Added: 2026-12-24"""

    GAP = KeyCurve._HAIR

    def curve(self, **ends):
        return KeyCurve([CurveKey(0, 1.0, interpolation="stepnext"), CurveKey(10, 4.0), CurveKey(20, 2.0, interpolation="stepnext"), CurveKey(30, 2.0)], **ends)

    def test_it_plays_the_same_but_for_the_hair(self):
        for mode in ("constant", "linear", "cycle", "cycle_offset", "oscillate"):
            curve = self.curve(pre_infinity=mode, post_infinity=mode)
            told = curve._with_jumps()
            self.assertEqual([(key.time, key.value, key.interpolation, key.generated) for key in told.keys[:3]], [(0, 1.0, "step", False), (self.GAP, 4.0, "step", True), (10, 4.0, "bezier", False)])
            self.assertEqual(len(told.keys), 5, "one that holds needs none")
            at = np.arange(-25.0, 55.0, 0.25)
            np.testing.assert_allclose(told.values_at(at), curve.values_at(at), atol=1e-9, err_msg=mode)

    def test_it_is_no_key_on_the_way_back(self):
        told = self.curve()._with_jumps()
        back = told._without_hairs()
        self.assertEqual([(key.time, key.value, key.interpolation) for key in back.keys[:2]], [(0, 1.0, "stepnext"), (10, 4.0, "bezier")])
        self.assertIs(self.curve().keys[0].generated, False)
        told.keys[2].value = 5.0  # the next key moved: it steps elsewhere now
        self.assertEqual(len(told._without_hairs().keys), 5)

    def test_keys_too_near_for_it(self):
        near = KeyCurve([CurveKey(0, 1.0, interpolation="stepnext"), CurveKey(0.03, 4.0)])
        self.assertIsNone(near._with_jumps())
        plain = KeyCurve([CurveKey(0, 1.0), CurveKey(5, 4.0)])
        self.assertIs(plain._with_jumps(), plain)


class TestPastTheEnds(unittest.TestCase):
    """What a curve does past its ends, given to an app and taken back. Added: 2026-12-24"""

    AT = np.arange(-25.0, 75.0, 0.25)

    def test_a_line_to_a_step_that_repeats_after(self):
        """Bug, fixed 2026-12-24: the key that drew the line stood before the first, so the
        repeat after the last played it too."""
        for kind in ("step", "stepnext"):
            for mode in ("constant", "linear", "cycle", "cycle_offset", "oscillate"):
                with self.subTest(kind=kind, mode=mode):
                    keys = [CurveKey(0, 1.0, (-3.0, 0.6), interpolation=kind), CurveKey(10, 4.0, interpolation="linear"), CurveKey(20, 2.0)]
                    curve = KeyCurve(keys, pre_infinity="linear", post_infinity=mode, ends_by_tangent=True)
                    told = replace(curve, ends_by_tangent=False)._with_ends_of(curve)
                    np.testing.assert_allclose(told.values_at(self.AT), curve.values_at(self.AT), atol=1e-9)
                    self.assertEqual([key.time for key in told.keys if not key.generated], [0, 10, 20])
                    back = told._with_jumps()._without_hairs()
                    self.assertEqual([(key.time, key.interpolation) for key in back.keys], [(0, kind), (10, "linear"), (20, "bezier")])

    def test_a_repeat_whose_seam_an_app_gives_the_other_end(self):
        """Bug, fixed 2026-12-24: a repeat that jumps was refit, for the one frame it jumps at."""
        for pre in ("cycle", "constant"):
            curve = KeyCurve([CurveKey(0, 1.0), CurveKey(10, 4.0), CurveKey(20, 2.0)], pre_infinity=pre, post_infinity="cycle")
            played = curve.values_at(self.AT)
            seams = curve._seams(self.AT)
            self.assertEqual(self.AT[seams].tolist(), [-20.0] * (pre == "cycle") + [40.0, 60.0])
            other = np.where(seams, 3.0 - played, played)  # the other end's value
            got = []
            self.assertEqual(KeyCurve.land([(0, curve)], [(0, True, self.AT.tolist(), other.tolist())], lambda _i, made: got.append(made) or True), ["keys"])
            self.assertEqual((len(got[0].keys), got[0].pre_infinity, got[0].post_infinity), (3, pre, "cycle"))
        other[self.AT == 30.0] += 1.0  # it is told apart anywhere else
        self.assertEqual(KeyCurve.land([(0, curve)], [(0, True, self.AT.tolist(), other.tolist())], lambda *_a: True), ["refit"])


class TestKeyCurveWithin(unittest.TestCase):
    """A curve held in a range, as an application clamps what it plays. Added: 2026-12-24"""

    def held(self, curve, low, high):
        """*curve* within the two: what it gives, clamped, at 300 places; nothing past them."""
        out = curve.within(low, high)
        first, last = curve.keys[0].time - 9.0, curve.keys[-1].time + 9.0
        at = np.linspace(first, last, 300)
        steps = [key.time for key in curve.keys]
        at = at[np.min(np.abs(at[:, None] - np.array(steps)[None, :]), axis=1) > 1e-6]  # at a step's own key it is either
        np.testing.assert_allclose(out.values_at(at), np.clip(curve.values_at(at), low, high), atol=1e-6)
        least, most = out.reach()
        self.assertTrue(low - 1e-6 <= least and most <= high + 1e-6, (least, most))
        return out

    def test_one_inside_is_itself(self):
        curve = _curve()
        self.assertIs(curve.within(0.0, 10.0), curve)
        empty = KeyCurve([])
        self.assertIs(empty.within(1.0, 2.0), empty)

    def test_a_key_more_where_it_leaves_and_where_it_is_back(self):
        curve = KeyCurve([CurveKey(0, 0.0, interpolation="linear"), CurveKey(10, 2.0, interpolation="linear"), CurveKey(20, 0.0)])
        self.assertEqual([(key.time, key.value) for key in self.held(curve, 0.0, 1.0).keys], [(0, 0.0), (5.0, 1.0), (10, 1.0), (15.0, 1.0), (20, 0.0)])

    def test_past_its_keys(self):
        """A slope ends where it meets the range, and a repeat of what is held is held."""
        rises = KeyCurve([CurveKey(0, 0.0, interpolation="linear"), CurveKey(10, 1.0, interpolation="linear")], pre_infinity="linear", post_infinity="linear")
        self.assertEqual([round(key.time, 6) for key in self.held(rises, -0.5, 2.0).keys], [-5.0, 0, 10, 20.0])
        for mode in ("cycle", "oscillate"):
            self.held(_curve(pre_infinity=mode, post_infinity=mode), 2.0, 7.0)

    def test_one_end_of_the_range_left_open(self):
        """Bug, fixed 2026-12-24: a line that goes on toward the end nothing bounds was held at
        the curve's last key."""
        line = [CurveKey(0, 0.0, interpolation="linear"), CurveKey(10, 1.0, interpolation="linear")]
        bent = [CurveKey(0, 0.0, out_handle=(3.0, 0.0)), CurveKey(10, 1.0, in_handle=(-3.0, -1.0), out_handle=(3.0, 1.0))]
        for keys in (line, bent):
            for pre in ("constant", "linear"):
                curve = KeyCurve(keys, pre_infinity=pre, post_infinity="linear")
                for low, high in ((0.5, math.inf), (1.4, math.inf), (-math.inf, 0.5), (-math.inf, -0.2)):
                    with self.subTest(bent=keys is bent, pre=pre, low=low, high=high):
                        self.held(curve, low, high)

    def test_an_end_goes_on_as_it_did_whatever_is_cut_beside_it(self):
        """Bug, fixed 2026-12-24: a straight end key goes on along the line to its neighbor, and
        that is another line once the span between them is cut."""
        dips = KeyCurve([CurveKey(0, -1.0), CurveKey(10, 2.0, interpolation="linear")], post_infinity="linear")
        self.assertAlmostEqual(self.held(dips, 0.0, math.inf).evaluate(100), 29.0)
        starts = KeyCurve([CurveKey(0, 1.0, interpolation="linear"), CurveKey(10, 2.0)], pre_infinity="linear")
        self.assertAlmostEqual(self.held(starts, -math.inf, 1.0).evaluate(-10), 0.0)
        sampled = KeyCurve([CurveKey(0, -1.0, samples=[(5, 0.5)]), CurveKey(10, 2.0, interpolation="linear")], post_infinity="linear")
        self.held(sampled, 0.0, math.inf)
        kept = KeyCurve([CurveKey(0, -1.0, interpolation="linear"), CurveKey(10, 2.0, interpolation="linear")], post_infinity="linear")
        self.assertEqual({key.interpolation for key in self.held(kept, 0.0, math.inf).keys}, {"linear"}, "one that says it still stays as it is")

    def test_one_that_no_keys_hold_is_refused(self):
        ends = {"pre_infinity": "cycle", "post_infinity": "linear"}
        rises = [CurveKey(0, 0.0, interpolation="linear"), CurveKey(10, 1.0, interpolation="linear")]
        for curve in (KeyCurve(rises, post_infinity="cycle_offset"), KeyCurve(rises, **ends)):
            with self.assertRaises(ValueError):
                curve.within(0.0, 1.5)

    def test_any_curve(self):
        some = random.Random(11)
        told = 0
        for _case in range(150):
            keys, at = [], 0.0
            for _key in range(some.randint(1, 6)):
                at += some.uniform(0.5, 6.0)
                handle = lambda way: (way * some.uniform(0.01, 5.0), some.uniform(-2, 2))  # noqa: E731
                keys.append(CurveKey(at, some.uniform(-2, 2), handle(-1), handle(1), some.choice(("bezier", "bezier", "linear", "step", "stepnext"))))
            pre, post = some.choice(("constant", "linear", "cycle")), some.choice(("constant", "linear", "oscillate"))
            curve = KeyCurve(keys, pre_infinity=pre, post_infinity=post, weighted=some.random() < 0.6)
            low = some.uniform(-2, 1)
            low, high = some.choice(((low, low + some.uniform(0.2, 2.0)), (low, math.inf), (-math.inf, low)))
            try:
                self.held(curve, low, high)
            except ValueError:
                self.assertIn("linear", (curve.pre_infinity, curve.post_infinity))
                continue
            told += 1
        self.assertGreater(told, 90)


class WholeNumbersTest(unittest.TestCase):
    """A slope on a property that holds whole numbers alone, for an app that holds each key of one to the next."""

    @staticmethod
    def slope(*keys, how="linear"):
        return KeyCurve([CurveKey(time, float(value), (-1.0, 0.0), (1.0, 0.0), how) for time, value in keys], weighted=False)

    @staticmethod
    def with_them(curve):
        """*curve* with a step where it switches, as a tool adds them."""
        added = [CurveKey(when, value, interpolation="step", generated=True) for told in curve.switches().values() for when, value in told]
        return KeyCurve([*curve.copy().keys, *added], weighted=curve.weighted)

    def test_a_half_goes_away_from_nothing(self):
        self.assertEqual(KeyCurve.rounded([0.5, -0.5, 1.4999, 2.5, -2.5, 0.49999999999999994]).tolist(), [1.0, -1.0, 1.0, 3.0, -3.0, 0.0])

    def test_where_it_switches(self):
        self.assertEqual(self.slope((1, 0), (9, 1)).switches(), {0: [(5.0, 1.0)]})
        ((when, value),) = self.slope((1, 1), (9, 0)).switches()[0]
        self.assertTrue(5.0 < when <= 5.02 and value == 0.0, "at the half it is on yet")
        ((when, value),) = self.slope((1, 0), (24, 1)).switches()[0]
        self.assertAlmostEqual(when, 12.5, 2)
        ((when, _value),) = self.slope((1, 0), (24, 1), how="bezier").switches()[0]
        self.assertAlmostEqual(when, 12.5, 2)
        self.assertEqual([value for _when, value in self.slope((1, -2), (9, 2)).switches()[0]], [-1.0, 0.0, 1.0, 2.0])
        self.assertEqual(self.slope((1, 0), (9, 1), (17, 1), (25, 0)).switches().keys(), {0, 2})
        self.assertEqual(self.slope((1, 0), (9, 1), how="step").switches(), {})
        self.assertEqual(self.slope((1, 0), (9, 0.4)).switches(), {})

    def test_one_just_past_a_frame_leaves_the_frame_alone(self):
        ((when, _value),) = self.slope((1, 0), (9, 1)).switches(lambda times: [(time - 1) / 8 - 1e-6 for time in times])[0]
        self.assertEqual(when, 5.02)

    def test_without_them_it_is_as_set(self):
        for how in ("linear", "bezier"):
            curve = self.slope((1, 0), (9, 1), (12.5, 1), (30, 0), (31, 4), how=how)
            for held in (True, False):
                self.assertEqual(self.with_them(curve).without_switches(held), curve)

    def test_a_slope_nothing_tells_of_is_a_step_where_each_key_holds(self):
        curve = self.slope((1, 0), (9, 1), (17, 1))
        self.assertEqual([key.interpolation for key in curve.without_switches(True).keys], ["step", "linear", "linear"])
        self.assertIs(curve.without_switches(), curve)

    def test_keys_moved_since_play_as_they_stand(self):
        curve = self.with_them(self.slope((1, 0), (9, 1), (17, 0)))
        curve.keys[2].time = 11.0  # the key at 9
        self.assertEqual([(key.time, key.interpolation, key.generated) for key in curve.without_switches(True).keys][:2], [(1, "step", False), (5.0, "step", True)])


if __name__ == "__main__":
    unittest.main()

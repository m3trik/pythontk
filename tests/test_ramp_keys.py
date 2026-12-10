# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.math_utils.ramp_keys (RampKeys) -- the pulse and fade plans
mayatk's and blendertk's render-effect writers key, and the WebXR preview
publishes without keying. Pinned DCC-free here in its home; the DCC suites
cover the writers that compose it.
"""

import unittest

from pythontk import RampKeys


class RampKeysPulseTest(unittest.TestCase):
    def test_four_linear_keys_per_cycle_bracketed_dim(self):
        """The golden train the Maya writer's own test reads back off the curve:
        the lead-in is the cycle's own ramp (20), so every bright hold -- the
        first included -- is preceded by one ramp, and the trail-out lands dim."""
        keys = RampKeys.pulse(0, 200, 100, bright_fraction=0.6, ramp_fraction=0.2)
        self.assertEqual(
            keys,
            [
                (0.0, 0.0),
                (20.0, 1.0),
                (60.0, 1.0),
                (80.0, 0.0),
                (100.0, 0.0),
                (120.0, 1.0),
                (160.0, 1.0),
                (180.0, 0.0),
                (200.0, 0.0),
            ],
        )

    def test_the_two_gaps_can_be_set_apart(self):
        """A slow open and a hard cut: a zero gap still brackets, one whole
        frame before the end."""
        keys = RampKeys.pulse(
            0, 200, 100, bright_fraction=0.6, ramp_fraction=0.2, lead_in=40, lead_out=0
        )
        self.assertEqual(keys[:2], [(0.0, 0.0), (40.0, 1.0)])
        self.assertEqual(keys[-1], (200.0, 0.0))
        self.assertEqual(keys[-2][0], 199.0)

    def test_gaps_that_cannot_fit_are_scaled_to_the_window(self):
        keys = RampKeys.pulse(0, 100, 50, lead_in=400, lead_out=400)
        times = [t for t, _ in keys]
        self.assertEqual(times, sorted(times))
        self.assertEqual((times[0], times[-1]), (0.0, 100.0))

    def test_one_value_per_frame(self):
        keys = RampKeys.pulse(0, 400, 86)
        times = [t for t, _ in keys]
        self.assertEqual(len(times), len(set(times)))

    def test_nothing_to_plan_is_an_empty_list(self):
        self.assertEqual(RampKeys.pulse(0, 100, 0), [])
        self.assertEqual(RampKeys.pulse(50, 50, 10), [])
        # Snapped first: a window that rounds shut is empty too.
        self.assertEqual(RampKeys.pulse(10.4, 10.2, 5), [])

    def test_sub_frame_cadence_keeps_the_exact_period(self):
        """``whole_frames=False`` advances by the exact period and floors the
        brackets at PULSE_GAP_MIN, not a whole frame."""
        keys = RampKeys.pulse(0, 400, 85.8, whole_frames=False, lead_in=0, lead_out=0)
        brights = [t for t, v in keys if v == 1.0]
        self.assertAlmostEqual(brights[0], RampKeys.PULSE_GAP_MIN)
        self.assertTrue(
            any(abs(t - (RampKeys.PULSE_GAP_MIN + 85.8)) < 1e-9 for t in brights)
        )

    def test_a_counted_train_beats_its_count_then_holds_bright(self):
        """USER 2026-11-28: a highlight setting for how many times it pulses, -1 no limit.
        The train beats *cycles* times, comes up once more over a ramp and holds bright
        to the trail-out, as every runtime's highlight holds once its count is beaten."""
        cadence = dict(bright_fraction=0.6, ramp_fraction=0.2)
        self.assertEqual(
            RampKeys.pulse(0, 400, 100, cycles=1, **cadence),
            [
                (0.0, 0.0),
                (20.0, 1.0),
                (60.0, 1.0),
                (80.0, 0.0),
                (100.0, 0.0),
                (120.0, 1.0),
                (380.0, 1.0),
                (400.0, 0.0),
            ],
        )
        unlimited = RampKeys.pulse(0, 400, 100, **cadence)
        self.assertEqual(RampKeys.pulse(0, 400, 100, cycles=-1, **cadence), unlimited)
        self.assertEqual(
            RampKeys.pulse(0, 400, 100, cycles=4, **cadence),
            unlimited,
            "a count the window holds exactly beats as an unlimited train does",
        )
        self.assertEqual(
            RampKeys.pulse(0, 400, 100, cycles=9, **cadence),
            unlimited,
            "a count past what the window holds is cut by it",
        )

    def test_a_count_of_none_glows_steady_between_the_leads(self):
        self.assertEqual(
            RampKeys.pulse(0, 400, 100, bright_fraction=0.6, ramp_fraction=0.2, cycles=0),
            [(0.0, 0.0), (20.0, 1.0), (380.0, 1.0), (400.0, 0.0)],
        )

    def test_gap_floors(self):
        self.assertEqual(RampKeys.pulse_gaps(0, 100, 10, 0, 0, gap_min=1.0), (1.0, 1.0))
        self.assertEqual(RampKeys.pulse_gaps(0, 100, 10), (10.0, 10.0))


class RampKeysFadeTest(unittest.TestCase):
    def test_in_and_out_are_two_keys(self):
        self.assertEqual(RampKeys.fade(1, 15), [(1.0, 0.0), (15.0, 1.0)])
        self.assertEqual(RampKeys.fade(1, 15, "out"), [(1.0, 1.0), (15.0, 0.0)])
        self.assertEqual(RampKeys.fade(10.4, 25.6), [(10.0, 0.0), (26.0, 1.0)])

    def test_auto_is_the_hosts_to_resolve(self):
        with self.assertRaises(ValueError):
            RampKeys.fade(0, 10, "auto")

    def test_a_loop_holds_either_side_of_the_ramp(self):
        self.assertEqual(
            RampKeys.fade_loop(15, hold=18),
            [(0.0, 0.0), (18.0, 0.0), (33.0, 1.0), (51.0, 1.0)],
        )
        self.assertEqual(
            RampKeys.fade_loop(15, hold=18, direction="out"),
            [(0.0, 1.0), (18.0, 1.0), (33.0, 0.0), (51.0, 0.0)],
        )

    def test_an_auto_loop_ramps_both_ways(self):
        self.assertEqual(
            RampKeys.fade_loop(10, hold=5, direction="auto"),
            [(0.0, 0.0), (5.0, 0.0), (15.0, 1.0), (20.0, 1.0), (30.0, 0.0)],
        )
        self.assertEqual(
            RampKeys.fade_loop(10, hold=5, direction="sideways"),
            RampKeys.fade_loop(10, hold=5, direction="auto"),
        )

    def test_no_hold_collapses_the_duplicate_frames(self):
        self.assertEqual(RampKeys.fade_loop(10), [(0.0, 0.0), (10.0, 1.0)])


class RampKeysDipTest(unittest.TestCase):
    """A dip: down to a level, held, back up (a ghost). Added: 2026-11-27"""

    def test_down_held_and_back(self):
        self.assertEqual(
            RampKeys.dip(0, 100, 0.25, 15),
            [(0.0, 1.0), (15.0, 0.25), (85.0, 0.25), (100.0, 1.0)],
        )

    def test_ramps_that_cannot_fit_meet_in_the_middle(self):
        self.assertEqual(
            RampKeys.dip(0, 20, 0.5, 15), [(0.0, 1.0), (10.0, 0.5), (20.0, 1.0)]
        )

    def test_no_range_is_no_keys(self):
        self.assertEqual(RampKeys.dip(10, 10, 0.25, 15), [])

    def test_the_part_is_whole_again_at_the_end_whatever_the_ramp(self):
        """A ramp that rounded onto an end's frame left the level as the last
        key, which holds: the part stayed see-through after the range (found
        in review). The ends are 1; a ramp shorter than a frame takes one."""
        held = [(0.0, 1.0), (1.0, 0.25), (99.0, 0.25), (100.0, 1.0)]
        self.assertEqual(RampKeys.dip(0, 100, 0.25, 0.4), held)
        self.assertEqual(RampKeys.dip(0, 100, 0.25, 0.0), held)
        self.assertEqual(RampKeys.dip(0, 2, 0.25, 15), [(0.0, 1.0), (1.0, 0.25), (2.0, 1.0)])

    def test_a_range_with_no_frame_for_the_level_stays_whole(self):
        self.assertEqual(RampKeys.dip(10, 11, 0.25, 15), [(10.0, 1.0), (11.0, 1.0)])

    def test_between_frames_the_ramp_is_as_given(self):
        self.assertEqual(
            RampKeys.dip(0, 10, 0.25, 0.5, whole_frames=False),
            [(0.0, 1.0), (0.5, 0.25), (9.5, 0.25), (10.0, 1.0)],
        )


class RampKeysSwitchTest(unittest.TestCase):
    """The on/off keys that go with a fade: an object fading in was off until
    the fade's end, so it popped in whole. Added: 2026-12-07"""

    def test_a_rise_is_on_from_the_frame_after_it_begins(self):
        self.assertEqual(RampKeys.switch([(10, 0.0), (40, 1.0)]), [(10.0, False), (11.0, True), (40.0, True)])

    def test_a_fall_is_on_up_to_its_end(self):
        self.assertEqual(RampKeys.switch([(10, 1.0), (40, 0.0)]), [(10.0, True), (40.0, False)])

    def test_a_held_zero_and_a_stepped_one_stay_off(self):
        self.assertEqual(
            RampKeys.switch([(0, 1.0), (10, 0.0), (20, 0.0), (30, 1.0)]),
            [(0.0, True), (10.0, False), (20.0, False), (21.0, True), (30.0, True)],
        )
        self.assertEqual(RampKeys.switch([(0, 0.0, "step"), (30, 1.0, "step")]), [(0.0, False), (30.0, True)])

    def test_a_rise_no_longer_than_a_step_needs_no_key_of_its_own(self):
        self.assertEqual(RampKeys.switch([(10, 0.0), (11, 1.0)]), [(10.0, False), (11.0, True)])
        self.assertEqual(RampKeys.switch([(0.0, 0.0), (1.0, 1.0)], step=0.5), [(0.0, False), (0.5, True), (1.0, True)])


if __name__ == "__main__":
    unittest.main()

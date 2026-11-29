# !/usr/bin/python
# coding=utf-8
"""Tests for the scene's effect recipe (``core_utils/engines/shots/effect_recipe.py``)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pythontk as ptk
from pythontk.core_utils.engines.shots.effect_recipe import EffectRecipe
from pythontk.math_utils.ramp_keys import RampKeys


class TestForRow(unittest.TestCase):
    def test_a_rows_fade_and_opacity_are_its_own_over_the_scenes(self):
        """User 2026-11-27: "ghost like any behavior needs to have settings
        defining default behavior that can be changed to fit most needs". A
        row's ``fade`` (seconds) and ``opacity`` key its look; the scene's
        recipe keeps the rest, and the defaults where the row says nothing."""
        from pythontk import EffectRecipe

        scene = EffectRecipe(fade_frames=15.0, ghost_opacity=0.25)
        own = scene.for_row({"fade": 0.5, "opacity": 0.6, "until": "B02"}, fps=24.0)
        self.assertEqual((own.fade_frames, own.ghost_opacity), (12.0, 0.6))
        self.assertEqual(own.pulse_period, scene.pulse_period, "what the row does not set stays the scene's")
        self.assertIs(scene.for_row(None, 24.0), scene)
        self.assertIs(scene.for_row({"until": "B02"}, 24.0), scene, "a setting no field answers to is its reader's")
        self.assertEqual(scene.for_row({"opacity": 5}, 24.0).ghost_opacity, 1.0, "held to its range")

    def test_a_rows_pulse_count_is_its_own(self):
        """USER 2026-11-28: how many times a highlight pulses, -1 no limit. A row's
        ``pulses`` (read from its cell as text) keys its pulse; the scene's holds where
        the row says nothing."""
        from pythontk import EffectRecipe

        scene = EffectRecipe(pulse_count=2)
        self.assertEqual(scene.for_row({"pulses": "3"}, 24.0).pulse_count, 3)
        self.assertEqual(scene.for_row({"pulses": "-1"}, 24.0).pulse_count, -1)
        self.assertIs(scene.for_row({"fade": None}, 24.0), scene)

    def test_a_setting_that_is_no_number_leaves_the_scenes(self):
        """``fade`` raised on text where ``opacity`` and ``pulses`` fell to the
        scene's value (found in review): one rule for the three."""
        from pythontk import EffectRecipe

        scene = EffectRecipe(fade_frames=15.0, ghost_opacity=0.25, pulse_count=2)
        for name in EffectRecipe.ROW_SETTINGS:
            with self.subTest(setting=name):
                own = scene.for_row({name: "abc"}, 24.0)
                self.assertEqual(
                    (own.fade_frames, own.ghost_opacity, own.pulse_count), (15.0, 0.25, 2)
                )

    def test_a_count_between_two_rounds_up(self):
        """``round`` sends 2.5 to 2 and 3.5 to 4 (banker's); a count rounds half up,
        as a frame does (``RampKeys.frames``)."""
        from pythontk import EffectRecipe

        self.assertEqual(EffectRecipe(pulse_count=2.5).pulse_count, 3)
        self.assertEqual(EffectRecipe(pulse_count=3.5).pulse_count, 4)

    def test_the_settings_a_row_keys_its_look_by_are_declared_once(self):
        """A reader that says what a row's look keeps (the Shot Manifest's rows) reads
        ``ROW_SETTINGS``: each changes ``for_row``'s recipe, and a setting outside it
        changes nothing. Added: 2026-11-28"""
        from pythontk import EffectRecipe

        scene = EffectRecipe()
        given = {"fade": "2", "opacity": "0.5", "pulses": "3"}
        self.assertEqual(set(EffectRecipe.ROW_SETTINGS), set(given), "the names for_row reads")
        for name in EffectRecipe.ROW_SETTINGS:
            with self.subTest(setting=name):
                self.assertIsNot(scene.for_row({name: given[name]}, 24.0), scene)
        for name in ("color", "style", "mark", "size", "until"):
            with self.subTest(setting=name):
                self.assertIs(scene.for_row({name: "1"}, 24.0), scene, "no field of the recipe answers it")


class TestDefaultsAndCoercion(unittest.TestCase):
    def test_public_name(self):
        self.assertIs(ptk.EffectRecipe, EffectRecipe)

    def test_the_defaults_are_the_measured_look(self):
        r = EffectRecipe()
        self.assertEqual(r.fade_frames, 15.0)
        self.assertEqual(
            (r.pulse_period, r.pulse_duty, r.pulse_ramp), (2.86, 0.59, 0.25)
        )
        self.assertEqual((r.pulse_lead_in, r.pulse_lead_out), (0.72, 0.72))
        # The linear value of #0054DD, the production blue; dim black.
        self.assertEqual(r.colors, ((0.0, 0.088656, 0.723055), (0.0, 0.0, 0.0)))
        self.assertTrue(r.audio_snap)

    def test_every_field_is_held_to_its_range(self):
        r = EffectRecipe(
            fade_frames=0,
            pulse_period=-1,
            pulse_duty=2.0,
            pulse_ramp=0.9,
            pulse_lead_in=-3,
        )
        self.assertEqual(r.fade_frames, 1.0)
        self.assertEqual(r.pulse_period, EffectRecipe.LIMITS["pulse_period"][0])
        self.assertEqual(r.pulse_duty, 0.99)
        self.assertEqual(r.pulse_ramp, 0.5)
        self.assertEqual(r.pulse_lead_in, 0.0)

    def test_a_bad_value_falls_back_to_its_default(self):
        r = EffectRecipe(
            fade_frames="lots",
            pulse_period=float("nan"),
            pulse_bright="red",
            pulse_dim=(1, 2),
        )
        self.assertEqual(r.fade_frames, 15.0)
        self.assertEqual(r.pulse_period, 2.86)
        self.assertEqual(r.pulse_bright, EffectRecipe().pulse_bright)
        self.assertEqual(r.pulse_dim, (0.0, 0.0, 0.0))

    def test_a_colour_may_exceed_one_but_never_go_negative(self):
        r = EffectRecipe(pulse_bright=(2.5, -1, 0.1234567891))
        self.assertEqual(r.pulse_bright, (2.5, 0.0, 0.123457))

    def test_a_pulse_count_is_a_whole_number_from_minus_one(self):
        """-1 (the default) pulses as long as the highlight shows; a count is whole."""
        self.assertEqual(EffectRecipe().pulse_count, -1)
        self.assertIsInstance(EffectRecipe(pulse_count="3").pulse_count, int)
        self.assertEqual(EffectRecipe(pulse_count=2.6).pulse_count, 3)
        self.assertEqual(EffectRecipe(pulse_count=-5).pulse_count, -1)
        self.assertEqual(EffectRecipe(pulse_count="lots").pulse_count, -1)

    def test_frozen(self):
        with self.assertRaises(Exception):
            EffectRecipe().fade_frames = 3


class TestSerialisation(unittest.TestCase):
    def test_round_trip(self):
        r = EffectRecipe(pulse_period=2.0, pulse_dim=(0.1, 0.2, 0.3), audio_snap=False)
        self.assertEqual(EffectRecipe.from_dict(r.to_dict()), r)
        self.assertEqual(r.to_dict()["pulse_dim"], [0.1, 0.2, 0.3])

    def test_a_later_field_is_saved_only_once_set(self):
        """The saved record keeps the bytes a scene saved before the field
        existed; a scene that sets it saves it, and reads it back."""
        self.assertNotIn("pulse_count", EffectRecipe().to_record())
        self.assertIn("pulse_count", EffectRecipe().to_dict())  # the panel's form: every field
        counted = EffectRecipe(pulse_count=3)
        self.assertEqual(counted.to_record()["pulse_count"], 3)
        self.assertEqual(EffectRecipe.from_dict(counted.to_record()), counted)
        self.assertEqual(EffectRecipe.from_dict(EffectRecipe().to_record()), EffectRecipe())

    def test_from_dict_is_tolerant(self):
        self.assertEqual(EffectRecipe.from_dict(None), EffectRecipe())
        self.assertEqual(EffectRecipe.from_dict("junk"), EffectRecipe())
        r = EffectRecipe.from_dict({"pulse_duty": 0.5, "from_the_future": 1})
        self.assertEqual(r.pulse_duty, 0.5)

    def test_replace_refuses_an_unknown_field(self):
        self.assertEqual(EffectRecipe().replace(fade_frames=20).fade_frames, 20.0)
        with self.assertRaises(TypeError):
            EffectRecipe().replace(fade_length=20)


class TestFingerprint(unittest.TestCase):
    def test_stable_and_per_effect(self):
        a, b = EffectRecipe(), EffectRecipe()
        self.assertEqual(a.fingerprint("pulse"), b.fingerprint("pulse"))
        self.assertNotEqual(a.fingerprint("pulse"), a.fingerprint("fade_in"))
        self.assertNotEqual(a.fingerprint("fade_in"), a.fingerprint("fade_out"))

    def test_a_cadence_change_changes_the_pulse_only(self):
        a = EffectRecipe()
        b = a.replace(pulse_period=2.0)
        self.assertNotEqual(a.fingerprint("pulse"), b.fingerprint("pulse"))
        self.assertEqual(a.fingerprint("fade_in"), b.fingerprint("fade_in"))

    def test_colours_never_stale_a_pulse(self):
        """A Build writes the colours only on a channel it creates, so a new
        colour is no reason to re-key."""
        a = EffectRecipe()
        b = a.replace(pulse_bright=(1, 0, 0), pulse_dim=(0.2, 0.2, 0.2))
        self.assertEqual(a.fingerprint("pulse"), b.fingerprint("pulse"))

    def test_a_count_restales_the_pulse_and_no_limit_keeps_the_stamp_scenes_carry(self):
        """The count is part of what keys a pulse, so setting it re-keys; left at no
        limit it stamps as the pulse did before counts existed, so a scene's keys made
        then still read current (``e9866344b3``: the default pulse's stamp, recorded
        beside every pulse a Build keyed before the field)."""
        a = EffectRecipe()
        self.assertEqual(a.fingerprint("pulse"), "e9866344b3")
        self.assertNotEqual(a.replace(pulse_count=2).fingerprint("pulse"), a.fingerprint("pulse"))
        self.assertEqual(a.replace(pulse_count=2).fingerprint("fade_in"), a.fingerprint("fade_in"))

    def test_spin_box_noise_is_not_a_change(self):
        a = EffectRecipe()
        b = a.replace(pulse_period=2.86 + 1e-9)
        self.assertEqual(a.fingerprint("pulse"), b.fingerprint("pulse"))

    def test_unknown_effect(self):
        with self.assertRaises(ValueError):
            EffectRecipe().fingerprint("glow")


class TestKeying(unittest.TestCase):
    def test_pulse_cadence_is_seconds_at_the_scene_rate(self):
        """``key_pulse(period=86)`` was frames: 2.86 s only at 30 fps."""
        cad = EffectRecipe().pulse_cadence(24.0)
        self.assertAlmostEqual(cad["period"], 2.86 * 24)
        self.assertAlmostEqual(cad["lead_in"], 0.72 * 24)
        self.assertEqual(cad["bright_fraction"], 0.59)
        self.assertEqual(cad["ramp_fraction"], 0.25)

    def test_plan_is_the_planner_with_the_recipe(self):
        r = EffectRecipe()
        self.assertEqual(r.plan("fade_in", 10, 25, 30.0), [(10.0, 0.0), (25.0, 1.0)])
        self.assertEqual(r.plan("fade_out", 10, 25, 30.0), [(10.0, 1.0), (25.0, 0.0)])
        self.assertEqual(
            r.plan("pulse", 0, 120, 24.0),
            RampKeys.pulse(0, 120, **r.pulse_cadence(24.0)),
        )
        with self.assertRaises(ValueError):
            r.plan("clip", 0, 10, 24.0)

    def test_window_places_a_fade(self):
        r = EffectRecipe()
        self.assertEqual(r.window("fade_in", 100, 300, "start"), (100.0, 115.0))
        self.assertEqual(r.window("fade_out", 100, 300, "end"), (285.0, 300.0))
        self.assertEqual(r.window("fade_in", 100, 300, 0.5), (192.5, 207.5))
        # An anchor (the manifest's spread) overrides the placement.
        self.assertEqual(r.window("fade_out", 100, 300, "end", 0.0), (100.0, 115.0))

    def test_window_spans_for_a_pulse_and_a_clip(self):
        r = EffectRecipe()
        self.assertEqual(r.window("pulse", 100, 300, "span", 0.0), (100.0, 300.0))
        self.assertEqual(r.window("clip", 100, 300), (100.0, 300.0))

    def test_envelope_states_a_fade_as_one_phase(self):
        env = EffectRecipe(fade_frames=20).envelope("fade_out", "end")
        self.assertEqual(list(env), ["visibility"])
        self.assertEqual(list(env["visibility"]), ["out"])
        block = env["visibility"]["out"]
        self.assertEqual((block["anchor"], block["duration"]), ("end", 20.0))
        self.assertEqual(block["values"], [1.0, 0.0])

    def test_envelope_states_a_pulse_as_a_span_holding_a_beat(self):
        env = EffectRecipe().envelope("pulse", "span", fps=30.0)["highlight"]
        self.assertEqual(set(env), {"in", "out"})
        self.assertAlmostEqual(env["in"]["duration"], (0.72 + 2.86) * 30)
        self.assertAlmostEqual(env["out"]["duration"], 0.72 * 30)
        self.assertEqual(EffectRecipe().envelope("clip"), {})

    def test_a_ghost_dips_the_presence_channel_and_stays_present(self):
        """``ghost | DOOR``: the part goes see-through over its range (a fade's length
        down to the recipe's level, held, a fade's length back) and never reaches 0,
        so the presence channel's mirror keeps it shown. Added: 2026-11-27"""
        r = EffectRecipe()
        self.assertEqual(r.ghost_opacity, 0.25)
        self.assertEqual(
            r.plan("ghost", 100, 300, 30.0),
            [(100.0, 1.0), (115.0, 0.25), (285.0, 0.25), (300.0, 1.0)],
        )
        self.assertEqual(r.window("ghost", 100, 300, "span"), (100.0, 300.0))
        env = r.envelope("ghost", "span")
        self.assertEqual(list(env), ["visibility"])
        self.assertEqual(env["visibility"]["in"]["values"], [1.0, 0.25])
        self.assertEqual(env["visibility"]["out"]["values"], [0.25, 1.0])
        self.assertEqual(
            (env["visibility"]["in"]["anchor"], env["visibility"]["out"]["anchor"]),
            ("start", "end"),
        )
        # Held above 0: a ghosted part is present; the level is the ghost's alone.
        self.assertGreater(EffectRecipe(ghost_opacity=0).ghost_opacity, 0.0)
        a, b = r, r.replace(ghost_opacity=0.4)
        self.assertNotEqual(a.fingerprint("ghost"), b.fingerprint("ghost"))
        self.assertEqual(a.fingerprint("fade_in"), b.fingerprint("fade_in"))

    def test_pulse_cycles_counts_the_train_between_the_leads(self):
        r = EffectRecipe()
        self.assertAlmostEqual(r.pulse_cycles(4.0), (4.0 - 1.44) / 2.86)
        self.assertAlmostEqual(
            r.replace(pulse_lead_in=0, pulse_lead_out=0).pulse_cycles(4.0), 4.0 / 2.86
        )
        self.assertEqual(r.pulse_cycles(0.0), 0.0)

    def test_a_count_reaches_every_writer_and_caps_the_cycles(self):
        """The writers key from ``pulse_cadence`` (hand keying) and ``plan`` (a Build):
        both carry the count, and the panel's cycle readout stops at it."""
        r = EffectRecipe(pulse_count=2)
        self.assertEqual(r.pulse_cadence(30.0)["cycles"], 2)
        self.assertIsNone(EffectRecipe().pulse_cadence(30.0)["cycles"], "-1: no limit")
        self.assertEqual(
            r.plan("pulse", 0, 600, 30.0),
            RampKeys.pulse(0, 600, **r.pulse_cadence(30.0)),
        )
        self.assertNotEqual(r.plan("pulse", 0, 600, 30.0), EffectRecipe().plan("pulse", 0, 600, 30.0))
        self.assertEqual(r.pulse_cycles(60.0), 2.0)
        self.assertEqual(r.replace(pulse_count=0).pulse_cycles(60.0), 0.0)
        self.assertAlmostEqual(r.pulse_cycles(4.0), (4.0 - 1.44) / 2.86, msg="under the count: what the length holds")


if __name__ == "__main__":
    unittest.main()

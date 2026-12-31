# !/usr/bin/python
# coding=utf-8
"""Tests for ``MotionCheck``: whether changed objects still move as they did. Every motion here is made
from numbers, so what the check should say of it is known."""

import math
import unittest

import numpy as np

from pythontk import CurveKey, KeyCurve, MotionCheck, MotionLimits, MotionTrack

FRAMES = list(range(1, 25))
#: The corners of a box of 2 x 4 x 6 centimeters about its origin.
BOX = np.array([(x, y, z) for x in (-1, 1) for y in (-2, 2) for z in (-3, 3)], float)


def turned(axis, degrees):
    a, t = np.asarray(axis, float) / np.linalg.norm(axis), math.radians(degrees)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * k @ k


def placed(r=np.eye(3), t=(0, 0, 0), s=(1, 1, 1), lean=0.0):
    m, own = np.eye(4), np.diag(np.asarray(s, float))
    own[0, 1] = lean
    m[:3, :3], m[:3, 3] = r @ own, t
    return m


#: One that turns, flies off and is scaled unevenly.
FLIGHT = np.array([placed(turned((1, 2, 3), 9 * f), (f, 2 * f, 5 * math.sin(f)), (1, 2, 0.5)) for f in FRAMES])


def track(matrices=FLIGHT, points=BOX, name="|rig|box", id="", curves=None, **values):
    return MotionTrack(name, matrices, points, values, id, curves)


def changed(by, frames=range(len(FRAMES)), of=FLIGHT):
    """*of* with *by* laid on at the rows *frames*."""
    out = of.copy()
    for i in frames:
        out[i] = by(out[i])
    return out


class MotionCase(unittest.TestCase):
    def compare(self, now, was=None, limits=None, **given):
        now, was = ([t] if isinstance(t, MotionTrack) else t for t in (now, track() if was is None else was))
        return MotionCheck(FRAMES, was).compare(now, limits, **given)

    def codes(self, *args, **given):
        return [issue.code.partition(".")[2] for issue in self.compare(*args, **given).issues]


class StrayTest(MotionCase):
    """How far an object is from where it was."""

    def test_one_that_moves_as_it_did_is_ok(self):
        report = self.compare(track())
        self.assertTrue(report.ok)
        self.assertEqual((report.stray, report.issues), (0, []))

    def test_each_way_to_stray_is_measured_and_told_as_what_it_is(self):
        for by, amount, told in (
            (lambda m: placed(t=(0, 0.05, 0)) @ m, dict(moved=0.05), "moved 0.05 cm"),
            (lambda m: placed(turned((3, 0, 1), 1.0)) @ m, dict(turned=1.0), "turned 1 degrees"),
            (lambda m: m @ placed(s=(1, 1.01, 1)), dict(scaled=1.0), "scaled 1%"),
            (lambda m: m @ placed(lean=0.01), dict(sheared=0.286), "sheared 0.286 degrees"),
            (lambda m: m @ placed(s=(-1, 1, 1)), dict(mirrored=True, turned=None), "turned inside out"),
            (lambda m: m @ placed(s=(1, 1, 0)), dict(turned=None, scaled=100.0), "flat on one side"),
        ):
            with self.subTest(told=told):
                report = self.compare(track(changed(by, (4, 5, 6))))
                stray = report.strays[0]
                for name, value in amount.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(getattr(stray, name), value, 3)
                    else:
                        self.assertEqual(getattr(stray, name), value)
                self.assertEqual((stray.first, stray.frames), (5, 3))
                (issue,) = report.issues
                self.assertEqual((issue.code, issue.location), ("motion.strayed", "box"))
                self.assertIn(told, issue.message)
                self.assertIn("In 3 of 24 frames, from 5.", issue.message)

    def test_no_point_of_the_object_is_farther_and_one_is_as_far(self):
        """Two places with nothing in common, 300 times: corners settle it, for every point between is
        nearer than one of them."""
        rng = np.random.default_rng(3)
        inside = np.vstack([rng.uniform(-1, 1, (500, 3)) * (1, 2, 3), BOX])

        def anywhere():
            r = turned(rng.normal(size=3), rng.uniform(0, 180))
            return placed(r, rng.normal(size=3) * 50, rng.uniform(-3, 3, 3), rng.normal())

        for _ in range(300):
            a, b = anywhere(), anywhere()
            read = MotionCheck([1], [track(a[None])]).compare([track(b[None])], MotionLimits(reach=0)).strays[0]
            far = np.linalg.norm((b - a)[:3, :3] @ inside.T + (b - a)[:3, 3:], axis=0)
            self.assertAlmostEqual(read.distance, far.max(), 9)
            np.testing.assert_allclose(read.at, (a[:3, :3] @ inside.T + a[:3, 3:])[:, far.argmax()], atol=1e-9)

    def test_a_turn_counts_as_a_large_object_of_it_would_show(self):
        """A joint has no surface, and a hundredth of a degree of it is what hangs on it a meter out."""
        now = track(changed(lambda m: m @ placed(turned((1, 0, 0), 0.01)), of=np.tile(np.eye(4), (24, 1, 1))), None)
        was = track(np.tile(np.eye(4), (24, 1, 1)), None)
        report = self.compare(now, was)
        self.assertAlmostEqual(report.stray, 100 * math.radians(0.01), 6)
        self.assertIn("100 cm out from it", report.issues[0].message)
        self.assertEqual(self.compare(now, was, MotionLimits(reach=0)).stray, 0)

    def test_the_reach_is_centimeters_whatever_the_scale(self):
        small = np.tile(placed(s=(0.01, 0.01, 0.01)), (24, 1, 1))
        report = self.compare(track(changed(lambda m: m @ placed(turned((1, 0, 0), 0.01)), of=small), None), track(small, None))
        self.assertAlmostEqual(report.stray, 100 * math.radians(0.01), 6)

    def test_the_limit_is_what_is_held_to(self):
        now = track(changed(lambda m: placed(t=(0.05, 0, 0)) @ m))
        self.assertEqual(self.codes(now, limits=MotionLimits(stray=0.051)), [])
        self.assertEqual(self.codes(now, limits=MotionLimits(stray=0.049)), ["strayed"])
        self.assertAlmostEqual(self.compare(now, limits=MotionLimits(stray=math.inf)).stray, 0.05)
        self.assertEqual(self.compare(now, limits=MotionLimits(stray=None)).strays, [])

    def test_a_place_that_is_no_number_passes_no_limits(self):
        now = track(changed(lambda m: m * np.nan, (3, 7)))
        for limits in (None, MotionLimits(stray=None, value=None, missing=None), MotionLimits(stray=math.inf)):
            report = self.compare(now, limits=limits)
            self.assertFalse(report.ok)
            self.assertEqual(report.issues[0].message, "It stands at no finite number at frame 4.")

    def test_rounding_far_from_the_origin_is_no_drift(self):
        """At a kilometer a 32-bit place is off by 0.006 cm at every step it was worked out in; the same
        numbers held in 64 bits have no such excuse, and a real move of a millimeter has none either."""
        far = track(FLIGHT + placed(t=(1e5, 0, 0)) - np.eye(4))
        off, moved = (changed(lambda m: m + placed(t=(by, 0, 0)) - np.eye(4), of=far.matrices) for by in (0.03, 0.1))
        single = MotionCheck.SINGLE
        self.assertEqual(self.codes(track(off)._replace(rounding=single), far), [])
        self.assertEqual(self.codes(track(off), far._replace(rounding=single)), [])
        self.assertEqual(self.codes(track(off), far), ["strayed"])
        self.assertEqual(self.codes(track(moved)._replace(rounding=single), far._replace(rounding=single)), ["strayed"])

    def test_numbers_that_happen_to_fit_32_bits_are_forgiven_nothing(self):
        """An object nobody turned has whole numbers for axes, whoever holds them."""
        for r in (np.eye(3), np.round(turned((0, 0, 1), 90))):
            for limit in (None, MotionLimits(stray=math.inf)):
                was, now = (track(np.tile(placed(r, (1e5 + by, 0, 0)), (24, 1, 1))) for by in (0, 0.04))
                self.assertAlmostEqual(self.compare(now, was, limit).stray, 0.04)

    def test_the_rounding_of_the_first_frame_is_in_all_that_is_taken_from_it(self):
        rng = np.random.default_rng(1)
        far = np.array([placed(turned((0, 0, 1), 3 * f), (1e5 + f, 7e4, 300)) for f in FRAMES])
        off = far.copy()
        off[:, :3, 3] += rng.uniform(-0.012, 0.012, (24, 3))
        was, now = (track(m)._replace(rounding=MotionCheck.SINGLE) for m in (far, off))
        for from_first in (False, True):
            self.assertEqual(self.codes(now, was, from_first=from_first), [])
        now.matrices[9:, 0, 3] += 0.3
        self.assertEqual(self.codes(now, was, from_first=True), ["strayed"])

    def test_a_fixed_change_of_its_own_space_cancels_where_asked(self):
        """Another application's bone axes, a pivot frozen in: the same at every frame. What changes after
        the first one still shows."""
        axes = placed(turned((1, 1, 0), 90), (3, 0, 1))
        now = changed(lambda m: m @ axes)
        self.assertEqual(self.codes(track(now)), ["strayed"])
        self.assertEqual(self.codes(track(now), from_first=True), [])
        late = changed(lambda m: m @ placed(turned((0, 0, 1), 0.05)), (9,), now)
        report = self.compare(track(late), from_first=True)
        self.assertEqual([s.first for s in report.strays], [10])

    def test_the_first_frame_is_the_first_with_a_space_of_its_own(self):
        """One that grows from nothing has none until it is there."""
        was = FLIGHT.copy()
        was[:3, :3, :3] = 0
        report = self.compare(track(was @ placed(t=(5, 0, 0))), track(was), from_first=True)
        self.assertTrue(report.ok, report)

    def test_what_it_is_given_is_checked(self):
        with self.assertRaises(ValueError):
            MotionCheck([], [])
        with self.assertRaises(ValueError):
            MotionCheck([1, 2], [track()])
        with self.assertRaises(ValueError):
            MotionCheck(FRAMES, [track(visibility=[1, 1])])


class WhoTest(MotionCase):
    """Which object is which, and which fault is whose."""

    def test_an_id_follows_a_rename_and_a_new_parent(self):
        was = [track(name="|a", id="u1"), track(changed(lambda m: placed(t=(9, 0, 0)) @ m), name="|b", id="u2")]
        self.assertEqual(self.codes([was[0]._replace(name="|rig|b"), was[1]._replace(name="|a")], was), [])

    def test_a_path_is_known_through_a_namespace_and_a_copy_number(self):
        """Read from a file into a namespace, or beside what it was read from, every id is a new one."""
        was = [track(name="|rig", id="a"), track(changed(lambda m: placed(t=(9, 0, 0)) @ m), name="|rig|arm", id="b")]
        for names in (("|ns:rig", "|ns:rig|ns:arm"), ("|rig.001", "|rig.001|arm.001")):
            now = [t._replace(name=name, id=name) for t, name in zip(was, names)]
            report = self.compare(now[::-1], was)
            self.assertEqual((report.judged, report.issues), (2, []))

    def test_how_many_were_judged_is_told(self):
        """So that an ok which held nothing to anything is not taken for one that did."""
        was = [track(name=n, id=n) for n in ("|a", "|b", "|c")]
        self.assertEqual(self.compare(was[:2], was, MotionLimits(missing=None)).judged, 2)
        nobody = self.compare([], was, MotionLimits(missing=None))
        self.assertEqual((nobody.ok, nobody.judged), (True, 0))
        self.assertIn("nothing to compare", str(nobody))

    def test_a_path_is_known_by_the_most_of_it_that_names_one(self):
        was = [track(name="|rig|l|hand"), track(changed(lambda m: placed(t=(9, 0, 0)) @ m), name="|rig|r|hand")]
        under = [t._replace(name=f"|file{t.name}") for t in was]
        self.assertEqual(self.codes(under[::-1], was), [])
        self.assertEqual(self.codes([t._replace(name=n) for t, n in zip(under, ("|r|hand", "|l|hand"))], was), ["strayed"] * 2)

    def test_the_last_one_left_on_each_side_is_the_one(self):
        self.assertEqual(self.codes(track(name="|other")), [])

    def test_two_of_one_path_are_told_apart(self):
        was = [track(), track(changed(lambda m: placed(t=(9, 0, 0)) @ m))]
        self.assertEqual(self.codes(was, was), [])
        report = self.compare([was[0], track(changed(lambda m: placed(t=(0, 1, 0)) @ m, of=was[1].matrices))], was)
        self.assertEqual([i.location for i in report.issues], ["box (2)"])

    def test_objects_gone_and_new_are_told_once_with_what_is_under_them(self):
        names = ("|rig", "|rig|arm", "|rig|arm|hand", "|prop")
        was = [track(name=n, id=n) for n in names]
        report = self.compare(was[3:], was)
        self.assertEqual([(i.code, i.location, i.message) for i in report.issues], [("motion.missing", "rig", "The changed side does not have it. 2 under it follow.")])
        self.assertEqual(self.codes(was[3:], was, MotionLimits(missing=None)), [])
        self.assertEqual(self.codes(was, was[3:]), [])
        self.assertEqual(self.codes(was, was[3:], MotionLimits(added=0)), ["added"])

    def _arm(self, at=(), hand=()):
        """An arm that swings and the hand on it: *at* and *hand* are what is off at each."""
        arm = changed(lambda m: m @ placed(*at)) if at else FLIGHT
        own = placed(t=(5, 0, 0)) @ (placed(*hand) if hand else np.eye(4))
        return [track(arm, name="|arm", id="a"), track(arm @ own, name="|arm|hand", id="h")]

    def test_what_only_follows_its_parent_is_one_fault_with_it(self):
        turn = (turned((0, 0, 1), 2.0),)
        report = self.compare(self._arm(turn), self._arm())
        (issue,) = report.issues
        self.assertEqual(issue.location, "arm")
        self.assertTrue(issue.message.endswith("1 under it follows."))
        self.assertEqual({s.name: s.follows for s in report.strays}, {"|arm": "", "|arm|hand": "|arm"})

    def test_what_follows_is_known_whatever_the_scale_above_it(self):
        """A rig of another unit stands under a scale of a hundredth, and in 32 bits its numbers are rough."""
        for scale, rough in ((0.01, False), (0.01, True), (1e-4, True), ((1, 1, 0.001), False), (0, False)):
            with self.subTest(scale=scale, rough=rough):
                top = placed(s=(scale,) * 3 if isinstance(scale, (int, float)) else scale)
                top = top.astype(np.float32).astype(float) if rough else top
                rig = np.array([top @ placed(turned((0, 0, 1), 3 * f), (f, 0, 0)) for f in FRAMES])
                off = [placed(turned((0, 0, 1), 2 if f > 3 else 0), (0, 1, 0)) for f in FRAMES]
                sides = []
                for by in ([np.eye(4)] * 24, off):
                    run = np.array([b @ m for b, m in zip(by, rig)])
                    sides.append([track(run @ placed(t=(50 * n, 0, 0)), None, "|rig|a|b"[: 4 + 2 * n], str(n)) for n in range(3)])
                self.assertEqual([i.location for i in self.compare(sides[1], sides[0]).issues], ["rig"])

    def test_what_follows_is_known_from_the_first_frame_on_too(self):
        """The parent was off at the first frame already, by another amount at each: what is allowed there is
        no reason to call what hangs on it a fault. A fixed change of its own is none either."""
        off = np.array([placed(turned((0, 0, 1), 3 + f)) for f in FRAMES])
        own = np.array([placed(turned((0, 0, 1), 5 * f), (5, 0, 0)) for f in FRAMES])
        was = [track(FLIGHT, name="|arm", id="a"), track(FLIGHT @ own, name="|arm|hand", id="h")]
        for axes in (np.eye(4), placed(turned((1, 0, 0), 90))):
            now = [was[0]._replace(matrices=off @ FLIGHT), was[1]._replace(matrices=off @ FLIGHT @ own @ axes)]
            for from_first in (False, True) if (axes == np.eye(4)).all() else (True,):
                self.assertEqual([i.location for i in self.compare(now, was, from_first=from_first).issues], ["arm"])

    def test_a_drift_of_its_own_is_a_fault_of_its_own(self):
        turn = (turned((0, 0, 1), 2.0),)
        report = self.compare(self._arm(turn, (np.eye(3), (0, 1, 0))), self._arm())
        self.assertEqual(sorted(i.location for i in report.issues), ["arm", "hand"])


class ValueTest(MotionCase):
    """What else an object plays: any number a reader gives."""

    SHOWN = [1.0] * 24

    def test_a_number_off_at_some_frames_is_told_with_them(self):
        late = [1.0] * 10 + [0.0] * 3 + [1.0] * 11
        (issue,) = self.compare(track(visibility=late), track(visibility=self.SHOWN)).issues
        self.assertEqual((issue.code, issue.location), ("motion.value", "box.visibility"))
        self.assertEqual(issue.message, "0 at frame 11, where it was 1. In 3 of 24 frames, from 11.")

    def test_many_numbers_a_frame_are_one_value_and_the_one_off_is_named(self):
        tint = np.linspace(0, 1, 72).reshape(24, 3)
        off = tint.copy()
        off[7, 2] += 0.5
        report = self.compare(track(tint=off), track(tint=tint))
        self.assertEqual([i.location for i in report.issues], ["box.tint[2]"])
        report = self.compare(track(tint=tint[:, :2]), track(tint=tint))
        self.assertEqual([i.location for i in report.issues], ["box.tint: how many"])

    def test_a_limit_is_one_number_or_one_by_name(self):
        was = track(lens=np.full(24, 35.0), glow=np.full(24, 1.0))
        now = track(lens=np.full(24, 35.4), glow=np.full(24, 1.4))
        self.assertEqual(self.codes(now, was), ["value"] * 2)
        self.assertEqual(self.codes(now, was, MotionLimits(value=0.5)), [])
        self.assertEqual([i.location for i in self.compare(now, was, MotionLimits(value={"lens": 0.5})).issues], ["box.glow"])
        self.assertEqual(self.codes(now, was, MotionLimits(value={"lens": 0.5, "glow": None})), [])
        self.assertEqual(self.codes(now, was, MotionLimits(value=None)), [])

    def test_a_value_gone_is_missing_and_no_number_is_no_match(self):
        was = track(lens=np.full(24, 35.0))
        report = self.compare(track(), was)
        told = [(i.code, i.location, i.message) for i in report.issues]
        self.assertEqual(told, [("motion.missing", "box.lens", "The changed side does not have it.")])
        self.assertEqual(self.codes(track(lens=np.full(24, np.nan)), was), ["value"])
        nothing = track(lens=np.full(24, np.nan))
        self.assertEqual(self.codes(nothing, nothing), [])
        self.assertEqual(self.codes(track(), was, MotionLimits(value={"lens": None})), [])

    def test_a_number_is_forgiven_what_its_reader_says_it_cannot_hold(self):
        was, now = (track(lens=np.full(24, 100000.0 + by)) for by in (0, 0.03125))
        self.assertEqual(self.codes(now, was), ["value"])
        self.assertEqual(self.codes(now._replace(rounding=MotionCheck.SINGLE), was), [])

    def test_a_reader_with_nothing_to_read_at_some_frame_is_a_change(self):
        """None is what a reader answers there; nowhere anything is no value at all."""
        was = track(grip=[(1.0, 2.0)] * 24, lens=[None] * 24)
        self.assertEqual(sorted(MotionCheck(FRAMES, [was]).tracks[0].values), ["grip"])
        self.assertEqual(self.codes(was, was), [])
        for held in (slice(0, 1), slice(4, 6)):
            run = [(1.0, 2.0)] * 24
            run[held] = [None] * len(run[held])
            now = track(grip=run)
            self.assertEqual(self.codes(now, was), ["value"])
            self.assertEqual(self.codes(was, now), ["value"])

    def test_one_value_off_alike_under_one_object_is_one_fault(self):
        names = ("|rig", "|rig|arm", "|rig|arm|hand")
        was, now = ([track(name=n, visibility=run) for n in names] for run in (self.SHOWN, [0.0] * 24))
        (issue,) = self.compare(now, was).issues
        self.assertEqual(issue.location, "rig.visibility")
        self.assertTrue(issue.message.endswith("2 under it follow."))

    def test_values_off_by_other_amounts_are_faults_of_their_own(self):
        names = ("|rig", "|rig|arm")
        was = [track(name=n, glow=[1.0] * 24, visibility=run) for n, run in zip(names, (self.SHOWN, [0.0] * 24))]
        for now in (
            [t._replace(values={**t.values, "glow": [by] * 24}) for t, by in zip(was, (1.5, 40.0))],
            [t._replace(values={**t.values, "visibility": was[n - 1].values["visibility"]}) for n, t in enumerate(was)],
        ):
            self.assertEqual(self.codes(now, was), ["value"] * 2)


class CurveTest(MotionCase):
    """The curves the channels play: what a drift is explained by, and what may be asked of them."""

    HILL = KeyCurve([CurveKey(1, 0.0), CurveKey(12, 40.0), CurveKey(24, 0.0)], weighted=False)
    LEANT = HILL.with_handle(1, "out", (1.0, 3.0), unify=False)

    def _track(self, curve, **given):
        """One turned about z by *curve*, and nothing else."""
        plays = [curve.evaluate(f) if isinstance(curve, KeyCurve) else curve for f in FRAMES]
        given = {"curves": {"rotateZ": curve, "translateX": 0.0}, **given}
        return track(np.array([placed(turned((0, 0, 1), v)) for v in plays]), name="|arm", **given)

    def test_a_drift_names_the_curve_and_the_key_that_make_it(self):
        (issue,) = self.compare(self._track(self.LEANT), self._track(self.HILL)).issues
        self.assertEqual(issue.code, "motion.strayed")
        self.assertTrue(issue.message.endswith("Its rotateZ is 5.33 off at frame 16: the out tangent of key 12."), issue.message)

    def test_from_the_first_frame_on_the_curve_told_is_the_one_that_changed_after_it(self):
        """A key moved at the first frame shows at the others; a channel off by one amount throughout is
        the fixed change that was allowed."""
        was = self._track(self.HILL)
        now = self.HILL.with_keys_moved([0], 0, 4)
        now = self._track(now, curves={"rotateZ": now, "translateX": 7.0})
        (issue,) = self.compare(now, was, from_first=True).issues
        self.assertTrue(issue.message.endswith("Its rotateZ is 4 off at frame 1: the value of key 1."), issue.message)

    def test_one_whose_curve_became_a_number_and_one_whose_curve_is_gone(self):
        report = self.compare(self._track(0.0), self._track(self.HILL))
        self.assertIn("Its rotateZ is 40 off at frame 12", report.issues[0].message)
        report = self.compare(self._track(0.0, curves={}), self._track(self.HILL), limits=MotionLimits(curve=0.1))
        # The curve is what is missed: a number nobody keyed played nothing.
        self.assertEqual([(i.code, i.location) for i in report.issues][1:], [("motion.missing", "arm.rotateZ")])

    def test_a_channel_keyed_since_is_held_to_the_number_it_held(self):
        """Off between two frames alone, so that nothing but the curve tells."""
        spike = KeyCurve([CurveKey(t, v, interpolation="linear") for t, v in ((1, 2.0), (1.5, 100.0), (2, 2.0))])
        flat = KeyCurve([CurveKey(1, 2.0), CurveKey(24, 2.0)])
        asked = MotionLimits(curve=1e-3)
        for had, off in (({"translateY": 2.0}, 98), ({}, 98), ({"translateY": 1.5}, 98.5)):
            was, now = (track(curves={"translateX": self.HILL, **more}) for more in (had, {"translateY": spike}))
            report = self.compare(now, was, asked)
            self.assertEqual([i.location for i in report.issues], ["box.translateY"])
            self.assertEqual((report.curves[0].gap.distance, report.curves[0].gap.time), (off, 1.5))
            self.assertIn("it has keys, where it", report.issues[0].message)
            self.assertEqual(self.codes(now._replace(curves={"translateX": self.HILL, "translateY": flat}), was, asked), [] if off == 98 else ["curve"])
        # What a constraint drove has no number, and its bake is none's fault.
        was = track(curves={"translateY": math.nan})
        self.assertEqual(self.codes(track(curves={"translateY": spike}), was, asked), [])
        self.assertEqual(self.codes(was, track(curves={"translateY": spike}), asked), ["missing"])

    def test_a_curve_put_behind_a_layer_is_told_once(self):
        """What the parts of a channel play together no curve says; the place does."""
        was, still = track(curves={"tx": self.HILL}), track(curves={"tx": 2.0})
        parts = {"tx": math.nan, "tx (base)": self.HILL, "tx (sway)": KeyCurve([CurveKey(1, 2.0), CurveKey(40, 90.0)])}
        asked = MotionLimits(curve=1e-3)
        report = self.compare(track(curves=parts), was, asked)
        self.assertEqual([(i.code, i.location) for i in report.issues], [("motion.missing", "box.tx")])
        # On a channel that held a number, what a layer keys is held to it.
        self.assertIn(("motion.curve", "box.tx (sway)"), [(i.code, i.location) for i in self.compare(track(curves=parts), still, asked).issues])

    def test_a_number_set_anew_is_told_as_one(self):
        was = self._track(self.HILL)
        now = track(was.matrices + placed(t=(7, 0, 0)) - np.eye(4), name="|arm", curves={"rotateZ": self.HILL, "translateX": 7.0})
        (issue,) = self.compare(now, was, MotionLimits(curve=1e-3)).issues
        self.assertTrue(issue.message.endswith("Its translateX is 7 off at frame 1: it holds 7, where it held 0."), issue.message)

    def test_any_time_is_outside_the_frames_read_too(self):
        """A key past the last one, and what the curve does past its ends."""

        def line(*keys, **ends):
            return KeyCurve([CurveKey(float(t), float(v), (-1, 0), (1, 0), "linear") for t, v in keys], **ends)

        was = line((1, 0), (24, 10))
        for now, distance, said in (
            (line((1, 0), (24, 10), (40, 500)), 490, "the key added at 40"),
            (line((-20, 500), (1, 0), (24, 10)), 500, "the key added at -20"),
            (line((1, 0), (24, 10), post_infinity="cycle"), 10, "after its last key it is cycle, where it was constant"),
            (line((1, 0), (24, 10), pre_infinity="linear"), 10, "before its first key it is linear, where it was constant"),
        ):
            with self.subTest(said):
                before, after = (track(curves={"tx": c}) for c in (was, now))
                self.assertEqual(self.codes(after, before), [])
                (issue,) = self.compare(after, before, MotionLimits(curve=1e-3)).issues
                self.assertTrue(issue.message.endswith(f"{said}; the limit is 0.001."), issue.message)
                self.assertAlmostEqual(self.compare(after, before, MotionLimits(curve=1e-3)).curves[0].gap.distance, distance, 2)

    def test_a_curve_is_forgiven_what_its_reader_says_it_cannot_hold(self):
        was = KeyCurve([CurveKey(1, 0.0), CurveKey(24, 100000.0)])
        now = was.with_keys_moved([1], 0, 0.03125)
        asked = MotionLimits(stray=None, curve=1e-3, keys=1e-3)
        before, after = (track(curves={"tx": c}) for c in (was, now))
        self.assertEqual(self.codes(after, before, asked), ["curve", "keys"])
        self.assertEqual(self.codes(after._replace(rounding=MotionCheck.SINGLE), before, asked), [])

    def test_what_curves_play_is_asked_by_a_limit(self):
        """Off by default: between the frames a bake may do as it likes."""
        moved = self.HILL.copy()
        moved.keys.insert(1, CurveKey(5.5, self.HILL.evaluate(5.5) + 0.3))
        near = [CurveKey(f, self.HILL.evaluate(f), interpolation="linear") for f in FRAMES]
        baked = KeyCurve(near, weighted=False)
        was = self._track(self.HILL)
        self.assertEqual(self.codes(self._track(baked), was), [])
        (issue,) = self.compare(self._track(baked), was, MotionLimits(curve=1e-3)).issues
        self.assertEqual((issue.code, issue.location), ("motion.curve", "arm.rotateZ"))
        self.assertEqual(self.codes(self._track(baked), was, MotionLimits(curve=1.0)), [])
        self.assertEqual(self.codes(self._track(baked), was, MotionLimits(curve={"rotateZ": 1.0})), [])
        self.assertEqual(self.codes(self._track(baked), was, MotionLimits(curve={"translateX": 1e-3})), [])

    def test_a_curve_told_as_the_cause_is_not_told_again(self):
        self.assertEqual(self.codes(self._track(self.LEANT), self._track(self.HILL), MotionLimits(curve=1e-3)), ["strayed"])
        # But what it does outside the frames is another fault.
        late = self.LEANT.copy()
        late.keys.append(CurveKey(60, 900.0))
        self.assertEqual(self.codes(self._track(late), self._track(self.HILL), MotionLimits(curve=1e-3)), ["strayed", "curve"])

    def test_a_value_names_its_own_curve(self):
        was, now = (
            track(name="|cam", curves={"lens": c, "zoom": c.with_values_mapped(5)}, lens=[c.evaluate(f) for f in FRAMES]) for c in (self.HILL, self.LEANT)
        )
        (issue,) = self.compare(now, was, MotionLimits(curve={"lens": 1e-3})).issues
        self.assertEqual(issue.location, "cam.lens")
        self.assertTrue(issue.message.endswith("Its curve is 5.33 off at frame 16: the out tangent of key 12."), issue.message)

    def test_what_was_authored_is_asked_by_a_limit(self):
        """A key set on the curve plays the same and was not there; channels keyed on one side alone count."""
        kept = MotionLimits(keys=1e-4)
        was = self._track(self.HILL)
        self.assertEqual(self.codes(self._track(self.HILL), was, kept), [])
        flat = self._track(self.HILL, curves={"rotateZ": self.HILL, "translateX": KeyCurve([CurveKey(1, 0.0)])})
        self.assertEqual(self.codes(flat, was), [])
        (issue,) = self.compare(flat, was, kept).issues
        self.assertEqual((issue.code, issue.location), ("motion.keys", "arm"))
        self.assertEqual(issue.message, "translateX: it has keys, where it had none.")
        new = self._track(self.HILL, curves={**was.curves, "shearXY": self.HILL})
        self.assertEqual(self.codes(new, was, kept), ["keys"])
        issues = self.compare(self._track(self.LEANT), was, kept).issues
        self.assertEqual(issues[-1].message, "rotateZ: the out tangent of key 12 changed.")

    def test_curves_nobody_read_cannot_be_asked(self):
        for limits in (MotionLimits(curve=0.1), MotionLimits(keys=0.1)):
            with self.assertRaises(ValueError):
                self.compare(track(), track(), limits)

    def test_one_moved_in_time_or_to_another_rate_is_laid_over_the_original(self):
        """Read at its own frames, the rows are the original's, and so are its curves laid back."""
        every = MotionLimits(curve=1e-6, keys=1e-6)
        for rate, start in ((1.0, 100.0), (1.25, 0.0)):
            later = [rate * f + start for f in FRAMES]
            curve = self.HILL.with_times_mapped(rate, start)
            now = self._track(self.HILL, curves={"rotateZ": curve, "translateX": 0.0})
            self.assertEqual(self.codes(now, self._track(self.HILL), every, frames=later), [])
        bent = [f * f for f in FRAMES]
        self.assertEqual(self.codes(self._track(self.HILL), self._track(self.HILL), frames=bent), [])
        with self.assertRaises(ValueError):
            self.compare(self._track(self.HILL), self._track(self.HILL), every, frames=bent)
        with self.assertRaises(ValueError):
            self.compare(self._track(self.HILL), self._track(self.HILL), frames=[1, 2])


class ReportTest(MotionCase):
    def test_it_prints_as_a_few_lines(self):
        lines = str(self.compare(track(changed(lambda m: placed(t=(2, 0, 0)) @ m, (3,))))).splitlines()
        self.assertEqual(lines[0], "motion: 1 object, worst 2 cm, over 24 frames (1 to 24): 1 fault")
        self.assertEqual(len(lines), 2)
        many = [track(name=f"|o{i}", id=str(i)) for i in range(14)]
        off = [t._replace(matrices=t.matrices + 1) for t in many]
        self.assertEqual(str(self.compare(off, many)).splitlines()[-1], "  and 4 more")

    def test_names_are_as_short_as_tells_them_apart(self):
        was = [track(name=n, id=n) for n in ("|a|hand", "|b|hand", "|b|foot")]
        off = [t._replace(matrices=t.matrices + placed(t=(1, 0, 0)) - np.eye(4)) for t in was]
        self.assertEqual({i.location for i in self.compare(off, was).issues}, {"a|hand", "b|hand", "foot"})


if __name__ == "__main__":
    unittest.main()

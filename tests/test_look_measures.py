# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.core_utils.engines.lighting.look_match.measures: what a match is scored on."""

import json
import math
import os
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image

from pythontk.core_utils.engines.lighting.look_match.measures import LookMeasures, LookScore
from pythontk.core_utils.engines.lighting.look_match.target import LookRegion, LookTarget


def _target(regions, focus=None):
    d = tempfile.mkdtemp(prefix="look_measures_")
    path = os.path.join(d, "ref.png")
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(path)
    return d, LookTarget(path, regions, focus=focus)


class TestLookMeasures(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.ref = (0.2 + 0.3 * rng.random((40, 60, 3))).astype(
            np.float32
        )  # display sRGB 0..1
        self.box = LookRegion(
            "box",
            "area",
            {"rect": [0.25, 0.25, 0.75, 0.75]},
            measures=["mean", "peak", "footprint", "chroma", "hue", "warmth"],
        )
        self.dir, self.target = _target([self.box])
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def score(self, ours, target=None):
        return LookScore(ours, self.ref, target or self.target)

    def test_identical_frames_score_zero(self):
        score = self.score(self.ref.copy())
        for result in score.region("box").values():
            np.testing.assert_allclose(result.residuals, 0.0, atol=1e-6)
            self.assertAlmostEqual(result.score, 0.0, places=6)

    def test_a_brighter_region_scores_its_ratio(self):
        ours = self.ref.copy()
        ours[10:30, 15:45] *= 1.5
        mean = self.score(ours).region("box")["mean"]
        self.assertAlmostEqual(mean.score, math.log(1.5), delta=0.02)
        self.assertGreater(mean.ours, mean.ref)

    def test_peak_reads_the_brightest_percent(self):
        ours = self.ref.copy()
        ours[20, 30] = 1.0  # one hot pixel: ~0.17% of the region, inside its top 1%
        result = self.score(ours).region("box")
        self.assertGreater(result["peak"].score, 0.05)
        self.assertAlmostEqual(result["mean"].score, 0.0, delta=0.01)

    def test_footprint_sees_a_wider_highlight(self):
        ref = self.ref.copy()
        ref[18:22, 28:32] = 0.95  # a small highlight
        ours = ref.copy()
        ours[14:26, 22:38] = 0.95  # the same level, spread wider
        result = LookScore(ours, ref, self.target).region("box")
        self.assertGreater(result["footprint"].score, 0.5)

    def test_a_warmer_region_scores_warmth_and_hue(self):
        ours = self.ref.copy()
        ours[..., 0] *= 1.2
        ours[..., 2] *= 0.8
        result = self.score(ours).region("box")
        self.assertGreater(result["warmth"].score, 0.0)
        self.assertNotAlmostEqual(result["hue"].score, 0.0, places=2)

    def summed(self, ours, ref, *regions):
        d, target = _target(regions or [LookRegion("all", "area", {"rect": [0, 0, 1, 1]})])
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        return LookScore(ours, ref, target).summary()

    @staticmethod
    def flat(*color):
        return np.full((40, 60, 3), color, np.float32)

    def test_another_color_as_bright_is_off(self):
        """Green against magenta: as much color, neither warmer, and as bright. Read by
        amount of color and warmth alone, it was within tolerance."""
        green, magenta = self.flat(0.345, 0.477, 0.448), self.flat(0.526, 0.408, 0.441)
        wall = LookRegion("all", "quad", {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]]})
        for regions in ((), (wall,)):
            (row,) = self.summed(green, magenta, *regions)
            with self.subTest(row["kind"]):
                self.assertEqual((row["within"], row["worst"], row["colour"]), (False, "tint", "green"))
                self.assertLess(abs(row["brightness"]), 0.04)
        self.assertEqual(self.summed(magenta, green)[0]["colour"], "magenta")

    def test_a_gray_one_step_bluer_is_no_color_that_is_off(self):
        """It was called vivid: a ratio of two amounts of color near none."""
        for gray in (128, 41, 5):
            ref = self.flat(gray, gray, gray) / 255
            (row,) = self.summed(ref + np.float32([0, 0, 1 / 255]), ref)
            self.assertEqual((row["within"], row["colour"]), (True, ""), gray)

    def test_a_color_that_is_off_has_its_word(self):
        gray, red = self.flat(0.48, 0.48, 0.48), self.flat(0.6, 0.35, 0.35)
        for words, ours, ref in (
            ("warm, vivid", self.flat(0.54, 0.48, 0.38), gray),
            ("cool, vivid", self.flat(0.42, 0.48, 0.56), gray),
            ("cool, dull", gray, self.flat(0.54, 0.48, 0.38)),
            ("dull", self.flat(0.53, 0.40, 0.40), red),
            ("vivid", red, self.flat(0.53, 0.40, 0.40)),
        ):
            (row,) = self.summed(ours, ref)
            with self.subTest(words):
                self.assertEqual((row["within"], row["colour"]), (False, words))

    def test_a_color_within_the_tolerance_has_no_word(self):
        """Its two parts within the tolerance, the difference in how much color
        there is was past it: within, and "dull"."""
        base, words = np.float32([0.55, 0.45, 0.40]), []
        rng = np.random.default_rng(0)
        told = np.float32([[-0.03156, 0.01033, 0.03417]])  # the one that was called dull
        for shift in np.concatenate([told, rng.uniform(-0.04, 0.04, (120, 3)).astype(np.float32)]):
            (row,) = self.summed(self.flat(*np.clip(base + shift, 0, 1)), self.flat(*base))
            if row["within"]:
                words.append(row["colour"])
        self.assertGreater(len(words), 20)
        self.assertEqual(set(words), {""})

    def test_brighter_alone_is_no_other_color(self):
        ref = self.flat(0.4, 0.3, 0.2)
        d, target = _target([LookRegion("all", "area", {"rect": [0, 0, 1, 1]})])
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        tint = LookScore(ref * np.float32(1.1), ref, target).region("all")["tint"]
        self.assertLess(tint.miss, 0.1)
        self.assertEqual(tint.residuals.shape, (2,))  # both directions, for a fit to follow

    def test_a_quads_color_leaves_out_what_stands_in_front_of_it(self):
        pole = [{"rect": [0, 0, 0.5, 1]}]
        wall = LookRegion(
            "wall",
            "quad",
            {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "grid": [6, 4]},
            exclude={"ours": pole, "ref": pole},
        )
        ours = self.flat(0.4, 0.4, 0.4)
        ours[:, :30] = (0.8, 0.1, 0.1)
        self.assertTrue(self.summed(ours, self.flat(0.4, 0.4, 0.4), wall)[0]["within"])

    def test_a_target_saved_with_the_old_color_measures_scores_as_it_did(self):
        y, x = np.mgrid[0:40, 0:60].astype(np.float32)
        ref = np.stack([0.3 + 0.004 * x, 0.35 + 0.002 * y, 0.4 - 0.003 * x], axis=-1).astype(np.float32)
        ours = ref * np.float32([1.2, 1.0, 0.8])
        box = {"rect": [0.25, 0.25, 0.75, 0.75]}
        saved = {
            "version": 1,
            "reference": self.target.reference,
            "regions": [
                {"name": "old", "kind": "area", "ours": box, "measures": ["mean", "peak", "chroma", "warmth"]},
                {"name": "hue", "kind": "area", "ours": box, "measures": ["hue"]},
            ],
        }
        path = os.path.join(self.dir, "target.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(saved, f)
        score = LookScore(ours, ref, LookTarget.load(path))
        for region, measure, expected in (
            ("old", "mean", 0.0331806),
            ("old", "peak", 0.0381046),
            ("old", "chroma", 0.632527),
            ("old", "warmth", 2.852629),
            ("hue", "hue", -17.704532),
        ):
            self.assertAlmostEqual(score.region(region)[measure].score, expected, places=4, msg=measure)
        old, hue = score.summary()
        self.assertEqual((old["within"], old["worst"], old["colour"]), (False, "chroma", "warm, vivid"))
        self.assertAlmostEqual(old["miss"], 0.632527, places=4)
        self.assertEqual((hue["within"], hue["worst"], hue["colour"]), (False, "hue", ""))
        self.assertAlmostEqual(hue["miss"], 0.590151, places=4)

    def test_what_was_not_measured_is_neither_right_nor_wrong(self):
        """A frame of no numbers read as within tolerance, and so did a surface with
        everything cut out of it."""
        whole = [{"rect": [0, 0, 1, 1]}]
        corners = {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]]}
        area, wall = (LookRegion(n, k, s) for n, k, s in (("a", "area", {"rect": [0, 0, 1, 1]}), ("w", "quad", corners)))
        hidden = LookRegion("h", "quad", corners, exclude={"ours": whole, "ref": whole})
        nowhere = LookRegion("n", "area", {"rect": [0.5, 0.5, 0.5, 0.5]})
        line = LookRegion("l", "line", {"line": [[0.1, 0.5], [0.9, 0.5]]})
        for bad in (np.nan, np.inf):
            broken = self.ref.copy()
            broken[20, 30] = bad
            for ours, ref, who in ((broken, self.ref, "our frame"), (self.ref, broken, "the reference")):
                for row in self.summed(ours, ref, area, wall, line):
                    with self.subTest(bad=bad, who=who, region=row["region"]):
                        self.assertIsNone(row["within"])
                        self.assertIn(who, row["reason"])
                        self.assertEqual((row["miss"], row["brightness"], row["colour"]), (None, None, ""))
        for row in self.summed(self.ref, self.ref, hidden, nowhere):
            with self.subTest(row["region"]):
                self.assertIsNone(row["within"])
                self.assertIn("nothing", row["reason"])
        self.assertEqual(self.summed(self.ref, self.ref, area)[0]["reason"], "")

    def test_what_weighs_nothing_is_no_part_of_the_cost(self):
        """Nothing times no number is no number: weighing the region 0, as a fit
        advises, left the cost without one."""
        torn = self.ref.copy()
        torn[:10, :10] = np.nan
        bad = LookRegion("bad", "area", {"rect": [0, 0, 0.16, 0.24]}, weight=0)
        good = LookRegion("good", "area", {"rect": [0.5, 0.5, 1, 1]})
        d, target = _target([bad, good])
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        score = LookScore(torn * 1.5, self.ref, target)
        self.assertEqual(list(score.unmeasured()), ["bad"])
        self.assertGreater(score.cost(), 0)
        self.assertTrue(np.isfinite(score.residuals(0.1, {"(frame)": 0})).all())
        self.assertEqual(score.residuals(0.1, {"(frame)": 0, "good": 0}).size, 0)

    def test_the_whole_frame_is_measured_on_the_pixels_that_are_numbers(self):
        """One that is none, in no region, left the frame unmeasured, and a panel
        has no weight for that: it could not fit at all."""
        torn, dim = self.ref.copy(), self.ref * 0.5
        torn[0, 0] = np.nan
        dim[5, 7] = np.inf
        d, target = _target([self.box], focus="box")
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        score = LookScore(dim, torn, target)
        self.assertEqual(score.unmeasured(), {})
        whole = LookScore(self.ref * 0.5, self.ref, target).frame()
        for name, result in score.frame().items():
            self.assertAlmostEqual(result.score, whole[name].score, delta=0.02, msg=name)
        nothing = LookScore(self.ref * np.nan, self.ref, target)
        self.assertIn("our frame", nothing.unmeasured()["(frame)"])

    def test_a_frame_that_is_no_color_picture_is_refused_in_words(self):
        alpha = np.dstack([self.ref, np.ones((40, 60), np.float32)])
        for frame in (alpha, self.ref[..., 0], self.ref[..., :1]):
            with self.subTest(frame.shape), self.assertRaisesRegex(ValueError, "display_at"):
                LookScore(frame, frame, self.target)

    def test_misses_of_both_signs_do_not_cancel(self):
        """Half of a line too bright and half too dark read as 1% off."""
        line = LookRegion("ramp", "line", {"line": [[0, 0.5], [1, 0.5]]})
        ref = self.flat(0.4, 0.4, 0.4)
        ours = ref.copy()
        ours[:, :30] *= 1.6
        ours[:, 30:] /= 1.6
        (row,) = self.summed(ours, ref, line)
        self.assertGreater(abs(row["brightness"]), 0.3)
        self.assertFalse(row["within"])

    def test_a_table_row_says_how_far_out_it_is(self):
        score = self.score(self.ref * np.float32([1.2, 1, 0.8]))
        rows = {r["measure"]: r["miss"] for r in score.rows() if r["region"] == "box"}
        self.assertEqual(rows, {n: r.miss for n, r in score.region("box").items()})

    def test_a_whole_frame_measure_that_is_registered_is_taken(self):
        measures = LookMeasures.default()
        measures.register(
            "off_subject",
            "frame",
            lambda o, r, ours_focus=None, ref_focus=None, **_: (float(o[~ours_focus].mean()), float(r[~ref_focus].mean())),
        )
        d, target = _target([self.box], focus="box")
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        frame = LookScore(self.ref * 0.5, self.ref, target, measures=measures).frame()
        self.assertLess(frame["off_subject"].score, -0.3)

    def test_a_measure_is_given_the_context_it_names(self):
        """One that names the masks alone, as the class says a frame's are, met
        with an argument it does not know, and no region was scored."""
        measures = LookMeasures.default()
        measures.register("masks", "frame", lambda o, r, ours_focus=None, ref_focus=None: (float(ours_focus.sum()), 1.0))
        measures.register("bare", ("frame", "area"), lambda o, r: (float(o.mean()), float(r.mean())))
        measures.register("curious", "frame", lambda o, r, **context: (float(len(context)), 1.0))
        box = LookRegion("box", "area", {"rect": [0.25, 0.25, 0.75, 0.75]}, measures=["bare"])
        d, target = _target([box], focus="box")
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        score = LookScore(self.ref * 0.5, self.ref, target, measures=measures)
        self.assertEqual(score.frame()["masks"].ours, 20 * 30)
        self.assertGreaterEqual(score.frame()["curious"].ours, 2)
        self.assertAlmostEqual(score.region("box")["bare"].score, math.log(0.5), delta=0.02)

    def test_a_line_profile_follows_the_light(self):
        line = LookRegion(
            "ramp",
            "line",
            {"line": [[0.1, 0.5], [0.9, 0.5]]},
            measures=["profile", "peak_floor"],
        )
        d, target = _target([line])
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        ours = self.ref.copy()
        ours[:, :30] *= 2.0  # brighter on the left half
        result = LookScore(ours, self.ref, target).region("ramp")
        res = result["profile"].residuals
        self.assertGreater(res[: len(res) // 3].mean(), 0.3)
        self.assertLess(abs(res[-len(res) // 3 :].mean()), 0.05)

    def test_a_quad_scores_masked_median_columns(self):
        quad = LookRegion(
            "board",
            "quad",
            {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "grid": [6, 4]},
            measures=["columns", "rows"],
            exclude={
                "ours": [{"rect": [0, 0, 1 / 6, 1]}],
                "ref": [{"rect": [0, 0, 1 / 6, 1]}],
            },
        )
        d, target = _target([quad])
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        ours = self.ref.copy()
        ours[:, :10] = 1.0  # a pole in front of the board, excluded on both sides
        result = LookScore(ours, self.ref, target).region("board")
        self.assertEqual(
            result["columns"].residuals.shape, (5,)
        )  # the excluded column is dropped
        np.testing.assert_allclose(result["columns"].residuals, 0.0, atol=0.02)
        self.assertEqual(result["rows"].residuals.shape, (4,))

    def test_focus_share_reads_where_the_brightest_light_lands(self):
        d, target = _target([self.box], focus="box")
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        ref = self.ref.copy()
        ref[12:28, 18:42] += 0.4  # the reference's brightest light is on the subject
        ours = self.ref.copy()
        ours[:8] += 0.4  # ours puts it at the top of the frame
        frame = LookScore(ours, ref, target).frame()
        self.assertLess(frame["focus_share"].score, -0.5)

    def test_frame_measures_without_a_focus(self):
        frame = self.score(self.ref * 0.5).frame()
        self.assertIn("median", frame)
        self.assertIn("p95", frame)
        self.assertNotIn("focus_share", frame)
        self.assertLess(frame["median"].score, -0.3)

    def test_a_tolerance_band_zeroes_small_misses(self):
        ours = self.ref.copy()
        ours[10:30, 15:45] *= 1.05
        score = self.score(ours)
        self.assertGreater(np.abs(score.residuals(tolerance=0.0)).max(), 0.01)
        tight = score.residuals(tolerance=0.0)
        loose = score.residuals(tolerance=0.2)
        self.assertLess(np.abs(loose).sum(), np.abs(tight).sum())

    def test_the_region_weight_scales_its_residuals(self):
        ours = self.ref * 1.3
        light = LookScore(ours, self.ref, self.target).residuals(tolerance=0.0)
        self.box.weight = 3.0
        heavy = LookScore(ours, self.ref, self.target).residuals(tolerance=0.0)
        self.assertAlmostEqual(
            np.abs(heavy).sum() / np.abs(light).sum(), 3.0, delta=0.6
        )

    def test_an_unknown_measure_is_named(self):
        bad = LookRegion("box", "area", {"rect": [0, 0, 1, 1]}, measures=["sparkle"])
        d, target = _target([bad])
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        with self.assertRaises(KeyError) as ctx:
            LookScore(self.ref, self.ref, target)
        self.assertIn("sparkle", str(ctx.exception))

    def test_a_measure_can_be_registered(self):
        measures = LookMeasures.default()
        measures.register(
            "max",
            "area",
            lambda o, r, **_: (float(o.max()), float(r.max())),
            unit="luma",
        )
        region = LookRegion("box", "area", {"rect": [0, 0, 1, 1]}, measures=["max"])
        d, target = _target([region])
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        result = LookScore(self.ref * 0.5, self.ref, target, measures=measures).region(
            "box"
        )["max"]
        self.assertLess(result.score, 0.0)

    def test_a_one_value_statistic_reads_as_a_number(self):
        """A profile left with one usable value (a quad with one column both
        sides keep): ``float`` of a 1-element array is a TypeError in numpy 2."""
        measures = LookMeasures.default()
        measures.register(
            "single",
            "area",
            lambda o, r, **_: (np.asarray([float(o.mean())]), np.asarray([float(r.mean())])),
        )
        region = LookRegion("box", "area", {"rect": [0, 0, 1, 1]}, measures=["single"])
        d, target = _target([region])
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        (row,) = [
            r for r in LookScore(self.ref * 0.5, self.ref, target, measures=measures).rows()
            if r["measure"] == "single"
        ]
        self.assertAlmostEqual(row["ours"], float(self.ref.mean()) * 0.5, places=5)
        self.assertIsInstance(row["ref"], float)

    def test_a_score_reads_the_regions_it_scored_after_the_target_changes(self):
        """A panel edits the target while an analysis runs: a region renamed or
        added after scoring raised KeyError from every reading of the score."""
        line = LookRegion("rim", "line", {"line": [[0.1, 0.1], [0.9, 0.9]]})
        d, target = _target([self.box, line])
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        score = LookScore(self.ref * 1.3, self.ref, target)
        before = (score.summary(), score.rows(), score.residuals(), score.cost())
        target.rename("box", "centre")
        target.add(LookRegion("late", "area", {"rect": [0, 0, 0.5, 0.5]}))
        summary, rows, residuals, cost = (
            score.summary(),
            score.rows(),
            score.residuals(),
            score.cost(),
        )
        self.assertEqual([r["region"] for r in summary], ["box", "rim"])
        self.assertEqual(summary, before[0])
        self.assertEqual(rows, before[1])
        np.testing.assert_array_equal(residuals, before[2])
        self.assertEqual(cost, before[3])

    def test_summary_rows_name_region_and_measure(self):
        rows = self.score(self.ref * 1.2).rows()
        self.assertTrue(
            any(r["region"] == "box" and r["measure"] == "mean" for r in rows)
        )
        self.assertTrue(any(r["region"] == "(frame)" for r in rows))

    def test_a_region_reads_as_one_line_a_person_can_act_on(self):
        """Within tolerance or not, how much brighter on screen, and a word for
        a colour that is off: what a panel's region table shows."""
        line = LookRegion("rim", "line", {"line": [[0.1, 0.1], [0.9, 0.9]]})
        d, target = _target([self.box, line])
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        same = LookScore(self.ref.copy(), self.ref, target).summary()
        self.assertEqual([r["region"] for r in same], ["box", "rim"])
        self.assertTrue(all(r["within"] for r in same))
        self.assertEqual([r["colour"] for r in same], ["", ""])

        ours = self.ref.copy()
        ours *= 1.5
        ours[..., 0] *= 1.25
        ours[..., 2] *= 0.7
        box, rim = LookScore(np.clip(ours, 0, 1), self.ref, target).summary()
        self.assertFalse(box["within"])
        self.assertGreater(box["brightness"], 0.3)  # about 40-50% brighter on screen
        self.assertIn("warm", box["colour"])
        self.assertIn(box["worst"], ("mean", "peak", "chroma", "warmth", "hue", "footprint"))
        self.assertGreater(rim["brightness"], 0.3)  # a line reads its profile's level
        dark = LookScore(self.ref * 0.5, self.ref, target).summary(tolerance=0.1)[0]
        self.assertLess(dark["brightness"], -0.3)
        plain = LookRegion("plain", "area", {"rect": [0.25, 0.25, 0.75, 0.75]})
        d, defaults = _target([plain])  # the default measures (no footprint)
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        (near,) = LookScore(self.ref * 1.05, self.ref, defaults).summary(tolerance=0.1)
        self.assertTrue(near["within"])
        self.assertAlmostEqual(near["brightness"], 0.05, delta=0.02)


if __name__ == "__main__":
    unittest.main(exit=False)

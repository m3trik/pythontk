# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.img_utils.image_check: whether two pictures are the same, where not, and why."""

import io
import math
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from pythontk import ImageCheck, ImageLimits, ImgUtils

try:
    import cv2  # noqa: F401
except ImportError:
    cv2 = None


def page(width=320, height=240):
    """A picture with what pictures have: a soft ramp, flat areas, sharp edges, text, vivid and dark parts."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    ramp = np.stack([0.25 + 0.3 * x / width, 0.3 + 0.2 * y / height, 0.35 - 0.1 * x / width], axis=-1)
    image = Image.fromarray((ramp * 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 120, 60), fill=(200, 80, 40))
    draw.rectangle((150, 20, 290, 100), fill=(12, 14, 18))
    draw.ellipse((40, 100, 140, 200), fill=(70, 130, 180))
    for row in range(5):
        draw.text((160, 110 + 20 * row), f"Rows of words, {row} of 5", fill=(230, 230, 230))
    return np.asarray(image, np.float32) / 255


def edited(picture, box, change):
    """*picture* with *change* made to its pixels in *box* (left, top, right, bottom)."""
    x0, y0, x1, y1 = box
    out = picture.copy()
    out[y0:y1, x0:x1] = change(out[y0:y1, x0:x1])
    return out


def reopened(picture, **options):
    held = io.BytesIO()
    Image.fromarray((picture * 255 + 0.5).astype(np.uint8)).save(held, **options)
    return np.asarray(Image.open(held).convert("RGB"), np.float32) / 255


class ImageCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = page()
        cls.rng = np.random.default_rng(1)

    def codes(self, report):
        return [issue.code[len("image.") :] for issue in report.issues]

    def says(self, codes, original, changed, limits=None, **options):
        """That *changed* is told apart from *original* by just *codes* (a string of words, "" for none)."""
        report = ImageCheck(original, **options).compare(changed, limits)
        self.assertEqual(self.codes(report), codes.split(), f"\n{report}")
        self.assertEqual(report.ok, not codes)
        return report


class TestTheSamePicture(ImageCheckTest):
    def test_what_does_not_show_passes(self):
        a = self.page
        noise = self.rng.normal(0, 1, a.shape)
        for name, changed in {
            "itself": a.copy(),
            "8 bits": np.round(a * 255).astype(np.uint8),
            "one code down": np.clip(a - 1 / 255, 0, 1),
            "dither": np.clip(a + self.rng.integers(-1, 2, a.shape) / 255, 0, 1),
            "grain": np.clip(a + noise * 4 / 255, 0, 1),
            "a lone pixel, 10 codes": edited(a, (60, 80, 61, 81), lambda v: v + 10 / 255),
            "a JPEG at 92, full color": reopened(a, format="JPEG", quality=92, subsampling=0),
            "a WebP, lossless": reopened(a, format="WEBP", lossless=True),
        }.items():
            with self.subTest(name):
                self.says("", a, changed.astype(np.float32) if changed.dtype != np.uint8 else changed)

    def test_every_way_to_hold_it_is_the_same_picture(self):
        a, gray = self.page, self.page[..., :1]
        solid = np.ones(a.shape[:2] + (1,), np.float32)
        for by in ImageCheck.READINGS:
            with self.subTest(by=by):
                self.says("", a, np.round(a * 65535).astype(np.uint16), by=by)
                self.says("", a, np.concatenate([a, solid], axis=2), by=by)
                self.says("", gray[..., 0], gray.repeat(3, axis=2), by=by)
                self.says("", np.concatenate([gray, solid / 2], 2), np.concatenate([gray.repeat(3, 2), solid / 2], 2), by=by)

    def test_a_difference_reads_the_same_either_way_round(self):
        b = edited(self.page, (30, 30, 50, 40), lambda v: v * 0.7)
        there, back = ImageCheck(self.page).compare(b), ImageCheck(b).compare(self.page)
        self.assertEqual(there.off, back.off)

    def test_the_smallest_pictures(self):
        dot, flat = np.full((1, 1, 3), 0.2, np.float32), np.zeros((3, 3, 3), np.float32)
        self.says("", dot, dot.copy())
        self.says("differs", dot, dot + 0.7)
        self.says("differs", flat, edited(flat, (1, 1, 2, 2), lambda v: v + 1))
        self.says("differs", self.page[:1], edited(self.page[:1], (30, 0, 31, 1), lambda v: 1 - v.round()))


class TestAPlaceThatDiffers(ImageCheckTest):
    """One pair for each size a difference is read at."""

    def test_each_size_of_fault_is_seen(self):
        a = self.page
        soft = np.mgrid[0:240, 0:320]
        stain = 1 - 0.1 * np.exp(-((soft[0] - 210) ** 2 + (soft[1] - 60) ** 2) / (2 * 10**2))
        for name, changed in {
            "a lone pixel": edited(a, (200, 60, 201, 61), lambda v: v + 0.9),
            "a dot turned into a comma": edited(a, (200, 60, 202, 63), lambda v: v + 0.6),
            "a faint wash over a small area": edited(a, (30, 25, 50, 45), lambda v: v + 6 / 255),
            "a soft stain": a * stain[..., None].astype(np.float32),
            "a seam down, one pixel wide": edited(a, (60, 120, 61, 180), lambda v: v * 0.6),
            "a seam across, one pixel wide": edited(a, (60, 150, 120, 151), lambda v: v * 0.6),
            "another word": edited(a, (160, 110, 200, 122), lambda v: v[:, ::-1]),
            "an area of another color, as bright": edited(a, (30, 25, 50, 45), lambda v: v * 0 + (0.63, 0.40, 0.5)),
            "a corner's pixel": edited(a, (0, 0, 1, 1), lambda v: v + 0.6),
        }.items():
            with self.subTest(name):
                self.says("differs", a, changed.astype(np.float32))

    def test_a_step_in_the_dark_is_no_more_than_one_in_the_light(self):
        """OKLab alone calls one code at black 6.7; a screen's black is not that dark."""
        for level in (0.0, 0.2, 0.9):
            with self.subTest(level):
                flat = np.full((40, 40, 3), level, np.float32)
                off = ImageCheck(flat).compare(edited(flat, (18, 18, 23, 23), lambda v: v + 1 / 255)).off
                self.assertTrue(0.2 < off < 0.5, off)

    def test_the_wider_it_is_the_less_it_may_be_off(self):
        """By number, where a difference is plain: 15 on one pixel, 3 over a spot and 1 over an area; a
        line one pixel wide, half of what a square of as many would count."""
        flat = np.full((60, 60), 0.5, np.float32)
        check = ImageCheck(flat, by="number")
        line = 0.15 / (15**0.5 / 2)
        for wide, high, most in ((1, 1, 0.15), (5, 5, 0.03), (15, 15, 0.01), (15, 1, line), (1, 15, line)):
            box = (20, 20, 20 + wide, 20 + high)
            with self.subTest(wide=wide, high=high):
                self.assertTrue(check.compare(edited(flat, box, lambda v: v + most * 0.98)).ok)
                self.assertFalse(check.compare(edited(flat, box, lambda v: v + most * 1.02)).ok)

    def test_by_number_one_channel_is_enough(self):
        """A third of a packed map: as wrong as all of it."""
        for channel in range(3):
            with self.subTest(channel):
                off = edited(self.page, (30, 25, 35, 30), lambda v: v + 0.04 * np.eye(3, dtype=np.float32)[channel])
                self.assertAlmostEqual(self.says("differs", self.page, off, by="number").off, 4.0, places=2)

    def test_a_place_is_boxed_and_told(self):
        a = np.full((300, 400, 3), 0.5, np.float32)
        b = edited(a, (100, 250, 130, 270), lambda v: v * 0 + (0.9, 0.1, 0.1))  # across the strips a read is cut in
        b = edited(b, (300, 20, 340, 24), lambda v: v + 0.1)
        report = self.says("differs", a, b)
        worst, other = report.spots
        for got, box in ((worst.box, (100, 250, 130, 270)), (other.box, (300, 20, 340, 24))):
            np.testing.assert_allclose(got, box, atol=2)
        self.assertGreater(worst.off, other.off)
        self.assertEqual(report.off, worst.off)
        np.testing.assert_allclose(worst.now, (0.9, 0.1, 0.1), atol=0.3)
        np.testing.assert_allclose(worst.was, (0.5, 0.5, 0.5), atol=1e-3)
        (issue,) = report.issues
        (small,) = self.says("differs", a, edited(a, (50, 50, 55, 55), lambda v: v * 0 + (0.9, 0.1, 0.1))).spots
        self.assertEqual((small.at, small.now), ((52, 52), (0.9, 0.1, 0.1)))  # as a spot 5 across is
        self.assertIn("2 places differ", issue.message)
        self.assertIn("3 allowed", issue.message)
        self.assertEqual(issue.location, f"({worst.box[0]}, {worst.box[1]})")

    def test_a_place_reads_alike_whatever_differs_elsewhere(self):
        """What lay beside a fault was read against fewer pixels where it was the row's last."""
        a = np.full((64, 400, 3), 0.4, np.float32)
        alone = edited(a, (100, 20, 106, 40), lambda v: v + 0.12)
        both = edited(alone, (380, 20, 382, 40), lambda v: v + 0.12)
        one, two = (ImageCheck(a).compare(changed).map[:, :200] for changed in (alone, both))
        np.testing.assert_allclose(one, two, atol=1e-5)

    def test_pieces_close_together_are_one_place(self):
        a = np.full((60, 60, 3), 0.2, np.float32)
        near = edited(edited(a, (10, 10, 12, 12), lambda v: v + 0.8), (17, 10, 19, 12), lambda v: v + 0.8)
        far = edited(edited(a, (10, 10, 12, 12), lambda v: v + 0.8), (40, 10, 42, 12), lambda v: v + 0.8)
        self.assertEqual(len(ImageCheck(a).compare(near).spots), 1)
        self.assertEqual(len(ImageCheck(a).compare(far).spots), 2)

    def test_a_line_that_winds_all_over_is_one_place(self):
        flat = np.full((120, 160, 3), 0.3, np.float32)
        wound = flat.copy()
        for row, y in enumerate(range(4, 110, 12)):  # back and forth, joined at one end and then the other
            wound[y : y + 3, 4:156] = 0.9
            wound[y : y + 13, 153:156] = 0.9 if row % 2 else wound[y : y + 13, 153:156]
            wound[y : y + 13, 4:7] = wound[y : y + 13, 4:7] if row % 2 else 0.9
        self.assertEqual(len(ImageCheck(flat).compare(wound, ImageLimits.exact()).spots), 1)
        wound[52:62, 100:112] = 0.3  # one row cut through
        self.assertEqual(len(ImageCheck(flat).compare(wound, ImageLimits.exact()).spots), 2)

    def test_where_the_reading_is_cut_changes_nothing(self):
        """A picture is read some rows at a time: a fault over a cut reads as it does elsewhere."""
        flat = np.full((600, 40, 3), 0.4, np.float32)
        offs = {
            top: ImageCheck(flat).compare(edited(flat, (10, top, 20, top + 6), lambda v: v + 0.1)).off
            for top in (60, 250, 253, 256, 509)
        }
        self.assertLess(max(offs.values()) - min(offs.values()), 1e-4, offs)


class TestOneReasonForAllOfIt(ImageCheckTest):
    def test_each_reason_is_one_issue(self):
        a = self.page
        light = ImgUtils.srgb_to_linear(a)
        for code, says, changed in (
            ("blank", "all (0, 0, 0)", a * 0),
            ("flipped", "upside down", a[::-1]),
            ("flipped", "mirrored", a[:, ::-1]),
            ("turned", "half way", a[::-1, ::-1]),
            ("turned", "to the left", np.rot90(a)),
            ("turned", "to the right", np.rot90(a, -1)),
            ("channels", "B, G, R", a[..., ::-1]),
            ("inverted", "green channel is inverted (a normal map", a * (1, -1, 1) + (0, 1, 0)),
            ("inverted", "red channel is inverted.", a * (-1, 1, 1) + (1, 0, 0)),
            ("inverted", "negative", 1 - a),
            ("encoded", "once more", ImgUtils.linear_to_srgb(a)),
            ("encoded", "taken off", light),
            ("brightness", "0.7 times as bright", ImgUtils.linear_to_srgb(light * 0.7)),
            ("tint", "1, 0.8, 0.7 times", ImgUtils.linear_to_srgb(light * (1, 0.8, 0.7))),
        ):
            with self.subTest(says):
                report = self.says(code, a, np.ascontiguousarray(changed, np.float32))
                self.assertIn(says, report.issues[0].message)

    def test_all_of_it_moved(self):
        grit = self.rng.random((50, 275, 3)).repeat(4, axis=0).repeat(4, axis=1).astype(np.float32)
        for name, picture in {"small": self.page, "past 1024 pixels": 0.7 * page(1100, 200) + 0.3 * grit}.items():
            for dx, dy, says in ((1, 0, "1 pixel right."), (-3, 2, "3 pixels left and 2 pixels down."), (0, -40, "40 pixels up.")):
                with self.subTest(name, dx=dx, dy=dy):
                    report = self.says("moved", picture, np.roll(picture, (dy, dx), (0, 1)))
                    self.assertIn(says, report.issues[0].message)
        icon = self.rng.random((24, 24, 3)).astype(np.float32)
        self.assertIn("1 pixel down.", self.says("moved", icon, np.roll(icon, 1, 0)).issues[0].message)

    def test_a_move_that_shows_one_way_only_is_told_that_way(self):
        """Columns that run the whole height look the same moved up or down."""
        columns = np.repeat(self.rng.random((1, 550, 3)), 200, axis=0).repeat(2, axis=1).astype(np.float32)
        report = self.says("moved", columns, np.roll(columns, 1, 1))
        self.assertEqual(report.issues[0].message, "All of it is moved 1 pixel right.")

    def test_what_is_wrong_besides_is_told_too(self):
        flipped = edited(self.page[::-1].copy(), (30, 30, 60, 50), lambda v: v * 0 + (0, 1, 0))
        report = self.says("flipped differs", self.page, flipped)
        self.assertTrue(report.issues[1].message.startswith("Besides that, 1 place differs"))
        np.testing.assert_allclose(report.spots[0].box, (30, 30, 60, 50), atol=2)

    def test_a_reason_for_part_of_it_is_none(self):
        for width in (160, 230):  # half of it, and most of it but less than four fifths
            with self.subTest(width):
                part = edited(self.page, (0, 0, width, 240), lambda v: v * 0.7)
                self.assertIsNone(self.says("differs", self.page, part).cause)

    def test_a_small_thing_moved_is_not_all_of_it_moved(self):
        """On an even ground one move explains it all, yet 1% of the picture is no whole."""
        flat = np.full((240, 320, 3), 0.3, np.float32)
        here, there = (edited(flat, (x, 100, x + 14, 114), lambda v: v + 0.5) for x in (100, 104))
        self.says("differs", here, there)

    def test_by_number_it_is_the_values_that_are_multiplied(self):
        report = self.says("brightness", self.page, self.page * 0.8, by="number")
        self.assertIn("0.8 times the original's values", report.issues[0].message)

    def test_another_picture_has_no_reason(self):
        other = self.rng.random(self.page.shape).astype(np.float32)
        self.says("differs", self.page, other)

    def test_a_caller_in_a_hurry_goes_without_the_reason(self):
        """What a panel shows while a slider moves: the same verdict, sooner."""
        check, changed = ImageCheck(self.page), self.page[::-1]
        with mock.patch("pythontk.img_utils.image_check.ImageCauses", side_effect=AssertionError("asked")):
            report = check.compare(changed, reason=False)
            turned = check.compare(np.rot90(self.page), reason=False)
        whole = check.compare(changed)
        self.assertEqual((self.codes(report), self.codes(turned)), (["differs"], ["size"]))
        self.assertEqual((report.off, report.share), (whole.off, whole.share))

    def test_no_reason_is_named_where_nothing_could_pass_the_limit(self):
        """A reason is what brings the rest within the limit: one that lets all pass lets any reason do."""
        wide, tall = (self.rng.random((h, w, 3)).astype(np.float32) for w, h in ((90, 60), (60, 90)))
        for off in (None, 100.0, math.inf):
            with self.subTest(off=off):
                self.says("size", wide, tall, ImageLimits(off=off))
                self.says("size", self.page, np.rot90(self.page), ImageLimits(off=off))
                self.assertIsNone(ImageCheck(self.page).compare(self.page[::-1], ImageLimits(off=off)).cause)
        self.says("size", wide * np.nan, tall * np.nan)  # and one that leaves nothing to compare holds for nothing

    def test_a_reason_that_cannot_hold_is_dropped_early(self):
        """Two 4K pictures of other things were read three times over, 40 seconds each."""
        a = page(64, 2048) * 0.9
        real, read = ImageCheck._off, []

        def counted(check, d, held, exact):
            read.append(len(d))
            return real(check, d, held, exact)

        far = page(64, 2048)[::-1, ::-1] * 0.5 + 0.5 * self.rng.random(a.shape, np.float32)
        near = a + 0.04 * np.sign(np.sin(np.mgrid[0:2048, 0:64][0] / 9))[..., None].astype(np.float32)
        for name, b, most in (("far off", far, 1.2), ("a little off all over", near, 1.9)):
            read.clear()
            with self.subTest(name), mock.patch.object(ImageCheck, "_off", counted), mock.patch.object(ImageCheck, "THREADS", 1):
                self.says("differs", a, b)
                self.assertLess(sum(read), 2048 * most)  # once, and at the most the start of two more

    def test_what_lies_under_a_clear_pixel_does_not_drop_a_reason(self):
        clear = np.ones(self.page.shape[:2] + (1,), np.float32)
        clear[:, 160:] = 0
        a, b = (np.concatenate([v, clear], 2) for v in (self.page, ImgUtils.linear_to_srgb(ImgUtils.srgb_to_linear(self.page) * 0.5)))
        b[:, 160:, :3] = self.rng.random((240, 160, 3))
        self.says("brightness", a, b, alpha_is_transparency=True)

    def test_the_reason_leaves_how_far_it_was_off(self):
        report = ImageCheck(self.page).compare(self.page[::-1])
        self.assertGreater(report.off, 30)
        self.assertGreater(report.share, 50)


class TestWhatACallerAllows(ImageCheckTest):
    def test_each_limit_passes_what_it_allows_and_none_leaves_it_unread(self):
        a = self.page
        spot = edited(a, (30, 25, 34, 29), lambda v: v * 0.5)
        half = ImgUtils.resample_area(a, (160, 120))
        gone = edited(a, (30, 25, 33, 26), lambda v: v * np.nan)
        for field, code, changed, enough in (
            ("off", "differs", spot, 60.0),
            ("share", "differs", spot, 1.0),
            ("share", "flipped", self.page[::-1], 100.0),
            ("size", "size", half, 2.0),
            ("broken", "broken", gone, 3),
        ):
            with self.subTest(field):
                self.says(code, a, changed)
                for allowed in (enough, math.inf, None):
                    self.says("", a, changed, ImageLimits(**{field: allowed}))
        most = edited(a, (0, 0, 160, 240), lambda v: v * 0.5)  # half of it, where a tenth may be off
        self.says("differs", a, most, ImageLimits(share=10.0))

    def test_a_tighter_limit_sees_more(self):
        faint = edited(self.page, (30, 25, 34, 29), lambda v: v + 4 / 255)
        self.says("", self.page, faint)
        self.says("differs", self.page, faint, ImageLimits(off=0.5))

    def test_exact_misses_nothing(self):
        for by in ImageCheck.READINGS:
            for box in ((60, 80, 61, 81), (200, 60, 201, 61)):
                changed = edited(self.page, box, lambda v: v + np.float32(1 / 255))
                with self.subTest(by=by, box=box):
                    self.says("", self.page, changed, by=by)
                    report = self.says("differs", self.page, changed, ImageLimits.exact(), by=by)
                    self.assertEqual((report.spots[0].box, report.spots[0].pixels), (box, 1))
        self.says("", self.page, self.page.copy(), ImageLimits.exact())

    def test_exact_whatever_the_picture_is_held_in(self):
        for mode, value, other in (("I;16", 30000, 29999), ("F", 0.5, 0.499), ("L", 9, 8), ("1", 0, 255)):
            with self.subTest(mode):
                a, b = Image.new(mode, (8, 8), value), Image.new(mode, (8, 8), value)
                self.says("", a, b, ImageLimits.exact(), by="number")
                b.putpixel((3, 3), other)
                self.says("differs", a, b, ImageLimits.exact(), by="number")
        gray, rgb = Image.new("L", (8, 8), 128), Image.new("RGB", (8, 8), (128, 128, 128))
        self.says("", rgb, gray, ImageLimits.exact())  # the picture, not how it is stored


class TestSizes(ImageCheckTest):
    def test_another_size_is_judged_at_the_smaller(self):
        small = ImgUtils.resample_area(self.page, (160, 120))
        wrong = edited(small, (80, 60, 100, 70), lambda v: 1 - v)
        any_size = ImageLimits(size=None)
        self.says("", self.page, small, any_size)
        self.says("", small, self.page, any_size)
        self.says("differs", self.page, wrong, any_size)
        report = self.says("size differs", self.page, wrong)
        self.assertEqual(report.issues[0].message, "It is 160 x 120; the original is 320 x 240.")
        self.says("size turned", self.page, small[::-1, ::-1])

    def test_a_place_is_told_in_the_changed_pictures_own_pixels(self):
        half = ImgUtils.resample_area(self.page, (160, 120))
        any_size = ImageLimits(size=None)
        for original, changed, box in ((half, self.page, (160, 120, 200, 140)), (self.page, half, (80, 60, 100, 70))):
            with self.subTest(changed=changed.shape):
                check = ImageCheck(original)
                report = check.compare(edited(changed, box, lambda v: 1 - v), any_size)
                (spot,) = report.spots
                np.testing.assert_allclose(spot.box, box, atol=4)
                self.assertTrue(box[0] <= spot.at[0] < box[2] and box[1] <= spot.at[1] < box[3], spot.at)
                self.assertEqual(report.issues[0].location, f"({spot.box[0]}, {spot.box[1]})")
                image = np.asarray(check.picture(report), np.int16)  # half the size: boxed where it lies there
                white = np.argwhere((image == 255).all(axis=2))
                np.testing.assert_allclose(white.min(axis=0)[::-1], (76, 56), atol=2)
                np.testing.assert_allclose(white.max(axis=0)[::-1], (103, 73), atol=2)

    def test_sizes_one_apart_the_other_way_round_are_one_shape(self):
        """101 x 100 against 100 x 101 is no quarter turn: a pixel is lost at each edge."""
        y, x = np.mgrid[0:101, 0:101].astype(np.float32) / 101
        soft = np.stack([0.2 + 0.5 * x, 0.3 + 0.4 * y, 0.7 - 0.5 * x], axis=-1)
        one, other = soft[:100], soft[:, :100]
        self.says("", one, other, ImageLimits(size=None))
        report = self.says("size brightness", one, other * np.float32(0.6), by="number")
        self.assertEqual(report.issues[0].message, "It is 100 x 101; the original is 101 x 100.")
        self.assertEqual(report.compared, 100 * 100)

    def test_a_pixel_partly_masked_out_does_not_count_at_a_smaller_size(self):
        covered = np.zeros((240, 320), bool)
        covered[:, :161] = True
        junk = np.where(covered[..., None], self.page, 1 - self.page).astype(np.float32)
        small = ImgUtils.resample_area(self.page, (160, 120))
        self.says("", junk, small, ImageLimits(size=None), mask=covered)

    def test_another_shape_is_never_the_same(self):
        self.says("size", self.page, self.page[:200])
        report = self.says("unread", self.page, self.page[:200], ImageLimits(size=None))
        self.assertIn("320 x 200 is another shape than 320 x 240", report.issues[0].message)
        self.assertEqual((report.compared, report.off, report.map), (0, None, None))
        self.says("size", self.page, self.rng.random((320, 240, 3)).astype(np.float32))


class TestLightAndMasks(ImageCheckTest):
    def setUp(self):
        self.light = (self.rng.random((64, 64, 3)) ** 4 * 50).astype(np.float32)

    def test_light_is_judged_against_its_own_white(self):
        """Whatever unit a bake is in, the same loss reads the same."""
        loss = [
            ImageCheck(self.light * unit, linear=True)
            .compare(edited(self.light, (10, 10, 25, 25), lambda v: v * 0.6) * np.float32(unit))
            .off
            for unit in (0.01, 1.0, 1000.0)
        ]
        self.assertGreater(loss[0], 3)
        np.testing.assert_allclose(loss, loss[0], rtol=1e-2)
        self.says("brightness", self.light, self.light * np.float32(math.pi), linear=True)

    def test_a_white_of_the_callers_looks_closer(self):
        room = np.full((40, 40, 3), 0.01, np.float32)
        room[:, :10] = 100.0  # a window
        lost = edited(room, (20, 15, 30, 25), lambda v: v * 0.3)
        self.says("", room, lost, linear=True)
        self.says("differs", room, lost, linear=True, white=0.02)

    def test_a_pixel_that_is_no_number(self):
        for bad in (np.nan, np.inf):
            broken = edited(self.light, (5, 5, 6, 6), lambda v: v * 0 + bad)
            with self.subTest(bad):
                report = self.says("broken", self.light, broken, linear=True)
                self.assertEqual(report.issues[0].message, "1 pixel is no finite number.")
                self.says("", broken, broken.copy(), linear=True)  # the original's own is no news
        nothing = self.page * np.nan
        self.says("broken", self.page, nothing)
        self.says("unread", nothing, nothing)
        self.says("unread", self.page, nothing, ImageLimits(broken=None))

    def test_what_is_no_number_in_a_plain_array_is_told_as_that(self):
        """One infinite pixel read as "goes past 1"."""
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(bad):
                self.says("broken", self.page, edited(self.page, (5, 5, 6, 6), lambda v: v * 0 + bad))

    def test_what_the_original_cannot_tell_is_no_match(self):
        """A patch of no numbers in the original passed whatever the changed picture held there."""
        torn = edited(self.page, (10, 10, 30, 20), lambda v: v * np.nan)
        report = self.says("unknown", torn, self.page)
        self.assertEqual((report.unknown, report.broken), (200, 0))
        self.assertIn("200 pixels", report.issues[0].message)
        self.says("", torn, self.page, ImageLimits(broken=200))
        whole = np.ones(self.page.shape[:2], bool)
        whole[10:20, 10:30] = False
        self.says("", torn, self.page, mask=whole)

    def test_a_pixel_that_is_no_number_breaks_no_other_at_another_size(self):
        """One of them made all 10,000 so, each side's sizes being 101 and 100."""
        larger = page(101, 101)
        whole = ImgUtils.resample_area(larger, (100, 100))
        larger[50, 50] = np.nan
        report = self.says("broken", whole, larger, ImageLimits(size=None))
        self.assertLessEqual(report.broken, 4)  # the cells it is part of
        self.assertEqual(report.compared, 10000 - report.broken)
        mask = np.ones((100, 100), bool)
        mask[45:56, 45:56] = False
        self.says("", whole, larger, ImageLimits(size=None), mask=mask)

    def test_a_light_map_lit_in_a_few_places_has_its_white_there(self):
        """Its white was read of the noise in the dark, and that noise was the fault."""
        lamp = np.zeros((256, 256, 3), np.float32)
        lamp[10:20, 10:20] = 1.0  # a seven-hundredth of it
        dark = [self.rng.random((256, 256, 1)).astype(np.float32) * 1e-6 for _ in range(2)]
        self.says("", lamp + dark[0], lamp + dark[1], linear=True)
        self.says("differs", lamp + dark[0], lamp * 0.5 + dark[1], linear=True)
        room = 0.5 + dark[0].repeat(3, axis=2) * 1e4
        for size, of, light in ((1, 64, 1e9), (16, 256, 50.0)):  # a texel gone wrong is no lamp, a lit room no dark
            with self.subTest(size):
                bright = edited(room[:of, :of], (40, 40, 40 + size, 40 + size), lambda v: v * 0 + np.float32(light))
                self.assertLess(ImageCheck(bright, linear=True).white, 0.52)
        with self.assertRaisesRegex(ValueError, "white"):
            ImageCheck(lamp, linear=True, white=-1.0)

    def test_a_mask_leaves_the_rest_out(self):
        covered = np.zeros((64, 64), bool)
        covered[8:40, 8:40] = True
        outside = np.where(covered[..., None], self.light, 0)
        inside = edited(self.light, (20, 20, 30, 30), lambda v: v * 0)
        self.says("differs", self.light, outside, linear=True)
        self.says("", self.light, outside, linear=True, mask=covered)
        self.says("differs", self.light, inside, linear=True, mask=covered)
        self.says("unread", self.light, inside, linear=True, mask=covered & False)
        junk = np.where(covered[..., None], self.light, 1e6).astype(np.float32)
        dimmer = np.where(covered[..., None], self.light * 0.8, 1e6).astype(np.float32)
        self.says("brightness", junk, dimmer, linear=True, mask=covered)  # its white is the covered texels' own
        blank = self.says("blank", self.light, outside * 0, linear=True, mask=covered)
        self.assertEqual(blank.compared, 32 * 32)
        apart = np.zeros((240, 320), bool)
        apart[2::5, 2::5] = True  # texels a quick look over the whole falls between
        self.says("blank", self.page, self.page * 0, mask=apart)
        self.says("differs", self.page, edited(self.page * 0, (1, 1, 4, 4), lambda v: v + 1))  # nor is that blank

    def test_a_texel_beside_the_mask_does_not_thin_what_is_in_it(self):
        """A lone chart's edge counts in full: the mean is over the texels that count."""
        flat = np.full((40, 40), 0.5, np.float32)
        strip = np.zeros((40, 40), bool)
        strip[10:30, 10:12] = True
        faint = flat + np.float32(0.03)
        whole = ImageCheck(flat, by="number", mask=strip).compare(faint)
        self.assertFalse(whole.ok, str(whole))

    def test_a_mask_is_a_pictures_color_not_its_alpha(self):
        held = np.zeros((64, 64, 4), np.uint8)
        held[..., 3] = 255
        held[8:40, 8:40, 0] = 1
        self.assertEqual(int(ImageCheck(self.light, linear=True, mask=held).mask.sum()), 32 * 32)

    def test_alpha(self):
        solid = np.concatenate([self.page, np.ones(self.page.shape[:2] + (1,), np.float32)], axis=2)
        hole = edited(solid, (20, 20, 50, 50), lambda v: v * (1, 1, 1, 0))
        under = edited(hole, (20, 20, 50, 50), lambda v: v * 0 + (0, 1, 0, 0))
        self.says("differs", solid, hole)
        self.says("differs", hole, under)
        self.says("", hole, under, alpha_is_transparency=True)
        self.says("differs", solid, hole, alpha_is_transparency=True)


class TestFiles(ImageCheckTest):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="image_check_")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.dir, name)

    @unittest.skipIf(cv2 is None, "cv2 not installed")
    def test_two_16_bit_files_apart_in_the_low_byte(self):
        """Pillow drops that byte, and the two read as one picture."""
        deep = np.round(self.page * 65535).astype(np.uint16)
        for name, value in (("a.png", 0), ("b.png", 200)):
            changed = edited(deep, (10, 10, 20, 20), lambda v, add=value: v + np.uint16(add))
            self.assertTrue(ImgUtils.cv2_write(self.path(name), changed[..., ::-1]))
        self.says("differs", self.path("a.png"), self.path("b.png"), ImageLimits.exact(), by="number")

    @unittest.skipIf(cv2 is None, "cv2 not installed")
    def test_a_file_says_whether_it_holds_light(self):
        light = ImgUtils.srgb_to_linear(self.page) * np.float32(4)
        self.assertTrue(ImgUtils.cv2_write(self.path("a.exr"), light[..., ::-1]))
        Image.fromarray(np.uint8(self.page * 255)).save(self.path("a.png"))
        self.says("", self.path("a.exr"), light)
        self.assertTrue(ImageCheck(self.path("a.exr")).linear)
        for one, other in (("a.png", "a.exr"), ("a.exr", "a.png")):
            with self.assertRaisesRegex(ValueError, "make them one kind"):
                ImageCheck(self.path(one)).compare(self.path(other))

    def test_values_past_white_are_asked_about_whatever_holds_them(self):
        """Two float TIFFs, one four times as bright, were both cut to white: the same picture, even by exact()."""
        dim, lit = (np.full((32, 32), v, np.float32) for v in (2.0, 8.0))
        held = {"an array": (dim, lit), "a Pillow image": tuple(Image.fromarray(v) for v in (dim, lit))}
        for name, value in (("a.tif", dim), ("b.tif", lit)):
            Image.fromarray(value).save(self.path(name))
        held["a gray TIFF"] = (self.path("a.tif"), self.path("b.tif"))
        if cv2 is not None:
            for name, value in (("a3.tif", dim), ("b3.tif", lit)):
                self.assertTrue(ImgUtils.cv2_write(self.path(name), value[..., None].repeat(3, axis=2)))
            held["a color TIFF"] = (self.path("a3.tif"), self.path("b3.tif"))
        for name, (one, other) in held.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "The original goes past 1.*linear=True"):
                    ImageCheck(one)
                self.says("brightness", one, other, linear=True)
                for by in ImageCheck.READINGS:  # said to be a screen's: read past its white, never cut
                    self.assertFalse(ImageCheck(one, by=by, linear=False).compare(other).ok)
                    self.assertFalse(ImageCheck(one, by=by, linear=False).compare(other, ImageLimits.exact()).ok)
        self.says("differs", self.page, edited(self.page, (30, 25, 50, 45), lambda v: v - 2), by="number")
        with self.assertRaisesRegex(ValueError, "changed picture goes below 0"):
            ImageCheck(self.page).compare(self.page - 0.6)

    def test_what_cannot_be_judged_is_refused(self):
        a = self.page
        for says, act in (
            ("goes past 1", lambda: ImageCheck(a * 4)),
            ("goes past 1", lambda: ImageCheck(a).compare(a * 4)),
            ("mask is 320 x 239", lambda: ImageCheck(a, mask=np.ones((239, 320), bool))),
            ("by eye or by number", lambda: ImageCheck(a, by="ear")),
        ):
            with self.subTest(says), self.assertRaisesRegex(ValueError, says):
                act()


class TestAnArrayGiven(ImageCheckTest):
    def test_the_original_is_kept_as_it_was_read(self):
        """A buffer drawn into again after it was read: compared with itself, all is well."""
        buffer = self.page.copy()
        check = ImageCheck(buffer)
        buffer[:] = 0
        self.assertFalse(check.compare(buffer).ok)


class TestThePictureOfIt(ImageCheckTest):
    def colored(self, image):
        """Where a picture of a difference is not gray."""
        values = np.asarray(image, np.int16)
        return (values.max(axis=2) - values.min(axis=2)) > 60

    def test_the_fault_is_drawn_over_the_original(self):
        check = ImageCheck(self.page)
        report = check.compare(edited(self.page, (30, 25, 60, 45), lambda v: v * 0))
        image = check.picture(report)
        self.assertEqual(image.size, (320, 240))
        seen = self.colored(image)
        self.assertTrue(seen[27:43, 32:58].all())
        self.assertFalse(seen[60:].any())
        self.assertEqual(image.getpixel((45, 35)), (0, 0, 255))  # far darker
        lit = check.picture(check.compare(edited(self.page, (30, 25, 60, 45), lambda v: v * 0 + 1)))
        self.assertEqual(lit.getpixel((45, 35)), (255, 0, 0))
        self.assertFalse(self.colored(check.picture(check.compare(self.page))).any())

    def test_what_is_no_number_is_drawn(self):
        """It was gray, as what is the same."""
        check = ImageCheck(self.page)
        torn = edited(self.page, (30, 25, 60, 45), lambda v: v * np.nan)
        seen = (np.asarray(check.picture(check.compare(torn))) == ImageCheck.NO_NUMBER).all(axis=2)
        self.assertEqual((seen.sum(), seen[25:45, 30:60].all()), (600, True))
        self.assertTrue((np.asarray(check.picture(check.compare(self.page * np.nan))) == ImageCheck.NO_NUMBER).all())

    def test_a_reason_for_all_of_it_is_drawn_all_over(self):
        check = ImageCheck(self.page)
        self.assertGreater(self.colored(check.picture(check.compare(self.page * 0.6))).mean(), 0.8)
        spot = edited(self.page, (30, 25, 60, 45), lambda v: v * 0)
        for changed, boxed in ((spot, True), (spot * 0.6, True), (spot[::-1], False)):  # drawn upright, its places are not there
            report = check.compare(changed)
            self.assertTrue(report.spots)
            self.assertEqual(bool((np.asarray(check.picture(report)) == 255).all(axis=2).any()), boxed)

    def test_another_size_and_another_shape(self):
        check, any_size = ImageCheck(self.page), ImageLimits(size=None)
        small = edited(ImgUtils.resample_area(self.page, (160, 120)), (80, 60, 100, 70), lambda v: 1 - v)
        self.assertEqual(check.picture(check.compare(small, any_size)).size, (160, 120))
        self.assertEqual(check.picture(check.compare(self.page[:100])).size, (320, 240))

    def test_light_is_drawn_as_shown(self):
        light = ImgUtils.srgb_to_linear(self.page) * np.float32(500)
        check = ImageCheck(light, linear=True)
        self.assertGreater(np.asarray(check.picture(check.compare(light))).std(), 10)


class TestTheReport(ImageCheckTest):
    def test_it_reads_as_text(self):
        check = ImageCheck(self.page)
        self.assertRegex(str(check.compare(self.page)), r"^image: worst 0 off, 76,800 pixels compared: ok$")
        self.assertIn("image.flipped", str(check.compare(self.page[::-1])))

    def test_its_outcome_in_a_few_words(self):
        """What a panel's line, a test and an agent read: "the same picture" only of one that was compared and is."""
        a, no_number = self.page, self.page * np.nan
        spot = edited(a, (30, 25, 60, 45), lambda v: v * 0)
        torn = edited(a, (30, 25, 60, 45), lambda v: v * np.nan)
        for says, original, changed, limits in (
            ("the same picture", a, a.copy(), None),
            ("the same picture", a, np.clip(a + 1 / 255, 0, 1), None),
            ("differs in 1 place, 1.06% of the picture", a, spot, None),
            ("no more off than is allowed", a, spot, ImageLimits(share=None)),
            ("no more off than is allowed", a, torn, ImageLimits(broken=600)),
            ("no more off than is allowed", a, a[::-1], ImageLimits(off=math.inf)),
            ("the same picture", a, a.copy(), ImageLimits(off=math.inf)),
            ("its pixels were not compared", a, spot, ImageLimits(off=None)),
            ("76,800 pixels hold no number", a, no_number, None),
            ("600 pixels hold no number", a, torn, None),
            ("600 pixels cannot be judged", torn, a, None),
            ("nothing could be compared", no_number, no_number, None),
            ("another size", a, a[:200], None),
            ("it is upside down", a, a[::-1], None),
            ("it is blank, all (0, 0, 0)", a, a * 0, None),
            ("its channels are in another order", a, a[..., ::-1], None),
            ("it is upside down; besides that, it differs in 1 place, 1.06% of the picture", a, spot[::-1], None),
        ):
            with self.subTest(says):
                self.assertEqual(ImageCheck(original).compare(changed, limits).outcome, says)

    def test_its_numbers_are_written_out(self):
        gray = np.full((32, 32, 3), 0.2, np.float32)
        halves = edited(gray, (0, 0, 16, 32), lambda v: v + (0.7, 0, 0)) + np.float32([0, 0, 0.3])
        self.assertIn(", 100% of the picture", self.says("differs", gray, halves).issues[0].message)
        light = self.rng.random((32, 32, 3)).astype(np.float32) + 0.5
        for times, says in ((0.25, "0.25 times"), (1500, "1,500 times")):
            self.assertIn(says, self.says("brightness", light, light * np.float32(times), linear=True).issues[0].message)
        lamp = edited(light * 2000, (8, 8, 12, 12), lambda v: v * 0 + 9000)
        report = self.says("differs", light * 2000, lamp, linear=True)
        self.assertRegex(report.issues[0].message, r"it is \(\d,\d{3}, \d,\d{3}, \d,\d{3}\)")


if __name__ == "__main__":
    unittest.main(exit=False)

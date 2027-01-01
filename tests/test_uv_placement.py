# !/usr/bin/python
# coding=utf-8
"""How a map is tiled, turned and moved: one record of it, in each order an app may say it."""

import math
import random
import unittest

from pythontk.core_utils.engines.textures.uv_placement import UvPlacement


class TestUvPlacement(unittest.TestCase):
    """Added: 2026-12-17"""

    def test_one_turned_last_about_the_middle_reads_where_it_was_measured(self):
        """Each as a host's own sampler read it (a ramp under the placement, at 0.4, 0.7)."""
        for repeat, offset, rotate, want in (
            ((0.5, 0.25), (0.1, 0.2), 0, (0.3, 0.375)),
            ((1, 1), (0, 0), 30, (0.3134, 0.6232)),
            ((0.5, 0.25), (0.1, 0.2), 30, (0.3893, 0.2917)),
            ((1, 1), (0.1, 0.2), 30, (0.3, 0.8464)),
        ):
            with self.subTest(repeat=repeat, offset=offset, rotate=rotate):
                placed = UvPlacement.from_centered(repeat, offset, rotate)
                for got, stood in zip(placed.at(0.4, 0.7), want):
                    self.assertAlmostEqual(got, stood, 4)
                back = placed.centered()
                for got, was in zip((*back[0], *back[1], back[2]), (*repeat, *offset, rotate)):
                    self.assertAlmostEqual(got, was, 9)

    def test_a_picture_in_a_frame_reads_where_the_whole_does(self):
        """As a sampler that lays an image in a frame of its own reads it (measured over random
        numbers): turned about the middle, moved, divided."""
        spread, near = random.Random(3), lambda one, two: self.assertLess(max(abs(a - b) for a, b in zip(one, two)), 1e-9)
        for n in range(300):
            size, turn = spread.uniform(0.2, 4.0), spread.choice((spread.uniform(-400.0, 400.0), 90.0 * spread.randint(-4, 4)))
            sizes = (size, size) if n % 2 else (size, spread.uniform(0.2, 4.0))
            placed = UvPlacement(tuple(spread.choice((-1.0, 1.0)) * v for v in sizes), turn, (spread.uniform(-2.0, 2.0), spread.uniform(-2.0, 2.0)), "map2")
            framed = placed.framed()
            if placed.slants and not n % 2:
                self.assertIsNone(framed)  # a sheared picture
                continue
            coverage, translate, rotation, inside = framed
            self.assertTrue(inside.fills)
            for _ in range(5):
                u, v = spread.uniform(-1.0, 2.0), spread.uniform(-1.0, 2.0)
                sway = math.radians(rotation)
                x, y = (u - 0.5) * math.cos(sway) - (v - 0.5) * math.sin(sway) + 0.5, (u - 0.5) * math.sin(sway) + (v - 0.5) * math.cos(sway) + 0.5
                near(inside.at((x - translate[0]) / coverage[0], (y - translate[1]) / coverage[1]), placed.at(u, v))
            back = inside._replace(uv_set="map2").within(coverage, translate, rotation)
            near((*back.scale, back.rotation, *back.offset), (*placed.scale, placed.rotation, *placed.offset))
            self.assertEqual(back.uv_set, "map2")
        for scale in ((0.0, 1.0), (0.0, 0.0)):
            self.assertIsNone(UvPlacement(scale).framed())
        self.assertIsNone(UvPlacement().within((0.5, 1.0), (0.0, 0.0), 30.0))

    def test_a_gltf_transform_counts_v_from_the_top(self):
        """The same place of the image as the extension's own formula, read from below."""
        scale, offset, turn = (4.0, 2.0), (0.25, 0.1), 0.6
        placed = UvPlacement.from_gltf({"scale": scale, "offset": offset, "rotation": turn})
        for u, v in ((0.0, 0.0), (0.4, 0.7), (1.0, 0.3)):
            x, y = u * scale[0], (1.0 - v) * scale[1]  # glTF's UV of the same point
            want = (x * math.cos(turn) + y * math.sin(turn) + offset[0], -x * math.sin(turn) + y * math.cos(turn) + offset[1])
            got = placed.at(u, v)
            self.assertAlmostEqual(got[0], want[0], 9)
            self.assertAlmostEqual(got[1], 1.0 - want[1], 9)

    def test_only_what_differs_is_stated(self):
        self.assertIsNone(UvPlacement().stated())
        self.assertIsNone(UvPlacement.from_centered().stated())
        self.assertEqual(UvPlacement((4, 4)).stated(), {"scale": [4.0, 4.0]})
        self.assertEqual(UvPlacement.of({"scale": [4.0, 4.0]}), UvPlacement((4.0, 4.0)))
        spun = UvPlacement(rotation=30.0, about=UvPlacement.MIDDLE)
        self.assertEqual(spun.stated(), {"rotation": 30.0, "about": [0.5, 0.5]})
        self.assertEqual(UvPlacement.of(spun.stated()), spun)
        self.assertEqual(UvPlacement.of(None), UvPlacement())


class TestTurnedAboutAPoint(unittest.TestCase):
    """An image that turns in place holds its offset, and only its turn moves: told turned
    about 0, 0, then moved, its offset swings as it turns, so nothing one number drives held
    it. Added: 2026-12-22"""

    def near(self, got, want):
        for one, two in zip(got, want):
            self.assertAlmostEqual(one, two, 9)

    def test_it_is_scaled_then_moved_then_turned_about_the_point(self):
        spun = UvPlacement((2.0, 0.5), 30.0, (0.1, 0.2), about=(0.25, 0.75))
        cos, sin = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        for u, v in ((0.0, 0.0), (0.4, 0.7), (1.0, 1.0)):
            x, y = u * 2.0 + 0.1 - 0.25, v * 0.5 + 0.2 - 0.75
            want = cos * x - sin * y + 0.25, sin * x + cos * y + 0.75
            self.near(spun.at(u, v), want)
            self.near(spun.plain().at(u, v), want)
        self.assertIsNone(spun.plain().about)
        back = spun.plain().turned_about((0.25, 0.75))
        self.assertEqual(back.about, spun.about)
        self.near((*back.scale, *back.offset, back.rotation), (*spun.scale, *spun.offset, spun.rotation))

    def test_one_that_turns_in_place_holds_its_offset(self):
        told = [UvPlacement.from_centered(rotation=turn) for turn in (0.0, 45.0, 90.0)]
        self.assertEqual(len({one.offset for one in told}), 3)
        for one in told:
            self.near(one.turned_about(UvPlacement.MIDDLE).offset, (0.0, 0.0))

    def test_a_right_angle_slants_nothing(self):
        slants = [turn for turn in (0.0, 90.0, 180.0, -90.0, 450.0, 30.0, 45.0) if UvPlacement(rotation=turn).slants]
        self.assertEqual(slants, [30.0, 45.0])

    def test_the_point_an_offset_swings_about_is_found(self):
        """An app that turns about the middle alone holds one turned about another point by an
        offset that swings as it turns: what it is at three turns says the point."""
        for about, offset in (((0.25, 0.75), (0.1, 0.2)), (None, (0.3, -0.4))):
            with self.subTest(about=about):
                placed = UvPlacement((2.0, 1.0), 30.0, offset, about=about)
                offsets = [placed._replace(rotation=turn).centered()[1] for turn in (0.0, 90.0, 180.0)]
                found = placed.turned_about(UvPlacement.MIDDLE).swung(offsets)
                self.assertEqual(found.about is None, about is None)
                self.near((*found.offset, *(found.about or ())), (*offset, *(about or ())))
        self.assertIsNone(UvPlacement(about=UvPlacement.MIDDLE).swung([(0.0, 0.0), (1.0, 0.0), (0.0, 0.0)]))


if __name__ == "__main__":
    unittest.main(exit=False)

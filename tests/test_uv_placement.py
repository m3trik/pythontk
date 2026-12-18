# !/usr/bin/python
# coding=utf-8
"""How a map is tiled, turned and moved: one record of it, in each order an app may say it."""

import math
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
        self.assertEqual(UvPlacement.of(None), UvPlacement())


if __name__ == "__main__":
    unittest.main(exit=False)

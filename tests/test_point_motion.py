# !/usr/bin/python
# coding=utf-8
"""A body of points split into the fewest shapes that play it (``PointMotion``)."""

import unittest

import numpy as np

from pythontk import PointMotion


class TestPointMotion(unittest.TestCase):
    def played(self, moved, within, **asked):
        weights, shapes, off = PointMotion.shapes(moved, within, **asked)
        self.assertTrue(((weights >= 0.0) & (weights <= 1.0)).all())
        return np.einsum("sf,spc->fpc", weights, shapes), len(shapes), off

    def test_a_swing_both_ways_is_two_shapes(self):
        rest = np.random.default_rng(3).random((50, 3))
        moved = np.sin(np.linspace(0, 6, 30))[:, None, None] * rest
        back, count, off = self.played(moved, 1e-6)
        self.assertEqual(count, 2)
        self.assertLess(np.abs(back - moved).max(), 1e-6)
        self.assertLess(off, 1e-6)

    def test_few_points_over_many_frames(self):
        moved = np.random.default_rng(4).random((200, 2, 3))
        back, _count, _off = self.played(moved, 1e-6)
        self.assertLess(np.abs(back - moved).max(), 1e-6)

    def test_how_far_off_it_is_where_more_would_be_needed(self):
        moved = np.random.default_rng(5).random((40, 30, 3))
        back, count, off = self.played(moved, 1e-6, most=3)
        self.assertLessEqual(count, 6)
        self.assertAlmostEqual(np.linalg.norm(back - moved, axis=2).max(), off, 6)

    def test_what_stands_still_is_none(self):
        self.assertEqual(self.played(np.zeros((5, 8, 3)), 1e-6)[1], 0)


if __name__ == "__main__":
    unittest.main()

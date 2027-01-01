# !/usr/bin/python
# coding=utf-8
"""Tests for ``TriangleTree``: the surface nearest each of many points, the same answer as trying
every triangle gives."""

import unittest

import numpy as np

from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.triangle_tree import TriangleTree


def _scatter(count, seed=0, size=0.15):
    """*count* loose triangles strewn through a unit cube, as ``(points, triangles)``."""
    rng = np.random.default_rng(seed)
    points = (
        rng.random((count, 1, 3)) + rng.normal(size=(count, 3, 3)) * size
    ).reshape(-1, 3)
    return points, np.arange(3 * count).reshape(-1, 3)


class TriangleTreeTest(unittest.TestCase):
    def test_it_finds_what_trying_every_triangle_finds(self):
        """Near the surface and far from it; few triangles, one, and more than a batch of points."""
        rng = np.random.default_rng(1)
        for count, asked in (
            (1, 50),
            (4, 50),
            (5, 200),
            (700, 400),
            (60, TriangleTree._CHUNK + 7),
        ):
            points, triangles = _scatter(count, seed=count)
            for spread in (0.5, 30.0):
                at = 0.5 + rng.normal(size=(asked, 3)) * spread
                want = MathUtils.nearest_triangles(at, points, triangles)[0]
                found = TriangleTree(points, triangles).nearest(at)
                np.testing.assert_allclose(
                    found.distances, want, atol=1e-9, err_msg=f"{count} triangles"
                )
                # The triangle and the spot named are ones that lie that near.
                np.testing.assert_allclose(
                    np.linalg.norm(found.spots - at, axis=1), want, atol=1e-9
                )
                alone = [MathUtils.nearest_triangles([p], points, triangles[[t]])[0][0]
                         for p, t in zip(at[:20], found.triangles[:20])]  # fmt: skip
                np.testing.assert_allclose(alone, want[:20], atol=1e-9)

    def test_a_wall_kept_far_away_is_found_without_trying_every_triangle(self):
        # Two walls a third of their width apart, and only the far one kept: nothing near a point
        # says how far to look.
        x, y = np.meshgrid(np.linspace(0, 1, 61), np.linspace(0, 1, 61), indexing="ij")
        wall = np.stack([x, y, 0 * x], -1).reshape(-1, 3)
        points = np.concatenate([wall, wall + (0, 0, 0.3)])
        i = np.arange(60 * 61).reshape(60, 61)[:, :60].reshape(-1)
        half = np.concatenate([np.c_[i, i + 61, i + 62], np.c_[i, i + 62, i + 1]])
        triangles = np.concatenate([half, half + len(wall)])
        tree, tried, passes = TriangleTree(points, triangles), [0], [0]

        def keep(p, t):
            tried[0] += len(p)
            passes[0] += 1
            return t >= len(half)

        at = np.random.default_rng(0).random((400, 3)) * (1, 1, 0)
        found = tree.nearest(at, keep=keep)
        np.testing.assert_allclose(found.distances, 0.3, atol=1e-12)
        # What stands nearer than that wall is a seventh of all there is, and must be passed over.
        self.assertLess(tried[0], 0.3 * len(at) * len(triangles))
        self.assertLess(passes[0], 60, "a pass for each leaf in turn")
        none = tree.nearest(at, keep=lambda p, t: np.zeros(len(p), dtype=bool))
        self.assertTrue((none.triangles < 0).all() and np.isinf(none.distances).all())
        near = tree.nearest(at, within=0.2, keep=keep)
        self.assertTrue((near.triangles < 0).all())

    def test_a_known_start_changes_nothing_but_the_time(self):
        points, triangles = _scatter(300)
        at = np.random.default_rng(2).random((200, 3))
        tree = TriangleTree(points, triangles)
        plain = tree.nearest(at)
        for start in (np.zeros(200, dtype=int), plain.triangles, np.full(200, -1)):
            np.testing.assert_allclose(
                tree.nearest(at, start=start).distances, plain.distances, atol=1e-12
            )

    def test_only_the_triangles_the_caller_keeps_are_found(self):
        points, triangles = _scatter(300)
        at = np.random.default_rng(3).random((200, 3))
        even = np.flatnonzero(np.arange(300) % 2 == 0)
        found = TriangleTree(points, triangles).nearest(
            at, keep=lambda p, t: t % 2 == 0
        )
        want, _hits = MathUtils.nearest_triangles(at, points, triangles[even])
        np.testing.assert_allclose(found.distances, want, atol=1e-9)
        self.assertTrue((found.triangles % 2 == 0).all())
        each = TriangleTree(points, triangles).nearest(
            at, keep=lambda p, t: p % 300 == t
        )
        self.assertEqual(
            each.triangles.tolist(), list(range(200)), "both of a pair's rows are given"
        )

    def test_nothing_is_found_past_the_distance_asked(self):
        tree = TriangleTree([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2])
        found = tree.nearest([(0.2, 0.2, 1.0)] * 3, within=[0.5, 1.0, 1.5])
        self.assertEqual(found.triangles.tolist(), [-1, -1, 0])
        self.assertEqual(found.distances.tolist(), [np.inf, np.inf, 1.0])
        self.assertTrue(np.isnan(found.spots[0]).all())

    def test_a_search_too_wide_to_hold_at_once_is_made_in_halves(self):
        points, triangles = _scatter(500)
        at = np.random.default_rng(4).random((300, 3))
        tree = TriangleTree(points, triangles)
        plain = tree.nearest(at, keep=lambda p, t: t > 400)
        tree._PAIRS = 500
        np.testing.assert_array_equal(
            tree.nearest(at, keep=lambda p, t: t > 400).distances, plain.distances
        )

    def test_what_is_no_number_is_near_nothing(self):
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (np.nan, 0, 0), (np.inf, 1, 0)]
        tree = TriangleTree(points, [(0, 1, 2), (0, 1, 3), (1, 2, 4)])
        self.assertEqual(len(tree), 1)
        found = tree.nearest([(0, 0, 2), (np.nan, 0, 0)])
        self.assertEqual(found.distances.tolist(), [2.0, np.inf])
        self.assertEqual(found.triangles.tolist(), [0, -1])

    def test_none_of_them_a_number(self):
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        found = TriangleTree(points, [0, 1, 2]).nearest([(np.nan, 0, 0), (np.nan, 1, 0)])
        self.assertEqual(found.triangles.tolist(), [-1, -1])

    def test_nothing_to_search_or_to_ask(self):
        empty = TriangleTree([], [])
        self.assertEqual(empty.nearest([(0, 0, 0)]).triangles.tolist(), [-1])
        self.assertEqual(empty.nearest([(0, 0, 0)]).distances.tolist(), [np.inf])
        self.assertEqual(len(TriangleTree(*_scatter(9)).nearest([]).distances), 0)

    def test_a_triangle_with_a_corner_repeated_is_the_edge_between(self):
        tree = TriangleTree([(0, 0, 0), (4, 0, 0)], [(0, 1, 1)])
        found = tree.nearest([(1, 3, 0), (7, 4, 0)])
        np.testing.assert_allclose(found.distances, [3.0, 5.0])
        np.testing.assert_allclose(found.spots, [(1, 0, 0), (4, 0, 0)])


if __name__ == "__main__":
    unittest.main()

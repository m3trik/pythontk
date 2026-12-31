# !/usr/bin/python
# coding=utf-8
"""Tests for ``SurfaceParts``: what of each part of a mesh is seen, and whose remains a shell is."""

import math
import unittest

import numpy as np

from pythontk.geo_utils.surface_parts import SurfaceParts
from pythontk.math_utils.triangle_tree import TriangleTree


def prism(sides, radius=1.0, long=10.0, at=(0, 0, 0), capped=True):
    """A straight rod of *sides*, as triangles ``(n, 3, 3)``."""
    turns = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring = np.c_[radius * np.cos(turns), radius * np.sin(turns)]
    low, high = np.c_[ring, np.zeros(sides)], np.c_[ring, np.full(sides, long)]
    rows = []
    for k in range(sides):
        n = (k + 1) % sides
        rows += [(low[k], low[n], high[n]), (low[k], high[n], high[k])]
        if capped and 0 < k < sides - 1:
            rows += [(low[0], low[n], low[k]), (high[0], high[k], high[n])]
    return np.array(rows) + at


def box(size, at=(0, 0, 0)):
    x, y, z = size
    points = np.array([(a, b, c) for a in (0, x) for b in (0, y) for c in (0, z)], dtype=float) + at
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return points[[[q[0], q[1], q[2]] for q in quads] + [[q[0], q[2], q[3]] for q in quads]]


class SilhouetteTest(unittest.TestCase):
    """The area a part covers, seen from all around."""

    def seen(self, corners, **options):
        return float(SurfaceParts.silhouettes(corners, **options)[0])

    def test_a_box_covers_what_its_faces_do_from_each_way(self):
        """A convex solid hides half its surface: each way sees half its faces' shadows."""
        size = np.array([3.0, 2.0, 1.0])
        faces = np.array([size[1] * size[2], size[0] * size[2], size[0] * size[1]])
        self.assertAlmostEqual(self.seen(box(size)), float((np.abs(SurfaceParts.WAYS) @ faces).mean()), places=6)

    def test_a_single_sheet_counts_as_much_as_a_plate_of_its_size(self):
        """What is covered twice counts once: a plate without its thickness is as large to see."""
        plate, sheet = box((10, 10, 0.05)), box((10, 10, 0.05))[[4, 10]]
        self.assertGreater(self.seen(sheet) / self.seen(plate), 0.9)

    def test_a_rod_of_fewer_sides_is_still_seen_and_one_drawn_to_a_line_is_not(self):
        rod = self.seen(prism(24))
        self.assertGreater(self.seen(prism(4)) / rod, 0.85)
        self.assertGreater(self.seen(prism(3)) / rod, 0.75)
        self.assertLess(self.seen(prism(3, radius=0.05)) / rod, 0.1)

    def test_a_fold_counts_once(self):
        """Pleats: far more surface than the panel they fill, and hardly more to see."""
        x = np.arange(41) / 4.0
        z = np.where(np.arange(41) % 2, 0.5, 0.0)
        near, far = np.c_[x, np.zeros(41), z], np.c_[x, np.full(41, 10.0), z]
        pleats = np.array([t for k in range(40) for t in ((near[k], near[k + 1], far[k + 1]), (near[k], far[k + 1], far[k]))])
        surface = np.linalg.norm(np.cross(pleats[:, 1] - pleats[:, 0], pleats[:, 2] - pleats[:, 0]), axis=1).sum() / 2
        self.assertGreater(surface, 200.0)
        self.assertLess(self.seen(pleats), 0.75 * surface / 2)

    def test_each_group_is_read_alone_and_one_with_nothing_left_covers_nothing(self):
        parts = [box((1, 1, 1)), box((2, 2, 2), at=(0.5, 0, 0))]
        both = np.concatenate(parts)
        found = SurfaceParts.silhouettes(both, np.repeat([0, 2], 12), 4)
        self.assertEqual(found[[1, 3]].tolist(), [0.0, 0.0])
        self.assertAlmostEqual(found[2] / found[0], 4.0, places=6)

    def test_where_it_stands_and_in_what_order_change_nothing(self):
        rod = prism(12)
        there = self.seen(rod)
        self.assertAlmostEqual(self.seen(rod + (1e4, -3e4, 2e4)) / there, 1.0, places=4)
        self.assertAlmostEqual(self.seen(rod[::-1]) / there, 1.0, delta=0.02)

    def test_a_dense_part_is_read_in_pieces(self):
        rod = prism(24)
        whole = self.seen(rod)
        held, SurfaceParts._CHUNK = SurfaceParts._CHUNK, 1
        try:
            self.assertAlmostEqual(self.seen(rod), whole, places=9)
        finally:
            SurfaceParts._CHUNK = held

    def test_nothing_covers_nothing(self):
        self.assertEqual(self.seen(np.empty((0, 3, 3))), 0.0)
        self.assertEqual(self.seen(np.zeros((2, 3, 3))), 0.0)


class OwnersTest(unittest.TestCase):
    """Whose remains each shell of a changed mesh is."""

    def test_the_part_most_of_a_shell_lies_nearest(self):
        points = np.zeros((6, 3))
        owner = SurfaceParts.owners(
            np.array([0, 0, 0, 1, 1, 1]), np.array([2, 2, 5, 5, 5, 5]), np.zeros(6), lambda part, rows: np.full(len(rows), 9.0), 1e-6
        )
        self.assertEqual(owner.tolist(), [2, 5], points.shape)

    def test_a_point_as_near_two_parts_counts_for_both(self):
        """A plate flush on a wall: the search names the wall for two of its three points."""
        wall, plate = box((10, 10, 1)), box((2, 2, 1), at=(4, 4, 1))
        corners, of = np.concatenate([wall, plate]), np.repeat([0, 1], 12)
        points = np.array([(5, 5, 1.0), (4.5, 5, 1.0), (5, 5, 2.0)])
        owner = SurfaceParts.owners(
            np.zeros(3, dtype=int), np.array([0, 0, 1]), np.zeros(3), SurfaceParts.beside(corners, of, points), 1e-6
        )
        self.assertEqual(owner.tolist(), [1])

    def test_parts_that_share_their_corners_places_are_told_apart(self):
        """A sheet cut into loose cards: every corner of a card is a corner of its neighbors too, so on the corners
        themselves a search may name none of the card's own, and it passed for lost."""
        grid = np.array([(x, y, 0.0) for y in range(5) for x in range(5)])
        quads = [(y * 5 + x, y * 5 + x + 1, y * 5 + x + 6, y * 5 + x + 5) for y in range(4) for x in range(4)]
        cards = grid[np.array([row for a, b, c, d in quads for row in ((a, b, c), (a, c, d))])]
        points, rows = cards.reshape(-1, 3), np.arange(cards.size // 3).reshape(-1, 3)
        of = np.arange(len(rows))
        places, faces = SurfaceParts.ends(points, rows)
        found = TriangleTree(points, rows).nearest(places)
        owner = SurfaceParts.owners(
            of[faces], of[found.triangles], found.distances, SurfaceParts.beside(cards, of, places), 1e-6
        )
        self.assertEqual(owner.tolist(), of.tolist())


class PlacesTest(unittest.TestCase):
    """What of a part shows where it stands, and what a changed form of it would still show there."""

    PIPE = prism(40, radius=1.0, long=20.0)

    @staticmethod
    def band(sides, radius=1.03, long=1.0):
        return prism(sides, radius=radius, long=long, at=(0, 0, 8), capped=False)

    def places(self, *parts, asked):
        of = np.repeat(np.arange(len(parts)), [len(part) for part in parts])
        return SurfaceParts.places(np.concatenate(parts), of, asked)

    def test_a_band_made_coarse_sinks_into_the_pipe_it_is_round(self):
        (place,) = self.places(self.PIPE, self.band(24), asked=[1])
        self.assertAlmostEqual(place.proud, 0.03, delta=0.005)
        self.assertAlmostEqual(place.lost(self.band(24)), 0.0, places=6)
        self.assertLess(place.lost(self.band(20)), 5.0, "its flats still clear the pipe")
        self.assertEqual(place.beside, (0,))
        pipe = prism(6, radius=1.0, long=20.0)
        self.assertLess(place.lost(self.band(6), pipe), 5.0, "on a pipe of its own six sides it stands clear")
        self.assertAlmostEqual(place.lost(self.band(6), np.empty((0, 3, 3))), 0.0, msg="nothing left to sink into")
        self.assertGreater(place.lost(self.band(6)), 50.0, "all but its corners is in the pipe")
        self.assertAlmostEqual(place.lost(np.empty((0, 3, 3))), 100.0)

    def test_a_part_that_stands_on_no_larger_one_is_judged_alone(self):
        far = prism(12, radius=0.2, long=2.0, at=(9, 0, 0))
        self.assertEqual(self.places(self.PIPE, self.band(24), far, asked=[0, 2]), [None, None])

    def test_a_part_that_reaches_far_out_is_judged_alone(self):
        """A bracket on a pipe: what it shows is its own shape, not what is left clear of the pipe."""
        bracket = box((4.0, 0.3, 0.3), at=(0.9, -0.15, 5))
        self.assertEqual(self.places(self.PIPE, bracket, asked=[1]), [None])

    def test_a_part_hidden_in_another_has_nothing_to_lose(self):
        self.assertEqual(self.places(self.PIPE, prism(12, radius=0.5, long=2.0, at=(0, 0, 8)), asked=[1]), [None])

    def test_stacked_washers_stand_on_the_larger_one(self):
        """Of two that lean on each other one is the ground, never each the other's."""
        low, high = prism(24, radius=1.0, long=0.1), prism(24, radius=0.9, long=0.1, at=(0, 0, 0.1))
        ground, stands = self.places(low, high, asked=[0, 1])
        self.assertIsNone(ground)
        self.assertAlmostEqual(stands.proud, 0.1, delta=0.01)


if __name__ == "__main__":
    unittest.main()

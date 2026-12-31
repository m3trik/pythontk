# !/usr/bin/python
# coding=utf-8
"""``UvSlip``: how far a picture slips on a surface made anew from fewer triangles."""

import unittest

import numpy as np

from pythontk.geo_utils.uv.slip import UvSlip


def sheet(cuts, width=10.0):
    """A square of *cuts* by *cuts* cells, ``width`` wide: its points and its triangles."""
    along = np.linspace(0, width, cuts + 1)
    points = np.array([(x, y, 0.0) for y in along for x in along])
    rows = []
    for j in range(cuts):
        for i in range(cuts):
            a = j * (cuts + 1) + i
            rows += [(a, a + 1, a + cuts + 2), (a, a + cuts + 2, a + cuts + 1)]
    return points, np.array(rows)


class UvSlipTest(unittest.TestCase):
    def setUp(self):
        self.points, self.rows = sheet(20)
        self.uvs = self.points[self.rows][:, :, :2] / 20 + 0.1  # a tenth in, 0.05 of the picture to a unit

    def slip(self, points, rows, uvs, of=None):
        return UvSlip(self.points[self.rows], [self.uvs] if of is None else [of]).of(points, rows, [uvs])

    def test_a_picture_that_lies_where_it_lay_has_not_slipped(self):
        points, rows = sheet(1)
        self.assertLess(self.slip(points, rows, points[rows][:, :, :2] / 20 + 0.1), 1e-6)

    def test_a_slip_is_told_as_a_distance_on_the_surface(self):
        points, rows = sheet(1)
        for scale in (1.0, 0.01):  # however large it is on the picture
            whole = self.uvs * scale
            moved = (points[rows][:, :, :2] / 20 + 0.1 + (0.05, 0)) * scale
            self.assertAlmostEqual(self.slip(points, rows, moved, whole), 1.0, places=2)

    def test_a_triangle_across_two_islands_has_slipped(self):
        """The fault: the shape is held to the digit, and half the sheet reads what lies between two islands."""
        islands = self.uvs.copy()
        right = self.points[self.rows].mean(axis=1)[:, 0] > 5
        islands[right] += (0.2, 0.3)
        points, rows = sheet(1)
        across = np.array([islands[np.argmin(np.abs(self.points[self.rows] - p).sum(axis=2).max(axis=1))][0] for p in points])
        self.assertGreater(self.slip(points, rows, across[rows], islands), 1.0)

    def test_a_seam_that_moved_by_a_hair_has_slipped_by_a_hair(self):
        """On the other side of it the nearest place is another island's, and reads from far off."""
        islands = self.uvs.copy()
        middles = self.points[self.rows].mean(axis=1)
        islands[middles[:, 0] > 5] += (0.4, 0.3)
        points = np.array([(0, 0, 0), (5.1, 0, 0), (5.1, 10, 0), (0, 10, 0), (10, 0, 0), (10, 10, 0)], dtype=float)
        rows = np.array([(0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2)])
        wears = points[rows][:, :, :2] / 20 + 0.1
        wears[2:] += (0.4, 0.3)
        self.assertLess(self.slip(points, rows, wears, islands), 0.15)

    def test_one_spot_of_a_picture_on_two_halves_is_no_slip(self):
        mirrored = np.stack([np.abs(self.points[self.rows][:, :, 0] - 5) / 20, self.points[self.rows][:, :, 1] / 20], axis=2)
        points = np.array([(0, 0, 0), (5, 0, 0), (5, 10, 0), (0, 10, 0), (10, 0, 0), (10, 10, 0)], dtype=float)
        rows = np.array([(0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2)])
        at = points[rows]
        wears = np.stack([np.abs(at[:, :, 0] - 5) / 20, at[:, :, 1] / 20], axis=2)
        self.assertLess(self.slip(points, rows, wears, mirrored), 1e-6)

    def palette(self, points, rows, border):
        """Every triangle on one spot of the picture: the left on one, the right on another."""
        right = points[rows].mean(axis=1)[:, 0] > border
        return np.repeat(np.where(right[:, None], (0.8, 0.2), (0.1, 0.6))[:, None], 3, axis=1)

    def test_a_part_painted_by_single_spots_of_a_picture_is_held_to_its_borders(self):
        """Bug: its triangles have no width on the picture, and nothing they read was ever off."""
        whole = self.palette(self.points, self.rows, 5.0)
        halves = np.array([(0, 0, 0), (5, 0, 0), (5, 10, 0), (0, 10, 0), (10, 0, 0), (10, 10, 0)], dtype=float)
        rows = np.array([(0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2)])
        self.assertLess(self.slip(halves, rows, self.palette(halves, rows, 5.0), whole), 1e-6)
        moved = halves + (halves[:, 0] == 5)[:, None] * (1.0, 0, 0)
        self.assertAlmostEqual(self.slip(moved, rows, self.palette(moved, rows, 6.0), whole), 0.9, delta=0.05, msg="a tenth of the sheet, to 1 off")
        self.assertGreater(self.slip(halves, rows, self.palette(halves, rows, 5.0)[::-1], whole), 4.0, "swapped")
        other = np.full((len(rows), 3, 2), 0.95)
        self.assertAlmostEqual(self.slip(halves, rows, other, whole), 10 * 2**0.5, places=5, msg="a spot it has nowhere")

    def test_as_many_pictures_are_read_as_the_surface_has(self):
        """Bug: one left out paired the others with their neighbors, unsaid."""
        points, rows = sheet(1)
        wears = points[rows][:, :, :2] / 20 + 0.1
        with self.assertRaises(ValueError):
            UvSlip(self.points[self.rows], [self.uvs, self.uvs]).of(points, rows, [wears])

    def test_what_has_no_picture_has_none_to_slip_and_one_that_is_lost_counts_whole(self):
        points, rows = sheet(1)
        none = np.full((len(rows), 3, 2), np.nan)
        self.assertEqual(self.slip(points, rows, none, np.full_like(self.uvs, np.nan)), 0.0)
        self.assertAlmostEqual(self.slip(points, rows, none), 10 * 2**0.5, places=5)
        self.assertEqual(UvSlip(self.points[self.rows], []).of(points, rows, []), 0.0)


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""``SurfacePins``: the place of a surface that each point stands on, and on the right side of it."""

import unittest

import numpy as np

import pythontk as ptk


def _square(z=0.0, size=1.0, turned=False):
    """Two triangles of a square in a plane of *z*, that look up, or down when *turned*."""
    a, b, c, d = ([x * size, y * size, z] for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)))
    rows = [[a, b, c], [a, c, d]]
    return np.array([[r[0], r[2], r[1]] for r in rows] if turned else rows, dtype=float)


UP, DOWN = [0, 0, 1], [0, 0, -1]


class TestSurfacePins(unittest.TestCase):
    def test_what_is_carried_is_read_where_a_point_stands(self):
        square = _square()
        pins = ptk.SurfacePins(square).pin([[0.25, 0.5, 0.2], [2, 0.5, 0]])
        np.testing.assert_allclose(pins.read(square), [[0.25, 0.5, 0], [1, 0.5, 0]], atol=1e-12)
        np.testing.assert_allclose(pins.away, [0.2, 1])
        np.testing.assert_allclose(pins.shares.sum(axis=1), 1)

    def test_a_point_is_held_to_the_layer_that_looks_its_way(self):
        layers = ptk.SurfacePins(np.concatenate([_square(0.0), _square(0.1, turned=True)]))
        points = [[0.5, 0.25, 0.09]] * 5
        ways = [UP, DOWN, [0, 0, 0], [np.nan] * 3, [0, 0, 5]]
        self.assertEqual((layers.pin(points, ways).triangles >= 2).tolist(), [False, True, True, True, False])
        self.assertTrue((layers.pin(points).triangles >= 2).all())

    def test_how_nearly_it_must_look_so_is_the_callers(self):
        square, tilted = ptk.SurfacePins(_square()), [0, np.sin(np.radians(40)), np.cos(np.radians(40))]
        self.assertGreaterEqual(square.pin([[0.5, 0.2, 0]], [tilted], like=0.7).triangles[0], 0)
        self.assertEqual(square.pin([[0.5, 0.2, 0]], [tilted], like=0.8).triangles[0], -1)

    def test_it_looks_no_farther_than_asked_one_distance_or_one_a_point(self):
        square, points = ptk.SurfacePins(_square()), [[0.5, 0.2, 1], [0.5, 0.2, 1]]
        self.assertEqual(square.pin(points, within=0.5).triangles.tolist(), [-1, -1])
        for ways in (None, [UP, UP]):
            self.assertEqual((square.pin(points, ways, within=[0.5, 2]).triangles >= 0).tolist(), [False, True])
        # Also where what is nearest at all looks the other way.
        layers = ptk.SurfacePins(np.concatenate([_square(0.0), _square(0.1, turned=True)]))
        near = layers.pin([[0.5, 0.2, 0.1]] * 2, [UP, UP], within=[0.05, 0.5])
        self.assertEqual((near.triangles >= 0).tolist(), [False, True])

    def test_a_further_say_goes_with_the_way(self):
        layers = ptk.SurfacePins(np.concatenate([_square(z) for z in (0.0, 0.1, 0.2)] + [_square(0.05, turned=True)]))
        pins = layers.pin([[0.5, 0.2, 0.2]], [UP], keep=lambda rows, triangles: triangles // 2 != 2)
        self.assertEqual(pins.triangles[0] // 2, 1)

    def test_none_found_reads_as_no_number(self):
        for corners in (np.empty((0, 3, 3)), _square()):
            pins = ptk.SurfacePins(corners).pin([[0.5, 0.2, 9]], within=1)
            self.assertEqual((pins.triangles[0], pins.away[0]), (-1, np.inf))
            self.assertTrue(np.isnan(pins.read(corners)).all())

    def test_a_triangle_of_no_width_or_no_number_holds_nothing(self):
        sliver, lost = np.zeros((1, 3, 3)) + [0.5, 0.2, 0.5], np.full((1, 3, 3), np.nan)
        surface = ptk.SurfacePins(np.concatenate([sliver, lost, _square()]))
        self.assertTrue(np.isnan(surface.ways[:2]).all())
        self.assertGreaterEqual(surface.pin([[0.5, 0.2, 0.5]]).triangles[0], 2)
        self.assertAlmostEqual(surface.size, float(np.linalg.norm([1, 1, 0.5])))

    def test_a_corner_asked_inside_its_own_face_keeps_its_side_of_an_edge(self):
        """Two walls that meet: at the edge itself each is as near as the other."""
        floor = _square()
        wall = floor[:, :, [2, 1, 0]]  # stands on the floor's side at x = 0, looking along x
        both = np.concatenate([floor, wall])
        surface = ptk.SurfacePins(both)
        side = np.repeat([0, 0, 1, 1], 3)
        inside = surface.pin(surface.inside(both).reshape(-1, 3)).triangles // 2
        np.testing.assert_array_equal(inside, side)
        self.assertTrue((surface.pin(both.reshape(-1, 3)).triangles // 2 != side).any())

    def test_a_large_answer_is_the_one_by_hand(self):
        random = np.random.default_rng(3)
        corners, points = random.random((300, 3, 3)), random.random((200, 3))
        ways = random.normal(size=(200, 3))
        surface = ptk.SurfacePins(corners)
        found = surface.pin(points, ways)
        for row in range(len(points)):
            looks = surface.ways @ ways[row] > 0
            places = np.einsum(
                "mi,mik->mk", surface.shares(np.repeat(points[row : row + 1], 300, 0), np.arange(300)), corners
            )
            far = np.where(looks, np.linalg.norm(places - points[row], axis=1), np.inf)
            self.assertAlmostEqual(found.away[row], far.min(), places=9)


def _grid(height, count=9, turned=False):
    """A square sheet of *count* by *count* vertices over 0 to 1, at ``height(x, y)``: ``(vertices, triangles)``."""
    x, y = (side.ravel() for side in np.meshgrid(*[np.linspace(0, 1, count)] * 2, indexing="ij"))
    first = np.arange(count * count).reshape(count, count)
    a, b, c, d = (part.ravel() for part in (first[:-1, :-1], first[1:, :-1], first[1:, 1:], first[:-1, 1:]))
    rows = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    return np.stack([x, y, height(x, y)], axis=1), rows[:, ::-1] if turned else rows


class TestPinMesh(unittest.TestCase):
    """A whole mesh: each vertex on the side of the surface that those around it are on."""

    #: How far apart the lips are.
    GAP = 0.02

    @classmethod
    def setUpClass(cls):
        flat = lambda x, y: 0 * x  # noqa: E731
        (low, faces), (high, over) = _grid(flat), _grid(lambda x, y: 0 * x + cls.GAP, turned=True)
        cls.low, cls.high, cls.faces, cls.over = low, high, faces, over
        cls.count = len(faces)  # the lower lip's triangles, which look up at the upper one's
        cls.lips = ptk.SurfacePins(np.concatenate([low[faces], high[over]]))

    def test_a_lower_lip_keeps_off_the_upper_one(self):
        """A reduction leaves a vertex past the middle of the gap, or beyond it."""
        for reach in (0.6, 1.4):
            points = self.low.copy()
            points[[40, 41, 20], 2] = reach * self.GAP
            nearest = self.lips.pin(points).triangles
            self.assertEqual(int((nearest >= self.count).sum()), 3, "fixture: the nearest is the upper lip's")
            pins = self.lips.pin_mesh(points, self.faces)
            self.assertTrue((pins.triangles < self.count).all())
            np.testing.assert_allclose(pins.away[40], reach * self.GAP)
            np.testing.assert_allclose(pins.read(self.lips.corners)[40], self.low[40], atol=1e-12)

    def test_a_lining_stays_where_it_is(self):
        """It faces the surface all over, so no vertex of it differs from those around it."""
        surface = ptk.SurfacePins(self.low[self.faces])
        lining, turned = _grid(lambda x, y: 0 * x + 0.01, turned=True)
        pins = surface.pin_mesh(lining, turned)
        np.testing.assert_array_equal(pins.triangles, surface.pin(lining).triangles)
        # Under an arm: it lies on the body, and one spot of it is nearer the arm, which looks as it does.
        lining[40, 2] = 0.6 * self.GAP
        self.assertGreaterEqual(self.lips.pin(lining).triangles[40], self.count)
        self.assertLess(self.lips.pin_mesh(lining, turned).triangles[40], self.count)

    def test_a_smoothed_mesh_stands_on_what_it_was_smoothed_from(self):
        wave = lambda x, y: 0.05 * np.sin(9 * x) * np.sin(7 * y)  # noqa: E731
        (low, faces), (high, over) = _grid(wave), _grid(lambda x, y: wave(x, y) + 0.008, turned=True)
        surface = ptk.SurfacePins(np.concatenate([low[faces], high[over]]))
        fine, rows = _grid(lambda x, y: 0.93 * wave(x, y) + 0.001, count=33)
        self.assertGreater(int((surface.pin(fine).triangles >= len(faces)).sum()), 3, "fixture: some are nearer the other")
        self.assertTrue((surface.pin_mesh(fine, rows).triangles < len(faces)).all())

    def test_a_vertex_no_face_joins_takes_the_nearest(self):
        points = np.concatenate([self.low, [[0.5, 0.5, 0.9 * self.GAP], [np.nan] * 3]])
        pins = self.lips.pin_mesh(points, self.faces)
        self.assertGreaterEqual(pins.triangles[-2], self.count)
        self.assertEqual((pins.triangles[-1], pins.away[-1]), (-1, np.inf))
        self.assertTrue((pins.triangles[:-2] < self.count).all())
        alone = self.lips.pin_mesh(points, np.empty((0, 3), dtype=int))
        np.testing.assert_array_equal(alone.triangles, self.lips.pin(points).triangles)

    def test_a_vertex_that_is_nowhere_leaves_those_around_it_alone(self):
        points = self.low.copy()
        points[40, 2], points[31] = 0.6 * self.GAP, np.nan
        pins = self.lips.pin_mesh(points, self.faces)
        self.assertEqual(np.flatnonzero(pins.triangles < 0).tolist(), [31])
        self.assertTrue((pins.triangles < self.count).all())

    def test_an_open_border_is_held_as_the_rest_is(self):
        points = self.low.copy()
        border = np.flatnonzero((points[:, 0] == 0) & (points[:, 1] > 0.3) & (points[:, 1] < 0.7))
        points[border, 2] = 0.7 * self.GAP
        self.assertTrue((self.lips.pin(points).triangles[border] >= self.count).all())
        self.assertTrue((self.lips.pin_mesh(points, self.faces).triangles < self.count).all())

    def test_faces_wound_the_other_way_change_nothing(self):
        """A mirrored half joined on, or a fan somebody flipped, looks the other way and is where it is."""
        points = self.low.copy()
        points[40, 2] = 0.6 * self.GAP
        for turned in ((self.faces == 40).any(axis=1), points[self.faces, 0].mean(axis=1) > 0.5, np.arange(self.count) % 3 == 0):
            rows = np.where(turned[:, None], self.faces[:, ::-1], self.faces)
            self.assertTrue((self.lips.pin_mesh(points, rows).triangles < self.count).all())

    def test_a_strip_wound_every_which_way_goes_one_way_round(self):
        rows = np.where((np.random.default_rng(5).random(self.count) > 0.5)[:, None], self.faces[:, ::-1], self.faces)
        alike = ptk.SurfacePins._wound_alike(np.concatenate([rows, rows + 81]))
        up = np.cross(*(np.tile(self.low, (2, 1))[alike[:, k]] - np.tile(self.low, (2, 1))[alike[:, 0]] for k in (1, 2)))[:, 2] > 0
        self.assertEqual([len(set(half.tolist())) for half in np.split(up, 2)], [1, 1])

    def test_it_goes_no_farther_than_its_longest_edge(self):
        """Nothing that looks its way is near: the nearest place is kept, not one across the room."""
        patch = self.high[self.over] * [0.2, 0.2, 1] + [0.4, 0.4, 0]
        surface = ptk.SurfacePins(np.concatenate([patch, self.low[self.faces] - [0, 0, 5]]))
        sheet = self.low - [0, 0, 2.6]
        sheet[40, 2] = -2.4
        pins = surface.pin_mesh(sheet, self.faces)
        self.assertLess(pins.triangles[40], self.count)
        self.assertTrue((np.delete(pins.triangles, 40) >= self.count).all())

    def test_a_part_of_which_little_finds_a_place_the_other_way_stays(self):
        """A coat and its lining are one mesh, the lining a little smaller; by the cuff something looks its way."""
        cuff = self.low[self.faces][:: self.count // 8] * [0.2, 1, 1] - [0, 0, 0.05]
        surface = ptk.SurfacePins(np.concatenate([self.low[self.faces], cuff[:, ::-1]]))
        outer, lining = self.low + [0, 0, 0.02], self.low + [0, 0, 0.01]
        inside = self.faces[(self.low[self.faces, 0] < 0.99).all(axis=1), ::-1] + len(outer)
        rim = [[a, b, a + 81] for a, b in ((8 + 9 * k, 17 + 9 * k) for k in range(8))]
        pins = surface.pin_mesh(np.concatenate([outer, lining]), np.concatenate([self.faces, inside, rim]))
        self.assertTrue((pins.triangles < self.count).all())


if __name__ == "__main__":
    unittest.main()

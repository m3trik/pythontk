# !/usr/bin/python
# coding=utf-8
"""Tests for ``ShapeCheck``: whether a changed mesh still has the shape of the one it was made
from. Every mesh here is built, so what the check should say of it is known."""

import math
import unittest
from unittest import mock

import numpy as np

from pythontk.geo_utils.shape_check import ShapeCheck, ShapeLimits

#: Every fault read, none allowed.
EVERY = ShapeLimits(filled=0)


def sheet(across=10, along=None, size=1.0, height=None, at=(0, 0, 0)):
    """A flat (or *height* ``(x, y)``) sheet of quads, as ``(points, faces)``."""
    along = across if along is None else along
    x, y = np.meshgrid(
        np.linspace(0, size, across + 1), np.linspace(0, size, along + 1), indexing="ij"
    )
    z = np.zeros_like(x) if height is None else height(x, y)
    points = np.c_[x.ravel(), y.ravel(), z.ravel()] + at

    def corner(a, b):
        return a * (along + 1) + b

    return points, [
        (corner(a, b), corner(a + 1, b), corner(a + 1, b + 1), corner(a, b + 1))
        for a in range(across)
        for b in range(along)
    ]


def box(low, high):
    """A closed box facing out, six quads: its bottom is face 0, its top face 1... by axis."""
    points = np.array(
        [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float
    )
    faces = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    return points * (np.array(high) - low) + low, faces


def joined(*meshes):
    """Several meshes as one."""
    points, faces, count = [], [], 0
    for own, rows in meshes:
        points.append(own)
        faces += [tuple(v + count for v in face) for face in rows]
        count += len(own)
    return np.concatenate(points), faces


def tube(sides, *radii, long=2.0, closed=False):
    """An open tube for each of *radii*, the first facing out and the rest in; *closed*, their ends
    are joined into one wall (of two radii)."""
    turns = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    walls = []
    for number, radius in enumerate(radii):
        ring = np.c_[radius * np.cos(turns), radius * np.sin(turns)]
        points = np.concatenate([np.c_[ring, np.full(sides, z)] for z in (0, long)])
        faces = [
            (k, (k + 1) % sides, (k + 1) % sides + sides, k + sides)
            for k in range(sides)
        ]
        walls.append((points, flipped(faces, *range(sides)) if number else faces))
    points, faces = joined(*walls)
    if closed:
        for k in range(sides):
            after, top, within = (k + 1) % sides, sides, 2 * sides
            faces.append((k, within + k, within + after, after))
            faces.append((top + after, within + top + after, within + top + k, top + k))
    return points, faces


def rod(sides, radius, long=2.0):
    """A solid rod: a tube with a face over each end."""
    points, faces = tube(sides, radius, long=long)
    ends = [tuple(range(sides))[::-1], tuple(range(sides, 2 * sides))]
    return points, faces + ends


def plate(cells, thick):
    """A closed plate of 1 by 1, its top and bottom of *cells* by *cells* quads: the top first, the
    bottom (as many) next, the rim last."""
    top = sheet(cells)
    points, faces = joined(
        (top[0] + (0, 0, thick), top[1]), (top[0], [face[::-1] for face in top[1]])
    )
    row, under = cells + 1, len(top[0])
    ring = [a * row for a in range(cells)] + [cells * row + b for b in range(cells)]
    ring += [a * row + cells for a in range(cells, 0, -1)] + list(range(cells, 0, -1))
    return points, faces + [
        (a, a + under, b + under, b) for a, b in zip(ring, ring[1:] + ring[:1])
    ]


def ball(around, rings):
    """A closed ball of radius 1 facing out."""
    turns = np.linspace(0, 2 * math.pi, around, endpoint=False)
    points = [(0, 0, 1)]
    for rise in np.linspace(0, math.pi, rings + 1)[1:-1]:
        points += [
            (math.sin(rise) * math.cos(t), math.sin(rise) * math.sin(t), math.cos(rise))
            for t in turns
        ]
    points.append((0, 0, -1))
    faces, last = [], 1 + (rings - 2) * around
    for k in range(around):
        after = (k + 1) % around
        faces += [(0, 1 + k, 1 + after), (len(points) - 1, last + after, last + k)]
        for ring in range(rings - 2):
            a, b = 1 + ring * around, 1 + (ring + 1) * around
            faces.append((a + k, b + k, b + after, a + after))
    return np.array(points), faces


def slit(mesh, x, low, high, gap):
    """A sheet torn along a line of its vertices, from *low* to *high*, its far side *gap* away."""
    points, faces = mesh
    seam = [
        v
        for v in range(len(points))
        if abs(points[v, 0] - x) < 1e-9 and low - 1e-9 <= points[v, 1] <= high + 1e-9
    ]
    twin = {v: len(points) + number for number, v in enumerate(seam)}
    rows = [
        tuple(twin.get(v, v) if points[list(f)].mean(axis=0)[0] > x else v for v in f)
        for f in faces
    ]
    return np.vstack([points, points[seam] + (gap, 0, 0)]), rows


def without(faces, *gone):
    return [face for number, face in enumerate(faces) if number not in gone]


def flipped(faces, *turned):
    return [
        face[::-1] if number in turned else face for number, face in enumerate(faces)
    ]


def face_at(mesh, x, y):
    """The face of a sheet whose middle is nearest ``(x, y)``."""
    middles = np.array([mesh[0][list(face)].mean(axis=0) for face in mesh[1]])
    return int(np.abs(middles[:, :2] - (x, y)).sum(axis=1).argmin())


class ShapeCheckCase(unittest.TestCase):
    def reads(self, original, changed, stray=None, **faults):
        """Hold a comparison to its faults, by count (none for one not named), and its stray."""
        report = ShapeCheck(*original).compare(*changed, limits=EVERY)
        names = ("turned", "collapsed", "lost", "opened", "filled")
        got = {name: len(getattr(report, name)) for name in names}
        self.assertEqual(
            got,
            {name: faults.get(name, 0) for name in names},
            [i.message for i in report.issues],
        )
        self.assertLessEqual(report.stray, report.ceiling)
        if stray is not None:
            self.assertGreaterEqual(report.ceiling, stray * (1 - 1e-6) - 1e-6)
            self.assertAlmostEqual(report.stray, stray, delta=max(0.02 * stray, 1e-4))
        return report


class PlacesTest(unittest.TestCase):
    def test_a_place_is_given_where_the_original_stands(self):
        points, faces = sheet(3)
        check = ShapeCheck(np.asarray(points) * 40 + 100, faces)
        for index in (0, len(points) // 2):
            spot = np.asarray(points)[index] * 40 + 100
            np.testing.assert_allclose(check.places([spot]), [spot], atol=1e-6)


class StrayTest(ShapeCheckCase):
    """The farthest point of either surface from the other."""

    def test_the_same_surface_cut_another_way_strays_nowhere(self):
        fine, coarse = sheet(10), sheet(3)
        self.reads(fine, fine, stray=0)
        self.reads(fine, coarse, stray=0)
        self.reads(coarse, fine, stray=0)
        level = np.array(
            [(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)], dtype=float
        )
        self.reads(
            (level, [(0, 1, 2, 3, 4)]), (level[[0, 2, 3, 4]], [(0, 1, 2, 3)]), stray=0
        )

    def test_a_concave_face_is_read_as_the_face_it_is(self):
        bracket = np.array(
            [(0, 0, 0), (3, 0, 0), (3, 1, 0), (1, 1, 0), (1, 3, 0), (0, 3, 0)],
            dtype=float,
        )
        self.reads(
            (bracket, [(3, 4, 5, 0, 1, 2)]),
            (bracket, [(0, 1, 2, 3), (0, 3, 4, 5)]),
            stray=0,
        )

    def test_a_spike_and_a_sag_between_vertices_are_both_found(self):
        """A lone vertex is on no even scatter of points; the middle of a face laid across a hollow
        has no vertex at all."""
        flat = sheet(10)
        spiked = flat[0].copy()
        spiked[60, 2] = 0.3
        report = self.reads(flat, (spiked, flat[1]), stray=100 * 0.3 / math.sqrt(2))
        self.assertGreater(report.outward.percent, report.inward.percent)
        np.testing.assert_allclose(report.outward.at, spiked[60])

        ridge = np.array(
            [(0, 0, 0), (0, 1, 0), (1, 0, 0.3), (1, 1, 0.3), (2, 0, 0), (2, 1, 0)],
            dtype=float,
        )
        size = math.sqrt(4 + 1 + 0.09)
        lost = self.reads(
            (ridge, [(0, 2, 3, 1), (2, 4, 5, 3)]),
            (ridge, [(0, 4, 5, 1)]),
            stray=30 / size,
        )
        self.assertAlmostEqual(lost.inward.percent, 30 / size, places=3)
        filled = ShapeCheck(ridge, [(0, 4, 5, 1)]).compare(
            ridge, [(0, 2, 3, 1), (2, 4, 5, 3)], limits=EVERY
        )
        self.assertGreater(filled.outward.percent, filled.inward.percent)

    def test_the_true_farthest_is_between_the_percent_and_the_ceiling(self):
        """A sphere's facets sag most at their middles, where neither mesh has a vertex; how far is
        known. Finer precision brings the two numbers together."""
        fine, coarse = ball(96, 48), ball(12, 6)
        check = ShapeCheck(*fine)
        rng = np.random.default_rng(0)
        # What a dense scatter of points finds is a floor under the true farthest.
        rows = np.array(
            [(f[0], f[k], f[k + 1]) for f in coarse[1] for k in range(1, len(f) - 1)]
        )
        weights = rng.dirichlet((1, 1, 1), size=(len(rows), 60))
        points = np.einsum("nkw,nwd->nkd", weights, coarse[0][rows]).reshape(-1, 3)
        floor = 100 * (1 - np.linalg.norm(points, axis=1)).max() / check.size
        gaps = []
        for precision in (1.0, 0.1, 0.02):
            report = check.compare(*coarse, limits=EVERY, precision=precision)
            self.assertGreaterEqual(
                report.ceiling, floor - 0.15
            )  # the fine ball's own sag
            gaps.append(report.ceiling - report.stray)
            self.assertLessEqual(gaps[-1], max(precision, 0.02 * report.stray) + 1e-6)
        self.assertLessEqual(gaps[-1], gaps[0])

    def test_two_surfaces_that_share_every_vertex_may_still_stand_apart(self):
        """A square with one pair of corners raised, cut along one diagonal and along the other: a
        ridge and a valley, farthest apart at the middle, where neither has a vertex. How far is
        known exactly, so whatever is said of it can be held to that."""
        for rise in (0.05, 0.3, 1.0):
            points = np.array(
                [(0, 0, 0), (1, 0, rise), (1, 1, 0), (0, 1, rise)], dtype=float
            )
            check = ShapeCheck(points, [(0, 1, 2), (0, 2, 3)])
            across = [(0, 1, 3), (1, 2, 3)]
            true = 100 * rise / math.sqrt(1 + 2 * rise**2) / math.sqrt(2 + rise**2)
            for precision in (5, 0.5, 0.005):
                with self.subTest(rise=rise, precision=precision):
                    report = check.compare(points, across, precision=precision)
                    self.assertLessEqual(report.stray, true + 1e-9)
                    self.assertGreaterEqual(report.ceiling, true - 1e-9)
                    self.assertLessEqual(
                        report.ceiling - report.stray,
                        max(precision, 0.02 * report.stray) + 1e-9,
                    )
            for limit in (0.5, 0.9, 0.96, 0.99, 0.998, 1.002, 1.03, 1.1, 2):
                with self.subTest(rise=rise, limit=limit):
                    self.assertEqual(
                        check.stray(points, across, limit=limit * true) > limit * true,
                        limit < 1,
                    )

    def test_where_nothing_marks_the_farthest_point_it_is_still_found_and_bounded(self):
        """A lopsided kite cut both ways: its farthest point is no corner, no middle of an edge and
        no middle of a face of either mesh, and how far it is is known exactly."""
        for rise in (0.1, 0.5):
            points = np.array(
                [(-1, 0, 0), (0, -1, rise), (2, 0, 0), (0, math.sqrt(2), rise)]
            )
            check = ShapeCheck(points, [(0, 1, 2), (0, 2, 3)])
            across = [(0, 1, 3), (1, 2, 3)]
            size = math.sqrt(9 + (1 + math.sqrt(2)) ** 2 + rise**2)
            true = (
                100
                * 3
                * rise
                / (math.sqrt(1 + rise**2) + math.sqrt(4 + rise**2))
                / size
            )
            for precision in (1, 0.01):
                with self.subTest(rise=rise, precision=precision):
                    report = check.compare(points, across, precision=precision)
                    self.assertLessEqual(report.stray, true + 1e-9)
                    self.assertGreaterEqual(report.ceiling, true - 1e-9)
                    self.assertLessEqual(
                        report.ceiling - report.stray,
                        max(precision, 0.02 * report.stray) + 1e-9,
                    )
                # A limit is held to more closely than the distance is read.
                for short in (0.9, 0.05):
                    with self.subTest(rise=rise, precision=precision, short=short):
                        limit = true - short * precision
                        self.assertGreater(
                            check.stray(
                                points, across, limit=limit, precision=precision
                            ),
                            limit,
                        )

    def test_surfaces_too_dense_to_settle_never_pass_as_measured(self):
        """The search is given up past so many points; what it could not rule out counts against."""
        points = np.array([(0, 0, 0), (1, 0, 0.3), (1, 1, 0), (0, 1, 0.3)], dtype=float)
        check, across = (
            ShapeCheck(points, [(0, 1, 2), (0, 2, 3)]),
            [(0, 1, 3), (1, 2, 3)],
        )
        true = 100 * 0.3 / math.sqrt(1.18) / math.sqrt(2.09)
        with mock.patch.object(ShapeCheck, "_MOST", 0):
            report = check.compare(points, across, limits=ShapeLimits(stray=0.5 * true))
            self.assertFalse(report.outward.settled)
            self.assertEqual([issue.code for issue in report.issues], ["shape.strayed"])
            self.assertIn("too dense", report.issues[0].message)
            self.assertTrue(
                check.compare(points, across, limits=ShapeLimits(stray=100)).ok
            )
            for limit in (None, 0.5 * true):
                self.assertGreaterEqual(check.stray(points, across, limit=limit), true)

    def test_vertices_are_not_counted_as_the_search(self):
        """However many a mesh has, what lies between them is still looked for."""
        points = np.array([(0, 0, 0), (1, 0, 0.3), (1, 1, 0), (0, 1, 0.3)], dtype=float)
        check, across = (
            ShapeCheck(points, [(0, 1, 2), (0, 2, 3)]),
            [(0, 1, 3), (1, 2, 3)],
        )
        with mock.patch.object(ShapeCheck, "_MOST", 4):  # as many as there are vertices
            report = check.compare(points, across)
        self.assertGreater(min(report.outward.percent, report.inward.percent), 10)

    def test_a_mesh_cut_along_the_other_diagonals_is_settled_at_once(self):
        """In one plane the two cuts meet along a line, which the search has to cut along, not
        around: a corner that lies on it is where most of them are."""
        plate = box((0, 0, 0), (1, 1, 0.02))
        with mock.patch.object(ShapeCheck, "_MOST", 200):
            report = self.reads(
                plate, (plate[0], [face[1:] + face[:1] for face in plate[1]]), stray=0
            )
        self.assertTrue(report.outward.settled and report.inward.settled)
        self.assertLess(report.ceiling, 1e-9)

    def test_a_limit_of_0_holds_a_mesh_to_itself(self):
        flat = sheet(7, height=lambda x, y: np.sin(x) * y)
        self.assertTrue(
            ShapeCheck(*flat).compare(*flat, limits=ShapeLimits(stray=0)).ok
        )

    def test_the_faces_past_the_limit_are_named(self):
        flat = sheet(10)
        spiked = flat[0].copy()
        spiked[60, 2] = 0.3
        around = [number for number, face in enumerate(flat[1]) if 60 in face]
        report = ShapeCheck(*flat).compare(spiked, flat[1], limits=ShapeLimits(stray=5))
        self.assertEqual(report.outward.faces, around)
        self.assertEqual(
            ShapeCheck(*flat)
            .compare(spiked, flat[1], limits=ShapeLimits(stray=30))
            .outward.faces,
            [],
        )

    def test_stray_alone_reads_what_the_report_reads(self):
        flat = sheet(10)
        spiked = flat[0].copy()
        spiked[60, 2] = 0.3
        check = ShapeCheck(*flat)
        whole = check.compare(spiked, flat[1]).stray
        self.assertEqual(check.stray(spiked, flat[1]), whole)
        self.assertAlmostEqual(
            check.stray(spiked, flat[1], limit=2),
            whole,
            delta=0.1,
            msg="past the limit",
        )
        self.assertLessEqual(check.stray(spiked, flat[1], limit=50), 50)

    def test_a_limit_never_passes_a_mesh_that_strays_past_it(self):
        """What is skipped where a limit is stated is only how far within it a mesh lies."""
        fine = sheet(24, height=lambda x, y: 0.2 * np.sin(5 * x) * np.cos(4 * y))
        for across in (3, 5, 9):
            coarse = sheet(
                across, height=lambda x, y: 0.2 * np.sin(5 * x) * np.cos(4 * y)
            )
            check = ShapeCheck(*fine)
            exact = check.compare(*coarse, precision=0.002)
            for limit in (
                0.5 * exact.stray,
                0.997 * exact.stray,
                1.003 * exact.ceiling,
                3 * exact.ceiling,
            ):
                with self.subTest(across=across, limit=limit):
                    self.assertEqual(
                        check.stray(*coarse, limit=limit) > limit, exact.stray > limit
                    )

    def test_what_it_is_given_is_checked(self):
        mesh = sheet(3)
        check = ShapeCheck(*mesh)
        self.assertTrue(check.compare(*mesh, limits=None).ok)
        with self.assertRaisesRegex(ValueError, "ShapeLimits"):
            check.compare(*mesh, limits={"stray": 1})
        with self.assertRaisesRegex(ValueError, "three numbers"):
            ShapeCheck(mesh[0][:, :2], mesh[1])


class FacingTest(ShapeCheckCase):
    """Faces turned over."""

    def test_a_sheet_or_a_face_of_it_turned_over_is_named(self):
        flat = sheet(10)
        self.reads(
            flat, (flat[0], [face[::-1] for face in flat[1]]), stray=0, turned=100
        )
        report = self.reads(flat, (flat[0], flipped(flat[1], 3, 57)), stray=0, turned=2)
        self.assertEqual(report.turned, [3, 57])

    def test_a_thin_wall_is_told_from_one_turned_inside_out(self):
        """The other side of a thin plate lies right behind each face, and faces the other way."""
        for thick in (0.2, 0.02, 0.002, 0.0002):
            plate = box((0, 0, 0), (1, 1, thick))
            with self.subTest(thick=thick):
                self.reads(plate, plate, stray=0)
                self.reads(
                    plate, (plate[0], [face[::-1] for face in plate[1]]), turned=6
                )
                self.reads(plate, (plate[0], flipped(plate[1], 1)), turned=1)
                pair = joined(plate, box((3, 0, 0), (4, 1, 1)))
                self.reads(pair, (pair[0], flipped(pair[1], *range(6))), turned=6)

    def test_a_vertex_pulled_past_its_neighbors_folds_the_faces_it_crossed(self):
        flat = sheet(10)
        pulled = flat[0].copy()
        pulled[60, 0] += 0.13
        report = ShapeCheck(*flat).compare(pulled, flat[1], limits=EVERY)
        self.assertEqual(
            report.turned,
            [number for number, f in enumerate(flat[1]) if 60 in f and number >= 50],
        )

    def test_a_fold_in_a_thin_wall_is_told_from_the_wall_behind_it(self):
        """The folded faces come to lie on the wall's other side, which faces as they now do."""
        front = sheet(10)
        plate = joined(
            front, (front[0] - (0, 0, 0.03), [face[::-1] for face in front[1]])
        )
        pulled = plate[0].copy()
        pulled[60] += (0.2, 0, -0.03)
        self.assertEqual(
            ShapeCheck(*plate).compare(pulled, plate[1], limits=EVERY).turned, [54, 55]
        )

    def test_a_fold_is_told_in_a_mesh_cut_another_way(self):
        """No face of it is an old one, and the plate's bottom, which faces as the fold now does, is
        no part of the matter."""
        points, faces = plate(8, 0.5)
        rows = [(f[0], f[k], f[k + 1]) for f in faces for k in (1, 2)]
        pulled = points.copy()
        pulled[40] += (0.2, 0, 0.01)  # a vertex of the top, past the next one
        top = pulled[np.array(rows[:128])]
        over = np.flatnonzero(
            np.cross(top[:, 1] - top[:, 0], top[:, 2] - top[:, 0])[:, 2] < 0
        ).tolist()
        self.assertTrue(over)
        self.assertEqual(
            ShapeCheck(*plate(5, 0.5)).compare(pulled, rows, limits=EVERY).turned, over
        )

    def test_a_thin_plate_that_moved_is_not_turned_and_a_turned_one_is_told(self):
        """Moved by about its thickness it lies where its other side was, which faces the other way."""
        fine = plate(8, 0.02)
        for cells in (8, 5):
            points, faces = plate(cells, 0.02)
            for share in (0.8, 1, 1.5):
                with self.subTest(cells=cells, share=share):
                    moved = points + (0.003, 0, 0.02 * share)
                    self.reads(fine, (moved, faces))
                    self.reads(
                        fine, (moved, [face[::-1] for face in faces]), turned=len(faces)
                    )

    def test_an_open_thin_wall_that_moved_is_not_turned_and_a_turned_one_is_told(self):
        """It closes in no volume, so what is left once the move is taken out says it."""
        points, faces = tube(48, 1, 0.98)
        moved = points + (0.02, 0.006, 0.004)
        self.reads((points, faces), (moved, faces))
        self.reads((points, faces), (moved, flipped(faces, *range(48))), turned=48)
        self.reads((points, faces), (moved, flipped(faces, *range(96))), turned=96)

    def test_loose_faces_of_a_thin_plate_that_moved_are_not_held_to_their_numbers(self):
        points, faces = plate(4, 0.02)
        loose = np.concatenate([points[list(face)] for face in faces]).reshape(-1, 4, 3)
        rows = np.arange(4 * len(faces)).reshape(-1, 4)
        order = [
            *range(16, 32),
            *range(16),
            *range(32, len(faces)),
        ]  # the bottom's first, then the top's
        moved = loose[order].reshape(-1, 3) + (0, 0, 0.018)
        self.reads((loose.reshape(-1, 3), rows), (moved, rows))

    def test_a_thin_wall_cut_so_coarsely_that_its_sides_pass_each_other_is_not_turned(
        self,
    ):
        fine, coarse = tube(64, 1, 0.98, closed=True), tube(12, 1, 0.98, closed=True)
        self.reads(fine, coarse)
        self.reads(
            fine, (coarse[0], [face[::-1] for face in coarse[1]]), turned=len(coarse[1])
        )

    def test_a_shell_turned_inside_out_is_told_however_few_faces_are_left_of_it(self):
        """Six faces left of a ball lie so far within it that what is nearest them says nothing."""
        fine = ball(24, 12)
        for around, rings in ((3, 2), (3, 3), (4, 4), (6, 4)):
            points, faces = ball(around, rings)
            with self.subTest(faces=len(faces)):
                self.reads(fine, (points, faces))
                self.reads(
                    fine, (points, [face[::-1] for face in faces]), turned=len(faces)
                )
        # Of a thin tube left with eight sides and grown by its own thickness.
        thin, (points, faces) = (
            tube(64, 1, 0.98, closed=True),
            tube(8, 1.02, 1.02 * 0.98, closed=True),
        )
        self.reads(thin, (points, faces))
        self.reads(thin, (points, [face[::-1] for face in faces]), turned=len(faces))
        # Beside another shell that keeps its facing, and with a hollow inside, which faces in.
        core = ball(24, 12)
        hollow = joined(
            fine,
            (core[0] * 0.5, [face[::-1] for face in core[1]]),
            (fine[0] + (4, 0, 0), fine[1]),
        )
        few, turned = ball(3, 3), [face[::-1] for face in ball(3, 3)[1]]
        self.reads(
            hollow, joined(few, (few[0] * 0.5, turned), (few[0] + (4, 0, 0), few[1]))
        )
        self.reads(
            hollow,
            joined(few, (few[0] * 0.5, turned), (few[0] + (4, 0, 0), turned)),
            turned=9,
        )

    def test_a_thin_hollow_shell_left_with_a_few_faces_keeps_its_two_walls_apart(self):
        """Each wall fits the other's old place better than its own, both having grown."""
        fine, inward = ball(24, 12), [face[::-1] for face in ball(24, 12)[1]]
        shell = joined((fine[0] * 0.9, inward), fine)
        for around, rings in ((3, 2), (4, 2), (5, 3)):
            points, faces = ball(around, rings)
            over = [face[::-1] for face in faces]
            with self.subTest(faces=len(faces)):
                read = [
                    len(
                        ShapeCheck(*shell)
                        .compare(
                            *joined((points * 1.08, a), (points * 1.2, b)), limits=EVERY
                        )
                        .turned
                    )
                    for a, b in ((over, faces), (faces, over), (over, over))
                ]
                self.assertEqual(read, [0, 2 * len(faces), len(faces)])

    def test_a_card_with_two_faces_in_one_place_is_not_turned(self):
        """A leaf is drawn from both sides by a face each way, one on the other."""
        turn = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
        fine, coarse = sheet(9), sheet(4)
        leaves = [
            joined((m[0] @ turn, m[1]), (m[0] @ turn, [face[::-1] for face in m[1]]))
            for m in (fine, coarse)
        ]
        self.reads(*leaves, stray=0)
        # And the last digit may put either in front.
        points, faces = fine[0], [face[::-1] for face in fine[1]]
        front, back = (
            joined((points + (0, 0, z), fine[1]), (points - (0, 0, z), faces))
            for z in (1e-8, -1e-8)
        )
        self.reads(front, back, stray=0)

    def test_one_of_two_curved_sheets_turned_to_face_as_the_other_is_told(self):
        """Nearer each other than the curve sags between the vertices left of them."""

        def panes(cells, gap, *over):
            points, faces = sheet(cells, height=lambda x, y: 0.15 * (x * x + y * y))
            whole = joined(
                (points + (0, 0, gap), faces), (points, [face[::-1] for face in faces])
            )
            return whole[0], flipped(
                whole[1],
                *(
                    n
                    for pane in over
                    for n in range(pane * len(faces), (pane + 1) * len(faces))
                ),
            )

        for gap, cells in ((0.02, 2), (0.01, 2), (0.01, 3), (0.005, 6)):
            with self.subTest(gap=gap, cells=cells):
                fine = panes(24, gap)
                self.reads(fine, panes(cells, gap))
                for over in ((0,), (1,), (0, 1)):
                    self.reads(
                        fine, panes(cells, gap, *over), turned=len(over) * cells**2
                    )

    def test_a_shell_pinched_to_an_edge_is_still_one_that_faces_out_or_in(self):
        """A hard reduction leaves four faces at an edge: two boxes here, along the edge they share."""
        points = np.array(
            [
                (x, y, z)
                for x, y in ((0, 0), (1, 0), (1, 1), (0, 1), (2, 1), (2, 2), (1, 2))
                for z in (0, 1)
            ],
            dtype=float,
        )

        def block(a, b, c, d):
            a, b, c, d = (2 * v for v in (a, b, c, d))
            sides = [(p, q, q + 1, p + 1) for p, q in ((a, b), (b, c), (c, d), (d, a))]
            return [(d, c, b, a), (a + 1, b + 1, c + 1, d + 1)] + sides

        faces = block(0, 1, 2, 3) + block(2, 4, 5, 6)
        self.reads((points, faces), (points, faces), stray=0)
        self.reads((points, faces), (points, [face[::-1] for face in faces]), turned=12)

    def test_walls_that_passed_through_each_other_in_one_place_do_not_turn_the_shell(
        self,
    ):
        """A third of a thin plate is pulled through itself, far enough that the whole closes in
        less than nothing; the rest of it faces as it did."""
        front = sheet(3, 1)
        rim = [(0, 1, 9, 8), (7, 6, 14, 15)]
        rim += [(2 * (k + 1), 2 * k, 2 * k + 8, 2 * k + 10) for k in range(3)]
        rim += [(2 * k + 1, 2 * k + 3, 2 * k + 11, 2 * k + 9) for k in range(3)]
        points, faces = joined(
            front, (front[0] - (0, 0, 0.02), [face[::-1] for face in front[1]])
        )
        plate = points, faces + rim
        self.reads(plate, plate, stray=0)
        for far in (
            0.1,
            0.2,
        ):  # closing in about as much less than nothing as it did more, and twice
            with self.subTest(far=far):
                crossed = points.copy()
                crossed[[0, 1], 2], crossed[[8, 9], 2] = -far, far
                report = ShapeCheck(*plate).compare(crossed, plate[1], limits=EVERY)
                self.assertLess(len(report.turned), len(plate[1]) / 2)

    def test_a_bent_reduction_of_a_curved_sheet_is_not_turned(self):
        def height(x, y):
            return 0.2 * np.sin(3 * x) * np.cos(2 * y)

        self.reads(sheet(60, height=height), sheet(12, height=height))

    def test_a_face_that_smoothing_leaned_past_square_is_not_turned_over(self):
        # A rough skin eased twice: where a spike goes in, its sides lean, up to 120 degrees.
        points, quads = sheet(24)
        halves = [half for a, b, c, d in quads for half in ((a, b, c), (a, c, d))]
        for faces in (quads, halves):
            beside = [[] for _ in points]
            for face in faces:
                for k, v in enumerate(face):
                    beside[v] += [face[k - 1], face[(k + 1) % len(face)]]
            leaned = 0
            for seed in range(6):
                rough = points + np.random.default_rng(seed).normal(
                    0, 0.019, points.shape
                )
                eased = rough
                for _ in range(2):
                    eased = eased + 0.5 * (
                        np.array([eased[v].mean(axis=0) for v in beside]) - eased
                    )
                leans = np.array(
                    [
                        self.least_lean(rough[list(face)], eased[list(face)])
                        for face in faces
                    ]
                )
                leaned += int(((leans < 0) & (leans > -0.5)).sum())
                told = ShapeCheck(rough, faces).compare(eased, faces).turned
                self.assertEqual(
                    [face for face in told if leans[face] > -0.5], [], seed
                )
            self.assertGreater(leaned, 5)

    @staticmethod
    def least_lean(was, now):
        """The cosine to its old facing of what leans the most: a face, or a half of it."""
        cuts = [
            range(len(was)),
            *((k, (k + 1) % len(was), (k + 2) % len(was)) for k in range(len(was))),
        ]
        leans = []
        for cut in cuts:
            a, b = (
                sum(np.cross(p[cut[k - 1]], p[cut[k]]) for k in range(len(cut)))
                for p in (was, now)
            )
            leans.append(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
        return min(leans)

    def test_leaves_in_a_clump_each_moved_a_little_are_not_turned(self):
        rng = np.random.default_rng(3)
        for many, gap in ((300, 0.05), (1000, 0.1)):
            at = rng.random((many, 3)) * gap
            u, v = (
                side / np.linalg.norm(side, axis=1)[:, None]
                for side in rng.normal(size=(2, many, 3))
            )
            v = np.cross(u, v)
            v /= np.linalg.norm(v, axis=1)[:, None]
            cards = np.stack([at, at + u * 0.02, at + (u + v) * 0.02, at + v * 0.02], 1)
            moved = cards + rng.normal(0, 0.001, (many, 1, 3))
            quads = np.arange(4 * many).reshape(-1, 4)
            halves = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
            for faces in (quads, halves) if many < 1000 else (halves,):
                check = ShapeCheck(cards.reshape(-1, 3), faces)
                report = check.compare(
                    moved.reshape(-1, 3), faces, limits=ShapeLimits(stray=None)
                )
                self.assertEqual((report.turned, report.opened), ([], []))
                over = np.concatenate([faces[:5, ::-1], faces[5:]])
                report = check.compare(
                    moved.reshape(-1, 3), over, limits=ShapeLimits(stray=None)
                )
                self.assertEqual(report.turned, [0, 1, 2, 3, 4])

    def test_an_open_pair_of_walls_cut_coarser_and_moved_past_its_own_thickness(self):
        """No volume to go by and no old numbers: each wall is off by the same, so it moved."""

        def walls(cells, thick=0.02):
            points, faces = sheet(cells)
            points, faces = np.asarray(points), [list(face) for face in faces]
            under = [[v + len(points) for v in face[::-1]] for face in faces]
            rim = [k * (cells + 1) for k in range(cells + 1)]  # along one side alone
            joins = [
                [a + len(points), b + len(points), b, a] for a, b in zip(rim, rim[1:])
            ]
            return np.concatenate(
                [points, points - (0, 0, thick)]
            ), faces + under + joins

        check = ShapeCheck(*walls(12))
        points, faces = walls(4)
        for move in ((0, 0, 0.03), (0, 0, 0.06), (0.02, 0.01, -0.04)):
            self.assertEqual(check.compare(points + move, faces).turned, [], move)
            over = check.compare(points + move, [face[::-1] for face in faces]).turned
            self.assertEqual(over, list(range(len(faces))), move)

    def test_a_part_that_moved_onto_one_facing_the_other_way_is_not_turned(self):
        points, faces = sheet(8)
        roof = np.asarray(points) * [3, 3, 1] + [0, 0, 0.1]
        points, faces = joined(
            (points, faces), (roof, [face[::-1] for face in map(list, faces)])
        )
        points = np.asarray(points)
        check = ShapeCheck(points, faces)
        for move in ((0, 0, 0.1), (0.02, 0.01, 0.09)):
            self.assertEqual(check.compare(points + move, faces).turned, [])

    def test_a_plate_whose_walls_passed_through_each_other_is_inside_out(self):
        points, faces = box((0, 0, 0), (4, 4, 0.1))
        points = np.asarray(points)
        for mirror in ((1, 1, -1), (-1, 1, 1)):
            moved = (points - (2, 2, 0.05)) * mirror + (2, 2, 0.05)
            turned = ShapeCheck(points, faces).compare(moved, faces).turned
            self.assertEqual(turned, list(range(len(faces))), mirror)

    def test_a_quad_cut_the_other_way_after_a_change_is_the_same_face(self):
        # Flat but for a hair: which way it is cut turns with the hair, its facing does not.
        points, faces = sheet(12)
        rng = np.random.default_rng(1)
        rough, moved = (points + rng.normal(0, 0.004, points.shape) for _ in range(2))
        check = ShapeCheck(rough, faces)
        self.assertEqual(check.compare(moved, faces).turned, [])
        over = [
            face[::-1] if k in (5, 40, 77) else face
            for k, face in enumerate(map(list, faces))
        ]
        self.assertEqual(check.compare(moved, over).turned, [5, 40, 77])


class PartsTest(ShapeCheckCase):
    """Parts lost."""

    def setUp(self):
        self.plate = box((0, 0, 0), (4, 4, 0.2))
        self.bolt = box((1, 1, 0.2), (1.3, 1.3, 0.5))
        self.stud = box((3, 3, 0.2), (3.02, 3.02, 0.21))
        self.whole = joined(self.plate, self.bolt, self.stud)

    def test_a_part_that_is_gone_is_named_however_small(self):
        points, faces = self.whole
        report = self.reads(self.whole, (points, faces[:6] + faces[12:]), lost=1)
        self.assertEqual(report.lost[0].faces, list(range(6, 12)))
        np.testing.assert_allclose(report.lost[0].center, (1.15, 1.15, 0.35))
        self.reads(self.whole, (points, faces[:12]), lost=1)
        self.reads(self.whole, (points, faces[:6]), lost=2)
        self.reads(self.whole, (points, faces[6:12]), lost=2)

    def test_a_part_that_moved_a_little_is_not_gone(self):
        lifted = joined(
            self.plate, (self.bolt[0] + (0, 0, 0.02), self.bolt[1]), self.stud
        )
        self.reads(self.whole, lifted)
        aside = joined(self.plate, (self.bolt[0] + 0.05, self.bolt[1]), self.stud)
        self.reads(self.whole, aside)

    def test_layers_nearer_each_other_than_they_strayed_are_all_there(self):
        """A sleeve and its lining cut to a few sides: each lies nearer where the other was."""
        for gap in (0.005, 0.02, 0.05):
            fine, coarse = tube(48, 1, 1 - gap), tube(8, 1, 1 - gap)
            with self.subTest(gap=gap):
                self.reads(fine, coarse)
                if gap < 0.05:  # nearer than they strayed, the one left may be either
                    self.reads(fine, (coarse[0], coarse[1][:8]), lost=1)
                    self.reads(fine, (coarse[0], coarse[1][8:]), lost=1)
                self.reads(fine, (coarse[0], flipped(coarse[1], *range(8))), turned=8)

    def test_parts_that_touch_and_became_one_are_all_there(self):
        """The changed mesh has one shell where the original had two; each surface is there."""
        pair = joined(box((0, 0, 0), (1, 1, 1)), box((1, 0, 0), (2, 1, 1)))
        one = box((0, 0, 0.004), (2, 1, 1.004))
        self.assertEqual(ShapeCheck(*pair).compare(*one).lost, [])

    def test_a_new_part_somewhere_else_does_not_stand_in_for_one_that_is_gone(self):
        other = box((3, 0.5, 0.2), (3.1, 0.6, 1.2))
        report = ShapeCheck(*joined(self.plate, self.bolt)).compare(
            *joined(self.plate, other)
        )
        self.assertEqual([part.faces for part in report.lost], [list(range(6, 12))])

    def test_a_decal_just_off_a_surface_is_a_part_and_one_gone_is_no_hole_filled(self):
        ground, decal = sheet(8, size=4), sheet(2, size=1, at=(1, 1, 0.002))
        marked = joined(ground, decal)
        self.reads(marked, (marked[0], marked[1][:64]), lost=1)
        self.reads(marked, joined(ground, sheet(1, size=1, at=(1, 1, 0.002))))

    def test_a_part_that_rests_flush_on_another_is_told_when_it_goes(self):
        # A name plate, a label, a pad: its underside lies on the hull, which is still there.
        hull = plate(20, 0.1)
        for wide in (0.05, 0.1, 0.2):
            for high in (0.0005, 0.005, 0.05):
                pad = box((0.3, 0.4, 0.1), (0.3 + wide, 0.4 + wide, 0.1 + high))
                report = ShapeCheck(*joined(hull, pad)).compare(*hull)
                self.assertEqual(len(report.lost), 1, (wide, high))
        # Only the rim of a gasket shows between the two plates it seals.
        plates = box((0, 0, 0), (1, 1, 0.1)), box((0, 0, 0.12), (1, 1, 0.22))
        gasket = box((0, 0, 0.1), (1, 1, 0.12))
        self.assertEqual(
            len(ShapeCheck(*joined(*plates, gasket)).compare(*joined(*plates)).lost), 1
        )

    def test_a_part_half_sunk_in_another_is_still_there_once_the_two_are_one_skin(self):
        hull = plate(20, 0.3)
        for deep in (0.005, 0.02, 0.06):
            bolt = box((0.49, 0.49, 0.3 - deep), (0.51, 0.51, 0.31))
            check = ShapeCheck(*joined(hull, bolt))
            head = box(
                (0.49, 0.49, 0.3), (0.51, 0.51, 0.31)
            )  # what a union leaves of it
            head = head[0], without(head[1], 4)
            self.assertEqual(check.compare(*joined(hull, head)).lost, [], deep)
            self.assertEqual(len(check.compare(*hull).lost), 1, deep)

    def test_many_shells_in_one_space_cost_no_more_each(self):
        check = ShapeCheck._fits
        boxes = np.tile([0.0, 0, 0, 1, 1, 1], (500, 1)) + np.random.default_rng(
            0
        ).normal(0, 0.01, (500, 6))
        old, new = check(boxes, boxes)
        self.assertLessEqual(np.bincount(old).max(), ShapeCheck._CLOSEST)
        self.assertTrue(set(range(500)) <= set(old[old == new]))


class HolesTest(ShapeCheckCase):
    """Holes opened and filled."""

    def test_an_edge_cut_in_two_on_one_side_opens_nothing(self):
        points, faces = box((0, 0, 0), (1, 1, 1))
        cut = np.vstack([points, (points[4] + points[6]) / 2])
        report = self.reads(
            (points, faces), (cut, [(0, 1, 3, 2), (4, 8, 6, 7, 5)] + list(faces[2:]))
        )
        self.assertTrue(report.ok, report.issues)

    def setUp(self):
        self.flat = sheet(10)

    def cut(self, *spots):
        points, faces = self.flat
        return points, without(faces, *(face_at(self.flat, *spot) for spot in spots))

    def test_a_face_taken_out_opens_a_hole_and_put_back_fills_it(self):
        report = self.reads(
            self.flat, self.cut((0.55, 0.55)), stray=100 * 0.05 / math.sqrt(2), opened=1
        )
        self.assertEqual(len(report.opened[0].edges), 4)
        self.assertAlmostEqual(report.opened[0].length, 0.4)
        np.testing.assert_allclose(report.opened[0].center, (0.55, 0.55, 0), atol=1e-9)
        self.reads(self.cut((0.55, 0.55)), self.flat, filled=1)
        self.reads(self.cut((0.35, 0.35)), self.cut((0.75, 0.75)), opened=1, filled=1)

    def test_a_loose_face_shrunk_to_a_point_is_a_collapsed_face_and_no_hole(self):
        points, faces = self.flat
        dot = (
            np.vstack([points, [(0.5, 0.5, 0)] * 3]),
            faces + [tuple(range(len(points), len(points) + 3))],
        )
        with np.errstate(all="raise"):
            self.reads(self.flat, dot, stray=0, collapsed=1)

    def test_holes_that_touch_at_a_corner_are_told_apart(self):
        self.reads(self.flat, self.cut((0.15, 0.15)), opened=1)
        self.reads(self.flat, self.cut((0.45, 0.45), (0.55, 0.55)), opened=2)
        self.reads(
            self.cut((0.35, 0.35)), self.cut((0.35, 0.35), (0.45, 0.45)), opened=1
        )

    def test_vertices_doubled_along_a_seam_are_no_hole_until_it_gapes(self):
        """An engine's file doubles the vertices of a UV seam; the surface there is whole."""
        points, faces = self.flat
        seam = [
            v
            for v in range(len(points))
            if abs(points[v, 0] - 0.5) < 1e-9 and 0.25 < points[v, 1] < 0.75
        ]
        twin = {v: len(points) + number for number, v in enumerate(seam)}
        split = np.vstack([points, points[seam]])
        rows = [
            tuple(
                twin.get(v, v) if points[list(f)].mean(axis=0)[0] > 0.5 else v
                for v in f
            )
            for f in faces
        ]
        self.reads(self.flat, (split, rows), stray=0)
        gaping = split.copy()
        gaping[len(points) :, 0] += 0.004
        self.reads(self.flat, (gaping, rows), opened=1)

    def test_a_tear_that_reaches_an_open_border_is_told_as_one_inside_is(self):
        """It is no loop of its own, only more of the border that was there."""
        for low, high in ((0.25, 0.75), (-1, 0.55), (-1, 2)):
            torn = slit(self.flat, 0.5, low, high, 0.01)
            with self.subTest(low=low, high=high):
                report = self.reads(self.flat, torn, opened=1)
                self.assertAlmostEqual(report.opened[0].center[0], 0.505, places=2)
                self.reads(torn, self.flat, filled=1)
                self.reads(torn, torn, stray=0)
        both = slit(slit(self.flat, 0.3, -1, 0.55, 0.01), 0.7, 0.45, 2, 0.01)
        self.reads(self.flat, both, opened=2)

    def test_a_border_that_moved_or_was_cut_back_is_no_tear(self):
        """Panels a hair apart whose curved seam is cut coarser, both alike; and a corner cut off."""

        def panels(steps):
            y = np.linspace(0, 1, steps + 1)
            seam = 0.5 + 0.1 * np.sin(3 * y)
            points = [
                np.c_[x, y, np.zeros(steps + 1)]
                for x in (0 * y, seam - 0.0005, seam + 0.0005, 0 * y + 1)
            ]
            n = steps + 1
            faces = [
                (a + k, a + n + k, a + n + k + 1, a + k + 1)
                for a in (0, 2 * n)
                for k in range(steps)
            ]
            return np.concatenate(points), faces

        self.reads(panels(48), panels(6))
        # A bite out of one side, whose deep end is narrow; and all of the sheet that a tear was in.
        whole = [(0, 0), (1, 0), (1, 4), (0, 4)]
        bitten = [
            (0, 0),
            (1, 0),
            (1, 0.28),
            (0.7, 0.29),
            (0.5, 0.3),
            (0.51, 0.36),
            (1, 3.3),
            (1, 4),
            (0, 4),
        ]
        whole, bitten = (
            (np.c_[np.array(ring), np.zeros(len(ring))], [tuple(range(len(ring)))])
            for ring in (whole, bitten)
        )
        self.reads(whole, bitten)
        points, faces = slit(self.flat, 0.5, -1, 0.55, 0.01)
        self.reads(
            (points, faces),
            (
                points,
                [face for face in faces if points[list(face)].mean(axis=0)[1] > 0.6],
            ),
        )
        points, faces = self.flat
        corner = [
            number
            for number, face in enumerate(faces)
            if points[list(face)].mean(axis=0)[:2].sum() < 0.35
        ]
        self.reads(self.flat, (points, without(faces, *corner)))

    def test_every_vertex_doubled_reads_as_the_mesh_it_is(self):
        points, faces = self.cut((0.55, 0.55))
        loose = np.concatenate([points[list(face)] for face in faces])
        rows = np.arange(len(loose)).reshape(-1, 4).tolist()
        self.reads((points, faces), (loose, rows), stray=0)
        self.reads((loose, rows), (points, faces), stray=0)
        self.reads(self.flat, (loose, rows), opened=1)


class InputTest(ShapeCheckCase):
    """What the meshes are given as, and what is wrong with them."""

    def test_size_and_place_change_nothing(self):
        """Single precision too, in which applications keep their meshes."""
        points, faces = sheet(10)
        cut = without(faces, face_at((points, faces), 0.55, 0.55))
        for size, away in ((1e-4, 0), (1e5, 0), (1, 1e4)):
            with self.subTest(size=size, away=away):
                placed = (points * size + away).astype(np.float32)
                self.reads((placed, faces), (placed, cut), opened=1)

    def test_far_from_the_origin_fine_detail_is_kept(self):
        """A mesh placed far out in double precision is as fine as it was about its own origin."""
        fine, coarse = ball(64, 32), ball(48, 24)
        here = ShapeCheck(*fine).compare(*coarse)
        for away in (1e3, 1e5):
            with self.subTest(away=away):
                there = ShapeCheck(fine[0] + (away, 0, 0), fine[1]).compare(
                    coarse[0] + (away, 0, 0), coarse[1]
                )
                self.assertEqual((there.collapsed_before, there.collapsed), (0, []))
                self.assertAlmostEqual(there.stray, here.stray, places=4)

    def test_far_out_in_single_precision_the_last_digit_is_no_gap(self):
        """An engine's file has each face's corners rounded for themselves."""
        points, faces = sheet(10, size=10, at=(1000, 2000, 50))
        loose = np.concatenate([points[list(face)] for face in faces]).astype(
            np.float32
        )
        loose = np.nextafter(
            loose,
            np.float32(1e9)
            * np.random.default_rng(0).choice([-1, 1], loose.shape).astype(np.float32),
        )
        rows = np.arange(len(loose)).reshape(-1, 4)
        self.reads((points.astype(np.float32), faces), (loose, rows), stray=0)

    def test_one_vertex_blown_far_away_does_not_hide_the_rest(self):
        points, faces = sheet(10)
        blown = points.copy()
        blown[60] = (1e8, 0, 0)
        report = ShapeCheck(points, faces).compare(blown, faces)
        self.assertEqual(report.collapsed, [])
        self.assertTrue(math.isfinite(report.stray))
        np.testing.assert_allclose(report.outward.at, blown[60])

    def test_quads_may_be_given_as_an_array(self):
        cube = box((0, 0, 0), (1, 1, 1))
        self.reads(cube, (cube[0], np.array(cube[1])), stray=0)
        self.assertEqual(
            self.reads(cube, (cube[0], np.array(flipped(cube[1], 4))), turned=1).turned,
            [4],
        )

    def test_a_vertex_there_is_none_of_is_refused(self):
        points, faces = sheet(2)
        for wrong in ([(0, 1, -1)], [(0, 1, 4, -3)], [(0, 1, 99)], [(0, 1, 2, 99)]):
            with self.assertRaises(IndexError):
                ShapeCheck(points, faces).compare(points, faces + wrong)

    def test_a_face_of_two_corners_has_no_width(self):
        points, faces = sheet(2)
        self.assertEqual(
            self.reads(
                (points, faces), (points, faces + [(0, 1)]), collapsed=1
            ).collapsed,
            [4],
        )

    def test_loose_faces_written_in_another_order_are_not_taken_for_the_same(self):
        """A mesh whose faces share no vertex says nothing by its numbers."""
        points, faces = box((0, 0, 0), (1, 1, 0.05))
        loose = np.concatenate([points[list(face)] for face in faces])
        rows = np.arange(24).reshape(-1, 4)
        moved = loose.reshape(-1, 4, 3)[[1, 0, 3, 2, 5, 4]].reshape(-1, 3)
        self.reads((loose, rows), (moved, rows), stray=0)

    def test_triangles_are_told_by_the_face_they_are_of(self):
        points, faces = sheet(4)
        rows = np.array(
            [(f[0], f[k], f[k + 1]) for f in flipped(faces, 5) for k in (1, 2)]
        )
        owner = np.repeat(np.arange(16), 2)
        report = ShapeCheck(points, faces).compare(points, rows, owner)
        self.assertEqual(report.turned, [5])
        with self.assertRaises(ValueError):
            ShapeCheck(points, rows, owner[:-1])
        with self.assertRaises(ValueError):
            ShapeCheck(points, faces, np.arange(16))

    def test_faces_with_no_width_are_counted_past_those_the_original_has(self):
        points, faces = sheet(10)
        thin = faces + [(0, 1, 0)]
        self.assertEqual(
            self.reads((points, faces), (points, thin), collapsed=1).collapsed, [100]
        )
        report = ShapeCheck(points, thin).compare(points, thin)
        self.assertEqual(
            (len(report.collapsed), report.collapsed_before, report.ok), (1, 1, True)
        )

    def test_a_vertex_no_face_uses_counts_for_nothing(self):
        points, faces = sheet(10)
        self.reads(
            (np.vstack([points, [(99, 99, 99)]]), faces),
            (np.vstack([points, [(-99, 0, 0)]]), faces),
            stray=0,
        )

    def test_a_corner_that_is_no_number_fails_any_limits(self):
        points, faces = sheet(10)
        blown = points.copy()
        blown[60] = math.nan
        check = ShapeCheck(points, faces)
        report = check.compare(blown, faces, limits=ShapeLimits(*[None] * 6))
        self.assertEqual(
            report.broken, [number for number, face in enumerate(faces) if 60 in face]
        )
        self.assertEqual([issue.code for issue in report.issues], ["shape.broken"])
        self.assertEqual(check.stray(blown, faces), math.inf)

    def test_a_mesh_left_with_no_surface_holds_no_shape(self):
        points, faces = sheet(2)
        check = ShapeCheck(points, faces)
        for changed in ((points, []), ([], []), (points * 0, faces)):
            report = check.compare(*changed, limits=EVERY)
            self.assertEqual(report.stray, math.inf)
            self.assertEqual(len(report.lost), 1)
            self.assertFalse(report.ok)
            self.assertEqual(check.stray(*changed), math.inf)

    def test_an_original_with_no_surface_is_refused(self):
        for points, faces in (
            ([], []),
            ([(0, 0, 0)] * 3, [(0, 1, 2)]),
            ([(0, 0, 0), (1, 0, 0), (2, 0, 0)], [(0, 1, 2)]),
        ):
            with self.assertRaises(ValueError):
                ShapeCheck(points, faces)


class SilhouetteTest(ShapeCheckCase):
    """What each part has left to see (``ShapeLimits.thinned``)."""

    LIMITS = ShapeLimits(*[None] * 6, thinned=25)

    def ceiling(self, *rods):
        """A wide plate with thin rods under it, each ``(sides, radius)``."""
        hung = []
        for number, (sides, radius) in enumerate(rods):
            points, faces = rod(sides, radius, long=8.0)
            hung.append((points + (3.0 * number, 5.0, -2.0), faces))
        return joined(box((-5, 0, 6), (15, 10, 7)), *hung)

    def test_a_rod_drawn_to_a_line_strays_nothing_of_the_mesh_and_is_gone_from_the_picture(self):
        check = ShapeCheck(*self.ceiling((24, 0.1), (24, 0.1)))
        changed = self.ceiling((4, 0.1), (3, 0.004))
        self.assertTrue(check.compare(*changed).ok)
        report = check.compare(*changed, limits=self.LIMITS)
        self.assertEqual([issue.code for issue in report.issues], ["shape.thinned"])
        (part,) = report.thinned
        self.assertLess(part.kept, 10)
        self.assertAlmostEqual(part.center[0], 3.0, places=5)
        self.assertIn("1 part keeps less than 75% of the silhouette it had", report.issues[0].message)

    def test_a_part_that_is_gone_keeps_nothing_and_a_neighbor_does_not_vouch_for_it(self):
        whole = self.ceiling((24, 0.1), (24, 0.1))
        kept = self.ceiling((24, 0.1))
        report = ShapeCheck(*whole).compare(*kept, limits=self.LIMITS)
        self.assertEqual([round(part.kept) for part in report.thinned], [0])

    def test_the_mesh_itself_and_one_of_fewer_sides_lose_nothing_past_the_limit(self):
        whole = self.ceiling((24, 0.1), (16, 0.2))
        for changed in (whole, self.ceiling((4, 0.1), (5, 0.2))):
            self.assertEqual(ShapeCheck(*whole).compare(*changed, limits=self.LIMITS).thinned, [])

    def test_unread_unless_asked(self):
        whole = self.ceiling((24, 0.1))
        self.assertIsNone(ShapeCheck(*whole).compare(*whole).thinned)

    def test_strain_is_the_share_of_the_limits_a_mesh_takes_up(self):
        """1 is at a limit: what a search for the lightest that holds both asks."""
        check = ShapeCheck(*rod(24, 1.0))
        limits = ShapeLimits(stray=20, thinned=25)
        shares = [check.strain(*rod(sides, 1.0), limits=limits) for sides in (24, 8, 5, 3)]
        self.assertEqual(shares, sorted(shares))
        self.assertAlmostEqual(shares[0], 0.0, places=5)
        self.assertLess(shares[2], 1.0)
        self.assertGreater(check.strain(*rod(3, 0.5), limits=limits), 1.0)
        self.assertEqual(check.strain(np.empty((0, 3)), [], limits=limits), math.inf)
        with self.assertRaises(ValueError):
            check.strain(*rod(8, 1.0), limits=ShapeLimits(thinned=0))


class LimitsTest(unittest.TestCase):
    """What the caller allows, and what is said of what passes it."""

    def setUp(self):
        points, faces = sheet(10)
        self.check = ShapeCheck(points, faces)
        self.points, self.faces = points.copy(), flipped(without(faces, 55), 3)
        self.points[20, 2] = 0.1

    def test_each_fault_past_its_limit_is_one_issue_that_says_where(self):
        report = self.check.compare(self.points, self.faces)
        self.assertEqual(
            [issue.code for issue in report.issues],
            ["shape.strayed", "shape.turned", "shape.opened"],
        )
        self.assertIn("(0.1, 0.9, 0.1)", report.issues[0].message)
        self.assertIn("1 face is turned over", report.issues[1].message)
        self.assertFalse(report.ok)

    def test_a_fault_allowed_passes_and_one_not_asked_is_not_read(self):
        self.assertTrue(
            self.check.compare(
                self.points,
                self.faces,
                limits=ShapeLimits(stray=10, turned=1, opened=1),
            ).ok
        )
        report = self.check.compare(
            self.points, self.faces, limits=ShapeLimits(*[None] * 7)
        )
        self.assertTrue(report.ok)
        self.assertEqual(
            (
                report.stray,
                report.ceiling,
                report.turned,
                report.collapsed,
                report.lost,
                report.opened,
                report.filled,
                report.thinned,
            ),
            (None,) * 8,
        )

    def test_a_limit_is_a_number_of_0_or_more(self):
        for wrong in (ShapeLimits(stray=-1), ShapeLimits(turned=math.nan)):
            with self.assertRaises(ValueError):
                self.check.compare(self.points, self.faces, limits=wrong)
        for wrong in (0, -1, math.nan):
            with self.assertRaises(ValueError):
                self.check.compare(self.points, self.faces, precision=wrong)
            with self.assertRaises(ValueError):
                self.check.stray(self.points, self.faces, limit=wrong)


if __name__ == "__main__":
    unittest.main()

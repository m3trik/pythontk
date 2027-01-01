# !/usr/bin/python
# coding=utf-8
"""Tests for ``MeshCheck``: whether a game can take a mesh as it is. Every mesh here is built, so what
the check should say of it is known."""

import math
import unittest

import numpy as np

import pythontk as ptk
from pythontk.geo_utils.mesh_check import MeshCheck, MeshLimits

QUADS = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))


def cube(low, high):
    points = [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    return np.array(points, dtype=float), list(QUADS)


def together(*meshes):
    points, faces, start = [], [], 0
    for some, of in meshes:
        points.append(some)
        faces += [tuple(start + v for v in face) for face in of]
        start += len(some)
    return np.concatenate(points), faces


UNIT = cube((0, 0, 0), (1, 1, 1))


class StackedTest(unittest.TestCase):
    def test_a_clean_box_passes(self):
        report = MeshCheck.read(*UNIT)
        self.assertTrue(report.ok, report.issues)
        self.assertEqual((report.triangles, report.pieces, report.stacked), (12, 1, 0))

    def test_two_boxes_through_each_other(self):
        report = MeshCheck.read(*together(UNIT, cube((0.5, 0.25, 0.25), (1.5, 0.75, 0.75))))
        # the small box's half inside: its end 0.25 and four sides 0.5 x 0.5; the unit box's: a 0.5 x 0.5 patch
        inside, whole = 0.25 + 4 * 0.25 + 0.25, 6 + 2 * 0.25 + 4 * 0.5
        self.assertAlmostEqual(report.stacked, 100 * inside / whole, delta=1.0)
        self.assertEqual([i.code for i in report.issues], ["mesh.stacked"])

    def test_pieces_apart_are_no_stack(self):
        report = MeshCheck.read(*together(UNIT, cube((2, 0, 0), (3, 1, 1))))
        self.assertEqual((report.pieces, report.stacked), (2, 0))

    def test_a_small_piece_hidden_whole_is_found(self):
        report = MeshCheck.read(*together(UNIT, cube((0.5, 0.5, 0.5), (0.501, 0.501, 0.501))))
        self.assertTrue(set(report.hidden) & set(range(6, 12)))

    def test_a_piece_resting_on_another_hides_only_where_they_touch(self):
        report = MeshCheck.read(*together(UNIT, cube((0.25, 0.25, 1), (0.75, 0.75, 1.5))))
        self.assertAlmostEqual(report.stacked, 100 * 0.5 / (6 + 1.5), delta=1.0)

    def test_a_room_seen_from_inside_hides_nothing(self):
        points, faces = cube((-2, -2, -2), (3, 3, 3))
        report = MeshCheck.read(*together((points, [face[::-1] for face in faces]), UNIT))
        self.assertEqual(report.stacked, 0)

    def test_more_pieces_than_meant(self):
        two = together(UNIT, cube((0.4, 0.4, 0.4), (0.5, 0.5, 0.5)))
        self.assertIn("mesh.pieces", [i.code for i in MeshCheck.read(*two, limits=MeshLimits(pieces=1)).issues])
        self.assertNotIn("mesh.pieces", [i.code for i in MeshCheck.read(*two).issues])

    def test_the_face_that_points_in_is_judged_from_its_own_outside(self):
        points, faces = UNIT
        report = MeshCheck.read(*together(UNIT, (points + [3, 0, 0], [face[::-1] for face in faces])))
        self.assertEqual(report.stacked, 0)


def bar(outline, ends=None):
    """The outline, counterclockwise from above, drawn up into a closed bar. *ends*: the faces that fill
    it, else a fan from its middle, which only an outline that is seen whole from there is filled by."""
    n, middle = len(outline), np.mean(outline, axis=0)
    points = [[x, y, z] for z in (0, 1) for x, y in outline] + [[*middle, 0], [*middle, 1]]
    sides = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    low = [(i, (i + 1) % n, 2 * n) for i in range(n)] if ends is None else ends
    high = [tuple(2 * n + 1 if i == 2 * n else i + n for i in face) for face in low]
    return np.array(points, dtype=float), sides + [face[::-1] for face in low] + high


class CrossedTest(unittest.TestCase):
    """One piece that runs through itself."""

    def test_a_bent_piece_that_clears_itself_passes(self):
        outline = [(0, 0), (3, 0), (4, 0), (4, 1), (4, 3), (3, 3), (3, 1), (0, 1)]
        report = MeshCheck.read(*bar(outline, [(0, 1, 6, 7), (1, 2, 3, 6), (3, 4, 5, 6)]))
        self.assertEqual(report.crossed, 0)
        self.assertTrue(report.ok, report.issues)

    def test_an_inner_side_that_comes_out_in_front(self):
        # a sheet whose back is pushed through its front between x = 1 and x = 3
        outline = [(0, 0), (1, 0), (1.5, 1.5), (2.5, 1.5), (3, 0), (4, 0), (4, 1), (0, 1)]
        report = MeshCheck.read(*bar(outline))
        self.assertGreater(report.crossed, 5)
        self.assertEqual([i.code for i in report.issues], ["mesh.crossed"])
        self.assertTrue(report.hidden)

    def test_a_piece_that_overlaps_itself(self):
        # a hook whose tip runs into its own stem
        outline = [(0, 0), (4, 0), (4, 3), (0.5, 3), (0.5, 2), (3, 2), (3, 1), (1, 1), (1, 4), (0, 4)]
        report = MeshCheck.read(*bar(outline))
        self.assertIn("mesh.crossed", [i.code for i in report.issues])

    def test_a_room_and_a_piece_that_points_in_do_not_cross_themselves(self):
        points, faces = UNIT
        self.assertEqual(MeshCheck.read(points, [face[::-1] for face in faces]).crossed, 0)

    def test_a_sharp_groove_is_sound_whichever_corner_comes_first(self):
        # one step off the groove's bottom, straight out of one side, is inside the other side
        outline = [(0, 0), (4, 0), (4, 3), (2.5, 3), (2, 1), (1.5, 3), (0, 3)]
        points, faces = bar(outline, [(0, 1, 4), (1, 2, 3, 4), (0, 4, 5, 6)])
        for face in range(len(faces)):
            for turn in range(len(faces[face])):
                first = faces[face][turn:] + faces[face][:turn]
                report = MeshCheck.read(points, [first] + faces[:face] + faces[face + 1 :])
                self.assertEqual(report.issues, [], first)

    def test_two_pieces_through_each_other_are_stacked_and_not_crossed(self):
        report = MeshCheck.read(*together(UNIT, cube((0.5, 0.25, 0.25), (1.5, 0.75, 0.75))))
        self.assertEqual(report.crossed, 0)

    def test_it_is_left_unread_when_asked(self):
        self.assertIsNone(MeshCheck.read(*UNIT, limits=MeshLimits(crossed=None)).crossed)


class SkinTest(unittest.TestCase):
    def test_an_open_box_is_told_by_its_edges(self):
        points, faces = UNIT
        report = MeshCheck.read(points, faces[:-1])
        self.assertEqual(len(report.open_edges), 4)
        self.assertEqual([i.code for i in report.issues], ["mesh.open"])
        self.assertTrue(MeshCheck.read(points, faces[:-1], limits=MeshLimits(open_edges=math.inf)).ok)

    def test_a_uv_seam_is_no_hole(self):
        points, faces = UNIT
        split = points[np.array(faces).reshape(-1)]
        report = MeshCheck.read(split, np.arange(24).reshape(6, 4).tolist())
        self.assertEqual((report.pieces, report.open_edges, report.ok), (1, [], True))

    def test_a_wall_inside_shares_its_edges_with_three(self):
        points, faces = together(UNIT, cube((1, 0, 0), (2, 1, 1)))
        report = MeshCheck.read(points, faces, limits=MeshLimits(stacked=None))
        self.assertEqual(len(report.crowded_edges), 0)  # two closed boxes, four and four
        points, faces = UNIT
        report = MeshCheck.read(points, faces + [(0, 1, 7, 6)])  # a wall from edge to edge
        # the two edges it joins, and the diagonals that cut the two faces it crosses into triangles
        self.assertEqual(report.crowded_edges, [(0, 1), (0, 6), (1, 7), (6, 7)])
        self.assertIn("mesh.crowded", [i.code for i in report.issues])


    def test_a_triangle_of_no_width_on_an_edge_crowds_nothing(self):
        """What a CAD mesher leaves on an edge: the two faces beside it still meet there, and only there."""
        points, faces = UNIT
        points = np.concatenate([points, [[0, 0, 0.5]]])
        report = MeshCheck.read(points, faces + [(0, 8, 1)], limits=MeshLimits(open_edges=math.inf))
        self.assertEqual(report.crowded_edges, [])
        self.assertEqual(report.needles, [6])


class TriangleTest(unittest.TestCase):
    def test_a_long_clean_pole_has_no_needles(self):
        """Long and thin beside itself is how a pole is built; what counts is thin on screen too."""
        report = MeshCheck.read(*cube((0, 0, 0), (1, 1, 60)))
        self.assertEqual(report.needles, [])

    def test_a_sliver_is_one_and_passes_unless_asked(self):
        points, faces = UNIT
        points = np.concatenate([points, [[0, 0.5, 1.0], [0, 0.5001, 1.0]]])
        report = MeshCheck.read(points, faces + [(8, 9, 7)])
        self.assertEqual(report.needles, [6])
        self.assertNotIn("mesh.needles", [i.code for i in report.issues])
        report = MeshCheck.read(points, faces + [(8, 9, 7)], limits=MeshLimits(needles=0))
        self.assertIn("mesh.needles", [i.code for i in report.issues])

    def test_a_budget(self):
        self.assertEqual([i.code for i in MeshCheck.read(*UNIT, limits=MeshLimits(triangles=10)).issues], ["mesh.dense"])

    def test_a_corner_that_is_no_number_fails_any_limits(self):
        points = UNIT[0].copy()
        points[0, 0] = np.nan
        report = MeshCheck.read(points, UNIT[1], limits=MeshLimits(*[None] * len(MeshLimits._fields)))
        self.assertEqual([i.code for i in report.issues], ["mesh.broken"])

    def test_no_surface_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no surface"):
            MeshCheck.read([], [])

    def test_a_fault_left_unread_is_none(self):
        report = MeshCheck.read(*UNIT, limits=MeshLimits(stacked=None, open_edges=None, crowded_edges=None, needles=None))
        self.assertEqual((report.stacked, report.open_edges, report.crowded_edges, report.needles), (None,) * 4)


class ReviewTest(unittest.TestCase):
    def test_a_review_takes_what_it_reports(self):
        """Its codes are kinds an agent marks by, too: one name for one fault."""
        report = MeshCheck.read(*together(UNIT, cube((0.5, 0.25, 0.25), (1.5, 0.75, 0.75))))
        review = ptk.IssueReview("part")
        (mark,) = review.suggest(report.issues, "MeshCheck")
        self.assertIn(mark.kind, ptk.IssueMark.KINDS)
        self.assertEqual(review.own_kinds, {})


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""Tests for ``MeshReduction``: a mesh made lighter and held to its shape.

What is asked of a reduction (a target, a max deviation), how far one strays
(the farthest any point of either surface lies from the other, as a percent
of the source's size), the search for the lightest that holds, and the parts
of a combined mesh read against their own form.
"""

import math
import unittest

from pythontk.file_utils.mesh_reduction import MeshReduction


class DeviationTest(unittest.TestCase):
    """``deviation``: how far a level strays from LOD0, from the distances a
    host measured between the two surfaces, as a percent of LOD0's size."""

    BOX = ((0.0, 0.0, 0.0), (30.0, 40.0, 0.0))  # a diagonal of 50

    def test_it_is_the_far_end_of_the_distances_as_a_percent_of_lod0s_diagonal(self):
        self.assertAlmostEqual(MeshReduction.deviation([0.0, 0.5, 1.0], [0.0, 0.25], self.BOX), 2.0)
        self.assertAlmostEqual(MeshReduction.deviation([0.0], [0.0, 2.5], self.BOX), 5.0, msg="either way counts")

    def test_the_farthest_point_sets_it_however_few_lie_that_far(self):
        """A pillar or a rail is little of a surface and all of its outline:
        the few points on one that a level lost are the shape it broke."""
        self.assertAlmostEqual(MeshReduction.deviation([0.1] * 199 + [20.0], [0.0], self.BOX), 40.0)
        self.assertAlmostEqual(MeshReduction.deviation([0.0], [0.1] * 4999 + [20.0], self.BOX), 40.0)

    def test_an_unknown_or_flat_box_is_not_measured(self):
        self.assertIsNone(MeshReduction.deviation([1.0], [1.0], None))
        self.assertIsNone(MeshReduction.deviation([1.0], [1.0], ((0, 0, 0), (0, 0, 0))))

    def test_a_surface_with_nothing_to_measure_holds_no_shape(self):
        """A level reduced to no area gives no point to measure from, and one
        blown up gives distances that are no numbers: neither is LOD0's
        shape, however the other way reads."""
        self.assertEqual(MeshReduction.deviation([], [0.1], self.BOX), math.inf)
        self.assertEqual(MeshReduction.deviation([0.1], [], self.BOX), math.inf)
        self.assertEqual(MeshReduction.deviation([0.1, float("nan")], [0.1], self.BOX), math.inf)
        self.assertEqual(MeshReduction.deviation([0.1], [0.1] * 500 + [math.inf], self.BOX), math.inf)


def _box(center, half):
    """A closed box as ``(points, triangles)``: 8 corners, 12 triangles."""
    cx, cy, cz = center
    hx, hy, hz = half if isinstance(half, tuple) else (half, half, half)
    points = [(cx + sx * hx, cy + sy * hy, cz + sz * hz) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    triangles = [
        (0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4),
        (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5),
    ]  # fmt: skip
    return points, triangles


def _join(*meshes):
    """Meshes as one: each stays a shell of its own."""
    points, triangles = [], []
    for mesh_points, mesh_triangles in meshes:
        offset = len(points)
        points.extend(mesh_points)
        triangles.extend(tuple(index + offset for index in triangle) for triangle in mesh_triangles)
    return points, triangles


class BrokenPartsTest(unittest.TestCase):
    """``broken_parts``: the parts of a combined mesh that no longer hold
    their own shape at a level. A body twenty units across carries a knob two
    units across; a level that leaves a sliver of the knob has a broken part,
    and the sliver's triangles are named for removal."""

    BODY = _box((0, 0, 0), 10)
    KNOB = _box((0, 11, 0), 1)
    SLIVER = ([(-1, 10, 0), (1, 10, 0), (0, 12, 0.05)], [(0, 1, 2)])
    LOD0 = _join(BODY, KNOB)

    def test_a_part_left_as_a_sliver_is_named(self):
        level = _join(self.BODY, self.SLIVER)
        triangles, parts = MeshReduction.broken_parts(self.LOD0, level, deviation=10.0)
        self.assertEqual((triangles, parts), ([12], 1), "the level's thirteenth triangle is the sliver")

    def test_a_part_flush_on_another_still_owns_its_remains(self):
        """The knob stands on the body, its underside on the body's top: half
        the sliver's points are as near the one as the other. Whichever the
        search names first, the sliver is the knob's (it lies nearer the
        knob's surface than the body's), however the mesh is ordered, turned
        or scaled."""
        import numpy as np

        turn = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])  # a rotation

        def placed(mesh):
            points, triangles = mesh
            return (np.asarray(points, dtype=float) @ turn.T * 3.0 + (100.0, 50.0, 0.0)), triangles

        # A knob well under a tenth of the mesh however it is turned (a box
        # a tenth of the body's is exactly a tenth of its turned bounds).
        knob = _box((0, 10.8, 0), 0.8)
        left = ([(-0.8, 10, 0), (0.8, 10, 0), (0, 11.6, 0.05)], [(0, 1, 2)])
        for move in (lambda mesh: mesh, placed):
            for lod0, level, sliver in (
                (_join(self.BODY, knob), _join(self.BODY, left), [12]),
                (_join(knob, self.BODY), _join(left, self.BODY), [0]),
                (_join(knob, self.BODY), _join(self.BODY, left), [12]),
            ):
                self.assertEqual(MeshReduction.broken_parts(move(lod0), move(level), deviation=None), (sliver, 1))

    def test_a_part_that_holds_its_shape_stays(self):
        self.assertEqual(MeshReduction.broken_parts(self.LOD0, self.LOD0, deviation=2.0), ([], 0))

    def test_a_part_whose_absence_shows_no_more_than_its_remains_goes_past_the_limit_too(self):
        """The knob stands 2 units proud of a mesh about 36 across: its loss
        strays over 5 percent, past a limit of 2, and no further than twice
        what the sliver left of it strays."""
        level = _join(self.BODY, self.SLIVER)
        self.assertEqual(MeshReduction.broken_parts(self.LOD0, level, deviation=2.0), ([12], 1))
        self.assertEqual(MeshReduction.broken_parts(self.LOD0, level, deviation=None), ([12], 1))

    def test_a_part_whose_absence_would_show_more_than_its_remains_stays(self):
        """A post 3 units tall, left a flat sliver its full height: broken,
        and still where the post stood. Without it the post's place strays
        3, over twice what the sliver strays from the post: it stays, and a
        level limit its loss fits within (60 percent) is no leave to lose
        it."""
        post = _box((0, 11.5, 0), (0.3, 1.5, 0.3))
        sliver = ([(-0.3, 10, 0), (0.3, 10, 0), (0, 13, 0.02)], [(0, 1, 2)])
        lod0, level = _join(self.BODY, post), _join(self.BODY, sliver)
        for limit in (2.0, None, 60.0):
            self.assertEqual(MeshReduction.broken_parts(lod0, level, deviation=limit), ([], 0), limit)

    def test_another_parts_points_keep_their_surface(self):
        """A plate lies on the body with a stud on it; the level leaves the
        stud a sliver and the plate whole. Were the plate taken for the
        stud's remains, its points would stand past the limit without it:
        it stays, with or without a limit stated."""
        plate = _box((0, 13, 0), (6, 0.2, 6))
        stud = _box((0, 13.7, 0), 0.5)
        sliver = ([(-0.5, 13.2, 0), (0.5, 13.2, 0), (0, 14.2, 0.02)], [(0, 1, 2)])
        lod0, level = _join(self.BODY, plate, stud), _join(self.BODY, plate, sliver)
        for limit in (2.0, None):
            self.assertEqual(MeshReduction.broken_parts(lod0, level, deviation=limit), ([24], 1), limit)

    # A cup stands on the body, open at its top, and a lamp two units across
    # sits on its rim, closing it.
    CUP = (_box((0, 11, 0), 1)[0], [t for t in _box((0, 11, 0), 1)[1] if t not in ((2, 6, 3), (3, 6, 7))])
    LAMP = _box((0, 12.5, 0), (1, 0.5, 1))

    def test_a_broken_part_that_still_closes_another_parts_opening_stays(self):
        """The level leaves the lamp a flat lid: a third of its size from
        its form, so broken, and its loss no further off than twice that.
        The lid still lies on the cup's rim: without it the cup shows open,
        which the lamp's remains do not."""
        lid = ([(-1, 12, -1), (1, 12, -1), (-1, 12, 1), (1, 12, 1)], [(0, 2, 1), (1, 2, 3)])
        lod0, level = _join(self.BODY, self.CUP, self.LAMP), _join(self.BODY, self.CUP, lid)
        for limit in (2.0, None, 60.0):
            self.assertEqual(MeshReduction.broken_parts(lod0, level, deviation=limit), ([], 0), limit)

    def test_a_broken_part_that_no_longer_closes_the_opening_is_removed(self):
        """The level leaves the lamp a sliver at one corner of the rim: the
        cup shows open with it or without it."""
        sliver = ([(-1, 12, -1), (-0.8, 12, -1), (-1, 13, -1)], [(0, 1, 2)])
        lod0, level = _join(self.BODY, self.CUP, self.LAMP), _join(self.BODY, self.CUP, sliver)
        self.assertEqual(MeshReduction.broken_parts(lod0, level, deviation=2.0), ([22], 1))

    def test_a_broken_part_beside_an_opening_it_never_closed_is_removed(self):
        """A knob stands against the cup's side, as tall as the cup: one of
        the rim's four edges runs along it. The cup was open before, and the
        sliver the level leaves of the knob closes none of it."""
        knob = _box((1.5, 11, 0), (0.5, 1, 0.5))
        sliver = ([(2, 10.5, -0.3), (2, 10.5, 0.3), (1.98, 11.5, 0)], [(0, 1, 2)])  # on its far side
        lod0, level = _join(self.BODY, self.CUP, knob), _join(self.BODY, self.CUP, sliver)
        self.assertEqual(MeshReduction.broken_parts(lod0, level, deviation=2.0), ([22], 1))

    def test_how_far_a_part_may_stray_is_stated(self):
        """A tile 0.2 thick, left with its top face alone: under half its
        surface, a fourteenth of its size from its form. Whole at the default
        8 percent, broken at 2."""
        tile = _box((0, 10.1, 0), (1, 0.1, 1))
        top = ([(-1, 10.2, -1), (1, 10.2, -1), (-1, 10.2, 1), (1, 10.2, 1)], [(0, 2, 1), (1, 2, 3)])
        lod0, level = _join(self.BODY, tile), _join(self.BODY, top)
        self.assertEqual(MeshReduction.broken_parts(lod0, level, deviation=60.0), ([], 0))
        triangles, parts = MeshReduction.broken_parts(lod0, level, deviation=60.0, part_deviation=2.0)
        self.assertEqual((triangles, parts), ([12, 13], 1))

    def test_a_part_whose_remains_read_better_than_its_absence_stays(self):
        """The knob stands half a unit aside at the level, a seventh of its
        size from its form, every face of it still there: past the limit,
        and still a knob. Without it the level would stray 2 units there,
        over twice the half unit it strays now, so it stays, whatever the
        level's own limit allows. (The catch: a first level of a combined
        mesh lost the small blocks at its window corners, a third of a unit
        off, because their loss fit inside the level's limit.)"""
        aside = _join(self.BODY, _box((0.5, 11, 0), 1))
        for limit in (2.0, None, 60.0):
            self.assertEqual(MeshReduction.broken_parts(self.LOD0, aside, deviation=limit), ([], 0), limit)

    def test_a_part_over_a_tenth_of_the_mesh_stays(self):
        """A rail half the body's length lies on it, left a sliver at one
        end: a part that size is no clutter to clear, whatever is left of
        it (it is made again instead, ``strained_parts``). A rail a third as
        long goes."""
        rail = _box((0, 10.5, 0), (5, 0.5, 0.5))
        sliver = ([(-5, 10, 0), (-4, 10, 0), (-4.5, 11, 0.05)], [(0, 1, 2)])
        lod0, level = _join(self.BODY, rail), _join(self.BODY, sliver)
        for limit in (2.0, None, 60.0):
            self.assertEqual(MeshReduction.broken_parts(lod0, level, deviation=limit), ([], 0), limit)
        short = _box((0, 10.5, 0), (1.5, 0.5, 0.5))
        stub = ([(-1.5, 10, 0), (-0.5, 10, 0), (-1, 11, 0.05)], [(0, 1, 2)])
        self.assertEqual(
            MeshReduction.broken_parts(_join(self.BODY, short), _join(self.BODY, stub), deviation=60.0), ([12], 1)
        )

    def test_a_part_with_nothing_left_at_the_level_is_not_counted(self):
        self.assertEqual(MeshReduction.broken_parts(self.LOD0, self.BODY, deviation=None), ([], 0))

    def test_a_mesh_of_one_part_has_none_to_judge(self):
        self.assertEqual(MeshReduction.broken_parts(self.BODY, self.SLIVER, deviation=None), ([], 0))

    def test_never_every_part(self):
        """Every part is small and past the limit: a block a tenth of a unit
        aside, the tile on it left its top face alone, a far block left a
        sliver. The block kept most of its shape, so it stays, and the
        tile's remains go against it; the far block's absence would show, so
        its sliver stays too."""
        block, tile, far = _box((0, 0, 0), 1), _box((0, 1.1, 0), (1, 0.1, 1)), _box((50, 0, 0), 1)
        top = ([(-1, 1.2, -1), (1, 1.2, -1), (-1, 1.2, 1), (1, 1.2, 1)], [(0, 2, 1), (1, 2, 3)])
        sliver = ([(49, -1, 0), (51, -1, 0), (50, 1, 0.05)], [(0, 1, 2)])
        level = _join(_box((0.1, 0, 0), 1), top, sliver)
        found = MeshReduction.broken_parts(_join(block, tile, far), level, deviation=None, part_deviation=2.0)
        self.assertEqual(found, ([12, 13], 1))

    def test_loose_faces_are_not_parts(self):
        """A mesh whose every face is a shell of its own (unwelded) has no
        part to judge."""
        points, triangles = [], []
        for box_points, box_triangles in (self.BODY, self.KNOB):
            for triangle in box_triangles:
                triangles.append(tuple(range(len(points), len(points) + 3)))
                points.extend(box_points[index] for index in triangle)
        level = _join(self.BODY, self.SLIVER)
        self.assertEqual(MeshReduction.broken_parts((points, triangles), level, deviation=None), ([], 0))

    def test_a_parts_limit_is_a_percent_above_zero_or_none(self):
        self.assertIsNone(MeshReduction.check_part_deviation(None))
        self.assertEqual(MeshReduction.check_part_deviation(8), 8.0)
        self.assertEqual(MeshReduction.check_part_deviation(250), 250.0, "a part can stray past its own size")
        for wrong in (0, -1, float("nan"), float("inf"), "eight", [8]):
            with self.assertRaises(ValueError, msg=repr(wrong)):
                MeshReduction.check_part_deviation(wrong)

    def test_a_host_search_is_asked_in_place_of_every_triangle(self):
        """The search is the host's: asked for the level's points against
        LOD0, for LOD0's against the level, and for the trial without the
        broken part."""
        from pythontk.math_utils._math_utils import MathUtils

        level = _join(self.BODY, self.SLIVER)
        asked = []

        def nearest(points, surface, without):
            asked.append((surface, None if without is None else list(without)))
            mesh_points, mesh_triangles = self.LOD0 if surface == "source" else level
            rows = [triangle for index, triangle in enumerate(mesh_triangles) if without is None or index not in set(without)]
            distances, hits = MathUtils.nearest_triangles(points, mesh_points, rows)
            if without is not None:  # the hits name the level's own triangles
                kept = [index for index in range(len(mesh_triangles)) if index not in set(without)]
                hits = [kept[hit] for hit in hits]
            return distances, hits

        self.assertEqual(MeshReduction.broken_parts(self.LOD0, level, nearest, deviation=10.0), ([12], 1))
        self.assertEqual(asked, [("source", None), ("reduced", None), ("reduced", [12])])


class StrainedPartsTest(unittest.TestCase):
    """``strained_parts``: the large parts of a combined mesh that stray past
    the level's max deviation of their OWN size. A body twenty units across
    carries a rail ten long: over a tenth of the mesh, so never left out
    (``broken_parts``), and made again on its own instead."""

    BODY = _box((0, 0, 0), 10)
    RAIL = _box((0, 10.5, 0), (5, 0.5, 0.5))
    LOD0 = _join(BODY, RAIL)
    RAILS = list(range(12, 24))  # the rail's triangles, in LOD0 and in a level that kept it

    @staticmethod
    def _bent(lift):
        """The rail with one end lifted."""
        points, triangles = _box((0, 10.5, 0), (5, 0.5, 0.5))
        return [(x, y + (lift if x > 0 else 0.0), z) for x, y, z in points], triangles

    def test_a_large_part_past_the_limit_of_its_own_size_is_named(self):
        """One end lifted 1: a tenth of the rail's size, and under 3 percent
        of the mesh's. Named with its triangles in LOD0 and in the level."""
        level = _join(self.BODY, self._bent(1.0))
        self.assertEqual(MeshReduction.strained_parts(self.LOD0, level, deviation=2.0), [(self.RAILS, self.RAILS)])
        self.assertEqual(MeshReduction.strained_parts(self.LOD0, level, deviation=20.0), [])

    def test_a_part_is_read_against_its_own_remains_not_a_neighbors(self):
        """Half the rail is gone, and the body lies right under where it
        was: the missing half's points stand half a unit from the BODY, and
        five from what is left of the rail."""
        level = _join(self.BODY, _box((-2.5, 10.5, 0), (2.5, 0.5, 0.5)))
        self.assertEqual(MeshReduction.strained_parts(self.LOD0, level, deviation=20.0), [(self.RAILS, self.RAILS)])

    def test_a_large_part_with_nothing_left_is_named_with_no_triangles_of_the_level(self):
        """A mast twenty tall stands on the body, and the level kept the body
        alone: the mast's points stand up to twenty from it."""
        lod0 = _join(self.BODY, _box((0, 20, 0), (0.5, 10, 0.5)))
        self.assertEqual(MeshReduction.strained_parts(lod0, self.BODY, deviation=2.0), [(self.RAILS, [])])

    def test_a_small_part_is_not_held_this_way(self):
        """A knob two across is under a tenth of the mesh: left out when it
        breaks, never made again."""
        lod0, level = _join(self.BODY, _box((0, 11, 0), 1)), _join(self.BODY, _box((0.5, 11, 0), 1))
        self.assertEqual(MeshReduction.strained_parts(lod0, level, deviation=2.0), [])

    def test_a_part_that_holds_its_shape_is_not_named(self):
        self.assertEqual(MeshReduction.strained_parts(self.LOD0, self.LOD0, deviation=2.0), [])

    def test_a_mesh_of_one_part_or_a_level_held_to_no_limit_has_none(self):
        self.assertEqual(MeshReduction.strained_parts(self.RAIL, self._bent(1.0), deviation=2.0), [])
        self.assertEqual(MeshReduction.strained_parts(self.LOD0, _join(self.BODY, self._bent(1.0)), deviation=None), [])

    def test_the_parts_come_in_lod0s_order(self):
        """Two rails, both bent: each with its own triangles."""
        second = ([(x, y, z + 5) for x, y, z in self.RAIL[0]], self.RAIL[1])
        bent = self._bent(1.0)
        lod0 = _join(self.BODY, self.RAIL, second)
        level = _join(self.BODY, bent, ([(x, y, z + 5) for x, y, z in bent[0]], bent[1]))
        later = list(range(24, 36))
        self.assertEqual(
            MeshReduction.strained_parts(lod0, level, deviation=2.0), [(self.RAILS, self.RAILS), (later, later)]
        )


class LightestTest(unittest.TestCase):
    """``lightest``: one mesh (a part made again on its own) reduced to the
    fewest triangles that hold a limit."""

    def test_the_lightest_count_that_holds_is_found_between_the_two_ends(self):
        asked, gone = [], []

        def make(count):
            asked.append(count)
            return count

        level, triangles = MeshReduction.lightest(
            10, 1000, 2.0, make, lambda made: (made, 5.0 if made < 300 else 1.0), gone.append
        )
        self.assertEqual(level, triangles)
        self.assertTrue(300 <= triangles <= 330, triangles)
        self.assertTrue(all(10 < count < 1000 for count in asked), asked)
        self.assertNotIn(level, gone, "the level found stands")

    def test_the_heaviest_reduction_is_tried_before_none_is_given(self):
        """A mesh that holds at 900 of its 1,000 triangles and no lower is
        still reduced: the heaviest count that is a reduction is tried."""
        asked, gone = [], []

        def make(count):
            asked.append(count)
            return count

        level, triangles = MeshReduction.lightest(
            10, 1000, 2.0, make, lambda made: (made, 5.0 if made < 900 else 1.0), gone.append
        )
        self.assertEqual((level, triangles), (909, 909), asked)
        self.assertNotIn(909, gone, "the level found stands")

    def test_none_when_nothing_lighter_holds(self):
        """The caller keeps the part whole."""
        made = []
        self.assertEqual(
            MeshReduction.lightest(10, 1000, 2.0, lambda count: made.append(count) or count, lambda level: (level, 5.0), made.remove),
            (None, None),
        )
        self.assertEqual(made, [], "every trial is discarded")


class AskedTest(unittest.TestCase):
    """What is asked of one reduction: a target (a percent of the mesh's
    triangles kept, or a triangle count) and the max deviation it is held
    to."""

    def test_a_target_is_a_percent_kept_or_a_triangle_count(self):
        self.assertEqual(MeshReduction.check_target(50), 50.0)
        self.assertEqual(MeshReduction.check_target("12.5"), 12.5)
        self.assertEqual(MeshReduction.check_target(5000, "triangles"), 5000)
        self.assertIsInstance(MeshReduction.check_target(5000.0, "triangles"), int)

    def test_a_target_out_of_range_is_refused_with_what_it_takes(self):
        for wrong, unit in ((0, "percent"), (100, "percent"), (-5, "percent"), ("half", "percent"), (float("nan"), "percent")):
            with self.assertRaises(ValueError, msg=(wrong, unit)) as caught:
                MeshReduction.check_target(wrong, unit)
            self.assertIn("percent of the mesh's triangles", str(caught.exception))
        for wrong in (3, 12.5, 0):
            with self.assertRaises(ValueError, msg=wrong) as caught:
                MeshReduction.check_target(wrong, "triangles")
            self.assertIn("whole number, 4 or more", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            MeshReduction.check_target(50, "vertices")
        self.assertIn("percent, triangles", str(caught.exception))

    def test_the_count_asked_of_a_mesh(self):
        self.assertEqual(MeshReduction.count(4000, 50), 2000)
        self.assertEqual(MeshReduction.count(4001, 12.5), 500)
        self.assertEqual(MeshReduction.count(4000, 1500, "triangles"), 1500)
        self.assertEqual(MeshReduction.count(100, 1), 4, "never under the fewest a closed surface has")

    def test_a_max_deviation_is_a_percent_of_the_size_or_none(self):
        self.assertIsNone(MeshReduction.check_limit(None))
        self.assertEqual(MeshReduction.check_limit(2), 2.0)
        self.assertEqual(MeshReduction.check_limit("0.5"), 0.5)
        for wrong in (0, -1, 101, "tight", float("inf")):
            with self.assertRaises(ValueError, msg=wrong) as caught:
                MeshReduction.check_limit(wrong)
            self.assertIn("percent of the mesh's size", str(caught.exception))

    def test_a_symmetry_is_an_object_axis_or_none(self):
        self.assertEqual(MeshReduction.SYMMETRY_AXES, ("x", "y", "z"))
        self.assertIsNone(MeshReduction.check_symmetry(None))
        self.assertEqual(MeshReduction.check_symmetry("x"), "x")
        self.assertEqual(MeshReduction.check_symmetry("Y"), "y")
        for wrong in ("w", "xy", "", True, False, 0):
            with self.assertRaises(ValueError, msg=wrong) as caught:
                MeshReduction.check_symmetry(wrong)
            self.assertIn("an object axis, x, y, z or None", str(caught.exception))

    def test_where_a_reduction_landed(self):
        self.assertEqual(MeshReduction.landing(1000, 1004, 4000), MeshReduction.AS_ASKED)
        self.assertEqual(MeshReduction.landing(1000, 1500, 4000), MeshReduction.SHORT, "over its target by more than the tolerance")
        self.assertEqual(MeshReduction.landing(1000, 4000, 4000), MeshReduction.NO_LIGHTER)
        self.assertEqual(MeshReduction.landing(1000, None, 4000), MeshReduction.AS_ASKED, "not known: taken as made")


class TypedTargetsTest(unittest.TestCase):
    """A field's targets: the numbers and the unit they are stated in."""

    def test_a_percent_sign_states_percent(self):
        self.assertEqual(MeshReduction.typed_targets("50%"), ([50.0], "percent"))
        self.assertEqual(MeshReduction.typed_targets("50% 25"), ([50.0, 25.0], "percent"))

    def test_bare_numbers_state_triangles(self):
        self.assertEqual(MeshReduction.typed_targets("5000, 2500"), ([5000.0, 2500.0], "triangles"))

    def test_blank_holds_no_target(self):
        self.assertEqual(MeshReduction.typed_targets("")[0], [])
        self.assertEqual(MeshReduction.typed_targets(None)[0], [])

    def test_what_is_no_number_is_refused(self):
        with self.assertRaises(ValueError):
            MeshReduction.typed_targets("half")


class _Reducer:
    """A host's three callables over a mesh that strays ``strays(count)``
    percent at a count and reduces no further than *floor*."""

    def __init__(self, strays, floor=0):
        self.strays, self.floor = strays, floor
        self.made, self.dropped = [], []

    def make(self, count):
        mesh = {"asked": count, "count": max(int(count), self.floor)}
        self.made.append(mesh)
        return mesh

    def measure(self, mesh):
        return mesh["count"], self.strays(mesh["count"])

    def discard(self, mesh):
        self.dropped.append(mesh)

    @property
    def standing(self):
        return [mesh for mesh in self.made if not any(mesh is gone for gone in self.dropped)]


class FitTest(unittest.TestCase):
    """``fit``: one reduction to one goal. A count that holds the shape is
    made as asked; one that strays is made again at the lightest count that
    holds; with no count the lightest within the limit is found."""

    def fit(self, count, limit, above, strays, floor=0):
        reducer = _Reducer(strays, floor)
        fit = MeshReduction.fit(count, limit, above, reducer.make, reducer.measure, reducer.discard)
        self.assertEqual(
            [id(mesh) for mesh in reducer.standing],
            [id(fit.made)] if fit.made is not None else [],
            "every other trial was discarded",
        )
        return fit, reducer

    def test_a_count_that_holds_is_made_as_asked_and_nothing_is_searched(self):
        fit, reducer = self.fit(1000, 2.0, 4000, strays=lambda count: 0.5)
        self.assertEqual((fit.outcome, fit.triangles, fit.asked, fit.limit), (MeshReduction.AS_ASKED, 1000, 1000, 2.0))
        self.assertEqual(len(reducer.made), 1)

    def test_a_count_held_to_no_limit_is_kept_as_made(self):
        fit, reducer = self.fit(1000, None, 4000, strays=lambda count: 50.0)
        self.assertEqual((fit.outcome, fit.triangles), (MeshReduction.AS_ASKED, 1000))
        self.assertEqual(len(reducer.made), 1)

    def test_a_count_that_strays_is_raised_to_the_lightest_that_holds(self):
        fit, _reducer = self.fit(500, 2.0, 20000, strays=lambda count: 10000.0 / count)
        self.assertEqual(fit.outcome, MeshReduction.HELD)
        self.assertGreaterEqual(fit.triangles, 5000)
        self.assertLessEqual(fit.triangles, 5000 * (1.0 + MeshReduction.TARGET_TOLERANCE) + 1)
        self.assertEqual((fit.asked, fit.strays, fit.landed), (500, 20.0, 500), "what the count asked came to")

    def test_no_count_asks_for_the_lightest_within_the_limit(self):
        fit, _reducer = self.fit(None, 1.0, 20000, strays=lambda count: 10000.0 / count)
        self.assertEqual(fit.outcome, MeshReduction.AS_ASKED)
        self.assertGreaterEqual(fit.triangles, 10000)
        self.assertLessEqual(fit.triangles, 10000 * (1.0 + MeshReduction.TARGET_TOLERANCE) + 1)
        self.assertIsNone(fit.asked)

    def test_nothing_made_when_nothing_lighter_holds(self):
        fit, _reducer = self.fit(None, 1.0, 20000, strays=lambda count: 5.0)
        self.assertEqual((fit.made, fit.triangles, fit.outcome), (None, None, MeshReduction.NONE_HOLDS))
        fit, _reducer = self.fit(500, 1.0, 20000, strays=lambda count: 5.0)
        self.assertEqual((fit.made, fit.outcome, fit.strays), (None, MeshReduction.NONE_HOLDS, 5.0))

    def test_a_mesh_that_reduces_no_further_lands_short_or_not_at_all(self):
        fit, _reducer = self.fit(500, 2.0, 4000, strays=lambda count: 0.1, floor=1200)
        self.assertEqual((fit.outcome, fit.triangles), (MeshReduction.SHORT, 1200))
        fit, _reducer = self.fit(500, 2.0, 4000, strays=lambda count: 0.1, floor=4000)
        self.assertEqual((fit.made, fit.outcome, fit.landed), (None, MeshReduction.NO_LIGHTER, 4000))

    def test_neither_a_count_nor_a_limit_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            MeshReduction.fit(None, None, 4000, None, None, None)
        self.assertIn("a target or a max deviation", str(caught.exception))

    def test_a_chain_s_trials_are_shared(self):
        """A chain hands its trials on: a count seen to stray is not tried
        again, and what this search tries is added for the next."""
        seen = [(3000, 3000, 9.0)]
        reducer = _Reducer(lambda count: 10000.0 / count)
        fit = MeshReduction.fit(None, 2.0, 20000, reducer.make, reducer.measure, reducer.discard, seen)
        self.assertTrue(all(mesh["asked"] > 3000 for mesh in reducer.made), [mesh["asked"] for mesh in reducer.made])
        self.assertGreater(len(seen), 1)
        self.assertGreaterEqual(fit.triangles, 5000)


class ReduceTest(unittest.TestCase):
    """``reduce``: one mesh to one goal, and the sentence that says where it
    came out other than as asked."""

    def reduce(self, triangles, strays, floor=0, **asked):
        reducer, said = _Reducer(strays, floor), []
        fit = MeshReduction.reduce("pump", triangles, reducer.make, reducer.measure, reducer.discard, note=said.append, **asked)
        return fit, said, reducer

    def test_as_asked_says_nothing(self):
        fit, said, _reducer = self.reduce(4000, lambda count: 0.2, count=2000, limit=1.0)
        self.assertEqual((fit.triangles, said), (2000, []))

    def test_a_count_raised_to_hold_the_shape_is_said(self):
        fit, said, _reducer = self.reduce(20000, lambda count: 10000.0 / count, count=500, limit=2.0)
        self.assertEqual(said, [f"pump: {fit.triangles:,} triangles, not the 500 asked: fewer strays past 2% of its size."])

    def test_the_lightest_within_a_limit_says_nothing_when_found(self):
        fit, said, _reducer = self.reduce(20000, lambda count: 10000.0 / count, limit=1.0)
        self.assertGreaterEqual(fit.triangles, 10000)
        self.assertEqual(said, [])

    def test_a_mesh_nothing_lighter_holds_for_is_left_and_said(self):
        fit, said, reducer = self.reduce(20000, lambda count: 5.0, limit=1.0)
        self.assertIsNone(fit.made)
        self.assertEqual(said, ["pump: not reduced: nothing lighter stays within 1% of its size."])
        self.assertEqual(reducer.standing, [])
        fit, said, _reducer = self.reduce(20000, lambda count: 5.0, count=500, limit=1.0)
        self.assertEqual(
            said, ["pump: not reduced: at 500 triangles it strays 5% of its size, and nothing lighter stays within 1%."]
        )

    def test_a_mesh_that_reduces_no_further_is_said(self):
        fit, said, _reducer = self.reduce(4000, lambda count: 0.1, floor=1200, count=500)
        self.assertEqual(said, ["pump: 1,200 triangles, not the 500 asked: the mesh reduces no further."])
        fit, said, _reducer = self.reduce(4000, lambda count: 0.1, floor=4000, count=500)
        self.assertIsNone(fit.made)
        self.assertEqual(said, ["pump: not reduced: the mesh reduces no further."])

    def test_a_mesh_as_light_as_asked_already_is_left_and_nothing_is_made(self):
        fit, said, reducer = self.reduce(400, lambda count: 0.1, count=500)
        self.assertEqual((fit.made, fit.outcome), (None, MeshReduction.NO_LIGHTER))
        self.assertEqual(reducer.made, [])
        self.assertEqual(said, ["pump: not reduced: its 400 triangles are no more than the 500 asked."])


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""Tests for ``MeshReduction``: a mesh made lighter and held to its shape.

What is asked of a reduction (a target, a max deviation), the search for the
lightest that holds, and the parts of a combined mesh read against their own
form. How far one strays is ``ShapeCheck``'s (``test_shape_check.py``).
"""

import unittest

import numpy as np

from pythontk.file_utils.mesh_reduction import MeshReduction
from pythontk.geo_utils.shape_check import ShapeCheck, ShapeLimits


class ShapeLimitTest(unittest.TestCase):
    def test_a_reduction_and_a_shape_check_hold_to_the_same_limit(self):
        """Stated in both, since the check loads numpy and a panel that offers the limit need not."""
        self.assertEqual(MeshReduction.SHAPE_LIMIT, ShapeLimits().stray)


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
        it (it is made again instead, ``failing_parts``). A rail a third as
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
        LOD0, for LOD0's against the level, for the level's corners against
        LOD0 (whose remains each shell is), and for the trial without the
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
        self.assertEqual(asked, [("source", None), ("reduced", None), ("source", None), ("reduced", [12])])


class FailingPartsTest(unittest.TestCase):
    """``failing_parts``: the parts of a combined mesh that no longer hold their OWN form. The
    large ones first, held to the level's max deviation of their own size. A body twenty units across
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

    @staticmethod
    def failing(source, reduced, **limits):
        """Each part as its triangles in the source and what the level kept of it."""
        return [(part.source, part.reduced) for part in MeshReduction.failing_parts(source, reduced, **limits)]

    def test_a_large_part_past_the_limit_of_its_own_size_is_named(self):
        """One end lifted 1: a tenth of the rail's size, and under 3 percent
        of the mesh's. Named with its triangles in LOD0 and in the level."""
        level = _join(self.BODY, self._bent(1.0))
        self.assertEqual(self.failing(self.LOD0, level, deviation=2.0), [(self.RAILS, self.RAILS)])
        self.assertEqual(self.failing(self.LOD0, level, deviation=20.0), [])

    def test_a_part_is_read_against_its_own_remains_not_a_neighbors(self):
        """Half the rail is gone, and the body lies right under where it
        was: the missing half's points stand half a unit from the BODY, and
        five from what is left of the rail."""
        level = _join(self.BODY, _box((-2.5, 10.5, 0), (2.5, 0.5, 0.5)))
        self.assertEqual(self.failing(self.LOD0, level, deviation=20.0), [(self.RAILS, self.RAILS)])

    def test_a_large_part_with_nothing_left_is_named_with_no_triangles_of_the_level(self):
        """A mast twenty tall stands on the body, and the level kept the body
        alone: the mast's points stand up to twenty from it."""
        lod0 = _join(self.BODY, _box((0, 20, 0), (0.5, 10, 0.5)))
        self.assertEqual(self.failing(lod0, self.BODY, deviation=2.0), [(self.RAILS, [])])

    def test_a_small_part_is_not_held_this_way(self):
        """A knob two across is under a tenth of the mesh: its deviation is ``part_deviation``'s."""
        lod0, level = _join(self.BODY, _box((0, 11, 0), 1)), _join(self.BODY, _box((0.5, 11, 0), 1))
        self.assertEqual(self.failing(lod0, level, deviation=2.0), [])

    def test_a_part_that_holds_its_shape_is_not_named(self):
        self.assertEqual(self.failing(self.LOD0, self.LOD0, deviation=2.0), [])

    def test_a_mesh_of_one_part_or_a_level_held_to_no_limit_has_none(self):
        self.assertEqual(self.failing(self.RAIL, self._bent(1.0), deviation=2.0), [])
        self.assertEqual(self.failing(self.LOD0, _join(self.BODY, self._bent(1.0)), deviation=None), [])

    def test_the_parts_come_in_lod0s_order(self):
        """Two rails, both bent: each with its own triangles."""
        second = ([(x, y, z + 5) for x, y, z in self.RAIL[0]], self.RAIL[1])
        bent = self._bent(1.0)
        lod0 = _join(self.BODY, self.RAIL, second)
        level = _join(self.BODY, bent, ([(x, y, z + 5) for x, y, z in bent[0]], bent[1]))
        later = list(range(24, 36))
        self.assertEqual(
            self.failing(lod0, level, deviation=2.0), [(self.RAILS, self.RAILS), (later, later)]
        )

    def test_the_name_it_had_still_answers_for_the_large_parts(self):
        level = _join(self.BODY, self._bent(1.0))
        with self.assertWarns(DeprecationWarning):
            named = MeshReduction.strained_parts(self.LOD0, level, deviation=2.0)
        self.assertEqual(named, [(self.RAILS, self.RAILS)])


class RemadePartsTest(unittest.TestCase):
    """``remade``: a failing part made again alone, by the fewest triangles that hold its own limits."""

    def ask(self, share, tried=None):
        """A box three long, a trial of *n* triangles short of it by ``share(n)``: the count found."""
        whole, limits = _box((0, 0, 0), (1.5, 0.5, 0.5)), ShapeLimits(*[None] * len(ShapeLimits._fields))
        self.made, self.gone, self.asked = {}, [], []

        def make(count, strain):
            points, rows = _box((0, 0, 0), (1.5 * (1 - share(count)), 0.5, 0.5))
            self.asked.append(count)
            self.made[len(self.made)] = np.asarray(points), np.asarray(rows * max(1, count // 12))
            return len(self.made) - 1

        part = MeshReduction.Part([], [], limits._replace(stray=5.0), "box")
        found = MeshReduction.remade(
            part, ShapeCheck(*whole), 480, make, self.made.get, self.gone.append, tried=tried
        )
        self.assertEqual(len(self.gone), len(self.made) - (found is not None), "every trial not kept is discarded")
        return None if found is None else len(self.made[found][1])

    def test_it_is_made_as_light_as_its_limits_allow(self):
        count = self.ask(lambda n: 0.0 if n >= 120 else 0.3)
        self.assertTrue(108 <= count <= 132, count)

    def test_nothing_lighter_holds_and_it_stands_whole(self):
        self.assertIsNone(self.ask(lambda n: 0.3))

    def test_what_one_search_found_serves_the_next_of_its_form(self):
        tried = {}
        first = self.ask(lambda n: 0.0 if n >= 120 else 0.3, tried)
        self.assertGreater(len(self.asked), 2)
        self.assertEqual(self.ask(lambda n: 0.0 if n >= 120 else 0.3, tried), first)
        self.assertEqual(len(self.asked), 1)


class ThinnedPartsTest(unittest.TestCase):
    """``failing_parts(thinning=)``: a part of any size that lost too much of its silhouette, for a host to make again
    alone. A plate forty across carries pins two long: a twentieth of the mesh, worth nothing to its deviation."""

    PLATE = _box((0, 0, 0), (20, 0.5, 20))
    PINS = [_box((x, 1.5, 0), (0.2, 1, 0.2)) for x in (-10, 0, 10)]
    LOD0 = _join(PLATE, *PINS)
    ROWS = [list(range(12 * k, 12 * k + 12)) for k in range(1, 4)]

    def level(self, *pins):
        return _join(self.PLATE, *pins)

    def test_a_pin_squashed_to_a_line_strays_nothing_of_the_mesh_and_is_named(self):
        line = _box((0, 1.5, 0), (0.004, 1, 0.004))
        level = self.level(self.PINS[0], line, self.PINS[2])
        self.assertLess(ShapeCheck(*self.LOD0).stray(*level), 1.0)
        self.assertEqual(MeshReduction.failing_parts(self.LOD0, level, deviation=2.0), [])
        (part,) = MeshReduction.failing_parts(self.LOD0, level, deviation=2.0, thinning=25)
        self.assertEqual((part.source, part.reduced), (self.ROWS[1], self.ROWS[1]))
        self.assertEqual((part.limits.stray, part.limits.thinned), (MeshReduction.PART_LIMIT, 25))

    def test_a_pin_that_is_gone_is_named_with_nothing_left(self):
        found = MeshReduction.failing_parts(self.LOD0, self.level(self.PINS[0], self.PINS[2]), thinning=25)
        self.assertEqual([(part.source, part.reduced) for part in found], [(self.ROWS[1], [])])

    def test_a_pin_a_little_thinner_holds(self):
        level = self.level(self.PINS[0], _box((0, 1.5, 0), (0.17, 1, 0.17)), self.PINS[2])
        self.assertEqual(MeshReduction.failing_parts(self.LOD0, level, thinning=25), [])
        self.assertEqual(len(MeshReduction.failing_parts(self.LOD0, level, thinning=5)), 1)

    def test_a_small_part_moved_aside_is_named_where_a_part_deviation_is_stated(self):
        """It is as large to see as it was, and stands elsewhere: its silhouette alone does not tell."""
        aside = _box((0.5, 1.5, 0), (0.2, 1, 0.2))
        level = self.level(self.PINS[0], aside, self.PINS[2])
        self.assertEqual(MeshReduction.failing_parts(self.LOD0, level, thinning=25), [])
        (part,) = MeshReduction.failing_parts(self.LOD0, level, thinning=25, part_deviation=6)
        self.assertEqual((part.source, part.limits.stray), (self.ROWS[1], 6.0))
        self.assertEqual(MeshReduction.failing_parts(self.LOD0, level, part_deviation=6), [], "left out, not made again")

    def test_a_mesh_of_one_part_is_held_to_its_silhouette_too(self):
        """A pipe that is a mesh of its own, drawn to a line, strays by its radius: under 2 percent of its length."""
        pipe, line = _box((0, 0, 0), (20, 0.2, 0.2)), _box((0, 0, 0), (20, 0.002, 0.002))
        self.assertLess(ShapeCheck(*pipe).stray(*line), 2.0)
        (part,) = MeshReduction.failing_parts(pipe, line, deviation=2.0, thinning=25)
        self.assertEqual((part.source, part.reduced), (list(range(12)), list(range(12))))

    def test_parts_of_one_form_are_alike_whatever_their_place_and_size(self):
        """What a search found for one pin serves the next, a larger one too; a cube is another form."""
        larger, cube = _box((5, 2.5, 5), (0.4, 2, 0.4)), _box((-5, 1.0, 5), 0.5)
        lod0 = _join(self.PLATE, *self.PINS, larger, cube)
        *pins, last = [part.like for part in MeshReduction.failing_parts(lod0, self.PLATE, thinning=25)]
        self.assertEqual(len(pins), 4)
        self.assertEqual(len(set(pins)), 1)
        self.assertNotIn(last, pins)

    def test_a_thinning_is_a_percent_above_0_and_100_at_most(self):
        self.assertEqual(MeshReduction.check_part_thinning("25"), 25.0)
        self.assertIsNone(MeshReduction.check_part_thinning(None))
        for wrong in (0, -1, 101, float("nan"), "wide"):
            with self.assertRaises(ValueError, msg=wrong):
                MeshReduction.check_part_thinning(wrong)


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


class DensePartTest(unittest.TestCase):
    def test_a_dense_part_is_read_against_its_own_form_too(self):
        """However many triangles it has: part of a panel sprang half a unit, 22 percent of its
        size, past the panel behind it, which stands nearer to it than its own old place does."""

        def panel(height, sprung=0.0, cells=(100, 80)):
            x, y = np.meshgrid(np.linspace(0, 2, cells[0] + 1), np.linspace(0, 1, cells[1] + 1), indexing="ij")
            points = np.c_[x.ravel(), y.ravel(), np.where(x > 1.2, height + sprung, height).ravel()]
            corner = (np.arange(cells[0])[:, None] * (cells[1] + 1) + np.arange(cells[1])).ravel()
            across = cells[1] + 1
            return points, np.r_[np.c_[corner, corner + across, corner + across + 1], np.c_[corner, corner + across + 1, corner + 1]]

        def both(front, back):
            return np.r_[front[0], back[0]], np.r_[front[1], back[1] + len(front[0])]

        source, reduced = both(panel(0), panel(0.1)), both(panel(0, sprung=0.5), panel(0.1))
        failing = MeshReduction.failing_parts(source, reduced, deviation=20)
        self.assertEqual([len(part.source) for part in failing], [16000])


class MendsTest(unittest.TestCase):
    """``MeshReduction.mends``: what a reducer leaves flat or folded."""

    SQUARE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    #: The diagonal's own triangle (row 0), between the two that fill the square.
    ROWS = [(0, 4, 2), (0, 2, 3), (0, 1, 4), (1, 2, 4)]

    def setUp(self):
        from pythontk import ShapeCheck

        self.original = ShapeCheck(self.SQUARE, [(0, 1, 2), (0, 2, 3)])

    def test_a_triangle_with_no_width_and_one_folded_over_are_flipped_away(self):
        for middle in ((0.5, 0.5, 0), (0.45, 0.55, 0)):  # on the diagonal, and past it
            points = [*self.SQUARE, middle]
            self.assertEqual(len(self.original.compare(points, self.ROWS).issues), 1)
            flips, merges = MeshReduction.mends(self.original, points, self.ROWS, limit=1)
            self.assertEqual(([set(flip) for flip in flips], merges), ([{0, 2}], []), middle)

    def test_a_sound_mesh_and_an_edge_that_is_not_free_are_left(self):
        points = [*self.SQUARE, (0.5, 0.5, 0)]
        asked = []
        flips, merges = MeshReduction.mends(
            self.original, points, self.ROWS, free=lambda *corners: asked.append(corners)
        )
        self.assertEqual((flips, merges), ([], []))
        self.assertEqual([sorted(corners) for corners in asked], [[0, 2, 4]])
        self.assertEqual(MeshReduction.mends(self.original, self.SQUARE, [(0, 1, 2), (0, 2, 3)]), ([], []))

    def test_a_host_is_asked_only_of_triangles_it_has(self):
        """One flip sets two slivers right: the second was asked of as the flip left it, and a host raised."""
        from pythontk import ShapeCheck

        original = ShapeCheck([(-2, -1, 5), (3, -1, 4), (0, 2, 5)], [(0, 1, 2)])
        points = [(3.1, -2.3, 3.2), (2.6, -1.5, 4.1), (1.3, -0.9, 4.8), (2.1, -1.1, 4.5), (-0.9, 0.7, 5.1), (-0.2, 0.6, 5)]
        rows = [(2, 0, 1), (2, 1, 4), (4, 1, 3), (4, 3, 5)]
        asked = []
        flips, _merges = MeshReduction.mends(
            original, points, rows, free=lambda *corners: asked.append(set(corners)) or True
        )
        self.assertEqual([set(flip) for flip in flips], [{1, 4}])
        self.assertEqual([corners for corners in asked if corners not in [set(row) for row in rows]], [])

    def test_two_joined_vertices_in_one_place_are_merged(self):
        points = [*self.SQUARE, (0.5, 0.5, 0), (0.5 + 1e-7, 0.5, 0)]  # as single precision leaves them
        rows = [(0, 1, 4), (1, 5, 4), (1, 2, 5), (2, 3, 5), (3, 4, 5), (3, 0, 4)]
        flips, merges = MeshReduction.mends(self.original, points, rows, limit=1)
        self.assertEqual((flips, [set(pair) for pair in merges]), ([], [{4, 5}]))

    def test_two_triangles_back_to_back_go(self):
        """A flap: the vertex that is of these two alone is merged with one it is joined to."""
        for tip in ((0.7, 0.3, 0), (0.6, 0.4, 0.2)):
            rows = [(0, 1, 2), (0, 2, 3), (0, 2, 4), (2, 0, 4)]
            flips, merges = MeshReduction.mends(self.original, [*self.SQUARE, tip], rows, limit=1)
            self.assertEqual((flips, [pair[1] for pair in merges]), ([], [4]), tip)
            self.assertIn(merges[0][0], (0, 2), "it is not the flap's own vertex that stays")

    #: A closed bit about the vertices 4, 5 and 6 that hangs by the square's diagonal, 0 to 2.
    POCKET = [(0, 1, 2), (0, 2, 3), (2, 0, 4), (6, 0, 2), (4, 5, 2), (4, 0, 5), (5, 0, 6), (5, 6, 2)]

    def test_a_flat_pocket_that_hangs_by_one_edge_goes(self):
        """Reducers leave one at the pole of a ball: folded over the faces beside it, its edge shared by four."""
        points = [*self.SQUARE, (0.6, 0.4, 0), (0.6, 0.3, 0), (0.6, 0.35, 0)]
        flips, merges = MeshReduction.mends(self.original, points, self.POCKET, limit=1)
        self.assertEqual(flips, [])
        self.assertEqual(sorted(goes for _stays, goes in merges), [4, 5, 6])
        self.assertEqual({stays for stays, _goes in merges} - {0, 2}, set(), "its own vertices are what goes")
        self.assertEqual(len({stays for stays, _goes in merges}), 1, "all to one end, or some of it stays")

    def test_a_small_solid_that_hangs_by_one_edge_stays(self):
        """It is a detail to be seen, not a leftover."""
        points = [*self.SQUARE, (0.6, 0.4, 0.4), (0.9, 0.1, 0.2), (0.6, 0.4, -0.2)]
        self.assertTrue(self.original.leaning(points, self.POCKET, 90.0), "the case asks nothing")
        self.assertEqual(MeshReduction.mends(self.original, points, self.POCKET).merges, [])

    def test_a_thin_leaf_that_hangs_by_one_edge_stays(self):
        """It lies flat as a leftover does, its back nearer to its front, but nothing else covers its place."""
        from pythontk import ShapeCheck

        thin = [(0.51, 0.49, 1), (0.49, 0.51, 1)]
        leaf = [(0, 2, 4), (2, 0, 5), (2, 5, 4), (0, 4, 5)]
        original = ShapeCheck([*self.SQUARE, *thin], [(0, 1, 2), (0, 2, 3), *leaf])
        points, rows = [*self.SQUARE, (0.55, 0.45, 1)], [(0, 1, 2), (0, 2, 3), (0, 2, 4), (2, 0, 4)]
        self.assertTrue(original.leaning(points, rows, 90.0, play=0.0), "the case asks nothing")
        self.assertEqual(MeshReduction.mends(original, points, rows).merges, [])
        large = lambda spots: [[100 * at for at in spot] for spot in spots]  # noqa: E731
        original = ShapeCheck(large([*self.SQUARE, *thin]), [(0, 1, 2), (0, 2, 3), *leaf])
        self.assertEqual(MeshReduction.mends(original, large(points), rows).merges, [], "whatever its size")

    def test_of_two_leftovers_that_cover_one_place_one_stays(self):
        """Bug: each was weighed with the other in place, both went, and the leaf they stood for with them."""
        from pythontk import ShapeCheck

        thin = [(0.51, 0.49, 1), (0.49, 0.51, 1)]
        leaf = [(0, 2, 4), (2, 0, 5), (2, 5, 4), (0, 4, 5)]
        original = ShapeCheck([*self.SQUARE, *thin], [(0, 1, 2), (0, 2, 3), *leaf])
        points = [*self.SQUARE, (0.505, 0.495, 1), (0.495, 0.505, 1)]
        rows = [(0, 1, 2), (0, 2, 3), (0, 2, 4), (2, 0, 4), (0, 2, 5), (2, 0, 5)]
        self.assertEqual(len(MeshReduction.mends(original, points, rows).merges), 1)

    def test_most_of_a_thin_part_over_another_is_no_leftover(self):
        """Bug: a mat cut down to two closed bits that shared one edge lost the larger of them. A sheet lay a hair
        under it, so nothing seemed to be uncovered, and the limit was the whole mesh's."""
        from pythontk import ShapeCheck

        sheet, under = [(-0.5, -0.5, 0), (4.5, -0.5, 0), (4.5, 2.5, 0), (-0.5, 2.5, 0)], [(0, 1, 2), (0, 2, 3)]
        mat = [(x, y, z) for z in (0.02, 0.12) for y in (0, 2) for x in (0, 4)]
        sides = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        box = [(4 + a, 4 + b, 4 + c) for q in sides for a, b, c in (q[:3], (q[0], *q[2:]))]
        original = ShapeCheck([*sheet, *mat], [*under, *box])
        points = [*sheet, (1, 0, 0.12), (1, 2, 0.12), (0, 1, 0.02), (0, 1, 0.12), *((4, y, 0.1) for y in (0, 2, 0, 2))]
        end = [(4, 5, 7), (5, 4, 6), (4, 7, 6), (5, 6, 7)]
        rest = [(4, 10, 5), (10, 11, 5), (5, 9, 4), (9, 8, 4), (4, 8, 10), (8, 9, 11), (8, 11, 10), (9, 5, 11)]
        self.assertLess(original.stray(points, [*under, *end], limit=3), 3, "the case asks nothing")
        merges = MeshReduction.mends(original, points, [*under, *end, *rest], limit=3).merges
        self.assertLess(len({goes for _stays, goes in merges} & {8, 9, 10, 11}), 3, merges)

    def test_a_flap_on_a_corner_already_cut_goes(self):
        """Bug: it lies flat on the cut, and was kept for the corner, which it covers no more than the cut does."""
        from pythontk import ShapeCheck

        corner = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1)]
        original = ShapeCheck(corner, [(0, 2, 1), (0, 3, 2), (0, 1, 5), (0, 5, 4)])
        points = [(0, 0.1, 0), (1, 0.1, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 0, 0.1), (1, 0, 0.1), (0.5, 0.045, 0.055)]
        rows = [(0, 2, 1), (0, 3, 2), (6, 7, 5), (6, 5, 4), (0, 1, 7), (0, 7, 6), (0, 7, 8), (7, 0, 8)]
        self.assertEqual([goes for _stays, goes in MeshReduction.mends(original, points, rows).merges], [8])

    def test_a_triangle_folded_over_on_a_thin_wall_is_flipped_away(self):
        """The wall's other side is close by and faces its way, so it read as lying along that."""
        from pythontk import ShapeCheck

        wall = [*self.SQUARE, *((x, y, -0.02) for x, y, _z in self.SQUARE)]
        back = [(4, 6, 5), (4, 7, 6)]
        original = ShapeCheck(wall, [(0, 1, 2), (0, 2, 3), *back])
        points = [*wall, (0.45, 0.55, 0)]
        rows = [*(tuple(8 if corner == 4 else corner for corner in row) for row in self.ROWS), *back]
        flips, merges = MeshReduction.mends(original, points, rows, limit=1)
        self.assertEqual(([set(flip) for flip in flips], merges), ([{0, 2}], []))

    def test_a_card_with_two_sides_keeps_both(self):
        from pythontk import ShapeCheck

        card = [(0, 1, 2), (0, 2, 3), (2, 1, 0), (3, 2, 0)]
        self.assertEqual(MeshReduction.mends(ShapeCheck(self.SQUARE, card), self.SQUARE, card), ([], []))

    def test_a_sliver_on_edge_along_a_border_is_flipped_flat(self):
        """Three points in a row of a sheet's curved border, joined: it stands square to the sheet."""
        from pythontk import ShapeCheck

        points = [(0, 0, 0), (1, 0.1, 0), (2, 0, 0), (0, 0, 1), (1, 0.1, 1), (2, 0, 1)]
        sheet = [(0, 3, 1), (1, 3, 4), (1, 4, 2), (2, 4, 5)]
        reduced = [(0, 2, 1), (0, 4, 2), (0, 3, 4), (2, 4, 5)]
        original = ShapeCheck(points, sheet)
        self.assertEqual(original.leaning(points, reduced), [0])
        flips, merges = MeshReduction.mends(original, points, reduced)
        self.assertEqual(([set(flip) for flip in flips], merges), ([{0, 2}], []))
        # The same triangle in a mesh made with it is a wall of its own, however thin.
        walled = ShapeCheck(points, reduced)
        self.assertEqual(walled.leaning(points, reduced), [])
        self.assertEqual(MeshReduction.mends(walled, points, reduced), ([], []))


if __name__ == "__main__":
    unittest.main()

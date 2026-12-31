# !/usr/bin/python
# coding=utf-8
"""``PartReduction``: a combined mesh made lighter part by part, all of them held alike."""

import math
import itertools
import unittest
from unittest import mock

import numpy as np

from pythontk import MeshReduction, PartReduction, ShapeCheck


def ball(cuts):
    """An icosahedron cut finer *cuts* times: no loops to read, so a host's to reduce."""
    g = (1 + math.sqrt(5)) / 2
    points = [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g)]
    points += [(0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]
    rows = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8)]
    rows += [(3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    points = [np.array(p) / np.linalg.norm(p) for p in points]
    for _ in range(cuts):
        middle, finer = {}, []

        def between(a, b):
            key = min(a, b), max(a, b)
            if key not in middle:
                p = points[a] + points[b]
                points.append(p / np.linalg.norm(p))
                middle[key] = len(points) - 1
            return middle[key]

        for a, b, c in rows:
            ab, bc, ca = between(a, b), between(b, c), between(c, a)
            finer += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        rows = finer
    return np.array(points), np.array(rows)


def pipe(length, radius, sides, loops):
    turn = np.arange(sides) * 2 * math.pi / sides
    points = np.array([(z, radius * math.cos(t), radius * math.sin(t)) for z in np.linspace(0, length, loops) for t in turn])
    rows = []
    for i in range(loops - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            rows += [(a, b, b + sides), (a, b + sides, a + sides)]
    return points, np.array(rows)


def joined(*parts):
    points, rows, first = [], [], 0
    for p, r in parts:
        points.append(p)
        rows.append(np.asarray(r) + first)
        first += len(p)
    return np.concatenate(points), np.concatenate(rows)


class PartReductionTest(unittest.TestCase):
    """A long pipe, 12 hangers and 6 balls: 3 kinds of part, of 5,520 triangles."""

    def setUp(self):
        balls = [(ball(2)[0] * 2.0 + (10 + 14 * k, 0, -8), ball(2)[1]) for k in range(6)]
        hangers = [(pipe(20, 0.2, 10, 3)[0][:, [2, 1, 0]] + (8 * k, 0, 3), pipe(20, 0.2, 10, 3)[1]) for k in range(12)]
        self.mesh = joined(pipe(100, 3, 48, 20), *hangers, *balls)
        self.asked = []

    def trial(self, triangles, way, ask):
        """A reducer of balls: the finest of three that has no more than *ask*."""
        self.asked.append((len(triangles), way, ask))
        points, rows = self.mesh
        corners = points[rows[triangles]].reshape(-1, 3)
        middle, radius = (corners.min(0) + corners.max(0)) / 2, np.ptp(corners, axis=0).max() / 2
        if way == "never":
            return None
        cuts = next((c for c in (1, 0) if 20 * 4**c <= ask), None)
        if cuts is None:
            return None
        made, faces = ball(cuts)
        return made * radius + middle, faces

    def reduction(self, **options):
        return PartReduction(*self.mesh, self.trial, ("never", "ball"), **options)

    def test_every_part_is_counted_and_a_mesh_in_loose_faces_has_none(self):
        self.assertEqual(self.reduction().parts, 19)
        points = np.random.default_rng(1).random((30, 3))
        self.assertEqual(PartReduction(points, np.arange(30).reshape(-1, 3), self.trial, ("ball",)).parts, 0)

    def test_a_level_keeps_to_its_count_and_no_part_is_past_its_limits(self):
        reduction = self.reduction()
        shares = []
        for count in (4000, 2000, 1000, 600):
            level = reduction.level(count, deviation=2, part_deviation=8, thinning=25)
            self.assertLessEqual(level.triangles, count)
            self.assertLessEqual(level.share, 1.0)
            shares.append(level.triangles)
        self.assertEqual(shares, sorted(shares, reverse=True))

    def test_what_is_left_over_goes_where_it_shows(self):
        """The pipe is most of the picture: its loops along a straight run go, and it is round again long
        before the thin hangers beside it are."""
        reduction = self.reduction()
        level = reduction.level(None, deviation=2, part_deviation=8, thinning=25)
        level = reduction.level(level.triangles + 100, deviation=2, part_deviation=8, thinning=25)
        gone = {tuple(sorted(e)) for e in level.edges}
        first = {(k, (k + 1) % 48) for k in range(48)}
        self.assertTrue({(48 * i + k, 48 * i + (k + 1) % 48) for i in range(1, 19) for k in range(48)} <= {
            e for a, b in gone for e in ((a, b), (b, a))}, "every loop of a straight pipe goes")
        self.assertFalse(first & gone, "an end's loop stays: its vertices go with the sides on them")
        sides = 48 - sum(1 for a, b in gone if b == a + 48 and a < 48)
        self.assertGreaterEqual(sides, 12)
        kept = [20 - len({v for e in gone for v in e if first <= v < first + 10}) for first in range(912, 912 + 30 * 12, 30)]
        self.assertEqual(len(set(kept)), 1, "the hangers are alike")
        self.assertLess(max(kept), 18)

    def test_what_holds_no_lighter_makes_the_level_heavier_than_asked(self):
        level = self.reduction().level(50, deviation=2, part_deviation=8, thinning=25)
        self.assertGreater(level.triangles, 50)
        self.assertLessEqual(level.share, 1.0)
        lightest = self.reduction().level(None, deviation=2, part_deviation=8, thinning=25)
        self.assertEqual(level.triangles, lightest.triangles)

    def test_a_level_at_its_limits_is_polished_where_it_shows(self):
        counts = []
        for tolerance in (0.0, 0.1, 0.3):
            with mock.patch.object(MeshReduction, "TARGET_TOLERANCE", tolerance):
                counts.append(self.reduction().level(None, deviation=8, part_deviation=24, thinning=75).triangles)
        self.assertLessEqual(counts[1], 1.1 * counts[0])
        self.assertGreater(counts[2], counts[0])
        self.assertLessEqual(counts[2], 1.3 * counts[0])

    def test_looser_limits_make_a_lighter_level(self):
        reduction = self.reduction()
        counts = [
            reduction.level(None, deviation=d, part_deviation=p, thinning=t).triangles
            for d, p, t in ((0.5, 2, 6), (2, 8, 25), (8, 24, 75))
        ]
        self.assertEqual(counts, sorted(counts, reverse=True))
        self.assertGreater(counts[0], 2 * counts[2])

    def test_copies_of_a_part_are_tried_once_and_each_is_named(self):
        level = self.reduction().level(700, deviation=2, part_deviation=8, thinning=25)
        self.assertEqual(len(self.asked), len(set(self.asked)), "each count once for one form")
        self.assertEqual(len(level.lone), 6)
        self.assertEqual({way for _t, way, _a in level.lone}, {"ball"}, "the way that could be taken")
        self.assertEqual(len({min(t) for t, _w, _a in level.lone}), 6)

    def test_a_seam_stays_on_every_level(self):
        seam = [(48 * i + 7, 48 * i + 55) for i in range(19)]
        level = self.reduction(held=seam).level(500, deviation=8, part_deviation=24, thinning=75)
        self.assertFalse({tuple(sorted(e)) for e in level.edges} & set(seam))

    def test_a_turned_copy_is_one_form_and_a_stretched_one_is_not(self):
        points, rows = ball(2)
        turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        self.mesh = joined((points, rows), (points @ turn.T + 9, rows), (points * (1, 1, 1.4) + 20, rows))
        level = self.reduction().level(300, deviation=2, part_deviation=20, thinning=50)
        self.assertEqual(len({n for n, _w, _a in self.asked}), 1)
        self.assertLessEqual({min(t) for t, _w, _a in level.lone}, {0, 320, 640})
        reduction = PartReduction(*self.mesh, self.trial, ("ball",))
        self.assertEqual(sorted(len(form.copies) for form in reduction._forms), [1, 2])

    def test_a_host_makes_no_wedge_of_a_closed_part(self):
        """A box is the least a closed part comes to: with 4 triangles a bar is wide one way at one
        end, and the other way at the other."""
        for form in self.reduction()._forms:
            if not form.tube:
                self.assertEqual(form.ladder[0], PartReduction.BOX)
        points, rows = ball(1)
        (form,) = PartReduction(points, rows[3:], self.trial, ("ball",))._forms
        self.assertEqual(form.ladder[0], MeshReduction.MIN_TARGET, "an open one is no box")

    def test_a_level_past_its_count_is_not_thrown_to_its_lightest(self):
        """What parts that would sink took is taken off the rest, and no more than that."""
        sleeves = [pipe(2, 3.1, 48, 4) for _ in range(6)]
        for k, (points, _rows) in enumerate(sleeves):
            points += (5 + 15 * k, 0, 0)
        self.mesh = joined(pipe(100, 3, 48, 20), *sleeves, *[(ball(2)[0] + (0, 0, 20 + 5 * k), ball(2)[1]) for k in range(9)])
        reduction = self.reduction()
        least = reduction.level(None, deviation=4, part_deviation=16, thinning=50).triangles
        for count in (least + 200, least + 600, 2 * least):
            level = reduction.level(count, deviation=4, part_deviation=16, thinning=50)
            self.assertLessEqual(level.triangles, count)
            self.assertGreater(level.triangles, least)

    def test_a_sleeve_shows_on_its_pipe_at_every_level(self):
        """Both have few sides, and the sleeve stands clear of the pipe as the level has it."""
        points, rows = pipe(1, 3.05, 48, 4)
        self.mesh = joined(pipe(100, 3, 48, 20), (points + (40, 0, 0), rows))
        reduction = self.reduction()
        for thinning in (10, 25, 50, 75):
            level = reduction.level(None, deviation=8, part_deviation=24, thinning=thinning)
            self.assertLess(level.triangles, 0.5 * len(self.mesh[1]))
            place = reduction._places[1]
            self.assertEqual(place.beside, (0,))
            self.assertLessEqual(self.sunk(reduction, level), MeshReduction.PART_SUNK, thinning)

    def test_what_is_too_coarse_for_a_part_on_it_gives_way(self):
        """Seen on a cart, 12-25: its far level, held to looser limits, came to twice the triangles of the one above. The
        frame, reduced, stood out past its grips; each grip was taken whole, and sank all the same."""
        points, rows = ball(3)
        box = np.array([(x, y, z) for x in (-5, 5) for y in (-5, 5) for z in (-5, 5)], dtype=float)
        faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
        band, around = pipe(1, 5.1, 24, 30)
        self.mesh = joined((points * 5.0, rows), (band - (0.5, 0, 0), around))

        def trial(_triangles, _way, ask):  # its lightest is a box round it, over the band
            for cuts in (2, 1):
                if len(ball(cuts)[1]) <= ask:
                    return ball(cuts)[0] * 5.0, ball(cuts)[1]
            return box, np.array(faces)

        reduction = PartReduction(*self.mesh, trial, ("any",))
        came = []
        for deviation in (4, 40):
            level = reduction.level(None, deviation=deviation, part_deviation=deviation, thinning=75)
            came.append(level.triangles)
        self.assertLessEqual(came[1], came[0], "looser limits, never heavier")
        self.assertLess(came[1], 200)
        for k in range(2):
            self.assertTrue(reduction._shows(k, reduction._showing([0, 0], [(40.0, 75.0)] * 2)))

    def test_a_speck_costs_what_it_stands_on_no_more_than_it_has_itself(self):
        """Seen 12-25: a stamp of 33 triangles, a hundredth of a unit tall, asked 887 of its casting to stand clear."""
        lone = self._stamped(None).level(None, deviation=8, part_deviation=24, thinning=75)
        level = self._stamped(0.004).level(None, deviation=8, part_deviation=24, thinning=75)
        stamp = 2 * 6 * 1
        self.assertLessEqual(level.triangles - lone.triangles, 2 * stamp)

    def test_a_plain_sheet_that_covers_what_it_lies_on_is_worth_more_than_its_triangles(self):
        """Seen on a cart, 12-26: a tray's floor, made lighter, came through the liner on it. To keep it down took 400
        triangles, and the liner, all of the tray that is seen, has 76."""

        def floor(cuts, up=0.0):
            along = np.linspace(0, 10, cuts + 1)
            points = np.array([(x, y, up) for y in along for x in along])
            first = np.array([(j * (cuts + 1) + i) for j in range(cuts) for i in range(cuts)])
            rows = [np.stack([first, first + 1, first + cuts + 2], 1), np.stack([first, first + cuts + 2, first + cuts + 1], 1)]
            return points, np.concatenate(rows)

        box = np.array([(x, y, z) for x in (2, 8) for y in (2, 8) for z in (-0.02, 0.05)], dtype=float)
        faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]

        def trial(triangles, _way, ask):
            cuts = max(1, int((ask / 2) ** 0.5))
            return floor(cuts, 0.0 if cuts >= 8 else 0.1) if len(triangles) == 800 else None

        reduction = PartReduction(*joined(floor(20), (box, np.array(faces))), trial, ("any",))
        limits = {"deviation": 4, "part_deviation": 16, "thinning": 50}
        level = reduction.level(None, **limits)
        self.assertGreaterEqual(level.triangles, 128 + 12)
        self.assertLess(level.triangles, 300)

    def _stamped(self, tall):
        """A ball, and a small ring standing *tall* over the middle of one of its faces."""
        points, rows = ball(3)
        points = points * 5.0
        parts = [(points, rows)]
        if tall is not None:
            corners = points[rows[0]]
            out = np.cross(corners[1] - corners[0], corners[2] - corners[0])
            out /= np.linalg.norm(out) * np.sign(out @ corners[0])
            side = (corners[1] - corners[0]) / np.linalg.norm(corners[1] - corners[0])
            ring, around = pipe(tall, 0.1, 6, 2)
            parts.append((corners.mean(0) + ring @ np.stack([out, side, np.cross(out, side)]), around))

        def trial(triangles, _way, ask):
            if len(triangles) < len(rows):
                return None
            cuts = next((c for c in (2, 1, 0) if len(ball(c)[1]) <= ask), None)
            return None if cuts is None else (ball(cuts)[0] * 5.3, ball(cuts)[1])  # it stands out a little

        return PartReduction(*joined(*parts), trial, ("any",))

    def sunk(self, reduction, level):
        """How much of the sleeve, part 1, the pipe hides, both as *level* has them."""
        sleeve, on = [], []
        for part, found in ((1, sleeve), (0, on)):
            k, i = reduction._at[part]
            form = reduction._forms[k]
            gone = {tuple(sorted(e)) for e in level.edges}
            for number in range(len(form.ladder) + 1):
                step = reduction._chosen(k, number)
                own = set() if step is None else {tuple(sorted(e)) for e in form.copies[i].vertices[step.edges].tolist()}
                of_part = {e for e in gone if set(e) <= set(form.copies[i].vertices.tolist())}
                if own == of_part:
                    found.append(reduction._corners(k, form.copies[i], number))
                    break
        return reduction._places[1].lost(sleeve[0], on[0])

    def test_a_large_part_is_held_to_the_levels_own_deviation_and_a_small_one_to_a_parts(self):
        self.assertEqual(MeshReduction.part_limits(40, 2, 8, 25), (2.0, 25))
        self.assertEqual(MeshReduction.part_limits(5, 2, 8, 25), (8.0, 25))
        self.assertEqual(MeshReduction.part_limits(5, 2, None, 50), (16.0, 50))

    def test_no_part_strays_further_than_the_whole_mesh_may(self):
        self.assertEqual(MeshReduction.part_limits(8, 0.5, 24, 75), (6.25, 75), "half a percent of the mesh, of this part")
        self.assertEqual(MeshReduction.part_limits(8, None, 24, 75), (24.0, 75), "held to none")
        stub = pipe(1.0, 1.0, 16, 2)
        side = 10.1 * np.linalg.norm(np.ptp(stub[0], axis=0)) / math.sqrt(2)
        ground = np.array([(x, y, -3.0) for x in (0, side / 2, side) for y in (0, side / 2, side)])
        rows = [t for i in (0, 1, 3, 4) for t in ((i, i + 1, i + 4), (i, i + 4, i + 3))]
        self.mesh = joined(stub, (ground, np.array(rows)))
        for deviation in (0.5, 1, 2):
            reduction = self.reduction()
            reduction.level(8, deviation=deviation, thinning=75)
            step = reduction._chosen(0, reduction._lightest(reduction._forms[0], MeshReduction.part_limits(
                reduction._forms[0].share, deviation, None, 75)))
            level = np.concatenate([step.rows, np.array(rows) + len(stub[0])])
            self.assertLess(len(step.rows), 32)
            self.assertLessEqual(ShapeCheck(*self.mesh).stray(self.mesh[0], level), deviation)


def cap(length, radius, sides, fan=True):
    """What closes a pipe at *length* (0: its near end), on vertices of its own: a fan about its middle, or one
    face cut out of one corner (``False``) or to and fro (``None``)."""
    points, _rows = pipe(1, radius, sides, 2)
    points = points[:sides] + (length, 0, 0)
    rows = [((1 - k) % sides, -k % sides, 1) for k in range(1, sides - 1)]
    if fan is None:
        strip = [k // 2 if k % 2 else -(k // 2) % sides for k in range(1, sides + 1)]
        rows = [strip[k : k + 3][:: -1 if k % 2 else 1] for k in range(sides - 2)]
    if fan:
        points, rows = np.append(points, [[length, 0, 0]], axis=0), [(k, sides, (k + 1) % sides) for k in range(sides)]
    return points, np.array(rows)[:, :: 1 if length else -1]


class SplitPartsTest(unittest.TestCase):
    """A mesh parted along its hard edges, as an import brings it: what stands together loses the same sides."""

    def level(self, *parts, count=None, thinning=50, **options):
        self.mesh = joined(*parts)
        self.asked = []
        self.reduction = PartReduction(*self.mesh, lambda rows, _way, ask: self.asked.append(len(rows)), ("none",), **options)
        level = self.reduction.level(count, thinning=thinning)
        self.gone = set(level.vertices)
        return level

    def rims(self, *spans):
        """The places left of each run of vertices ``(first, count)``."""
        points = self.mesh[0]
        return [{tuple(np.round(points[v], 6)) for v in range(a, a + n) if v not in self.gone} for a, n in spans]

    def test_a_pipe_and_its_caps_lose_the_same_sides_and_no_hole_opens(self):
        # A cap's triangles pair up as a strip's do, by the way it is cut and how many sides it has.
        for fan, cut, loops, sides in itertools.product((True, False, None), (False, True), (4, 2), (16, 10)):
            with self.subTest(fan=fan, cut=cut, loops=loops, sides=sides):
                wall, ends = pipe(8, 1, sides, loops), [cap(0, 1, sides, fan), cap(8, 1, sides, fan)]
                if cut:  # split from end to end too, along its UV seam
                    points, rows = wall
                    last = (rows % sides == sides - 1).any(axis=1)[:, None] & (rows % sides == 0)
                    wall = np.append(points, points[::sides], axis=0), np.where(last, sides * loops + rows // sides, rows)
                level = self.level(*((np.float32(points), rows) for points, rows in (wall, *ends)))  # as a host holds them
                self.assertLess(level.triangles, 60, "a rod gets light, however its import parted it")
                each = sides + 1 if fan else sides
                own = len(wall[0])
                near, far, low, high = self.rims(*((at, sides) for at in (0, sides * loops - sides, own, own + each)))
                self.assertLess(len(near), 0.75 * sides)
                self.assertEqual((near, far), (low, high))
                self.assertEqual(self.asked, [])
                rows = self.mesh[1]
                named = {tuple(sorted(e)) for e in level.edges}
                there = {tuple(sorted(map(int, e))) for row in rows for e in zip(row, np.roll(row, -1))}
                self.assertTrue(named <= there, "edges of the mesh as given")

    def test_a_host_part_is_held_by_what_is_drawn_on_it_too(self):
        """Bug: a tool mat was cut to 14 triangles that held its shape and wore its picture as a smear, by the one of
        the host's reducers that loses the picture, when the other held both at a few more."""
        cells = np.arange(21) / 2.0
        points = np.array([(x, y, 0.0) for y in cells for x in cells])
        corner = np.array([(j * 21 + i) for j in range(20) for i in range(20)])
        rows = np.concatenate([np.stack([corner, corner + 1, corner + 22], 1), np.stack([corner, corner + 22, corner + 21], 1)])
        mesh = joined((points, rows), ball(2))
        drawn = mesh[0][mesh[1]][:, :, :2] / 20 + 0.1
        asked = []

        def trial(triangles, way, ask):
            asked.append(way)
            if len(triangles) != len(rows):
                return None
            cuts = max(1, int((ask / 2) ** 0.5))
            along = np.linspace(0, 10, cuts + 1)
            made = np.array([(x, y, 0.0) for y in along for x in along])
            first = np.array([(j * (cuts + 1) + i) for j in range(cuts) for i in range(cuts)])
            faces = np.concatenate([np.stack([first, first + 1, first + cuts + 2], 1), np.stack([first, first + cuts + 2, first + cuts + 1], 1)])
            wears = made[faces][:, :, :2] / 20 + 0.1
            if way == "smears":
                wears = wears + (0.08, 0)
            elif cuts < 4:  # and the other holds the picture from 32 triangles on
                wears = wears + (0.05, 0)
            return made, faces, [wears]

        for ways, least in ((("smears", "holds"), 32), (("smears",), len(rows))):
            reduction = PartReduction(*mesh, trial, ways, uvs=[drawn])
            level = reduction.level(None, deviation=2, part_deviation=8, thinning=25)
            kept = [each for each in level.lone if len(each[0]) == len(rows)]
            self.assertEqual({way for _rows, way, _ask in kept} - {"holds"}, set())
            self.assertGreaterEqual(level.triangles - len(ball(2)[1]), least, ways)
            self.assertLessEqual(level.share, 1.0)
        bare = PartReduction(*mesh, lambda *a: (trial(*a) or (None,))[:2] if trial(*a) else None, ("smears",), uvs=[drawn])
        self.assertLess(bare.level(None, deviation=2, part_deviation=8, thinning=25).triangles, 340, "a trial that shows none is not asked")

    def test_copies_a_host_reduces_wear_their_pictures_alike(self):
        """Bug: a copy that wears its picture otherwise was held to the first one's. One whose island was only
        laid elsewhere on the sheet, turned or larger, slips as the first does, and is tried once with it."""
        points, rows = ball(2)
        flat = points[rows][:, :, :2]
        turned = flat[:, :, ::-1] * (0.05, -0.05) + (0.7, 0.4)
        squeezed = np.sign(flat) * np.abs(flat) ** 2 * 0.1
        none = np.full_like(flat, np.nan)
        for other, forms in ((turned, 1), (squeezed, 2), (none, 2)):
            uvs = np.concatenate([flat * 0.1 + 0.2, other])
            self.level((points, rows), (points + 9, rows), uvs=[uvs])
            self.assertEqual(len(self.reduction._forms), forms)

    def test_a_part_that_is_a_pipe_and_more_goes_on_to_the_host(self):
        """A dial and its body: the pipe thinned, the body was left as dense as it came."""
        points, rows = pipe(8, 1, 24, 12)
        body = ball(2)
        shift = points[0] - body[0][0]
        body = body[0] + shift, np.where(body[1] == 0, 0, body[1] + len(points) - 1)  # one vertex both have
        level = self.level((np.concatenate([points, body[0][1:]]), np.concatenate([rows, body[1]])))
        self.assertEqual(self.reduction.parts, 1)
        self.assertEqual(set(self.asked), {len(self.mesh[1])}, "the whole part, for fewer than its pipe comes to")
        self.assertTrue(level.edges, "which it keeps where the host has no answer")
        self.level(pipe(8, 1, 24, 12))
        self.assertEqual(self.asked, [], "a pipe alone is asked of no one")

    def test_a_pipe_that_meets_what_is_no_pipe_keeps_the_end_there(self):
        """A hood split off it: it is another part, and the pipe's end still meets it."""
        sides, points = 16, pipe(8, 1, 16, 4)[0]
        hood = np.concatenate([points[:16], ball(1)[0] * 0.5 - (3, 0, 0)])
        rows = [(k, (k + 1) % 16, 16 + k % 12) for k in range(16)] + (ball(1)[1] + 16).tolist()
        level = self.level((points, pipe(8, 1, 16, 4)[1]), (hood, np.array(rows)))
        self.assertEqual(self.gone & set(range(sides)), set())
        self.assertLess(level.triangles, 96 - 60 + len(rows), "its loops go all the same")

    def test_an_end_that_meets_nothing_is_thinned_with_its_pipe(self):
        """156 open pipes hold three quarters of a ceiling's triangles: held at their ends they would lose no side."""
        self.assertLessEqual(self.level(pipe(8, 1, 16, 4)).triangles, 12)

    def test_two_pipes_side_by_side_that_touch_are_two_parts(self):
        points, rows = pipe(8, 1, 16, 4)
        self.level((points, rows), (points + (0, 2, 0), rows))
        self.assertEqual(self.reduction.parts, 2)
        self.assertLess(len(self.reduction._forms[0].ladder[0].triangles), 20)

    def test_copies_whose_pictures_run_differently_are_two_forms(self):
        points, rows = pipe(30, 1, 16, 7)
        mesh = joined((points, rows), (points + 9, rows), (points + 18, rows))
        even = mesh[0][mesh[1]][:, :, [0]] * (0.01, 0.0) + 0.3
        even[: len(rows)] *= 0.5  # as large elsewhere on the sheet
        kinked = even.copy()
        x = points[rows][:, :, 0]
        kinked[-len(rows) :, :, 0] = np.interp(x, [0, 5, 30], [0, 0.5, 1])
        for uvs, forms in ((even, 1), (kinked, 2)):
            self.level((points, rows), (points + 9, rows), (points + 18, rows), uvs=[uvs])
            self.assertEqual(len(self.reduction._forms), forms)
        loop = {v for v in range(2 * 112 + 16, 2 * 112 + 32)}
        self.assertFalse(loop <= self.gone, "the loop where the picture changes its run stays")
        self.assertTrue({v - 112 for v in loop} <= self.gone)

    def test_parts_of_many_forms_are_read_without_weighing_each_against_every_other(self):
        draw, count = np.random.default_rng(1), []
        kept = PartReduction._is_copy
        with mock.patch.object(PartReduction, "_is_copy", autospec=True, side_effect=lambda *a: count.append(1) or kept(*a)):
            for many in (60, 120):
                parts = [pipe(1 + 3 * draw.random(), 0.2 + 0.3 * draw.random(), 6, 2) for _ in range(many)]
                self.level(*[(points + (0, 3 * k, 0), rows) for k, (points, rows) in enumerate(parts)])
                self.assertGreater(len(self.reduction._forms), 0.9 * many)
        self.assertLess(len(count), 180)


if __name__ == "__main__":
    unittest.main()

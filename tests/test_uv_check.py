# !/usr/bin/python
# coding=utf-8
"""Tests for ``UvCheck``: whether a UV layout is sound, and whether it survived an edit. Every layout
here is built, so what the check should say of it is known; its measures are held to others made
another way (every pair asked, a polygon cut one at a time)."""

import os
import sys
import time
import unittest
from unittest import mock

import numpy as np

import pythontk as ptk
from pythontk.geo_utils.uv._overlap import FlatTriangles
from pythontk.geo_utils.uv._placed import PlacedUvs
from pythontk.geo_utils.uv.check import UvCheck, UvLimits

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures"))
import uv_layouts  # noqa: E402
from uv_layouts import LEFT, RIGHT, TEXEL, joined, sheet  # noqa: E402

#: No overlap at all, the rest unread.
ALONE = UvLimits(unmapped=None, collapsed=None, overlap=0)


def read(points, faces, uvs, points_too=True):
    """A mesh of quads as a check."""
    uvs, points, of_face = uv_layouts.triangles(uv_layouts.Layout("", "", points, faces, uvs))
    return UvCheck(uvs, points if points_too else None, of_face)


def codes(answer):
    return [issue.code for issue in answer.issues]


def cut(one, other):
    """The area two triangles share and how long it is: one cut to the other, a corner at a time."""
    shape = [np.array(corner) for corner in one]
    (ax, ay), (bx, by) = other[1] - other[0], other[2] - other[0]
    other = other if ax * by - ay * bx > 0 else other[::-1]
    for k in range(3):
        start, along, new = other[k], other[(k + 1) % 3] - other[k], []
        side = [along[0] * (q[1] - start[1]) - along[1] * (q[0] - start[0]) for q in shape]
        for n, q in enumerate(shape):
            after = (n + 1) % len(shape)
            if side[n] >= 0:
                new.append(q)
            if (side[n] >= 0) != (side[after] >= 0):
                new.append(q + side[n] / (side[n] - side[after]) * (shape[after] - q))
        shape = new
        if not shape:
            return 0.0, 0.0
    x, y = (np.array(shape) - shape[0]).T
    area = abs(float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum())) / 2
    return area, float(np.linalg.norm(np.ptp(np.array(shape), axis=0)))


class TestALightmapsLayout(unittest.TestCase):
    """The one rule a layout light is baked through is held to."""

    def test_every_known_layout_is_told_for_what_it_is(self):
        seen = set()
        for layout in uv_layouts.cases():
            with self.subTest(layout.name):
                report = UvCheck(*uv_layouts.triangles(layout)).report(UvLimits.lightmap(1024))
                self.assertEqual(codes(report), [layout.fault] if layout.fault else [])
                self.assertEqual(report.ok, not layout.fault)
            seen.add(layout.fault)
        self.assertEqual(seen, {"", "uvs.overlap", "uvs.collapsed", "uvs.outside", "uvs.unmapped"})

    def test_the_limit_is_a_texel_of_the_map_that_is_baked(self):
        """Half a texel of 1024 is two of 4096."""
        check = read(*joined(sheet(8, LEFT), sheet(8, (0.45 - 0.5 * TEXEL, 0.05, 0.9, 0.95))))
        self.assertTrue(check.report(UvLimits.lightmap(1024)).ok)
        self.assertEqual(codes(check.report(UvLimits.lightmap(4096))), ["uvs.overlap"])


class TestReport(unittest.TestCase):
    def test_the_faces_at_fault_and_the_place_are_named(self):
        small = sheet(2, (0.2, 0.2, 0.2 + 20 * TEXEL, 0.2 + 20 * TEXEL))
        wide = (0.55, 0.05, 1.01, 0.95)
        report = read(*joined(sheet(8, LEFT), sheet(8, wide), small)).report(UvLimits.lightmap(1024))
        self.assertEqual(codes(report), ["uvs.outside", "uvs.overlap"])
        self.assertEqual(report.outside, list(range(71, 128, 8)))
        self.assertAlmostEqual(report.reach, 0.01, places=6)
        self.assertEqual(report.overlap.faces, [11, 128, 129, 130, 131])
        u, v = report.overlap.at
        self.assertTrue(0.2 < u < 0.22 and 0.2 < v < 0.22, report.overlap.at)
        self.assertEqual(report.issues[1].location, f"UV ({u:.4g}, {v:.4g})")

    def test_each_limit_may_be_left_out(self):
        points, faces, uvs = joined(sheet(2, (0.5, 0.5, 1.5, 1.5)), sheet(2, (0.5, 0.5, 1.5, 1.5)), sheet(1, (3, 3, 3, 3)))
        uvs[0] = np.nan
        check = read(points, faces, uvs)
        every = UvLimits(outside=0, overlap=0)
        self.assertEqual(codes(check.report(every)), ["uvs.unmapped", "uvs.collapsed", "uvs.outside", "uvs.overlap"])
        for name in UvLimits._fields:
            with self.subTest(name):
                report = check.report(every._replace(**{name: None}))
                self.assertIsNone(getattr(report, name))
                self.assertEqual(len(report.issues), 3)
                self.assertNotIn(f"uvs.{name}", codes(report))

    def test_a_limit_is_the_most_that_passes(self):
        points, faces, uvs = joined(sheet(4, LEFT))
        uvs[:2] = np.nan
        check = read(points, faces, uvs)
        self.assertTrue(check.report(UvLimits(unmapped=2)).ok)
        self.assertEqual(codes(check.report(UvLimits(unmapped=1))), ["uvs.unmapped"])
        out = read(*joined(sheet(1, (0, 0, 1.25, 1))))
        self.assertTrue(out.report(UvLimits(outside=0.25)).ok)
        self.assertEqual(codes(out.report(UvLimits(outside=0.2499))), ["uvs.outside"])

    def test_a_layout_with_no_uvs_says_that_alone(self):
        points, faces, uvs = joined(sheet(2, LEFT))
        report = read(points, faces, uvs * np.nan).report(UvLimits.lightmap())
        self.assertEqual((codes(report), report.faces, report.mapped), (["uvs.missing"], 4, 0))
        self.assertEqual(codes(UvCheck([]).report(UvLimits.lightmap())), ["uvs.missing"])

    def test_what_a_face_is_due_goes_by_its_surface(self):
        """A face a thousandth as wide as the rest, on the surface as on the map, has not collapsed."""
        flat, faces, uvs = sheet(1, LEFT)
        small = flat * 1e-3, faces, uvs * 1e-3 + 0.6
        self.assertTrue(read(*joined((flat, faces, uvs), small)).report().ok)
        crushed = flat, faces, uvs * 1e-3 + 0.6
        self.assertEqual(read(*joined((flat, faces, uvs), crushed)).report().collapsed, [1])

    def test_a_face_with_no_area_on_the_surface_is_due_none(self):
        """Three corners in a line, as a 32-bit float holds them: their area is its noise, not 0."""
        rng = np.random.default_rng(0)
        uvs, points, of_face = uv_layouts.triangles(uv_layouts.Layout("", "", *joined(sheet(1, LEFT))))
        uvs = np.r_[uvs, np.full((1, 3, 2), 0.7)]
        for size in (1, 100):
            for _ in range(200):
                start, along = rng.uniform(-5, 5, 3), rng.uniform(-1, 1, 3)
                line = ((start + along * np.array([[0], [0.3], [1]])) * size).astype(np.float32)
                report = UvCheck(uvs, np.r_[points * size, line[None]], np.r_[of_face, 1]).report()
                self.assertEqual(report.collapsed, [])
        thin = (start + along * np.array([[0], [0.3], [1]]) + [[0, 0, 0], [0, 1e-3, 0], [0, 0, 0]])[None]
        self.assertEqual(UvCheck(uvs, np.r_[points, thin], np.r_[of_face, 1]).report().collapsed, [1])
        # Every face too small for where it stands: that is no reason to pass them all.
        self.assertEqual(UvCheck(uvs * 0, np.r_[points, thin] * 1e-6 + 1e3).report().collapsed, [0, 1, 2])

    def test_numbers_that_are_none_are_refused_or_read_as_no_uvs(self):
        with self.assertRaises(ValueError):
            UvCheck(np.zeros((2, 3, 2)), np.zeros((1, 3, 3)))
        with self.assertRaises(ValueError):
            UvCheck(np.zeros((2, 3, 2)), of_face=[0])
        with self.assertRaises(ValueError):
            UvCheck(np.zeros((2, 3, 2))).overlap(groups=[0])
        for wrong in (UvLimits(overlap=-1), UvLimits(outside=float("nan")), (0, 0, None, None)):
            with self.assertRaises(ValueError):
                UvCheck(np.zeros((2, 3, 2))).report(wrong)
        points, faces, uvs = joined(sheet(2, LEFT))
        uvs[1, 2] = np.inf
        self.assertEqual(read(points, faces, uvs).report(UvLimits.lightmap()).unmapped, [1])
        points, faces, uvs = joined(sheet(2, LEFT), sheet(1, (0.7, 0.7, 0.7, 0.7)))
        points[0] = np.nan
        self.assertEqual(read(points, faces, uvs).report().collapsed, [4], "a broken corner hides no other fault")
        order = [1, 0, 3, 2, 4]
        self.assertEqual(read(points, faces, uvs).compare(read(points, faces[order], uvs[order])).moved, [])


class TestOverlap(unittest.TestCase):
    def test_the_search_finds_what_asking_every_pair_does(self):
        rng = np.random.default_rng(5)
        for turn in range(60):
            many = int(rng.integers(2, 120))
            size = 10 ** rng.uniform(-2, 0)
            corners = rng.random((many, 1, 2)) * rng.choice([0.2, 1, 30]) + (rng.random((many, 3, 2)) - 0.5) * size
            if turn % 5 == 1:
                corners[::3] *= [1, 40]
            elif turn % 5 == 2:
                corners[::2] *= [30, 1]
            elif turn % 5 == 3:  # many shared edges and corners
                corners = np.round(corners * 8) / 8
            elif turn % 5 == 4:
                corners += 1000
            flat = FlatTriangles(corners)
            i, j = np.triu_indices(many, 1)
            solid = (flat.width[i] > flat._noise[i]) & (flat.width[j] > flat._noise[j])
            i, j = i[solid], j[solid]
            deep = flat._deep(i, j)
            want = set(zip(i[deep].tolist(), j[deep].tolist()))
            self.assertEqual(flat.overlap().rows.tolist(), sorted({row for pair in want for row in pair}))
            asked = []
            flat._pairs(lambda a, b: asked.extend(zip(np.minimum(a, b).tolist(), np.maximum(a, b).tolist())))
            self.assertEqual(len(asked), len(set(asked)), "a pair is asked about once, or what it shares counts twice")
            self.assertLessEqual(want, set(asked))

    def test_a_layout_of_tall_and_tiny_triangles_is_held_in_few_rows(self):
        """Rows as low as the tiny ones would hold each tall one thousands of times."""
        tiny, tall = np.array([(0, 0), (1e-4, 0), (0, 1e-4)]), np.array([(0, 0), (1e-3, 0), (0, 1)])
        many = np.random.default_rng(1).random((900, 1, 2))
        corners = np.concatenate([tiny + many[:500], tall + many[500:]])
        first, last = FlatTriangles._rows(corners[..., 1].min(axis=1), corners[..., 1].max(axis=1))
        self.assertLessEqual((last - first + 1).sum(), 8 * len(corners))

    def test_a_pile_of_fine_parts_is_not_asked_about_pair_by_pair(self):
        """Sixty copies of one small part: a face known to be at fault is looked at no further."""
        fine = sheet(8, (0.2, 0.2, 0.2 + 5 * TEXEL, 0.2 + 5 * TEXEL))
        uvs = np.concatenate([uv_layouts.triangles(uv_layouts.Layout("", "", *joined(fine)))[0]] * 60)
        flat, asked = FlatTriangles(uvs), []
        deep = flat._deep
        flat._deep = lambda i, j: asked.append(len(i)) or deep(i, j)
        self.assertEqual(len(flat.overlap(TEXEL).rows), len(uvs))
        self.assertLess(sum(asked), 60 * 59 / 2 * 128, "fewer than each face on its own twin alone")

    def test_what_two_share_is_what_cutting_one_to_the_other_leaves(self):
        """Large on small and small on large: the width once read short, a corner far outside the
        small one stretching the length."""
        rng = np.random.default_rng(4)
        for size in (1, 0.1, 0.001):
            large = rng.random((150, 3, 2))
            small = rng.random((150, 1, 2)) * 0.6 + 0.2 + (rng.random((150, 3, 2)) - 0.5) * [size, size * 0.05]
            flat = FlatTriangles(np.r_[large, small])
            for i, j in ((np.arange(150), np.arange(150, 300)), (np.arange(150, 300), np.arange(150))):
                deep = flat._deep(i, j)
                self.assertTrue(len(deep))
                area, long, _ = flat._shared(i[deep], j[deep])
                want = np.array([cut(flat.corners[a], flat.corners[b]) for a, b in zip(i[deep], j[deep])])
                np.testing.assert_allclose(area, want[:, 0], atol=1e-14)
                np.testing.assert_allclose(long, want[:, 1], atol=1e-9)

    def test_an_overlap_a_hundred_thousandth_deep_is_found_and_a_shared_edge_is_not(self):
        rng = np.random.default_rng(3)
        for over, want in ((0, False), (1e-5, True)):
            for turn in rng.uniform(0, np.pi, 10):
                points, faces, uvs = joined(sheet(6, (0, 0, 0.3, 0.5)), sheet(4, (0.3 - over, 0, 0.6, 0.5)))
                spin = np.array([(np.cos(turn), -np.sin(turn)), (np.sin(turn), np.cos(turn))])
                found = read(points, faces, uvs @ spin.T).overlap()
                self.assertEqual(bool(found.faces), want, (over, turn, found.width))

    def test_a_half_millionth_over_is_how_two_that_touch_are_written(self):
        """A packer's own 32-bit steps leave its islands that near, and as often over as under."""
        for deep, faces in ((5e-7, []), (-5e-7, []), (3e-6, [0, 1])):
            pair = joined(sheet(1, LEFT), sheet(1, (LEFT[2] - deep, 0.05, 0.9, 0.95)))
            self.assertEqual(read(*pair).overlap().faces, faces, deep)

    def test_islands_that_touch_in_a_far_tile_touch_there_too(self):
        """A 32-bit float is coarser the farther out it is: a hundredth of a tile over still counts."""
        for tile in (0, 9, 99):
            for sides in range(2, 12):
                points, faces, uvs = joined(sheet(sides, LEFT), sheet(sides + 3, (0.45, 0.05, 0.9, 0.95)))
                turn = np.array([(np.cos(sides), -np.sin(sides)), (np.sin(sides), np.cos(sides))])
                with self.subTest(tile=tile, sides=sides):
                    self.assertEqual(read(points, faces, uvs @ turn * 0.5 + tile).overlap().faces, [])
            over = joined(sheet(8, LEFT), sheet(5, (0.44, 0.05, 0.9, 0.95)))
            self.assertTrue(read(*over[:2], over[2] + tile).overlap().faces)

    def test_a_part_of_faces_finer_than_a_texel_is_seen_on_its_twin(self):
        """No two of its faces share a texel's width; all of them share ten."""
        fine = sheet(16, (0.2, 0.2, 0.2 + 10 * TEXEL, 0.2 + 10 * TEXEL))
        self.assertEqual(len(read(*joined(fine, fine)).overlap(TEXEL).faces), 512)
        # Wherever it falls on the grid the shares are added up on.
        for shift in np.arange(4) * TEXEL:
            box = np.array((0.2, 0.2, 0.2 + 5 * TEXEL, 0.2 + 5 * TEXEL)) + shift
            self.assertTrue(read(*joined(sheet(1, (0, 0, 0.1, 0.1)), sheet(12, box), sheet(12, box))).overlap(TEXEL).faces)

    @staticmethod
    def band(left, right, rows=100, height=1.0):
        """A column of quads *height* texels tall, from *left* to *right* texels, each its own sheet."""
        u, v = (0.3 + np.array((left, right)) * TEXEL), 0.1 + np.arange(rows + 1) * height * TEXEL
        faces = [[(u[0], a), (u[1], a), (u[1], b), (u[0], b)] for a, b in zip(v, v[1:])]
        return np.array(faces)[:, [(0, 1, 2), (0, 2, 3)]].reshape(-1, 3, 2)

    def test_a_seam_of_fine_faces_half_a_texel_over_passes_however_many_lie_on_it(self):
        turn = np.array([(np.cos(0.6), -np.sin(0.6)), (np.sin(0.6), np.cos(0.6))])
        for spin in (np.eye(2), turn):
            for layers in (2, 3, 4, 12):
                for over, wide in ((0.5, False), (0.97, False), (1.6, True)):
                    check = UvCheck(np.concatenate([self.band(-8, over)] + [self.band(0, 8)] * (layers - 1)) @ spin.T)
                    own = check.overlap(TEXEL, np.arange(len(check.uvs)) // 200 > 0)
                    with self.subTest(layers=layers, over=over, turned=spin is turn):
                        self.assertEqual(bool(own.faces), wide)
                        self.assertLessEqual(own.width, over * TEXEL * 1.0001)

    @staticmethod
    def heap(side, spot):
        """A square *side* texels across, its corner at *spot* (texels), of faces a fourth of one, twice;
        and a chart at the map's corner, from which the grid is counted."""
        box = np.r_[spot, np.add(spot, side)] * TEXEL
        parts = [sheet(1, (0, 0, 0.001, 0.001))] + [sheet(int(np.ceil(4 * side)), box)] * 2
        return uv_layouts.triangles(uv_layouts.Layout("", "", *joined(*parts)))[0]

    def test_no_place_is_said_to_be_wider_than_it_is(self):
        for side in (1.7, 2.2, 4.3, 8.5):
            for shift in np.arange(4) / 7:
                found = UvCheck(self.heap(side, (30 + shift, 40 + 2 * shift))).overlap(TEXEL)
                with self.subTest(side=side, shift=shift):
                    self.assertTrue(0.4 * side * TEXEL < found.width <= side * TEXEL, found.width / TEXEL)

    def test_a_small_place_is_seen_wherever_it_lies_on_the_grid(self):
        """Among others across the lines between the parts the grid is held in."""
        line = 60 / 3.9  # texels: 64 steps, the first of them 4 before the layout's corner
        for u, v in [(line - 0.2 * k, line / 2) for k in range(9)] + [(line / 2, line - 0.2 * k) for k in range(9)]:
            with self.subTest(u=u, v=v):
                self.assertTrue(UvCheck(self.heap(1.7, (u, v))).overlap(TEXEL).faces)

    def test_a_place_is_found_however_few_are_looked_at_in_one_go(self):
        """No look at a few of its pairs sees that it is wide; all of them together do."""
        check = UvCheck(self.heap(1.7, (30, 40)))
        whole = check.overlap(TEXEL).faces
        with mock.patch.object(FlatTriangles, "_CHUNK", 8):
            self.assertEqual(check.overlap(TEXEL).faces, whole)
        self.assertTrue(whole)

    def test_a_place_is_as_wide_however_many_lie_there(self):
        """Sixty copies of one part once read as 480 texels of a part 5 wide."""
        fine = uv_layouts.triangles(uv_layouts.Layout("", "", *joined(sheet(8, (0.2, 0.2, 0.2 + 5 * TEXEL, 0.2 + 5 * TEXEL)))))[0]
        for copies in (2, 8, 60):
            found = UvCheck(np.concatenate([fine] * copies)).overlap(TEXEL)
            self.assertEqual(len(found.faces), len(fine) * copies)
            self.assertTrue(TEXEL < found.width <= 5 * TEXEL, found.width / TEXEL)

    def test_long_faces_thinner_than_a_texel_are_seen_side_by_side(self):
        """Each shares half a texel with its twin, the whole length of the part."""
        strips = np.concatenate([self.band(0.5 * k, 0.5 * k + 0.5, 1, 200) for k in range(20)])
        found = UvCheck(np.concatenate([strips, strips])).overlap(TEXEL)
        self.assertEqual(len(found.faces), 80)
        self.assertLessEqual(found.width, 10 * TEXEL)

    @staticmethod
    def room(uvs, step):
        """The radius of the largest disc that fits where two or more of the triangles lie, read off a
        picture *step* a pixel."""
        low = uvs.reshape(-1, 2).min(axis=0) - step
        rows, columns = (np.arange(n) for n in np.ceil((uvs.max(axis=(0, 1)) - low) / step).astype(int) + 2)
        deep = np.zeros((len(rows), len(columns)), dtype=int)
        for triangle in uvs:
            side = []
            for start, end in zip(triangle, np.roll(triangle, -1, axis=0)):
                x, y = rows * step + low[0] - start[0], columns * step + low[1] - start[1]
                side.append((end - start)[0] * y - (end - start)[1] * x[:, None])
            deep += (np.min(side, axis=0) >= 0) | (np.max(side, axis=0) <= 0)
        # How far each pixel is from the nearest that is not covered twice: along its row, then across.
        far = np.where(deep < 2, 0.0, 1e9)
        across = (far[:, None, :] + (columns[:, None] - columns) ** 2).min(axis=2)
        down = np.stack([(across + ((rows - row) ** 2)[:, None]).min(axis=0) for row in rows])
        return float(np.sqrt(down.max())) * step

    def test_what_is_found_wide_is_so_on_a_picture_of_it(self):
        """Heaps of small faces, many deep. A disc 1.6 limits across that fits where two lie is always
        found; what is found is no wider than a shape round such a disc can be, three times its radius."""
        rng, limit, told = np.random.default_rng(11), 1 / 128, [0, 0]
        step = limit / 16
        for turn in range(60):
            many, size = int(rng.integers(20, 260)), limit * rng.uniform(0.5, 3)
            uvs = rng.random((many, 1, 2)) * limit * 8 + (rng.random((many, 3, 2)) - 0.5) * size
            found, room = UvCheck(uvs).overlap(limit), self.room(uvs, step)
            told[bool(found.faces)] += 1
            with self.subTest(turn=turn, room=room / limit):
                if 2 * room > 1.6 * limit + 2 * step:
                    self.assertTrue(found.faces)
                self.assertLessEqual(found.width, 3 * (room + step))
        self.assertGreater(min(told), 5, told)

    def test_a_strip_folded_on_itself_costs_no_pair_by_pair_look(self):
        """A trim sheet's strip: one island to and fro over one place, which is its own affair; with
        another beside it, or in the same rows."""
        square = np.array([(0.1, 0.1), (0.1, 0.9), (0.9, 0.1), (0.9, 0.9)])
        there, back = [(0, 2, 3), (0, 3, 1)], [(2, 0, 1), (2, 1, 3)]
        folded = square[np.array([there, back] * 2000).reshape(-1, 3)]
        for beside in (folded[:40] + [0.85, 0], folded[:40] * [0.4, 1] + [0.2, 0.82]):
            check = UvCheck(np.r_[folded, beside])
            start = time.process_time()
            self.assertEqual(check.overlap(groups=np.r_[np.zeros(8000), np.ones(40)]).faces, [])
            self.assertLess(time.process_time() - start, 1.5)
        aside = np.array([[(0.2, 0.92), (0.3, 0.92), (0.3, 0.95)]])
        apart = np.concatenate([folded[:1], aside, folded[:1] + [0.15, 0]])  # another's lies between its faces
        self.assertEqual(UvCheck(apart).overlap(groups=[0, 1, 0]).faces, [])
        groups = np.r_[np.zeros(200), np.ones(2)]
        self.assertEqual(UvCheck(np.r_[folded[:200], folded[:2] * 0.1]).overlap(groups=groups).faces, [])
        found = UvCheck(np.r_[folded[:200], folded[:2] * 0.5]).overlap(groups=groups)
        self.assertEqual(found.faces, [row for row in range(202) if row % 4 != 3 or row > 199], "3 is clear of it")

    def test_a_place_many_faces_wide_is_measured_at_the_cost_of_finding_it(self):
        """Two sheets of faces too small to be wide by themselves, one turned a little on the other."""
        size = 200 * TEXEL
        one = uv_layouts.triangles(uv_layouts.Layout("", "", *joined(sheet(60, (0.1, 0.1, 0.1 + size, 0.1 + size)))))[0]
        way = np.array([[np.cos(0.01), np.sin(0.01)], [-np.sin(0.01), np.cos(0.01)]])
        start = time.process_time()
        found = UvCheck(np.r_[one, (one - 0.2) @ way + 0.2]).overlap(TEXEL)
        self.assertLess(time.process_time() - start, 2.5)
        self.assertGreater(len(found.faces), 0.97 * 2 * len(one))
        self.assertTrue(10 * TEXEL < found.width <= size, found.width / TEXEL)

    def test_one_spot_of_the_surface_on_one_spot_of_the_map_is_shared_light(self):
        points, faces, uvs = joined(sheet(4, LEFT))
        twice = points, np.r_[faces, faces], np.r_[uvs, uvs]
        self.assertTrue(read(*twice).report(ALONE).ok)
        self.assertFalse(read(*twice, points_too=False).report(ALONE).ok, "where they stand is not known")
        apart = np.r_[points, points + [0, 0, 1e-5]], np.r_[faces, faces + len(points)], np.r_[uvs, uvs]
        self.assertTrue(read(*apart).report(ALONE).ok, "a rounding apart is one spot")
        apart[0][len(points):] += [0, 0, 0.1]
        self.assertFalse(read(*apart).report(ALONE).ok, "a tenth of a unit is not")
        turned = points, np.r_[faces, faces[:, ::-1]], np.r_[uvs, uvs[:, ::-1]]
        self.assertFalse(read(*turned).report(ALONE).ok, "a front and a back take different light")

    def test_groups_hold_only_their_like_apart(self):
        folded = np.array([[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5)], [(0.1, 0.1), (0.5, 0.1), (0.4, 0.4)]])
        apart = folded + [0.45, 0]
        self.assertTrue(UvCheck(folded).overlap().faces)
        self.assertEqual(UvCheck(np.r_[folded, apart]).overlap(groups=[0, 0, 1, 1]).faces, [])
        self.assertEqual(UvCheck(np.r_[folded, folded]).overlap(groups=[0, 0, 1, 1]).faces, [0, 1, 2, 3])


class TestCompare(unittest.TestCase):
    """Whether a layout survived what was done to its mesh."""

    def setUp(self):
        # A bent strip beside a flat one, so faces look different ways and seams stand in the mesh.
        flat, faces, uvs = joined(sheet(6, LEFT), sheet(6, RIGHT))
        flat[:, 2] = np.sin(flat[:, 0])
        self.mesh = flat, faces, uvs
        self.uvs, self.points, self.of_face = uv_layouts.triangles(uv_layouts.Layout("", "", *self.mesh))
        self.check = UvCheck(self.uvs, self.points, self.of_face)

    def renumbered(self, uvs=None, points=None):
        """The same faces in another order, each begun at another corner; and each one's old number."""
        points = self.points if points is None else points
        uvs = self.uvs if uvs is None else uvs
        order = np.random.default_rng(1).permutation(len(self.mesh[1]))
        rows = (order[:, None] * 2 + [0, 1]).reshape(-1)
        turn = np.roll(np.arange(3), 1)
        return UvCheck(uvs[rows][:, turn], points[rows][:, turn], self.of_face), order

    def test_the_same_layout_is_kept_by_number_wherever_the_mesh_went(self):
        change = self.check.compare(UvCheck(self.uvs, self.points * 3 + 7, self.of_face))
        self.assertEqual((change.ok, change.matched, change.moved, change.new), (True, "number", [], []))

    def test_a_face_whose_uvs_moved_is_named_by_number_and_by_place(self):
        uvs = self.uvs.copy()
        uvs[self.of_face == 9] += 0.01
        change = self.check.compare(UvCheck(uvs, self.points, self.of_face))
        self.assertEqual((change.moved, codes(change)), ([9], ["uvs.moved"]))
        self.assertAlmostEqual(change.drift, 0.01, places=6)
        other, order = self.renumbered(uvs)
        change = self.check.compare(other)
        self.assertEqual((change.matched, order[change.moved].tolist(), change.new), ("place", [9], []))

    def test_moved_in_the_scene_too_it_goes_by_number(self):
        uvs = self.uvs.copy()
        uvs[self.of_face == 9] += 0.01
        change = self.check.compare(UvCheck(uvs, self.points + [0, 0, 50], self.of_face))
        self.assertEqual((change.matched, change.moved, change.new), ("number", [9], []))
        # All but one face went elsewhere: that one, kept in its place, does not vouch for the rest.
        points = np.where((self.of_face == 0)[:, None, None], self.points, self.points + [0, 0, 50])
        change = self.check.compare(UvCheck(uvs, points, self.of_face))
        self.assertEqual((change.matched, change.moved), ("number", [9]))
        # A flat sheet slid along itself by one face: each corner stands where another did.
        uvs, points, of_face = uv_layouts.triangles(uv_layouts.Layout("", "", *joined(sheet(6, LEFT))))
        slid = uvs.copy()
        slid[of_face == 9] += 0.01
        change = UvCheck(uvs, points, of_face).compare(UvCheck(slid, points + [4 / 6, 0, 0], of_face))
        self.assertEqual((change.matched, change.moved), ("number", [9]))

    def test_a_face_that_went_off_with_other_uvs_is_told_by_its_number(self):
        """By place it would be new, and pass; also beside one that went where another has its UVs."""
        row = {face: self.of_face == face for face in (9, 39, 40)}
        before, points = self.uvs.copy(), self.points.copy()
        before[row[40]] = before[row[39]]
        uvs = before.copy()
        uvs[row[9]] += 0.01
        points[row[9]] += 50
        for _ in range(2):
            change = UvCheck(before, self.points, self.of_face).compare(UvCheck(uvs, points, self.of_face))
            self.assertEqual((change.matched, change.moved, change.new), ("number", [9], []))
            points[row[40]] = points[row[39]]

    def test_what_the_numbers_say_is_kept_is_not_looked_up_by_place(self):
        """That takes forty times as long."""
        with mock.patch.object(PlacedUvs, "judge") as judge:
            self.assertTrue(self.check.compare(UvCheck(self.uvs, self.points + 50, self.of_face)).ok)
        judge.assert_not_called()

    def told(self, faces, uvs, move=(0, 0, 0), way=((0, 1, 2), (0, 2, 3))):
        """The mesh with *faces* and *uvs*, each quad cut *way*, its vertices' numbers said."""
        way, points = list(way), self.mesh[0] + move
        rows = (part[:, way].reshape(-1, 3, *part.shape[2:]) for part in (uvs, points[faces], faces))
        uvs, points, vertices = rows
        return UvCheck(uvs, points, self.of_face, vertices)

    def test_faces_turned_over_or_cut_another_way_keep_their_uvs_wherever_the_mesh_went(self):
        """The vertices' numbers pair the corners: their order in the list says nothing then."""
        _, faces, uvs = self.mesh
        check, turned = self.told(faces, uvs), (faces.copy(), uvs.copy())
        for part in turned:
            part[[3, 4, 40]] = part[[3, 4, 40]][:, ::-1]
        away, other = (0, 0, 50), ((1, 2, 3), (1, 3, 0))
        for changed in (self.told(*turned), self.told(*turned, away), self.told(faces, uvs, away, other)):
            change = check.compare(changed)
            self.assertEqual((change.ok, change.matched, change.new), (True, "number", []))
        # The same corners with each other's UVs are not the same layout.
        spun = uvs.copy()
        spun[9] = np.roll(uvs[9], 1, axis=0)
        spun[20, 2] = np.nan
        change = check.compare(self.told(faces, spun, away, other))
        self.assertEqual((change.matched, change.moved, change.lost), ("number", [9], [20]))
        self.assertEqual(codes(change), ["uvs.lost", "uvs.moved"])

    def test_vertices_renumbered_and_moved_go_by_the_order_of_the_faces(self):
        points, faces, uvs = self.mesh
        check, away = self.told(faces, uvs), self.told(faces, uvs, (0, 0, 50))
        change = check.compare(UvCheck(away.uvs, away.points, self.of_face, (away.vertices + 7) % len(points)))
        self.assertEqual((change.ok, change.matched), (True, "number"))
        with self.assertRaises(ValueError):
            UvCheck(self.uvs, self.points, self.of_face, faces)

    def test_renumbered_faces_keep_their_uvs(self):
        change = self.check.compare(self.renumbered()[0])
        self.assertEqual((change.ok, change.matched, change.new), (True, "place", []))

    def test_quads_cut_the_other_way_keep_their_uvs(self):
        points, faces, uvs = self.mesh
        # Bent quads, whose halves look different ways, and UVs no one cut agrees with inside.
        points = points + [0, 0, 1] * np.random.default_rng(2).uniform(-0.05, 0.05, (len(points), 1))
        one, two = [(0, 1, 2), (0, 2, 3)], [(1, 2, 3), (1, 3, 0)]
        a, b = (
            UvCheck(uvs[:, way].reshape(-1, 3, 2), points[faces][:, way].reshape(-1, 3, 3), self.of_face)
            for way in (one, two)
        )
        change = a.compare(b)
        self.assertEqual((change.ok, change.matched, change.new), (True, "place", []))

    def test_a_trip_as_triangles_keeps_the_uvs_of_sharply_bent_quads(self):
        """Each half of a quad comes back as a face, looking a way the whole quad does not."""
        points, faces, uvs = joined(sheet(6, LEFT))
        points[:, 2] = np.random.default_rng(2).uniform(-2, 2, len(points))
        way = [(0, 1, 2), (0, 2, 3)]
        rows = uvs[:, way].reshape(-1, 3, 2), points[faces][:, way].reshape(-1, 3, 3)
        change = UvCheck(*rows, np.repeat(np.arange(len(faces)), 2)).compare(UvCheck(*rows))
        self.assertEqual((change.ok, change.matched, change.new), (True, "place", []))

    def test_a_face_is_not_held_to_the_edges_of_another_it_lies_on(self):
        """Two sheets in one place, facing one way: the large one is cut, and its new corners stand
        on edges of the other. The middle of the second cut's longest edge is on the diagonal its one
        face was cut along, and so inside it as well."""
        fine, coarse = sheet(4, LEFT), sheet(1, RIGHT)
        points = np.concatenate([np.c_[part[0], np.zeros(len(part[0]))] for part in (fine, coarse)])
        before = read(points, np.r_[fine[1], coarse[1] + 25], np.r_[fine[2][fine[1]], coarse[2][coarse[1]]])
        for lines in ((0, 0.5, 1), (0, 0.25, 0.75, 1)):
            many = len(lines)
            flat = np.array([(x, y) for y in (0, 0.5, 1) for x in lines])
            first = np.array([k + many * row for row in range(2) for k in range(many - 1)])
            faces = np.stack([first, first + 1, first + many + 1, first + many], axis=1)
            laid = flat * [RIGHT[2] - RIGHT[0], RIGHT[3] - RIGHT[1]] + RIGHT[:2]
            points = np.concatenate([np.c_[part, np.zeros(len(part))] for part in (fine[0], flat)])
            change = before.compare(
                read(points, np.r_[fine[1], faces + 25], np.r_[fine[2][fine[1]], laid[faces]])
            )
            self.assertEqual((change.ok, change.moved), (True, []))
            self.assertEqual(change.new, list(range(16, 16 + len(faces))))

    def test_new_corners_on_old_edges_are_judged_and_those_inside_a_face_are_not(self):
        """Each triangle cut into four: the middles of the edges stand on the original's."""

        def four(rows):
            middle = (rows + np.roll(rows, -1, axis=1)) / 2
            parts = [np.stack([rows[:, k], middle[:, k], middle[:, k - 1]], axis=1) for k in range(3)]
            return np.concatenate([*parts, middle])

        uvs, points = four(self.uvs), four(self.points)
        change = self.check.compare(UvCheck(uvs, points))
        self.assertTrue(change.ok, change.issues)
        self.assertTrue(change.new, "the middle of a quad's diagonal is inside the quad")
        uvs[4, 1] += 0.01
        self.assertEqual(self.check.compare(UvCheck(uvs, points)).moved, [4])

    def test_an_edge_too_short_to_tell_its_ends_apart_may_have_a_corner_put_in_it(self):
        points = np.array([[[0, 0, 0], [1, 0, 0], [1, 8e-6, 0]]])
        uvs = np.array([[[0, 0], [1, 0], [1, 4e-5]]])

        def halved(of):
            """The one face made two, by a corner in the middle of its short side."""
            a, b, c = of[0]
            return np.array([[a, b, (b + c) / 2], [a, (b + c) / 2, c]])

        change = UvCheck(uvs, points).compare(UvCheck(halved(uvs), halved(points)))
        self.assertEqual((change.ok, change.matched, change.new), (True, "place", []))
        slid = halved(uvs) + [[[0, 0]], [[0, 1e-4]]]
        self.assertEqual(UvCheck(uvs, points).compare(UvCheck(slid, halved(points))).moved, [1])

    def test_two_vertices_of_a_face_on_one_spot_keep_a_uv_each(self):
        """A quad folded to a triangle, its fourth corner on its first, in a mesh that gained a face."""
        points = np.array([(0, 0, 0), (1, 1, 0), (1, 2, 0), (0, 0, 0)], dtype=float)
        uvs = np.array([(0.5, 0), (0.5, 0.5), (0.1, 0.5), (0.1, 0)])
        way = [(0, 1, 3), (1, 2, 3)]
        before = UvCheck(uvs[way], points[way], [0, 0])
        more = [np.concatenate([rows[way], rows[way][:1] + 5]) for rows in (uvs, points)]
        change = before.compare(UvCheck(*more, [0, 0, 1]))
        self.assertEqual((change.ok, change.matched, change.new), (True, "place", [1]))
        more[0][0, 0] = 0.3, 0
        self.assertEqual(before.compare(UvCheck(*more, [0, 0, 1])).moved, [0])

    def test_faces_that_traded_uvs_are_seen(self):
        """The same set of UVs, each in another's place: what a sorted list calls equal."""
        uvs = self.uvs.copy()
        uvs[[0, 1, 20, 21]] = self.uvs[[20, 21, 0, 1]]
        self.assertEqual(self.check.compare(UvCheck(uvs, self.points, self.of_face)).moved, [0, 10])

    def test_uvs_lost_are_told_apart_from_uvs_moved_and_faces_that_never_had_any(self):
        bare = self.uvs.copy()
        bare[self.of_face == 4] = np.nan
        for changed in (UvCheck(bare, self.points, self.of_face), self.renumbered(bare)[0]):
            change = self.check.compare(changed)
            self.assertEqual((codes(change), len(change.lost), change.moved), (["uvs.lost"], 1, []))
        without = UvCheck(bare, self.points, self.of_face)
        self.assertTrue(without.compare(self.renumbered(bare)[0]).ok, "it had none before")
        change = without.compare(self.check)
        self.assertEqual((change.ok, change.new), (True, [4]))
        # A whole part that had none, so no neighbor's edge vouches for its new ones.
        bare = self.uvs.copy()
        bare[self.of_face >= 36] = np.nan
        other, order = self.renumbered()
        change = UvCheck(bare, self.points, self.of_face).compare(other)
        self.assertEqual((change.ok, change.matched), (True, "place"))
        self.assertEqual(sorted(order[change.new]), list(range(36, 72)))

    def test_the_two_sides_of_a_sheet_are_not_taken_for_each_other(self):
        points, faces, uvs = joined(sheet(4, LEFT))
        two = points, np.r_[faces, faces[:, ::-1]], np.r_[uvs, uvs[:, ::-1] + [0.5, 0]]
        check, wrong = read(*two), two[2].copy()
        order = np.random.default_rng(3).permutation(32)
        self.assertTrue(check.compare(read(points, two[1][order], two[2][order])).ok)
        wrong[16:] -= [0.5, 0]
        change = check.compare(read(points, two[1][order], wrong[order]))
        self.assertEqual(sorted(order[change.moved]), list(range(16, 32)))

    def test_a_surface_turned_over_keeps_its_uvs(self):
        self.assertTrue(self.check.compare(UvCheck(self.uvs[:, ::-1], self.points[:, ::-1], self.of_face)).ok)

    def test_one_part_of_several_turned_over_keeps_its_uvs(self):
        """A mirrored part and one that is not, frozen together."""
        uvs, points, over = self.uvs.copy(), self.points.copy(), self.of_face >= 36
        uvs[over], points[over] = uvs[over][:, ::-1], points[over][:, ::-1]
        change = self.check.compare(UvCheck(uvs, points, self.of_face))
        self.assertEqual((change.ok, change.matched, change.new), (True, "place", []))
        uvs[self.of_face == 40] += 0.01
        self.assertEqual(self.check.compare(UvCheck(uvs, points, self.of_face)).moved, [40])

    def test_a_front_and_a_back_that_traded_numbers_keep_their_uvs(self):
        """The same vertices, so a face's number stands where it did, but looks the other way."""
        points, faces, uvs = joined(sheet(3, LEFT))
        both = np.r_[faces, faces[:, ::-1]], np.r_[uvs, uvs[:, ::-1] + [0.5, 0]]

        def check(order):
            way = [(0, 1, 2), (0, 2, 3)]
            corners, laid = (rows[order][:, way] for rows in both)
            corners = corners.reshape(-1, 3)
            return UvCheck(laid.reshape(-1, 3, 2), points[corners], np.repeat(np.arange(18), 2), corners)

        change = check(np.arange(18)).compare(check(np.roll(np.arange(18), 9)))
        self.assertEqual((change.ok, change.moved, change.new), (True, [], []))

    def test_a_back_added_to_a_sheet_is_new(self):
        points, faces, uvs = joined(sheet(4, LEFT))
        two = read(points, np.r_[faces, faces[:, ::-1]], np.r_[uvs, uvs[:, ::-1] + [0.5, 0]])
        change = read(points, faces, uvs).compare(two)
        self.assertEqual((change.ok, change.moved, change.new), (True, [], list(range(16, 32))))

    def sewn(self, faces, uvs, face, corners, onto):
        """*uvs* with *corners* of *face* given the UVs that face *onto* has at the same vertices."""
        uvs = uvs.copy()
        for corner in corners:
            uvs[face, corner] = uvs[onto, faces[onto].tolist().index(faces[face, corner])]
        return uvs

    def every_way(self, points, faces, before, after, bad):
        """*after* is told from *before* by the faces *bad*: with vertex numbers and without, its faces
        in another order, and its mesh elsewhere."""
        order = np.random.default_rng(4).permutation(len(faces))
        way = [(0, 1, 2), (0, 2, 3)]

        def check(uvs, rows, move=0, numbers=True):
            corners = faces[rows][:, way].reshape(-1, 3)
            laid = uvs[rows][:, way].reshape(-1, 3, 2)
            return UvCheck(laid, points[corners] + move, np.repeat(np.arange(len(rows)), 2), corners if numbers else None)

        same = np.arange(len(faces))
        for rows, move, numbers in ((same, 0, True), (same, 0, False), (same, 50, True), (order, 0, True), (order, 0, False)):
            with self.subTest(reordered=rows is order, moved=bool(move), numbered=numbers):
                self.assertTrue(check(before, same, 0, numbers).compare(check(before, rows, move, numbers)).ok)
                change = check(before, same, 0, numbers).compare(check(after, rows, move, numbers))
                self.assertEqual((sorted(rows[change.moved]), change.new), (sorted(bad), []))

    def test_a_welded_seam_is_a_change(self):
        """Each corner sewn has a UV the original had on that very spot: the other side's."""
        points = np.array([(x, y, 0) for y in range(2) for x in range(3)], dtype=float)
        faces = np.array([(0, 1, 4, 3), (1, 2, 5, 4)])
        uvs = np.array([[(0.05, 0.05), (0.45, 0.05), (0.45, 0.45), (0.05, 0.45)], [(0.55, 0.05), (0.95, 0.05), (0.95, 0.45), (0.55, 0.45)]])
        self.every_way(points, faces, uvs, self.sewn(faces, uvs, 1, (0, 3), 0), [1])
        self.every_way(points, faces, uvs, self.sewn(faces, uvs, 1, (0,), 0), [1])
        # A cylinder unrolled, then closed on the map: its last face runs back over all the others.
        turn = 2 * np.pi * np.arange(16) / 16
        points = np.concatenate([np.stack([np.cos(turn), np.sin(turn), turn * 0 + z], axis=1) for z in (0, 1)])
        column = np.arange(16)
        faces = np.stack([column, (column + 1) % 16, (column + 1) % 16 + 16, column + 16], axis=1)
        uvs = np.stack([np.stack([column + dx, column * 0 + dy], axis=1) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))], axis=1) / 20
        self.every_way(points, faces, uvs, self.sewn(faces, uvs, 15, (1, 2), 0), [15])

    def test_an_island_of_one_face_sewn_into_its_hole_is_a_change(self):
        """Every edge of it agrees with a neighbor's from end to end: only the side it lies on tells."""
        flat, faces, uvs = sheet(3, LEFT)
        points, uvs = np.c_[flat, np.zeros(len(flat))], uvs[faces]
        island = uvs.copy()
        island[4] += [0.5, 0]
        self.every_way(points, faces, island, uvs, [4])

    def test_faces_joined_keep_their_uvs_where_the_map_ran_straight_across(self):
        """Four quads of a row become one: on one island the map says the same; over a seam it does not."""
        flat, faces, uvs = sheet(4, LEFT)
        points, uvs = np.c_[flat, np.zeros(len(flat))], uvs[faces]
        seam, bent = uvs.copy(), uvs.copy()
        seam[faces % 5 > 2] += [0.3, 0]
        seam[[2, 6, 10, 14]] = uvs[[2, 6, 10, 14]] + [0.3, 0]
        seam[[1, 5, 9, 13]] = uvs[[1, 5, 9, 13]]
        bent[(faces % 5 == 1) & (faces < 5)] += [0, 0.01]
        joined_ = np.array([[faces[0][0], faces[3][1], faces[3][2], faces[0][3]], *faces[4:]])
        for laid, ok in ((uvs, True), (seam, False), (bent, False)):
            across = np.array([[laid[0, 0], laid[3, 1], laid[3, 2], laid[0, 3]], *laid[4:]])
            change = read(points, faces, laid).compare(read(points, joined_, across))
            self.assertEqual((change.ok, change.moved, change.new), (ok, [] if ok else [0], []))

    def test_a_new_edge_across_an_old_one_is_not_held_to_it(self):
        """Two quads made two triangles: the cut from end to end crosses the edge they shared."""
        points = np.array([(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (1, 1, 0), (2, 1, 0)], dtype=float)
        faces, laid = np.array([(0, 1, 4, 3), (1, 2, 5, 4)]), points[:, :2] * 0.3 + 0.1
        cut = np.array([(0, 2, 5), (0, 5, 3)])
        before = read(points, faces, laid[faces])
        change = before.compare(UvCheck(laid[cut], points[cut]))
        self.assertEqual((change.ok, change.moved, change.new), (True, [], []))
        # Nor does it speak for a face built across it, which no corner of the original's stands by.
        built = np.array([[(0.9, 0.45, 0), (1.1, 0.55, 0), (0.9, 0.55, 0)]])
        uvs, corners = np.r_[before.uvs, built[..., :2]], np.r_[before.points, built]
        change = before.compare(UvCheck(uvs, corners, [0, 0, 1, 1, 2]))
        self.assertEqual((change.ok, change.moved, change.new), (True, [], [2]))

    def test_a_corner_put_on_a_seam_has_the_uv_of_its_own_side(self):
        """A face built inside an old one, with one corner in the middle of its seam."""
        points = np.array([(x, y, 0) for y in range(2) for x in range(3)], dtype=float)
        faces = np.array([(0, 1, 4, 3), (1, 2, 5, 4)])
        uvs = points[faces][..., :2] * 0.3 + [[[0.05, 0.05]], [[0.15, 0.05]]]
        before, inner = read(points, faces, uvs), np.array([(0.5, 0.25, 0), (1, 0.5, 0), (0.5, 0.75, 0)])
        for side, moved in ((0.05, []), (0.15, [2])):
            laid = np.r_[before.uvs, inner[None, :, :2] * 0.3 + [side, 0.05]]
            change = before.compare(UvCheck(laid, np.r_[before.points, inner[None]], [0, 0, 1, 1, 2]))
            self.assertEqual((change.moved, change.new), (moved, [2]))

    def test_a_face_built_on_an_open_border_is_new(self):
        """It shares the border's vertices, and what it has there is its own."""
        points, faces, uvs = joined(sheet(4, LEFT))
        less = faces % 5 < 4
        rows = less.all(axis=1)
        more = uvs.copy()
        more[~rows] += [0.5, 0]
        change = read(points, faces[rows], uvs[rows]).compare(read(points, faces, more))
        self.assertEqual((change.ok, change.moved, change.new), (True, [], np.flatnonzero(~rows).tolist()))

    def test_a_corner_with_no_edge_of_its_face_beside_it_is_held_to_that_face(self):
        """A six-sided face cut as a fan: the middle triangles meet its first corner by cuts alone."""
        turn = np.pi / 3 * np.arange(6)
        ring = np.stack([np.cos(turn), np.sin(turn), turn * 0], axis=1)
        points = np.r_[ring, [(2, 0, 0), (2, 1, 0), (2, -1, 0)]]
        fan = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)])
        beside = np.array([(0, 6, 7), (0, 8, 6)])
        laid = points[:, :2] * 0.1 + 0.3
        uvs, corners = np.r_[laid[fan], laid[beside] + [0.4, 0]], points[np.r_[fan, beside]]
        before, order = UvCheck(uvs, corners, [0, 0, 0, 0, 1, 2]), [4, 2, 0, 5, 1, 3]
        self.assertTrue(before.compare(UvCheck(uvs[order], corners[order])).ok)
        uvs[1, 0] = uvs[4, 0]
        change = before.compare(UvCheck(uvs[order], corners[order]))
        self.assertEqual((change.moved, change.new), ([4], []))

    def test_a_face_that_stands_where_it_did_goes_by_its_number(self):
        """Two sheets in one place, and a face of the one takes the UVs the other has there, while the
        rest of the mesh is cut anew: by place alone either sheet would vouch for it."""
        points, faces, uvs = joined(sheet(3, LEFT))
        two = points, np.r_[faces, faces], np.r_[uvs, uvs + [0.5, 0]]
        wrong, order = two[2].copy(), np.arange(18)
        wrong[4] = two[2][13]
        order[[6, 8]] = 8, 6
        change = read(*two).compare(read(points, two[1][order], wrong[order]))
        self.assertEqual((change.moved, change.matched), ([4], "place"))

    def test_far_from_the_origin_the_coordinates_own_precision_is_allowed_for(self):
        far = (self.points + 5e4).astype(np.float32).astype(float)
        check = UvCheck(self.uvs, self.points + 5e4, self.of_face)
        self.assertEqual(check.compare(self.renumbered(points=far)[0]).moved, [])
        self.assertTrue(check.compare(self.renumbered(points=far)[0]).ok)

    def test_what_cannot_be_matched_says_so(self):
        fewer = UvCheck(self.uvs[:-2], self.points[:-2] + 100, self.of_face[:-2])
        self.assertEqual(codes(self.check.compare(fewer)), ["uvs.unmatched"])
        self.assertEqual(codes(UvCheck(self.uvs).compare(UvCheck(self.uvs[:-1]))), ["uvs.unmatched"])
        self.assertTrue(UvCheck([]).compare(UvCheck([])).ok)

    def test_the_tolerance_is_the_callers(self):
        near = UvCheck(self.uvs + 5e-4, self.points, self.of_face)
        self.assertFalse(self.check.compare(near).ok)
        self.assertTrue(self.check.compare(near, tolerance=1e-3).ok)

    def test_an_application_hands_over_what_it_can_read(self):
        near = UvCheck(self.uvs + 5e-4, self.points, self.of_face)
        read = {"wall": self.check, "near": near, "bare": None}.get
        for pair in (("wall", "near"), (self.check, "near"), ("wall", near)):
            self.assertEqual(UvCheck.between(*pair, read), self.check.compare(near))
            self.assertTrue(UvCheck.between(*pair, read, tolerance=1e-3).ok)
        for role, pair in (("original", ("bare", "wall")), ("changed", ("wall", "bare"))):
            with self.assertRaisesRegex(ValueError, role):
                UvCheck.between(*pair, read)


class TestLikeParts(unittest.TestCase):
    """Boxes, each face of each with a place of its own on the map. A mesh is ``(corners, map)`` a box:
    where its eight vertices stand, and which box's place on the map it has."""

    BOX = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float) - 0.5
    QUADS = np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    BODY, A, B = (BOX * 5, 0), (BOX + [9, 0, 0], 1), (BOX + [0, 9, 0], 2)

    @classmethod
    def mesh(cls, *boxes, order=None):
        """*order*: the boxes as their faces are listed, their vertices numbered as given."""
        order = list(range(len(boxes)) if order is None else order)
        way = [(0, 1, 2), (0, 2, 3)]
        square = np.array([(0, 0), (1, 0), (1, 1), (0, 1)]) * 0.02
        maps = [square + [[[0.03 * face, 0.03 * laid]] for face in range(6)] for _, laid in boxes]
        vertices = np.concatenate([cls.QUADS[:, way].reshape(-1, 3) + 8 * box for box in order])
        points = np.concatenate([corners for corners, _ in boxes])[vertices]
        uvs = np.concatenate([maps[box][:, way].reshape(-1, 3, 2) for box in order])
        return UvCheck(uvs, points, np.repeat(np.arange(6 * len(boxes)), 2), vertices)

    @staticmethod
    def turned(box, about=(0, 0, 0), by=((0, 1, 0), (-1, 0, 0), (0, 0, 1))):
        """*box* a quarter round, or gone where *by* takes it, its UVs with it."""
        return (box[0] - about) @ np.array(by, dtype=float) + about, box[1]

    def test_joined_in_another_order_they_are_judged_where_they_stand(self):
        """By number a box looks merely moved, its UVs its own, where it stands on another's place."""
        body, a, b = self.BODY, self.A, self.B
        traded = (a[0], b[1]), (b[0], a[1])
        mirrored = a[0] * [-1, 1, 1], b[1]
        gone, both = (body[0] + 50, 0), [*range(6, 18)]
        for label, was, now, order, moved in (
            ("their own", (body, a, b), (body, b, a), None, []),
            ("each other's", (body, a, b), (body, *traded[::-1]), None, both),
            ("each other's, in the same order", (body, a, b), (body, *traded), None, both),
            ("their own, only the faces in another order", (body, a, b), (body, a, b), (0, 2, 1), []),
            ("each other's, only the faces so", (body, a, b), (body, *traded), (0, 2, 1), both),
            ("each other's, and nothing beside them", (a, b), traded[::-1], None, [*range(12)]),
            ("each other's, one the other's mirror image", (body, a, mirrored), (body, (mirrored[0], 1), (a[0], 2)), None, both),
            ("their own, the body gone elsewhere", (body, a, b), (gone, b, a), None, []),
            ("each other's, the body gone elsewhere", (body, a, b), (gone, *traded[::-1]), None, both),
        ):
            with self.subTest(label):
                change = self.mesh(*was).compare(self.mesh(*now, order=order))
                self.assertEqual((change.ok, change.moved, change.lost, change.new), (not moved, moved, [], []))
                self.assertEqual(change.drift > 0.02, bool(moved), change.drift)

    def test_one_that_has_no_uvs_is_told_from_its_like(self):
        was = self.mesh(self.BODY, self.A, (self.B[0], np.nan))
        self.assertTrue(was.compare(self.mesh(self.BODY, (self.B[0], np.nan), self.A)).ok)
        change = was.compare(self.mesh(self.BODY, (self.B[0], 1), (self.A[0], np.nan)))
        self.assertEqual((change.moved, change.lost, change.new), ([], [*range(12, 18)], [*range(6, 12)]))

    def test_one_moved_onto_itself_or_all_of_them_as_one_keep_their_numbers(self):
        """Each vertex of a box turned a quarter stands where another of it did, and its UVs are its own."""
        over, half = np.diag([-1, 1, 1]), np.diag([-1, -1, 1])
        body, a, b = self.BODY, self.A, self.B
        pair = body, a, (a[0] * [-1, 1, 1], 2)
        for label, was, now in (
            ("a quarter", (a,), (self.turned(a, (9, 0, 0)),)),
            ("mirrored", (body,), (self.turned(body, by=over),)),
            ("each by itself, beside another", (body, a, b), (body, self.turned(a, (9, 0, 0)), self.turned(b, (0, 9, 0)))),
            ("all of them half round", pair, [self.turned(box, by=half) for box in pair]),
            ("all of them mirrored", pair, [self.turned(box, by=over) for box in pair]),
        ):
            with self.subTest(label):
                change = self.mesh(*was).compare(self.mesh(*now))
                self.assertEqual((change.ok, change.matched, change.new), (True, "number", []))


class TestNames(unittest.TestCase):
    def test_the_package_holds_them(self):
        self.assertIs(ptk.UvCheck, UvCheck)
        self.assertTrue(all(hasattr(ptk, name) for name in ("UvLimits", "UvReport", "UvOverlap", "UvChange")))


if __name__ == "__main__":
    unittest.main()

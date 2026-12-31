# !/usr/bin/python
# coding=utf-8
"""``QuadThin``: a mesh's tubes made lighter by whole loops and whole sides."""

import math
import unittest

import numpy as np

from pythontk import QuadThin, TriangleTree
from pythontk.geo_utils.quad_flow.mesh import QuadMesh


def tube(heights, sides=24, radius=1.0, cap=None, cut=False, bend=None):
    """A tube up +Z, its loops at *heights*; its ends open, ``"ngon"``, ``"fan"`` or ``"cut"`` (an n-gon in triangles;
    ``"inward"``, corner by corner from its outline in);
    *cut*: its quads in triangles; *bend*: a function of the points."""
    turn = np.arange(sides) * 2 * math.pi / sides
    points = [(radius * math.cos(t), radius * math.sin(t), z) for z in heights for t in turn]
    rows = len(heights)
    faces = [
        (i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j)
        for i in range(rows - 1)
        for j in range(sides)
    ]
    if cut:
        faces = [f for a, b, c, d in faces for f in ((a, b, c), (a, c, d))]
    low, high = list(range(sides))[::-1], [(rows - 1) * sides + j for j in range(sides)]
    if cap == "ngon":
        faces += [tuple(low), tuple(high)]
    elif cap == "cut":
        faces += [(ring[0], ring[k], ring[k + 1]) for ring in (low, high) for k in range(1, sides - 1)]
    elif cap == "inward":
        for ring in (low, high):
            while len(ring) > 2:
                faces += [(ring[k - 1], ring[k], ring[(k + 1) % len(ring)]) for k in range(1, len(ring), 2)]
                ring = ring[::2] if len(ring) > 4 else ring[:0]
    elif cap == "fan":
        for ring, z in ((low, heights[0]), (high, heights[-1])):
            points.append((0.0, 0.0, z))
            faces += [(len(points) - 1, a, b) for a, b in zip(ring, ring[1:] + ring[:1])]
    points = np.array(points)
    return (points if bend is None else bend(points)), faces


def elbow(points):
    """The tube's middle third bent a quarter turn."""
    x, y, z = points.T
    turn = np.clip(z, 0.0, 6.0) / 6.0 * math.pi / 2
    past, reach = np.maximum(z - 6.0, 0.0), 4.0 - x
    return np.stack(
        [4.0 - reach * np.cos(turn) + past * np.sin(turn), y, np.minimum(z, 0.0) + reach * np.sin(turn) + past * np.cos(turn)], 1
    )


def area(points, triangles):
    a, b, c = (np.asarray(points)[np.asarray(triangles)[:, k]] for k in range(3))
    return np.cross(b - a, c - a) / 2


class QuadThinTest(unittest.TestCase):
    def assertSound(self, points, faces, form, closed):
        """The form is one surface, wound as the mesh was, on vertices of the mesh where they stand."""
        rows = form.triangles
        self.assertTrue((np.linalg.norm(area(points, rows), axis=1) > 1e-9).all(), "no empty triangle")
        ends = np.concatenate([rows, np.roll(rows, -1, axis=1)]).reshape(2, -1).T
        _ways, uses = np.unique(ends, axis=0, return_counts=True)
        self.assertEqual(uses.max(), 1, "each edge is run once each way: wound alike")
        _edges, uses = np.unique(np.sort(ends, axis=1), axis=0, return_counts=True)
        self.assertEqual(bool((uses == 1).any()), not closed)
        self.assertEqual(uses.max(), 2)
        whole = [(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)]
        self.assertGreater(float((points[rows] * area(points, rows)[:, None]).sum()), 0.0, "it faces out")
        self.assertLess(len(rows), len(whole))

    def test_a_straight_pipe_loses_the_loops_that_shape_nothing_at_once_and_then_its_sides(self):
        points, faces = tube(np.linspace(0, 100, 28), sides=16)
        forms = QuadThin(points, faces).forms()
        self.assertEqual(len(forms[0].triangles), 32, "two loops, every side")
        self.assertAlmostEqual(forms[0].strays, 0.0, places=6)
        self.assertEqual([len(f.triangles) for f in forms], sorted({len(f.triangles) for f in forms}, reverse=True))
        self.assertEqual(len(forms[-1].triangles), 6, "three sides at the last")
        for form in forms:
            self.assertSound(points, faces, form, closed=False)

    def test_each_kind_of_end_is_closed_again_about_the_sides_that_stay(self):
        for cap in ("ngon", "cut", "fan"):
            for cut in (False, True):
                with self.subTest(cap=cap, cut=cut):
                    points, faces = tube([0, 3, 6], cap=cap, cut=cut)
                    forms = QuadThin(points, faces).forms()
                    self.assertTrue(forms)
                    for form in forms:
                        self.assertSound(points, faces, form, closed=True)
                    eight = next(f for f in forms if len(f.triangles) <= (32 if cap == "fan" else 28))
                    self.assertLess(TriangleTree(points, eight.triangles).nearest(points).distances.max(), 0.1)

    def test_a_cap_cut_from_its_outline_in_is_all_of_it_the_cap(self):
        """Only the triangles on the ring were taken for it: the inner ones stayed, under the new cap."""
        rims = [(k + j, k + (j + 1) % 16) for k in (0, 32) for j in range(16)]
        for cut in (False, True):
            points, faces = tube([0, 3, 6], sides=16, cap="inward", cut=cut)
            forms = QuadThin(points, faces, split=rims).forms()
            self.assertLess(len(forms[-1].triangles), 24)
            for form in forms:
                self.assertEqual(form.rest, 0)
                self.assertSound(points, faces, form, closed=True)

    def test_the_edges_to_dissolve_leave_the_lines_that_stay_and_no_other(self):
        points, faces = tube([0, 3, 6], sides=12, cap="cut", cut=True)
        for form in QuadThin(points, faces).forms():
            gone = {tuple(sorted(e)) for e in form.edges}
            every = {tuple(sorted(e)) for f in faces for e in zip(f, f[1:] + f[:1])}
            used = set(np.unique(form.triangles).tolist())
            left = {}
            for a, b in every - gone:
                left.setdefault(a, set()).add(b)
                left.setdefault(b, set()).add(a)
            crossed = {v for v, near in left.items() if len(near) > 2}
            self.assertEqual(crossed, used, "a vertex stays where three lines still meet, and goes where two do")

    def test_a_bend_keeps_the_loops_it_needs(self):
        points, faces = tube(np.linspace(-20, 26, 47), sides=16, bend=elbow)
        forms = QuadThin(points, faces).forms()
        half = next(f for f in forms if len(f.triangles) < 200)
        self.assertLess(half.strays, 0.15)
        self.assertLess(TriangleTree(points, half.triangles).nearest(points).distances.max(), 0.15)
        self.assertSound(points, faces, half, closed=False)

    def test_a_ring_that_closes_on_itself_keeps_three_loops(self):
        sides, rows = 12, 24
        points = [
            ((5 + math.cos(b)) * math.cos(a), (5 + math.cos(b)) * math.sin(a), math.sin(b))
            for a in np.arange(rows) * 2 * math.pi / rows
            for b in np.arange(sides) * 2 * math.pi / sides
        ]
        faces = [
            (i * sides + j, (i + 1) % rows * sides + j, (i + 1) % rows * sides + (j + 1) % sides, i * sides + (j + 1) % sides)
            for i in range(rows)
            for j in range(sides)
        ]
        points = np.array(points)
        forms = QuadThin(points, faces).forms()
        for form in forms:
            self.assertSound(points, faces, form, closed=True)
        self.assertGreaterEqual(len(forms[-1].triangles), 18)

    def test_a_seam_keeps_its_side_and_a_seam_round_the_tube_its_loop(self):
        points, faces = tube(np.linspace(0, 10, 11), sides=16)
        side = [(i * 16 + 5, (i + 1) * 16 + 5) for i in range(10)]
        loop = [(4 * 16 + j, 4 * 16 + (j + 1) % 16) for j in range(16)]
        for form in QuadThin(points, faces, held=side + loop).forms():
            gone = {tuple(sorted(e)) for e in form.edges}
            self.assertFalse(gone & {tuple(sorted(e)) for e in side + loop})
            self.assertTrue({5, 10 * 16 + 5, 4 * 16 + 5} <= set(np.unique(form.triangles).tolist()))
        cut = [f for a, b, c, d in faces for f in ((a, b, c), (a, c, d))]
        self.assertEqual(QuadThin(points, cut, held=[(5 * 16, 5 * 16 + 17)]).forms(), [], "a seam across a quad")

    def test_a_tube_other_faces_join_keeps_its_sides(self):
        points, faces = tube([0, 1, 2, 3, 10], sides=8)
        points = np.concatenate([points, [[3, 0, 0], [0, 3, 0], [-3, 0, 0], [0, -3, 0]]])
        plate = []
        for k in range(4):  # a plate about its foot, in triangles
            a, b, c, out, on = 2 * k, 2 * k + 1, (2 * k + 2) % 8, 40 + k, 40 + (k + 1) % 4
            plate += [(b, a, out), (c, b, out), (c, out, on)]
        forms = QuadThin(points, faces + plate).forms()
        used = set(np.unique(forms[-1].triangles).tolist())
        self.assertTrue(set(range(8)) <= used)
        self.assertFalse({8, 16, 24} & used, "its loops go")

    def test_a_sleeve_and_the_pipe_in_it_keep_sides_that_face_alike(self):
        pipe = QuadThin(*tube([0, 100], sides=32, radius=2.0)).forms()
        sleeve = QuadThin(*tube([40, 50], sides=24, radius=2.2)).forms()

        def way(points, form):
            low = points[[v for v in np.unique(form.triangles) if points[v][2] == points[:, 2].min()]]
            return low[np.argmax(low @ QuadThin._WAY)][:2] / np.linalg.norm(low[0][:2])

        for one in pipe:
            for other in sleeve:
                apart = way(tube([0, 100], sides=32, radius=2.0)[0], one) @ way(tube([40, 50], sides=24, radius=2.2)[0], other)
                self.assertGreater(apart, math.cos(math.radians(8)))

    def test_a_vertex_something_else_stands_at_keeps_its_loop_and_its_side(self):
        points, faces = tube([0, 3, 6, 20], sides=16)
        for form in QuadThin(points, faces, fixed=range(16)).forms():
            self.assertTrue(set(range(16)) <= set(np.unique(form.triangles).tolist()), "a whole end")
        forms = QuadThin(points, faces, fixed=[5, 16 + 5]).forms()
        for form in forms:
            self.assertTrue({5, 16 + 5} <= set(np.unique(form.triangles).tolist()))
        self.assertLess(len(forms[-1].triangles), 20)

    def test_a_split_about_an_end_tells_the_quads_of_the_wall_from_the_triangles_of_the_cap(self):
        """An n-gon in triangles meets the wall's cut quads at vertices that are no quads'."""
        points, faces = tube([0, 3, 6, 9], sides=16, cap="cut", cut=True)
        rims = [(k + j, k + (j + 1) % 16) for k in (0, 48) for j in range(16)]
        forms = QuadThin(points, faces, split=rims).forms()
        self.assertLess(len(forms[-1].triangles), 20)
        for form in forms:
            self.assertSound(points, faces, form, closed=True)

    def test_the_point_a_picture_gathers_at_holds_no_side(self):
        """A sphere's picture has a point of its own for each side at the pole, so every edge there reads as a
        seam. Held, a ball kept all its sides."""
        turn, tip = np.arange(24) * 2 * np.pi / 24, np.linspace(0, np.pi, 13)[1:-1]
        points = [(np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)) for t in tip for a in turn]
        points = np.array(points + [(0, 0, 1), (0, 0, -1)])
        after = [(k + 1) % 24 for k in range(24)]
        faces = [(24 * i + k, 24 * i + 24 + k, 24 * i + 24 + n) for i in range(10) for k, n in enumerate(after)]
        faces += [(24 * i + k, 24 * i + 24 + n, 24 * i + n) for i in range(10) for k, n in enumerate(after)]
        faces += [(264, k, n) for k, n in enumerate(after)] + [(265, 240 + n, 240 + k) for k, n in enumerate(after)]
        seam = [(24 * i, 24 * i + 24) for i in range(10)]
        spokes = [(k, 264) for k in range(24)] + [(240 + k, 265) for k in range(24)]
        plain, held = (QuadThin(points, faces, seam + more).forms() for more in ([], spokes))
        self.assertLess(len(plain[-1].triangles), 100)
        self.assertEqual([len(form.triangles) for form in held], [len(form.triangles) for form in plain])
        for form in held:
            self.assertSound(points, faces, form, closed=True)

    def test_an_edge_held_across_a_cap_stays(self):
        """A border between two materials, or a UV seam, that runs from side to side of the end."""
        for cap, line in (("cut", (4, 15)), ("fan", (0, 48))):
            points, faces = tube([0, 3, 6], sides=16, cap=cap)
            for form in QuadThin(points, faces, held=[line]).forms():
                self.assertNotIn(line, {tuple(sorted(e)) for e in form.edges}, cap)
                self.assertTrue(set(line) <= set(np.unique(form.triangles).tolist()), cap)

    @staticmethod
    def drawn(points, faces, value):
        """``value(vertex's place, its turn, 0 to 1)`` at each corner of each face, a turn past the last side for a seam."""
        found = []
        for face in faces:
            turns = np.arctan2(points[list(face), 1], points[list(face), 0]) / (2 * math.pi) % 1.0
            if np.ptp(turns) > 0.5:
                turns = np.where(turns < 0.5, turns + 1, turns)
            found.append([value(points[v], t) for v, t in zip(face, turns)])
        return found

    def test_a_picture_that_runs_even_along_a_pipe_holds_no_loop_and_no_side(self):
        points, faces = tube(np.linspace(0, 100, 28), sides=16)
        seam = [(i * 16, (i + 1) * 16) for i in range(27)]
        uvs = [self.drawn(points, faces, lambda p, t: (t, p[2] / 100)), self.drawn(points, faces, lambda p, t: (0.5, 0.5))]
        plain, told = (QuadThin(points, faces, held=seam, **with_).forms() for with_ in ({}, {"uvs": uvs}))
        self.assertEqual([len(f.triangles) for f in told], [len(f.triangles) for f in plain])

    def test_a_loop_where_the_picture_changes_its_run_stays(self):
        """A straight pipe, its first tenth wearing half the picture: without the loop there, all of it slips."""
        points, faces = tube(np.linspace(0, 100, 11), sides=16)
        uvs = self.drawn(points, faces, lambda p, t: (t, np.interp(p[2], [0, 10, 100], [0, 0.5, 1])))
        for form in QuadThin(points, faces, uvs=[uvs]).forms():
            self.assertTrue(set(np.unique(form.triangles).tolist()) & set(range(16, 32)), "the loop at the kink")
            self.assertLess(form.strays, 1.0)

    def test_a_side_where_the_picture_changes_its_run_stays(self):
        points, faces = tube([0, 100], sides=24)
        uvs = self.drawn(points, faces, lambda p, t: (np.interp(t % 1.0, [0, 0.25, 1], [0, 0.8, 1]) + (t >= 1), p[2]))
        plain, told = (QuadThin(points, faces, held=[(0, 24)], **with_).forms() for with_ in ({}, {"uvs": [uvs]}))
        for form in (f for f in told if f.strays < 0.25):
            self.assertTrue(set(np.unique(form.triangles).tolist()) & {5, 6, 7}, "a side by the kink")
        light = [min(len(f.triangles) for f in forms if f.strays < 0.25) for forms in (plain, told)]
        self.assertLess(light[0], light[1])

    def test_a_painted_band_stays_and_a_shade_no_one_sees_does_not(self):
        points, faces = tube(np.linspace(0, 100, 21), sides=16)
        band = self.drawn(points, faces, lambda p, t: (1.0, 0.0, 0.0, 1.0) if 40 <= p[2] <= 60 else (0.0, 0.0, 0.0, 1.0))
        for form in QuadThin(points, faces, colors=[band]).forms():
            heights = {round(float(points[v][2])) for v in np.unique(form.triangles)}
            self.assertTrue({35, 40, 60, 65} <= heights, heights)
        faint = self.drawn(points, faces, lambda p, t: (0.5 + 0.02 * math.sin(p[2]),) * 3)
        self.assertEqual(len(QuadThin(points, faces, colors=[faint]).forms()[-1].triangles), 6)

    def test_it_answers_as_any_quad_mesh(self):
        """What reads a mesh's lines (the sheets' rule) is given the same by either."""
        points, faces = tube([0, 1, 2, 3], cap="fan")
        self.assertEqual(QuadThin(points, faces)._lines(), QuadMesh(points, faces)._lines())

    def test_a_mesh_with_no_tube_has_no_lighter_form(self):
        box = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        self.assertEqual(QuadThin(box, [(0, 1, 2, 3)]).forms(), [])


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""Tests for ``SurfaceCheck``: whether a changed mesh still carries what its original does besides its
shape. Every mesh here is built, so what the check should say of it is known."""

import math
import unittest
from unittest import mock

import numpy as np

import pythontk as ptk
from pythontk.geo_utils.surface_check import SurfaceCheck, SurfaceReading
from pythontk.geo_utils.surface_pins import SurfacePins
from pythontk.geo_utils.surface_report import SurfaceLimits


class Mesh:
    """Polygons with normals, colors and hard edges, all by face corner, to edit and read."""

    def __init__(self, points, faces, hard=()):
        self.points = np.array(points, dtype=float)
        self.faces = [tuple(face) for face in faces]
        self.hard = {tuple(sorted(edge)) for edge in hard}
        self.values = {}
        self.materials = None
        self.normals = self.shaded()

    def copy(self):
        other = Mesh(self.points, self.faces, self.hard)
        other.values = {name: [list(face) for face in rows] for name, rows in self.values.items()}
        other.normals = [face.copy() for face in self.normals]
        other.materials = self.materials and list(self.materials)
        return other

    def edges(self, face):
        return [tuple(sorted(pair)) for pair in zip(face, face[1:] + face[:1])]

    def shaded(self):
        """Each corner's normal: that of the faces round its vertex, as far as no hard edge parts them."""
        looks = []
        for face in self.faces:
            spots = self.points[list(face)]
            look = sum(np.cross(a, b) for a, b in zip(spots, np.roll(spots, -1, axis=0)))
            looks.append(look / max(np.linalg.norm(look), 1e-300))
        beside = {}
        for number, face in enumerate(self.faces):
            for edge in self.edges(face):
                beside.setdefault(edge, []).append(number)
        out = []
        for number, face in enumerate(self.faces):
            rows = []
            for vertex in face:
                group, todo = {number}, [number]
                while todo:
                    for edge in self.edges(self.faces[todo.pop()]):
                        if vertex in edge and edge not in self.hard:
                            fresh = set(beside[edge]) - group
                            group |= fresh
                            todo += fresh
                total = sum(looks[k] for k in group)
                rows.append(total / max(np.linalg.norm(total), 1e-300))
            out.append(np.array(rows))
        return out

    def colored(self, name, color):
        """*name* set to ``color(point, face)`` at each corner."""
        self.values[name] = [[color(self.points[v], n) for v in face] for n, face in enumerate(self.faces)]
        return self

    def reading(self, turn=0):
        """Each face cut to triangles from its corner *turn*."""
        rows = [
            (number, [turn % len(face), (turn + k) % len(face), (turn + k + 1) % len(face)])
            for number, face in enumerate(self.faces)
            for k in range(1, len(face) - 1)
        ]
        vertices = np.array([[self.faces[n][k] for k in ks] for n, ks in rows])
        return SurfaceReading(
            points=self.points[vertices],
            vertices=vertices,
            of_face=np.array([n for n, _ in rows]),
            normals=np.array([self.normals[n][ks] for n, ks in rows]),
            values={name: np.array([[of[n][k] for k in ks] for n, ks in rows]) for name, of in self.values.items()},
            lines={"hard": np.array(sorted(self.hard), dtype=int).reshape(-1, 2)},
            materials=self.materials and [self.materials[n] for n, _ in rows],
        )

    @classmethod
    def joined(cls, *parts):
        """The meshes *parts* as one, each numbered on from the one before."""
        whole = cls([(0, 0, 0)] * 3, [(0, 1, 2)])
        whole.points, whole.faces, whole.normals = np.zeros((0, 3)), [], []
        for part in parts:
            first = len(whole.points)
            whole.points = np.concatenate([whole.points, part.points])
            whole.faces += [tuple(first + v for v in face) for face in part.faces]
            whole.hard |= {(first + a, first + b) for a, b in part.hard}
            whole.normals += [face.copy() for face in part.normals]
        for name in parts[0].values:
            whole.values[name] = [list(face) for part in parts for face in part.values[name]]
        return whole

    def renumbered(self, seed=3):
        """The same mesh: its vertices, its faces and where each face begins in another order."""
        random = np.random.default_rng(seed)
        place, order = random.permutation(len(self.points)), random.permutation(len(self.faces))
        other = Mesh(self.points[np.argsort(place)], [(0, 1, 2)])
        starts = random.integers(0, 3, len(order))

        def turned(rows):
            return [list(rows[n][s:]) + list(rows[n][:s]) for n, s in zip(order, starts)]

        other.faces = [tuple(int(place[v]) for v in face) for face in turned(self.faces)]
        other.normals = [np.array(rows) for rows in turned(self.normals)]
        other.values = {name: turned(rows) for name, rows in self.values.items()}
        other.hard = {tuple(sorted((int(place[a]), int(place[b])))) for a, b in self.hard}
        other.materials = self.materials and [self.materials[n] for n in order]
        return other


def grid(across, along, spot):
    """Quads over ``spot(u, v)``, both 0 to 1."""
    points = [spot(a / across, b / along) for a in range(across + 1) for b in range(along + 1)]
    wide = along + 1
    faces = [
        (a * wide + b, (a + 1) * wide + b, (a + 1) * wide + b + 1, a * wide + b + 1)
        for a in range(across)
        for b in range(along)
    ]
    return points, faces


def roof(across=8, along=4):
    """A sheet folded along its middle, the fold hard, one more hard edge on its flat."""
    points, faces = grid(across, along, lambda u, v: (4 * u, 2 * v, 2 - abs(4 * u - 2)))
    wide, fold = along + 1, across // 2 * (along + 1)
    hard = [(fold + b, fold + b + 1) for b in range(along)] + [(wide + 1, wide + 2)]
    return Mesh(points, faces, hard)


def dome(across=12, along=12, high=1.0):
    """A rounded sheet, all of it soft, with a color that runs over it."""
    mesh = Mesh(*grid(across, along, lambda u, v: (4 * u, 4 * v, high * math.sin(math.pi * u) * math.sin(math.pi * v))))
    return mesh.colored("ramp", lambda p, n: (p[0] / 4, p[1] / 4, 0.5))


def part():
    """The roof, each of its sides another color, and a color that runs over it."""
    mesh = roof()
    mesh.colored("side", lambda p, n: (1.0, 0.0, 0.0) if n < 16 else (0.0, 0.2, 1.0))
    return mesh.colored("ramp", lambda p, n: (p[0] / 4, p[1] / 2, 0.5, 1.0))


def codes(report):
    return [(issue.code[8:], issue.location) for issue in report.issues]


def leaning(normal, degrees):
    """*normal*, turned by so many degrees."""
    side = np.cross(normal, (0.3, 0.9, 0.1))
    side /= np.linalg.norm(side)
    return math.cos(math.radians(degrees)) * normal + math.sin(math.radians(degrees)) * side


def turning(axis, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    matrix, (a, b) = np.eye(4), [k for k in range(3) if k != axis]
    matrix[[a, a, b, b], [a, b, a, b]] = c, -s, s, c
    return matrix


class SurfaceTest(unittest.TestCase):
    def setUp(self):
        self.mesh = part()
        self.check = SurfaceCheck(self.mesh.reading())

    def assertKept(self, report, matched=None):
        self.assertEqual([], codes(report), str(report))
        self.assertTrue(report.ok)
        if matched:
            self.assertEqual(matched, report.matched)

    def both(self, edit, limits=None):
        """What is said of the part once *edit* changed it: by number, then renumbered and by place."""
        changed = self.mesh.copy()
        edit(changed)
        reports = [self.check.compare(m.reading(), limits) for m in (changed, changed.renumbered())]
        self.assertEqual(["number", "place"], [report.matched for report in reports])
        return reports


class TestWhatIsTheSame(SurfaceTest):
    def test_the_mesh_itself_in_any_order_and_cut_any_way(self):
        self.assertKept(self.check.compare(self.mesh.reading()), "number")
        self.assertKept(self.check.compare(self.mesh.reading(turn=1)), "number")
        for turn in (0, 1):
            report = self.check.compare(self.mesh.renumbered().reading(turn))
            self.assertKept(report, "place")
            self.assertTrue(report.same)

    def test_a_renumbering_that_has_the_same_numbers(self):
        """Counted from the other end, a grid has the very same faces and vertices, each elsewhere."""
        turned, many, faces = self.mesh.copy(), len(self.mesh.points), len(self.mesh.faces)
        turned.points = self.mesh.points[::-1]
        turned.faces = [tuple(many - 1 - v for v in face) for face in self.mesh.faces[::-1]]
        turned.normals = self.mesh.normals[::-1]
        turned.values = {name: rows[::-1] for name, rows in self.mesh.values.items()}
        turned.hard = {(many - 1 - b, many - 1 - a) for a, b in self.mesh.hard}
        self.assertEqual({tuple(sorted(f)) for f in turned.faces}, {tuple(sorted(f)) for f in self.mesh.faces})
        self.assertEqual(faces, len(turned.faces))
        self.assertKept(self.check.compare(turned.reading()), "place")

    def test_colors_through_bytes_and_a_color_with_no_alpha(self):
        def through(mesh):
            mesh.values["side"] = [[(*c, 1.0) for c in face] for face in mesh.values["side"]]
            mesh.values["ramp"] = [[np.round(np.array(c) * 255) / 255 for c in f] for f in mesh.values["ramp"]]

        for report in self.both(through):
            self.assertKept(report)

    def test_a_bent_face_cut_another_way(self):
        """Its corners then stand off the surface it had, nearer to the next face's, of another color, and
        some of its triangles look away from it: three of its corners are nearly in line."""
        heights = (0.1, -0.1, -0.3, -0.3, 0.2, 0.2, 0.1, 0.1)
        flat = [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1), (0, -1), (2, -1)]
        mesh = Mesh(np.c_[flat, heights], [(0, 1, 2, 3, 4, 5), (6, 7, 2, 1, 0)])
        mesh.colored("side", lambda p, n: (float(n), 0.0, 0.0))
        for first in range(6):
            check = SurfaceCheck(mesh.reading(first))
            for turn in range(6):
                for changed in (mesh, mesh.renumbered()):
                    report = check.compare(changed.reading(turn))
                    self.assertKept(report)
                    self.assertEqual([0, 0], [stray.worst for stray in report.strays])

    def test_a_corner_in_line_with_its_neighbors(self):
        """One cut of the face leaves a triangle with no width there, which holds none of its data."""
        points = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)]
        mesh = Mesh(points, [(0, 1, 2, 3, 4)]).colored("side", lambda p, n: (p[0], 0.0, 0.0))
        for first in range(5):
            for turn in range(5):
                for changed in (mesh, mesh.renumbered()):
                    report = SurfaceCheck(mesh.reading(first)).compare(changed.reading(turn))
                    self.assertKept(report)
                    self.assertTrue(report.same)

    def test_two_faces_made_one(self):
        """A quad where the original has two triangles: none of its faces has all four corners."""
        cut = self.mesh.copy()
        cut.faces = [tri for face in self.mesh.faces for tri in (face[:3], (face[2], face[3], face[0]))]
        cut.normals = [rows[ks] for rows in self.mesh.normals for ks in ([0, 1, 2], [2, 3, 0])]
        cut.values = {
            name: [[face[k] for k in ks] for face in rows for ks in ([0, 1, 2], [2, 3, 0])]
            for name, rows in self.mesh.values.items()
        }
        for turn in (0, 1):
            self.assertKept(SurfaceCheck(cut.reading()).compare(self.mesh.renumbered().reading(turn)), "place")

    def test_moved_as_a_whole(self):
        reading = self.mesh.reading()
        self.assertKept(self.check.compare(reading._replace(points=reading.points + 50)), "number")

    def test_turned_as_a_whole_reads_as_turned(self):
        report = self.check.compare(self.mesh.reading().placed(turning(2, 30)))
        self.assertEqual([("normals", None)], codes(report))
        self.assertAlmostEqual(21.09, report.strays[0].worst, places=1)

    def test_a_face_with_no_width_is_not_judged(self):

        def with_one(way, number):
            mesh = self.mesh.copy()
            mesh.points = np.concatenate([mesh.points, [mesh.points[:2].mean(axis=0) + (1e-9, 0, 0)]])
            mesh.faces.append((0, 1, len(mesh.points) - 1))
            mesh.normals.append(np.array([(0, 0, way)] * 3))
            mesh.values = {name: [*rows, [np.full(len(rows[0][0]), number)] * 3] for name, rows in mesh.values.items()}
            return mesh

        flat, other = with_one(-1.0, 9.0), with_one(1.0, 5.0)
        for mesh in (flat, flat.renumbered()):
            report = self.check.compare(mesh.reading())
            self.assertKept(report, "place")
            self.assertEqual(([], []), (report.let_through, report.new))
        self.assertKept(SurfaceCheck(flat.reading()).compare(other.reading()), "number")
        # Nor does it say what one with a width in its place should carry.
        wide = other.reading()
        wide.points[-1] = [(9, 9, 0), (9.1, 9, 0), (9, 9.1, 0)]
        self.assertKept(SurfaceCheck(flat.reading()).compare(wide), "number")
        report = SurfaceCheck(wide).compare(flat.reading())
        self.assertKept(report, "number")
        self.assertEqual([], report.let_through)


class TestWhatIsNot(SurfaceTest):
    """Each fault is found by number and by place, and is the only one told."""

    def test_one_corner_leans(self):
        for degrees in (2, 10):

            def lean(mesh):
                mesh.normals[5][2] = leaning(mesh.normals[5][2], degrees)

            for report in self.both(lean):
                self.assertEqual([("normals", None)], codes(report))
                self.assertAlmostEqual(degrees, report.strays[0].worst, places=4)
                self.assertEqual(1, len(report.strays[0].faces))
                np.testing.assert_allclose(self.mesh.points[self.mesh.faces[5][2]], report.strays[0].at, atol=1e-9)
        changed = self.mesh.copy()
        lean(changed)
        self.assertEqual([5], self.check.compare(changed.reading()).strays[0].faces)

    def test_a_normal_counts_whatever_its_length(self):
        for report in self.both(lambda mesh: mesh.normals.__setitem__(5, mesh.normals[5] * 40)):
            self.assertKept(report)

    def test_an_edge_softened(self):
        def soften(mesh):
            mesh.hard -= {(20, 21)}
            mesh.normals = mesh.shaded()

        for report in self.both(soften):
            self.assertEqual([("normals", None), ("lines", "hard")], codes(report))
            self.assertAlmostEqual(45, report.strays[0].worst, places=3)
            self.assertEqual((1, 0), (len(report.lines[0].lost), len(report.lines[0].new)))
            self.assertAlmostEqual(20, report.lines[0].lost_share + report.lines[0].new_share, delta=1)

    def test_a_mark_that_shows_nothing_still_counts(self):
        """Lost on a flat face, then newly on one: the shading is the same to the last digit."""
        for report in self.both(lambda mesh: mesh.hard.discard((6, 7))):
            self.assertEqual([("lines", "hard")], codes(report))
            self.assertEqual(0, len(report.lines[0].new))
        for report in self.both(lambda mesh: mesh.hard.add((11, 12))):
            self.assertEqual([("lines", "hard")], codes(report))
            self.assertEqual(0, len(report.lines[0].lost))

    def test_a_mark_of_a_vertex_no_face_has(self):
        """An edge with no face beside it is none the check asks of, and no other edge's."""
        reading = self.mesh.reading()
        many = len(self.mesh.points)
        for stray in ([0, many + 6], [many + 1, many + 2], [-1, 7]):
            marked = reading._replace(lines={"hard": np.concatenate([reading.lines["hard"], [stray]])})
            self.assertKept(self.check.compare(marked))
            self.assertEqual(0, self.check.compare(marked).lines[0].new_share)

    def test_a_border_is_neither_hard_nor_soft(self):
        for report in self.both(lambda mesh: mesh.hard.add((0, 1))):
            self.assertKept(report)

    def test_turned_over(self):
        def over(mesh):
            mesh.faces = [face[::-1] for face in mesh.faces]
            mesh.normals = [-rows[::-1] for rows in mesh.normals]
            mesh.values = {name: [face[::-1] for face in rows] for name, rows in mesh.values.items()}

        changed = self.mesh.copy()
        over(changed)
        report = self.check.compare(changed.reading())
        self.assertEqual([("normals", None)], codes(report))
        self.assertAlmostEqual(180, report.strays[0].worst, places=3)
        self.assertEqual([("unmatched", None)], codes(self.check.compare(changed.renumbered().reading())))

    def test_a_color_is_off(self):
        def nudged(mesh):
            mesh.values["side"][7] = [(1.0, 0.02, 0.0)] * 4

        def encoded(mesh):
            mesh.values["side"] = [[tuple(np.power(c, 1 / 2.2)) for c in face] for face in mesh.values["side"]]

        def see_through(mesh):
            mesh.values["side"] = [[(*c, 0.0) for c in face] for face in mesh.values["side"]]

        def as_across_the_fold(mesh):
            mesh.values["side"][14] = [(0.0, 0.2, 1.0)] * 4

        for edit, worst, faces in (
            (nudged, 0.02, 1),
            (as_across_the_fold, 1.0, 1),
            (encoded, 0.2811, 16),
            (see_through, 1.0, 32),
        ):
            for report in self.both(edit):
                self.assertEqual([("values", "side")], codes(report))
                stray = next(s for s in report.strays if s.name == "side")
                self.assertAlmostEqual(worst, stray.worst, places=3)
                self.assertEqual(faces, len(stray.faces))

    def test_each_corner_took_its_neighbors_color(self):
        def shifted(mesh):
            mesh.values["ramp"] = [face[1:] + face[:1] for face in mesh.values["ramp"]]

        for report in self.both(shifted):
            self.assertEqual([("values", "ramp")], codes(report))
            self.assertAlmostEqual(0.25, next(s for s in report.strays if s.name == "ramp").worst, places=6)

    def test_no_color_is_not_black(self):
        self.mesh.values["side"][3] = [(math.nan,) * 3] * 4
        check = SurfaceCheck(self.mesh.reading())
        self.assertKept(check.compare(self.mesh.reading()))
        self.assertKept(check.compare(self.mesh.renumbered().reading()))
        black = self.mesh.copy()
        black.values["side"][3] = [(0.0,) * 3] * 4
        for mesh in (black, black.renumbered()):
            report = check.compare(mesh.reading())
            self.assertEqual([("values", "side")], codes(report))
            self.assertEqual(math.inf, next(s for s in report.strays if s.name == "side").worst)
            self.assertIn("one of the two has nothing there", report.issues[0].message)

    def test_a_set_is_gone_or_new(self):
        def renamed(mesh):
            mesh.values["Color"] = mesh.values.pop("side")

        for report in self.both(renamed):
            self.assertEqual([("missing", "side")], codes(report))
            self.assertEqual(["Color"], report.added)
        changed = self.mesh.copy()
        renamed(changed)
        report = self.check.compare(changed.reading(), SurfaceLimits(missing=1, added=0))
        self.assertEqual([("added", "Color")], codes(report))
        bare = self.mesh.reading()._replace(normals=None, lines={})
        self.assertEqual([("missing", "normals"), ("missing", "hard")], codes(self.check.compare(bare)))
        self.assertKept(self.check.compare(bare, SurfaceLimits(normals=None, lines=None)))
        unread = SurfaceLimits(values=None, remade_values=None)  # how far one may be off is not whether it is there
        for report in self.both(renamed, unread):
            self.assertEqual([("missing", "side")], codes(report))
        self.assertKept(self.check.compare(changed.reading(), unread._replace(missing=None)))

    def test_faces_where_the_original_has_none(self):
        mesh = self.mesh.copy()
        first = len(mesh.points)
        mesh.points = np.concatenate([mesh.points, [(9, 0, 0), (10, 0, 0), (9, 1, 0)]])
        mesh.faces.append((first, first + 1, first + 2))
        mesh.normals.append(np.array([(0, 0, 1.0)] * 3))
        mesh.values = {name: [*rows, [rows[0][0]] * 3] for name, rows in mesh.values.items()}
        report = self.check.compare(mesh.reading())
        self.assertEqual([("new", None)], codes(report))
        self.assertEqual([len(mesh.faces) - 1], report.new)
        self.assertAlmostEqual(100, report.area)  # of what the original has
        self.assertKept(self.check.compare(mesh.reading(), SurfaceLimits(new=1)))
        self.assertKept(self.check.compare(mesh.reading(), SurfaceLimits(new=None)))

    def test_faces_that_are_gone_are_told_by_the_area_alone(self):
        half = self.mesh.reading()
        rows = half.of_face < 16
        kept = {name: getattr(half, name)[rows] for name in ("points", "vertices", "of_face", "normals")}
        half = half._replace(**kept, values={name: of[rows] for name, of in half.values.items()}, lines={})
        report = self.check.compare(half, SurfaceLimits(missing=1))
        self.assertKept(report, "place")
        self.assertAlmostEqual(50, report.area)

    def test_nothing_stands_where_it_did(self):
        reading = self.mesh.renumbered().reading()
        report = self.check.compare(reading._replace(points=reading.points + 50))
        self.assertEqual([("unmatched", None)], codes(report))
        self.assertEqual("", report.matched)
        flat = self.mesh.reading()
        self.assertEqual([("unmatched", None)], codes(self.check.compare(flat._replace(points=flat.points * 0))))

    def test_what_is_no_number(self):
        reading = self.mesh.reading()
        for lost in (0.0, math.nan):
            normals = reading.normals.copy()
            normals[4, 1] = lost
            report = self.check.compare(reading._replace(normals=normals), SurfaceLimits(normals=None))
            self.assertEqual([("broken", None)], codes(report))
            self.assertEqual([reading.of_face[4]], report.broken)
        points = reading.points.copy()
        points[4, 1] = math.nan
        broken = reading._replace(points=points)
        self.assertIn(("broken", None), codes(self.check.compare(broken)))
        self.assertKept(SurfaceCheck(broken).compare(broken))  # as the original was

    def test_one_face_mended_and_another_broken(self):
        """As many as there were, and not the same ones."""

        def spoiled(mesh, face, lost):
            changed = mesh.copy()
            if lost == "point":  # of the reading alone: the mesh's own points are other faces' too
                whole = changed.reading()
                return whole._replace(
                    points=np.where((whole.of_face == face)[:, None, None], math.nan, whole.points)
                )
            changed.normals[face] = changed.normals[face] * lost
            return changed.reading()

        for lost in (0.0, math.nan, "point"):
            check = SurfaceCheck(spoiled(self.mesh, 3, lost))
            self.assertKept(check.compare(spoiled(self.mesh, 3, lost)))
            self.assertKept(check.compare(self.mesh.reading()))
            report = check.compare(spoiled(self.mesh, 20, lost))
            self.assertEqual(([("broken", None)], [20]), (codes(report), report.broken))
            if lost != "point":  # one that stands nowhere can only be counted
                anew = self.mesh.renumbered()
                face = [set(map(tuple, anew.points[list(f)])) for f in anew.faces]
                face = face.index(set(map(tuple, self.mesh.points[list(self.mesh.faces[20])])))
                self.assertEqual([("broken", None)], codes(check.compare(spoiled(anew, face, lost))))
                self.assertKept(check.compare(self.mesh.renumbered().reading()), "place")


class TestVerticesInOnePlace(unittest.TestCase):
    """A dome with an edge of no length: the angles beside it are rounding, and so are the soft normals that an
    application weighs by them."""

    def setUp(self):
        self.mesh = dome()
        self.near, self.moved = 45, 46  # inside it, the two ends of one edge
        self.mesh.points[self.moved] = self.mesh.points[self.near] + (1e-7, 0, 0)
        self.mesh.normals = self.mesh.shaded()
        self.check = SurfaceCheck(self.mesh.reading())

    def leant(self, *vertices, mesh=None):
        """The mesh, its normals 5 degrees off at *vertices*."""
        mesh = (mesh or self.mesh).copy()
        for face, normals in zip(mesh.faces, mesh.normals):
            for k, vertex in enumerate(face):
                if vertex in vertices:
                    normals[k] = leaning(normals[k], 5)
        return mesh

    def test_their_soft_normals_are_not_judged(self):
        for changed in (self.leant(self.near, self.moved), self.leant(self.near)):
            self.assertKept(changed.reading(), "number")
            self.assertKept(changed.renumbered().reading(), "place")
        for beside in (self.near - 1, self.moved + 1, self.near + 13):
            changed = self.leant(beside)
            for reading in (changed.reading(), changed.renumbered().reading()):
                report = self.check.compare(reading)
                self.assertEqual([("normals", None)], codes(report), beside)
                self.assertEqual(4, len(report.strays[0].faces))

    def assertKept(self, reading, matched):
        report = self.check.compare(reading)
        self.assertEqual(([], matched), (codes(report), report.matched), str(report))

    def test_those_an_author_set_are(self):
        """Locked, or of the mesh's own: no angle weighs in them."""
        reading = self.mesh.reading()
        for locked in (np.ones(reading.vertices.shape, dtype=bool), reading.vertices == self.near):
            check = SurfaceCheck(reading._replace(locked=locked))
            changed = self.leant(self.near).reading()
            self.assertEqual([("normals", None)], codes(check.compare(changed._replace(locked=locked))))
            self.assertEqual([], codes(check.compare(changed)))  # set no more, so they are what rounding made them
        self.assertEqual([], codes(check.compare(self.leant(self.moved).reading()._replace(locked=locked))))

    def test_what_else_they_carry_is(self):
        changed = self.mesh.copy()
        changed.values["ramp"] = [[(0, 0, 0) if v == self.near else c for v, c in zip(face, rows)]
                                  for face, rows in zip(changed.faces, changed.values["ramp"])]
        changed.normals[0] = changed.normals[0] * math.nan
        self.assertEqual([("broken", None), ("values", "ramp")], codes(self.check.compare(changed.reading())))
        lost = self.mesh.copy()
        face = next(n for n, corners in enumerate(lost.faces) if self.near in corners and self.moved not in corners)
        lost.normals[face] = lost.normals[face] * 0
        self.assertEqual([face], self.check.compare(lost.reading()).broken)

    def test_an_edge_that_is_short_and_no_more_is_judged(self):
        self.mesh.points[self.moved] = self.mesh.points[self.near] + (1e-4, 0, 0)
        check = SurfaceCheck(self.mesh.reading())
        self.assertEqual([("normals", None)], codes(check.compare(self.leant(self.near).reading())))

    def test_the_locks_go_with_the_corners(self):
        reading = self.mesh.reading()
        locked = reading.vertices == self.near
        whole = SurfaceReading.joined([reading, reading._replace(locked=locked)])
        self.assertEqual((0, locked.sum()), tuple(half.sum() for half in np.split(whole.locked, 2)))
        self.assertIsNone(SurfaceReading.joined([reading, reading]).locked)
        placed = reading._replace(locked=locked).placed(np.diag([-1, 1, 1, 1]))
        np.testing.assert_array_equal(placed.vertices == self.near, placed.locked)


class TestPartsOfAMesh(unittest.TestCase):
    """A roof, and two like small ones beside it, each turned and colored its own way."""

    @staticmethod
    def _small(at, turn=0, color=(1.0, 0.0, 0.0)):
        one = roof(2, 1)
        one.points = one.points @ turning(2, turn)[:3, :3].T + at
        one.normals = one.shaded()
        return one.colored("side", lambda p, n: color)

    def setUp(self):
        self.body = roof().colored("side", lambda p, n: (0.0, 1.0, 0.0))
        self.left, self.right = self._small((9, 0, 0), 20), self._small((0, 9, 0), 75, (0.0, 0.0, 1.0))
        self.check = SurfaceCheck(Mesh.joined(self.body, self.left, self.right).reading())

    def said(self, *parts, **limits):
        return self.check.compare(Mesh.joined(*parts).reading(), SurfaceLimits(**limits))

    def test_like_ones_that_trade_numbers_are_told_by_where_they_stand(self):
        """As a join does that takes them in another order: what each number was is another's now."""
        report = self.said(self.body, self.right, self.left)
        self.assertEqual(([], "place", True), (codes(report), report.matched, report.same))
        self.assertAlmostEqual(100, report.area)
        there = self._small((9, 0, 0), 20, (0.0, 0.0, 1.0)), self._small((0, 9, 0), 75)  # each the other's color
        self.assertEqual([("values", "side")], codes(self.said(self.body, *there)))
        report = self.said(self.body, *there[::-1])  # and by number each its own: no face shows what it did
        self.assertEqual([("values", "side")], codes(report))
        self.assertEqual([32, 33, 34, 35], report.strays[1].faces)
        for one, other in zip(there, (self.left, self.right)):
            one.values, one.normals = other.values, self.right.normals
        self.assertEqual([("normals", None)], codes(self.said(self.body, there[1], there[0])))

    def test_what_each_lost_of_its_marks(self):
        soft = self.left.copy()
        soft.hard = set()
        report = self.said(self.body, self.right, soft, normals=None)
        self.assertEqual([("lines", "hard")], codes(report))
        first = len(self.body.points)
        self.assertEqual([(first + 2, first + 3)], report.lines[0].lost)  # its fold
        self.assertEqual([], report.lines[0].new)
        # Beside one an edit moved, whose marks are told by its numbers.
        moved = self.body.copy()
        moved.points = moved.points + (0, 0, 7)
        self.assertEqual([], codes(self.said(moved, self.right, self.left)))
        moved.hard.discard((6, 7))
        self.assertEqual([(6, 7)], self.said(moved, self.right, self.left).lines[0].lost)

    def test_one_that_moved_is_judged_by_its_numbers(self):
        """An edit takes what a part carries along with it: that it stands elsewhere excuses nothing."""
        for spoil in ("side", "normals"):
            moved = self.right.copy()
            moved.points = moved.points + (0, 0, 2)
            self.assertEqual([], codes(self.said(self.body, self.left, moved)))
            if spoil == "side":
                moved.colored("side", lambda p, n: (0.0, 0.0, 0.0))
            else:
                moved.normals = [-face for face in moved.normals]
            for limits in ({}, {"new": None}, {"lines": None, "new": 100}):
                report = self.said(self.body, self.left, moved, **limits)
                wanted = ("values", "side") if spoil == "side" else ("normals", None)
                self.assertEqual(([wanted], "number"), (codes(report), report.matched))

    def test_one_that_moved_on_a_mesh_cut_anew_is_not_judged_and_that_is_told(self):
        moved = self.right.copy()
        moved.points = moved.points + (0, 0, 2)
        changed = Mesh.joined(self.body, self.left, moved).renumbered().reading()
        report = self.check.compare(changed, SurfaceLimits(new=None))
        self.assertEqual([], codes(report))
        self.assertEqual(2, len(report.new))
        self.assertLess(report.area, 95)


class TestLikeParts(unittest.TestCase):
    """Boxes, hard at every edge, each face of each with a color of its own. A box is ``(points, colors)``: where
    its eight vertices stand, and whose colors it wears."""

    BOX = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float) - 0.5
    QUADS = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    BODY, A, B = (BOX * 5, 0), (BOX + [9, 0, 0], 1), (BOX + [0, 9, 0], 2)

    @classmethod
    def mesh(cls, *boxes, order=None):
        """*order*: the boxes as their faces are listed, their vertices numbered as given."""
        order = list(range(len(boxes)) if order is None else order)
        faces = [tuple(v + 8 * box for v in quad) for box in order for quad in cls.QUADS]
        one = Mesh(np.concatenate([points for points, _ in boxes]), faces)
        one.hard = {edge for face in one.faces for edge in one.edges(face)}
        one.normals = one.shaded()
        worn = [(0.05 * face, 0.3 * boxes[box][1], 1.0) for box in order for face in range(6)]
        return one.colored("side", lambda p, n: worn[n]).reading()

    @staticmethod
    def turned(box, about=(0, 0, 0), by=((0, 1, 0), (-1, 0, 0), (0, 0, 1))):
        """*box* a quarter round, or gone where *by* takes it, its colors with it."""
        return (box[0] - about) @ np.array(by, dtype=float) + about, box[1]

    def test_joined_in_another_order_they_are_judged_where_they_stand(self):
        body, a, b = self.BODY, self.A, self.B
        traded, gone, both = ((a[0], b[1]), (b[0], a[1])), (body[0] + 50, 0), [*range(6, 18)]
        for label, was, now, order, off in (
            ("their own", (body, a, b), (body, b, a), None, []),
            ("each other's", (body, a, b), (body, *traded[::-1]), None, both),
            ("each other's, in the same order", (body, a, b), (body, *traded), None, both),
            ("their own, only the faces in another order", (body, a, b), (body, a, b), (0, 2, 1), []),
            ("each other's, only the faces so", (body, a, b), (body, *traded), (0, 2, 1), both),
            ("each other's, and nothing beside them", (a, b), traded[::-1], None, [*range(12)]),
            ("their own, the body gone elsewhere", (body, a, b), (gone, b, a), None, []),
            ("each other's, the body gone elsewhere", (body, a, b), (gone, *traded[::-1]), None, both),
        ):
            with self.subTest(label):
                report = SurfaceCheck(self.mesh(*was)).compare(self.mesh(*now, order=order))
                self.assertEqual([("values", "side")] if off else [], codes(report), str(report))
                self.assertEqual(off, [face for stray in report.strays for face in stray.faces])

    def test_one_turned_onto_itself_or_all_of_them_as_one_keep_their_colors(self):
        """Each vertex of a box turned a quarter stands where another of it did, and its colors are its own.
        Its normals read as turned, as those of any other shape do, unless nothing shows that it was."""
        over, half = np.diag([-1, 1, 1]), np.diag([-1, -1, 1])
        body, a, b = self.BODY, self.A, self.B
        pair = body, a, (a[0] - [18, 0, 0], 2)
        each = body, self.turned(a, (9, 0, 0)), self.turned(b, (0, 9, 0))
        for label, was, now in (
            ("a quarter", (a,), (self.turned(a, (9, 0, 0)),)),
            ("mirrored", (body,), (self.turned(body, by=over),)),
            ("each by itself, beside another", (body, a, b), each),
            ("all of them half round", pair, [self.turned(box, by=half) for box in pair]),
            ("all of them mirrored", pair, [self.turned(box, by=over) for box in pair]),
        ):
            with self.subTest(label):
                check, changed = SurfaceCheck(self.mesh(*was)), self.mesh(*now)
                report = check.compare(changed, SurfaceLimits(normals=None))
                self.assertEqual(([], "number"), (codes(report), report.matched), str(report))
                self.assertEqual([("normals", None)], codes(check.compare(changed)))
                bare = check.reading._replace(values={}), changed._replace(values={})
                report = SurfaceCheck(bare[0]).compare(bare[1])
                self.assertEqual("mirrored" not in label, report.ok, str(report))

    def test_one_turned_onto_itself_and_ruined(self):
        turned = self.mesh(self.BODY, self.turned(self.A, (9, 0, 0)), self.B)
        turned.values["side"][12:14] = 0
        report = SurfaceCheck(self.mesh(self.BODY, self.A, self.B)).compare(turned, SurfaceLimits(normals=None))
        self.assertEqual(([("values", "side")], [6]), (codes(report), report.strays[0].faces))


class TestLayersThatTouch(unittest.TestCase):
    """Two sheets at the very same place, back to back, each its own color."""

    def setUp(self):
        points, faces = grid(4, 4, lambda u, v: (u, v, 0))
        under = [tuple(v + len(points) for v in face[::-1]) for face in faces]
        self.mesh = Mesh(points + points, faces + under)
        self.mesh.colored("side", lambda p, n: (1.0, 0, 0) if n < len(faces) else (0, 0, 1.0))
        self.check = SurfaceCheck(self.mesh.reading())

    def test_each_is_held_to_its_own(self):
        report = self.check.compare(self.mesh.renumbered().reading())
        self.assertTrue(report.ok, str(report))
        self.assertEqual("place", report.matched)

    def test_colors_traded_are_found(self):
        self.mesh.values["side"].reverse()
        report = self.check.compare(self.mesh.renumbered().reading())
        self.assertEqual([("values", "side")], codes(report))
        self.assertEqual(1.0, report.strays[1].worst)

    def test_and_on_a_mesh_made_anew(self):
        points, faces = grid(8, 8, lambda u, v: (u, v, 0))
        finer = Mesh(points + points, faces + [tuple(v + len(points) for v in face[::-1]) for face in faces])
        finer.colored("side", lambda p, n: (1.0, 0, 0) if n < len(faces) else (0, 0, 1.0))
        self.assertTrue(self.check.compare(finer.reading()).ok)
        finer.values["side"].reverse()
        report = self.check.compare(finer.reading())
        self.assertEqual([("values", "side")], codes(report))
        self.assertEqual(1.0, report.strays[1].worst)

    def test_two_that_face_the_same_way_may_be_either(self):
        """The doubt is the mesh's: once renumbered, nothing says which of the two a corner was of."""
        half = len(self.mesh.faces) // 2
        self.mesh.faces[half:] = [face[::-1] for face in self.mesh.faces[half:]]
        self.mesh.normals = self.mesh.shaded()
        check = SurfaceCheck(self.mesh.reading())
        traded = self.mesh.copy()
        traded.values["side"].reverse()
        for mesh in (self.mesh, traded):
            report = check.compare(mesh.renumbered().reading())
            self.assertTrue(report.ok, str(report))
        self.assertEqual([("values", "side")], codes(check.compare(traded.reading())))  # its numbers do


class TestAMeshMadeAnew(unittest.TestCase):
    """Fewer or more vertices, as a reduction or a cut leaves: it can only come near."""

    def test_a_coarser_one_that_keeps_its_look(self):
        report = SurfaceCheck(dome().reading()).compare(dome(8, 8).reading())
        self.assertTrue(report.ok, str(report))
        self.assertEqual(("place", False), (report.matched, report.same))
        worst = {stray.name or stray.kind: stray.worst for stray in report.strays}
        self.assertGreater(worst["normals"], SurfaceLimits().normals)  # so the limits for the same would refuse it
        self.assertIn("other vertices", str(report))

    def test_what_it_lost(self):
        check = SurfaceCheck(dome().reading())
        faceted = dome(4, 4, high=6)
        faceted.hard = {edge for face in faceted.faces for edge in faceted.edges(face)}
        faceted.normals = faceted.shaded()
        report = SurfaceCheck(dome(24, 24, high=6).reading()).compare(faceted.reading())
        self.assertEqual([("normals", None)], codes(report))
        gray = dome(8, 8).colored("ramp", lambda p, n: (0.5, 0.5, 0.5))
        self.assertEqual([("values", "ramp")], codes(check.compare(gray.reading())))

    def test_one_with_nothing_left_is_reported(self):
        none = SurfaceReading(np.zeros((0, 3, 3)), np.zeros((0, 3), int), np.zeros(0, int), normals=np.zeros((0, 3, 3)))
        report = SurfaceCheck(dome().reading()).compare(none)
        self.assertFalse(report.ok, str(report))

    def test_a_border_between_colors_may_move_a_little(self):
        def split(across, at):
            mesh = Mesh(*grid(across, 4, lambda u, v: (u if abs(u - 0.5) > 1e-9 else at, v, 0)))
            return mesh.colored("side", lambda p, n: (float(n >= 2 * across),))

        check = SurfaceCheck(split(4, 0.5).reading())
        near, far = split(8, 0.506).reading(), split(8, 0.54).reading()
        self.assertTrue(check.compare(near).ok)
        self.assertEqual([("values", "side")], codes(check.compare(far)))
        self.assertEqual([("values", "side")], codes(check.compare(near, SurfaceLimits(moved=0.1))))
        self.assertTrue(check.compare(far, SurfaceLimits(moved=5)).ok)

    def test_a_color_that_crossed_the_border(self):
        """What a face has at its border is held to its own side of it, not to what stands as near."""
        red, blue, exact = (1.0, 0.0, 0.0), (0.0, 0.2, 1.0), SurfaceLimits(moved=0)

        def sheet(across, along):
            mesh = Mesh(*grid(across, along, lambda u, v: (4 * u, 2 * v, 0)))
            return mesh.colored("side", lambda p, n: red if n < across * along // 2 else blue)

        check, finer = SurfaceCheck(sheet(8, 4).reading()), sheet(16, 8)
        self.assertTrue(check.compare(finer.reading(), exact).ok)
        bled = finer.copy()
        for face in range(56, 64):
            bled.values["side"][face] = [blue if finer.points[v][0] == 2 else red for v in finer.faces[face]]
        self.assertEqual([("values", "side")], codes(check.compare(bled.reading(), exact)))
        painted = finer.copy()
        painted.values["side"][60] = [blue] * 4
        report = check.compare(painted.reading())
        self.assertEqual([("values", "side")], codes(report))
        self.assertEqual([60], report.strays[1].faces)
        self.assertEqual(1.0, report.strays[1].worst)

    def test_a_color_from_far_on_a_mesh_of_few_faces(self):
        """What a search comes by is not all as near as asked."""
        halves = Mesh(*grid(2, 1, lambda u, v: (4 * u, v, 0))).colored("side", lambda p, n: (float(n),))
        cut = Mesh(*grid(8, 1, lambda u, v: (4 * u, v, 0))).colored("side", lambda p, n: (float(n >= 4),))
        self.assertTrue(SurfaceCheck(halves.reading()).compare(cut.reading()).ok)
        cut.values["side"][1] = [(1.0,)] * 4
        report = SurfaceCheck(halves.reading()).compare(cut.reading())
        self.assertEqual([("values", "side")], codes(report))
        self.assertEqual([1], report.strays[-1].faces)

    def test_a_color_that_ends_within_a_face(self):
        """Between a corner that has none and one that has, there is none."""

        def sheet(across):
            mesh = Mesh(*grid(across, across, lambda u, v: (u, v, 0)))
            return mesh.colored("mask", lambda p, n: (math.nan if p[0] <= 0.5 and p[1] <= 0.5 else 1.0,))

        self.assertTrue(SurfaceCheck(sheet(1).reading()).compare(sheet(2).reading()).ok)

    def test_where_all_is_off_a_few_are_asked_twice(self):
        """The second look is dear: of a patch that it excuses nowhere it asks some, and tells of all."""
        mesh = dome(40, 40, 0.0)
        check, sheet = SurfaceCheck(mesh.reading()), mesh.renumbered()
        lifted = sheet.reading()._replace(points=sheet.reading().points + (0, 0, 0.004), lines={})
        ramp = lifted.values["ramp"]
        off = np.where(lifted.points[..., :1] < 2, 1 - ramp, ramp)
        ruined = lifted._replace(values={"ramp": off})
        asked, pin = [], SurfacePins.pin

        def counted(self, points, *args, keep=None, **options):
            asked.append(len(points) if keep else 0)
            return pin(self, points, *args, keep=keep, **options)

        with mock.patch.object(SurfacePins, "pin", counted):
            report = check.compare(ruined, SurfaceLimits(lines=None))
        self.assertEqual([("values", "ramp")], codes(report))
        truth = np.unique(lifted.of_face[(np.abs(off - ramp) > 0.08).any(axis=(1, 2))])
        self.assertLessEqual(set(truth.tolist()), set(report.strays[1].faces))
        self.assertLess(len(report.strays[1].faces), 1.1 * len(truth))
        self.assertLess(sum(asked), 1500)  # of some 4,500

    def test_where_the_few_are_excused_the_rest_is_asked(self):
        """A sheet on a sheet, each of its color: which is nearest is chance, and which it was the second
        look tells. So of a patch it excuses all are asked, whatever is ruined elsewhere on the mesh."""

        def sheets(across, ruined=()):
            parts = []
            for part, (at, wide) in enumerate(((0, across), (0, across), (3, 60))):
                points, faces = grid(wide, wide, lambda u, v: (at + 2 * u, 2 * v, 0))
                color = [(1, 0, 0), (0, 1, 0), (0, 0, 1)][part] if part not in ruined else (1, 1, 1)
                parts.append(Mesh(points, faces).colored("side", lambda _spot, _face, color=color: color))
            return Mesh.joined(*parts).reading()

        check = SurfaceCheck(sheets(17))
        report = check.compare(sheets(20))
        self.assertTrue(report.ok, str(report))
        report = check.compare(sheets(8, ruined=[2]))
        self.assertEqual([("values", "side")], codes(report))
        stray = next(stray for stray in report.strays if stray.name == "side")
        self.assertEqual(list(range(2 * 8**2, 2 * 8**2 + 60**2)), stray.faces)

    def test_a_color_that_slid_over_a_coarser_mesh(self):
        """A coarser face stands on many of the original's: each corner is held to the one it is at, not to
        any as near as the one its middle is at."""
        check, coarse = SurfaceCheck(dome(64, 64).reading()), dome(8, 8)
        limits = SurfaceLimits(values=0.03, normals=None)
        self.assertTrue(check.compare(coarse.reading(), limits).ok)
        slid = coarse.copy().colored("ramp", lambda p, n: (p[0] / 4 + 0.075, p[1] / 4, 0.5))
        report = check.compare(slid.reading(), limits)
        self.assertEqual([("values", "ramp")], codes(report))
        self.assertEqual(list(range(64)), next(s for s in report.strays if s.name == "ramp").faces)

    def test_marks_are_read_on_request_and_along_the_line(self):
        check = SurfaceCheck(roof().reading())
        finer = roof(16, 8)
        finer.hard.discard((10, 11))
        finer.hard |= {(20, 21), (21, 22)}  # the flat one, cut in two
        read = SurfaceLimits(remade_lines=0)
        self.assertEqual([], check.compare(finer.reading()).lines)
        self.assertTrue(check.compare(finer.reading(), read).ok, str(check.compare(finer.reading(), read)))
        shares = []
        for edge in ((72, 73), (73, 74)):  # half of an edge, then all of it
            finer.hard.discard(edge)
            report = check.compare(finer.reading(), read)
            self.assertEqual([("lines", "hard")], codes(report))
            self.assertEqual((1, 0), (len(report.lines[0].lost), len(report.lines[0].new)))
            shares.append(report.lines[0].lost_share)
        self.assertAlmostEqual(20, shares[1], places=5)
        self.assertLess(shares[0], 14)

    def test_marks_on_a_surface_that_moved_a_little(self):
        """A coarser copy cuts the corners of a curve, its marks with them."""

        def ridge(across):
            bend = lambda u, v: (4 * u, v, math.sin(math.pi * u) if v else 0.0)  # noqa: E731
            points, faces = grid(across, 1, bend)
            more = [(p[0], 2.0, p[2]) for p in points[1::2]]
            rows = len(points)
            back = [(2 * a + 1, 2 * a + 3, rows + a + 1, rows + a) for a in range(across)]
            return Mesh(points + more, faces + back, [(2 * a + 1, 2 * a + 3) for a in range(across)])

        report = SurfaceCheck(ridge(24).reading()).compare(ridge(12).reading(), SurfaceLimits(remade_lines=0))
        self.assertTrue(report.ok, str(report))
        self.assertEqual(1, len(report.lines))

    def test_a_hard_edge_cut_open_is_neither_lost_nor_new(self):
        """The fold taken apart: each half ends there, as a border."""
        mesh = roof()
        apart = mesh.copy()
        apart.points = np.concatenate([mesh.points, mesh.points[20:25]])
        apart.faces = [tuple(v + 25 if n >= 16 and 20 <= v < 25 else v for v in f) for n, f in enumerate(mesh.faces)]
        apart.hard = {(6, 7)}
        report = SurfaceCheck(mesh.reading()).compare(apart.reading())
        self.assertTrue(report.ok and report.same, str(report))
        self.assertTrue(SurfaceCheck(apart.reading()).compare(mesh.reading()).ok)


class TestMaterials(SurfaceTest):
    """Each side of the roof wears its own."""

    def setUp(self):
        super().setUp()
        self.mesh.materials = ["tile"] * 16 + ["wood"] * 16
        self.check = SurfaceCheck(self.mesh.reading())

    def test_which_each_face_wears_and_wore(self):
        def painted(mesh):
            mesh.materials[3] = mesh.materials[4] = "wood"

        for report in self.both(painted):
            self.assertEqual([("materials", None)], codes(report))
            said = "2 faces (6.2% of the surface) wear another material: wood, where the original has tile (face "
            self.assertIn(said, report.issues[0].message)
            self.assertIn("materials off", str(report))
        for report in self.both(lambda mesh: None):
            self.assertKept(report)
            self.assertIn("materials 0 off", str(report))

    def test_one_with_none(self):
        def bare(mesh):
            mesh.materials[20] = ""

        for report in self.both(bare):
            self.assertIn("wears another material: none, where the original has wood", report.issues[0].message)
        check = SurfaceCheck(self.mesh.reading()._replace(materials=None))
        self.assertKept(check.compare(self.mesh.reading()))
        report = self.check.compare(self.mesh.reading()._replace(materials=None))
        self.assertEqual([("missing", "materials")], codes(report))

    def test_its_limit_is_how_much_of_the_surface(self):
        changed = self.mesh.copy()
        changed.materials[3] = "wood"
        for limits, told in (({"materials": 2}, 1), ({"materials": 4}, 0), ({"materials": None}, 0), ({"faces": 1}, 0)):
            self.assertEqual(told, len(self.check.compare(changed.reading(), SurfaceLimits(**limits)).issues), limits)
        report = self.check.compare(changed.reading(), SurfaceLimits(materials=4))
        self.assertEqual(["surface.materials"], [issue.code for issue in report.let_through])
        gone = self.mesh.reading()._replace(materials=None)
        self.assertKept(self.check.compare(gone, SurfaceLimits(materials=None)))

    def test_a_border_between_two_on_a_mesh_made_anew(self):
        def sheet(across, at):
            mesh = Mesh(*grid(across, 4, lambda u, v: (4 * u, 4 * v, 0)))
            mesh.materials = ["tile" if mesh.points[f[0]][0] < at - 1e-6 else "wood" for f in mesh.faces]
            return mesh.reading()

        check = SurfaceCheck(sheet(8, 2))
        self.assertKept(check.compare(sheet(12, 2)), "place")
        self.assertEqual([("materials", None)], codes(check.compare(sheet(12, 3))))

    def test_several_read_as_one(self):
        plain = self.mesh.reading()
        many, faces = len(self.mesh.points), len(self.mesh.faces)
        other = plain._replace(vertices=plain.vertices + many, of_face=plain.of_face + faces, lines={}, materials=None)
        whole = SurfaceReading.joined([plain, other])
        self.assertEqual([*plain.materials, *[""] * len(plain.points)], list(whole.materials))
        self.assertIsNone(SurfaceReading.joined([other, other]).materials)


class TestLimits(SurfaceTest):
    def setUp(self):
        super().setUp()
        self.changed = self.mesh.copy()
        for face in (4, 5, 6):
            self.changed.normals[face] = np.array([leaning(n, 8) for n in self.changed.normals[face]])
        self.changed.values["side"][9] = [(1.0, 0.3, 0.0)] * 4
        self.changed.hard.discard((6, 7))
        self.reading = self.changed.reading()

    def said(self, **limits):
        return codes(self.check.compare(self.reading, SurfaceLimits(**limits)))

    def test_none_leaves_one_unread_and_a_limit_is_how_far(self):
        every = [("normals", None), ("values", "side"), ("lines", "hard")]
        self.assertEqual(every, self.said())
        self.assertEqual(every[1:], self.said(normals=None))
        self.assertEqual(every[1:], self.said(normals=9))
        self.assertEqual(every[::2], self.said(values=None))
        self.assertEqual(every[::2], self.said(values=0.31))
        self.assertEqual(every[:2], self.said(lines=None))
        self.assertEqual(every[:2], self.said(lines=25))
        self.assertEqual(every, self.said(lines=5))
        unread = self.check.compare(self.reading, SurfaceLimits(normals=None, values=None, lines=None))
        self.assertEqual(([], []), (unread.strays, unread.lines))
        read = self.check.compare(self.reading, SurfaceLimits(normals=math.inf, values=math.inf, lines=math.inf))
        self.assertTrue(read.ok)
        self.assertEqual(3, len(read.strays))

    def test_a_limit_of_its_own_for_a_value(self):
        self.assertEqual([("normals", None), ("lines", "hard")], self.said(values={"side": 0.5}))
        self.assertIn(("values", "side"), self.said(values={"ramp": 0.5}))
        self.assertEqual([("normals", None), ("lines", "hard")], self.said(values={"side": None}))

    def test_how_much_may_lie_past_it(self):
        self.assertEqual([("normals", None)], self.said(faces=1, lines=None))
        self.assertEqual([], self.said(faces=3, lines=None))
        self.assertEqual([("normals", None)], self.said(share=5, lines=None))
        self.assertEqual([], self.said(share=10, lines=None))
        report = self.check.compare(self.reading, SurfaceLimits(faces=1, lines=25))
        self.assertEqual(["surface.values", "surface.lines"], [issue.code for issue in report.let_through])
        self.assertIn("2 let through", str(report))
        self.assertIn("let through: side: 1 face (3.1% of the surface) otherwise", str(report))
        self.assertEqual([4, 5, 6], report.strays[0].faces)

    def test_how_far_a_corner_may_stand_from_the_original(self):
        lifted = self.mesh.renumbered().reading()
        lifted = lifted._replace(points=lifted.points + (0, 0, 0.05), lines={"hard": lifted.lines["hard"]})
        self.assertNotIn("new", dict(codes(self.check.compare(lifted))))
        self.assertIn("unmatched", dict(codes(self.check.compare(lifted, SurfaceLimits(reach=0.2)))))

    def test_what_is_no_limit(self):
        for wrong in (
            {"normals": -1},
            {"materials": -1},
            {"values": {"side": -1}},
            {"faces": None},
            {"reach": math.nan},
        ):
            with self.assertRaises(ValueError, msg=str(wrong)):
                self.said(**wrong)
        with self.assertRaises(ValueError):
            self.check.compare(self.reading, 5)

    def test_the_report_in_words(self):
        text = str(self.check.compare(self.reading))
        self.assertIn("surface: matched by number; normals 8 off; side 0.3 off; ramp 0 off: 3 faults", text)
        self.assertIn("3 faces (9.4% of the surface) shaded otherwise: a normal leans up to 8 degrees, past 1 (", text)
        self.assertIn("1 edge is hard no more (20% of the marked length; first 6-7).", text)


class TestTheReading(SurfaceTest):
    def test_placed_as_an_application_draws_it(self):
        """A mesh under a transform, and the same with the transform frozen into it."""
        for scale in ((1, 1, 1), (2, 0.5, 1), (-1, 1, 1), (-3, 1, 0.5)):
            matrix = turning(1, 25) @ np.diag([*scale, 1.0])
            matrix[:3, 3] = 5, -2, 1
            frozen = self.mesh.copy()
            frozen.points = self.mesh.points @ matrix[:3, :3].T + matrix[:3, 3]
            if np.prod(scale) < 0:
                frozen.faces = [face[::-1] for face in frozen.faces]
                frozen.values = {name: [face[::-1] for face in rows] for name, rows in frozen.values.items()}
            inverse = np.linalg.inv(matrix[:3, :3])
            way = -1 if np.prod(scale) < 0 else 1
            frozen.normals = [rows[::way] @ inverse for rows in self.mesh.normals]
            frozen.normals = [rows / np.linalg.norm(rows, axis=1, keepdims=True) for rows in frozen.normals]
            placed = SurfaceCheck(self.mesh.reading().placed(matrix))
            for mesh in (frozen, frozen.renumbered()):
                report = placed.compare(mesh.reading())
                self.assertTrue(report.ok, f"{scale}: {report}")
                self.assertLess(report.strays[0].worst, 1e-4)

    def test_placed_flat(self):
        placed = self.mesh.reading().placed(np.diag([1.0, 1.0, 0.0, 1.0]))
        np.testing.assert_allclose(np.abs(placed.normals[..., 2]), 1, atol=1e-12)

    def test_joined(self):
        plain = roof().reading()
        many, faces = len(self.mesh.points), len(self.mesh.faces)
        other = plain._replace(
            points=plain.points + (9, 0, 0),
            vertices=plain.vertices + many,
            of_face=plain.of_face + faces,
            lines={"hard": plain.lines["hard"] + many},
            values={"side": np.ones((len(plain.points), 3, 4))},
        )
        whole = SurfaceReading.joined([self.mesh.reading(), other])
        half = len(plain.points)
        self.assertEqual(2 * half, len(whole.points))
        self.assertTrue((whole.values["side"][:half, :, 3] == 1).all())
        self.assertTrue(np.isnan(whole.values["ramp"][half:]).all())
        self.assertEqual(10, len(whole.lines["hard"]))
        self.assertTrue(SurfaceCheck(whole).compare(whole).ok)
        # Of the whole, one half alone is where it was; the other is no longer there, which shape checks tell.
        self.assertTrue(SurfaceCheck(whole).compare(self.mesh.reading(), SurfaceLimits(lines=None)).ok)
        self.assertEqual([("unmatched", None)], codes(self.check.compare(SurfaceReading.joined([]))))
        with self.assertRaises(ValueError):
            SurfaceReading.joined([whole, other._replace(values={"side": np.ones((half, 3, 2))})])

    def test_what_is_no_surface(self):
        reading = self.mesh.reading()
        for wrong in (
            reading._replace(points=reading.points * 0),
            reading._replace(normals=reading.normals[1:]),
            reading._replace(values={"side": np.ones((3, 3, 3))}),
        ):
            with self.assertRaises(ValueError):
                SurfaceCheck(wrong)
        with self.assertRaises(ValueError):
            self.check.compare(reading._replace(values={"side": np.ones((len(reading.points), 3, 1))}))

    def test_a_value_from_elsewhere_rides_along(self):
        heat = np.sin(self.mesh.reading().points.sum(axis=2, keepdims=True))
        check = SurfaceCheck(self.mesh.reading()._replace(values={"heat": heat}))
        self.assertTrue(check.compare(self.mesh.reading()._replace(values={"heat": heat + 0.004})).ok)
        report = check.compare(self.mesh.reading()._replace(values={"heat": heat + 0.4}))
        self.assertEqual([("values", "heat")], codes(report))

    def test_the_public_names(self):
        for name in ("SurfaceCheck", "SurfaceReading", "SurfaceLimits", "SurfaceReport", "SurfaceStray", "SurfaceLines"):
            self.assertEqual(name, getattr(ptk, name).__name__)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/python
# coding=utf-8
"""What makes two meshes one, over a host of plain arrays.

A host library's ``GeometryMatcher`` is this class bound to its scene; how that host
reads a mesh is its own suite's. Added: 2026-12-23
"""

import math
import unittest
from unittest import mock

import numpy as np

from pythontk.core_utils.engines.instancing.geometry_matcher import (
    GeometryMatcherBase,
    GeometryMatcherHost,
    PureGeometryMatcherHost,
)
from pythontk.geo_utils.pointcloud import PointCloud

from conftest import BaseTestCase


def turn(degrees, axis=(0, 0, 1), at=(0, 0, 0)):
    """Rows that turn about *axis* (Rodrigues) and then move to *at*."""
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = math.radians(degrees)
    linear = np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross
    rows = np.eye(4)
    rows[:3, :3], rows[3, :3] = linear.T, at
    return rows


def moved(points, rows):
    return np.asarray(points, float) @ rows[:3, :3] + rows[3, :3]


class Mesh:
    """Points, the quads that join them, what the corners carry (*normals*: one for all, or
    one each) and what else it *held*."""

    def __init__(self, points, faces, uvs=None, normals=None, held=None):
        self.points = np.asarray(points, float)
        self.faces = np.asarray(faces)
        self.uvs = uvs or {}
        self.normals = normals
        self.held = held or {}

    def edited(self, points):
        return Mesh(points, self.faces, self.uvs, self.normals, self.held)


BOX_FACES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]


def box(width=1.0, height=2.0, depth=3.0, **corners):
    """A box with one corner pulled, so that one turn alone lays a copy on it."""
    points = [[x * width, y * height, z * depth] for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    points[0] = [-0.3, -0.2, -0.1]
    return Mesh(points, BOX_FACES, **corners)


class Node:
    """A node of a plain scene: a mesh, another thing drawn (its *kind*) or none, what each
    face of the mesh wears (in turn, the last beyond them), a place in its parent, children."""

    def __init__(
        self, name, mesh=None, rows=None, materials=("gray",), children=(), kind=None
    ):
        self.name, self.mesh, self.materials = name, mesh, materials
        self.kind = "mesh" if mesh else kind
        self.rows = np.eye(4) if rows is None else rows
        self.parent = None
        self.children = []
        for child in children:
            child.parent = self
            self.children.append(child)

    def __repr__(self):
        return self.name


class ArrayHost(PureGeometryMatcherHost):
    """The matcher's host over :class:`Node`; it notes what it is asked to read."""

    def __init__(self):
        self.read = []
        self.any_size = []

    def mesh(self, node):
        return node.mesh if node.mesh and len(node.mesh.points) else None

    def kind(self, node):
        return node.kind

    def counts(self, mesh):
        self.read.append(("counts", mesh))
        return len(mesh.points), len(mesh.points) + len(mesh.faces) - 2, len(mesh.faces)

    def points(self, mesh):
        self.read.append(("points", mesh))
        return mesh.points

    def world_points(self, node, mesh):
        return moved(mesh.points, node.rows)

    def corner_normals(self, mesh):
        self.read.append(("normals", mesh))
        if mesh.normals is not None:
            normals = np.asarray(mesh.normals, float)
            return np.array(np.broadcast_to(normals, (mesh.faces.size, 3)))
        a, b, c = (mesh.points[mesh.faces[:, i]] for i in range(3))
        return np.repeat(np.cross(b - a, c - a), mesh.faces.shape[1], 0)

    def uv_sets(self, mesh):
        return list(mesh.uvs)

    def uvs(self, mesh, name):
        self.read.append((f"uvs {name}", mesh))
        return np.asarray(mesh.uvs[name], float)

    def materials(self, node, mesh):
        return node.materials

    def faces(self, mesh):
        self.read.append(("faces", mesh))
        return np.full(len(mesh.faces), mesh.faces.shape[1]), mesh.faces.ravel()

    def face_materials(self, node, mesh):
        self.read.append(("face materials", mesh))
        worn = [*node.materials, *node.materials[-1:] * len(mesh.faces)]
        return np.array(worn[: len(mesh.faces)], dtype=str)

    def carried(self, node, mesh):
        self.read.append(("carried", mesh))
        return mesh.held

    def signature_points(self, node, points, any_size):
        self.any_size.append(any_size)
        return super().signature_points(node, points, any_size)

    def children(self, node):
        return node.children

    def offset(self, node):
        return node.rows[3, :3]

    def local_rows(self, node):
        return node.rows


class _MatcherCase(BaseTestCase):
    def matcher(self, **settings):
        self.host = ArrayHost()

        class Matcher(GeometryMatcherBase):
            HOST = self.host

        return Matcher(**settings)


class TestTwoMeshes(_MatcherCase):
    def test_a_copy_lies_on_its_twin_as_it_is(self):
        a, b = Node("a", box()), Node("b", box(), turn(30, at=(5, 0, 0)))
        self.assertEqual(self.matcher().are_meshes_identical(a, b), (True, None))

    def test_a_copy_turned_in_its_points_is_laid_on_by_the_transform(self):
        rows = turn(40, axis=(1, 2, 0.5), at=(0.4, 0, 1))
        a = Node("a", box())
        b = Node("b", a.mesh.edited(moved(a.mesh.points, rows)))
        same, transform = self.matcher().are_meshes_identical(a, b)
        self.assertTrue(same)
        np.testing.assert_allclose(moved(a.mesh.points, transform), b.mesh.points, atol=1e-6)

    def test_another_size_matches_where_any_size_does(self):
        a, b = Node("a", box()), Node("b", box().edited(box().points * 0.5))
        self.assertFalse(self.matcher().are_meshes_identical(a, b)[0])
        same, transform = self.matcher(scale_tolerance=1.0).are_meshes_identical(a, b)
        self.assertTrue(same)
        np.testing.assert_allclose(moved(a.mesh.points, transform), b.mesh.points, atol=1e-6)

    def test_points_that_agree_and_shade_the_other_way_do_not_match(self):
        a = Node("a", Mesh(box().points, BOX_FACES, normals=(0, 1, 0)))
        b = Node("b", Mesh(box().points, BOX_FACES, normals=(0, -1, 0)))
        self.assertFalse(self.matcher().are_meshes_identical(a, b)[0])

    def test_a_normal_set_by_hand_at_one_corner_is_another_look(self):
        """The mean of all the vertices' was asked, and one corner in 24 was lost. Fixed:
        2026-12-24"""
        host = ArrayHost()
        own = host.corner_normals(box())
        by_hand = own / np.linalg.norm(own, axis=1, keepdims=True)
        by_hand[5] = (0.6, 0.6, 0.6)
        a, b = Node("a", box()), Node("b", box(normals=by_hand))
        self.assertFalse(self.matcher().are_meshes_identical(a, b)[0])
        self.assertTrue(self.matcher().are_meshes_identical(b, Node("c", b.mesh))[0])

    def test_a_face_of_no_width_has_no_say_in_the_shading(self):
        """Its normal is what the rounding left of it, and so is the one it shares with the
        faces it is smooth with: true copies out of CAD were "shaded otherwise". A real
        difference beside it is still one. Fixed: 2026-12-26"""
        faces = np.array([*BOX_FACES, [0, 0, 1, 1]])
        flat = ArrayHost().corner_normals(box())
        flat = np.r_[flat / np.linalg.norm(flat, axis=1, keepdims=True), np.zeros((4, 3))]
        thin = np.arange(24, 28)
        beside = np.flatnonzero(np.isin(faces.ravel()[:24], (0, 1)))
        here, there = (0.6, 0, 0.8), (0, -1, 0)

        def shaded(noise, smooth=(), at=None, points=box().points):
            """The box with its thin face's normals *noise*, as the corners *smooth* with
            it have them; one other corner, *at*, set by hand."""
            normals = flat.copy()
            normals[thin] = normals[list(smooth)] = noise
            if at is not None:
                normals[at] = (0.6, 0.8, 0)
            return Node("n", Mesh(points, faces, normals=normals))

        def same(one, other):
            return self.matcher().are_meshes_identical(one, other)[0]

        far = np.flatnonzero(faces.ravel() == 7)[0]
        for smooth in ((), beside, beside[:2]):
            self.assertTrue(same(shaded(here, smooth), shaded(there, smooth)))
            self.assertFalse(same(shaded(here, smooth), shaded(there, smooth, at=far)))
            # Nor in how a copy that stands elsewhere in its frame is found to lie.
            moved = box().points + (9, 0, 0)
            self.assertTrue(same(shaded(here, smooth), shaded(there, smooth, points=moved)))
        # A hard corner of a wide face at the thin one's end.
        self.assertFalse(same(shaded(here, beside[:2]), shaded(there, beside[:2], at=beside[3])))
        # Ten times as wide as the tolerance, it has a look of its own.
        faces = np.array([*BOX_FACES, [0, 8, 9, 1]])
        points = np.r_[box().points, box().points[:2] + (0, 0.01, 0)]
        self.assertFalse(same(shaded(here, points=points), shaded(there, points=points)))
        # So has a narrow one, but where the points are off by enough to turn it.
        points[8:, 1] = points[:2, 1] + 0.0005
        self.assertFalse(same(shaded(here, points=points), shaded(there, points=points)))
        off = points + np.where(np.arange(10) < 8, 0, 0.0001)[:, None]
        self.assertTrue(same(shaded(here, points=points), shaded(there, points=off)))

    def test_a_small_mesh_shades_as_it_does(self):
        """All its faces are narrower than the tolerance, a bolt's in meters. Added:
        2026-12-26"""
        small = box(0.0002, 0.0002, 0.0002)
        small.points[0] = 0
        flat = ArrayHost().corner_normals(box(1, 1, 1))
        flat /= np.linalg.norm(flat, axis=1, keepdims=True)
        smooth = small.points - small.points.mean(axis=0)
        smooth = (smooth / np.linalg.norm(smooth, axis=1, keepdims=True))[small.faces.ravel()]
        one, other = (Node("n", Mesh(small.points, BOX_FACES, normals=n)) for n in (flat, smooth))
        self.assertFalse(self.matcher().are_meshes_identical(one, other)[0])
        self.assertTrue(self.matcher().are_meshes_identical(one, one)[0])
        # Its normals tell a fine plate from its flipped twin.
        x, z = np.meshgrid(np.arange(12) * 0.0008, np.arange(8) * 0.0008, indexing="ij")
        points = np.c_[x.ravel(), np.zeros(96), z.ravel()]
        at = np.arange(96).reshape(12, 8)
        around = at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]
        plate = Mesh(points, np.stack(around, axis=-1).reshape(-1, 4), normals=(0, 1, 0))
        half = turn(180, axis=(1, 0, 0))
        order = np.random.default_rng(3).permutation(96)
        twin = Mesh(moved(points, half)[order], np.argsort(order)[plate.faces], normals=(0, -1, 0))
        same, rows = self.matcher().are_meshes_identical(Node("a", plate), Node("b", twin))
        self.assertTrue(same)
        self.assertLess(rows[1, 1], 0)

    def test_the_same_points_joined_otherwise_are_another_mesh(self):
        """A hole at another face, a box open at another side: as many of everything. Fixed:
        2026-12-24"""
        a, b = (Mesh(box().points, BOX_FACES[:at] + BOX_FACES[at + 1:]) for at in (1, 4))
        up = dict(normals=(0, 0, 1))
        flat = Mesh(a.points, a.faces, **up), Mesh(b.points, b.faces, **up)
        for one, other in ((a, b), flat):
            one, other = Node("a", one), Node("b", other)
            self.assertFalse(self.matcher().are_meshes_identical(one, other)[0])

    def test_faces_numbered_otherwise_are_the_same(self):
        rows = turn(40, axis=(1, 2, 0.5), at=(0.4, 0, 1))
        uvs = np.random.default_rng(1).random((24, 2))
        looks = ArrayHost().corner_normals(box())
        a = Node("a", box(uvs={"map1": uvs}, normals=looks))
        at = np.array([(4 * face + (corner + 2) % 4) for face in (5, 0, 1, 2, 3, 4)
                       for corner in range(4)])
        mesh = Mesh(moved(box().points, rows), a.mesh.faces.ravel()[at].reshape(-1, 4),
                    uvs={"map1": uvs[at]}, normals=looks[at] @ rows[:3, :3])
        matcher = self.matcher()
        self.assertTrue(matcher.are_meshes_identical(a, Node("b", mesh))[0])
        mesh.uvs["map1"][9] += 0.1
        matcher.clear_cache()
        self.assertFalse(matcher.are_meshes_identical(a, Node("b", mesh))[0])

    def test_uvs_speak_unless_told_not_to(self):
        def uvs(last=(1, 0)):
            return [[0, 0]] * 23 + [last]

        a = Node("a", box(uvs={"map1": uvs()}))
        moved_uv = Node("b", box(uvs={"map1": uvs((1, 0.5))}))
        renamed = Node("c", box(uvs={"other": uvs()}))
        for b in (moved_uv, renamed):
            self.assertFalse(self.matcher().are_meshes_identical(a, b)[0], b)
            self.assertTrue(self.matcher(check_uvs=False).are_meshes_identical(a, b)[0], b)
        self.assertTrue(self.matcher(uv_tolerance=0.6).are_meshes_identical(a, moved_uv)[0])

    def test_of_several_sets_the_one_a_texture_reads_is_the_same(self):
        one, two = np.random.default_rng(1).random((2, 24, 2))
        a = Node("a", box(uvs={"map1": one, "light": two}))
        nothing = np.full((24, 2), np.nan)
        for uvs, same in (
            ({"map1": one, "light": two}, True),
            ({"map1": one, "light": two, "spare": nothing}, True),  # maps nothing
            ({"light": two, "map1": one}, False),  # read by default
            ({"map1": two, "light": one}, False),
            ({"map1": one, "light": np.r_[nothing[:4], two[4:]]}, False),
        ):
            found = self.matcher().are_meshes_identical(a, Node("b", box(uvs=uvs)))
            self.assertEqual(found, (same, None), [*uvs])

    def test_faces_that_coincide_are_paired_one_to_one(self):
        """Two of a doubled face's, or of those with no area at one place, found the one
        twin, and no copy numbered otherwise was one. Fixed: 2026-12-25"""
        rows = turn(40, axis=(1, 2, 0.5), at=(0.4, 0, 1))
        flat = [[0, 0, 1, 1], [0, 0, 1, 1], [6, 6, 6, 6]] + [[7, 7, 7, 7]] * 9
        small = [[8, 9, 11, 10]]  # within another face, about its middle
        points = np.r_[box().points, box().points[4:] * (1, 0.5, 0.5) + (0, 0.5, 0.75)]
        for more in ([BOX_FACES[3]], [BOX_FACES[3][::-1]], flat, [*flat, *BOX_FACES], small):
            faces = np.array(BOX_FACES + more)
            count = len(faces)
            uvs = np.random.default_rng(1).random((count, 1, 2)).repeat(4, axis=1)
            a = Mesh(points, faces, {"map1": np.zeros((4 * count, 2))}, (0, 0, 1))
            a.uvs["map1"] = uvs.reshape(-1, 2)
            places = [tuple(sorted(face)) for face in faces.tolist()]
            # The last first; those that coincide keep their order.
            order = np.array(sorted(range(count), key=lambda i: (-places.index(places[i]), i)))
            other = Mesh(moved(points, rows), faces[order], {"map1": uvs[order].reshape(-1, 2)},
                         rows[2, :3])
            same, transform = self.matcher().are_meshes_identical(Node("a", a), Node("b", other))
            self.assertTrue(same, more)
            np.testing.assert_allclose(moved(points, transform), other.points, atol=1e-6)
            faces = faces.copy()
            faces[-1] = BOX_FACES[0]  # another one doubled
            changed = Mesh(other.points, faces[order], other.uvs, other.normals)
            matcher = self.matcher(check_uvs=False)
            self.assertFalse(matcher.are_meshes_identical(Node("a", a), Node("c", changed))[0])

    def test_a_symmetric_body_lies_as_its_texture_says(self):
        """Numbered otherwise (a part of a mesh taken apart), it lies on its twin in many
        ways, and few of them have each face on one that reads the same.
        Added: 2026-12-25"""
        sides = 20
        around = np.arange(sides) * 2 * np.pi / sides
        ring = np.c_[np.cos(around), np.sin(around)]
        barrel = np.r_[np.c_[ring, np.zeros(sides)], np.c_[ring, np.full(sides, 3.0)]]
        after = np.roll(np.arange(sides), -1)
        staves = np.c_[np.arange(sides), after, sides + after, sides + np.arange(sides)]
        cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        bodies = {
            "a wrapped barrel": (barrel, staves, square / (sides, 1) + ring[:, None]),
            "a tiled barrel": (barrel, staves, np.repeat(square[None], sides, 0)),
            "a box of one picture": (cube, BOX_FACES, np.repeat(square[None], 6, 0)),
            "a box with a label": (cube, BOX_FACES, np.array([square + 2, *[square] * 5])),
        }
        random = np.random.default_rng(3)
        for name, (points, faces, uvs) in bodies.items():
            for rows in (np.eye(4), turn(40, axis=(1, 2, 0.5), at=(0.4, 0, 1))):
                with self.subTest(name, turned=rows[0, 0] < 1):
                    faces, uvs = np.array(faces), np.array(uvs)
                    number, order = map(random.permutation, (len(points), len(faces)))
                    again = np.argsort(number)[faces][order]
                    a = Mesh(points, faces, {"map1": uvs.reshape(-1, 2)})
                    b = Mesh(moved(points, rows)[number], again, {"map1": uvs[order].reshape(-1, 2)})
                    same, laid = self.matcher().are_meshes_identical(Node("a", a), Node("b", b))
                    self.assertTrue(same)
                    laid = moved(points, np.eye(4) if laid is None else laid)
                    one = np.c_[laid[faces.ravel()], a.uvs["map1"]]
                    other = np.c_[b.points[again.ravel()], b.uvs["map1"]]
                    for of, to in ((one, other), (other, one)):
                        self.assertLess(PointCloud.nn_query(of, to)[0].max(), 1e-6)

    def test_a_node_with_no_mesh_matches_nothing(self):
        empty = Node("empty")
        self.assertEqual(
            self.matcher().are_meshes_identical(Node("a", box()), empty), (False, None)
        )
        self.assertFalse(
            self.matcher().are_meshes_identical_with_transform(empty, empty, None)
        )


class TestWhatAloneKeepsTwoApart(_MatcherCase):
    """Two of one shape were kept apart by their UVs or their shading and nothing said so.
    Added: 2026-12-25"""

    def test_the_uvs_or_the_shading_alone(self):
        near = ArrayHost().corner_normals(box())
        near = near / np.linalg.norm(near, axis=1, keepdims=True)
        near[5] = near[5] @ turn(11, axis=(1, 1, 1))[:3, :3]
        a = Node("a", box(uvs={"map1": np.zeros((24, 2))}))
        uvs = {"map1": np.ones((24, 2))}
        for word, b in {
            "UVs": box(uvs=uvs),
            "shading": box(uvs=a.mesh.uvs, normals=near),
            None: box(uvs=uvs, normals=near),  # both do
        }.items():
            for whole in (False, True):
                pair = a, Node("b", b)
                pair = [Node("unit", children=[n]) for n in pair] if whole else pair
                self.assertEqual(self.matcher().kept_apart_by(*pair, whole=whole), word)
        both = Node("b", box(uvs=uvs, normals=near))
        self.assertEqual(self.matcher(check_uvs=False).kept_apart_by(a, both), "shading")

    def test_nothing_alone_does_where_something_else_does_too(self):
        a = Node("a", box(uvs={"map1": np.zeros((24, 2))}))
        for more in (dict(materials=("red",)), dict(mesh=box(3)), dict(mesh=box(held={"x": 1}))):
            b = Node("b", **{"mesh": box(), **more})
            b.mesh.uvs = {"map1": np.ones((24, 2))}
            matcher = self.matcher()
            self.assertIsNone(matcher.kept_apart_by(a, b), more)
            self.assertEqual(matcher.differences, {})


class TestWhatTheFacesWear(_MatcherCase):
    """The same materials on other faces are another look: the copy would take the
    prototype's. Fixed: 2026-12-24"""

    RED_LID = ("red", "gray", "gray")
    RED_SIDE = ("gray", "red", "gray")

    def test_the_same_materials_on_other_faces_do_not_match(self):
        a, twin = (Node(n, box(), materials=self.RED_LID) for n in "ab")
        other = Node("c", box(), materials=self.RED_SIDE)
        matcher = self.matcher()
        self.assertEqual(*map(matcher.get_mesh_signature, (a, other)))  # so it is compared
        self.assertEqual(matcher.are_meshes_identical(a, twin), (True, None))
        self.assertEqual(matcher.are_meshes_identical(a, other), (False, None))
        self.assertTrue(
            self.matcher(require_same_material=False).are_meshes_identical(a, other)[0]
        )

    def test_a_face_is_told_by_its_place_not_its_number(self):
        a = Node("a", box(), materials=self.RED_LID)
        rows = turn(40, axis=(1, 2, 0.5), at=(0.4, 0, 1))
        for place in (np.eye(4), rows):
            order = [5, 0, 1, 2, 3, 4]
            mesh = Mesh(moved(box().points, place), [BOX_FACES[i] for i in order])
            same = Node("same", mesh, materials=("gray", "red", "gray"))
            other = Node("other", mesh, materials=self.RED_LID)
            self.assertTrue(self.matcher().are_meshes_identical(a, same)[0])
            self.assertFalse(self.matcher().are_meshes_identical(a, other)[0])

    def test_a_symmetric_body_lies_as_its_materials_say(self):
        """With no UVs to go by, one with a side in another material, numbered from
        another side, was "own materials". Fixed: 2026-12-26"""
        sides = 12
        around = np.arange(sides) * 2 * np.pi / sides
        ring = np.c_[np.cos(around), np.sin(around)]
        tube = np.r_[np.c_[ring, np.zeros(sides)], np.c_[ring, np.full(sides, 3.0)]]
        after = np.roll(np.arange(sides), -1)
        staves = np.c_[np.arange(sides), after, sides + after, sides + np.arange(sides)]

        def body(roll, red, uvs=None, rows=np.eye(4)):
            """The tube built from the side *roll*, the sides *red* as it stands."""
            order = (np.arange(sides) + roll) % sides
            points = moved(tube[np.r_[order, order + sides]], rows)
            worn = ["red" if side in red else "blue" for side in order]
            return Node("body", Mesh(points, staves, uvs), materials=worn)

        first = body(0, (0, 1, 2))
        for rows in (np.eye(4), turn(40, axis=(1, 2, 0.5), at=(0.4, 0, 1))):
            for roll in (1, 3, 6):
                other = body(roll, (0, 1, 2), rows=rows)
                same, laid = self.matcher().are_meshes_identical(first, other)
                self.assertTrue(same, roll)
                laid = moved(tube, np.eye(4) if laid is None else laid)
                middles = [
                    points[staves][np.array(node.materials) == "red"].mean(axis=(0, 1))
                    for points, node in ((laid, first), (other.mesh.points, other))
                ]
                np.testing.assert_allclose(*middles, atol=1e-6)
        # As many red sides, in other places; and the UVs still have their say.
        for other in (body(3, (0, 1, 6)), body(3, (0, 2, 4))):
            self.assertFalse(self.matcher().are_meshes_identical(first, other)[0])
        marked = np.zeros((4 * sides, 2))
        marked[:4] = 1
        one, other = (body(r, (0, 1, 2), {"map1": marked}) for r in (0, 3))
        self.assertFalse(self.matcher().are_meshes_identical(one, other)[0])
        self.assertTrue(self.matcher(check_uvs=False).are_meshes_identical(one, other)[0])

    def test_so_in_a_group_under_the_transform_of_the_whole(self):
        def unit(*worn):
            return Node("unit", children=[
                Node(f"part{i}", box(), turn(0, at=(0, 4 * i, 0)), materials=m)
                for i, m in enumerate(worn)])

        a = unit(("red",), self.RED_LID)
        for b, same in (
            (unit(("red",), self.RED_LID), True),
            (unit(("red",), self.RED_SIDE), False),
            (unit(self.RED_LID, ("red",)), False),
        ):
            found, _ = self.matcher().are_hierarchies_identical(a, b, is_root=True)
            self.assertEqual(found, same, [c.materials for c in b.children])


class TestWhatElseAMeshCarries(_MatcherCase):
    """The copy would lose its own with its mesh. Fixed: 2026-12-24"""

    def test_a_difference_is_no_match_and_is_named(self):
        keys, hidden = np.zeros((2, 24)), ("hidden",)
        plain, keyed, twin, other, seen = (
            Node(name, box(held=held)) for name, held in (
                ("plain", {}), ("keyed", {"shape keys": keys}),
                ("twin", {"shape keys": keys + 1e-6}), ("other", {"shape keys": keys + 1}),
                ("seen", {"shape keys": keys, "render settings": hidden})))
        matcher = self.matcher()
        self.assertEqual(matcher.are_meshes_identical(keyed, twin), (True, None))
        self.assertEqual(matcher.differences, {})
        for one, another, word in ((plain, keyed, "shape keys"), (keyed, other, "shape keys"),
                                   (twin, seen, "render settings")):
            self.assertEqual(matcher.are_meshes_identical(one, another), (False, None))
            self.assertEqual(matcher.differences, {
                node: word for node in (one, another) if word in node.mesh.held})
            matcher.differences.clear()
        self.assertEqual(matcher.lay_on(plain, keyed), (True, None))

    def test_what_has_names_is_named(self):
        """"own attributes" did not say which, of a node with thirty. Fixed: 2026-12-26"""
        a = Node("a", box(held={"attributes": {"part": 1, "maker": "x"}}))
        b = Node("b", box(held={"attributes": {"part": 2, "maker": "x"}}))
        c = Node("c", box(held={}))
        matcher = self.matcher()
        matcher.are_meshes_identical(a, b)
        self.assertEqual(matcher.differences, dict.fromkeys((a, b), "attributes: part"))
        matcher.differences.clear()
        matcher.are_meshes_identical(a, c)
        self.assertEqual(matcher.differences, {a: "attributes: maker, part"})
        self.assertEqual(matcher.bound([a, c]), {a: "own attributes: maker, part"})

    def test_what_is_told_by_number_needs_the_same_numbers(self):
        order = np.random.default_rng(2).permutation(8)
        place = np.argsort(order)
        weights = {"weights": np.arange(8.0)}
        a = Node("a", box(held=weights))
        mesh = Mesh(box().points[order], place[np.array(BOX_FACES)], held=weights)
        self.assertEqual(self.matcher().lay_on(a, Node("b", mesh)), (True, None))
        self.assertFalse(self.matcher().are_meshes_identical(a, Node("b", mesh))[0])


class TestWhatWasReadIsKept(_MatcherCase):
    def test_each_mesh_is_read_once_and_each_pair_compared_once(self):
        nodes = [Node(str(i), box()) for i in range(4)]
        matcher = self.matcher()
        for node in nodes:
            matcher.get_mesh_signature(node)
        for _ in range(2):
            for node in nodes[1:]:
                self.assertTrue(matcher.are_meshes_identical(nodes[0], node)[0])
        self.assertEqual(len(self.host.read), len(set(self.host.read)))
        turned = Node("t", box().edited(moved(box().points, turn(40, axis=(1, 2, 0)))))
        with mock.patch.object(
            PointCloud, "match_clouds", side_effect=PointCloud.match_clouds
        ) as compared:
            for _ in range(2):
                self.assertTrue(matcher.are_meshes_identical(nodes[0], turned)[0])
        self.assertEqual(compared.call_count, 1)

    def test_what_cannot_lie_on_another_is_not_laid_on_it(self):
        """Hundreds of meshes that are almost one took the search of every turn a pair.
        Added: 2026-12-25"""
        rng = np.random.default_rng(2)
        near = [box().points + rng.normal(0, 0.02, (8, 3)) for _ in range(4)]

        def ring(apart):  # each corner as far from the middle, whatever is between them
            around = np.radians([0, apart, 180, 180 + apart])
            corners = np.stack([np.cos(around), np.sin(around), 0 * around], axis=1)
            return Node("ring", Mesh(corners, [[0, 1, 2, 3]]))

        turns = [np.eye(4), turn(40, axis=(1, 2, 0), at=(3, 0, 0))]
        for options, sizes in (({}, (1.0,)), ({"scale_tolerance": 1.0}, (1.0, 0.3, 7.0))):
            matcher = self.matcher(**options)
            a = Node("a", box())
            with mock.patch.object(PointCloud, "match_clouds", side_effect=AssertionError):
                for points in near:
                    b = Node("b", box().edited(moved(points, turns[1])))
                    self.assertFalse(matcher.are_meshes_identical(a, b)[0])
                self.assertFalse(matcher.are_meshes_identical(ring(90), ring(80))[0])
            for rows in turns:
                for size in sizes:
                    for noise in (0, 0.0005):  # within the tolerance
                        points = box().points + noise * rng.uniform(-1, 1, (8, 3)) / 3**0.5
                        b = Node("b", box().edited(moved(points * size, rows)))
                        self.assertTrue(matcher.are_meshes_identical(a, b)[0], (size, noise))

    def test_an_edited_mesh_is_read_again_once_forgotten(self):
        a, b = Node("a", box()), Node("b", box())
        for forget in (lambda m: m.invalidate(b.mesh), lambda m: m.clear_cache()):
            b.mesh.points = box().points
            matcher = self.matcher()
            self.assertTrue(matcher.are_meshes_identical(a, b)[0])
            b.mesh.points = box(height=9).points
            self.assertTrue(matcher.are_meshes_identical(a, b)[0])  # as it was read
            forget(matcher)
            self.assertFalse(matcher.are_meshes_identical(a, b)[0])


class TestSignatures(_MatcherCase):
    def test_the_layout_is_the_grouping_pass_s(self):
        node = Node("a", box(uvs={"map1": [[0, 0]], "x": []}), materials=("b", "a", "b"))
        *counts, shape, materials = self.matcher().get_mesh_signature(node)
        self.assertEqual(counts, [8, 12, 6])
        self.assertEqual((len(shape), max(shape)), (3, 1.0))
        self.assertEqual(materials, ("a", "b"))

    def test_what_is_not_required_is_not_signed(self):
        signature = self.matcher(require_same_material=False).get_mesh_signature(
            Node("a", box(uvs={"map1": [[0, 0]]}))
        )
        self.assertEqual(signature[4:], ((),))
        self.assertIsNone(self.matcher().get_mesh_signature(Node("empty")))

    def test_the_host_says_what_the_shape_is_signed_by(self):
        a = Node("a", box())
        self.matcher(scale_tolerance=1.0).get_mesh_signature(a)
        self.assertEqual(self.host.any_size, [True])
        self.matcher().get_mesh_signature(a)
        self.assertEqual(self.host.any_size, [False])
        matcher = self.matcher()
        self.host.signature_points = lambda *_: None
        self.assertEqual(matcher.get_mesh_signature(a)[3], ())

    def test_a_turned_group_signs_as_its_twin_does(self):
        def unit(rows, reach=2.0):
            parts = [Node("body", box()), Node("knob", box(0.5), turn(0, at=(0, reach, 0)))]
            return Node("unit", None, rows, children=parts[:: 1 if rows[3, 0] else -1])

        matcher = self.matcher()
        signed = matcher.get_hierarchy_signature(unit(np.eye(4)))
        self.assertEqual(signed, matcher.get_hierarchy_signature(unit(turn(70, at=(9, 0, 0)))))
        self.assertNotEqual(signed, matcher.get_hierarchy_signature(unit(np.eye(4), 2.5)))
        # Copies of another size stand at other distances.
        matcher = self.matcher(scale_tolerance=1.0)
        self.assertEqual(
            matcher.get_hierarchy_signature(unit(np.eye(4))),
            matcher.get_hierarchy_signature(unit(np.eye(4), 2.5)),
        )

    def test_principal_axes_are_the_mesh_s_own_in_the_world(self):
        node = Node("a", box(1, 2, 9), turn(25, at=(3, 0, 0)))
        basis = self.matcher().get_pca_basis(node)
        longest = np.linalg.eigh(np.cov(moved(node.mesh.points, node.rows).T))[1][:, -1]
        self.assertAlmostEqual(abs(float(basis[0, :3] @ longest)), 1.0, places=6)
        self.assertIsNone(self.matcher().get_pca_basis(Node("empty")))


class TestTwoHierarchies(_MatcherCase):
    def unit(self, name="unit", rows=None, knob=(0, 2, 0), within=None, mesh=None):
        """A body and a knob, *within* turning the two together inside the unit."""
        within = np.eye(4) if within is None else within
        return Node(name, mesh, rows, children=[
            Node("body", box(), within),
            Node("knob", box(0.5), turn(0, at=knob) @ within),
        ])

    def test_two_copies_match_wherever_they_stand(self):
        for mesh in (None, box()):
            a, b = self.unit(mesh=mesh), self.unit(mesh=mesh, rows=turn(50, at=(9, 1, 0)))
            self.assertEqual(
                self.matcher().are_hierarchies_identical(a, b, is_root=True), (True, None)
            )

    def test_a_child_that_moved_or_is_missing_is_no_match(self):
        matcher = self.matcher()
        a = self.unit()
        for b in (self.unit(knob=(0, 2.1, 0)), self.unit(knob=(2, 0, 0)), Node("unit")):
            self.assertEqual(
                matcher.are_hierarchies_identical(a, b, is_root=True), (False, None)
            )

    def test_a_child_that_draws_nothing_is_told_by_its_place(self):
        def unit(*at):
            return Node("unit", children=[Node("pin", rows=turn(0, at=p)) for p in at])

        matcher = self.matcher()
        for a, b in (([(0, 2, 0)], [(0, 3, 0)]), ([(2, 0, 0), (0, 2, 0)], [(2, 0, 0)] * 2)):
            self.assertTrue(matcher.are_hierarchies_identical(unit(*a), unit(*a))[0])
            self.assertFalse(matcher.are_hierarchies_identical(unit(*a), unit(*b))[0])

    def test_a_copy_turned_inside_its_root_is_no_twin(self):
        # Each mesh matches as it is, and the parts stand elsewhere in their parent.
        b = self.unit(within=turn(90))
        self.assertFalse(
            self.matcher().are_hierarchies_identical(self.unit(), b, is_root=True)[0]
        )

    def test_one_transform_must_lay_the_whole_on_the_whole(self):
        # The root's mesh was turned in its points: the children turned with it match...
        rows = turn(35, axis=(0, 1, 0))
        a = self.unit(mesh=box())
        mesh = a.mesh.edited(moved(a.mesh.points, rows))
        same, transform = self.matcher().are_hierarchies_identical(
            a, self.unit(mesh=mesh, within=rows), is_root=True
        )
        self.assertTrue(same)
        np.testing.assert_allclose(transform, rows, atol=1e-6)
        # ...and children left behind do not.
        self.assertFalse(
            self.matcher().are_hierarchies_identical(a, self.unit(mesh=mesh), is_root=True)[0]
        )

    def test_a_group_and_a_mesh_are_no_match(self):
        self.assertFalse(
            self.matcher().are_hierarchies_identical(self.unit(), self.unit(mesh=box()))[0]
        )

    def test_another_kind_of_thing_beneath_is_no_match(self):
        """An empty group matched a light, and a light a camera: the copy lost its own.
        Fixed: 2026-12-24"""

        def unit(kind):
            return Node("unit", children=[Node("body", box()), Node("extra", kind=kind)])

        kinds = (None, "light", "camera", "curve")
        for one in kinds:
            for other in kinds:
                matcher = self.matcher()
                a, b = unit(one), unit(other)
                signed = [matcher.get_hierarchy_signature(node) for node in (a, b)]
                found, _ = matcher.are_hierarchies_identical(a, b, is_root=True)
                self.assertEqual(found, one == other, (one, other))
                self.assertEqual(signed[0] == signed[1], one == other, (one, other))

    def test_the_meshes_of_two_that_match_are_told_in_pairs(self):
        rows = turn(35, axis=(0, 1, 0))
        a, b = self.unit(mesh=box()), self.unit(within=rows)
        b = Node("b", box().edited(moved(box().points, rows)), children=b.children)
        b.children[0].mesh = box(held={})
        matcher = self.matcher()
        self.assertTrue(matcher.are_hierarchies_identical(a, b, is_root=True)[0])
        pairs = list(matcher.mesh_pairs(a, b))
        self.assertEqual([(str(x), str(y)) for x, y, _ in pairs],
                         [("unit", "b"), ("body", "body"), ("knob", "knob")])
        np.testing.assert_allclose(pairs[0][2], rows, atol=1e-6)
        # The children stand turned: their own meshes lie as they are.
        self.assertEqual([found for _, _, found in pairs[1:]], [None, None])

    def test_empty_meshes_are_one(self):
        def unit(mesh=None):
            nothing = Mesh(np.empty((0, 3)), np.empty((0, 4), int))
            return Node("unit", children=[Node("none", mesh or nothing)])

        for mesh, same in ((None, True), (box(), False)):
            for pair in ((unit(), unit(mesh)), (unit(mesh), unit())):
                found, _ = self.matcher().are_hierarchies_identical(*pair, is_root=True)
                self.assertEqual(found, same)


class TestTheSeam(_MatcherCase):
    def test_no_host_bound_reads_no_mesh(self):
        matcher = GeometryMatcherBase()
        self.assertIsInstance(PureGeometryMatcherHost(), GeometryMatcherHost)
        self.assertIsNone(matcher.get_mesh_signature("a"))
        self.assertEqual(matcher.are_meshes_identical("a", "b"), (False, None))

    def test_float_noise_is_rounded_away(self):
        self.assertEqual(GeometryMatcherBase().quantize(0.123456), 0.1235)
        self.assertEqual(math.copysign(1, GeometryMatcherBase().quantize(-0.0)), 1.0)


if __name__ == "__main__":
    unittest.main()

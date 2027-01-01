# !/usr/bin/python
# coding=utf-8
"""``MeshCorners``: what the corners of one mesh carry, given to another."""

import unittest

import numpy as np

import pythontk as ptk

BOX = [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]
SQUARE = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
SIDES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]


def _mesh(points, faces, normals=None):
    """A mesh of any faces, cut as fans, and *normals* by corner, or "flat" for its faces' own."""
    counts, vertices = np.array([len(f) for f in faces]), np.concatenate(faces).astype(int)
    first = np.r_[0, np.cumsum(counts)[:-1]]
    triangles = np.array([[a, a + k, a + k + 1] for a, n in zip(first, counts) for k in range(1, n - 1)])
    mesh = ptk.MeshCorners(np.array(points, dtype=float), counts, vertices, triangles)
    if isinstance(normals, str):
        looks = ptk.SurfacePins.looks(mesh.points[vertices[triangles]])
        face = np.repeat(np.arange(len(faces)), counts - 2)
        normals = np.repeat(np.array([looks[face == i][0] for i in range(len(faces))]), counts, axis=0)
    return mesh, np.array(normals, dtype=float) if normals is not None else None


def _cut(points, faces):
    """The same surface of other faces: each face cut in four at its middle."""
    points, out = [list(p) for p in points], []
    for face in faces:
        corners = [points[v] for v in face]
        middle = len(points)
        points.append(np.mean(corners, axis=0).tolist())
        ends = []
        for k in range(len(face)):
            ends.append(len(points))
            points.append(np.mean([corners[k], corners[(k + 1) % len(face)]], axis=0).tolist())
        out += [[v, ends[k], middle, ends[k - 1]] for k, v in enumerate(face)]
    return points, out


def _drum(sides, rows=2, tall=1.0, dents=()):
    """A closed drum round z, its caps cut as fans about a middle: a mesh, and its two rims' edges, each as
    where its ends stand. A vertex of the top rim named in *dents* stands lower."""
    turns = 2 * np.pi * np.arange(sides) / sides
    ring = np.stack([np.cos(turns), np.sin(turns), np.zeros(sides)], axis=1)
    points = [ring + [0, 0, tall * k / rows] for k in range(rows + 1)] + [np.array([[0, 0, 0], [0, 0, tall]])]
    points, after = np.concatenate(points), [(i + 1) % sides for i in range(sides)]
    top, middle = sides * rows, sides * (rows + 1)
    points[[top + i for i in dents], 2] -= 0.1 * tall
    faces = [[k * sides + i, k * sides + j, (k + 1) * sides + j, (k + 1) * sides + i] for k in range(rows) for i, j in enumerate(after)]
    faces += [[j, i, middle] for i, j in enumerate(after)] + [[top + i, top + j, middle + 1] for i, j in enumerate(after)]
    rims = [(i + s, j + s) for s in (0, top) for i, j in enumerate(after)]
    return _mesh(points, faces)[0], sorted(tuple(sorted(rim)) for rim in rims)


def _edges(mesh):
    """Every edge between two faces of *mesh*, as pairs."""
    return sorted(map(tuple, mesh._shared_edges().ends.tolist()))


class TestMeshCorners(unittest.TestCase):
    def assertNormals(self, given, wanted, most=1e-6, note=None):
        """The most any leans from the one wanted, in degrees."""
        chord = np.linalg.norm(given - wanted, axis=1).max() / 2
        self.assertLess(float(np.degrees(2 * np.arcsin(min(chord, 1)))), most, note)

    def test_the_same_mesh_takes_each_corners_own(self):
        rows = np.random.default_rng(1).normal(size=(24, 3))
        rows /= np.linalg.norm(rows, axis=1)[:, None]
        box, _ = _mesh(BOX, SIDES)
        self.assertNormals(box.carry_normals(rows, box), rows)
        moved = box._replace(points=box.points + 0.015)  # beside every edge, the wrong side is as near
        self.assertNormals(box.carry_normals(rows, moved), rows)

    def test_hard_edges_stay_hard_on_other_faces(self):
        box, normals = _mesh(BOX, SIDES, "flat")
        other, wanted = _mesh(*_cut(BOX, SIDES), "flat")
        for shift in (0.0, 0.001, 0.02):
            moved = other._replace(points=other.points + shift)
            self.assertNormals(box.carry_normals(normals, moved), wanted, note=shift)

    def test_a_round_surface_is_read_between_its_corners(self):
        """A strip bent over a quarter circle, onto one cut finer."""

        def strip(steps):
            at = np.linspace(0, np.pi / 2, steps + 1)
            points = [[np.cos(a), np.sin(a), z] for a in at for z in (0, 1)]
            mesh, _ = _mesh(points, [[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(steps)])
            return mesh, mesh.points[mesh.vertices] * [1, 1, 0]

        (coarse, normals), (fine, wanted) = strip(6), strip(24)
        given = coarse.carry_normals(normals, fine)
        self.assertNormals(given, wanted, most=0.5)
        self.assertEqual(fine.parted(given), set())

    def test_two_faces_in_one_place_that_look_apart_are_told_apart(self):
        """The top of one box is the bottom of the next."""
        stacked = BOX + [[x, y, z + 1] for x, y, z in BOX]
        faces = SIDES + [[v + 8 for v in side] for side in SIDES]
        (pair, normals), (other, wanted) = _mesh(stacked, faces, "flat"), _mesh(*_cut(stacked, faces), "flat")
        self.assertNormals(pair.carry_normals(normals, other), wanted)

    def test_the_other_layer_of_a_thin_sheet_is_not_taken(self):
        above = [[x, y, 0.004] for x, y, _z in SQUARE]
        sheet, normals = _mesh(SQUARE + above, [[3, 2, 1, 0], [4, 5, 6, 7]], "flat")
        for z, face, up in ((0.001, [0, 1, 2, 3], 1), (0.003, [3, 2, 1, 0], -1)):
            patch, _ = _mesh([[x, y, z] for x, y, _z in SQUARE], [face])
            self.assertNormals(sheet.carry_normals(normals, patch), np.array([[0, 0, up]] * 4))

    def test_where_nothing_near_looks_its_way_the_nearest_is_taken(self):
        far = [[x, y, 5] for x, y, _z in SQUARE]
        two, normals = _mesh(SQUARE + far, [[0, 1, 2, 3], [7, 6, 5, 4]], [[0.6, 0, 0.8]] * 4 + [[0, 0, -1]] * 4)
        turned, _ = _mesh(SQUARE, [[3, 2, 1, 0]])
        self.assertNormals(two.carry_normals(normals, turned), np.array([[0.6, 0, 0.8]] * 4))

    def test_apart_it_goes_by_place_unless_told_to_go_by_number(self):
        box, normals = _mesh(BOX, SIDES, "flat")
        turned = box._replace(points=box.points[:, [2, 0, 1]])  # each side where another was
        self.assertGreater(np.abs(box.carry(normals, turned) - normals).max(), 0.9)
        self.assertNormals(box.carry_normals(normals, turned, by_place=False), normals)

    def test_like_parts_joined_in_another_order_take_their_own(self):
        """Two like boxes that traded numbers beside a body: each takes what stood at its place, whichever
        way round they were joined, and the body its own by number. By number, each box takes the other's."""
        spots = {"body": [(3 * i, 0, 0) for i in range(3)], "a": [(0, 5, 0)], "b": [(1, 5, 0)]}  # a and b touch

        def joined(*names):
            at = [np.array(spot) for name in names for spot in spots[name]]
            points = np.concatenate([np.add(BOX, spot) for spot in at])
            faces = [[8 * i + v for v in face] for i in range(len(at)) for face in SIDES]
            rows = np.random.default_rng(1).normal(size=(24 * len(at), 3))
            kept = {name: rows[24 * k : 24 * k + 24] for k, name in enumerate(("a", "b"))}
            kept["body"] = rows[48:]
            return _mesh(points, faces)[0], np.concatenate([kept[name] for name in names])

        for order in (("body", "a", "b"), ("a", "b", "body"), ("a", "body", "b")):
            was, given = joined(*order)
            now, wanted = joined(*({"a": "b", "b": "a"}.get(name, name) for name in order))
            for old, values, new, want in ((was, given, now, wanted), (now, wanted, was, given)):
                np.testing.assert_allclose(old.carry(values, new), want, atol=1e-9, err_msg=str(order))
                np.testing.assert_array_equal(old.carry(values, new, by_place=False), values)
            slid = now._replace(points=now.points + [0, 0, 0.001])  # not where one stood: by number
            np.testing.assert_array_equal(was.carry(given, slid), given)

    def test_a_place_found_again_says_how_far_it_is(self):
        """A corner whose nearest surface looks the other way is given another, and that one's distance."""
        under = [[x, y, -0.01] for x, y, _ in SQUARE]
        two, _ = _mesh(SQUARE + under, [[0, 1, 2, 3], [7, 6, 5, 4]])
        above, _ = _mesh([[x, y, -0.008] for x, y, _ in SQUARE], [[0, 1, 2, 3]])
        pins = two.pins(above)
        self.assertEqual(set(pins.triangles.tolist()), {0, 1})
        np.testing.assert_allclose(pins.away, 0.008, atol=1e-9)

    def test_a_mesh_with_no_faces_gives_and_takes_nothing(self):
        box, normals = _mesh(BOX, SIDES, "flat")
        none = np.zeros((0, 3))
        for points in (none, np.array(BOX, dtype=float)):
            bare = ptk.MeshCorners(points, np.zeros(0, int), np.zeros(0, int), none.astype(int))
            self.assertTrue(np.isnan(bare.carry(none, box)).all())
            self.assertEqual(bare.carry(none, box).shape, (24, 3))
            self.assertNormals(bare.carry_normals(none, box, own=normals), normals)
            self.assertEqual(box.carry(normals, bare).shape, (0, 3))
            self.assertEqual(bare.carry(none, bare).shape, (0, 3))
            self.assertEqual(bare.parted(none), set())

    def test_by_number_needs_the_same_faces(self):
        box, normals = _mesh(BOX, SIDES, "flat")
        for other in (_mesh(*_cut(BOX, SIDES))[0], _mesh(BOX, SIDES[::-1])[0]):
            self.assertFalse(box.same_faces(other))
            with self.assertRaisesRegex(ValueError, "same topology"):
                box.carry(normals, other, by_place=False)

    def test_a_corner_nothing_answers_keeps_its_own_normal(self):
        bare, normals = _mesh(BOX, SIDES, "flat")
        line, up = _mesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]], [[0, 1, 0]] * 3)  # no width: no surface
        self.assertTrue(np.isnan(line.carry(up, bare)).all())
        self.assertNormals(line.carry_normals(up, bare, own=normals), normals)
        self.assertFalse(line.carry_normals(up, bare).any())

    def test_values_keep_to_their_side_of_a_border(self):
        """Two faces of a strip, red and blue, cut finer; a third has no color."""
        points = [[x, y, 0] for x in range(4) for y in (0, 1)]
        faces = [[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(3)]
        strip, _ = _mesh(points, faces)
        colors = np.repeat([[1.0, 0, 0], [0, 0, 1.0], [np.nan] * 3], 4, axis=0)
        fine, _ = _mesh(*_cut(points, faces))
        given = strip.carry(colors, fine)
        np.testing.assert_allclose(given, np.repeat(colors[::4], 16, axis=0), atol=1e-12)
        self.assertEqual(strip.parted(colors), {(2, 3), (4, 5)})
        self.assertEqual(strip.parted(np.where(np.isnan(colors), [0, 0, 1.0], colors)), {(2, 3)})

    def test_vertices_that_an_edge_of_no_length_joins(self):
        points = np.array([*SQUARE, [2, 0, 0], [2, 1, 0], [0, 0, 0]], dtype=float)
        points[2] = points[1] + (0, 3e-6, 0)
        for faces, wanted in (
            ([[0, 1, 2, 3], [1, 4, 5, 2]], [1, 2]),
            ([[3, 0, 1, 2]], [1, 2]),
            ([[2, 3, 0, 1]], [1, 2]),  # the edge that closes the face
            ([[0, 1, 3], [1, 4, 5]], []),  # no edge joins the two that stand there
            ([[6, 1, 3], [0, 1, 3]], []),
        ):
            mesh, _ = _mesh(points, faces)
            self.assertEqual(mesh.joined_in_place(4e-6).tolist(), wanted, faces)
            self.assertEqual(mesh.joined_in_place(2e-6).tolist(), [], faces)
        points[1] = np.nan
        self.assertEqual(_mesh(points, [[0, 1, 2, 3]])[0].joined_in_place(0.5).tolist(), [])
        self.assertEqual(_mesh(points, [[0, 1, 2, 3]])[0]._replace(counts=[], vertices=[]).joined_in_place(0.5).tolist(), [])

    def test_a_mesh_is_moved_with_its_normals_and_they_are_turned_back(self):
        box, normals = _mesh(BOX, SIDES, "flat")
        slant = np.array([[0.6, 0, -0.8]]).repeat(24, axis=0) + 0.3 * normals
        slant /= np.linalg.norm(slant, axis=1)[:, None]
        for scale in ((1, 1, 1), (1, 0.4, 2), (-1, 2, 1)):
            spin, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
            matrix = np.eye(4)
            matrix[:3, :3], matrix[:3, 3] = spin * np.sign(np.linalg.det(spin)) * scale, (5, 6, 7)
            moved = box.placed(matrix)
            corners = moved.points[moved.vertices[moved.triangles]]
            ways = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            ways /= np.linalg.norm(ways, axis=1)[:, None]
            self.assertNormals(box.turned(normals, matrix)[moved.triangles[:, 0]], ways, note=scale)
            outward = corners.mean(axis=1) - moved.points.mean(axis=0)
            self.assertTrue((np.einsum("ij,ij->i", ways, outward) > 0).all(), "facing out, mirrored or not")
            self.assertNormals(box.turned(box.turned(slant, matrix), matrix, back=True), slant, most=1e-4)

    def test_normals_are_given_so_that_they_show_as_asked_where_something_turns_them(self):
        """A skin in a pose turns, stretches and shears what it is given, by vertex, and shows it as unit
        vectors; one that flattens a vertex shows nothing there to go by."""
        rng = np.random.default_rng(5)
        wanted, turns = rng.normal(size=(200, 3)), rng.normal(size=(200, 3, 3))
        wanted /= np.linalg.norm(wanted, axis=1)[:, None]
        turns[7] = 0

        def shown(normals):
            self.assertAlmostEqual(float(np.abs(np.linalg.norm(normals, axis=1) - 1).max()), 0)
            seen = np.einsum("nij,nj->ni", turns, normals)
            return (seen / np.maximum(np.linalg.norm(seen, axis=1), 1e-300)[:, None]).astype(np.float32)

        given = ptk.MeshCorners.turned_from(wanted, shown)
        rest = np.arange(200) != 7
        self.assertNormals(shown(given)[rest], wanted[rest], most=0.05)  # some turns nearly flatten
        np.testing.assert_allclose(given[7], wanted[7])

    def test_which_of_two_shapes_a_mesh_is_most_like(self):
        box, _ = _mesh(BOX, SIDES)
        bent = box._replace(points=box.points + [[0.3 * y * y, 0, 0] for _x, y, _z in BOX])
        for far in (0, 40):
            moved = box._replace(points=box.points * 1.01 + far)
            self.assertEqual((moved.most_like(box, bent), moved.most_like(bent, box)), (0, 1))
        self.assertEqual(box.most_like(box, box), 0)

    def test_a_face_painted_at_some_corners_keeps_them(self):
        card, _ = _mesh(SQUARE, [[0, 1, 2, 3]])
        painted = np.array([[0.2], [np.nan], [0.8], [np.nan]])
        given = card.carry(painted, _mesh(SQUARE, [[1, 2, 3, 0]])[0])  # the same, cut the other way
        np.testing.assert_allclose(given, painted[[1, 2, 3, 0]], atol=1e-12)

    def test_the_edges_where_normals_part(self):
        box, normals = _mesh(BOX, SIDES, "flat")
        self.assertEqual(len(box.parted(normals)), 12)
        round_ = box.points[box.vertices] - 0.5
        self.assertEqual(box.parted(round_), set())
        round_[0] += 0.5  # one corner of the face 0 1 3 2, at the vertex 0
        self.assertEqual(box.parted(round_), {(0, 1), (0, 2)})

    # ---------------------------------------------------------------- marked edges
    def carried(self, source, lines, other):
        return sorted(map(tuple, source.carry_lines(np.array(lines, dtype=int).reshape(-1, 2), other).tolist()))

    def test_a_hard_edge_is_one_on_other_faces_too(self):
        box, other = _mesh(BOX, SIDES)[0], _mesh(*_cut(BOX, SIDES))[0]
        rims = _edges(box)
        self.assertEqual(len(rims), 12)
        off = np.abs(other.points - 0.5) > 0.49  # on a side of the box; an edge of it lies on two
        wanted = [pair for pair in _edges(other) if (off[pair[0]] & off[pair[1]]).sum() == 2]
        self.assertEqual(self.carried(box, rims, other), wanted)
        top = [pair for pair in rims if box.points[list(pair), 2].min() > 0.9]
        self.assertEqual(
            self.carried(box, top, other), [pair for pair in wanted if other.points[list(pair), 2].min() > 0.9]
        )

    def test_the_chords_of_a_hard_rim_are_hard(self):
        for tall in (1.0, 0.03):  # a coin: the chord stands farther off the rim than half of the coin's height
            source, rims = _drum(48, tall=tall)
            for sides in (24, 8, 6):
                with self.subTest(tall=tall, sides=sides):
                    other, wanted = _drum(sides, rows=1, tall=tall)
                    self.assertEqual(self.carried(source, rims, other), wanted)

    def test_where_a_hard_fold_lost_its_edge_the_nearest_fold_is_hard(self):
        """A reducer took a vertex of the rim: the rim goes on by the one below it, with no gap."""
        source, rims = _drum(48)
        other, wanted = _drum(12, rows=1, dents=[3])
        self.assertEqual(self.carried(source, rims, other), wanted)

    def test_a_line_with_no_edge_left_on_a_smooth_surface_is_gone(self):
        """Nor is an edge that was soft made hard in its place."""

        def sheet(cells, off=0.0):
            rows = np.arange(cells + 1) * 2 / cells - 1
            points = [[x + off, y, 0.1 * x * y] for x in rows for y in rows]
            wide = cells + 1
            corners = [i * wide + j for i in range(cells) for j in range(cells)]
            return _mesh(points, [[c, c + wide, c + wide + 1, c + 1] for c in corners])[0]

        def middle(mesh, off=0.0):
            return [pair for pair in _edges(mesh) if np.abs(mesh.points[list(pair), 0] - off).max() < 1e-9]

        source = sheet(12)
        self.assertEqual(len(middle(source)), 12)
        for cells, off, kept in ((4, 0.0, 4), (4, 0.02, 4), (4, 0.05, 0), (5, 0.0, 0)):  # an edge is 0.5 long
            with self.subTest(cells=cells, off=off):
                other = sheet(cells, off)
                self.assertEqual(self.carried(source, middle(source), other), middle(other, off)[:kept])

    def test_the_equator_of_a_ball_is_not_hard_where_a_few_faces_stand_for_the_ball(self):
        """An edge there folds, beside the hard one, and it was soft."""

        def ball(sides, heights):
            heights, turns = np.radians(heights), 2 * np.pi * np.arange(sides) / sides
            points = [[np.cos(h) * np.cos(t), np.cos(h) * np.sin(t), np.sin(h)] for h in heights for t in turns]
            rows = [(k * sides, i, (i + 1) % sides) for k in range(len(heights) - 1) for i in range(sides)]
            faces = [[a + i, a + j, a + sides + j, a + sides + i] for a, i, j in rows]
            return _mesh(points, faces)[0]

        source = ball(48, np.linspace(-85, 85, 35))
        hard = [pair for pair in _edges(source) if np.abs(source.points[list(pair), 2]).max() < 1e-9]
        self.assertEqual(len(hard), 48)
        self.assertEqual(self.carried(source, hard, ball(8, [-85, -40, 8, 50, 85])), [])

    def test_a_soft_fold_stays_soft_beside_a_hard_one(self):
        source, rims = _drum(8)  # its walls fold too, 45 degrees
        top = [pair for pair in rims if source.points[list(pair), 2].min() > 0.9]
        other, theirs = _drum(8, rows=1)
        self.assertEqual(
            self.carried(source, top, other), [pair for pair in theirs if other.points[list(pair), 2].min() > 0.9]
        )
        # A bevel, hard at the cap alone: with that edge gone, the one at its foot is as soft as it was.
        source.points[8:16, 2] = other.points[8:16, 2] = 0.9
        source.points[16:24, :2] *= 0.9
        self.assertEqual(self.carried(source, top, other), [])

    def test_a_triangle_folded_over_by_the_rim_takes_no_mark(self):
        """A reducer leaves one now and then, lying on the wall with its back out."""
        box = _mesh(BOX, SIDES)[0]
        top = [pair for pair in _edges(box) if box.points[list(pair), 1].min() > 0.9]
        flap = [[0, 0.8, 0.25], [0, 1, 0.12], [0, 1, 0.0], [0, 0.75, 0.25]]
        self.assertEqual(self.carried(box, top, _mesh(flap, [[0, 1, 2], [1, 0, 3]])[0]), [])

    def test_an_edge_across_a_thin_wall_is_not_one_of_its_rims(self):
        source, rims = _drum(48, rows=1, tall=0.01)
        other, wanted = _drum(12, rows=1, tall=0.01)
        walls = [face.tolist() for face in other.vertices[:48].reshape(-1, 4)]
        cut = [[a, b, c] for a, b, c, _d in walls] + [[a, c, d] for a, _b, c, d in walls]
        cut += other.vertices[48:].reshape(-1, 3).tolist()
        self.assertEqual(self.carried(source, rims, _mesh(other.points, cut)[0]), wanted)

    def test_a_mesh_shaded_face_by_face_stays_so(self):
        source, _rims = _drum(48, rows=6)
        other, _theirs = _drum(18, rows=4)
        self.assertEqual(self.carried(source, _edges(source), other), _edges(other))

    def test_a_mesh_with_no_marks_and_one_of_the_same_faces(self):
        box, other = _mesh(BOX, SIDES)[0], _mesh(*_cut(BOX, SIDES))[0]
        self.assertEqual(self.carried(box, [], other), [])
        moved = box._replace(points=box.points + 0.01)
        self.assertEqual(self.carried(box, [[1, 0], [2, 3]], moved), [(0, 1), (2, 3)])
        nothing = ptk.MeshCorners(np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3), int))
        self.assertEqual(self.carried(box, _edges(box), nothing), [])
        self.assertEqual(self.carried(nothing, [], box), [])


if __name__ == "__main__":
    unittest.main()

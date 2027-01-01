# !/usr/bin/python
# coding=utf-8
"""``QuadFlow``: a mesh's tubes and panels, and their edges run straight."""

import math
import time
import unittest

import numpy as np

from pythontk import QuadFlow, ShapeCheck, ShapeLimits, TriangleTree


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def about(axis, degrees):
    x, y, z = unit(axis)
    a = math.radians(degrees)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


def ring(sides, radius=1.0, shape=(1.0, 1.0)):
    """A loop about the origin, facing +Z."""
    t = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    return np.stack(
        [radius * shape[0] * np.cos(t), radius * shape[1] * np.sin(t), 0 * t], -1
    )


def tube_faces(rows, sides, closed=False):
    return [
        [
            i * sides + j,
            i * sides + (j + 1) % sides,
            (i + 1) % rows * sides + (j + 1) % sides,
            (i + 1) % rows * sides + j,
        ]
        for i in range(rows if closed else rows - 1)
        for j in range(sides)
    ]


def straight_tube(heights, sides=12, spins=None, tilts=None, profile=None):
    """A tube up +Z: its loops at *heights*, each spun and tilted (about X) by so many degrees."""
    profile = ring(sides) if profile is None else profile
    rows = []
    for i, z in enumerate(heights):
        r = about((1, 0, 0), tilts[i] if tilts is not None else 0) @ about(
            (0, 0, 1), spins[i] if spins is not None else 0
        )
        rows.append(profile @ r.T + (0, 0, z))
    return np.concatenate(rows), tube_faces(len(heights), len(profile))


def bent_tube(steps=12, sides=10, radius=1.0, sweep=4.0, twist=0.0, tilt=0.0):
    """A quarter bend between two straight runs, its loops square to it; then the loops in the
    bend tilted by *tilt* and the twist run in across it."""
    rows = []
    path = [((0, 0, z), 0.0) for z in (-6.0, -4.0, -2.0)]
    for i in range(steps + 1):
        a = math.pi / 2 * i / steps
        path.append(
            ((sweep - sweep * math.cos(a), 0, sweep * math.sin(a)), 90 * i / steps)
        )
    path += [((sweep + d, 0, sweep), 90.0) for d in (2.0, 4.0, 6.0, 8.0, 10.0)]
    for i, (center, turn) in enumerate(path):
        inside = 3 <= i <= 3 + steps
        share = np.clip((i - 3) / steps, 0, 1)
        lean = tilt * math.sin(math.pi * share) if inside else 0
        r = (
            about((0, 1, 0), turn)
            @ about((1, 0, 0), lean)
            @ about((0, 0, 1), twist * share)
        )
        rows.append(ring(sides, radius) @ r.T + center)
    return np.concatenate(rows), tube_faces(len(path), sides), len(path)


def grid_faces(rows, columns):
    return [
        [
            i * columns + j,
            i * columns + j + 1,
            (i + 1) * columns + j + 1,
            (i + 1) * columns + j,
        ]
        for i in range(rows - 1)
        for j in range(columns - 1)
    ]


def panel(rows=9, columns=13, wave=0.04, surface=None):
    """``(points, faces, straight points)``: a panel with its inside waved along the surface."""
    surface = surface or (lambda u, v: (10 * u, 2 * math.sin(math.pi * u), 6 * v))
    u, v = np.meshgrid(np.linspace(0, 1, columns), np.linspace(0, 1, rows))
    b = np.sin(math.pi * u) * np.sin(math.pi * v)
    straight = np.array([surface(*p) for p in zip(u.ravel(), v.ravel())])
    waved = np.array(
        [
            surface(*p)
            for p in zip(
                (u + b * wave * np.sin(9 * v + 2)).ravel(),
                (v + b * wave * np.sin(11 * u)).ravel(),
            )
        ]
    )
    return waved, grid_faces(rows, columns), straight


def box_loop(width, height, sides=16):
    """A rectangle about the origin, facing +Z, its corners among its vertices."""
    t = np.linspace(-1, 1, sides // 4 + 1)[:-1]
    one = np.ones(sides // 4)
    square = np.vstack(
        [np.stack(q, -1) for q in ((t, -one), (one, t), (-t, one), (-one, -t))]
    )
    return np.c_[square * (width / 2, height / 2), np.zeros(sides)]


def plate_with_hole(width=8.0, height=4.0, thick=0.5, hole=0.5, at=0.0, sides=16):
    """A solid plate and its through hole, all quads: a ring of four-cornered sections."""
    edge = box_loop(width, height, sides)
    rim = ring(sides, hole) @ about((0, 0, 1), -135).T + (at, 0, 0)
    up = (0, 0, thick / 2)
    points = np.concatenate([rim + up, edge + up, edge - up, rim - up])
    return points, tube_faces(4, sides, closed=True)


def mitered(path, profile):
    """A profile swept along a polyline, each loop on the plane between the two runs it joins: a
    true pipe, whose walls run straight from bend to bend. The first run goes up +Z."""
    path = np.asarray(path, float)
    ways = [unit(b - a) for a, b in zip(path, path[1:])]
    rows = [profile + path[0]]
    for i in range(1, len(path)):
        way = ways[i - 1]
        normal = unit(way + ways[i]) if i < len(path) - 1 else way
        reach = ((path[i] - rows[-1]) @ normal) / (way @ normal)
        rows.append(rows[-1] + reach[:, None] * way)
    return np.concatenate(rows), tube_faces(len(path), len(profile))


def spring(profile, radius=2.0, pitch=1.5, turns=2, steps=24):
    """A coil, its sections standing upright in the plane of its axis, as a screw tool makes one."""
    upright = profile[:, [0, 2, 1]] + (radius, 0, 0)
    rows = [
        upright @ about((0, 0, 1), 360 * i / steps).T + (0, 0, pitch * i / steps)
        for i in range(turns * steps + 1)
    ]
    return np.concatenate(rows), tube_faces(len(rows), len(profile))


def flange(points, faces, loop):
    """A flat flange out of *loop*, its faces five-sided, so no part of a tube: adds them to
    *faces* and returns the points they need after *points*."""
    count, first = len(loop), len(points)
    inner = np.asarray(points)[list(loop)]
    middles = (inner + np.roll(inner, -1, axis=0)) / 2
    for j, v in enumerate(loop):
        k = (j + 1) % count
        faces.append([v, loop[k], first + k, first + count + j, first + j])
    return np.vstack([inner, middles]) * (2, 2, 1)


def halved(faces, which=None):
    """*faces* with each quad, or each of *which*, cut into two triangles."""
    which = range(len(faces)) if which is None else which
    out = []
    for i, face in enumerate(faces):
        a, b, c, d = face
        out += [[a, b, c], [a, c, d]] if i in which else [face]
    return out


def block(cuts, place=lambda p: p):
    """A closed box of quads from -1 to 1, cut at *cuts* along each axis, each point put where
    *place* says: eight poles, and four edges at every other vertex."""
    last, index, faces = len(cuts) - 1, {}, []
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        for side in (0, last):

            def at(i, j):
                key = [0, 0, 0]
                key[axis], key[a], key[b] = side, i, j
                return index.setdefault(tuple(key), len(index))

            quads = [
                [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]
                for i in range(last)
                for j in range(last)
            ]
            faces += quads if side else [q[::-1] for q in quads]
    return np.array(
        [place(np.array([cuts[k] for k in key], float)) for key in index]
    ), faces


def wobbled(points, faces, amount, onto=None, seed=0):
    """*points* with those four edges meet at pushed about by up to *amount*, then put *onto*
    their surface."""
    ends = {v: set() for v in range(len(points))}
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            ends[a].add(b)
            ends[b].add(a)
    rng, out = np.random.default_rng(seed), points.copy()
    for v, others in ends.items():
        if len(others) == 4:
            out[v] += amount * rng.uniform(-1, 1, 3)
    return out if onto is None else np.array([onto(p) for p in out])


def ball_of_triangles(halvings):
    """A 20-sided ball, each triangle cut into four, *halvings* times."""
    g = (1 + 5**0.5) / 2
    points = [
        unit(p)
        for s in (-1, 1)
        for t in (-g, g)
        for p in ((0, s, t), (s, t, 0), (t, 0, s))
    ]

    def near(a, b):
        return a != b and np.linalg.norm(points[a] - points[b]) < 1.1

    corners = [(a, b, c) for a in range(12) for b in range(a) for c in range(b)]
    faces = [
        f for f in corners if near(f[0], f[1]) and near(f[1], f[2]) and near(f[0], f[2])
    ]

    def out(a, b, c):
        return np.linalg.det([points[a], points[b], points[c]]) > 0

    faces = [f if out(*f) else f[::-1] for f in faces]
    for _ in range(halvings):
        middles, smaller = {}, []
        for a, b, c in faces:
            mids = []
            for edge in ((a, b), (b, c), (c, a)):
                key = tuple(sorted(edge))
                if key not in middles:
                    middles[key] = len(points)
                    points.append(unit(points[key[0]] + points[key[1]]))
                mids.append(middles[key])
            x, y, z = mids
            smaller += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        faces = smaller
    return np.array(points), faces


def pushed(points, sides, degrees):
    """*points* of a round tube with each vertex moved round its own loop, by *degrees* (one of
    them for each vertex)."""
    out = points.copy()
    for i, amount in enumerate(degrees):
        loop = points[i // sides * sides :][:sides]
        center = loop.mean(0)
        axis = np.cross(loop[0] - center, loop[1] - center)
        out[i] = center + about(axis, amount) @ (points[i] - center)
    return out


def holds_shape(test, points, faces, straightened, stray):
    """The surface is where it was, within *stray* percent of its size, and no face turned over."""
    report = ShapeCheck(points, faces).compare(
        straightened, faces, limits=ShapeLimits(stray)
    )
    test.assertEqual([issue.message for issue in report.issues], [])


def leans(points, rows, sides):
    """How far each loop's plane stands off square to +Z, in degrees."""
    x = points.reshape(rows, sides, 3)
    x = x - x.mean(1, keepdims=True)
    n = np.cross(x, np.roll(x, -1, axis=1)).sum(1)
    return np.degrees(
        np.arccos(np.clip(np.abs(n[:, 2]) / np.linalg.norm(n, axis=1), 0, 1))
    )


def twist_left(points, rows, sides):
    """The most a tube's loops still turn against each other, in degrees, measured from nothing
    but the lengthwise edges: how far they lean sideways."""
    x = points.reshape(rows, sides, 3)
    worst = 0.0
    for a, b in zip(x, x[1:]):
        way = unit(b.mean(0) - a.mean(0))
        lean = [
            np.cross(way, p - a.mean(0)) @ (q - p) / np.linalg.norm(p - a.mean(0))
            for p, q in zip(a, b)
        ]
        worst = max(worst, abs(math.degrees(math.atan2(np.mean(lean), 1.0))))
    return worst


class TestTubes(unittest.TestCase):
    def assertStays(self, result, points, ids, msg=None):
        np.testing.assert_allclose(
            result.points[ids], np.asarray(points)[ids], atol=1e-9, err_msg=msg or ""
        )

    def test_a_twisted_tilted_bend_runs_straight_and_keeps_its_path(self):
        square, faces, rows = bent_tube()
        points, _, _ = bent_tube(twist=70, tilt=35)
        result = QuadFlow(points, faces).straighten()
        self.assertEqual((result.tubes, result.panels, result.left), (1, 0, []))
        self.assertAlmostEqual(result.twist, 70, delta=2)
        self.assertGreater(twist_left(points, rows, 10), 5)
        self.assertLess(twist_left(result.points, rows, 10), 0.5)
        centers = lambda p: p.reshape(rows, 10, 3).mean(1)  # noqa: E731
        np.testing.assert_allclose(centers(result.points), centers(points), atol=1e-9)
        # The pinch goes: every loop is as wide across the path as the pipe is.
        x = result.points.reshape(rows, 10, 3)
        for i in range(1, rows - 1):
            way = unit(x[i + 1].mean(0) - x[i - 1].mean(0))
            facing = unit(np.cross(x[i][2] - x[i][0], x[i][5] - x[i][0]))
            self.assertGreater(abs(way @ facing), 0.98, f"loop {i}")

    def test_a_straight_tube_is_left_exactly_as_it_was(self):
        points, faces, _ = bent_tube()
        self.assertEqual(QuadFlow(points, faces).straighten().moved, [])

    def test_a_second_run_changes_nothing(self):
        points, faces, _ = bent_tube(twist=70, tilt=35)
        once = QuadFlow(points, faces).straighten().points
        twice = QuadFlow(once, faces).straighten().points
        self.assertLess(np.abs(twice - once).max(), 0.01)

    def test_which_end_turns(self):
        # Five loops in line at the bottom, two at the top, 60 degrees between.
        spins = [0, 0, 0, 0, 0, 20, 40, 60, 60]
        points, faces = straight_tube(range(9), spins=spins)
        bottom, top = list(range(12)), list(range(96, 108))
        flow = QuadFlow(points, faces)
        auto, other, both, neither = (flow.straighten(turn) for turn in flow.TURNS)
        self.assertStays(auto, points, bottom)
        np.testing.assert_allclose(
            auto.points[top][:, :2], points[bottom][:, :2], atol=1e-6
        )
        self.assertStays(other, points, top)
        np.testing.assert_allclose(
            other.points[bottom][:, :2], points[top][:, :2], atol=1e-6
        )
        halfway = (ring(12) @ about((0, 0, 1), 30).T)[:, :2]
        for end in (bottom, top):
            np.testing.assert_allclose(both.points[end][:, :2], halfway, atol=1e-6)
        self.assertStays(neither, points, bottom + top)
        for i in range(9):  # an even share a loop
            expected = (ring(12) @ about((0, 0, 1), 60 * i / 8).T)[:, :2]
            np.testing.assert_allclose(
                neither.points[i * 12 : i * 12 + 12][:, :2], expected, atol=1e-6
            )
        with self.assertRaises(ValueError):
            flow.straighten("left")

    def test_an_end_joined_to_other_faces_stays_whichever_is_asked(self):
        points, faces = straight_tube(range(6), spins=[0, 0, 20, 40, 60, 60])
        out = flange(points, faces, range(60, 72))
        points = np.vstack([points, out])
        joined = list(range(60, 72))
        for turn in ("auto", "other", "both"):
            result = QuadFlow(points, faces).straighten(turn)
            self.assertStays(result, points, joined, turn)
            np.testing.assert_allclose(
                result.points[:12][:, :2], points[joined][:, :2], atol=1e-6
            )
            self.assertEqual(result.left, list(range(60, 72)))

    def test_any_kind_of_end_can_turn_but_one_joined_to_other_faces(self):
        """``(bottom, top)`` -> how far each end turns by each choice; the twist is toward the top."""
        sides = 8
        tube, walls = straight_tube(range(7), sides, spins=(0, 0, 0, 0, 20, 40, 60))
        free = {
            "auto": (0, -60),
            "other": (60, 0),
            "both": (30, -30),
            "neither": (0, 0),
        }
        top_only = {**dict.fromkeys(free, (0, -60)), "neither": (0, 0)}
        bottom_only = {**dict.fromkeys(free, (60, 0)), "neither": (0, 0)}
        for kinds, turned in {
            ("open", "open"): free,
            ("capped", "open"): free,
            ("open", "capped"): free,
            ("capped", "capped"): free,
            ("joined", "capped"): top_only,
            ("open", "joined"): bottom_only,
            ("joined", "joined"): dict.fromkeys(free, (0, 0)),
        }.items():
            points, faces = [*tube], [*walls]
            for kind, first in zip(kinds, (0, 6 * sides)):
                loop = list(range(first, first + sides))
                if kind == "capped":
                    faces.append(loop)
                elif kind == "joined":
                    points += [*flange(points, faces, loop)]
            for turn, ends in turned.items():
                with self.subTest(kinds=kinds, turn=turn):
                    x = QuadFlow(np.array(points), faces).straighten(turn).points
                    for first, angle in zip((0, 6 * sides), ends):
                        loop = slice(first, first + sides)
                        expected = tube[loop] @ about((0, 0, 1), angle).T
                        np.testing.assert_allclose(x[loop], expected, atol=1e-6)

    def test_a_cap_rides_its_loop(self):
        for fan in (False, True):
            points, faces = straight_tube(
                range(5), spins=[0, 0, 0, 30, 60], tilts=[0, 0, 0, 0, 0]
            )
            points[48:] = points[48:] @ about((0, 0, 1), 0).T
            if fan:
                points = np.vstack(
                    [points, [(0.2, 0, 4.5)]]
                )  # off the axis, so its turn shows
                faces += [[48 + j, 48 + (j + 1) % 12, 60] for j in range(12)]
            else:
                faces.append(list(range(48, 60)))
            result = QuadFlow(points, faces).straighten()
            self.assertEqual(result.left, [])
            np.testing.assert_allclose(
                result.points[48:60][:, :2], points[:12][:, :2], atol=1e-6
            )
            if fan:
                np.testing.assert_allclose(
                    result.points[60],
                    (
                        0.2 * math.cos(math.radians(-60)),
                        0.2 * math.sin(math.radians(-60)),
                        4.5,
                    ),
                    atol=1e-6,
                )

    def test_a_slash_cut_end_keeps_its_slant_and_the_loops_supporting_it(self):
        heights = [0, 1, 2, 3, 4, 5, 6, 6.15]
        tilts = [0, 0, 0, 0, 0, 0, 40, 40]
        points, faces = straight_tube(heights, tilts=tilts)
        self.assertEqual(QuadFlow(points, faces).straighten().moved, [])

    def test_a_miter_keeps_its_loop(self):
        s = math.sqrt(2)
        rows = [ring(12) + (0, 0, z) for z in (-10, -5)]
        rows.append(ring(12) * (s, 1, 1) @ about((0, 1, 0), 45).T)
        rows.append(ring(12) @ about((0, 1, 0), 90).T + (3, 0, 0))
        points, faces = np.concatenate(rows), tube_faces(4, 12)
        self.assertEqual(QuadFlow(points, faces).straighten().moved, [])

    def test_loops_in_a_bend_too_tight_to_square_do_not_cross(self):
        points, faces, rows = bent_tube(
            steps=8, radius=1.0, sweep=1.15, twist=40, tilt=25
        )
        result = QuadFlow(points, faces).straighten()
        x = result.points.reshape(rows, 10, 3)
        for i in range(rows - 1):
            way = x[i + 1].mean(0) - x[i].mean(0)
            self.assertTrue(
                ((x[i + 1] - x[i]) @ way > 0).all(), f"loops {i} and {i + 1}"
            )

    def test_an_oval_keeps_its_shape(self):
        # Only the edges twist: the duct itself is a straight oval.
        fine = np.linspace(0, 2 * math.pi, 7201)
        oval = np.stack([2 * np.cos(fine), np.sin(fine)], -1)
        at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(oval, axis=0), axis=1))]
        rows = []
        for i in range(7):
            shares = np.mod(np.arange(24) / 24 + 0.02 * i, 1) * at[-1]
            rows.append(
                np.stack(
                    [np.interp(shares, at, oval[:, k]) for k in (0, 1)]
                    + [np.full(24, i)],
                    -1,
                )
            )
        points, faces = np.concatenate(rows), tube_faces(7, 24)
        result = QuadFlow(points, faces).straighten()
        off = lambda p: np.abs((p[:, 0] / 2) ** 2 + p[:, 1] ** 2 - 1).max()  # noqa: E731
        self.assertLess(off(result.points), 0.01)
        x = result.points.reshape(7, 24, 3)
        self.assertGreater(
            np.abs(points.reshape(7, 24, 3)[6] - points[:24])[:, :2].max(), 0.9
        )
        self.assertLess(np.abs(x - x[:1])[:, :, :2].max(), 0.02)

    def test_a_beveled_box_turns_with_its_bevels(self):
        # Four flats, each corner a bevel of three vertices: a slide would cut the corners off.
        corner = [(1.0, 0.8), (0.94, 0.94), (0.8, 1.0)]
        profile = np.vstack(
            [np.c_[corner, np.zeros(3)] @ about((0, 0, 1), 90 * k).T for k in range(4)]
        )
        points, faces = straight_tube(
            range(6), profile=profile, spins=[0, 0, 0, 10, 20, 30]
        )
        x = QuadFlow(points, faces).straighten().points.reshape(6, 12, 3)
        np.testing.assert_allclose(
            x[:, :, :2], np.broadcast_to(profile[:, :2], (6, 12, 2)), atol=1e-6
        )

    def test_a_twisted_square_bar_turns_with_its_corners(self):
        t = np.linspace(-1, 1, 5)[:-1]
        one = np.ones(4)
        square = np.vstack(
            [np.stack(p, -1) for p in ((t, -one), (one, t), (-t, one), (-one, -t))]
        )
        points, faces = straight_tube(
            range(6), profile=np.c_[square, np.zeros(16)], spins=[0, 0, 0, 10, 20, 30]
        )
        x = QuadFlow(points, faces).straighten().points.reshape(6, 16, 3)
        np.testing.assert_allclose(
            x[:, :, :2], np.broadcast_to(square, (6, 16, 2)), atol=1e-6
        )

    def test_a_torus_spreads_the_turn_that_has_nowhere_to_go(self):
        rows = []
        for i in range(16):
            wobble = 25 * math.sin(2 * math.pi * i / 16)
            r = about((0, 1, 0), 360 * i / 16)
            rows.append((ring(8, 1.0) @ about((0, 0, 1), wobble).T + (5, 0, 0)) @ r.T)
        points, faces = np.concatenate(rows), tube_faces(16, 8, closed=True)
        flow = QuadFlow(points, faces)
        self.assertEqual(
            [(t.rings.shape, t.closed) for t in flow.tubes], [((16, 8), True)]
        )
        x = flow.straighten().points.reshape(16, 8, 3)
        local = np.array(
            [(p @ about((0, 1, 0), -360 * i / 16).T) for i, p in enumerate(x)]
        )
        np.testing.assert_allclose(
            local, np.broadcast_to(local[0], local.shape), atol=1e-6
        )

    def test_a_lip_that_folds_back_inside_is_one_tube(self):
        points, faces = straight_tube([0, 1, 2, 3, 3, 2], spins=[0, 15, 30, 45, 45, 45])
        points[48:] *= (0.8, 0.8, 1)  # the lip and the wall inside
        flow = QuadFlow(points, faces)
        self.assertEqual([t.rings.shape for t in flow.tubes], [(6, 12)])
        x = flow.straighten().points.reshape(6, 12, 3)[:, :, :2]
        np.testing.assert_allclose(
            x / np.linalg.norm(x, axis=2)[..., None],
            np.broadcast_to(x[0], x.shape)
            / np.linalg.norm(x[0], axis=1)[None, :, None],
            atol=1e-6,
        )

    def test_a_vertex_pushed_round_its_loop_goes_back_alone(self):
        clean, faces = straight_tube(range(9))
        degrees = np.zeros(len(clean))
        degrees[50] = 14
        result = QuadFlow(pushed(clean, 12, degrees), faces).straighten()
        self.assertEqual(result.moved, [50])
        np.testing.assert_allclose(result.points, clean, atol=1e-9)

    def test_vertices_unevenly_placed_round_flat_loops_line_up(self):
        for points, faces, rows in (
            straight_tube(range(9)) + (9,),
            bent_tube(sides=12),
        ):
            degrees = np.random.default_rng(3).uniform(-8, 8, len(points))
            rough = pushed(points, 12, degrees)
            result = QuadFlow(rough, faces).straighten()

            def kinks(x):
                """How far each vertex stands round from where its line would be, in degrees."""
                x = x.reshape(rows, 12, 3)
                x = x - x.mean(1, keepdims=True)
                clean = points.reshape(rows, 12, 3)
                clean = clean - clean.mean(1, keepdims=True)
                off = np.degrees(2 * np.arcsin(np.linalg.norm(x - clean, axis=2) / 2))
                side = np.sign(
                    np.einsum("ijk,ijk->ij", np.roll(clean, -1, axis=1), x - clean)
                )
                return np.abs(np.diff(off * side, 2, axis=0)).mean()

            self.assertLess(kinks(result.points), 0.25 * kinks(rough))
            loops = result.points.reshape(rows, 12, 3)
            radii = np.linalg.norm(
                loops - points.reshape(rows, 12, 3).mean(1, keepdims=True), axis=2
            )
            np.testing.assert_allclose(radii, 1, atol=1e-9)

    def test_a_pipe_bent_hard_is_still_a_tube(self):
        # A turn about a point on its own wall, of a few loops: outside they turn with the path,
        # inside they hardly move.
        turns, clean, twisted, center = (
            (0, 0, 0, 45, 90, 135, 180, 180, 180),
            [],
            [],
            np.zeros(3),
        )
        for i, turn in enumerate(turns):
            if i:
                center = center + about((0, 1, 0), (turn + turns[i - 1]) / 2) @ (
                    0,
                    0,
                    0.8,
                )
            r = about((0, 1, 0), turn)
            clean.append(ring(12) @ r.T + center)
            twisted.append(ring(12) @ (r @ about((0, 0, 1), 60 * i / 8)).T + center)
        faces = tube_faces(9, 12)
        still = QuadFlow(np.concatenate(clean), faces).straighten()
        self.assertEqual((still.tubes, still.moved, still.left), (1, [], []))
        result = QuadFlow(np.concatenate(twisted), faces).straighten()
        self.assertEqual((result.tubes, result.left), (1, []))
        self.assertAlmostEqual(result.twist, 60, delta=1)

    def test_a_limb_is_left_where_its_lines_would_run_worse(self):
        t = np.linspace(0, 2 * math.pi, 12, endpoint=False)
        for rows in (3, 4, 6):
            for seed in range(20):
                rng = np.random.default_rng(seed)
                loops = []
                for i in range(rows):  # round, but leaning any way and not flat
                    _, b, c = rng.uniform(0, 2 * math.pi, 3)
                    z = 0.7 * i + 0.25 * np.cos(t + b) + 0.1 * np.cos(2 * t + c)
                    loops.append(np.stack([np.cos(t), np.sin(t), z], -1))
                points, faces = np.concatenate(loops), tube_faces(rows, 12)
                flow = QuadFlow(points, faces)
                self.assertEqual(len(flow.tubes), 1)
                inner = np.arange(12, 12 * (rows - 1))
                lines = np.stack([inner - 12, inner, inner + 12], -1)
                views = flow._views(points, flow._facing(points, flow.faces))
                was, now = (
                    np.degrees(np.abs(flow._turns(x, views, lines)[1])).mean()
                    for x in (points, flow.straighten().points)
                )
                self.assertLess(now, was + 0.5, (rows, seed))

    def test_nothing_turns_on_the_order_the_faces_come_in(self):
        rng = np.random.default_rng(0)
        even = straight_tube(range(9), spins=np.linspace(0, 60, 9))
        bend = bent_tube(twist=50, tilt=20)[:2]
        oval = straight_tube(
            range(8), spins=np.linspace(0, 40, 8), profile=ring(16, 1, (1.6, 1))
        )
        for points, faces in (even, bend, oval, panel()[:2]):
            first = QuadFlow(points, faces).straighten().points
            for _ in range(4):
                mixed = [
                    faces[i][k:] + faces[i][:k]
                    for i in rng.permutation(len(faces))
                    for k in (int(rng.integers(4)),)
                ]
                np.testing.assert_allclose(
                    QuadFlow(points, mixed).straighten().points, first, atol=1e-9
                )

    def test_of_two_ends_as_good_the_one_with_the_first_vertex_stays(self):
        points, faces = straight_tube(range(9), spins=np.linspace(0, 60, 9))
        for turn, still in (("auto", slice(0, 12)), ("other", slice(-12, None))):
            result = QuadFlow(points, faces).straighten(turn)
            np.testing.assert_allclose(result.points[still], points[still], atol=1e-9)

    def test_near_circles_become_circles_within_the_tolerance_only(self):
        near = ring(12, shape=(1.0, 0.94))
        far = ring(12, shape=(1.0, 0.6))
        points, faces = straight_tube(range(4), profile=near)
        points[36:] = far + (0, 0, 3)
        spread = lambda p: np.ptp(np.linalg.norm(p[:, :2], axis=1))  # noqa: E731
        kept = QuadFlow(points, faces).straighten()
        self.assertEqual(kept.moved, [])
        made = QuadFlow(points, faces).straighten(circularize=0.05).points
        for i in range(3):
            self.assertLess(spread(made[i * 12 : i * 12 + 12]), 1e-9)
        np.testing.assert_allclose(made[36:], points[36:], atol=1e-9)

    def test_crowded_vertices_do_not_pull_a_loop_off_its_center(self):
        t = np.r_[np.linspace(0, 0.6, 7), np.linspace(1.2, 5.6, 8)]
        profile = np.stack([np.cos(t), np.sin(t), 0 * t], -1)
        points, faces = straight_tube(
            range(6), spins=[0, 0, 0, 0, 40, 80], profile=profile
        )
        x = QuadFlow(points, faces).straighten().points.reshape(6, 15, 3)
        np.testing.assert_allclose(
            x[:, :, :2], np.broadcast_to(profile[:, :2], (6, 15, 2)), atol=1e-6
        )

    def test_only_the_vertices_given_move(self):
        points, faces = straight_tube(range(9), spins=[0, 0, 0, 25, 5, 40, 60, 60, 60])
        free = list(range(36, 72))  # loops 3 to 5: held between loops 2 and 6
        result = QuadFlow(points, faces, vertices=free).straighten()
        self.assertEqual(sorted(set(result.moved) - set(free)), [])
        for i, angle in zip((3, 4, 5), (15, 30, 45)):
            expected = (ring(12) @ about((0, 0, 1), angle).T)[:, :2]
            np.testing.assert_allclose(
                result.points[i * 12 : i * 12 + 12][:, :2], expected, atol=1e-6
            )

    def test_a_plate_with_a_hole_keeps_its_outline(self):
        for sizes in (
            {},
            {"at": 1.5},
            {"sides": 8},
            {"sides": 32},
            {"width": 2.0, "height": 2.0, "thick": 1.0},
            {"width": 4.0, "sides": 32},
        ):
            for spacing in (0, 1):
                with self.subTest(sizes=sizes, spacing=spacing):
                    points, faces = plate_with_hole(**sizes)
                    result = QuadFlow(points, faces).straighten(spacing=spacing)
                    self.assertEqual(result.moved, [])

    def test_loops_round_an_off_center_hole_stay_in_their_face(self):
        for shift in (0.3, 0.6, 0.8, 0.9):
            loops = [ring(16, 2 - t) + (shift * t, 0, 0) for t in np.linspace(0, 1, 5)]
            faces = tube_faces(5, 16)
            result = QuadFlow(np.concatenate(loops), faces).straighten()
            self.assertEqual((result.tubes, result.moved), (0, []), shift)

    @staticmethod
    def _section(z, slant, sides=16, wave=0.0):
        """A round pipe's wall cut at *z* on a slant, or in a wave: every vertex on the wall."""
        r = ring(sides)
        t = np.arctan2(r[:, 1], r[:, 0])
        return (
            r
            + np.c_[
                0 * t,
                0 * t,
                z + r[:, 1] * math.tan(math.radians(slant)) + wave * np.sin(3 * t),
            ]
        )

    def test_loops_cut_on_a_slant_or_a_wave_square_up_on_the_wall(self):
        for slant, wave in ((30, 0), (45, 0), (0, 0.3), (20, 0.2)):
            with self.subTest(slant=slant, wave=wave):
                loops = [
                    self._section(3.0 * i, *((slant, 16, wave) if i == 2 else (0,)))
                    for i in range(5)
                ]
                result = QuadFlow(np.concatenate(loops), tube_faces(5, 16)).straighten()
                x = result.points.reshape(5, 16, 3)
                np.testing.assert_allclose(
                    np.linalg.norm(x[..., :2], axis=2), 1, atol=1e-6
                )
                np.testing.assert_allclose(x[2, :, 2], 6, atol=1e-6)

    def test_a_mitered_run_that_turns_in_more_than_one_plane_is_in_order(self):
        for path in (
            [(0, 0, 0), (0, 0, 4), (4, 0, 4), (4, 4, 4)],
            [(0, 0, 0), (0, 0, 5), (3, 0, 8), (3, 3, 11), (3, 9, 11)],
        ):
            for name, profile in (
                ("round", ring(12, 0.5)),
                ("square", box_loop(1, 1, 8)),
                ("flat", box_loop(2, 1, 8)),
            ):
                with self.subTest(path=len(path), profile=name):
                    points, faces = mitered(path, profile)
                    self.assertEqual(QuadFlow(points, faces).straighten().moved, [])

    def test_a_coil_is_in_order(self):
        for name, profile in (
            ("round", ring(8, 0.3)),
            ("square", box_loop(0.5, 0.5, 4)),
        ):
            for pitch in (1.5, 6.0):
                with self.subTest(profile=name, pitch=pitch):
                    points, faces = spring(profile, pitch=pitch)
                    self.assertEqual(QuadFlow(points, faces).straighten().moved, [])

    def test_a_swept_wing_and_its_winglet_are_in_order(self):
        # Sections parallel to the root, slid back along the sweep, then bent up at the tip.
        section = ring(12, 1.0, (1.0, 0.15))
        span = [(float(i), 0.0, 0.0) for i in range(6)]
        for i in range(1, 6):
            a = math.radians(75 * i / 5)
            span.append((5 + math.sin(a), 1 - math.cos(a), 75.0 * i / 5))
        for taper in (0.0, 0.05, 0.08):
            with self.subTest(taper=taper):
                rows = [
                    section * (1 - taper * i) @ about((1, 0, 0), -turn).T
                    + (0.6 * i, up, along)
                    for i, (along, up, turn) in enumerate(span)
                ]
                result = QuadFlow(
                    np.concatenate(rows), tube_faces(len(rows), 12)
                ).straighten()
                self.assertEqual(result.moved, [])

    def test_a_twisted_coil_is_untwisted(self):
        points, faces = spring(ring(8, 0.3))
        rows = points.reshape(-1, 8, 3)
        spun = []
        for i, row in enumerate(rows):
            middle = row.mean(0)
            normal = unit(
                np.cross(row - middle, np.roll(row - middle, -1, axis=0)).sum(0)
            )
            spun.append((row - middle) @ about(normal, 200 * i / len(rows)).T + middle)
        spun = np.concatenate(spun)

        def lengthwise(p):
            return np.linalg.norm(np.diff(p.reshape(-1, 8, 3), axis=0), axis=2).sum()

        result = QuadFlow(spun, faces).straighten()
        self.assertLess(lengthwise(result.points), lengthwise(points) * 1.001)

    def test_loops_that_lean_gradually_into_a_tilted_end_square_up(self):
        tilts = np.r_[0, 0, np.linspace(0, 40, 8)]
        points, faces = straight_tube(range(10), tilts=tilts)
        result = QuadFlow(points, faces).straighten()
        left = leans(result.points, 10, 12)
        self.assertGreater(leans(points, 10, 12)[2:-1].max(), 30)
        self.assertLess(left[:-1].max(), 0.5)
        self.assertAlmostEqual(left[-1], 40, delta=0.5, msg="the end keeps its own cut")

    def test_a_loop_turned_in_a_narrowing_tube_squares_up(self):
        for lean in (12, 25):
            with self.subTest(lean=lean):
                sizes, tilts = 1.6 * 0.8 ** np.arange(8), np.zeros(8)
                tilts[4] = lean
                rows = [
                    ring(12, size) @ about((1, 0, 0), tilt).T + (0, 0, i)
                    for i, (size, tilt) in enumerate(zip(sizes, tilts))
                ]
                result = QuadFlow(np.concatenate(rows), tube_faces(8, 12)).straighten()
                self.assertLess(leans(result.points, 8, 12).max(), 0.5)

    def test_tilted_loops_square_up_where_the_tube_narrows_through_its_bend(self):
        # What the areas say of a tilt and of the narrowing run together: the loops' shape tells.
        def neck(steps, taper, tilt, twist, sides=10, sweep=110.0, radius=2.2):
            rows = []
            for i in range(-2, steps + 4):
                share = min(max(i, 0), steps + 1) / (steps + 1)
                a = math.radians(sweep * share)
                way = np.array((math.sin(a), 0, math.cos(a)))
                center = radius * np.array((1 - math.cos(a), 0, math.sin(a)))
                center = center + 1.5 * (min(i, 0) + max(i - steps - 1, 0)) * way
                turn = sweep * share - tilt * math.sin(math.pi * share)
                r = about((0, 1, 0), turn) @ about((0, 0, 1), twist * share)
                rows.append(ring(sides, 1.8 * (1 - taper * share)) @ r.T + center)
            return np.concatenate(rows), tube_faces(len(rows), sides)

        for steps, taper, tilt in (
            (4, 0.15, 25),
            (5, 0.25, 35),
            (6, 0.1, 35),
            (6, 0.15, 25),
        ):
            with self.subTest(steps=steps, taper=taper, tilt=tilt):
                points, faces = neck(steps, taper, tilt, 48)
                plain, _ = neck(steps, taper, 0, 0)
                ends = [
                    QuadFlow(points, faces).straighten(turn)
                    for turn in ("auto", "other")
                ]
                self.assertAlmostEqual(ends[0].twist, 48, places=3)
                self.assertLess(min(np.abs(r.points - plain).max() for r in ends), 1e-6)

    def test_a_rim_whose_loops_nearly_all_lean_keeps_its_wall(self):
        # One loop of twenty stands square. What it looks like says nothing of the rest, which cut
        # the wall at a lean that comes and goes, through a section that swells.
        rows, count = [], 20
        for i in range(count):
            a = 2 * math.pi * i / count
            slant = math.tan(math.radians(40) * math.sin(math.pi * i / count) ** 2) / 3
            section = ring(8, 0.5, (1.0, 0.6 + 0.2 * math.sin(a)))
            around = a + slant * section[:, 1]
            across = 3 + section[:, 0]
            rows.append(
                np.c_[across * np.cos(around), across * np.sin(around), section[:, 1]]
            )
        x = (
            QuadFlow(np.concatenate(rows), tube_faces(count, 8, closed=True))
            .straighten()
            .points
        )
        across, around = np.hypot(x[:, 0], x[:, 1]) - 3, np.arctan2(x[:, 1], x[:, 0])
        off = np.hypot(across / 0.5, x[:, 2] / (0.5 * (0.6 + 0.2 * np.sin(around)))) - 1
        self.assertLess(np.abs(off).max(), 0.05)

    def test_a_cut_beside_a_pinch_is_told_from_it(self):
        # On one straight pipe: a loop cut on a slant (every vertex on the wall), next to one
        # turned as a whole (off the wall). Only the turned one has lost its width.
        cut = (
            ring(16)
            + np.c_[
                np.zeros((16, 2)), ring(16)[:, 1] * math.tan(math.radians(30)) + 3.0
            ]
        )
        turned = ring(16) @ about((1, 0, 0), -25).T + (0, 0, 5)
        rows = (
            [ring(16) + (0, 0, z) for z in (0, 1.5)]
            + [cut, turned]
            + [ring(16) + (0, 0, z) for z in (7, 8.5)]
        )
        result = QuadFlow(np.concatenate(rows), tube_faces(6, 16)).straighten()
        width = np.linalg.norm(result.points[:, :2], axis=1)
        np.testing.assert_allclose(width, 1.0, atol=0.01)

    def test_an_oval_turned_as_a_whole_turns_back(self):
        # Here the duct's own shape corkscrews, its edges with it.
        oval = ring(16, 1.0, (1.5, 0.75))
        points, faces = straight_tube(
            range(9), spins=np.linspace(0, 60, 9), profile=oval
        )
        result = QuadFlow(points, faces).straighten(turn="other")
        straight, _ = straight_tube(range(9), profile=oval)
        # Whichever end it settles on, every loop stands over the first.
        x = result.points.reshape(9, 16, 3)
        np.testing.assert_allclose(
            x[:, :, :2], np.repeat(x[:1, :, :2], 9, axis=0), atol=1e-3
        )
        width = np.linalg.norm(x[0, :, :2], axis=1)
        np.testing.assert_allclose(
            np.sort(width),
            np.sort(np.linalg.norm(straight[:16, :2], axis=1)),
            atol=1e-6,
        )

    def test_a_tight_bend_with_uneven_loops_is_still_a_tube(self):
        steps, rng = 8, np.random.default_rng(1)
        for name, profile in (("round", ring(12)), ("oval", ring(16, 1.0, (1.3, 0.7)))):
            with self.subTest(profile=name):
                sweep, rows = np.abs(profile[:, 0]).max() * 1.3, []
                path = [((0, 0, -z), 0.0) for z in (4.0, 2.5, 1.2)]
                for i in range(steps + 1):
                    a = math.pi / 2 * i / steps
                    path.append(
                        (
                            (sweep - sweep * math.cos(a), 0, sweep * math.sin(a)),
                            90 * i / steps,
                        )
                    )
                path += [((sweep + z, 0, sweep), 90.0) for z in (1.2, 2.5, 4.0)]
                for center, turn in path:
                    r = about((0, 1, 0), turn) @ about((0, 0, 1), rng.uniform(-6, 6))
                    rows.append(profile @ r.T + center)
                result = QuadFlow(
                    np.concatenate(rows), tube_faces(len(path), len(profile))
                ).straighten()
                self.assertEqual((result.tubes, result.left), (1, []))
                self.assertGreater(len(result.moved), 0)

    def test_a_sheared_duct_keeps_its_parallel_loops(self):
        points = np.concatenate([ring(16) + (0.5 * i, 0, i) for i in range(6)])
        self.assertEqual(QuadFlow(points, tube_faces(6, 16)).straighten().moved, [])

    def test_loops_that_lean_to_a_cut_end_do_not_bulge(self):
        slants = (0, 0, 10, 20, 30, 45)
        loops = [self._section(1.5 * i, slant) for i, slant in enumerate(slants)]
        result = QuadFlow(np.concatenate(loops), tube_faces(6, 16)).straighten()
        np.testing.assert_allclose(
            np.linalg.norm(result.points[:, :2], axis=1), 1, atol=1e-6
        )
        self.assertStays(result, np.concatenate(loops), range(80, 96), "the cut")

    def test_rounding_a_loop_keeps_the_tube_round_at_a_miter_and_a_cut(self):
        loops = [ring(16) + (0, 0, z) for z in (0.0, 2.0, 4.0)]
        loops.append(self._section(8.0, 45))
        turn = about((1, 0, 0), 90)
        loops += [ring(16) @ turn.T + (0, -d, 8) for d in (4.0, 6.0, 8.0)]
        cut = [self._section(0.0, 30)] + [ring(16) + (0, 0, z) for z in (3.0, 5.0)]
        for name, rows in (("miter", loops), ("cut", cut)):
            points = np.concatenate(rows)
            result = QuadFlow(points, tube_faces(len(rows), 16)).straighten(
                circularize=0.1
            )
            np.testing.assert_allclose(result.points, points, atol=1e-6, err_msg=name)

    def test_a_cap_outside_the_faces_given_holds_its_loop(self):
        points, faces = straight_tube(range(5), 8, spins=(0, 0, 0, 30, 60))
        points = np.vstack([points, (0, 0, 4.0)])
        fan = [[32 + j, 32 + (j + 1) % 8, 40] for j in range(8)]
        result = QuadFlow(points, faces + fan, region=range(len(faces))).straighten()
        self.assertStays(result, points, range(32, 41))

    def test_a_loop_another_face_touches_at_one_vertex_stays(self):
        points, faces = straight_tube(range(5), 8, spins=(0, 0, 0, 30, 60))
        points = np.vstack([points, (3, 0, 5.0), (3, 1, 5.0)])
        result = QuadFlow(points, faces + [[32, 40, 41]]).straighten()
        self.assertStays(result, points, range(32, 42))

    def test_a_tube_with_a_loop_drawn_to_a_point_is_left(self):
        points, faces = straight_tube(range(5), 8, spins=(0, 0, 0, 30, 60))
        points[32:40] = (0, 0, 4)
        result = QuadFlow(points, faces).straighten()
        self.assertEqual((result.tubes, result.moved), (0, []))

    def test_a_dense_disc_is_passed_over_quickly(self):
        loops = np.concatenate([ring(60, 1 + 0.05 * i) for i in range(120)])
        start = time.process_time()  # the work's own: a busy machine is no fault of it
        self.assertEqual(QuadFlow(loops, tube_faces(120, 60)).straighten().tubes, 0)
        self.assertLess(time.process_time() - start, 10)

    def test_faces_given_hold_their_border_with_the_rest(self):
        points, faces = straight_tube(range(9), spins=[0, 0, 0, 25, 5, 40, 60, 60, 60])
        region = range(2 * 12, 6 * 12)
        result = QuadFlow(points, faces, region=region).straighten()
        self.assertEqual(sorted({v // 12 for v in result.moved}), [3, 4, 5])


class TestSpacing(unittest.TestCase):
    """Loops slid along the path to an even spacing."""

    @staticmethod
    def middles(points, sides):
        x = np.asarray(points).reshape(-1, sides, 3)
        return x.mean(1), np.linalg.norm(x - x.mean(1)[:, None], axis=2)

    def test_off_unless_asked(self):
        points, faces = straight_tube([0, 1, 4, 5, 9, 10])
        self.assertEqual(QuadFlow(points, faces).straighten().moved, [])

    def test_a_straight_tube_is_spaced_evenly_all_or_part_of_the_way(self):
        heights = np.array([0, 1, 4, 5, 9, 10.0])
        points, faces = straight_tube(heights)
        flow = QuadFlow(points, faces)
        for amount in (1, 0.5):
            middles, radii = self.middles(flow.straighten(spacing=amount).points, 12)
            wanted = (1 - amount) * heights + amount * np.linspace(0, 10, 6)
            np.testing.assert_allclose(middles[:, 2], wanted, atol=0.01)
            np.testing.assert_allclose(radii, 1, atol=1e-6)

    def test_either_winding_and_either_order_give_the_same(self):
        points, faces = straight_tube([0, 1, 4, 5, 9, 10])
        wanted = QuadFlow(points, faces).straighten(spacing=1).points
        turned = QuadFlow(points, [f[::-1] for f in faces]).straighten(spacing=1).points
        np.testing.assert_allclose(turned, wanted, atol=1e-9)

    def test_a_bend_keeps_its_loops_close_and_its_shape(self):
        points, faces, _ = bent_tube(steps=8, twist=50, tilt=25)
        flow = QuadFlow(points, faces)
        before, _ = self.middles(points, 10)
        middles, radii = self.middles(flow.straighten(spacing=1).points, 10)
        np.testing.assert_allclose(radii, 1, atol=0.02)
        for p in middles:  # on the path the pipe had
            off = min(
                np.linalg.norm(
                    p
                    - (
                        a
                        + np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
                        * (b - a)
                    )
                )
                for a, b in zip(before, before[1:])
            )
            self.assertLess(off, 0.05)
        gaps = np.linalg.norm(np.diff(middles, axis=0), axis=1)
        bend = [g for g, p in zip(gaps, middles) if p[2] > 0.5 and p[0] < 3.5]
        self.assertLess(max(bend), 0.7 * max(gaps))
        steps = np.maximum(gaps[1:] / gaps[:-1], gaps[:-1] / gaps[1:])
        self.assertLess(steps.max(), 1.6)  # no gap much wider than the one beside it

    def test_loops_that_shape_the_tube_stay(self):
        # An end's support, a step up in width with its own, and loops free between.
        heights = [0, 0.1, 1, 1.4, 4, 4.1, 4.2, 4.3, 5, 8, 9]
        points, faces = straight_tube(heights)
        x = points.reshape(11, 12, 3)
        x[6:, :, :2] *= 1.5
        middles, radii = self.middles(
            QuadFlow(points, faces).straighten(spacing=1).points, 12
        )
        for i in (0, 1, 4, 5, 6, 7, 10):
            self.assertAlmostEqual(middles[i, 2], heights[i], places=6, msg=f"loop {i}")
        np.testing.assert_allclose(np.diff(middles[1:5, 2]), 1.3, atol=0.02)
        np.testing.assert_allclose(radii[6:], 1.5, atol=1e-6)

    def test_a_slash_cut_is_not_carried_down_the_tube(self):
        heights = np.array([0, 0.5, 1, 1.5, 6.0])
        points, faces = straight_tube(heights)
        end = points[48:]
        end[:, 2] += (
            end[:, 0] * 0.8
        )  # the wall cut on a slant: an oval edge, a round pipe
        result = QuadFlow(points, faces).straighten(spacing=1)
        np.testing.assert_allclose(result.points[48:], end, atol=1e-9)
        x = result.points.reshape(5, 12, 3)
        for i in range(1, 4):
            np.testing.assert_allclose(
                np.linalg.norm(x[i, :, :2], axis=1), 1, atol=1e-6
            )
            self.assertLess(np.ptp(x[i, :, 2]), 0.05)
        self.assertGreater(x[3, :, 2].mean(), 3)

    def test_a_torus_is_spaced_all_the_way_round(self):
        angles = 360 * (np.arange(16) + 0.35 * np.sin(np.arange(16) * math.pi / 2)) / 16
        points = np.concatenate(
            [(ring(8) + (5, 0, 0)) @ about((0, 1, 0), a).T for a in angles]
        )
        result = QuadFlow(points, tube_faces(16, 8, closed=True)).straighten(spacing=1)
        middles, radii = self.middles(result.points, 8)
        gaps = np.linalg.norm(np.roll(middles, -1, axis=0) - middles, axis=1)
        self.assertLess(np.ptp(gaps), 0.05 * gaps.mean())
        np.testing.assert_allclose(radii, 1, atol=1e-6)


class TestPanels(unittest.TestCase):
    def test_a_waved_panel_runs_straight_on_its_own_surface(self):
        points, faces, straight = panel()
        result = QuadFlow(points, faces).straighten()
        self.assertEqual((result.tubes, result.panels, result.left), (0, 1, []))
        self.assertGreater(np.linalg.norm(points - straight, axis=1).max(), 0.3)
        self.assertLess(np.linalg.norm(result.points - straight, axis=1).max(), 0.06)
        x = result.points
        self.assertLess(
            np.abs(x[:, 1] - 2 * np.sin(math.pi * x[:, 0] / 10)).max(), 0.01
        )

    def test_a_curved_panel_drawn_straight_in_plan_stays(self):
        u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
        for height in (0.3, 0.5):
            for x, y in ((u, v), (u**1.8, v**1.5)):
                points = np.stack(
                    [x, y, height * np.sin(3 * x) * np.cos(2 * y)], -1
                ).reshape(-1, 3)
                self.assertEqual(
                    QuadFlow(points, grid_faces(9, 7)).straighten().moved, []
                )

    def test_the_outline_stays(self):
        points, faces, _ = panel()
        moved = {(v // 13, v % 13) for v in QuadFlow(points, faces).straighten().moved}
        self.assertTrue(all(0 < i < 8 and 0 < j < 12 for i, j in moved))

    def test_no_face_flips(self):
        points, faces, _ = panel(wave=0.055)
        result = QuadFlow(points, faces).straighten()
        holds_shape(self, points, faces, result.points, 0.5)

    def test_a_regular_grid_stays_whatever_its_relief(self):
        u, v = np.meshgrid(np.arange(21.0), np.arange(21.0))
        plateau = ((abs(u - 10) <= 2) & (abs(v - 10) <= 2)) * 1.0
        bump = 3 * np.exp(-((u - 8) ** 2 + (v - 12) ** 2) / 12)
        for name, z in (
            ("plateau", plateau),
            ("bump", bump),
            ("wall", plateau * 6),
            ("ridge out of the border", 2 * np.exp(-((u - 10) ** 2) / 6 - v / 4)),
        ):
            points = np.stack([u, v, z], -1).reshape(-1, 3)
            result = QuadFlow(points, grid_faces(21, 21)).straighten()
            shift = np.linalg.norm(result.points - points, axis=1).max()
            self.assertLess(shift, 0.03, name)

    def test_a_plateau_keeps_its_edges_on_an_uneven_grid(self):
        u, v = np.meshgrid(np.arange(21.0), np.arange(21.0))
        inside = (np.minimum(u, 20 - u) > 0) & (np.minimum(v, 20 - v) > 0)
        top = (abs(u - 10) <= 3) & (abs(v - 10) <= 3)
        rim = top & ((abs(u - 10) == 3) | (abs(v - 10) == 3))
        wave = 0.3 * (inside & ~top & ~((abs(u - 10) <= 4) & (abs(v - 10) <= 4)))
        points = np.stack(
            [u + wave * np.sin(2 * v), v + wave * np.sin(2 * u), top * 1.0], -1
        )
        flat = points.reshape(-1, 3)
        result = QuadFlow(flat, grid_faces(21, 21)).straighten()
        np.testing.assert_allclose(
            result.points[rim.ravel()], flat[rim.ravel()], atol=1e-9
        )
        x = result.points.reshape(21, 21, 3)
        self.assertLess(np.abs(x[..., 0] - u).max(), 0.5 * 0.3)

    def test_no_face_flips_on_a_sheared_uneven_panel(self):
        def signs(p):
            a, b, c, d = (p[np.array(faces)[:, k]] for k in range(4))
            return np.stack(
                [
                    np.cross(q - o, r - o)[:, 2]
                    for o, q, r in ((a, b, d), (b, c, a), (c, d, b), (d, a, c))
                ]
            )

        faces = grid_faces(9, 9)
        moved = tried = 0
        for seed in range(120):
            rng = np.random.default_rng(seed)
            u, v = np.meshgrid(np.arange(9.0), np.arange(9.0))
            jitter = rng.uniform(-0.38, 0.38, (2, 9, 9))
            jitter[:, [0, -1]] = jitter[:, :, [0, -1]] = 0
            u, v = u + jitter[0], v + jitter[1]
            points = np.stack([u + 2 * v, v, 0 * u], -1).reshape(-1, 3)
            if signs(points).min() <= 0:
                continue
            tried += 1
            result = QuadFlow(points, faces).straighten()
            moved += bool(result.moved)
            self.assertGreater(signs(result.points).min(), 0, seed)
        self.assertGreater(tried, 5)
        self.assertGreater(moved, tried / 2)

    def test_a_crease_keeps_its_vertices(self):
        # A roof: its ridge runs down column 6.
        def roof(u, v):
            return (10 * u, 3 - 6 * abs(u - 0.5), 6 * v)

        points, faces, _ = panel(surface=roof)
        points = points.reshape(9, 13, 3)
        points[:, 6] = [roof(0.5, p[2] / 6) for p in points[:, 6]]
        x = QuadFlow(points.reshape(-1, 3), faces).straighten().points.reshape(9, 13, 3)
        np.testing.assert_allclose(x[:, 6, 1], 3, atol=1e-6)
        np.testing.assert_allclose(
            x[..., 1], 3 - 0.6 * np.abs(x[..., 0] - 5), atol=1e-3
        )

    def test_a_pole_parts_the_panels_and_stays(self):
        # Three 6x6 patches about one corner of a cube: a valence-3 pole.
        points, index, faces = [], {}, []

        def vertex(p):
            key = tuple(np.round(p, 6))
            if key not in index:
                index[key] = len(points)
                points.append(np.array(p, float))
            return index[key]

        for axis in range(3):
            a, b = (axis + 1) % 3, (axis + 2) % 3

            def at(i, j):
                p = [0.0, 0.0, 0.0]
                p[a], p[b] = i, j
                return vertex(p)

            faces += [
                [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]
                for i in range(6)
                for j in range(6)
            ]
        straight = np.array(points)
        rng = np.random.default_rng(1)
        waved = straight.copy()
        inside = [
            i for i, p in enumerate(straight) if (p == 0).sum() == 1 and p.max() < 6
        ]
        for i in inside:
            waved[i] += rng.normal(scale=0.15, size=3) * (straight[i] != 0)
        flow = QuadFlow(waved, faces)
        self.assertEqual(sorted(p.grid.shape for p in flow.panels), [(7, 7)] * 3)
        result = flow.straighten()
        self.assertLess(np.abs(result.points - straight).max(), 0.05)
        self.assertEqual(set(result.moved) - set(inside), set())

    def test_an_inner_corner_parts_the_panels(self):
        points, faces, _ = panel(7, 7, surface=lambda u, v: (u, v, 0))
        faces = [
            f for k, f in enumerate(faces) if not (k // 6 >= 3 and k % 6 >= 3)
        ]  # an L
        result = QuadFlow(points, faces).straighten()
        self.assertEqual(result.left, [])
        self.assertGreaterEqual(result.panels, 2)

    def test_the_vertices_of_one_edge_run(self):
        points, faces, _ = panel(surface=lambda u, v: (10 * u, 0, 6 * v), wave=0)
        run = [i * 13 + 5 for i in range(1, 8)]
        points[run, 0] += 0.3 * np.sin(np.arange(7))
        result = QuadFlow(points, faces, vertices=run).straighten()
        self.assertEqual(set(result.moved) - set(run), set())
        np.testing.assert_allclose(result.points[run, 0], 10 * 5 / 12, atol=1e-3)


class TestLeft(unittest.TestCase):
    def test_a_mesh_made_of_triangles_is_left_and_named(self):
        for halvings in (
            1,
            2,
            3,
        ):  # five or six edges at each vertex, as a scan has them
            points, faces = ball_of_triangles(halvings)
            result = QuadFlow(points, faces).straighten()
            self.assertEqual((result.moved, result.left), ([], list(range(len(faces)))))
            self.assertEqual((result.tubes, result.panels, result.crossings), (0, 0, 0))

    def test_loops_round_a_hole_in_a_plate_are_no_tube(self):
        rows = [ring(12, r) + (0.05 * r, 0, 0) for r in (1, 2, 3, 4)]
        result = QuadFlow(np.concatenate(rows), tube_faces(4, 12)).straighten()
        self.assertEqual((result.tubes, result.moved), (0, []))

    def test_a_block_keeps_its_shape(self):
        # A subdivided box: closed loops all round, and nothing twisted.
        points, faces = block(np.linspace(-1, 1, 5), lambda p: p * (1, 2, 3))
        result = QuadFlow(points, faces).straighten(circularize=0.05)
        self.assertLess(np.abs(result.points - points).max(), 1e-9)

    def test_a_beveled_block_stays_as_it_was(self):
        for segments in (1, 2, 3):
            arc = np.tan(np.linspace(0, 1, segments + 1) * math.pi / 4) * 0.2

            def rounded(p):
                core = np.clip(p, -0.8, 0.8)
                return core * (1, 2, 3) + 0.2 * unit(p - core)

            cuts = np.r_[-0.8 - arc[::-1], -0.3, 0.3, 0.8 + arc]
            points, faces = block(cuts, rounded)
            result = QuadFlow(points, faces).straighten()
            self.assertEqual(result.moved, [], segments)

    def test_nothing_to_read(self):
        result = QuadFlow([], []).straighten()
        self.assertEqual(
            (result.moved, result.tubes, result.panels, result.left), ([], 0, 0, [])
        )

    def test_a_dense_mesh_takes_seconds(self):
        points, faces = straight_tube(
            np.arange(600) * 0.2, sides=120, spins=np.arange(600) * 0.3
        )
        start = time.process_time()  # the work's own: a busy machine is no fault of it
        result = QuadFlow(points, faces).straighten()
        self.assertEqual(result.tubes, 1)
        self.assertLess(time.process_time() - start, 30)


class TestCrossings(unittest.TestCase):
    """The mesh neither shape fits: four edges meet at most vertices, and poles part the rest."""

    @staticmethod
    def _astray(points, reference, faces):
        """The mean angle between each edge and the same one of *reference*, in degrees."""
        edges = np.array(
            sorted({tuple(sorted(e)) for f in faces for e in zip(f, f[1:] + f[:1])})
        )
        a, b = (p[edges[:, 1]] - p[edges[:, 0]] for p in (points, reference))
        cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        return np.degrees(np.arccos(np.clip(cos, -1, 1))).mean()

    def test_a_wobbled_ball_runs_straight_and_stays_a_ball(self):
        clean, faces = block(np.tan(np.linspace(-1, 1, 9) * math.pi / 4), unit)
        points = wobbled(clean, faces, 0.05, unit)
        result = QuadFlow(points, faces).straighten()
        self.assertLess(
            self._astray(result.points, clean, faces),
            0.6 * self._astray(points, clean, faces),
        )
        self.assertGreater(
            np.linalg.norm(result.points, axis=1).min(), 0.97
        )  # a face's middle is
        self.assertLess(np.linalg.norm(result.points, axis=1).max(), 1 + 1e-9)
        holds_shape(self, clean, faces, result.points, 1)
        self.assertEqual(result.left, [])
        self.assertGreater(result.crossings, 300)

    def test_a_pole_holds_only_itself(self):
        clean, faces = block(np.linspace(-1, 1, 9), unit)
        points = wobbled(clean, faces, 0.05, unit)
        result = QuadFlow(points, faces).straighten()
        poles = np.flatnonzero(np.isclose(np.abs(clean), 3**-0.5).all(1))
        self.assertEqual(len(poles), 8)
        self.assertTrue(set(poles).isdisjoint(result.moved))
        self.assertGreater(len(result.moved), 0.8 * len(points))

    def test_a_clean_ball_barely_moves(self):
        points, faces = block(np.tan(np.linspace(-1, 1, 9) * math.pi / 4), unit)
        result = QuadFlow(points, faces).straighten()
        self.assertLess(
            np.linalg.norm(result.points - points, axis=1).max(), 0.05 * 0.25
        )

    def test_a_block_keeps_its_edges_sharp(self):
        points, faces = block(np.linspace(-1, 1, 7))
        moved = points.copy()
        on_edge = (np.abs(points) > 1 - 1e-9).sum(1) == 2
        for v in np.flatnonzero(on_edge)[::2]:  # slid along the edge it stands on
            along = int(np.argmin(np.abs(points[v]) > 1 - 1e-9))
            moved[v, along] += 0.08
        result = QuadFlow(moved, faces).straighten()
        self.assertTrue(result.moved)
        far = np.sort(np.abs(result.points), axis=1)
        self.assertLess(np.abs(far[on_edge, 1:] - 1).max(), 1e-9)  # still on its edge
        self.assertLess(
            np.abs(far[:, 2] - 1).max(), 1e-9
        )  # and the rest on their sides

    def test_no_face_turns_over(self):
        clean, faces = block(np.linspace(-1, 1, 9), unit)
        for seed in range(6):
            points = wobbled(clean, faces, 0.09, unit, seed)
            before, after = (
                QuadFlow._facing(p, faces)
                for p in (points, QuadFlow(points, faces).straighten().points)
            )
            self.assertFalse(((before * after).sum(1) < 0).any(), seed)

    def test_the_vertices_picked_are_all_that_move(self):
        clean, faces = block(np.linspace(-1, 1, 9), unit)
        points = wobbled(clean, faces, 0.05, unit)
        picked = [v for v in range(len(points)) if clean[v, 2] > 0.5]
        moved = QuadFlow(points, faces, vertices=picked).straighten().moved
        self.assertTrue(moved)
        self.assertLessEqual(set(moved), set(picked))

    def test_a_quad_cut_in_two_is_still_that_quad(self):
        points, faces = straight_tube(range(6), spins=[0, 0, 20, 40, 60, 60])
        whole = QuadFlow(points, faces).straighten()
        for which in ([20], [5, 17, 40], range(len(faces))):
            cut = halved(faces, which)
            result = QuadFlow(points, cut).straighten()
            self.assertEqual((result.tubes, result.left), (1, []))
            np.testing.assert_allclose(result.points, whole.points, atol=1e-9)
            self.assertEqual(QuadFlow(points, cut).tubes[0].faces, set(range(len(cut))))

    def test_a_panel_with_some_quads_cut_runs_as_one(self):
        points, faces, _ = panel()
        whole = QuadFlow(points, faces).straighten()
        for which in ([30, 71], range(len(faces))):
            result = QuadFlow(points, halved(faces, which)).straighten()
            self.assertEqual((result.panels, result.left), (1, []))
            # Where a quad is not flat, the way it is cut says which surface it has.
            np.testing.assert_allclose(result.points, whole.points, atol=3e-3)

    def test_a_real_triangle_ends_its_line_only(self):
        points, faces, _ = panel()
        a, b, c, d = faces.pop(30)
        points = np.vstack([points, points[[a, b, c, d]].mean(0)])
        faces += [
            [a, b, len(points) - 1],
            [b, c, len(points) - 1],
            [c, d, len(points) - 1],
            [d, a, len(points) - 1],
        ]
        result = QuadFlow(points, faces).straighten()
        self.assertEqual(result.panels > 1, True)
        self.assertGreater(len(result.moved), 50)
        self.assertNotIn(len(points) - 1, result.moved)

    def test_a_limb_loses_its_twist_and_keeps_its_surface(self):
        # Loops that wave over a three-lobed wall, their vertices running round it: no pipe's loops.
        def loop(z, turn):
            t = np.linspace(0, 2 * math.pi, 16, endpoint=False) + math.radians(turn)
            r = 1 + 0.2 * np.cos(3 * t)
            return np.stack(
                [r * np.cos(t), r * np.sin(t), z + 0.12 * np.sin(2 * t)], -1
            )

        turns = (0, 0, 0, 10, 20, 30, 40, 40, 40)
        points = np.concatenate([loop(0.5 * i, turn) for i, turn in enumerate(turns)])
        faces = tube_faces(len(turns), 16)
        result = QuadFlow(points, faces).straighten()
        self.assertEqual(result.tubes, 1)
        self.assertGreater(result.twist, 35)
        self.assertGreater(len(result.moved), 60)
        # Its vertices stay on the surface; the sag of an edge is what 16 of them to a lobed loop leave.
        holds_shape(self, points, faces, result.points, 2)
        self.assertLess(
            TriangleTree(points, halved(faces)).nearest(result.points).distances.max(),
            0.01,
        )

    def test_a_tight_elbow_of_two_steps_stays_as_it_was(self):
        for sides in (8, 12):
            rows = []
            for turn in (0, 45, 90):
                r = about((0, 1, 0), turn)
                rows.append((ring(sides) - (1.05, 0, 0)) @ r.T)
            result = QuadFlow(np.concatenate(rows), tube_faces(3, sides)).straighten()
            self.assertEqual(result.moved, [], sides)


if __name__ == "__main__":
    unittest.main()

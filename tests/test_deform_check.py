# !/usr/bin/python
# coding=utf-8
"""Tests for ``DeformCheck``: whether a changed mesh still deforms as the one it was made from. Every skin
here is worked out from numbers, so what the check should say of it is known: how far off it says a vertex
goes is held to where the skin really puts it."""

import math
import unittest
from unittest import mock

import numpy as np

from pythontk import CancelScope, DeformCheck, DeformLimits, DeformReading, DeformSkin, OperationCancelled
from pythontk.geo_utils._deform_skins import SkinPair

AROUND, ALONG, NAMES = 16, 25, ["|rig|hip", "|rig|hip|knee", "|rig|hip|knee|foot"]
#: Where each influence turns, each under the one before.
PIVOTS, PARENTS = np.array([[0, 0, 0], [0, 4, 0], [0, 8, 0]], float), [-1, 0, 1]
#: How each influence is turned in the poses given, in degrees about x.
BENT, STRAIGHT = (10, -50, 35), (0, 0, 0)


def turned(axis, degrees):
    a, t = np.asarray(axis, float) / np.linalg.norm(axis), math.radians(degrees)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * k @ k


def carried(angles, axis=(1, 0, 0), pivots=PIVOTS):
    """What each influence of the chain does to the mesh at rest, as a matrix."""
    out = []
    for pivot, angle, parent in zip(pivots, angles, PARENTS):
        own = np.eye(4)
        own[:3, :3] = turned(axis, angle)
        own[:3, 3] = pivot - own[:3, :3] @ pivot
        out.append(own if parent < 0 else out[parent] @ own)
    return np.array(out)


def held(points):
    """How much each influence holds of each point: smoothly, by its height."""
    near = np.maximum(0, 1 - np.abs(np.asarray(points)[:, 1:2] - [2, 6, 10]) / 4) + 1e-12
    near[points[:, 1] <= 2], near[points[:, 1] >= 10] = (1, 0, 0), (0, 0, 1)
    return near / near.sum(axis=1, keepdims=True)


class Leg:
    """A tube on a chain of three influences, skinned linearly: where it goes in any pose is known."""

    def __init__(self, around=AROUND, along=ALONG, points=None, quads=None, weights=None):
        turn = np.arange(around) * 2 * math.pi / around
        rings = [np.stack([np.cos(turn), np.full(around, y), np.sin(turn)], axis=1) for y in np.linspace(0, 12, along)]
        self.points = np.concatenate(rings) if points is None else np.asarray(points, float)
        if quads is None:
            ring, i = np.meshgrid(np.arange(along - 1) * around, np.arange(around), indexing="ij")
            j = (i + 1) % around
            quads = np.stack([ring + i, ring + around + i, ring + around + j, ring + j], axis=-1).reshape(-1, 4)
        self.quads = np.asarray(quads)
        self.weights = held(self.points) if weights is None else np.asarray(weights, float)

    def goes(self, angles, **how):
        """Where its vertices are with the influences turned."""
        carriers = carried(angles, **how)
        moved = np.einsum("jab,nb->nja", carriers[:, :3, :3], self.points) + carriers[None, :, :3, 3]
        return np.einsum("nj,nja->na", self.weights, moved)

    def skin(self, names=NAMES, dual=0.0):
        vertices, which = np.nonzero(self.weights)
        return DeformSkin(names, vertices, which, self.weights[vertices, which], PIVOTS, PARENTS, None, dual)

    def reading(self, poses=(), cut=(0, 1, 2, 0, 2, 3), **skin):
        triangles = self.quads[:, list(cut)].reshape(-1, 3)
        stood = {"rest": self.points, **{f"pose {i + 1}": self.goes(angles) for i, angles in enumerate(poses)}}
        return DeformReading(triangles, stood, self.skin(**skin), np.repeat(np.arange(len(self.quads)), 2))

    def numbered(self, order):
        """The same leg, its vertices numbered in another order."""
        back = np.argsort(order)
        return Leg(points=self.points[order], quads=back[self.quads], weights=self.weights[order])

    def with_weights(self, rows, weights):
        out = self.weights.copy()
        out[rows] = weights
        return Leg(points=self.points, quads=self.quads, weights=out)

    def part(self, faces):
        """A leg of these faces alone, and which vertices it took."""
        took, rows = np.unique(self.quads[faces], return_inverse=True)
        return Leg(points=self.points[took], quads=rows.reshape(-1, 4), weights=self.weights[took])


LEG = Leg()
SIZE = float(np.linalg.norm(np.ptp(LEG.points, axis=0)))
SHUFFLED = np.random.default_rng(5).permutation(len(LEG.points))


class DeformCase(unittest.TestCase):
    def compare(self, now, was=None, **limits):
        now = now.reading() if isinstance(now, Leg) else now
        was = LEG.reading() if was is None else was.reading() if isinstance(was, Leg) else was
        return DeformCheck(was).compare(now, DeformLimits(**limits) if limits else None)

    def codes(self, *args, **given):
        report = self.compare(*args, **given)
        self.assertEqual(report.ok, not report.issues)
        return [issue.code.partition(".")[2] for issue in report.issues]


class TestKept(DeformCase):
    """What deforms as it did, however it was made again."""

    def test_the_mesh_itself(self):
        report = self.compare(LEG.reading([BENT]), LEG.reading([BENT]))
        self.assertEqual((report.issues, report.allowed, report.matched), ([], [], "number"))
        self.assertEqual((report.judged, report.turned, report.stray.percent), (len(LEG.points), 0, 0))
        self.assertIn(": ok", str(report))

    def test_numbered_cut_or_wound_otherwise(self):
        for label, reading, matched in (
            ("numbered", LEG.numbered(SHUFFLED).reading([BENT]), "place"),
            ("cut", LEG.reading([BENT], cut=(1, 2, 3, 1, 3, 0)), "number"),
            ("wound", LEG.numbered(SHUFFLED).reading([BENT], cut=(2, 1, 0, 3, 2, 0)), "place"),
        ):
            with self.subTest(label):
                report = self.compare(reading, LEG.reading([BENT]))
                self.assertEqual((report.issues, report.matched), ([], matched))
                self.assertEqual(report.judged, len(LEG.points))

    def test_the_same_faces_with_the_numbers_of_others(self):
        """The leg turned a sixteenth about itself has the very faces it had, and each vertex is another."""
        order = np.arange(len(LEG.points)).reshape(ALONG, AROUND)
        order = np.roll(order, 1, axis=1).reshape(-1)
        weights = LEG.weights.copy()
        weights[::AROUND] = np.roll(weights[::AROUND], 1, axis=1)  # one line of it is held oddly
        odd = Leg(points=LEG.points, quads=LEG.quads, weights=weights)
        again = Leg(points=odd.points[order], quads=LEG.quads, weights=weights[order])
        report = self.compare(again, odd)
        self.assertEqual((report.issues, report.matched), ([], "place"))
        kept = Leg(points=again.points, quads=LEG.quads, weights=odd.weights)  # the odd line is another now
        report = self.compare(kept, odd)
        self.assertEqual((report.ok, report.matched), (False, "place"))

    def test_fewer_vertices(self):
        poses = [BENT, (0, 90, 0)]
        report = self.compare(Leg(AROUND, 13).reading(poses), LEG.reading(poses))
        self.assertEqual(report.issues, [])
        report = self.compare(Leg(AROUND, 19).reading(poses), LEG.reading(poses))  # none on a ring of it
        self.assertEqual(report.issues, [])
        self.assertGreater(report.turned, 0)

    def test_vertices_made_on_the_faces_of_a_coarse_mesh(self):
        """Each ring of it is held by one influence alone, so a face between two bends: a vertex cut into it goes
        with the face, where the cut is made after the skin, or by its own weights, where they are mixed."""
        coarse = Leg(along=4, weights=np.repeat([(1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], AROUND, axis=0))
        cut = Leg(along=7)
        rings = coarse.weights[::AROUND]
        mixed = Leg(
            along=7, weights=np.repeat([rings[i // 2] / 2 + rings[(i + 1) // 2] / 2 for i in range(7)], AROUND, axis=0)
        )
        self.assertEqual(self.codes(mixed, coarse), [])
        for poses in ([], [BENT, (0, 90, 0)]):
            was, triangles = coarse.reading(poses), cut.reading().triangles
            skin = was.skin.carried(coarse.points, was.triangles, cut.points, triangles)
            held = np.zeros((len(cut.points), 3))
            np.add.at(held, (skin.vertices, skin.which), skin.weights)
            np.testing.assert_allclose(held, mixed.weights, atol=1e-12)
            gone = {}
            for label, stood in was.poses.items():
                whole = stood.reshape(4, AROUND, 3)
                gone[label] = np.concatenate([whole[i // 2] / 2 + whole[(i + 1) // 2] / 2 for i in range(7)])
            after = DeformReading(triangles, gone, skin)
            self.assertEqual(self.codes(after, was), [])
        wrong = mixed.with_weights(3 * AROUND, (0.6, 0.4, 0))
        self.assertEqual(self.codes(wrong, coarse), ["weights"])

    def test_told_in_single_precision_far_from_the_origin(self):
        far = [100_000, 0, 50_000]

        def moved(leg, kind):
            reading = leg.reading([BENT])
            skin = reading.skin._replace(pivots=(PIVOTS + far).astype(kind))
            return reading._replace(poses={k: (p + far).astype(kind) for k, p in reading.poses.items()}, skin=skin)

        report = self.compare(moved(LEG.numbered(SHUFFLED), np.float32), moved(LEG, np.float64), stray=0.0, between=0.0)
        self.assertEqual(report.issues, [])

    def test_its_parts_and_a_part_of_it(self):
        half = len(LEG.quads) // 2
        parts = [LEG.part(range(half)).reading([BENT]), LEG.part(range(half, 2 * half)).reading([BENT])]
        report = self.compare(DeformReading.joined(parts), LEG.reading([BENT]))
        self.assertEqual((report.issues, report.judged), ([], len(LEG.points) + AROUND))
        # Of the thigh alone, what holds only the foot is not missed.
        thigh = LEG.part(range(4 * AROUND))
        skin = thigh.skin()
        only = thigh.reading()._replace(
            skin=skin._replace(influences=NAMES[:2], pivots=PIVOTS[:2], parents=PARENTS[:2])
        )
        self.assertEqual(self.codes(only), [])

    def test_influences_named_with_a_namespace_or_deeper(self):
        for names in (["ns:hip", "ns:knee", "ns:foot"], ["|all" + name for name in NAMES]):
            with self.subTest(names[0]):
                self.assertEqual(self.codes(LEG.reading(names=names)), [])

    def test_another_namespace_where_a_name_is_there_twice(self):
        def names(space):
            return [f"|{space}:root|{space}:{side}|{space}:upper" for side in ("left", "right")] + [f"|{space}:root"]

        for was, now in (("one", "two"), ("one", "two:one")):
            with self.subTest(now):
                self.assertEqual(self.codes(LEG.reading(names=names(now)), LEG.reading(names=names(was))), [])

    def test_an_influence_more_that_holds_nothing(self):
        skin = LEG.skin()
        skin = skin._replace(influences=[*NAMES, "|rig|spare"], pivots=[*PIVOTS, [5, 5, 5]], parents=[*PARENTS, -1])
        self.assertEqual(self.codes(LEG.reading()._replace(skin=skin)), [])
        self.assertEqual(self.codes(LEG, LEG.reading()._replace(skin=skin)), [])

    def test_layers_that_touch_are_told_apart(self):
        """Two lips: one place, held by two influences, and nothing of where they stand says which is which."""
        lips = self.lips((1, 0, 0), (0, 0, 1))
        report = self.compare(lips.numbered(np.random.default_rng(2).permutation(len(lips.points))), lips)
        self.assertEqual((report.issues, report.matched), ([], "place"))

    def test_all_of_a_large_mesh_may_have_the_nearest_place_wrong(self):
        lips = self.lips((1, 0, 0), (0, 0, 1))
        now = lips.numbered(np.random.default_rng(2).permutation(len(lips.points)))
        with mock.patch.object(DeformCheck, "_SAMPLE", 2):
            self.assertEqual(self.codes(now, lips), [])

    def test_layers_that_part_in_a_pose_only_are_told_apart(self):
        """Their weights are one, and a shape lifts the upper."""
        lips, order = self.lips((1, 0, 0), (1, 0, 0)), np.random.default_rng(2).permutation(50)
        up = lips.points + np.where(np.arange(50) < 25, 0, 0.5)[:, None] * [0, 1, 0]
        was, now = lips.reading(), lips.numbered(order).reading()
        was.poses["up"], now.poses["up"] = up, up[order]
        self.assertEqual(self.codes(now, was), [])

    def test_a_reduced_lip_nearer_the_other_is_its_own(self):
        """The middle of the lower one comes to lie at eight tenths of the way."""
        lips = self.lips((1, 0, 0), (0, 0, 1), gap=0.1)
        fewer = self.lips((1, 0, 0), (0, 0, 1), gap=0.1, side=3)
        fewer.points[4, 1] += 0.08
        report = self.compare(fewer, lips)
        self.assertEqual((report.issues, report.judged), ([], 18))

    def test_a_vertex_a_hair_over_a_seam_is_its_own_sides(self):
        """Two sheets edge to edge, their weights shifting along it."""
        along = np.tile(np.linspace(0, 1, 5), 5)[:, None]
        weights = np.concatenate(
            [along * [0, 1, 0] + (1 - along) * [1, 0, 0], along * [0, 0, 1] + (1 - along) * [0, 1, 0]]
        )
        sheets = self.lips(0, 0, turned=False)
        sheets = Leg(
            points=sheets.points + np.repeat([[0, 0, 0], [4, 0, 0]], 25, axis=0), quads=sheets.quads, weights=weights
        )
        over = Leg(points=sheets.points.copy(), quads=sheets.quads, weights=weights)
        over.points[20:25, 0] += 5e-4  # the first one's edge, onto the second
        report = self.compare(over.numbered(np.arange(50)[::-1]), sheets)
        self.assertEqual((report.issues, report.matched), ([], "place"))

    @staticmethod
    def lips(lower, upper, gap=0.0, side=5, turned=True):
        """Two square sheets, *gap* apart; the upper looks at the lower, or where it looks where not *turned*."""
        flat = np.array([[x, 5.0, z] for x in np.linspace(0, 4, side) for z in np.linspace(0, 4, side)], float)
        quads = [[i, i + 1, i + side + 1, i + side] for i in range(side * (side - 1)) if i % side < side - 1]
        above = np.array(quads)[:, :: -1 if turned else 1] + len(flat)
        weights = np.repeat([np.broadcast_to(lower, 3), np.broadcast_to(upper, 3)], len(flat), axis=0)
        return Leg(
            points=np.concatenate([flat, flat + (0, gap, 0)]), quads=np.concatenate([quads, above]), weights=weights
        )

    def test_a_mesh_slid_along_itself_keeps_its_numbers(self):
        """Each vertex stands where another did, and is held as it was."""
        slid = Leg(points=LEG.points + (0, 1.5, 0), quads=LEG.quads, weights=LEG.weights)
        report = self.compare(slid)
        self.assertEqual((report.issues, report.matched), ([], "number"))
        self.assertIn(f", up to {150 / SIZE:.3g}% from where it stood", str(report))
        self.assertNotIn("stood", str(self.compare(LEG)))

    def test_a_mesh_spun_by_part_of_a_step_keeps_its_numbers(self):
        """No vertex stands where another did, so none has another's number."""
        weights = LEG.weights.copy()
        weights[::AROUND] = np.roll(weights[::AROUND], 1, axis=1)  # one line of it is held oddly
        odd = Leg(points=LEG.points, quads=LEG.quads, weights=weights)
        spun = Leg(points=LEG.points @ turned((0, 1, 0), 2.5 * 360 / AROUND).T, quads=LEG.quads, weights=weights)
        report = self.compare(spun, odd)
        self.assertEqual((report.issues, report.matched), ([], "number"))


class TestTraded(DeformCase):
    """Like parts joined in another order: the faces read the same, and each vertex has another's number."""

    CUBE = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    SIDES = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    HIP, KNEE, FOOT = np.eye(3)
    #: Two boxes, by where and how large, and whether the leg is joined before them.
    PAIRS = {
        "alone": ((3, 1, 0), (3, 9, 0), 1.0, False),
        "beside a body": ((3, 1, 0), (3, 9, 0), 1.0, True),
        "small and near": ((3, 1, 0), (3, 1.1, 0), 0.05, True),
    }

    def joined(self, boxes, side=1.0, body=True):
        """One mesh of the boxes, each at its place and held by its influence, in this order."""
        parts = [LEG] if body else []
        parts += [Leg(points=self.CUBE * side + at, quads=self.SIDES, weights=np.tile(by, (8, 1))) for at, by in boxes]
        starts = np.cumsum([0, *(len(part.points) for part in parts)])
        return Leg(
            points=np.concatenate([part.points for part in parts]),
            quads=np.concatenate([part.quads + start for part, start in zip(parts, starts)]),
            weights=np.concatenate([part.weights for part in parts]),
        )

    def test_joined_in_another_order(self):
        for name, (low, high, side, body) in self.PAIRS.items():
            was = self.joined([(low, self.HIP), (high, self.FOOT)], side, body)
            for label, boxes, right in (
                ("the same order", [(low, self.HIP), (high, self.FOOT)], True),
                ("the same order, held by the other's", [(low, self.FOOT), (high, self.HIP)], False),
                ("the other order", [(high, self.FOOT), (low, self.HIP)], True),
                ("the other order, held by the other's", [(high, self.HIP), (low, self.FOOT)], False),
            ):
                for poses in ((), (BENT,)):
                    with self.subTest(name, boxes=label, poses=poses):
                        report = self.compare(self.joined(boxes, side, body).reading(poses), was.reading(poses))
                        self.assertEqual(report.ok, right, report)
                        self.assertEqual(len(report.past), 0 if right else 16)
                        self.assertEqual(report.matched, "place" if "other order" in label else "number")

    def test_the_rest_keeps_its_numbers(self):
        """A part that an edit took off its place is still told by number where two others traded theirs."""
        boxes = [((3, 1, 0), self.HIP), ((3, 9, 0), self.FOOT), ((-5, 5, 0), self.KNEE)]
        was = self.joined(boxes)
        now = self.joined([boxes[1], boxes[0], ((-9, 5, 0), self.KNEE)])
        self.assertEqual(self.compare(now, was).issues, [])
        off = now.with_weights([-1], self.HIP)
        self.assertEqual(self.compare(off, was).past, [len(was.points) - 1])

    def test_a_trade_a_little_off(self):
        """Read first in a pose where the weights, made a little smaller, have moved it a little."""
        sleeve = held(self.CUBE * 4 + (3, 2.7, 0))
        parts = [Leg(points=self.CUBE * 4 + at, quads=self.SIDES, weights=sleeve) for at in ((3, 2.7, 0), (-7, 2.7, 0))]
        orders = [np.arange(16), np.roll(np.arange(16), 8)]
        both = Leg(
            points=np.concatenate([part.points for part in parts]),
            quads=np.concatenate([self.SIDES, self.SIDES + 8]),
            weights=np.concatenate([part.weights for part in parts]),
        )
        rounded = np.round(both.weights * 255)
        rounded /= rounded.sum(axis=1, keepdims=True)
        now = Leg(points=both.points[orders[1]], quads=both.quads, weights=rounded[orders[1]])
        before, after = (leg.reading([BENT]) for leg in (both, now))
        posed = [
            r._replace(
                poses={"posed": r.poses["pose 1"]},
                skin=r.skin._replace(
                    alone=DeformSkin.alone_at(r.poses["rest"], carried(BENT), r.skin.vertices, r.skin.which)
                ),
            )
            for r in (before, after)
        ]
        self.assertGreater(np.abs(posed[0].poses["posed"][orders[1]] - posed[1].poses["posed"]).max(), 1e-3)
        report = self.compare(posed[1], posed[0])
        self.assertEqual((report.issues, report.matched), ([], "place"))


class TestMoved(DeformCase):
    """A mesh that went somewhere, alone or with its influences."""

    #: The leg onto itself, the foot where the hip was.
    OVER = {"turned half round": np.diag([-1.0, -1, 1]), "mirrored": np.diag([1.0, -1, 1])}

    @staticmethod
    def moved(reading, by=np.eye(3), to=(0, 0, 0), about=(0, 6, 0)):
        """The mesh and its influences, taken there as one."""

        def goes(points):
            return (np.asarray(points, float) - about) @ np.asarray(by, float).T + about + to

        skin = reading.skin._replace(pivots=goes(reading.skin.pivots))
        return reading._replace(poses={name: goes(p) for name, p in reading.poses.items()}, skin=skin)

    def test_onto_itself_with_its_influences(self):
        for label, by in self.OVER.items():
            for poses in ((), (BENT,)):
                with self.subTest(label, poses=poses):
                    report = self.compare(self.moved(LEG.reading(poses), by), LEG.reading(poses))
                    self.assertEqual((report.issues, report.matched), ([], "number"))
                    self.assertAlmostEqual(report.apart[0], 100 * math.hypot(12, 2 * (label != "mirrored")) / SIZE)
                    self.assertIn("% from where it stood", str(report))
                    wrong = LEG.with_weights(200, (0.2, 0.3, 0.5)).reading(poses)
                    report = self.compare(self.moved(wrong, by), LEG.reading(poses))
                    ((turn,), (told,)) = report.turns, self.compare(wrong, LEG.reading(poses)).turns
                    self.assertEqual((report.past, turn.vertices), ([200], [200]))
                    self.assertEqual((turn.influence, turn.gained), (told.influence, told.gained))
                    self.assertAlmostEqual(turn.percent, told.percent)

    def test_onto_itself_while_they_stay(self):
        """Each place is held by the influence that came there with the vertex, or by its own again."""
        evenly = Leg(weights=np.tile((0.2, 0.3, 0.5), (len(LEG.points), 1)))
        for label, by in self.OVER.items():
            turned_over = (LEG.points - (0, 6, 0)) @ by + (0, 6, 0)
            for leg, codes in ((LEG, {"weights"}), (evenly, set())):
                with self.subTest(label, codes=codes):
                    now = Leg(points=turned_over, quads=LEG.quads, weights=leg.weights)
                    self.assertEqual(set(self.codes(now, leg)), codes)
        spun = LEG.points @ turned((0, 1, 0), 90).T  # what holds it is the same all round
        self.assertEqual(self.codes(Leg(points=spun, quads=LEG.quads, weights=LEG.weights)), [])

    def test_a_little_aside_with_its_influences(self):
        """Within what a vertex may stand from the surface, it is held to it as if it had not moved."""
        fewer = Leg(AROUND, 19)
        for label, leg, matched in (("the same faces", LEG, "number"), ("fewer", fewer, "place")):
            with self.subTest(label):
                report = self.compare(self.moved(leg.reading([BENT]), to=(0.1, 0, 0.1)), LEG.reading([BENT]))
                self.assertEqual((report.issues, report.matched), ([], matched))
                self.assertGreater(report.apart[0], 1)
                wrong = leg.with_weights(5 * AROUND, (0, 0, 1))
                self.assertEqual(self.compare(self.moved(wrong.reading(), to=(0.1, 0, 0))).past, [5 * AROUND])

    def test_what_was_edited_or_added_besides_does_not_hide_where_it_went(self):
        pulled = LEG.points + np.where(np.arange(len(LEG.points)) == 200, 0.5, 0)[:, None]
        now = Leg(points=pulled, quads=LEG.quads, weights=LEG.weights)
        for label, by in self.OVER.items():
            with self.subTest(label):
                report = self.compare(self.moved(now.reading(), by))
                self.assertEqual((report.issues, report.matched), ([], "number"))
        fewer, far = Leg(AROUND, 19), [[8, 6, 0], [9, 6, 0], [9, 7, 0], [8, 7, 0]]
        count = len(fewer.points)
        more = Leg(
            points=np.vstack([fewer.points, far]),
            quads=np.vstack([fewer.quads, np.arange(count, count + 4)]),
            weights=np.vstack([fewer.weights, np.tile((1, 0, 0), (4, 1))]),
        )
        report = self.compare(self.moved(more.reading(), to=(0.1, 0, 0.1)))
        self.assertEqual((report.past, report.new), ([], [count, count + 1, count + 2, count + 3]))

    def test_set_aside_with_its_influences(self):
        tilted = turned((1, 2, 3), 40)
        for label, leg, by, to, off in (
            ("a little further", LEG, np.eye(3), (1, 0, 0), 100 / SIZE),
            ("far", LEG, np.eye(3), (100, 0, 0), 10000 / SIZE),
            ("fewer faces", Leg(AROUND, 19), np.eye(3), (0, 2, 0), 200 / SIZE),
            ("fewer faces, far", Leg(AROUND, 19), np.eye(3), (0, 200, 0), 20000 / SIZE),
            ("turned besides", LEG, tilted, (30, 0, 0), None),
            ("in another unit", LEG, np.eye(3) / 100, (0, 0, 0), None),
        ):
            with self.subTest(label):
                report = self.compare(self.moved(leg.reading([BENT]), by, to), LEG.reading([BENT]))
                (issue,) = report.issues
                self.assertEqual((issue.code, report.matched, report.judged), ("deform.unmatched", "", 0))
                self.assertIn("its influences with it", issue.message)
                if off:
                    self.assertAlmostEqual(report.apart[0], off, places=3)
                    self.assertIn(f"{report.apart[0]:.3g}%", issue.message)
                back = self.compare(self.moved(leg.reading([BENT]), by, to), LEG.reading([BENT]), reach=None)
                self.assertEqual((back.issues, back.judged), ([], len(leg.points)))
                wrong = leg.with_weights(5 * AROUND, (0, 0, 1)).reading()
                self.assertEqual(self.compare(self.moved(wrong, by, to), reach=None).past, [5 * AROUND])

    def test_on_other_faces_its_influences_say_where_it_went(self):
        """Three of them that are not on one line."""
        fewer, bend = Leg(AROUND, 19), PIVOTS + [[0, 0, 0], [1, 0, 0], [0, 0, 2]]
        for label, by, to in (
            ("a little turned", turned((1, 2, 3), 0.5), (0, 0, 0)),
            ("mirrored and moved", self.OVER["mirrored"], (0.1, 0, 0.1)),
            ("far", turned((1, 2, 3), 40) * 100, (30, 0, 0)),
            ("far, mirrored", self.OVER["mirrored"], (30, 0, 0)),
        ):
            for wrong in (False, True):
                with self.subTest(label, wrong=wrong):
                    leg = fewer.with_weights(5 * AROUND, (0, 0, 1)) if wrong else fewer
                    was, now = (r._replace(skin=r.skin._replace(pivots=bend)) for r in (LEG.reading(), leg.reading()))
                    report = self.compare(self.moved(now, by, to), was, reach=None if "far" in label else 2.0)
                    self.assertEqual((report.past, report.matched), ([5 * AROUND] * wrong, "place"))

    def test_set_aside_alone(self):
        """Past where anything stood; nearer, its numbers still say what holds it."""
        for to, codes in (((100, 0, 0), ["unmatched"]), ((0, 1, 0), [])):
            with self.subTest(to):
                away = Leg(points=LEG.points + to, quads=LEG.quads, weights=LEG.weights)
                self.assertEqual(self.codes(away), codes)
                self.assertEqual(self.codes(away, reach=None), [])
        bare = [Leg(points=LEG.points + to).reading([BENT])._replace(skin=None) for to in ((100, 0, 0), (0, 0, 0))]
        self.assertEqual(self.codes(*bare), ["unmatched"])

    def test_influences_moved_alone_or_with_a_part(self):
        """All that they hold goes another way, though they went as one."""
        for leg in (LEG, Leg(AROUND, 19), Leg(8, 9)):  # the last stands up to 0.08 off the round one's surface
            for to in ((0.1, 0, 0), (0, 0.5, 0), (1, 0, 0), (100, 0, 0)):
                with self.subTest(to=to, vertices=len(leg.points)):
                    now = leg.reading()
                    now = now._replace(skin=now.skin._replace(pivots=PIVOTS + to))
                    report = self.compare(now)
                    self.assertEqual({t.influence for t in report.turns}, {""})
                    self.assertEqual(len(report.past), len(leg.points))
                    self.assertIn("turns about a place", report.issues[0].message)
        # It went one way, and its influences another, or a part of the way.
        for leg, to, turns in ((LEG, (0, 1, 0), (0.3, 0, 0)), (Leg(AROUND, 19), (0.2, 0, 0), (0.09, 0, 0))):
            now = Leg(points=leg.points + to, quads=leg.quads, weights=leg.weights).reading()
            report = self.compare(now._replace(skin=now.skin._replace(pivots=PIVOTS + turns)))
            self.assertEqual((len(report.past), len(report.issues)), (len(leg.points), 1))
            self.assertIn("turns about a place", report.issues[0].message)
        some = LEG.points + np.where(LEG.points[:, 1:2] > 10, (0, 3, 0), 0)
        now = Leg(points=some, quads=LEG.quads, weights=LEG.weights).reading()
        now = now._replace(skin=now.skin._replace(pivots=PIVOTS + [[0, 0, 0], [0, 0, 0], [0, 3, 0]]))
        self.assertEqual({t.turned for t in self.compare(now).turns}, {"foot"})


class TestStrayed(DeformCase):
    """What no longer goes where it did, and what is said of it."""

    def test_one_vertex_held_wrong_is_found_without_a_pose(self):
        wrong = LEG.with_weights(200, (0.2, 0.3, 0.5))
        for now in (wrong, wrong.numbered(SHUFFLED)):
            report = self.compare(now)
            (turn,) = report.turns
            at = turn.vertex if now is wrong else int(SHUFFLED[turn.vertex])
            self.assertEqual((at, report.past, len(turn.vertices)), (200, [turn.vertex], 1))
            (issue,) = report.issues
            self.assertEqual(issue.code, "deform.weights")
            was = LEG.weights[200]
            most = int((was - (0.2, 0.3, 0.5)).argmax())
            self.assertEqual((issue.location, turn.influence), (("hip", "knee", "foot")[most],) * 2)
            self.assertAlmostEqual(turn.was, was[most])
            self.assertAlmostEqual(turn.now, (0.2, 0.3, 0.5)[most])
            self.assertEqual(turn.gained, "foot")

    def test_how_far_off_is_where_the_skin_puts_it(self):
        """The most any axis shows, found by posing the vertex about 60 of them: any at right angles to how it is off."""
        rng = np.random.default_rng(1)
        for degrees in (60, 25):
            for vertex, weights in ((200, (0.2, 0.3, 0.5)), (30, (0.9, 0.1, 0)), (350, (0, 0.5, 0.5))):
                with self.subTest(vertex=vertex, degrees=degrees):
                    wrong, most = LEG.with_weights(vertex, weights), {}
                    alone = [
                        Leg(points=LEG.points[[vertex]], quads=[], weights=w.weights[[vertex]]) for w in (LEG, wrong)
                    ]
                    for name, turn in zip(NAMES, np.eye(3) * degrees):
                        gone = [
                            np.subtract(*(one.goes(turn, axis=axis) for one in alone))
                            for axis in rng.normal(size=(60, 3))
                        ]
                        most[name] = 100 * float(np.linalg.norm(gone, axis=2).max()) / SIZE
                    (told,) = self.compare(wrong, degrees=degrees).turns
                    self.assertAlmostEqual(told.percent, max(most.values()), delta=0.01 * told.percent)
                    self.assertTrue(max(most, key=most.get).endswith(told.turned), (most, told.turned))

    def test_a_vertex_between_is_held_to_the_weights_between(self):
        fewer = Leg(AROUND, 19)
        self.assertEqual(self.codes(fewer.with_weights(7 * AROUND, (0.3, 0.4, 0.3))), ["weights"])

    def test_a_lip_held_by_the_other(self):
        lips, stuck = TestKept.lips((1, 0, 0), (0, 0, 1)), TestKept.lips((1, 0, 0), (1, 0, 0))
        stuck = stuck.numbered(np.random.default_rng(2).permutation(len(lips.points)))
        report = self.compare(stuck, lips.with_weights(range(25, 50), (0, 1, 0)))
        self.assertEqual([i.code for i in report.issues], [])  # each stands on the lower one too
        apart = np.concatenate([lips.points[:25], lips.points[25:] + (0, 1, 0)])
        lips = Leg(points=apart, quads=lips.quads, weights=lips.weights)
        stuck = Leg(points=apart, quads=lips.quads, weights=np.repeat([(1, 0, 0)], 50, axis=0))
        self.assertEqual(self.compare(stuck.numbered(np.arange(50)[::-1]), lips).past, list(range(24, -1, -1))[::-1])

    def test_a_vertex_between_two_lips_and_held_by_the_wrong_one(self):
        """That the other is about as near, and goes where the vertex goes, does not make it right."""
        lips, fewer = (TestKept.lips((1, 0, 0), (0, 0, 1), gap=0.1, side=side) for side in (5, 3))
        fewer.points[4, 1] += 0.04
        self.assertEqual(self.compare(fewer.with_weights([4], (0, 0, 1)), lips).past, [4])

    def test_a_layer_close_to_another_and_held_by_it(self):
        """A coat over a shirt, a thousandth of the size apart: both look one way."""
        layers = TestKept.lips((1, 0, 0), (0, 0, 1), gap=6e-3, turned=False)
        report = self.compare(layers.with_weights([30], (1, 0, 0)).numbered(np.arange(50)[::-1]), layers)
        self.assertEqual(report.past, [19])

    def test_what_hangs_under_what_is_the_originals_word(self):
        """A file may list the joints with nothing above them."""
        wrong = LEG.with_weights(200, (0.2, 0.3, 0.5)).reading()
        flat = wrong._replace(skin=wrong.skin._replace(parents=[-1, -1, -1]))
        self.assertEqual(self.compare(flat).turns, self.compare(wrong).turns)

    def test_a_pivot_moved_is_told_as_one(self):
        reading = LEG.reading()
        pivots = PIVOTS + [[0, 0, 0], [0, 0.5, 0], [0, 0, 0]]
        report = self.compare(reading._replace(skin=reading.skin._replace(pivots=pivots)))
        self.assertEqual({(t.influence, t.turned) for t in report.turns}, {("", "knee")})
        self.assertAlmostEqual(report.turns[0].pivot, 100 * 0.5 / SIZE)
        self.assertIn("knee turns about a place 4", report.issues[0].message)

    def test_a_bind_in_another_pose_is_told_as_one(self):
        """Its weights are right and it stands right, but each influence alone puts a vertex elsewhere."""
        points, skin = LEG.goes(BENT), LEG.skin()
        alone = DeformSkin.alone_at(LEG.points, carried(BENT), skin.vertices, skin.which)
        self.assertLess(
            np.abs(
                np.stack([np.bincount(skin.vertices, skin.weights * alone[:, k]) for k in range(3)], axis=1) - points
            ).max(),
            1e-9,
        )
        pivots = [(m @ [*p, 1])[:3] for m, p in zip(carried(BENT), PIVOTS)]
        true = LEG.reading()._replace(poses={"bent": points}, skin=skin._replace(alone=alone, pivots=pivots))
        self.assertEqual(self.codes(true, true), [])
        rebound = true._replace(skin=true.skin._replace(alone=None))
        report = self.compare(rebound, true)
        self.assertEqual({i.code for i in report.issues}, {"deform.weights"})
        self.assertIn("bound in another pose", report.issues[0].message)

    def test_what_is_no_weight_shows_in_the_poses(self):
        now = LEG.reading([STRAIGHT, BENT])
        bump = np.where(np.arange(len(LEG.points)) == 77, 0.5, 0)[:, None] * [1, 0, 0]
        now.poses["pose 2"] = now.poses["pose 2"] + bump
        report = self.compare(now, LEG.reading([STRAIGHT, BENT]))
        (issue,) = report.issues
        self.assertEqual((issue.code, issue.location), ("deform.strayed", "pose 2"))
        self.assertEqual((report.stray.vertex, report.stray.vertices, report.stray.poses), (77, [77], ["pose 2"]))
        self.assertAlmostEqual(report.stray.percent, 100 * 0.5 / SIZE)
        self.assertIn("something else moves it", issue.message)
        self.assertEqual(self.codes(now._replace(poses={"rest": LEG.points})), [])
        # A weight that is wrong is reason enough.
        wrong = now._replace(skin=LEG.with_weights(77, (0, 0, 1)).skin())
        strayed = next(
            i for i in self.compare(wrong, LEG.reading([STRAIGHT, BENT])).issues if i.code == "deform.strayed"
        )
        self.assertNotIn("something else", strayed.message)

    def test_a_vertex_that_none_held_is_told_by_the_one_that_does(self):
        (turn,) = self.compare(LEG, LEG.with_weights(384, (0, 0, 0))).turns
        self.assertEqual((turn.influence, turn.was, turn.now, turn.vertex), ("foot", 0, 1, 384))

    def test_the_farthest_off_is_told_first(self):
        report = self.compare(LEG.with_weights(100, (0.8, 0.2, 0)).with_weights(300, (1, 0, 0)))
        off = [turn.percent for turn in report.turns]
        self.assertEqual((len(off), report.turns[0].vertices), (2, [300]))
        self.assertGreater(off[0], off[1])

    def test_what_stands_off_the_surface_is_taken_along_with_it(self):
        """A mesh a little larger, turned right over, goes as the original does; where that bends, by about
        as much as it stands off."""
        out = LEG.points - [0, 1, 0] * LEG.points
        larger = Leg(points=LEG.points + 0.05 * out, quads=LEG.quads, weights=LEG.weights)
        for pose, codes in (((180, 0, 0), []), ((0, 90, 0), ["strayed"])):
            with self.subTest(pose):
                report = self.compare(larger.reading([pose]), LEG.reading([pose]))
                self.assertAlmostEqual(report.apart[0], 100 * 0.05 / SIZE)
                self.assertEqual(self.codes(larger.reading([pose]), LEG.reading([pose])), codes)
                self.assertLess(report.stray.percent, report.apart[0])
                self.assertAlmostEqual(report.turned, 0)

    def test_as_much_at_a_time_as_there_is_room_for(self):
        wrong = LEG.with_weights(slice(100, 300), (0.2, 0.3, 0.5))
        for now, was in ((wrong, LEG), (wrong.numbered(SHUFFLED), LEG), (LEG, LEG)):
            whole = self.compare(now, was)
            for rows in (1, 100):
                with self.subTest(rows), mock.patch.object(SkinPair, "_ROWS", rows):
                    self.assertEqual(self.compare(now, was), whole)

    def test_a_mesh_wrong_all_over(self):
        for leg in (LEG, Leg(64, 129)):
            stuck = Leg(points=leg.points, quads=leg.quads, weights=np.tile([1.0, 0, 0], (len(leg.points), 1)))
            report = self.compare(stuck.numbered(np.random.default_rng(0).permutation(len(leg.points))), leg)
            self.assertEqual({t.influence for t in report.turns}, {"knee", "foot"})
            self.assertEqual(len(report.past), int((leg.points[:, 1] > 2).sum()))


class TestBeside(DeformCase):
    """What is a fault of its own, whatever the vertices do."""

    def test_an_influence_lost(self):
        skin = LEG.skin()
        kept = skin.which < 2
        parts = dict(vertices=skin.vertices[kept], which=skin.which[kept], weights=skin.weights[kept])
        skin = skin._replace(influences=NAMES[:2], pivots=PIVOTS[:2], parents=PARENTS[:2], **parts)
        report = self.compare(LEG.reading()._replace(skin=skin))
        lost = next(i for i in report.issues if i.code == "deform.lost")
        self.assertEqual((lost.location, report.lost), ("foot", {"foot": int((LEG.weights[:, 2] > 1e-6).sum())}))

    def test_an_influence_lost_above_another_turns_what_is_left_under_it(self):
        """The knee's share is the hip's; what the foot alone holds goes with the knee still."""
        hip = LEG.weights * (1, 0, 1) + LEG.weights[:, 1:2] * (1, 0, 0)
        skin = LEG.with_weights(slice(None), hip).skin()
        skin = skin._replace(
            influences=[NAMES[0], NAMES[2]], which=skin.which // 2, pivots=PIVOTS[[0, 2]], parents=[-1, 0]
        )
        report = self.compare(LEG.reading()._replace(skin=skin))
        self.assertEqual(
            (list(report.lost), max(report.past)), (["knee"], int(np.flatnonzero(LEG.weights[:, 1] > 1e-3).max()))
        )

    def test_an_influence_more_that_takes_a_vertex(self):
        skin = LEG.skin()
        which = np.where(skin.vertices == 0, 3, skin.which)
        skin = skin._replace(
            influences=[*NAMES, "|rig|spare"], which=which, pivots=[*PIVOTS, [5, 5, 5]], parents=[*PARENTS, -1]
        )
        (turn,) = self.compare(LEG.reading()._replace(skin=skin)).turns
        self.assertEqual((turn.influence, turn.gained, turn.turned, turn.pivot), ("hip", "spare", "spare", 0))

    def test_influences_listed_as_a_file_may_have_them(self):
        """A root above itself."""
        listed = LEG.reading()._replace(skin=LEG.skin()._replace(parents=[0, 0, 1]))
        wrong = LEG.with_weights(100, (0.8, 0.2, 0))
        self.assertEqual((self.codes(listed), self.compare(wrong, listed).turns), ([], self.compare(wrong).turns))

    def test_an_influence_by_another_name(self):
        report = self.compare(LEG.reading(names=[*NAMES[:2], "|rig|hip|knee|ankle"]))
        self.assertEqual([(i.code, i.location) for i in report.issues], [("deform.renamed", "foot")])
        self.assertEqual((report.renamed, report.turns), ({"foot": "ankle"}, []))

    def test_an_influence_by_another_name_on_other_vertices(self):
        """Fewer rings, or more of them at one end: the middle of the vertices it holds is another."""
        names = ["|rig|pelvis", "|rig|pelvis|shin", "|rig|pelvis|shin|ankle"]
        crowd = Leg(AROUND, 31)
        x, y, z = crowd.points.T
        crowd = Leg(points=np.stack([x, y**2 / 12, z], axis=1), quads=crowd.quads)
        for label, leg in (("19", Leg(AROUND, 19)), ("13", Leg(AROUND, 13)), ("9", Leg(AROUND, 9)), ("crowded", crowd)):
            with self.subTest(label):
                report = self.compare(leg.reading(names=names), renamed=None, between=1)
                self.assertEqual((report.issues, list(report.lost)), ([], []), report)
                self.assertEqual(report.renamed, {"hip": "pelvis", "knee": "shin", "foot": "ankle"})

    def test_two_that_turn_at_one_place_are_paired_by_what_they_hold(self):
        """An upper lid's joint and the lower's, listed the other way about and named anew."""
        lids = Leg(weights=np.where(LEG.points[:, 1:2] > 6, (1, 0, 0), (0, 1, 0)))
        place = dict(pivots=np.zeros((3, 3)), parents=[-1, -1, -1])
        was = lids.reading()._replace(skin=lids.skin(names=["up", "low", "spare"])._replace(**place))
        skin = lids.skin(names=["b", "a", "spare"])
        now = lids.reading()._replace(skin=skin._replace(which=1 - skin.which, **place))
        self.assertEqual(self.compare(now, was, renamed=2).renamed, {"up": "a", "low": "b"})

    def test_they_are_paired_by_how_much_they_hold_not_by_how_many_vertices(self):
        """One holds all of it, one all but its end, and the changed mesh has most of its rings at the other."""

        def leg(rows):
            up = rows[:, 1:2] > 2
            return Leg(points=rows, quads=LEG.quads, weights=np.hstack([up * 0 + 0.5, up * 0.5, ~up * 0.5]))

        place = dict(pivots=np.zeros((3, 3)), parents=[-1, -1, -1])
        packed = LEG.points * (1, 0, 1) + 12 * (LEG.points / 12) ** (1, 0.3, 1) * (0, 1, 0)
        was, now = leg(LEG.points), leg(packed)
        was = was.reading()._replace(skin=was.skin(names=["all", "most", "end"])._replace(**place))
        now = now.reading()._replace(skin=now.skin(names=["a", "b", "c"])._replace(**place))
        self.assertEqual(self.compare(now, was, renamed=3).renamed, {"all": "a", "most": "b", "end": "c"})

    def test_two_made_one_are_not_both_renamed(self):
        """The two held the same, half and half."""
        halves = Leg(weights=LEG.weights[:, :1] * 0 + (0.5, 0.5, 0))
        place = dict(pivots=np.zeros((3, 3)), parents=[-1, -1, -1])
        was = halves.reading()._replace(skin=halves.skin(names=["left", "right", "spare"])._replace(**place))
        whole = Leg(weights=LEG.weights[:, :1] * 0 + (1, 0, 0))
        now = whole.reading()._replace(skin=whole.skin(names=["both", "other", "spare"])._replace(**place))
        report = self.compare(now, was)
        self.assertEqual((report.renamed, list(report.lost)), ({"left": "both"}, ["right"]))

    def test_another_name_at_another_place_is_another_influence(self):
        now = LEG.reading(names=[*NAMES[:2], "|rig|hip|knee|ankle"])
        now = now._replace(skin=now.skin._replace(pivots=PIVOTS + [[0, 0, 0], [0, 0, 0], [0, 1, 0]]))
        self.assertEqual({i.code for i in self.compare(now).issues}, {"deform.weights", "deform.lost"})

    def test_another_method(self):
        """Where one influence holds a vertex, every method puts it at one place."""
        shared = np.flatnonzero((LEG.weights > 1e-6).sum(axis=1) > 1).tolist()
        for now, was, said in (
            (1.0, 0.0, "dual quaternion, where its place was linear"),
            (0.0, 1.0, "linear, where its place was dual quaternion"),
            (0.3, 1.0, "30% dual quaternion, where its place was dual quaternion"),
        ):
            for leg in (LEG, LEG.numbered(SHUFFLED)):
                with self.subTest(said, by_place=leg is not LEG):
                    report = self.compare(leg.reading(dual=now), LEG.reading(dual=was))
                    (issue,) = report.issues
                    self.assertEqual((issue.code, len(report.blended)), ("deform.method", len(shared)))
                    self.assertRegex(issue.message, rf"^{len(shared)} vertices .*\(vertex \d+: {said}\)")
        self.assertEqual(report.blends[1:], (1.0, 0.3))
        stiff = Leg(weights=np.eye(3)[LEG.weights.argmax(axis=1)])
        self.assertEqual(self.codes(stiff.reading(dual=1.0), stiff), [])

    def test_another_method_of_some_vertices(self):
        """As a map of the two blends, painted, may have it: along the leg from none to all."""
        painted = LEG.points[:, 1] / 12
        was = LEG.reading(dual=painted)
        self.assertEqual(self.codes(was, was), [])
        self.assertEqual(self.codes(LEG.numbered(SHUFFLED).reading(dual=painted[SHUFFLED]), was), [])
        fewer = Leg(AROUND, 19)
        self.assertEqual(self.codes(fewer.reading(dual=fewer.points[:, 1] / 12), was), [])
        off = painted.copy()
        off[[144, 145]] = 1
        report = self.compare(LEG.reading(dual=off), was)
        self.assertEqual(([i.code for i in report.issues], report.blended), (["deform.method"], [144, 145]))
        self.assertEqual(self.codes(LEG.reading(dual=off), was, method=1), ["method"])
        self.assertEqual(self.codes(LEG.reading(dual=off), was, method=2), [])
        self.assertEqual(self.codes(LEG.reading(dual=painted + 0.005), was), [])  # as a file rounds it
        by_turns = np.arange(len(LEG.points)) % 2.0  # what is beside a vertex is nothing to it
        off = np.where(np.arange(len(LEG.points)) == 150, 1 - by_turns, by_turns)
        self.assertEqual(self.compare(LEG.reading(dual=off), LEG.reading(dual=by_turns)).blended, [150])
        self.assertEqual(self.compare(LEG.reading(dual=np.where(off == by_turns, 0, np.nan))).broken, [150])

    def test_no_skin(self):
        report = self.compare(LEG.reading([BENT])._replace(skin=None), LEG.reading([BENT]))
        (issue,) = report.issues
        self.assertEqual((issue.code, len(report.lost)), ("deform.unbound", 3))
        self.assertEqual(self.codes(LEG.reading()._replace(skin=None)), ["unbound"])  # nor posed

    def test_vertices_held_by_none_and_weights_that_do_not_add_up(self):
        for code, weights in (("unweighted", (0, 0, 0)), ("uneven", (0.9, 0, 0))):
            with self.subTest(code):
                wrong = LEG.with_weights([0, 1, 2], weights)
                found = self.codes(wrong)
                self.assertEqual(found, ["weights", code])
                self.assertEqual(getattr(self.compare(wrong), code), [0, 1, 2])
                self.assertEqual(self.codes(wrong, wrong), [])  # as they were
                other = LEG.with_weights([0, 1, 2, 390], weights)
                self.assertEqual(
                    getattr(self.compare(other.numbered(SHUFFLED), wrong), code), [int(np.argsort(SHUFFLED)[390])]
                )
        self.assertEqual(self.codes(LEG.with_weights(0, (0.995, 0, 0))), [])

    def test_a_vertex_held_by_none_between_two_of_which_one_is(self):
        """It stands between the 145th vertex and the 161st, its place held by one of them at least."""
        fewer = Leg(AROUND, 19).with_weights([7 * AROUND], (0, 0, 0))
        for loose, faults in (([], [112]), ([144], [112]), ([144, 160], [])):
            with self.subTest(loose):
                self.assertEqual(self.compare(fewer, LEG.with_weights(loose, (0, 0, 0))).unweighted, faults)

    def test_a_part_the_original_does_not_have(self):
        far = LEG.part(range(AROUND))
        far = Leg(points=far.points + [9, 0, 0], quads=far.quads, weights=far.weights)
        report = self.compare(DeformReading.joined([LEG.reading(), far.reading()]))
        self.assertEqual([i.code for i in report.issues], ["deform.new"])
        self.assertEqual(report.new, list(range(len(LEG.points), len(LEG.points) + 2 * AROUND)))

    def test_more_influences_than_an_engine_takes(self):
        self.assertEqual(self.codes(LEG, influences=2), [])
        three = LEG.with_weights([5, 6], (0.5, 0.3, 0.2))
        report = self.compare(three, three, influences=2)
        self.assertEqual(([i.code for i in report.issues], report.crowded), (["deform.influences"], [5, 6]))
        self.assertAlmostEqual(report.cut, 0.2)

    def test_a_vertex_at_no_place(self):
        for bad in (np.nan, np.inf):
            now = LEG.reading([BENT])
            now.poses["pose 1"][3] = bad
            report = self.compare(now, LEG.reading([BENT]), stray=None, between=None)
            self.assertEqual((report.ok, report.broken, report.issues[0].code), (False, [3], "deform.broken"))

    def test_a_weight_or_a_pivot_that_is_no_number(self):
        """It is off by nothing that can be measured, which is past no limit."""
        for field in ("weights", "pivots", "alone"):
            for bad in (np.nan, np.inf):
                now = LEG.reading()
                now = now._replace(skin=now.skin._replace(alone=LEG.points[now.skin.vertices]))
                values = np.array(getattr(now.skin, field), dtype=float)
                values[0] = bad
                now = now._replace(skin=now.skin._replace(**{field: values}))
                with self.subTest(field, bad=bad):
                    report = self.compare(now)
                    self.assertIn("deform.broken", [i.code for i in report.issues])
                    self.assertIn(int(now.skin.vertices[0]), report.broken)
        hip = LEG.skin().pivots.copy()
        hip[0] = np.nan  # which holds none of the foot's own, and they all hang under it
        now = LEG.reading()._replace(skin=LEG.skin()._replace(pivots=hip))
        self.assertEqual(self.compare(now).broken, list(range(len(LEG.points))))
        with self.assertRaisesRegex(ValueError, "are numbers"):
            DeformCheck(now)

    def test_nothing_to_compare(self):
        away = Leg(points=LEG.points + [50, 0, 0], quads=LEG.quads[1:], weights=LEG.weights)
        self.assertEqual(self.codes(away), ["unmatched"])
        none = DeformReading(np.empty((0, 3), int), {"rest": np.empty((0, 3))})
        self.assertEqual(self.codes(none), ["unmatched"])
        self.assertEqual(self.codes(LEG.reading()._replace(skin=None), LEG.reading()._replace(skin=None)), ["unread"])
        bare = LEG.reading([BENT])._replace(skin=None)
        self.assertEqual(self.codes(bare, bare), [])  # the poses say it
        still = bare._replace(poses={"rest": LEG.points, "pose 1": LEG.points})
        self.assertEqual(self.codes(still, still), ["unread"])
        self.assertEqual((self.codes(bare, still), self.codes(still, bare)), (["strayed"], ["strayed"]))


class TestLimits(DeformCase):
    """Each fault is let through as far as its limit goes, and told all the same."""

    def test_each_limit_lets_its_own_through_and_says_so(self):
        wrong = LEG.with_weights([200, 201], (0.2, 0.3, 0.5))
        three = LEG.with_weights([5, 6], (0.5, 0.3, 0.2))
        larger = Leg(points=LEG.points * [1.05, 1, 1.05], quads=LEG.quads, weights=LEG.weights)
        gone, posed, moved = LEG.reading()._replace(skin=None), LEG.reading([BENT]), LEG.reading([BENT])
        moved.poses["pose 1"][[7, 8]] += 1
        wrong, straight = (leg.reading([STRAIGHT]) for leg in (wrong, LEG))
        far = LEG.part([0])
        far = DeformReading.joined(
            [LEG.reading(), Leg(points=far.points + 9, quads=far.quads, weights=far.weights).reading()]
        )
        for code, now, was, fails, passes, unread in (
            ("weights", wrong, straight, dict(most=0.4), dict(most=0.6), dict(stray=None, between=None)),
            ("weights", wrong, straight, dict(stray=1), dict(stray=50), dict(stray=math.inf)),
            ("weights", wrong, straight, {}, None, dict(most=None)),
            ("weights", wrong, straight, {}, None, dict(degrees=None)),
            ("strayed", moved, posed, {}, None, dict(most=None)),
            ("strayed", moved, posed, dict(most=0.4), dict(most=0.6), dict(stray=None)),
            ("lost", self.without_foot(), None, dict(lost=0), dict(lost=1), dict(lost=None)),
            ("unbound", gone, None, dict(lost=2), dict(lost=3), None),
            ("renamed", LEG.reading(names=[*NAMES[:2], "ankle"]), None, {}, dict(renamed=1), dict(renamed=None)),
            ("method", LEG.reading(dual=1), None, dict(method=9), dict(method=999), dict(method=None)),
            (
                "unweighted",
                LEG.with_weights([0, 1], 0),
                None,
                dict(unweighted=1),
                dict(unweighted=2),
                dict(unweighted=None),
            ),
            ("uneven", LEG.with_weights([0, 1], 0.4), None, dict(uneven=1), dict(uneven=2), dict(uneven=None)),
            ("uneven", LEG.with_weights([0], (0.9, 0, 0)), None, dict(sums=0.09), None, dict(sums=0.11)),
            ("uneven", LEG.with_weights([0], (0.9, 0, 0)), None, {}, None, dict(sums=None)),
            ("new", far, None, {}, None, dict(reach=None)),
            ("new", far, None, dict(new=3), dict(new=4), dict(new=None)),
            ("influences", three, three, dict(influences=2), None, dict(influences=3)),
            ("apart", larger, None, dict(apart=0.3), None, dict(apart=0.5)),
        ):
            with self.subTest(code, passes=passes):
                self.assertIn(code, self.codes(now, was, **fails))
                if passes:
                    report = self.compare(now, was, **passes)
                    self.assertNotIn(f"deform.{code}", [i.code for i in report.issues])
                    # Past the limit of a distance is what is told; within it nothing is wrong.
                    self.assertEqual("stray" in passes, f"deform.{code}" not in [i.code for i in report.allowed])
                if unread:
                    report = self.compare(now, was, **unread)
                    self.assertNotIn(f"deform.{code}", [i.code for i in (*report.issues, *report.allowed)])

    def test_no_influence_turned(self):
        """Then the poses alone say how it goes; with none, nothing does."""
        wrong = LEG.with_weights(200, (0.2, 0.3, 0.5))
        report = self.compare(wrong.reading([BENT]), LEG.reading([BENT]), degrees=None)
        self.assertEqual(([i.code for i in report.issues], report.turned), (["deform.strayed"], None))
        self.assertNotIn("turned", str(report))
        (issue,) = self.compare(wrong, degrees=None).issues
        self.assertEqual(issue.code, "deform.unread")
        self.assertIn("no influence is turned", issue.message)

    @staticmethod
    def without_foot():
        skin = LEG.with_weights(slice(None), (0.5, 0.5, 0)).skin()
        skin = skin._replace(influences=NAMES[:2], pivots=PIVOTS[:2], parents=PARENTS[:2])
        return LEG.reading()._replace(skin=skin)

    def test_what_is_let_through_is_printed(self):
        wrong = LEG.with_weights(200, (0.2, 0.3, 0.5))
        shown = str(self.compare(wrong, most=1))
        self.assertIn(": ok\n  let through by the limits:\n  deform.weights", shown)
        self.assertNotIn("let through", str(self.compare(wrong)))

    def test_a_vertex_between_has_a_limit_of_its_own(self):
        fewer = Leg(AROUND, 19)
        wrong = fewer.with_weights(slice(7 * AROUND, 7 * AROUND + 3), (0.3, 0.4, 0.3))
        self.assertEqual(self.codes(wrong, between=50), [])
        self.assertEqual(self.codes(wrong, stray=50), ["weights"])

    def test_how_far_from_the_surface_a_vertex_is_still_held_to_it(self):
        off = Leg(points=LEG.points * [1.5, 1, 1.5], quads=LEG.quads[1:], weights=LEG.weights)
        self.assertEqual(self.codes(off), ["unmatched"])
        self.assertEqual(self.compare(off, reach=5).judged, len(LEG.points))

    def test_the_influences_past_the_first_few_share_a_line(self):
        count, spots = 8, 8 * 8
        points = np.array([[x, 0, z] for x in range(8) for z in range(8)], float)
        quads = [[i, i + 1, i + 9, i + 8] for i in range(spots - 8) if i % 8 < 7]
        skin = DeformSkin(
            [f"j{i}" for i in range(count)],
            range(spots),
            np.arange(spots) // 8,
            np.ones(spots),
            [[i, 1, 0] for i in range(count)],
            [-1] * count,
        )
        flat = DeformReading(np.array(quads)[:, [0, 1, 2]], {"rest": points}, skin)
        report = self.compare(flat._replace(skin=skin._replace(which=(np.arange(spots) // 8 + 1) % count)), flat)
        self.assertEqual((len(report.turns), len(report.issues)), (8, report.SHOWN + 1))
        self.assertEqual(report.issues[-1].location, "3 more influences")


class TestRead(DeformCase):
    """How a mesh is given, and what is refused."""

    def test_as_many_poses_in_order_whatever_their_names(self):
        now = LEG.reading([BENT])
        now = now._replace(poses=dict(zip(("frame 101", "frame 120"), now.poses.values())))
        check = DeformCheck(LEG.reading([BENT]), asked="how")
        self.assertEqual((check.poses, check.asked, check.compare(now).issues), (["rest", "pose 1"], "how", []))
        with self.assertRaisesRegex(ValueError, "in 1 poses, the original in 2"):
            check.compare(LEG.reading())

    def test_no_surface_no_pose_and_other_vertices_in_one(self):
        for reading, said in (
            (LEG.reading()._replace(triangles=np.zeros((0, 3), int), of_face=None), "no surface"),
            (LEG.reading()._replace(poses={}), "one pose at least"),
            (LEG.reading()._replace(poses={"a": LEG.points, "b": LEG.points[1:]}), "other vertices"),
        ):
            with self.subTest(said), self.assertRaisesRegex(ValueError, said):
                DeformCheck(reading)
        self.assertEqual(self.codes(LEG.reading()._replace(triangles=[], of_face=[])), ["unmatched"])

    def test_meshes_read_as_one(self):
        a, b = LEG.part(range(AROUND)).reading(), LEG.part(range(10 * AROUND, 12 * AROUND)).reading()
        b = b._replace(
            skin=b.skin._replace(
                influences=NAMES[::-1], which=2 - b.skin.which, pivots=PIVOTS[::-1], parents=[1, 2, -1]
            )
        )
        one = DeformReading.joined([a, b, b._replace(skin=None)])
        first, second = len(a.poses["rest"]), len(b.poses["rest"])
        self.assertEqual(len(one.poses["rest"]), first + 2 * second)
        self.assertEqual((one.skin.influences, one.skin.parents), (NAMES, PARENTS))
        np.testing.assert_array_equal(one.skin.pivots, [PIVOTS] * 3)
        self.assertEqual(one.triangles[len(a.triangles)].min(), first + b.triangles[0].min())
        self.assertEqual(len(np.unique(one.of_face)), 5 * AROUND)
        self.assertEqual(self.compare(DeformReading.joined([a, b])).issues, [])
        self.assertEqual(len(self.compare(one).unweighted), second)
        with self.assertRaisesRegex(ValueError, "same poses"):
            DeformReading.joined([a, LEG.reading([BENT])])

    def test_meshes_read_as_one_keep_how_each_is_held(self):
        half = LEG.part(range(AROUND))
        a, b = half.reading(), half.reading(dual=1.0)
        rows, goes = b.skin.vertices, np.full((len(b.skin.vertices), 3), 7.0)
        skin = DeformReading.joined([a, b._replace(skin=b.skin._replace(alone=goes))]).skin
        np.testing.assert_array_equal(skin.alone, np.concatenate([half.points[rows], goes]))
        self.assertEqual(skin.dual.tolist(), [0] * len(half.points) + [1] * len(half.points))

    def test_meshes_read_as_one_in_any_order(self):
        """Each with an influence of the same name that turns elsewhere, or blended its own way."""
        two = LEG.part(range(4 * AROUND))
        far = two.reading()
        far = far._replace(
            poses={"rest": two.points + (5, 0, 0)}, skin=far.skin._replace(pivots=PIVOTS + (5, 0, 0), dual=1.0)
        )
        bare = Leg(points=two.points + (-5, 0, 0), quads=two.quads, weights=two.weights).reading()._replace(skin=None)
        near, wrong = two.reading(), two.with_weights(30, (0, 0, 1)).reading()
        for label, was, now, past in (
            ("the same", [near, far, bare], [near, far, bare], 0),
            ("another order", [near, far, bare], [bare, far, near], 0),
            ("and one held wrong", [near, far], [far, wrong], 1),
        ):
            with self.subTest(label):
                report = self.compare(DeformReading.joined(now), DeformReading.joined(was))
                self.assertEqual((len(report.past), report.blended), (past, []), report)
        alone = self.compare(wrong, near)
        self.assertAlmostEqual(report.turns[0].percent * report.size, alone.turns[0].percent * alone.size)
        self.assertEqual(report.turns[0].pivot, 0)
        moved = far._replace(skin=far.skin._replace(pivots=PIVOTS + (5, 0.5, 0)))
        report = self.compare(DeformReading.joined([moved, near]), DeformReading.joined([near, far]))
        self.assertEqual((len(report.past), report.issues[0].code), (len(two.points), "deform.weights"))
        self.assertIn("turns about a place", report.issues[0].message)

    def test_influences_of_one_name_in_one_skin(self):
        """As a file may list them: each is its own."""
        skin = LEG.skin(names=["hip", "bone", "bone"])
        one = LEG.reading()._replace(skin=skin)
        both = DeformReading.joined([one, LEG.reading()._replace(skin=None)]).skin
        self.assertEqual((list(both.influences), both.which.tolist()), (["hip", "bone", "bone"], skin.which.tolist()))
        self.assertEqual(self.codes(one, one), [])
        gone = self.compare(one._replace(skin=None), one)
        self.assertEqual(gone.lost["bone"], int((LEG.weights[:, 1:] > 1e-6).sum()))

    def test_an_applications_reader_reads_both_sides_alike(self):
        """In one go where neither was read before: what poses the rig is called once."""
        read = []

        def reader(groups, poses):
            read.append((groups, poses))
            return [LEG.reading([BENT] if poses else ()) for _group in groups]

        frames = range(1, 3)
        check = DeformCheck.read_by(reader, "leg", frames)
        self.assertEqual((read, check.asked, check.poses), ([(["leg"], [1, 2])], [1, 2], ["rest", "pose 1"]))
        read.clear()
        self.assertTrue(DeformCheck.compare_by(reader, "copy", check).ok)  # as the original was
        self.assertTrue(DeformCheck.compare_by(reader, "copy", check, poses=(5, 6)).ok)
        self.assertEqual(read, [(["copy"], [1, 2]), (["copy"], [5, 6])])
        read.clear()
        up = {"up": print}
        self.assertTrue(DeformCheck.compare_by(reader, "copy", "leg", poses=up).ok)
        self.assertEqual(read, [(["leg", "copy"], up)])
        self.assertIsNot(read[0][1], up)  # the caller's own may change
        self.assertTrue(DeformCheck.compare_by(reader, "copy", "leg").ok)
        self.assertEqual(read[1:], [(["leg", "copy"], None)])

    def test_a_check_whose_poses_were_called_is_given_them_again(self):
        """What posed the rig left it in the last of them, so how it stands is no more what it was."""
        rig = {"at": STRAIGHT}

        def reader(groups, poses):
            stood = [LEG.goes(rig["at"]) for _name in DeformCheck.through(poses, print)]
            return [LEG.reading()._replace(poses=dict(zip(("a", "b"), stood))) for _group in groups]

        up = {"up": lambda: rig.update(at=BENT)}
        check = DeformCheck.read_by(reader, "leg", up)
        with self.assertRaisesRegex(ValueError, "stood.*give the poses again"):
            DeformCheck.compare_by(reader, "leg", check)
        rig["at"] = STRAIGHT
        self.assertTrue(DeformCheck.compare_by(reader, "leg", check, poses=up).ok)
        rig["at"] = STRAIGHT
        self.assertTrue(DeformCheck.compare_by(reader, "leg", "leg", poses=up).ok)
        still = DeformCheck.read_by(reader, "leg", {})  # nothing was called
        self.assertTrue(DeformCheck.compare_by(reader, "leg", still).ok)

    def test_the_limits_go_with_what_a_reader_reads(self):
        given = {"leg": LEG.reading(), "copy": LEG.with_weights(200, (0.2, 0.3, 0.5)).reading()}

        def reader(groups, poses):
            return [given[group] for group in groups]

        for limits, ok in ((None, False), (DeformLimits(most=1), True)):
            for original in ("leg", DeformCheck.read_by(reader, "leg")):
                self.assertEqual(DeformCheck.compare_by(reader, "copy", original, limits).ok, ok)

    def test_a_scene_is_taken_through_the_poses(self):
        went = []
        self.assertEqual(list(DeformCheck.through(None, went.append)), ["as it stands"])
        self.assertEqual(list(DeformCheck.through([1, 2.5], went.append)), ["frame 1", "frame 2.5"])
        named = DeformCheck.through({"up": lambda: went.append("up")}, went.append)
        self.assertEqual((next(named), went), ("as it stands", [1, 2.5]))
        self.assertEqual((next(named), went[-1]), ("up", "up"))
        with self.assertRaisesRegex(ValueError, "No frame"):
            list(DeformCheck.through([], went.append))
        with CancelScope() as scope:
            scope.cancel()
            with self.assertRaises(OperationCancelled):
                list(DeformCheck.through([1], went.append))


if __name__ == "__main__":
    unittest.main()

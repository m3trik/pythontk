# !/usr/bin/python
# coding=utf-8
"""A ``softMod`` moves the points of a shape as Maya's does (:class:`MaCluster` by a :class:`MaFalloff`), and a cluster
a share of any turn: held to points Maya 2025 moved, each setup of ``ma_soft_mods_measured.json.gz`` a small file and
where it has a shape's points in the world at each frame.

Run: python -m pytest tests/test_ma_soft_mod.py
"""

import gzip
import json
import math
import os
import unittest
from unittest import mock

import numpy as np

from pythontk.file_utils.ma_file.ma_cluster import MaCluster
from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_falloff import MaFalloff
from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_nodes import MaNodes
from pythontk.file_utils.ma_file.ma_ramp import MaStops
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaMesh
from pythontk.file_utils.ma_file.ma_text import MaText
from pythontk.file_utils.ma_file.ma_unread import MaUnread

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class _Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(os.path.join(FIXTURES, "ma_soft_mods_measured.json.gz"), "rt", encoding="utf-8") as held:
            cls.scenes = json.load(held)

    def load(self, name):
        held = self.scenes[name]
        return MaEval(MaText.parse(held["ma"].encode("utf-8"))), held["truth"]

    @staticmethod
    def points(values, shape):
        """Where each point of *shape* stands in the world; ``None`` where that is not known."""
        if shape.type == "mesh":
            out = MaDeforms.points(values, shape)
        else:
            curve = MaCurveShape.of(values, shape)
            out = None if curve is None or curve.behind else np.array(curve.points, "f8")[:, :3]
        world = np.reshape(values.world(shape), (4, 4))
        return None if out is None else out @ world[:3, :3] + world[3, :3]


class TestMeasured(_Case):
    def test_each_setup_moves_every_point_as_maya_does(self):
        for name in self.scenes:
            if name == "surface":
                continue
            values, truth = self.load(name)
            for frame, rows in truth.items():
                values.go(float(frame))
                for shape, want in rows.items():
                    with self.subTest(name, frame=frame, shape=shape):
                        got, want = self.points(values, values.scene.find(shape)[0]), np.reshape(want, (-1, 3))
                        self.assertIsNotNone(got)
                        self.assertLess(np.abs(got[: len(want)] - want).max(), 3e-6)

    def test_along_the_surface_is_not_guessed(self):
        values, _truth = self.load("surface")
        (step,) = [node for node in values.scene.nodes.values() if node.type == "softMod"]
        self.assertIsNone(MaCluster.of(values, step))
        self.assertIsNone(MaDeforms.points(values, values.scene.find("mShape")[0]))


class TestCarried(_Case):
    """What another app has of one, live, and what is said, by its name, of a setting it has not."""

    #: ``{a setup: the setting of it no share is had of there}``; every other is carried, and nothing said.
    SAID = {
        "surface": "Falloff Mode: Surface",
        "around_far": "Falloff Around Selection without Falloff Masking",
        "over": "falloffCurve past 0 or 1",
        "keyed": "falloffCenter plays",
        "wcm": "how its handle stood as it was bound",
        "wcm_turn0": "how its handle stood as it was bound",
        "shear": "shear on its handle",
        "under_abs": "shear on its handle",
        "rotate_axis": "rotateAxis on its handle",
        "negative": "a size below nothing on its handle",
        "no_stops": "falloffCurve with no key",
        "en_neg_cluster_part": "points it takes nothing of, some of which it is not given",
        **dict.fromkeys(("opm_plays_softMod_painted", "opm_plays_softMod_free", "opm_plays_cluster_en", "opm_plays_cluster_painted", "opm_plays_cluster_free"), "offsetParentMatrix plays"),
        **dict.fromkeys(("interp1", "interp2", "far_turn3", "soft_turn5", "soft_turn7", "cluster_turn1", "cluster_turn4"), "the way round its handle turns"),
        # Bug, fixed 2026-12-29: past a half on frames the file plays, by a time warp or on past its keys, and unsaid.
        **dict.fromkeys(("warp_cluster", "goes_on_cluster", "goes_on_softMod"), "the way round its handle turns"),
        # Bug, fixed 2026-12-30: so did one that a layer, an expression, a wire or a constraint turns so far, or sizes
        # below nothing, on any frame but the one the file was saved at.
        **dict.fromkeys(("by_layer_cluster", "by_layer_over_cluster", "by_layer_softMod", "by_expr_cluster", "by_expr_softMod", "by_wire_cluster"), "the way round its handle turns"),
        **dict.fromkeys(("by_orient3_cluster", "by_orient3_softMod", "by_parent_cluster"), "the way round its handle turns"),
        **dict.fromkeys(("by_size_cluster", "by_size_softMod"), "a size below nothing on its handle"),
        # Bug, fixed 2026-12-30: one turned by just half a turn went the other way round there, up to twice as far off as
        # the point is from what it turns about, and unsaid.
        **dict.fromkeys(("half_cluster", "by_aim_softMod"), "the way round its handle turns"),
    }

    def test_a_setting_only_maya_has_is_said_by_its_name(self):
        """Bug, fixed 2026-12-28: every ``softMod`` left its shape undeformed."""
        for name in self.scenes:
            with self.subTest(name):
                values, _truth = self.load(name)
                said, why = [line for line in MaUnread(values.scene, values).sentences() if "time warp" not in line], self.SAID.get(name)
                self.assertEqual(len(said), 1 if why else 0, said)
                self.assertTrue(not why or f"({why})" in said[0], said)

    def test_a_point_taken_whole_or_not_at_all_goes_no_way_round(self):
        """Added: 2026-12-30. A share of the way has one; the whole of it and none of it have not. What it is given
        and takes none of goes as what the handle hangs under, though, which an *Offset Parent Matrix* is part of."""
        way, plays = "(the way round its handle turns)", "(offsetParentMatrix plays)"
        for name, count, taken, why in (("half_cluster", 15, 0.5, way), ("half_cluster", 15, 0, ""), ("half_cluster", 15, 1, ""), ("opm_plays_cluster_painted", 221, 0, plays), ("opm_plays_cluster_painted", 221, 1, "")):
            values, _truth = self.load(name)
            ma, (step,) = values.scene, [node for node in values.scene.nodes.values() if node.type == "cluster"]
            ma.say(step, f'setAttr -s {count} ".wl[0].w[0:{count - 1}]" {" ".join(["1", *[str(taken)] * (count - 2), "1"])}')
            with self.subTest(name, taken=taken):
                said = MaUnread(ma, MaEval(ma)).sentences()
                self.assertEqual([why in line for line in said], [True] if why else [], said)

    def test_the_way_its_handle_turns_is_that_of_the_frames_alone(self):
        """Bug, fixed 2026-12-29: a ``softMod`` whose handle swings by a quarter turn was left out on its second
        lap: the few keys it came home by turn it past there between two frames, where neither app plays it."""
        for last, why in ((2, ""), (3, "the way round its handle turns")):
            values, _truth = self.load("all")
            ma, handle = values.scene, values.scene.find("sHandle")[0]
            ma.say(handle, 'setAttr ".r" -type "double3" 0 90 37')
            bulges = (f'setAttr -s 2 ".ktv[0:1]"  1 90 {last} 90', *(f'setAttr -s 2 ".{side}[0:1]"  {rows}' for side, rows in (("kit", "1 1"), ("kot", "1 1"), ("kix", "1 1"), ("kox", "1 1"), ("kiy", "0 -40"), ("koy", "40 0"))))
            ma.wire(ma.make("animCurveTA", "turn", None, *bulges), "o", handle, "ry")
            values = MaEval(ma)
            self.assertGreater(values.played(ma.find("turn")[0], [(1 + last) / 2])[0], 1.9)
            with self.subTest(last):
                (step,) = [node for node in ma.nodes.values() if node.type == "softMod"]
                self.assertEqual(MaCluster.of(values, step).unplain(values), why)

    def test_a_long_play_is_looked_at_once_and_only_where_it_could_go_the_long_way(self):
        """Bug, fixed 2026-12-29: each frame's turn was worked out by itself, at each question: seconds a cluster."""
        for far, most in ((40, 0), (80, 2)):
            values, _truth = self.load("goes_on_cluster")
            ma, (turn,) = values.scene, values.scene.find("sHandle_rotateZ")
            ma.say(turn, 'setAttr ".pst" 0', f'setAttr -s 2 ".ktv[0:1]"  1 0 2000 {far}')
            values, (step,) = MaEval(ma), ma.find("s")
            with self.subTest(far), mock.patch.object(MaMatrix, "slerp_each", side_effect=MaMatrix.slerp_each) as worked:
                self.assertTrue(MaCluster.of(values, step).turns_near(values))
                self.assertEqual(worked.call_count, most)
                worked.reset_mock()
                values.go(700.0)
                self.assertTrue(MaCluster.of(values, step).turns_near(values))
                self.assertEqual(worked.call_count, 0)

    def test_every_handle_something_else_turns_is_looked_at_in_one_pass(self):
        """Added: 2026-12-30. A face has a cluster for each control, and each frame gone to is worked out anew."""
        values, _truth = self.load("by_wire_cluster")
        ma, (lead,) = values.scene, values.scene.find("ctl")
        for at in range(6):  # more, each wired alike
            other = ma.make("transform", f"h{at}", None)
            shape = ma.make("clusterHandle", f"h{at}Shape", other)
            step = ma.make("cluster", f"c{at}", None, 'setAttr ".ait" 0')
            ma.wire(lead, "r", other, "r")
            ma.wire(other, "wm[0]", step, "ma")
            ma.wire(shape, "x", step, "x")
        values = MaEval(ma)
        steps = [node for node in ma.nodes.values() if node.type == "cluster"]
        self.assertEqual(len(steps), 7)
        with mock.patch.object(values, "go", side_effect=values.go) as went:
            self.assertEqual({MaCluster.of(values, step).turns_near(values) for step in steps}, {False})
            self.assertLessEqual(went.call_count, 25)
        self.assertEqual(values.frame, values.saved_frame)

    def test_a_long_play_something_else_turns_is_looked_at_where_it_could_go_the_long_way(self):
        """Bug, fixed 2026-12-30: each frame of the file was gone to, 41 s of a landing for 50 handles over 2000 frames.
        One that comes round, once each so many frames, is met at its farthest all the same."""
        ma = self.load("by_expr_cluster")[0].scene
        ma.make("script", "playbackOptionsNode", None, 'setAttr ".b" -type "string" "playbackOptions -min 1 -max 2000 -ast 1 -aet 2000 "')
        (said,), (step,) = ma.find("expression1"), ma.find("s")
        for turn, far, most in (("sin((frame - 1) / 4000 * 6.283185307)", 150, 100), ("sin((frame - 1) / 4000 * 6.283185307)", 180.5, 100), ("sin((frame - 1) / 50 * 6.283185307)", 60, 100), ("sin((frame - 1) / 50 * 6.283185307)", 182, 300)):
            ma.say(said, f'setAttr ".ixp" -type "string" ".O[0] = {far} * {turn};"')
            values = MaEval(ma)
            with self.subTest(turn, far=far), mock.patch.object(values, "go", side_effect=values.go) as went:
                self.assertEqual(MaCluster.of(values, step).turns_near(values), far < 180)
                self.assertLessEqual(went.call_count, most)

    def test_a_frame_of_its_handles_that_plays_is_said_where_a_share_of_it_would_be(self):
        values, _truth = self.load("under")
        ma, (handle, over) = values.scene, (values.scene.find(name)[0] for name in ("sHandle", "g"))
        ma.wire(over, "m", handle, "opm")
        self.assertIn("(offsetParentMatrix plays)", MaUnread(ma, MaEval(ma)).sentences()[0])

    def test_a_share_by_an_envelope_is_one_too(self):
        """Bug, fixed 2026-12-28: a cluster whose handle's frame plays was carried under an envelope of less than
        all of it, or one that plays, by a rest that stood still: centimeters off, and nothing said."""
        for lines, wire, why in (((), False, ""), (('setAttr ".en" 0.5',), False, "offsetParentMatrix plays"), (('setAttr ".en" 1.5',), False, "offsetParentMatrix plays"), ((), True, "offsetParentMatrix plays")):
            values, _truth = self.load("opm_plays_cluster_en")
            ma, (step,) = values.scene, [node for node in values.scene.nodes.values() if node.type == "cluster"]
            ma.say(step, 'setAttr ".en" 1', *lines)
            if wire:
                ma.wire(ma.find("g")[0], "tx", step, "en")
            values, shape = MaEval(ma), ma.find("mShape")[0]
            with self.subTest(lines, wire=wire):
                self.assertEqual(MaDeforms(values, shape, MaMesh.of(values, shape)).unpulled(step), why)

    def test_one_beside_another_that_is_left_is_said_by_its_own_name(self):
        """Bug, fixed 2026-12-28: of two deformers a mesh waited on, neither was told why unless both were."""
        values, _truth = self.load("surface")
        ma, shape = values.scene, values.scene.find("mShape")[0]
        mush = ma.make("deltaMush", "dm", None, 'setAttr ".iwc" 1')
        ma.wire(values.scene.find("sHandleSoftMod")[0], "og[0]", mush, "ip[0].ig")
        ma.wire(ma.find("mShapeOrig")[0], "o", mush, "orggeom[0]")
        ma.wire(mush, "og[0]", shape, "i")
        kept, soft = MaUnread(ma, MaEval(ma)).sentences()
        self.assertIn("(deltaMush)", kept)
        self.assertIn("(Falloff Mode: Surface)", soft)

    def test_a_number_that_plays_or_a_weight_is_said_on_a_curve_alone(self):
        for lines, why in ((), ""), (('setAttr ".wl[0].w[0:1]"  1 0.5',), "its weights"), (('setAttr ".en" 0.5',), ""):
            values, _truth = self.load("on_curve")
            (step,) = [node for node in values.scene.nodes.values() if node.type == "softMod"]
            values.scene.say(step, *lines)
            nodes = MaNodes(MaEval(values.scene), values.scene.find("m"))
            ((uid, held),) = [(uid, held) for uid, held in nodes.nodes.items() if held.curves]
            over = MaDeforms(nodes.values, held.curves[0], nodes.mesh(uid))
            self.assertEqual((over.unpulled(step), over.worked() is None), (why, bool(why)))
        values.scene.wire(values.scene.find("m")[0], "tx", step, "en")
        self.assertEqual(MaDeforms(MaEval(values.scene), held.curves[0], nodes.mesh(uid)).unpulled(step), "envelope plays")

    def center(self, *lines):
        """What the center of a ``softMod`` goes with (``MaFalloff.about``) by the statements *lines*."""
        values = MaEval(MaText.parse(('//Maya ASCII 2025 scene\ncreateNode softMod -n "soft";\nsetAttr ".falloffCenter" -type "double3" 1 2 3 ;\n' + "".join(f"{line};\n" for line in lines)).encode("utf-8")))
        found = MaFalloff.about(values, values.scene.find("soft")[0])
        return found and (found[0] and found[0].name, tuple(found[1]))

    def test_what_a_center_goes_with(self):
        node = lambda kind, name, over="": f'createNode {kind} -n "{name}"{over}'  # noqa: E731
        ctl = node("transform", "ctl")
        self.assertEqual(self.center(), (None, (1.0, 2.0, 3.0)))
        spot = [ctl, node("locator", "spot", ' -p "ctl"'), 'setAttr ".lp" -type "double3" 4 5 6 ']
        self.assertEqual(self.center(*spot, 'connectAttr "spot.wp" "soft.falloffCenter"'), ("ctl", (4.0, 5.0, 6.0)))
        parts = [ctl, node("decomposeMatrix", "parts"), 'connectAttr "ctl.wm" "parts.imat"']
        self.assertEqual(self.center(*parts, 'connectAttr "parts.ot" "soft.falloffCenter"'), ("ctl", (0.0, 0.0, 0.0)))
        self.assertEqual(self.center(*parts, *(f'connectAttr "parts.ot{axis}" "soft.fc{axis}"' for axis in "xyz")), ("ctl", (0.0, 0.0, 0.0)))
        through = [ctl, node("pointMatrixMult", "through"), 'setAttr ".ip" -type "double3" 7 8 9 ', 'connectAttr "ctl.wm" "through.im"', 'connectAttr "through.o" "soft.falloffCenter"']
        self.assertEqual(self.center(*through), ("ctl", (7.0, 8.0, 9.0)))
        self.assertEqual(self.center(ctl, 'connectAttr "ctl.t" "soft.falloffCenter"'), ("ctl", (0.0, 0.0, 0.0)))
        # one of three alone, a translate that is no place of the world, a point that plays
        self.assertIsNone(self.center(ctl, 'connectAttr "ctl.tx" "soft.fcx"'))
        self.assertIsNone(self.center(ctl, 'setAttr ".rp" -type "double3" 1 0 0 ', 'connectAttr "ctl.t" "soft.falloffCenter"'))
        self.assertIsNone(self.center(node("transform", "over"), node("transform", "ctl", ' -p "over"'), 'connectAttr "ctl.t" "soft.falloffCenter"'))
        self.assertIsNone(self.center(*through, node("transform", "other"), 'connectAttr "other.t" "through.ip"'))

    def test_one_is_said_as_it_was_read(self):
        ma = MaText.new()
        held, node = MaFalloff((1.0, 0.0, -2.5), 5.0, MaStops([(0.0, 1.0, MaStops.SPLINE), (0.25, 0.5, MaStops.LINEAR), (1.0, 0.0, MaStops.LINEAR)]), (True, False, True), True, False), ma.make("softMod", "soft")
        held.say(ma, node)
        got = MaFalloff.of(MaEval(ma), node)
        self.assertEqual(got._replace(stops=got.stops.stops), held._replace(stops=held.stops.stops))


class TestFalloff(unittest.TestCase):
    STOPS = MaStops([(0.0, 1.0, MaStops.LINEAR), (1.0, 0.5, MaStops.LINEAR)])

    def test_nothing_is_taken_from_the_radius_on(self):
        held = MaFalloff((1.0, 0.0, 0.0), 2.0, self.STOPS)
        self.assertEqual(held.shares([(1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (3.0, 0.0, 0.0)]).tolist(), [1.0, 0.75, 0.0])
        for radius, taken in ((0.0, 0.0), (9.9e-6, 0.0), (1e-5, 1.0), (-1e-5, 1.0), (-2.0, 1.0)):  # its sign is no part of it
            self.assertEqual(held._replace(radius=radius).shares([(1.0, 0.0, 0.0)]).tolist(), [taken], radius)
        self.assertEqual(held._replace(radius=-2.0).shares([(1.0, 1.0, 0.0)]).tolist(), [0.75])

    def test_around_what_it_is_given_a_point_is_as_far_as_from_the_nearest(self):
        held = MaFalloff((50.0, 0.0, 0.0), 2.0, self.STOPS, around=True)
        points = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (5.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        self.assertEqual(held.shares(points, np.array([True, True, False, False])).tolist(), [1.0, 1.0, 0.75, 0.75])
        self.assertEqual(held.shares(points, np.zeros(4, bool)).tolist(), [0.0] * 4)
        for radius, taken in ((1e-7, 1.0), (0.0, 0.0), (-2.0, 0.0)):  # any radius reaches one it is given, none below nothing
            self.assertEqual(held._replace(radius=radius).shares(points).tolist(), [taken] * 4, radius)

    def test_the_nearest_of_many_is_as_of_each(self):
        """Bug, fixed 2026-12-28: each of 20,000 points was held to each it was given, two minutes of it."""
        points = np.random.default_rng(7).random((3000, 3))
        given = np.arange(3000) % 3 == 0
        far = MaFalloff._from(points, given)
        want = np.sqrt(((points[:, None] - points[given]) ** 2).sum(axis=2)).min(axis=1)
        self.assertLess(np.abs(far - want).max(), 1e-12)
        self.assertEqual(far[given].max(), 0.0)


class TestManyAtOnce(unittest.TestCase):
    def test_how_far_angles_are_is_as_one_by_one(self):
        rng = np.random.default_rng(3)
        angles, to = rng.uniform(-7.0, 7.0, (400, 3)), rng.uniform(-9.0, 9.0, (400, 3))
        angles[::5, 1] = math.pi / 2  # locked
        frames = [MaMatrix.rotation(list(row)) for row in angles]
        want = [sum(abs(v - t) for v, t in zip(MaMatrix.nearest(MaMatrix.euler(frame), row, power=1), row)) for frame, row in zip(frames, to.tolist())]
        got = MaMatrix.apart_each([np.reshape(frame, (4, 4))[:3, :3] for frame in frames], to)
        self.assertLess(np.abs(got - want).max(), 1e-7)

    def test_shares_of_a_turn_are_as_one_by_one(self):
        a, b = MaMatrix.spun((0.3, -1.1, 2.0)), MaMatrix.spun((-2.0, 0.4, 0.9), 3)
        shares = [0.0, 0.2, 0.5, 0.9, 1.0]
        for far in (False, True):
            want = [np.reshape(MaMatrix.from_quaternion(MaMatrix.slerp(a, b, share, far)), (4, 4))[:3, :3] for share in shares]
            self.assertLess(np.abs(MaMatrix.slerp_each(a, b, shares, far) - want).max(), 1e-9)
        both = MaMatrix.slerp_each(a, [b, b, a, b, a], shares, [False, True, True, False, False])
        for at, (to, far) in enumerate(((b, False), (b, True), (a, False), (b, False), (a, False))):
            self.assertLess(np.abs(both[at] - MaMatrix.slerp_each(a, to, shares, far)[at]).max(), 1e-12)
        self.assertLess(np.abs(MaMatrix.slerp_each(a, a, shares, True) - np.reshape(MaMatrix.from_quaternion(a), (4, 4))[:3, :3]).max(), 1e-12)
        half = MaMatrix.slerp_each(MaMatrix.STILL, MaMatrix.spun((0.0, math.pi / 2, 0.0)), [0.5])[0]
        self.assertLess(np.abs(half - np.reshape(MaMatrix.rotation((0.0, math.pi / 4, 0.0)), (4, 4))[:3, :3]).max(), 1e-12)


if __name__ == "__main__":
    unittest.main()

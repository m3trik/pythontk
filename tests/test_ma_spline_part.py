# coding=utf-8
"""A spline chain that takes part of its solve (Maya's ``ikBlend``), read, played and built.

The fixture is a scene Maya wrote (``fixtures/ma_spline_part.ma.gz``) and where Maya put each
joint and handle at seven frames (``.json.gz``): a share that stands still, is keyed, or is
set by a dial; joints keyed whole, about one axis or not at all; a first joint on its curve
or off it; a chain that twists, and one whose joints stretch."""

import gzip
import json
import math
import os
import re
import unittest
from unittest import mock

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_nodes import MaNodes
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_spline_part")


class SplinePartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(FIXTURE + ".ma.gz", "rb") as held:
            cls.text = ptk.MaText.parse(held.read())
        with gzip.open(FIXTURE + ".json.gz", "rt", encoding="utf-8") as held:
            cls.truth = {float(frame): nodes for frame, nodes in json.load(held).items()}
        cls.graph = MaRigReading(ptk.MaTextScene(cls.text)).graph()
        cls.records = {record["target"]["chain"][0].rsplit("/", 1)[-1][: -len("_j0")]: record for record in cls.graph["records"] if record["op"] == "spline_ik"}

    def off(self, text):
        """``{node: (how far it stands from where Maya put it, at which frame)}``, the worst."""
        values, off = ptk.MaEval(text), {}
        for frame, nodes in self.truth.items():
            values.go(frame)
            for name, matrix in nodes.items():
                far = ptk.RigVerify.worst(abs(a - b) for a, b in zip(values.world(text.find(name)[0]), matrix))
                off[name] = max(off.get(name, (0.0, 0.0)), (far, frame))
        return off

    def test_each_joint_and_handle_plays_as_maya_plays_it(self):
        off = self.off(self.text)
        self.assertEqual(len(off), 49)
        self.assertEqual({name: worst for name, worst in off.items() if worst[0] > 1e-3}, {})

    def test_a_chain_says_its_share_and_what_takes_the_solve_whole(self):
        said = {name: (record["params"].get("blend"), record["params"].get("whole")) for name, record in self.records.items()}
        self.assertEqual(set(said), {"still", "part", "keyed", "dialed", "rootoff", "twisted", "sized"})
        self.assertFalse([record for record in self.records.values() if "effector" in record["params"]], "Maya's own names")
        for name in ("still", "part"):
            self.assertIsInstance(said[name][0], float)
            self.assertTrue(0.0 < said[name][0] < 1.0, said[name])
        self.assertEqual(said["dialed"], ({"plug": "/dial.ik"}, ["xy"] * 5))
        for name in ("keyed", "twisted", "sized"):
            self.assertEqual(said[name], ({"plug": f"/{name}/{name}_ik.ikBlend"}, [""] * 5))

    def test_a_chain_no_reader_builds_keys_its_handle_where_its_solver_stands_it(self):
        nodes = MaNodes(ptk.MaEval(self.text), [self.text.nodes[uid] for uid in self.text.roots], span=(1.0, 24.0))
        nodes.curves()
        (uid,) = [uid for uid, held in nodes.nodes.items() if held.node.name == "rootoff_ik"]
        self.assertFalse(nodes.curves().get(uid, {}).get("translate"), "none is its own")
        self.assertIn(uid, nodes.solved)
        self.assertLessEqual({"translate", "rotate"}, set(nodes.solved_curves(uid)))
        played = nodes.solved_curves(uid)["translate"]
        for frame, there in self.truth.items():
            got = [channel.curve.evaluate(frame) for _axis, channel in sorted(played.items())]
            above = nodes.values.world(self.text.find("rootoff")[0])
            want = [a - b for a, b in zip(there["rootoff_ik"][12:15], above[12:15])]  # its group only stands aside
            self.assertLess(math.dist(got, want), 2e-2, frame)

    def test_what_a_solve_plays_is_worked_out_for_those_it_is_asked_of_alone(self):
        """Bug/Fixed 2026-12-27: every node under a solve was sampled on every frame, though a
        rig that is built needs none of it: a scene of 4741 frames with four looms read for 15
        minutes, all of them live in the end."""
        nodes = MaNodes(ptk.MaEval(self.text), [self.text.nodes[uid] for uid in self.text.roots], span=(1.0, 24.0))
        nodes.curves()
        gone, go = [], nodes.values.go
        nodes.values.go = lambda frame: (gone.append(frame), go(frame))[1]
        self.assertGreater(len(nodes.solved), 3)
        some = sorted(nodes.solved)[:3]
        nodes.play_solves(some)
        self.assertEqual(sorted(set(gone)), [float(frame) for frame in range(1, 25)])
        self.assertLessEqual(len(gone), 25, "each frame once for all that are asked for together")
        gone.clear()
        for uid in some:
            nodes.solved_curves(uid)
        self.assertEqual(gone, [], "and never again")

    def test_a_joint_holds_beneath_the_solve_what_the_file_says(self):
        nodes = MaNodes(ptk.MaEval(self.text), [self.text.nodes[uid] for uid in self.text.roots], span=(1.0, 24.0))
        joint = self.text.find("dialed_j1")[0]
        (uid,) = [uid for uid, held in nodes.nodes.items() if held.node is joint]
        nodes.values.stands_at = 24.0
        nodes.values.go(24.0)
        self.assertEqual([round(v, 4) for v in nodes.setting(uid, "rotate")[:2]], [2.8607, 9.515])
        self.assertEqual(set(nodes.curves()[uid]["rotate"]), {2}, "only what a key sets is its own")
        beneath = nodes.local(uid)
        nodes.play_solves([uid])
        self.assertNotAlmostEqual(nodes.setting(uid, "rotate")[1], 9.515, 1)
        self.assertEqual(set(nodes.curves()[uid]["rotate"]), {0, 1, 2})
        # Bug/Fixed 2026-12-22: where it stands goes with them. One asked before stayed, so a
        # node whose rig was baked at last landed as it stood beneath it.
        self.assertGreater(abs(nodes.local(uid) - beneath).max(), 1e-3)


class HungSplineTest(unittest.TestCase):
    """Chains whose joints, whose curve, or both hang under a group sized unevenly and turned, or mirrored,
    each curve bent by two clusters (``ma_hung_splines``: as another app's rig is written, two of its groups playing,
    one of them there before its curve was bound; ``ma_leaning_splines``: only one of the two leans)."""

    @staticmethod
    def held(name):
        fixture = os.path.join(os.path.dirname(FIXTURE), name)
        with gzip.open(fixture + ".ma.gz", "rb") as held:
            text = ptk.MaText.parse(held.read())
        with gzip.open(fixture + ".json.gz", "rt", encoding="utf-8") as held:
            return text, {float(frame): nodes for frame, nodes in json.load(held).items() if frame != "moved"}

    @staticmethod
    def bends(text):
        """``{a curve: what holds its points}``, as another app's hooks would."""
        nodes = MaNodes(ptk.MaEval(text), [text.nodes[uid] for uid in text.roots], span=(1.0, 24.0))
        curves = {node.name: (uid, node.curves[0]) for uid, node in nodes.nodes.items() if node.kind == "Curve"}
        return {name: ptk.MaDeforms(nodes.values, shape, nodes.mesh(uid)).held() for name, (uid, shape) in curves.items()}

    def test_each_stands_where_maya_puts_it(self):
        """Bug, fixed 2026-12-26: a joint strode along its curve in the world, where Maya's solver measures
        each in the frame its own joint turns in: up to 4.5 units off under an uneven group."""
        for name in ("ma_hung_splines", "ma_leaning_splines"):
            text, truth = self.held(name)
            values = ptk.MaEval(text)
            for frame, nodes in truth.items():
                values.go(frame)
                far = {node: max(abs(a - b) for a, b in zip(values.world(text.find(node)[0]), want)) for node, want in nodes.items()}
                with self.subTest(name, frame=frame):
                    self.assertEqual({node: off for node, off in far.items() if off > 1e-3}, {})

    def test_a_cluster_says_where_its_curve_has_gone_from(self):
        """Bug, fixed 2026-12-26: one whose curve was grouped, or moved, since it was bound held no point as
        another app's hook does, and was baked with all that runs on that curve."""
        stood = {}
        for name, held in [*self.bends(self.held("ma_hung_splines")[0]).items(), *self.bends(self.held("ma_leaning_splines")[0]).items()]:
            self.assertEqual([points.tolist() for _step, _held, points, *_how in held or ()], [[1], [3]], name)
            (stood[name],) = {how[-1] and tuple(how[-1]) for _step, *how in held}
        none = tuple(map(float, ptk.MaMatrix.IDENTITY))
        self.assertNotIn(stood.pop("rail_bound"), (None, none))  # bound under its group, which plays
        self.assertEqual({name for name, at in stood.items() if at is None}, {"rail_own"})  # the one that never moved
        self.assertEqual({at for at in stood.values() if at is not None}, {none})

    def test_two_that_take_one_point_of_a_curve_that_has_gone_are_mayas_alone(self):
        """The next takes the point on from where the curve is, where Maya counts it from where it was bound."""
        text, _truth = self.held("ma_leaning_splines")
        for way in ("own", "src"):
            text.put(text.find(f"cl3_{way}")[0], "ip[0].gtg", f"cl1_{way}", kind="string")
        held = self.bends(text)
        self.assertEqual([len(held["rail_own"]), held["rail_src"]], [2, None])


class RetypeTest(unittest.TestCase):
    """A node made a handle: what it was given of the type's own is the type's own again."""

    def handle(self, *lines):
        text = ptk.MaText.parse(("//Maya ASCII 2025 scene\ncurrentUnit -l centimeter -a degree -t film;\ncreateNode transform -n \"h\";\n" + "".join(f"\t{line};\n" for line in lines)).encode())
        node = text.find("h")[0]
        text.retype(node, "ikHandle")
        return text, node

    def test_nothing_is_declared_twice_and_a_choice_is_its_number(self):
        text, node = self.handle(
            'addAttr -ci true -k true -sn "rootOnCurve" -ln "rootOnCurve" -at "bool"',
            'setAttr -k on ".rootOnCurve" yes',
            'addAttr -ci true -k true -sn "dWorldUpType" -ln "dWorldUpType" -dt "string"',
            'setAttr -k on ".dWorldUpType" -type "string" "Object Rotation Up (Start/End)"',
            'addAttr -ci true -k true -sn "mine" -ln "mine" -at "double"',
            'setAttr -k on ".mine" 3',
        )
        said = "".join(node.text)
        self.assertEqual(re.findall(r'addAttr.*-ln "(\w+)"', said), ["mine"])
        self.assertNotIn("string", said)
        self.assertIn('setAttr ".rootOnCurve" yes', said)
        self.assertIn('setAttr -k on ".mine" 3', said)
        values = ptk.MaEval(text)
        self.assertEqual((values.get(node, "dWorldUpType"), bool(values.get(node, "rootOnCurve"))), (4, True))


if __name__ == "__main__":
    unittest.main()


class ApartSplineTest(unittest.TestCase):
    """Chains another app's own spline solver cannot match (``ma_splines_apart``): the chain or its curve
    alone under an uneven group, a first joint off the curve, a chain longer than it, and each way up."""

    @classmethod
    def setUpClass(cls):
        cls.text, cls.truth = HungSplineTest.held("ma_splines_apart")

    def test_each_stands_where_maya_puts_it(self):
        values = ptk.MaEval(self.text)
        for frame, nodes in self.truth.items():
            values.go(frame)
            far = {node: max(abs(a - b) for a, b in zip(values.world(self.text.find(node)[0]), want)) for node, want in nodes.items()}
            with self.subTest(frame=frame):
                self.assertEqual({node: off for node, off in far.items() if off > 1e-3}, {})

    def test_a_chain_is_looked_at_where_it_goes_over_its_curves_end(self):
        """Bug, fixed 2026-12-26: a scene is checked at five frames of its range, and a chain another app
        turns its own way past its curve's end, between them, landed up to 1.7 degrees off, unsaid."""
        scene = ptk.MaTextScene(self.text)
        names = ("own", "src", "far", "long", "longup", "over")
        looked = dict(zip(names, scene.strained([self.text.find(f"{name}_j0")[0] for name in names], 1.0, 24.0)))
        self.assertEqual({name for name, frames in looked.items() if frames}, {"long", "longup", "over"})
        self.assertEqual(looked["over"], [9.0])  # past it from 9 to 11 alone, the most at 9
        self.assertEqual(scene.values.frame, scene.values.saved_frame)  # and none is left at another frame

    def test_all_chains_are_looked_at_in_one_walk_of_the_frames(self):
        """Bug, fixed 2026-12-30: each chain walked the range by itself, and to go to a frame works out again
        whatever moves, of every chain: a scene of many took the square of what one does."""
        scene, went = ptk.MaTextScene(self.text), []
        for names in (("over",), ("own", "src", "far", "long", "longup", "over")):
            with mock.patch.object(scene.values, "go", side_effect=scene.values.go) as go:
                scene.strained([self.text.find(f"{name}_j0")[0] for name in names], 1.0, 24.0)
            went.append(go.call_count)
        self.assertEqual(*went)

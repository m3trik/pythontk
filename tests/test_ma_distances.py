# !/usr/bin/python
# coding=utf-8
"""What a Maya scene measures between two points, and what that drives: read as a distance where
each point is where something stands, as plain numbers else; and written back as Maya's own node."""

import gzip
import json
import os
import unittest

from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph
from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_rigging import MaRigBuilder
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_text import MaText

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'


class _Case(unittest.TestCase):
    def graph(self, scene):
        return RigGraph.from_dict(MaRigReading(MaTextScene(scene)).graph())

    def stretches(self):
        with gzip.open(os.path.join(FIXTURES, "ma_stretches.ma.gz"), "rb") as fh:
            scene = MaText.parse(fh.read())
        with gzip.open(os.path.join(FIXTURES, "ma_stretches.json.gz"), "rt") as fh:
            return scene, json.load(fh)

    def record(self, rig, target):
        (record,) = [r for r in rig.records if r.target == target or isinstance(r.target, dict) and r.target.get("id") == target]
        return record

    def between(self, *lines, made='createNode distanceBetween -n "span";'):
        """Two locators, one off its transform, and a rod; *made* measures, *lines* wire it."""
        return self.graph(self.scene(*lines, made=made))

    def scene(self, *lines, made='createNode distanceBetween -n "span";', far=4.0):
        body = """
createNode transform -n "grp";
	setAttr ".t" -type "double3" 1 2 3 ;
createNode transform -n "a" -p "grp";
createNode locator -n "aShape" -p "a";
createNode transform -n "b";
	setAttr ".t" -type "double3" 4 0 0 ;
createNode locator -n "bShape" -p "b";
	setAttr -k off ".lp" -type "double3" 0 5 0 ;
createNode transform -n "rod";
	setAttr ".tx" %r;
""" % far
        return MaText.parse((HEAD + body + made + "\n" + "\n".join(f"connectAttr {line};" for line in lines) + "\n").encode())


class TestStretches(_Case):
    """``ma_stretches``: the usual stretch of an IK limb and four ways else to measure."""

    def test_each_stands_as_in_maya(self):
        scene, truth = self.stretches()
        values, off = MaEval(scene), {}
        for frame, rows in truth.items():
            values.go(float(frame))
            for name, want in rows.items():
                far = RigVerify.worst(abs(a - b) for a, b in zip(values.world(scene.find(name)[0]), want))
                if far > 1e-4:
                    off[name] = far
        self.assertEqual(off, {})

    def test_each_is_read_as_what_it_measures(self):
        scene, _truth = self.stretches()
        rig = self.graph(scene)
        self.assertEqual([r.op for r in rig.records if r.shape == "opaque"], [])
        measures = {
            "/arm_ctl/up.scale.x": ("/arm_ctl/arm_root", "/hand_ctl/arm_tip"),
            "/tool_bar.scale.y": ("/tool_a", "#tool_b_localPosition"),  # off its transform: a point of its own
            "/keyed_rod.translate.y": ("/tool_grp/tool_b", "/tool_a"),  # off a matrix taken apart
        }
        for target, ends in measures.items():
            with self.subTest(target):
                (source,) = [s for s in self.record(rig, target).sources if s.get("measure")]
                self.assertEqual((source["measure"], source["id"], source["to"]), ("distance", *ends))

    def test_a_limb_pinned_to_its_own_root_is_no_loop(self):
        """Bug, fixed 2026-12-23: a point constraint counted as reading its target whole, the
        size the distance drives included, so the usual stretch looped and was baked."""
        scene, _truth = self.stretches()
        pin = self.record(self.graph(scene), "/arm_ctl/arm_root")
        self.assertEqual(pin.reads(), {"/arm_ctl/up": {"translate"}})

    def test_the_hand_turns_by_its_own_keys(self):
        """Bug, fixed 2026-12-23: the last joint of a chain counted as turned by its IK, and its
        own keys were silenced."""
        scene, _truth = self.stretches()
        (ik,) = [r for r in self.graph(scene).records if r.op == "ik"]
        self.assertEqual(ik.turned_ids(), ["/arm_ctl/up", "/arm_ctl/up/lo"])


class TestReads(_Case):
    WIRES = {
        "matrices": ('"a.wm" "span.im1"', '"b.wm" "span.im2"'),
        "locators": ('"aShape.wp" "span.p1"', '"b.wm" "span.im2"'),
    }

    def test_a_point_is_where_something_stands(self):
        for name, wires in self.WIRES.items():
            with self.subTest(name):
                record = self.record(self.between(*wires, '"span.d" "rod.tx"'), "/rod.translate.x")
                (source,) = record.sources
                self.assertEqual((source["measure"], source["id"], source["to"]), ("distance", "/grp/a", "/b"))

    def test_a_distance_tool_is_the_same_rule(self):
        tool = 'createNode transform -n "tool";\ncreateNode distanceDimShape -n "toolShape" -p "tool";'
        record = self.record(self.between('"aShape.wp" "toolShape.sp"', '"bShape.wp" "toolShape.ep"', '"toolShape.distance" "rod.tx"', made=tool), "/rod.translate.x")
        (source,) = record.sources
        self.assertEqual((source["measure"], source["id"], source["to"]), ("distance", "/grp/a", "#b_localPosition"))

    def test_plain_numbers_are_the_root_of_their_squares(self):
        rig = self.between('"a.t" "span.p1"', '"b.t" "span.p2"', '"span.d" "rod.tx"')
        record = self.record(rig, "/rod.translate.x")
        self.assertEqual((record.op, len(record.sources)), ("expr", 6))
        self.assertTrue(all(source["plug"].split(".")[1] == "translate" for source in record.sources))
        self.assertIn("sqrt", record.params["expr"])

    def test_each_plays_the_same_at_home(self):
        """A distance goes home as Maya's node, between places as of plain numbers."""
        numbers = ('"a.t" "span.p1"', '"b.t" "span.p2"')
        for name, wires, far in (("places", self.WIRES["matrices"], 22.0**0.5), ("numbers", numbers, 4.0)):
            with self.subTest(name):
                wired = self.scene(*wires, '"span.d" "rod.tx"', far=far)
                home = self.scene(made="", far=far)
                self.assertEqual(MaRigBuilder(home).build(MaRigReading(MaTextScene(wired)).graph(), list(home.nodes.values()))["baked"], [])
                self.assertEqual([node.type for node in home.nodes.values() if node.type in ("distanceBetween", "expression")], ["distanceBetween"])
                self.assertAlmostEqual(MaEval(home).world(home.find("rod")[0])[12], far, 6)

    def test_one_end_left_alone_is_the_worlds_origin(self):
        """Bug, fixed 2026-12-23: a distance with one end wired by a matrix was baked."""
        scene = self.scene('"a.wm" "span.im1"', '"span.d" "rod.tx"')
        graph = MaRigReading(MaTextScene(scene)).graph()
        record = self.record(RigGraph.from_dict(graph), "/rod.translate.x")
        self.assertEqual([(source["measure"], source["id"], source["part"]) for source in record.sources], [("place", "/grp/a", f"t{axis}") for axis in "xyz"])
        home = self.scene(made="")
        self.assertEqual(MaRigBuilder(home).build(graph, list(home.nodes.values()))["baked"], [])
        self.assertAlmostEqual(MaEval(home).world(home.find("rod")[0])[12], 14.0**0.5)

    def test_what_a_node_works_out_is_no_plug_of_it(self):
        """Bug, fixed 2026-12-23: a box's side read as a number of the node's, which holds 0."""
        rig = self.between('"a.bbnx" "rod.tx"', made="")
        self.assertEqual([r.shape for r in rig.records], ["opaque"])


if __name__ == "__main__":
    unittest.main()

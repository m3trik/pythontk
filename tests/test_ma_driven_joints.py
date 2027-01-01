# !/usr/bin/python
# coding=utf-8
"""Which joints a rig sets or reads a channel at a time (``MaEval.slides``, ``MaEval.spells``),
over a scene Maya wrote: joints turned from their parents' axes, by an orient or by the pose
their skin was bound in, keyed, driven, read and solved (``fixtures/ma_driven_joints``)."""

import gzip
import json
import math
import os
import tempfile
import unittest

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_math import MaMatrix

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class TestDrivenJoints(unittest.TestCase):
    #: How far a joint may stand from where Maya stood it (centimeters).
    NEAR = 2e-3

    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "ma_driven_joints.ma")
            with gzip.open(os.path.join(FIXTURES, "ma_driven_joints.ma.gz"), "rb") as packed, open(path, "wb") as plain:
                plain.write(packed.read())
            cls.scene = ptk.MaText.load(path)
        with gzip.open(os.path.join(FIXTURES, "ma_driven_joints.json.gz"), "rt", encoding="utf-8") as held:
            cls.truth = json.load(held)
        cls.values = ptk.MaEval(cls.scene)

    def those(self, rule):
        return {node.name for node in self.scene.nodes.values() if node.type == "joint" and rule(node)}

    def test_every_joint_stands_where_maya_stood_it(self):
        for frame, nodes in self.truth.items():
            self.values.go(float(frame))
            for name, said in nodes.items():
                with self.subTest(frame=frame, node=name):
                    world = self.values.world(self.scene.find(name)[0])[12:15]
                    self.assertLess(ptk.RigVerify.worst(abs(a - b) for a, b in zip(world, said)), self.NEAR)

    def test_a_translate_played_or_read_by_the_channel_slides(self):
        """A key and a wire play it; a constraint places it whole, unless one channel is read."""
        slides = self.those(self.values.slides)
        self.assertEqual(slides, {"flat_j1", "mixed_j1", "keyed_j1", "bound_j1", "legt_j1", "legt_j2", "legtb_j1", "legtb_j2", "readmid_j1", "readroot_j0", "readheld_j1"})

    def test_an_angle_set_or_read_by_itself_is_spelled(self):
        """A key alone does not ask for it: every angle of a turn may be keyed as one."""
        spells = self.those(self.values.spells)
        self.assertEqual(spells, {"mixrot_j1", "boundrot_j1", "boundexp_j1", "readmid_j1", "readroot_j0"})

    def test_a_joint_that_lands_with_no_rig_asks_only_for_its_curves(self):
        """Bug/Fixed 2026-12-22: a baked landing asked the rig it did not build which axes a
        joint moves along, so what it made said more on the way back than the file had."""
        roots = [node for node in self.scene.nodes.values() if node.type in ("joint", "transform") and not node.parents]
        nodes = ptk.MaNodes(self.values, roots, span=(1.0, 10.0))
        uids = {held.name: uid for uid, held in nodes.nodes.items() if held.is_joint}
        self.assertTrue(nodes.spells(uids["boundrot_j1"]) and nodes.slides(uids["readheld_j1"]) and nodes.led(uids["boundrot_j1"]))
        nodes.alone = True
        self.assertEqual([name for name, uid in uids.items() if nodes.spells(uid) or nodes.led(uid)], [])
        moved = {name for name, uid in uids.items() if any(not c.holds() for c in nodes.curves().get(uid, {}).get("translate", {}).values())}
        self.assertEqual({name for name, uid in uids.items() if nodes.slides(uid)}, moved)
        self.assertIn("keyed_j1", moved)

    def test_a_baked_chain_sets_aside_the_stretch_its_offset_matrices_take_back(self):
        """Bug/Fixed 2026-12-22: a joint below a stretched one, its own scale compensation off
        and an offset parent matrix doing that work (as a tube rig's follow tweaks do), was
        told by a turn and a scale that hold no skew: a baked tube came 8.7 cm off."""
        text = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
createNode joint -n "a";
createNode joint -n "b" -p "a";
	setAttr ".jo" -type "double3" 0 0 40 ;
	setAttr ".ssc" no;
createNode animCurveTU -n "long";
	setAttr -s 2 ".ktv[0:1]"  1 1 11 1.25;
createNode animCurveTU -n "thin";
	setAttr -s 2 ".ktv[0:1]"  1 1 11 0.8;
createNode composeMatrix -n "back";
connectAttr "long.o" "a.sx";
connectAttr "thin.o" "a.sy";
connectAttr "thin.o" "back.isx";
connectAttr "long.o" "back.isy";
connectAttr "back.omat" "b.opm";
"""
        values = ptk.MaEval(ptk.MaText.parse(text.encode()))
        roots = [values.scene.find("a")[0]]
        nodes = ptk.MaNodes(values, roots, span=(1.0, 11.0))
        uids = {held.name: uid for uid, held in nodes.nodes.items()}
        self.assertFalse(nodes.nodes[uids["b"]].keeps_size)  # under its rig it takes what Maya gives it
        nodes.alone = True
        self.assertTrue(nodes.nodes[uids["b"]].keeps_size)
        nodes.curves()
        nodes.play_solves(list(nodes.solved))
        self.assertIn("translate", nodes.curves()[uids["b"]])
        self.assertFalse(nodes.slides(uids["b"]))  # sampled, and standing still: no axes are asked of it
        told = nodes.curves()[uids["b"]]
        for frame in (1, 11):  # where the two sizes are each other's inverse
            values.go(float(frame))
            size = values.three(roots[0], "scale")
            move, turn, own = ([told[prop][axis].sample([frame])[0] if axis in told.get(prop, {}) else held[axis]
                                for axis in range(3)] for prop, held in ((p, nodes.setting(uids["b"], p)) for p in nodes.MOVES))
            local = MaMatrix.product(MaMatrix.scaling(own), MaMatrix.rotation([math.radians(v) for v in turn]), MaMatrix.rotation([0.0, 0.0, math.radians(40.0)]), MaMatrix.scaling([1.0 / v for v in size]))
            got = MaMatrix.mul(local, values.world(roots[0]))[:12]
            want = values.world(values.scene.find("b")[0])[:12]
            with self.subTest(frame=frame):
                self.assertLess(ptk.RigVerify.worst(abs(a - b) for a, b in zip(got, want)), 1e-6)

    def test_a_character_turns_its_joints_whole(self):
        """HumanIK writes each joint's three angles, one wire each: no angle is set by itself."""
        with gzip.open(os.path.join(FIXTURES, "humanik_fingers.ma.gz"), "rb") as packed:
            scene = ptk.MaText.parse(packed.read())
        values = ptk.MaEval(scene)
        solved = [node for node in scene.nodes.values() if any(scene.nodes[held[0]].type == "HIKState2SK" for held in node.sources.values() if held[0] in scene.nodes)]
        self.assertGreater(len(solved), 20)
        self.assertEqual([node.name for node in solved if values.spells(node) or values.slides(node)], [])


if __name__ == "__main__":
    unittest.main()

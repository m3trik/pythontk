# !/usr/bin/python
# coding=utf-8
"""``MaStack``: how a mesh's steps stand in an app that shapes one before it bends it, read off the
scenes of ``ma_deforms.json.gz``; and ``MaMush``, a delta mush worked out with no scene. What each
draws is held to Maya in ``test_ma_deforms.py``, what an app makes of them in its own library."""

import gzip
import json
import os
import unittest

import numpy as np

import pythontk as ptk

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class StackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(os.path.join(FIXTURES, "ma_deforms.json.gz"), "rt", encoding="utf-8") as held:
            cls.scenes = json.load(held)

    def stack(self, name, more=""):
        scene = ptk.MaText.parse((self.scenes[name]["ma"] + more).encode("utf-8"))
        values = ptk.MaEval(scene)
        shape = next(iter(ptk.MaMesh.under(values, scene.find("m")[0])))
        return values, ptk.MaStack(values, ptk.MaMesh.of(values, shape))

    def test_where_the_sum_of_the_shapes_is_given(self):
        """First, unless what bends the mesh comes before; a second place is no part of the sum."""
        placed = {
            "bs_plain": (None, []), "bs_front_skin": (None, []), "bs_after_skin": ("shp", []), "sh_between": ("shp", []),
            "sh_two_sides": (None, ["last"]), "sh_many": (None, ["last", "third"]),
        }  # fmt: skip
        for name, (late, apart) in placed.items():
            with self.subTest(name):
                _values, held = self.stack(name)
                self.assertEqual((held.late and held.late.name, [step.name for step in held.apart], held.why), (late, apart, []))

    def test_a_target_that_is_a_mesh_as_it_stands(self):
        """Counted in its own space or in the world, from the mesh at rest or as it is by then, by
        what the envelope leaves of it."""
        lives = {
            "bs_live": (False, True, 1.0), "bs_world": (True, True, 1.0), "bs_live_after": (False, False, 1.0),
            "lv_world_after": (True, False, 1.0), "lv_mixed": (False, True, 0.5), "bs_plain": None, "bs_local_live": None,
        }  # fmt: skip
        for name, said in lives.items():
            with self.subTest(name):
                values, held = self.stack(name)
                self.assertEqual([(values.scene.nodes[live.mesh.parents[0]].name, live.world, live.rests, live.share) for live in held.lives.values()], [("up", *said)] if said else [])

    def test_a_skin_that_takes_each_point_a_share_of_the_way(self):
        """One share for good, on a mesh that stands where it was bound: elsewhere the way there
        starts at another place, and one that plays is no share. Either is a step of its own."""
        for name, share, eased in (("sk_still", 0.6, None), ("sk_still_dq", 0.6, None), ("sk_still_moved", 1.0, "skinCluster1"), ("sk_linear_env", 1.0, "skinCluster1"), ("bs_front_skin", 1.0, None)):
            with self.subTest(name):
                _values, held = self.stack(name)
                self.assertAlmostEqual(held.share, share, 6)
                self.assertEqual((held.eased and held.eased.name, held.why), (eased, []))

    def test_what_bends_near_is_named(self):
        for name, why in {"bs_dq_front": "Dual Quaternion of joints that are sized", "sk_blended": "Weight Blended", "sk_dq_on": "Dual Quaternion of joints that are sized"}.items():
            with self.subTest(name):
                self.assertEqual(self.stack(name)[1].why, [why])

    def test_what_is_switched_off_bends_nothing_near(self):
        """Its shapes and its skin arrive switched off, as it stands or as it plays: exact, so it is not
        named (it was, until 2026-12-29); what an app has no like of is named where it works at times."""
        plays = 'createNode animCurveTU -n "on";\n\tsetAttr -s 2 ".ktv[0:1]"  1 0 9 1;\nconnectAttr "on.o" "{}.nds";\n'
        for name in ("sk_still", "bs_plain"):
            (step,) = [step for step in self.stack(name)[1].mesh.deforms if step.type in ("skinCluster", "blendShape")]
            for more in (plays.format(step.name), *(f'setAttr "{step.name}.nds" {state};\n' for state in range(6))):
                with self.subTest(step.type, said=more):
                    self.assertEqual(self.stack(name, more)[1].why, [])
        for more, why in ((plays.format("skinCluster1"), ["Weight Blended"]), ('setAttr "skinCluster1.nds" 1;\n', []), ('setAttr "skinCluster1.nds" 3;\n', ["Weight Blended"])):
            with self.subTest("sk_blended", said=more):
                self.assertEqual(self.stack("sk_blended", more)[1].why, why)


class MushTest(unittest.TestCase):
    """A grid of 5 by 5 points, its middle one raised."""

    def setUp(self):
        self.rest = np.array([(x, 0.0, z) for z in range(5) for x in range(5)], "f8")
        self.rest[12, 1] = 1.0
        self.faces = [(a, a + 5, a + 6, a + 1) for z in range(4) for a in range(5 * z, 5 * z + 4)]
        self.edges = sorted({tuple(sorted(pair)) for face in self.faces for pair in zip(face, face[1:] + face[:1])})

    def moved(self, points, **settings):
        return ptk.MaMush(settings).moved(points, self.rest, self.faces, self.edges)

    def test_a_mesh_carried_whole_keeps_its_detail(self):
        c, s = np.cos(0.7), np.sin(0.7)
        turned = self.rest @ np.array([(c, s, 0), (-s, c, 0), (0, 0, 1)]) + (3, 1, 2)
        self.assertLess(np.abs(self.moved(turned) - turned).max(), 1e-12)

    def test_no_detail_is_the_smooth_mesh(self):
        """One step of a half takes the middle point 0.45 of the way to its neighbors, and each of
        them 0.45 of a fourth of the way to it."""
        flat = self.moved(self.rest, smoothingIterations=1, displacement=0.0)
        self.assertEqual([round(float(flat[at, 1]), 9) for at in (12, 11, 7, 6, 10)], [0.55, 0.1125, 0.1125, 0.0, 0.0])

    def test_a_border_stays_where_it_is_pinned(self):
        pulled = self.rest.copy()
        pulled[2] += (0.0, 0.0, -2.0)
        self.assertLess(np.abs(self.moved(pulled)[2] - pulled[2]).max(), 1e-12)
        self.assertGreater(np.abs(self.moved(pulled, pinBorderVertices=False)[2] - pulled[2]).max(), 0.1)

    def test_it_is_said_by_what_is_not_mayas_own(self):
        scene = ptk.MaText.parse(b'requires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n')
        node = ptk.MaMush.make(scene, "dm", {"smoothingIterations": 3, "smoothingStep": 0.5})
        values = ptk.MaEval(scene)
        self.assertEqual(ptk.MaMush.of(values, node).settings["smoothingIterations"], 3)
        self.assertNotIn("smoothingStep", node.values)
        self.assertTrue(ptk.MaMush.of(values, node).even)


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""What points up, worked out from the file alone (``MaEval.upward``): every up control of an
aim, a motion path and a spline handle, with a path's twists and bank, held against where
Maya itself stood each node, in a scene of either up axis (``fixtures/ma_upward_*``)."""

import gzip
import json
import os
import tempfile
import unittest

import pythontk as ptk

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class TestUpward(unittest.TestCase):
    #: How far a point (the scene's unit) or a matrix's turn may stand from Maya's.
    NEAR = 2e-3

    @classmethod
    def setUpClass(cls):
        cls._folder = tempfile.TemporaryDirectory()
        cls.scenes = {}
        for up in "yz":
            path = os.path.join(cls._folder.name, f"ma_upward_{up}.ma")
            with gzip.open(os.path.join(FIXTURES, f"ma_upward_{up}.ma.gz"), "rb") as packed, open(path, "wb") as plain:
                plain.write(packed.read())
            with gzip.open(os.path.join(FIXTURES, f"ma_upward_{up}.json.gz"), "rt", encoding="utf-8") as held:
                cls.scenes[up] = path, json.load(held)

    @classmethod
    def tearDownClass(cls):
        cls._folder.cleanup()

    def off(self, up, leads):
        """``{node: how far it stands from Maya's}`` of the nodes whose names start with one
        of *leads*, at every frame measured."""
        path, truth = self.scenes[up]
        scene = ptk.MaText.load(path)
        values, out = ptk.MaEval(scene), {}
        for frame, nodes in truth.items():
            values.go(float(frame))
            for name, said in nodes.items():
                if name.startswith(leads):
                    world = values.world(scene.find(name)[0])
                    out[name] = max(out.get(name, 0.0), ptk.RigVerify.worst(abs(a - b) for a, b in zip(world, said)))
        return out

    def hold(self, leads, but=()):
        for up in self.scenes:
            off = self.off(up, leads)
            self.assertTrue(off)
            for name, far in off.items():
                if not name.startswith(tuple(but) or ("\0",)):
                    with self.subTest(up=up, node=name):
                        self.assertLess(far, self.NEAR)

    def test_an_aim_stands_as_its_up_control_says(self):
        self.hold(("aim_",))

    def test_a_path_turns_twists_and_banks_what_rides_it(self):
        self.hold(("ride_",))

    def test_a_spline_chain_rolls_by_its_twist_controls(self):
        self.hold(("up", "total", "ends", "neg", "ramp"), but=("up7",))

    def test_an_up_object_that_is_gone_left_a_place_or_a_way(self):
        """Bug: 2026-12-23: Maya plays on by the matrix a deleted up object left, and the reading
        said no up. Toward the object that is a still place, along its turn a still direction."""
        with gzip.open(os.path.join(FIXTURES, "ma_lost_up.ma.gz"), "rb") as packed:
            sent = packed.read().decode("utf-8")
        for mode, want in ((1, {"kind": "point", "at": [3.0, 20.0, 8.0]}), (2, {"kind": "axis", "vector": [0.0, 0.64278761, 0.766044443]})):
            path = os.path.join(self._folder.name, f"lost_{mode}.ma")
            with open(path, "w", encoding="utf-8", newline="\n") as held:
                held.write(sent.replace('setAttr ".wut" 1;', f'setAttr ".wut" {mode};'))
            graph = ptk.MaReading(path).graph()
            self.assertEqual({record["op"]: record["params"]["up_ref"] for record in graph["records"]}, {"aim": want, "path": want})

    def test_a_twist_only_maya_works_out_is_named(self):
        path, _truth = self.scenes["y"]
        scene = ptk.MaText.load(path)
        unread = ptk.MaUnread(scene, ptk.MaEval(scene))
        self.assertEqual({"up7_ik": "the Relative up"}, unread.rolled())
        self.assertTrue(any("1 chain (up7_ik) rolls otherwise" in said for said in unread.sentences()))


if __name__ == "__main__":
    unittest.main()

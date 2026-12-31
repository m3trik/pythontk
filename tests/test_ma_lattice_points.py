# !/usr/bin/python
# coding=utf-8
"""``MaLattice``: a lattice whose own points something moves, read as a mesh's are.

The fixture's truth (``ma_lattice_points.json.gz``) is where Maya put each point of each ball
on five frames: its lattice's points are held by a cluster (all or some of them), a skin, a
blend shape, another lattice, a delta mush, keys of their own, or several of these."""

import gzip
import json
import os
import tempfile
import unittest

import numpy as np

import pythontk as ptk

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_lattice_points")
CASES = "held weighed shaped round mixed grouped skinned nested apart keyed keyed3 keyedcl byhand smooth driven".split()


class MaLatticePointsTest(unittest.TestCase):
    def setUp(self):
        with gzip.open(f"{HERE}.ma.gz", "rb") as handle:
            self.scene = ptk.MaText.parse(handle.read())
        self.values = ptk.MaEval(self.scene)

    def node(self, name):
        return self.scene.find(name)[0]

    def held(self, name):
        return ptk.MaLattice.of(self.values, self.node(f"{name}_ffd"))

    def said(self):
        return " ".join(ptk.MaUnread(self.scene, ptk.MaEval(self.scene)).sentences())

    def test_each_ball_stands_where_maya_puts_it(self):
        with gzip.open(f"{HERE}.json.gz", "rt") as handle:
            truth = json.load(handle)
        truth.pop("moved", None)
        for frame, row in truth.items():
            self.values.go(float(frame))
            for name in CASES:
                with self.subTest(name=name, frame=frame):
                    ball = self.node(f"{name}_ball")
                    points = ptk.MaDeforms.points(self.values, self.node(f"{name}_ballShape"))
                    placed = np.reshape(self.values.world(ball), (4, 4))
                    want = np.reshape(row[f"{name}_ball.points"], (-1, 3))
                    self.assertLess(np.abs(points @ placed[:3, :3] + placed[3, :3] - want).max(), 1e-5)

    def test_what_moves_them(self):
        """In Maya's order, from the points as they come to the first of it."""
        kinds = {name: [node.type for node in self.held(name).deforms] for name in CASES}
        self.assertEqual(kinds["mixed"], ["blendShape", "cluster"])
        self.assertEqual((kinds["skinned"], kinds["nested"], kinds["keyed"]), (["skinCluster"], ["ffd"], []))
        rows = [(at, axis, node.name) for at, axis, node, _plug in self.held("keyed").played]
        self.assertEqual(rows, [(at, 1, "keyed_ffdLatticeShape") for at in (4, 5, 10, 11)])
        self.assertEqual({node.name for _at, _axis, node, _plug in self.held("keyedcl").played}, {"keyedcl_ffdLatticeShapeOrig"})

    def test_one_that_moves_is_judged_as_one_that_may_stand_any_way(self):
        """An even lattice every blend carries alike, and whose faces stand, does neither once
        something moves its points."""
        held = self.held("held")
        held.points, held.divisions, held.local = ptk.MaLattice.even((3, 3, 3)), (3, 3, 3), False
        self.assertEqual((held.piecewise_linear, held.faces_stand), (False, False))
        held.deforms = []
        self.assertEqual((held.piecewise_linear, held.faces_stand), (True, True))

    def waits(self, name):
        shape = self.node(f"{name}_ffdLatticeShape")
        over = ptk.MaDeforms(self.values, shape, ptk.MaLattice.worn(self.values, shape))
        return [(step.name, why) for step, why in ptk.MaUnread(self.scene, self.values).waits(over)]

    def test_what_moves_the_points_of_one_arrives_as_what_moves_a_meshs(self):
        """Bug, fixed 2026-12-29: a cluster of some of them, of a share of each, or of an envelope that plays was
        refused as on a curve, whose points hold no weight in the other app; those of a lattice do, as a mesh."""
        for name in CASES:
            with self.subTest(name):
                self.assertEqual(self.waits(name), [])

    def test_what_does_not_is_known_by_its_reason(self):
        for name, plug, why in (("grouped", "shearXY", "shear on its handle"), ("smooth", "rotateAxisX", "rotateAxis on its handle")):
            self.scene.put(self.node(f"{name}_clHandle"), plug, 0.4)
            self.values = ptk.MaEval(self.scene)
            with self.subTest(name):
                self.assertEqual(self.waits(name), [(f"{name}_cl", why)])

    def test_every_case_is_read_whole(self):
        self.assertNotIn("lattice", self.said())

    def test_a_weight_a_control_drives_is_one_of_the_lattice(self):
        """Bug, fixed 2026-12-26: it was a key a frame."""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "points.ma")
            with gzip.open(f"{HERE}.ma.gz", "rb") as handle, open(path, "wb") as out:
                out.write(handle.read())
            records = ptk.MaReading(path).graph()["records"]
        driven = [(record["op"], record["target"]) for record in records if "driven_tgt" in json.dumps(record)]
        self.assertEqual(driven, [("linear", "/driven_ffdLattice.stated.blendShapeWeights:driven_tgt")])

    def play(self, name, plug):
        """Wires a curve of the file's to *plug* of *name*."""
        curve = self.node("held_clHandle_translateY")
        self.scene.connect((curve.id, "output"), (self.node(name).id, plug))

    def test_what_is_not_read_is_said_as_its_author_knows_it(self):
        """Keys over what deforms the points, and under a blend shape: neither is guessed at."""
        for name, shape, why in (
            ("held", "held_ffdLatticeShape", "keys on its own points, over what moves those"),
            ("shaped", "shaped_ffdLatticeShapeOrig", "keys on its own points, under a blend shape"),
        ):
            with self.subTest(name):
                self.play(shape, "controlPoints[4].yValue")
                self.assertIsNone(self.held(name))
                said = self.said()
                self.assertIn(f"({name}_ball)", said)
                self.assertIn(f"without the bend of a lattice only Maya works out ({why})", said)
                self.assertNotIn("modeling steps", said)
                self.setUp()

    def test_a_deformer_that_bends_nothing_is_none(self):
        """Maya copies one with a lattice: the lattice is one by itself then, moved as before."""
        self.scene.disconnect((self.node("held_ffd").id, "input[0].inputGeometry"))
        self.assertTrue(self.held("held").idle(self.values))
        self.assertFalse(self.held("weighed").idle(self.values))
        self.assertIn("1 node (held_ffd) stays behind (a lattice's deformer with nothing to bend)", self.said())


if __name__ == "__main__":
    unittest.main()

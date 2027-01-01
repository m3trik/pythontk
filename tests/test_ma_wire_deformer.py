# !/usr/bin/python
# coding=utf-8
"""A ``wire`` moves the points of a shape as Maya's does (:class:`MaWireDeformer`): held to points Maya 2025 moved, a
wire or several at a time by each of the node's settings, and to a scene of an eyelid's curve, bent by a coarser
one, with what stands on it.

Run: python -m pytest tests/test_ma_wire_deformer.py
"""

import gzip
import json
import os
import unittest

import numpy as np

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape
from pythontk.file_utils.ma_file.ma_text import MaText
from pythontk.file_utils.ma_file.ma_wire_deformer import MaWireDeformer, Wire

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def read(name):
    with gzip.open(os.path.join(FIXTURES, name), "rb") as held:
        return held.read()


class TestMeasured(unittest.TestCase):
    def curve(self, held):
        return MaCurveShape.even(held["degree"], [tuple(point) for point in held["cvs"]], closed=held["form"] == 2)

    def test_each_setting_moves_a_point_as_maya_does(self):
        for name, held in json.loads(read("ma_wire_measured.json.gz")).items():
            with self.subTest(name):
                points, said = np.array(held["was"]), held["attrs"]
                if "matrix" in held:  # it is told in the world
                    frame = np.reshape(held["matrix"], (4, 4))
                    points = points @ frame[:3, :3] + frame[3, :3]
                wires = [Wire(self.curve(bent), self.curve(base), *how) for bent, base, *how in zip(held["wires"], held["bases"], held["drop"], held["scale"])]
                made = MaWireDeformer(wires, said["rotation"], said["crossingEffect"], said["localInfluence"], said["tension"], said["envelope"])
                self.assertLess(np.abs(made.moved(points, painted=np.array(held.get("painted", 1.0))) - held["now"]).max(), 5e-6)

    def test_a_polyline_is_met_where_maya_looks_for_it(self):
        """Bug, fixed 2026-12-30: a point by a corner of a wire of the 1st degree, or by its end, went by the nearest place
        there is, up to 2.6 cm from where Maya's went (curves of 1 to 23 pieces, one closed, knots even and uneven)."""
        for at, held in enumerate(json.loads(read("ma_wire_lines_measured.json.gz"))):
            with self.subTest(at, pieces=len(held["knots"]) - 1):
                wire, base = (MaCurveShape(1, 0, held["knots"], [tuple(point) for point in held[name]]) for name in ("wire", "base"))
                self.assertLess(np.abs(MaWireDeformer([Wire(wire, base, 4.0)]).moved(held["was"]) - held["now"]).max(), 2e-6)

    def test_a_polyline_whose_ends_meet_is_met_round_its_seam(self):
        """Bug, fixed 2026-12-30: on a closed wire of the 1st degree a point near its seam was held by the end of the curve, up
        to 2.4 cm off on a ring of six, and one beside a short piece by the next, up to 47 cm (closed curves of 2 to 10 pieces,
        open ones whose ends meet or nearly do, points of theirs twice at one place). A point as near to two of the
        places Maya looks at is none of these: by the last digits of the two it takes either."""
        for name, held in json.loads(read("ma_wire_rings_measured.json.gz")).items():
            with self.subTest(name):
                wire, base = (MaCurveShape(1, held["form"], held["knots"], [tuple(point) for point in held[which]]) for which in ("wire", "base"))
                self.assertLess(np.abs(MaWireDeformer([Wire(wire, base, 1e5)]).moved(held["was"]) - held["now"]).max(), 2e-6)

    def test_what_reaches_nothing_leaves_a_point_as_it_is(self):
        line = MaCurveShape.even(1, [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0)])
        away = line.through((1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 9, 0, 1))
        self.assertEqual(MaWireDeformer([Wire(away, line, 2.0)]).moved([(1.0, 2.0, 0.0), (9.0, 0.0, 0.0)]).tolist(), [[1.0, 2.0, 0.0], [9.0, 0.0, 0.0]])
        self.assertEqual(MaWireDeformer([]).moved([(1.0, 2.0, 0.0)]).tolist(), [[1.0, 2.0, 0.0]])


class TestManyAtOnce(unittest.TestCase):
    """A curve asked of many parameters or points at once says what it does of one."""

    def test_as_one_by_one(self):
        bent = [(0, 0, 0), (1, 2, 0), (3, 2, 1), (4, 0, 0), (6, -1, 2), (7, 0, 0)]
        curves = [MaCurveShape.even(3, bent), MaCurveShape.even(1, bent), MaCurveShape.even(3, bent, closed=True), MaCurveShape.even(2, bent, weights=[1, 2, 1, 0.5, 1, 1])]
        near = [(0.5, 1.0, 0.2), (3.0, -1.0, 0.0), (9.0, 0.0, 1.0), (-2.0, 0.0, 0.0)]
        for curve in curves:
            with self.subTest(degree=curve.degree, form=curve.form):
                low, high = curve.domain
                us = [low + (high - low) * share for share in (0.0, 0.13, 0.5, 0.77, 1.0)]
                places, slopes = curve.rows(us)
                self.assertLess(np.abs(places - [curve.at(u) for u in us]).max(), 1e-9)
                self.assertLess(np.abs(slopes - [curve.at(u, slope=True) for u in us]).max(), 1e-9)
                self.assertLess(np.abs(curve.nearest_all(near) - [curve.nearest(point) for point in near]).max(), 1e-6)


class TestScene(unittest.TestCase):
    def setUp(self):
        self.scene, self.truth = MaText.parse(read("ma_wired_curves.ma.gz")), json.loads(read("ma_wired_curves.json.gz"))
        self.truth.pop("moved", None)

    def test_what_stands_on_a_wired_curve_plays_as_maya_has_it(self):
        values, off = MaEval(self.scene), {}
        for frame, rows in self.truth.items():
            values.go(float(frame))
            for name, want in rows.items():
                far = max(abs(a - b) for a, b in zip(values.world(self.scene.find(name)[0]), want))
                if far > 1e-3:
                    off[name] = max(far, off.get(name, 0.0))
        self.assertEqual(off, {})

    def test_what_only_maya_works_out_is_not_guessed(self):
        for plug, value in (("tension", -1.0), ("wireLocatorEnvelope[0]", 0.5)):
            with self.subTest(plug):
                self.setUp()
                step = next(node for node in self.scene.nodes.values() if node.type == "wire")
                self.assertIsNotNone(MaWireDeformer.of(MaEval(self.scene), step))
                self.scene.put(step, plug, value)
                self.assertIsNone(MaWireDeformer.of(MaEval(self.scene), step))

    def test_geometry_found_frozen_is_known_while_it_stands_still(self):
        step, still = next(node for node in self.scene.nodes.values() if node.type == "wire"), self.scene.find("lid_coarse_ctl1")[0]
        self.scene.put(step, "freezeGeometry", True)
        self.assertIsNotNone(MaWireDeformer.of(MaEval(self.scene), step))
        base = MaEval(self.scene).source(step, "baseWire[0]")[0]
        self.scene.wire(still, "translate", self.scene.nodes[base.parents[0]], "translate")
        self.assertIsNone(MaWireDeformer.of(MaEval(self.scene), step))


if __name__ == "__main__":
    unittest.main()

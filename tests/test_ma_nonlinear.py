# !/usr/bin/python
# coding=utf-8
"""``MaNonLinear``: what each deformer of a handle does to a point, held to Maya's own
results; ``AxisDeform``: a deform along an object's axis as one of them, and read back."""

import json
import math
import os
import unittest

import numpy as np

import pythontk as ptk

HERE = os.path.dirname(os.path.abspath(__file__))


def measured(name):
    with open(os.path.join(HERE, "fixtures", "ma_nonlinear.json"), encoding="utf-8") as held:
        return json.load(held)[name]


class MaNonLinearTest(unittest.TestCase):
    def test_each_moves_a_point_as_maya_does(self):
        for kind, cases in measured("maya").items():
            for settings, points, stood in cases:
                held = {name: math.radians(v) if name in ptk.MaNonLinear.ANGLES else v for name, v in settings.items()}
                off = np.abs(ptk.MaNonLinear.deform(kind, points, held) - np.array(stood)).max()
                with self.subTest(kind=kind, **settings):
                    self.assertLess(off, 2e-5)

    def test_none_moves_nothing_set_to_nothing(self):
        points = np.random.default_rng(1).uniform(-1, 1, (20, 3))
        for kind in ptk.MaNonLinear.KINDS:
            with self.subTest(kind=kind):
                np.testing.assert_allclose(ptk.MaNonLinear.deform(kind, points, {}), points, atol=1e-12)

    def test_made_and_read_back(self):
        """One made says its settings, and is read as it was; a bound past Maya's own limit
        is stated with none."""
        ma = ptk.MaText()
        handle = ma.make("transform", "bend1Handle")
        node = ptk.MaNonLinear.make(ma, "bend1", "bend", handle, {"curvature": [0.5, 0.7], "lowBound": 0.2, "highBound": 3.0})
        values = ptk.MaEval(ma)
        held = ptk.MaNonLinear.of(values, node)
        self.assertEqual((held.kind, held.handle.name, held.shape.type), ("bend", "bend1Handle", "deformBend"))
        for name, value in {"curvature": 0.5, "lowBound": 0.2, "highBound": 3.0}.items():
            self.assertAlmostEqual(held.settings(values)[name], value)
        self.assertNotIn("max", (node.added["lowBound"] + [{}])[6] if len(node.added["lowBound"]) > 6 else {})

    def test_a_handle_that_places_two_shows_by_the_first(self):
        """One plug of the handle holds one wire: a second there is an error as Maya opens the file."""
        ma = ptk.MaText()
        handle = ma.make("transform", "bend1Handle")
        made = [ptk.MaNonLinear.make(ma, name, "bend", handle, {}) for name in ("bend1", "bend2")]
        into = [wire.source[-1] for wire in ma.wires_of(handle) if wire.target[-1] == handle.id and ma.canon(handle, wire.into) == "specifiedManipLocation"]
        self.assertEqual(into, [made[0].id])
        self.assertEqual([ptk.MaNonLinear.of(ptk.MaEval(ma), node).handle.id for node in made], [handle.id] * 2)

    def test_each_setting_reaches_the_handles_shape(self):
        """The shape works out what the deformer bends by (its ``deformerData``): Maya bends
        nothing by a setting its shape is not told (measured in Maya 2025)."""
        for kind, settings in ptk.MaNonLinear.KINDS.items():
            ma = ptk.MaText.new()
            handle = ma.make("transform", "bent1Handle")
            node = ptk.MaNonLinear.make(ma, "bent1", kind, handle, {})
            shape = ma.find("bent1HandleShape")[0]
            with self.subTest(kind=kind):
                told = {ma.canon(shape, wire.into) for wire in ma.wires_of(shape) if wire.source[-1] == node.id}
                self.assertEqual(told, set(settings))


class AxisDeformTest(unittest.TestCase):
    def place(self, held):
        return ptk.MaMatrix.rotation([math.radians(a) for a in held.turned])

    def test_moves_a_point_as_measured(self):
        """The ``nonLinear`` each is told as, under a handle turned as it says, moves every
        point as the method does."""
        for method, axis, limits, factor, points, stood in measured("axis"):
            points = np.array(points)
            held = ptk.AxisDeform(method, axis, factor, tuple(limits))
            turn = np.array(self.place(held)).reshape(4, 4)[:3, :3]  # a row an axis of the handle
            reach = points[:, held.along]
            settings = held.told(reach.min(), reach.max())
            out = ptk.MaNonLinear.deform(held.kind, points @ turn.T, settings) @ turn
            with self.subTest(method=method, axis=axis, limits=limits, factor=factor):
                self.assertLess(np.abs(out - np.array(stood)).max(), 1e-5)

    def test_read_back(self):
        for (kind, axis), _turned in ptk.AxisDeform.TURNS.items():
            method = next(m for m, k in ptk.AxisDeform.KINDS.items() if k == kind)
            held = ptk.AxisDeform(method, axis, np.array([0.8, -1.3, 0.0]), (0.2, 0.7))
            self.assertEqual(ptk.AxisDeform.axis_of(kind, self.place(held)), (method, axis))
            settings = {**({"curve": 0.0} if kind == "flare" else {}), **held.told(-1.0, 3.0)}
            back = ptk.AxisDeform.read(method, axis, settings, -1.0, 3.0)
            with self.subTest(kind=kind, axis=axis):
                np.testing.assert_allclose(back.factor, held.factor, atol=1e-12)
                np.testing.assert_allclose(back.limits, held.limits, atol=1e-7)
                name, by, more = ptk.AxisDeform.played(kind, float(settings["lowBound"]), float(settings["highBound"]))
                np.testing.assert_allclose(settings[name] * by + more, held.factor, atol=1e-12)

    def test_what_is_none_is_not_read_as_one(self):
        """A twist of some angle at the object's own point, bounds past the mesh, a handle
        moved from it: each stays the deformer it is."""
        twist = {"startAngle": 0.0, "endAngle": 1.0, "lowBound": -1.0, "highBound": 1.0}
        self.assertIsNone(ptk.AxisDeform.read("TWIST", "Y", twist, -1.0, 1.0))
        self.assertIsNotNone(ptk.AxisDeform.read("TWIST", "Y", {**twist, "startAngle": -1.0}, -1.0, 1.0))
        self.assertIsNone(ptk.AxisDeform.read("TWIST", "Y", {**twist, "startAngle": -1.0}, -0.5, 1.0))
        self.assertIsNone(ptk.AxisDeform.axis_of("twist", ptk.MaMatrix.translation((0.0, 0.1, 0.0))))
        self.assertEqual(ptk.AxisDeform.axis_of("twist", ptk.MaMatrix.translation((0.0, 0.1, 0.0)), (0.0, 0.1, 0.0)), ("TWIST", "Y"))


if __name__ == "__main__":
    unittest.main()

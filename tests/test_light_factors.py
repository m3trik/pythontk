# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.core_utils.engines.lighting.light_factors: the factor
table that converts each host's light to the light statement and back.

The hosts are named by the table's own data (``LightFactors.host_of``), never
here: this package sits below them.
"""

import doctest
import json
import math
import unittest
from unittest import mock

from pythontk.core_utils.engines.lighting.light_factors import (
    LightConversion,
    LightFactors,
    _LightFactorsInternal,
)
from pythontk.core_utils.engines.lighting.light_statement import LightStatement

#: The factors the card measured (2026-12-04), chained from the sending host
#: through the statement to the receiving one, in their exact forms: the
#: receiving host's value per unit of the sending host's for equal light.
EXACT = {
    "point": 4 * math.pi * 1e-4,
    "spot": 4 * math.pi * 1e-4,
    "area, normalized": math.pi * 1e-4,
    "area": math.pi,
    "distant": 1.0,
}


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


class TestItsHome(unittest.TestCase):
    """The table lives beside its data (``light_factors.json``), apart from the
    statement it converts to. Added: 2026-12-05"""

    def test_the_table_is_its_own_module(self):
        self.assertEqual(LightFactors.__module__, "pythontk.core_utils.engines.lighting.light_factors")
        self.assertIs(LightFactors.Conversion, LightConversion)
        self.assertTrue(_LightFactorsInternal._FILE.name == "light_factors.json")
        self.assertTrue(_LightFactorsInternal._FILE.is_file())

    def test_its_example_runs(self):
        """The class docstring's example is run, not skipped: it said no
        normalize for a light with a factor per normalize, and raised."""
        tests = doctest.DocTestFinder().find(LightFactors, "LightFactors", globs={"LightFactors": LightFactors})
        runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
        for test in tests:
            runner.run(test)
        result = runner.summarize(verbose=False)
        self.assertGreater(result.attempted, 0)
        self.assertEqual(result.failed, 0)


class TestTheFactorTable(unittest.TestCase):
    """The whole conversion from each host's light to the statement and back."""

    def setUp(self):
        self.sender = LightFactors.host_of("pointLight")
        self.receiver = LightFactors.host_of("POINT")

    def test_it_is_versioned_and_names_its_hosts(self):
        self.assertEqual(LightFactors.VERSION, 1)
        self.assertEqual(len(LightFactors.hosts()), 2)
        self.assertNotEqual(self.sender, self.receiver)
        self.assertIsNone(LightFactors.host_of("point"))  # the neutral spelling is no host's

    def test_a_chain_through_the_statement_gives_the_measured_factor(self):
        cases = LightFactors.measured()
        self.assertEqual(sorted(c["case"] for c in cases), sorted(EXACT))
        for case in cases:
            (a, a_type), (b, b_type) = case["from"], case["to"]
            with self.subTest(case=case["case"]):
                stated = LightFactors.to_statement(a, a_type, 1.0, normalize=case["normalize"])
                built = LightFactors.from_statement(
                    b, b_type, stated.intensity, normalize=stated.normalize
                )
                self.assertLess(_rel(built.intensity, EXACT[case["case"]]), 1e-9)
                self.assertEqual((stated.pending, built.pending), ((), ()))
                # The card's own number, within the 0.01 percent it was read to.
                self.assertLess(_rel(case["measured"], EXACT[case["case"]]), 1e-4)

    def test_the_sending_hosts_factors_are_the_subjects(self):
        a = self.sender
        for light_type, normalize, factor in (
            ("pointLight", True, 4e-4),
            ("spotLight", True, 4e-4),
            # Off, the sphere's radiance: measured on a 5 cm radius.
            ("pointLight", False, 1.0),
            ("spotLight", False, 1.0),
            ("areaLight", True, 1e-4),
            ("aiAreaLight", True, 1e-4),
            ("areaLight", False, 1.0),
            ("directionalLight", False, 1.0),
            ("directionalLight", True, 1.0),
        ):
            with self.subTest(light=light_type, normalize=normalize):
                got = LightFactors.to_statement(a, light_type, 1.0, normalize=normalize)
                self.assertLess(_rel(got.intensity, factor), 1e-12)

    def test_the_receiving_hosts_factors_hold_its_scene_scale(self):
        b = self.receiver
        stated = LightFactors.to_statement(b, "POINT", 1.0, normalize=True)
        self.assertLess(_rel(stated.intensity, 1 / math.pi), 1e-12)
        self.assertEqual(stated.type, "SphereLight")
        scaled = LightFactors.to_statement(
            b, "POINT", 1.0, normalize=True, meters_per_unit=0.01
        )
        self.assertLess(_rel(scaled.intensity, 1e-4 / math.pi), 1e-12)
        self.assertEqual(scaled.pending, ())  # measured at scale_length 0.01
        for light_type in ("AREA", "POINT", "SPOT"):  # a radiance: no length in it
            with self.subTest(light=light_type):
                flat = LightFactors.to_statement(
                    b, light_type, 1.0, normalize=False, meters_per_unit=0.01, radius=0.05
                )
                self.assertLess(_rel(flat.intensity, 1 / math.pi), 1e-12)
                self.assertEqual(flat.pending, ())

    def test_each_entry_goes_there_and_back(self):
        for host in LightFactors.hosts():
            for light_type, entry in LightFactors.lights(host).items():
                for factor in entry["factors"]:
                    if "scale" not in factor:
                        continue
                    with self.subTest(host=host, light=light_type, normalize=factor["normalize"]):
                        there = LightFactors.to_statement(
                            host, light_type, 3.0, normalize=factor["normalize"], radius=0.05
                        )
                        back = LightFactors.from_statement(
                            host, light_type, there.intensity, normalize=there.normalize, radius=0.05
                        )
                        self.assertLess(_rel(back.intensity, 3.0), 1e-12)
                        self.assertEqual(back.normalize, factor["normalize"])

    def test_a_pending_entry_is_refused_by_name(self):
        table = json.loads(json.dumps(LightFactors._table()))
        table["hosts"][self.receiver]["lights"]["POINT"]["factors"][1] = {
            "normalize": False,
            "pending": "point normalize off",
        }
        with mock.patch.object(_LightFactorsInternal, "_data", table):
            with self.assertRaises(ValueError) as caught:
                LightFactors.to_statement(self.receiver, "POINT", 10.0, normalize=False)
        self.assertIn("point normalize off", str(caught.exception))
        self.assertIn("pending", str(caught.exception))

    def test_a_point_not_normalized_is_refused_at_radius_0(self):
        """The receiving host's renderer draws it as a normalized point at four
        times its energy; UsdLux, and the reference renderer, give it no light
        (measured 2026-12-05)."""
        for radius in (None, 0.0):
            for convert in (LightFactors.to_statement, LightFactors.from_statement):
                with self.subTest(radius=radius, convert=convert.__name__):
                    with self.assertRaises(ValueError) as caught:
                        convert(self.receiver, "SPOT", 1.0, normalize=False, radius=radius)
                    self.assertIn("point normalize off", str(caught.exception))
        stated = LightFactors.to_statement(self.receiver, "POINT", math.pi, normalize=False, radius=0.05)
        self.assertLess(_rel(stated.intensity, 1.0), 1e-12)

    def test_a_light_the_table_has_no_entry_for_is_refused_by_name(self):
        with self.assertRaises(ValueError) as caught:
            LightFactors.from_statement(self.sender, "ambientLight", 1.0, normalize=False)
        self.assertIn("ambientLight", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            LightFactors.to_statement(self.sender, "aiPhotometricLight", 1.0)
        self.assertIn("photometric", str(caught.exception))

    def test_a_kelvin_light_keeps_its_level(self):
        level = LightFactors.kelvin_factor(self.sender, 4500)
        self.assertAlmostEqual(level, 0.7688, delta=1e-3)  # 1 / max(rgb(4500 K))
        self.assertEqual(LightFactors.kelvin_factor(self.receiver, 4500), 1.0)
        stated = LightFactors.to_statement(
            self.sender, "pointLight", 1.0, normalize=True, kelvin=4500
        )
        self.assertLess(_rel(stated.intensity, 4e-4 * level), 1e-12)
        # Measured at 2700, 4500 and 9000 K, in Rec.709 and ACEScg scenes.
        self.assertEqual(stated.pending, ())
        self.assertEqual(
            LightFactors.to_statement(self.receiver, "POINT", 1.0, normalize=True, kelvin=4500).pending,
            (),
        )
        built = LightFactors.from_statement(
            self.sender, "pointLight", stated.intensity, normalize=True, kelvin=4500
        )
        self.assertLess(_rel(built.intensity, 1.0), 1e-12)

    def test_a_kelvin_lights_color_turns_usds_blackbody_into_what_the_space_renders(self):
        import numpy as np

        from pythontk.img_utils._img_utils import ImgUtils

        self.assertEqual(LightFactors.kelvin_color(4500, None), [1.0, 1.0, 1.0])
        self.assertEqual(LightFactors.kelvin_color(4500, "scene-linear Rec.709-sRGB"), [1.0, 1.0, 1.0])
        bb = ImgUtils.blackbody_rgb(4500)
        rendered = ImgUtils.convert_scene_linear(np.asarray(bb, np.float64), "ACEScg")
        color = LightFactors.kelvin_color(4500, "ACEScg")
        for c, b, r in zip(color, bb, rendered):
            self.assertLess(abs(c * b - r), 1e-12)
        # At or below about 1500 K the blackbody carries no blue: that channel
        # multiplies zero, so it is stated as 1.0, never divided by.
        self.assertEqual(ImgUtils.blackbody_rgb(1000)[2], 0.0)
        self.assertEqual(LightFactors.kelvin_color(1000, "ACEScg")[2], 1.0)
        with self.assertRaises(KeyError):
            LightFactors.kelvin_color(4500, "no such space")

    def test_a_cylinder_is_stated_by_no_host_light_yet(self):
        """UsdLux's CylinderLight joins the table when a consumer builds it and
        the proof measures it; until then no host light states one, and a
        conversion asked for one is refused by name. Added: 2026-12-05"""
        for host in LightFactors.hosts():
            for light_type, entry in LightFactors.lights(host).items():
                with self.subTest(host=host, light=light_type):
                    self.assertNotIn("CylinderLight", entry["states"])
        with self.assertRaises(ValueError) as caught:
            LightFactors.to_statement(
                self.sender, "aiAreaLight", 1.0, normalize=True, statement_type="CylinderLight"
            )
        self.assertIn("CylinderLight", str(caught.exception))
        self.assertIn("aiAreaLight", str(caught.exception))

    def test_every_pending_name_has_its_note(self):
        for name in ("cone edge", "point normalize off"):
            self.assertTrue(LightFactors.pending_note(name))

    def test_each_card_is_a_statement_with_its_light(self):
        cards = LightFactors.cards()
        self.assertGreaterEqual(len(cards), 10)
        for card in cards:
            with self.subTest(case=card["case"]):
                self.assertTrue(LightStatement.validate(card["light"]).ok, card["light"])
                self.assertGreater(card["E"], 0.0)
                self.assertEqual(len(card["xy"]), 2)



if __name__ == "__main__":
    unittest.main()

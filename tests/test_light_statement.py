# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.core_utils.engines.lighting.light_statement: one light,
stated in UsdLux's terms, and the factor table that converts each host's light
to it and back.

The hosts are named by the table's own data (``LightFactors.host_of``), never
here: this package sits below them.
"""

import json
import math
import subprocess
import sys
import unittest
from unittest import mock

from pythontk.core_utils.engines.lighting.light_statement import (
    LightFactors,
    LightStatement,
    _LightFactorsInternal,
)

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


class TestTheStatement(unittest.TestCase):
    """Its keys are UsdLux's input names, so a statement reads as UsdLux."""

    STATEMENT = {
        "type": "SphereLight",
        "intensity": 2.5,
        "exposure": 1.0,
        "color": [1.2, 0.9, -0.01],  # unclamped: a wide-gamut color survives
        "normalize": True,
        "enableColorTemperature": True,
        "colorTemperature": 4500.0,
        "shadow:enable": False,
        "radius": 0.05,
        "shaping:cone:angle": 27.5,
        "shaping:cone:softness": 0.2,
        "attrs": {"host": {"samples": 3}},
    }

    def test_a_statement_in_usds_terms_fits(self):
        res = LightStatement.validate(self.STATEMENT)
        self.assertEqual(res.errors, [])
        self.assertEqual(res.warnings, [])

    def test_its_json_schema_names_usds_inputs_without_their_prefix(self):
        properties = LightStatement.json_schema()["properties"]
        for key in (
            "shadow:enable",
            "shaping:cone:angle",
            "shaping:cone:softness",
            "enableColorTemperature",
            "colorTemperature",
            "treatAsPoint",
        ):
            self.assertIn(key, properties)
        self.assertFalse([k for k in properties if k.startswith("inputs:")])
        json.dumps(LightStatement.json_schema())

    def test_a_size_another_type_has_is_an_error(self):
        res = LightStatement.validate({"type": "SphereLight", "width": 1.0})
        self.assertTrue(any("width" in e and "SphereLight" in e for e in res.errors))
        self.assertTrue(
            LightStatement.validate({"type": "RectLight", "width": 1.0, "height": 2.0}).ok
        )

    def test_a_type_outside_usdlux_is_an_error(self):
        self.assertFalse(LightStatement.validate({"type": "PointLight"}).ok)

    def test_a_key_left_out_is_usdluxs_fallback(self):
        self.assertEqual(LightStatement.fallback("DistantLight", "intensity"), 50000.0)
        self.assertEqual(LightStatement.fallback("SphereLight", "intensity"), 1.0)
        resolved = LightStatement.resolved({"type": "RectLight", "width": 2.0})
        self.assertEqual(resolved["width"], 2.0)
        self.assertEqual(resolved["height"], 1.0)
        self.assertIs(resolved["normalize"], False)
        self.assertNotIn("radius", resolved)

    def test_a_writer_maps_each_key_to_its_usd_attribute(self):
        self.assertEqual(LightStatement.usd_attribute("shadow:enable"), "inputs:shadow:enable")
        self.assertEqual(LightStatement.usd_attribute("intensity"), "inputs:intensity")
        self.assertEqual(LightStatement.usd_attribute("treatAsPoint"), "treatAsPoint")

    def test_the_fallbacks_and_attributes_are_usds_own(self):
        """The declaration's drift guard: USD's schema registry, where pxr imports."""
        try:
            from pxr import Usd
        except ImportError:
            self.skipTest("pxr (usd-core) is not installed")
        registry = Usd.SchemaRegistry()
        apis = [
            registry.FindAppliedAPIPrimDefinition(api)
            for api in ("ShadowAPI", "ShapingAPI")
        ]
        for light_type in LightStatement.TYPES:
            definition = registry.FindConcretePrimDefinition(light_type)
            for key, ours in LightStatement.resolved({"type": light_type}).items():
                if key == "type":
                    continue
                name = LightStatement.usd_attribute(key)
                attr = next(
                    (
                        d.GetAttributeDefinition(name)
                        for d in [definition] + apis
                        if d.GetAttributeDefinition(name)
                    ),
                    None,
                )
                with self.subTest(type=light_type, key=key):
                    self.assertIsNotNone(attr, f"{light_type} has no {name}")
                    theirs = attr.GetFallbackValue()
                    if isinstance(ours, (list, tuple)):
                        for a, b in zip(ours, theirs):
                            self.assertAlmostEqual(a, b, places=6)
                    elif isinstance(ours, bool):
                        self.assertIs(bool(theirs), ours)
                    else:
                        self.assertAlmostEqual(ours, theirs, places=6)

    def test_importing_it_imports_no_usd_library(self):
        code = (
            "import sys, pythontk as ptk; ptk.LightStatement; ptk.LightFactors; "
            "ptk.LightRigStatement; print('pxr' in sys.modules)"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        self.assertEqual(out.stdout.strip(), "False")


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
            ("directionalLight", None, 1.0),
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
            LightFactors.from_statement(self.sender, "directionalLight", 1.0, normalize=False)
        self.assertIn("directionalLight", str(caught.exception))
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

# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.core_utils.engines.lighting.light_statement: one light,
stated in UsdLux's terms (the factor table: ``test_light_factors``).
"""

import json
import subprocess
import sys
import unittest

from pythontk.core_utils.engines.lighting.light_statement import LightStatement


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

    def test_a_value_that_is_no_light_is_an_error(self):
        """A size below 0, a rect, disk or cylinder with no area, a cone's
        softness outside 0 to 1 or angle outside (0, 180], a temperature at
        or below 0 kelvin, and a number that is not finite are no light.
        Added: 2026-12-05"""
        nan, inf = float("nan"), float("inf")
        for bad, said in (
            ({"type": "SphereLight", "radius": -0.1}, "radius"),
            ({"type": "SphereLight", "radius": inf}, "radius"),
            ({"type": "RectLight", "width": -1.0, "height": -1.0}, "width"),
            ({"type": "RectLight", "width": 0.0, "height": 1.0}, "area"),
            ({"type": "RectLight", "height": 0.0}, "area"),  # its width UsdLux's 1
            ({"type": "DiskLight", "radius": 0.0}, "area"),
            ({"type": "CylinderLight", "radius": 0.0}, "area"),
            ({"type": "CylinderLight", "length": 0.0}, "area"),
            ({"type": "DistantLight", "angle": -0.5}, "angle"),
            ({"type": "SphereLight", "shaping:cone:softness": 1.5}, "softness"),
            ({"type": "SphereLight", "shaping:cone:softness": -0.1}, "softness"),
            ({"type": "SphereLight", "shaping:cone:angle": 0.0}, "cone:angle"),
            ({"type": "SphereLight", "shaping:cone:angle": 181.0}, "cone:angle"),
            ({"type": "SphereLight", "colorTemperature": 0.0}, "colorTemperature"),
            ({"type": "SphereLight", "intensity": nan}, "intensity"),
            ({"type": "SphereLight", "exposure": inf}, "exposure"),
            ({"type": "SphereLight", "diffuse": nan}, "diffuse"),
            ({"type": "SphereLight", "color": [1.0, nan, 0.0]}, "color"),
        ):
            with self.subTest(light=bad):
                errors = LightStatement.validate(bad).errors
                self.assertTrue(errors, bad)
                self.assertTrue(any(said in e for e in errors), errors)

    def test_a_light_at_its_ranges_ends_fits(self):
        """A point (radius 0), a hard sun (angle 0), a cone past 90 degrees
        (UsdLux allows it, to 180) and the softness's ends are lights."""
        for good in (
            {"type": "SphereLight", "radius": 0.0, "treatAsPoint": True},
            {"type": "DistantLight", "angle": 0.0},
            {"type": "SphereLight", "shaping:cone:angle": 180.0, "shaping:cone:softness": 1.0},
            {"type": "SphereLight", "shaping:cone:angle": 120.0, "shaping:cone:softness": 0.0},
            {"type": "RectLight", "width": 0.01, "height": 2.0},
            {"type": "CylinderLight", "radius": 0.01, "length": 2.0},
            {"type": "SphereLight", "colorTemperature": 1000.0, "attrs": {"host": {"x": float("inf")}}},
        ):
            with self.subTest(light=good):
                res = LightStatement.validate(good)
                self.assertEqual((res.errors, res.warnings), ([], []))

    def test_its_json_schema_carries_each_range(self):
        properties = LightStatement.json_schema()["properties"]
        for key in ("radius", "width", "height", "length", "angle"):
            self.assertEqual(properties[key]["minimum"], 0, key)
        self.assertEqual(
            (properties["shaping:cone:angle"]["exclusiveMinimum"], properties["shaping:cone:angle"]["maximum"]),
            (0, 180),
        )
        self.assertEqual(
            (properties["shaping:cone:softness"]["minimum"], properties["shaping:cone:softness"]["maximum"]),
            (0, 1),
        )
        self.assertEqual(properties["colorTemperature"]["exclusiveMinimum"], 0)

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


if __name__ == "__main__":
    unittest.main()

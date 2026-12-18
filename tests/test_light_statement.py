# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.core_utils.engines.lighting.light_statement: one light,
stated in UsdLux's terms (the factor table: ``test_light_factors``).
"""

import json
import math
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


class TestALightsLevel(unittest.TestCase):
    """A light's level is its intensity times 2 to its exposure stops (UsdLux's
    definition): the one statement of it, which every reader and writer of a light asks."""

    def test_each_stop_doubles_the_intensity(self):
        self.assertEqual(LightStatement.level(2.0, 0.0), 2.0)
        self.assertEqual(LightStatement.level(2.0, 5.0), 64.0)
        self.assertEqual(LightStatement.level(8.0, -3.0), 1.0)
        self.assertEqual(LightStatement.level("3", "1"), 6.0)

    def test_the_punctual_form_is_at_that_level(self):
        stated = {"type": "DistantLight", "intensity": 2.0, "exposure": 3.0, "angle": 0.0}
        plain = {"type": "DistantLight", "intensity": LightStatement.level(2.0, 3.0), "angle": 0.0}
        self.assertEqual(LightStatement.punctual(stated), LightStatement.punctual(plain))


class TestAPunctualLight(unittest.TestCase):
    """A statement as the punctual light a format with no UsdLux states
    (glTF's ``KHR_lights_punctual``): lux and candela, by UsdLux's definition."""

    def test_a_normalized_sun_is_its_intensity_in_lux(self):
        light = LightStatement.punctual(
            {"type": "DistantLight", "intensity": 2.0, "exposure": 1.0, "normalize": True, "angle": 0.0}
        )
        self.assertEqual(light, {"type": "directional", "color": [1.0, 1.0, 1.0], "intensity": 4.0})

    def test_a_sun_not_normalized_is_its_luminance_over_its_disk(self):
        light = LightStatement.punctual({"type": "DistantLight", "intensity": 50000.0, "angle": 0.53})
        disk = math.pi * math.sin(math.radians(0.53) / 2.0) ** 2
        self.assertAlmostEqual(light["intensity"], 50000.0 * disk, places=9)

    def test_a_normalized_point_is_a_quarter_of_its_intensity_in_candela(self):
        for radius in (0.0, 0.05, 2.0):  # normalized: whatever its radius
            light = LightStatement.punctual(
                {"type": "SphereLight", "intensity": 4.0, "normalize": True, "radius": radius}
            )
            self.assertEqual((light["type"], light["intensity"]), ("point", 1.0))
            self.assertNotIn("spot", light)

    def test_a_sphere_not_normalized_is_its_luminance_times_its_disk(self):
        # The reference reader draws the same: 0.007853976 at 1 m
        # (light_readers.json, sphere_raw_r5).
        light = LightStatement.punctual({"type": "SphereLight", "intensity": 1.0, "radius": 0.05})
        self.assertAlmostEqual(light["intensity"], math.pi * 0.05**2, places=12)

    def test_a_point_not_normalized_is_the_normalized_point(self):
        """A SphereLight drawn as a point (radius 0, or ``treatAsPoint``) has
        no surface to normalize by: it is the point whatever ``normalize``
        says, in every format (the USD pass scales it as one)."""
        point = LightStatement.punctual({"type": "SphereLight", "intensity": 4.0, "normalize": True, "radius": 0.0})
        for stated in ({"radius": 0.0}, {"radius": 0.05, "treatAsPoint": True}):
            with self.subTest(**stated):
                statement = {"type": "SphereLight", "intensity": 4.0, **stated}
                self.assertTrue(LightStatement.is_point(statement))
                light = LightStatement.punctual(statement)
                self.assertGreater(light["intensity"], 0.0)
                self.assertEqual(light, point)
        self.assertFalse(LightStatement.is_point({"type": "SphereLight", "radius": 0.05}))
        self.assertFalse(LightStatement.is_point({"type": "DiskLight", "radius": 0.0}))

    def test_a_cone_makes_it_a_spot_in_half_angles_of_radians(self):
        light = LightStatement.punctual(
            {"type": "SphereLight", "normalize": True, "shaping:cone:angle": 30.0, "shaping:cone:softness": 0.25}
        )
        self.assertEqual(light["type"], "spot")
        self.assertAlmostEqual(light["spot"]["outerConeAngle"], math.radians(30.0))
        self.assertAlmostEqual(light["spot"]["innerConeAngle"], math.radians(22.5))

    def test_a_hard_or_wide_cone_stays_one_gltf_holds(self):
        hard = LightStatement.punctual({"type": "SphereLight", "normalize": True, "shaping:cone:angle": 20.0})["spot"]
        self.assertLess(hard["innerConeAngle"], hard["outerConeAngle"])  # glTF: inner below outer
        self.assertAlmostEqual(hard["innerConeAngle"], hard["outerConeAngle"], places=5)
        wide = LightStatement.punctual({"type": "SphereLight", "normalize": True, "shaping:cone:angle": 120.0})["spot"]
        self.assertEqual(wide["outerConeAngle"], math.pi / 2.0)  # glTF holds no cone past 90 degrees
        self.assertLess(wide["innerConeAngle"], wide["outerConeAngle"])

    def test_its_color_carries_the_temperature_and_folds_what_passes_one(self):
        from pythontk.img_utils._img_utils import ImgUtils

        stated = (1.0, 0.5, -0.1)  # a color outside Rec.709 keeps no negative light
        light = LightStatement.punctual(
            {
                "type": "DistantLight",
                "normalize": True,
                "intensity": 2.0,
                "color": list(stated),
                "enableColorTemperature": True,
                "colorTemperature": 3000.0,
            }
        )
        want = [max(0.0, c * b) * 2.0 for c, b in zip(stated, ImgUtils.blackbody_rgb(3000.0))]
        self.assertGreater(max(want), 2.0)  # the case: a channel past 1
        self.assertEqual(max(light["color"]), 1.0)
        self.assertEqual(light["color"][2], 0.0)
        for got, lit in zip(light["color"], want):
            self.assertAlmostEqual(got * light["intensity"], lit, places=9)

    def test_a_light_with_a_surface_has_no_punctual_form(self):
        for kind in ("RectLight", "DiskLight", "CylinderLight"):
            self.assertIsNone(LightStatement.punctual({"type": kind}))

    def test_a_light_that_takes_light_away_has_no_punctual_form(self):
        """A negative intensity is a light UsdLux states and glTF does not:
        its intensity has a minimum of 0. Added: 2026-12-08"""
        cone = {"shaping:cone:angle": 30.0}
        for light in (
            {"type": "SphereLight", "intensity": -1.0},
            {"type": "SphereLight", "intensity": -1.0, **cone},
            {"type": "DistantLight", "intensity": -3.0},
        ):
            with self.subTest(light=light):
                self.assertIsNone(LightStatement.punctual(light))
        self.assertEqual(
            LightStatement.punctual({"type": "SphereLight", "intensity": 0.0})[
                "intensity"
            ],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.file_utils.usd.lights`` -- ``UsdLightPass``: each light
of a USD layer a host's exporter wrote made the light its statement states.

The convention test needs nothing; the layer tests need ``pxr`` (skipped
without it, failing instead under CI, which installs ``pythontk[usd]``). Each
writes an exporter-like layer -- a light the way a host's USD export leaves it:
its own intensity, a shadow API with declared inputs, a scale on the
transform, a light written as a plain transform -- and runs the pass on it.
"""

import json
import math
import os
import unittest

import pythontk as ptk
from pythontk.file_utils.usd.layers import UsdLayers
from pythontk.file_utils.usd.lights import UsdLightPass

_HAVE = UsdLayers.available()
_HERE = os.path.dirname(os.path.abspath(__file__))
_READERS = os.path.join(
    os.path.dirname(os.path.abspath(ptk.__file__)), "file_utils", "usd", "light_readers.json"
)


def _entry(path, **light):
    return ptk.LightTransfer.entry(path, light)


class TestStageUnits(unittest.TestCase):
    """The stage-unit convention, read off what the reference renderer's USD
    reader drew: each measured case's centimeter-over-meter ratio is the
    inverse of what the pass scales its intensity by. Added: 2026-12-05"""

    def test_the_convention_is_what_the_reference_reader_drew(self):
        with open(_READERS, encoding="utf-8") as fh:
            readers = json.load(fh)
        cases = readers["convention"]["cases"]
        self.assertGreaterEqual(len(cases), 10)
        for case in cases:
            with self.subTest(case=case["case"]):
                scale = UsdLightPass.intensity_scale(case["light"], 0.01)
                self.assertAlmostEqual(scale * case["centimeter_over_meter"], 1.0, delta=1e-5)

    def test_what_scales_and_what_does_not(self):
        cm = 0.01
        for light, scale in (
            ({"type": "SphereLight", "normalize": True, "radius": 0.05}, 1e4),
            ({"type": "SphereLight", "radius": 0.0}, 1e4),  # drawn as a point
            ({"type": "SphereLight", "treatAsPoint": True, "radius": 0.05}, 1e4),
            ({"type": "SphereLight", "radius": 0.05}, 1.0),  # its radiance
            ({"type": "RectLight", "normalize": True}, 1e4),
            ({"type": "RectLight"}, 1.0),
            ({"type": "DiskLight", "normalize": True}, 1e4),
            ({"type": "DistantLight", "normalize": True}, 1.0),  # an illuminance
        ):
            with self.subTest(light=light):
                self.assertAlmostEqual(UsdLightPass.intensity_scale(light, cm), scale)
                self.assertEqual(UsdLightPass.intensity_scale(light, 1.0), 1.0)

    def test_the_root_names_it_and_imports_no_usd(self):
        import subprocess
        import sys

        self.assertIs(ptk.UsdLightPass, UsdLightPass)
        self.assertIn("metersPerUnit", UsdLightPass.STAGE_UNITS)
        probe = (
            "import sys, pythontk as ptk; "
            "ptk.UsdLightPass.intensity_scale({'type': 'RectLight'}, 0.01); "
            "print('pxr' in sys.modules)"
        )
        out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=os.path.dirname(_HERE))
        self.assertEqual(out.stdout.strip(), "False", out.stderr)


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestUsdLightPass(unittest.TestCase):
    """The pass on exporter-like layers. Added: 2026-12-05"""

    def setUp(self):
        self.out = os.path.join(_HERE, "temp_tests", "usd_lights")
        os.makedirs(self.out, exist_ok=True)
        self._stages = []  # a prim lives only while its stage does

    def tearDown(self):
        self._stages.clear()
        for name in os.listdir(self.out):
            if name.startswith(self._testMethodName):
                os.remove(os.path.join(self.out, name))

    def _layer(self, mpu, name=""):
        """A layer as a host's exporter leaves it, at *mpu*: a point light with
        its own values and a shadow API, a spot, an area light whose plate is
        its transform's scale, a sun, a light written as a plain transform, a
        dome, and a mesh. Named for the test, so no layer another test left
        open is in the way."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

        path = os.path.join(self.out, f"{self._testMethodName}{name}.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageMetersPerUnit(stage, mpu)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        root = UsdGeom.Xform.Define(stage, "/root")
        stage.SetDefaultPrim(root.GetPrim())
        key = UsdLux.SphereLight.Define(stage, "/root/key")
        key.CreateIntensityAttr(2.5)
        key.CreateRadiusAttr(0.0)
        key.CreateTreatAsPointAttr(True)
        key.CreateExposureAttr(3.0)
        key.CreateExtentAttr([Gf.Vec3f(-1.0), Gf.Vec3f(1.0)])  # as an exporter bounds it
        UsdLux.ShadowAPI.Apply(key.GetPrim())
        key.GetPrim().CreateAttribute("inputs:shadow:color", Sdf.ValueTypeNames.Color3f)
        key.GetPrim().CreateAttribute("inputs:shadow:enable", Sdf.ValueTypeNames.Bool)
        UsdGeom.XformCommonAPI(key).SetTranslate(Gf.Vec3d(0, 1.0 / mpu, 0))
        spot = UsdLux.SphereLight.Define(stage, "/root/spot")
        spot.CreateIntensityAttr(2.5)
        UsdLux.ShapingAPI.Apply(spot.GetPrim()).CreateShapingConeAngleAttr(20.0)
        rig = UsdGeom.Xform.Define(stage, "/root/rig")
        UsdGeom.XformCommonAPI(rig).SetScale(Gf.Vec3f(2.0, 2.0, 2.0))
        area = UsdLux.RectLight.Define(stage, "/root/rig/area")
        area.CreateIntensityAttr(2.5)
        area.CreateNormalizeAttr(True)
        area.CreateWidthAttr(1.0)
        area.CreateHeightAttr(1.0)
        UsdGeom.XformCommonAPI(area).SetScale(Gf.Vec3f(25.0, 25.0, 25.0))
        sun = UsdLux.DistantLight.Define(stage, "/root/sun")
        sun.CreateIntensityAttr(2.5)
        sun.CreateAngleAttr(0.0)
        UsdGeom.Xform.Define(stage, "/root/held")  # a light the exporter had no type for
        UsdLux.DomeLight.Define(stage, "/root/sky")
        UsdGeom.Mesh.Define(stage, "/root/card")
        stage.GetRootLayer().Save()
        return path

    def _open(self, path):
        from pxr import Usd

        self._stages.append(Usd.Stage.Open(path))
        return self._stages[-1]

    def test_a_centimeter_and_a_meter_stage_state_one_light(self):
        """Sizes divide by metersPerUnit; a normalized light's intensity by its
        square, so the reference reader draws both stages alike."""
        from pxr import UsdLux

        statement = {"type": "SphereLight", "intensity": 4e-4, "normalize": True, "radius": 0.05}
        for mpu, intensity, radius in ((0.01, 4.0, 5.0), (1.0, 4e-4, 0.05)):
            with self.subTest(mpu=mpu):
                path = self._layer(mpu, f"_{mpu}")
                UsdLightPass.apply(path, [_entry(["root", "key"], **statement)])
                key = UsdLux.SphereLight(self._open(path).GetPrimAtPath("/root/key"))
                self.assertAlmostEqual(key.GetIntensityAttr().Get(), intensity, places=6)
                self.assertAlmostEqual(key.GetRadiusAttr().Get(), radius, places=6)
                self.assertTrue(key.GetNormalizeAttr().Get())

    def test_a_size_holds_under_the_prims_world_scale(self):
        """A plate a transform scales (25 on the light, 2 on its parent) is
        written so its world size is the statement's."""
        from pxr import UsdLux

        path = self._layer(0.01)
        UsdLightPass.apply(path, [_entry(["root", "rig", "area"], type="RectLight", width=0.5, height=0.25)])
        area = UsdLux.RectLight(self._open(path).GetPrimAtPath("/root/rig/area"))
        self.assertAlmostEqual(area.GetWidthAttr().Get(), 50.0 / 50.0, places=6)
        self.assertAlmostEqual(area.GetHeightAttr().Get(), 25.0 / 50.0, places=6)
        self.assertFalse(area.GetNormalizeAttr().HasAuthoredValue())  # not stated: UsdLux's own
        self.assertAlmostEqual(area.GetIntensityAttr().Get(), 1.0)  # removed: the fallback, unscaled

    def test_a_size_holds_under_an_animated_scale(self):
        """A parent whose scale is animated: the size is written at each of its
        transform's samples, so the world size is the statement's at each.
        Added: 2026-12-05"""
        from pxr import Gf, Usd, UsdGeom, UsdLux

        path = self._layer(1.0)
        stage = self._open(path)
        scale = UsdGeom.Xformable(stage.GetPrimAtPath("/root/rig")).GetOrderedXformOps()[-1]
        scale.Set(Gf.Vec3f(1.0, 1.0, 1.0), Usd.TimeCode(1.0))
        scale.Set(Gf.Vec3f(4.0, 4.0, 4.0), Usd.TimeCode(2.0))
        stage.GetRootLayer().Save()
        UsdLightPass.apply(path, [_entry(["root", "rig", "area"], type="RectLight", width=0.5, height=0.25)])
        area = UsdLux.RectLight(self._open(path).GetPrimAtPath("/root/rig/area"))
        self.assertAlmostEqual(area.GetWidthAttr().Get(Usd.TimeCode(1.0)), 0.5 / 25.0, places=6)
        self.assertAlmostEqual(area.GetWidthAttr().Get(Usd.TimeCode(2.0)), 0.5 / 100.0, places=6)
        self.assertAlmostEqual(area.GetHeightAttr().Get(Usd.TimeCode(2.0)), 0.25 / 100.0, places=6)

    def test_the_exporters_light_values_leave(self):
        """Every authored light input the statement does not state goes, the
        shadow API with its declared inputs too, so a key left out means
        UsdLux's fallback; a cone left out takes the shaping API with it."""
        from pxr import UsdLux

        path = self._layer(1.0)
        UsdLightPass.apply(
            path,
            [
                _entry(["root", "key"], type="SphereLight", intensity=1.0, treatAsPoint=True),
                _entry(["root", "spot"], type="SphereLight", intensity=1.0),
            ],
        )
        stage = self._open(path)
        key = stage.GetPrimAtPath("/root/key")
        authored = sorted(a.GetName() for a in key.GetAuthoredAttributes() if a.GetName().startswith("inputs:"))
        self.assertEqual(authored, ["inputs:intensity", "inputs:radius"])  # radius: a size, always written
        self.assertFalse(key.HasAPI(UsdLux.ShadowAPI))
        self.assertEqual(key.GetAttribute("inputs:exposure").Get(), 0.0)
        self.assertTrue(key.GetAttribute("treatAsPoint").Get())
        self.assertFalse(stage.GetPrimAtPath("/root/spot").HasAPI(UsdLux.ShapingAPI))

    def test_a_prim_takes_the_statements_type(self):
        """A transform the exporter wrote in a light's place, and a light of
        another type, become the statement's light."""
        from pxr import UsdLux

        path = self._layer(0.01)
        notices = UsdLightPass.apply(
            path,
            [
                _entry(["root", "held"], type="DiskLight", radius=0.1, normalize=True),
                _entry(["root", "spot"], type="RectLight", width=1.0, height=1.0),
                _entry(["root", "key"], type="DistantLight"),
            ],
        )
        stage = self._open(path)
        self.assertFalse(stage.GetPrimAtPath("/root/key").GetAttribute("extent").IsAuthored())  # unbounded now
        held = stage.GetPrimAtPath("/root/held")
        self.assertEqual(held.GetTypeName(), "DiskLight")
        self.assertAlmostEqual(UsdLux.DiskLight(held).GetRadiusAttr().Get(), 10.0, places=5)
        self.assertAlmostEqual(UsdLux.DiskLight(held).GetIntensityAttr().Get(), 1e4, places=3)
        self.assertEqual(stage.GetPrimAtPath("/root/spot").GetTypeName(), "RectLight")
        self.assertFalse(stage.GetPrimAtPath("/root/spot").GetAttribute("inputs:radius").IsAuthored())
        self.assertNotIn("/root/held", " ".join(notices))

    def test_a_spot_keeps_its_cone_in_degrees_and_a_sun_its_angle(self):
        from pxr import UsdLux

        path = self._layer(0.01)
        UsdLightPass.apply(
            path,
            [
                _entry(["root", "spot"], type="SphereLight", normalize=True, radius=0.02, **{"shaping:cone:angle": 30.0, "shaping:cone:softness": 0.2}),
                _entry(["root", "sun"], type="DistantLight", intensity=3.0, normalize=True, angle=0.53),
            ],
        )
        stage = self._open(path)
        spot = stage.GetPrimAtPath("/root/spot")
        self.assertTrue(spot.HasAPI(UsdLux.ShapingAPI))
        self.assertAlmostEqual(spot.GetAttribute("inputs:shaping:cone:angle").Get(), 30.0, places=5)
        self.assertAlmostEqual(spot.GetAttribute("inputs:shaping:cone:softness").Get(), 0.2, places=5)
        self.assertAlmostEqual(spot.GetAttribute("inputs:radius").Get(), 2.0, places=5)
        sun = UsdLux.DistantLight(stage.GetPrimAtPath("/root/sun"))
        self.assertAlmostEqual(sun.GetAngleAttr().Get(), 0.53, places=5)
        self.assertAlmostEqual(sun.GetIntensityAttr().Get(), 3.0, places=5)  # no length in it

    def test_a_color_is_stated_in_linear_rec709(self):
        """Unclamped, its color space on the attribute as USD states one (and,
        from USD 25.05, as its color space API reads it)."""
        from pxr import Usd

        path = self._layer(1.0)
        UsdLightPass.apply(path, [_entry(["root", "key"], type="SphereLight", color=[1.2, 0.5, -0.05])])
        attr = self._open(path).GetPrimAtPath("/root/key").GetAttribute("inputs:color")
        self.assertEqual(attr.GetColorSpace(), "lin_rec709_scene")
        self.assertEqual([round(v, 5) for v in attr.Get()], [1.2, 0.5, -0.05])
        if hasattr(Usd, "ColorSpaceAPI"):
            self.assertEqual(Usd.ColorSpaceAPI.ComputeColorSpaceName(attr, None), "lin_rec709_scene")

    def test_samples_are_written_through_the_same_conversion(self):
        """An animated input keeps its samples, each converted as its value is:
        a normalized light's intensity by the stage's unit squared, a size by
        the unit and the prim's world scale at that time."""
        from pxr import Gf, Usd, UsdGeom

        path = self._layer(0.01)
        stage = self._open(path)
        ops = UsdGeom.Xformable(stage.GetPrimAtPath("/root/rig")).GetOrderedXformOps()
        scale = next(op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeScale)
        scale.Set(Gf.Vec3f(2.0, 2.0, 2.0), Usd.TimeCode(1.0))
        scale.Set(Gf.Vec3f(4.0, 4.0, 4.0), Usd.TimeCode(10.0))  # the parent doubles by frame 10
        stage.GetRootLayer().Save()
        entry = ptk.LightTransfer.entry(
            ["root", "rig", "area"],
            {"type": "RectLight", "normalize": True, "intensity": 1e-3, "width": 0.5, "height": 0.5},
            samples={"intensity": [[1.0, 1e-3], [10.0, 2e-3]], "width": [[1.0, 0.5], [10.0, 0.5]]},
        )
        notices = UsdLightPass.apply(path, [entry])
        self.assertFalse([n for n in notices if "area" in n])
        area = self._open(path).GetPrimAtPath("/root/rig/area")
        intensity = area.GetAttribute("inputs:intensity")
        self.assertEqual(intensity.GetTimeSamples(), [1.0, 10.0])
        self.assertAlmostEqual(intensity.Get(Usd.TimeCode(10.0)), 20.0, places=4)
        width = area.GetAttribute("inputs:width")
        self.assertAlmostEqual(width.Get(Usd.TimeCode(1.0)), 50.0 / 50.0, places=5)  # world scale 2 x 25
        self.assertAlmostEqual(width.Get(Usd.TimeCode(10.0)), 50.0 / 100.0, places=5)  # world scale 4 x 25
        extent = area.GetAttribute("extent")
        self.assertEqual(extent.GetTimeSamples(), [1.0, 10.0])
        self.assertAlmostEqual(extent.Get(Usd.TimeCode(10.0))[1][0], 0.25, places=5)  # half the local width

    def test_a_lights_samples_are_the_keys_that_vary(self):
        """A host's read at each frame makes the samples: each key whose value
        changes, a key left out read as UsdLux's fallback. Added: 2026-12-05"""

        def at(intensity, exposure=None):
            st = {"type": "SphereLight", "intensity": intensity, "color": [1.0, 0.5, 0.25], "radius": 0.1}
            if exposure is not None:
                st["exposure"] = exposure
            return st

        got = UsdLightPass.samples_of({1.0: at(1.0), 2.0: at(2.0, 1.0), 3.0: at(2.0)})
        self.assertEqual(
            got,
            {
                "intensity": [[1.0, 1.0], [2.0, 2.0], [3.0, 2.0]],
                "exposure": [[1.0, 0.0], [2.0, 1.0], [3.0, 0.0]],
            },
        )
        self.assertEqual(UsdLightPass.samples_of({1.0: at(1.0), 2.0: at(1.0)}), {})
        self.assertEqual(UsdLightPass.samples_of({}), {})

    def test_an_exporters_animation_left_unstated_is_said(self):
        """An input the exporter animated, for which the entry carries no
        samples, is written still and said by name; one it sampled without
        change is not. Added: 2026-12-05"""
        from pxr import Usd

        path = self._layer(1.0)
        stage = self._open(path)
        moving = stage.GetPrimAtPath("/root/key").GetAttribute("inputs:intensity")
        moving.Set(2.5, Usd.TimeCode(1.0))
        moving.Set(5.0, Usd.TimeCode(10.0))
        still = stage.GetPrimAtPath("/root/spot").GetAttribute("inputs:intensity")
        still.Set(2.5, Usd.TimeCode(1.0))
        still.Set(2.5, Usd.TimeCode(10.0))
        stage.GetRootLayer().Save()
        notices = UsdLightPass.apply(
            path,
            [
                _entry(["root", "key"], type="SphereLight", intensity=1.0),
                _entry(["root", "spot"], type="SphereLight", intensity=1.0),
            ],
        )
        said = [n for n in notices if "animat" in n]
        self.assertEqual(len(said), 1, notices)
        self.assertIn("root|key", said[0])
        self.assertIn("intensity", said[0])
        key = self._open(path).GetPrimAtPath("/root/key").GetAttribute("inputs:intensity")
        self.assertEqual(key.GetTimeSamples(), [])

    def test_what_it_cannot_write_is_reported_by_name(self):
        """A statement whose prim is missing, one naming a mesh, an entry that
        is no statement and a light no statement names (the dome) are each
        reported; nothing raises, and the rest is written."""
        from pxr import UsdLux

        path = self._layer(1.0)
        notices = UsdLightPass.apply(
            path,
            [
                _entry(["root", "gone"], type="SphereLight"),
                _entry(["root", "card"], type="SphereLight"),
                {"path": ["root", "key"], "light": {"type": "Lamp"}},
                _entry(["root", "lgt:key"], type="SphereLight"),
                _entry(["root", "sun"], type="DistantLight", intensity=2.0),
            ],
        )
        said = "\n".join(notices)
        for name in ("root|gone", "root|card", "root|key", "root|lgt:key", "/root/sky"):
            with self.subTest(name=name):
                self.assertIn(name, said)
        stage = self._open(path)
        self.assertEqual(stage.GetPrimAtPath("/root/card").GetTypeName(), "Mesh")
        self.assertAlmostEqual(UsdLux.DistantLight(stage.GetPrimAtPath("/root/sun")).GetIntensityAttr().Get(), 2.0)
        # The unnamed key and spot keep the exporter's values, and are said.
        self.assertAlmostEqual(stage.GetPrimAtPath("/root/key").GetAttribute("inputs:intensity").Get(), 2.5)
        self.assertIn("/root/spot", said)

    def test_two_entries_on_one_path_are_named_and_neither_written(self):
        """As the sidecar's importers do (``LightTransfer.match``): written,
        the second would win over the first, unsaid."""
        from pxr import UsdLux

        path = self._layer(1.0)
        notices = UsdLightPass.apply(
            path,
            [
                _entry(["root", "key"], type="SphereLight", intensity=4.0),
                _entry(["root", "key"], type="SphereLight", intensity=9.0),
                _entry(["root", "sun"], type="DistantLight", intensity=2.0),
            ],
        )
        self.assertIn("2 light entries name root|key", "\n".join(notices))
        stage = self._open(path)
        self.assertAlmostEqual(stage.GetPrimAtPath("/root/key").GetAttribute("inputs:intensity").Get(), 2.5)
        self.assertAlmostEqual(UsdLux.DistantLight(stage.GetPrimAtPath("/root/sun")).GetIntensityAttr().Get(), 2.0)

    def test_a_second_pass_writes_the_same_layer(self):
        path = self._layer(0.01)
        entries = [
            _entry(["root", "key"], type="SphereLight", intensity=4e-4, normalize=True, radius=0.05, color=[1.0, 0.9, 0.8]),
            _entry(["root", "rig", "area"], type="RectLight", width=0.5, height=0.5, normalize=True, intensity=1e-4),
        ]
        UsdLightPass.apply(path, entries)
        with open(path, encoding="utf-8") as fh:
            first = fh.read()
        UsdLightPass.apply(path, entries)
        with open(path, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), first)

    def test_the_bundled_usds_fallbacks_are_the_statements(self):
        """A key the statement leaves out is removed, so UsdLux's fallback must
        mean the statement's (measured equal in USD 23.11, 25.08 and 26.05)."""
        from pxr import Usd, UsdLux

        stage = Usd.Stage.CreateInMemory()
        for light_type in ptk.LightStatement.TYPES:
            prim = stage.DefinePrim(f"/{light_type}", light_type)
            UsdLux.ShapingAPI.Apply(prim)
            UsdLux.ShadowAPI.Apply(prim)
            for key in ptk.LightStatement.keys_of(light_type):
                with self.subTest(light=light_type, key=key):
                    got = prim.GetAttribute(ptk.LightStatement.usd_attribute(key)).Get()
                    want = ptk.LightStatement.fallback(light_type, key)
                    if isinstance(want, tuple):
                        self.assertEqual([round(v, 6) for v in got], list(want))
                    elif isinstance(want, bool):
                        self.assertIs(bool(got), want)
                    else:
                        self.assertTrue(math.isclose(got, want, rel_tol=1e-6), (got, want))

    def test_usds_validation_finds_no_error(self):
        """usdchecker's framework (USD 25 and later), else its compliance checker."""
        from pxr import Usd

        path = self._layer(0.01)
        UsdLightPass.apply(
            path,
            [
                _entry(["root", "key"], type="SphereLight", intensity=4e-4, normalize=True, radius=0.05),
                _entry(["root", "held"], type="RectLight", width=0.5, height=0.5),
                _entry(["root", "rig", "area"], type="DiskLight", radius=0.25, normalize=True),
                _entry(["root", "spot"], type="SphereLight", **{"shaping:cone:angle": 20.0}),
                _entry(["root", "sun"], type="DistantLight", intensity=1.0, color=[1.0, 0.95, 0.9]),
            ],
        )
        try:
            from pxr import UsdValidation
        except ImportError:
            from pxr import UsdUtils

            checker = UsdUtils.ComplianceChecker()
            checker.CheckCompliance(path)
            self.assertEqual(checker.GetErrors(), [])
            return
        from pxr import Work

        validators = UsdValidation.ValidationRegistry().GetOrLoadAllValidators()
        # One thread: USD 25.08 can race registering a prim type's connectable
        # behavior when validators first meet it on two threads (seen once).
        Work.SetConcurrencyLimit(1)
        try:
            errors = UsdValidation.ValidationContext(validators).Validate(Usd.Stage.Open(path))
        finally:
            Work.SetMaximumConcurrencyLimit()
        self.assertEqual(
            [str(e.GetMessage()) for e in errors if e.GetType() == UsdValidation.ValidationErrorType.Error], []
        )


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.core_utils.engines.lighting.light_rig_payload: the rig payload, declared once."""

import copy
import json
import math
import os
import shutil
import time
import unittest
import uuid
from pathlib import Path

import numpy as np

from pythontk.core_utils.engines.lighting.light_layers import (
    LightLayerInfo,
    LightLayerScene,
)
from pythontk.core_utils.engines.lighting.light_rig import LightRig
from pythontk.core_utils.engines.lighting.light_rig_payload import (
    LightRigFixture,
    LightRigLight,
    LightRigPayload,
    LightRigStatement,
)
from pythontk.core_utils.engines.lighting.light_statement import LightFactors
from pythontk.core_utils.user_config import CONFIG_ROOT_ENV_VAR
from pythontk.img_utils._img_utils import ImgUtils
from pythontk.math_utils.quaternion import Quaternion

TEMP = os.path.join(os.path.dirname(__file__), "temp_tests")


def _scratch(case) -> str:
    """A folder of this test's own under ``tests/temp_tests/``, removed after it."""
    root = os.path.join(TEMP, f"rig_payload_{case._testMethodName}_{uuid.uuid4().hex[:6]}")
    os.makedirs(root)
    case.addCleanup(shutil.rmtree, root, ignore_errors=True)
    return root

RIG = {
    "version": 1,
    "group": "MOODY_RIG",
    "lights": [
        {
            "name": "KEY",
            "type": "spot",
            "pos": [0, 200, 100],
            "rot": [-40, 0, 0],
            "intensity": 2.0,
            "cone": 40,
            "color": [1.0, 0.9, 0.8],
            "specular": 0.5,
        },
        {
            "name": "FILL",
            "type": "area",
            "pos": [0, 300, 0],
            "scale": [100, 100, 1],
            "kelvin": 4300,
            "normalize": False,
        },
    ],
    "existing": {"LIGHT_A": {"intensity": 0.0}},
    "materials": {"MAT_PANELS": {"emissive_intensity": 0.75}},
    "bake_gain": 3.14159,
    "source": {"tool": "look-match"},
}


class TestLightRigPayload(unittest.TestCase):
    def test_a_rig_in_the_neutral_spelling_fits(self):
        checked = LightRigPayload.validate(RIG)
        self.assertEqual((checked.errors, checked.warnings), ([], []))

    def test_a_light_outside_the_contract_is_an_error(self):
        bad = dict(
            RIG,
            lights=[
                {"name": "X", "type": "laser"},
                {"name": "Y", "type": "spot", "color": "warm"},
            ],
        )
        errors = LightRigPayload.validate(bad).errors
        self.assertTrue(any("laser" in e for e in errors), errors)
        self.assertTrue(any("color" in e for e in errors), errors)
        self.assertTrue(
            LightRigPayload.validate({"version": 1}).errors
        )  # no lights key

    def test_fixtures_name_one_mode_each(self):
        rig = dict(
            RIG,
            fixtures=[
                {"name": "PANELS", "mode": "lamp", "meshes": ["LIGHT_D"], "lamps": {"LIGHT_A": 2.5}},
                {"name": "DESK", "mode": "glow", "meshes": ["LAMP_MESH"]},
            ],
        )
        self.assertEqual(LightRigPayload.validate(rig).errors, [])
        self.assertEqual(LightRigFixture.MODES, ("glow", "emissive", "lamp"))
        bad = dict(rig, fixtures=[{"name": "PANELS", "mode": "lit", "meshes": []}])
        self.assertTrue(any("lit" in e for e in LightRigPayload.validate(bad).errors))
        no_meshes = dict(rig, fixtures=[{"name": "PANELS", "mode": "glow"}])
        self.assertTrue(
            any("meshes" in e for e in LightRigPayload.validate(no_meshes).errors)
        )

    def test_lengths_are_centimeters_and_angles_degrees_whatever_the_scene(self):
        """A rig saved in one scene lights another, whatever units either works
        in: the contract fixes them, and its published schema says which
        (2026-10-19: positions rode the scene's working unit, radii cm)."""
        doc = LightRigPayload.json_schema()
        props = doc["$defs"]["LightRigLight"]["properties"]
        for name in ("pos", "aim", "radius", "scale"):
            self.assertIn("centimeters", props[name]["description"], name)
        for name in ("rot", "cone", "penumbra", "gobo_rotate"):
            self.assertIn("degrees", props[name]["description"], name)
        for summary in (doc["description"], doc["$defs"]["LightRigLight"]["description"]):
            self.assertIn("centimeters", summary)
            self.assertIn("degrees", summary)

    def test_settings_and_notes_are_declared_fields(self):
        """A host maps each setting onto its own attribute: they must be real
        fields, and the structural keys are everything else."""
        names = {f for f in LightRigLight.__dataclass_fields__}
        self.assertLessEqual(
            set(LightRigLight.SETTINGS) | set(LightRigLight.NOTES), names
        )


class TestTheLibrary(unittest.TestCase):
    def setUp(self):
        self.root = _scratch(self)
        prev = os.environ.get(CONFIG_ROOT_ENV_VAR)
        os.environ[CONFIG_ROOT_ENV_VAR] = self.root
        self.addCleanup(
            lambda: os.environ.pop(CONFIG_ROOT_ENV_VAR, None)
            if prev is None
            else os.environ.__setitem__(CONFIG_ROOT_ENV_VAR, prev)
        )

    def test_one_library_for_every_host_with_the_old_one_taken_in(self):
        """Rigs saved where mayatk kept them before the library was shared are
        still there after the move -- they are user data."""
        legacy = Path(self.root) / "mayatk" / "light_rigs"
        legacy.mkdir(parents=True)
        (legacy / "moody.json").write_text(json.dumps(RIG), encoding="utf-8")
        store = LightRigPayload.library()
        self.assertEqual(store.user_dir, Path(self.root) / "light_rigs")
        self.assertEqual(store.load("moody")["group"], "MOODY_RIG")
        self.assertTrue((legacy / "moody.json").is_file())


class TestLightLayerScene(unittest.TestCase):
    def test_a_layer_from_an_older_save_of_its_scene_is_stale(self):
        scene = os.path.join(_scratch(self), "room.ma")
        Path(scene).write_text("//Maya ASCII", encoding="utf-8")
        record = LightLayerScene.of(scene)
        self.assertTrue(LightLayerScene.validate(record).ok)
        self.assertTrue(LightLayerScene.matches(record, scene))
        self.assertFalse(LightLayerScene.matches(None, scene))
        other = os.path.join(os.path.dirname(scene), "hall.ma")
        shutil.copy2(scene, other)
        self.assertFalse(LightLayerScene.matches(record, other))  # another scene
        later = time.time() + 5
        os.utime(scene, (later, later))  # saved since
        self.assertFalse(LightLayerScene.matches(record, scene))
        os.remove(scene)
        self.assertFalse(LightLayerScene.matches(record, scene))


class TestLightLayerInfo(unittest.TestCase):
    def test_a_bake_folders_layer_json_fits_and_its_target_is_checked(self):
        info = {
            "name": "glow",
            "kind": "emission",
            "spec": {"materials": {"MAT_PANELS": {"emissive_intensity": 3.14}}},
            "gain": 1.0,
            "settings": {"resolution": 256},
            "files": ["ROOM_Lightmap.exr", "scene_Probe.exr"],
            "lights": [],
            "target": {
                "node": "MAT_PANELS",
                "attr": "emissive_intensity",
                "scale": 3.14,
            },
            "scene": {"file": "room.ma", "mtime": 1760000000.5, "bytes": 2048},
            "seconds": 12.5,
        }
        self.assertTrue(LightLayerInfo.validate(info).ok)
        self.assertTrue(
            LightLayerInfo.validate(dict(info, scene={"file": "room.ma"})).errors
        )
        broken = dict(info, target={"node": "MAT_PANELS"})  # no attr
        self.assertTrue(LightLayerInfo.validate(broken).errors)
        self.assertTrue(LightLayerInfo.validate(dict(info, files="a.exr")).errors)
        self.assertEqual(LightLayerInfo.FILE, "layer.json")


RIGS = Path(__file__).parent / "fixtures" / "light_rigs"


def _rig(name: str) -> dict:
    """A version 1 rig fixture: a library rig's copy (``rig_h4``, ``rig_p6``,
    private names replaced) or one of ``v1_rigs.json``'s."""
    path = RIGS / f"{name}_v1.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads((RIGS / "v1_rigs.json").read_text(encoding="utf-8"))[name]


def _rec709(color, space):
    return [float(c) for c in ImgUtils.convert_scene_linear(np.asarray(color, float), space)]


class TestTheVersion1Upgrade(unittest.TestCase):
    """A version 1 rig read as version 2: each light a statement in UsdLux's
    terms plus its transform in meters, read as the host that saved it built it.
    Added: 2026-12-04"""

    def setUp(self):
        self.first = LightFactors.host_of("pointLight")
        self.second = LightFactors.host_of("POINT")

    def upgrade(self, name):
        payload = _rig(name)
        before = copy.deepcopy(payload)
        out, notice = LightRigPayload.upgrade(payload, name)
        self.assertEqual(payload, before)  # a pure function
        for light in out["lights"]:
            res = LightRigStatement.validate(light)
            self.assertEqual((res.errors, res.warnings), ([], []), light["name"])
        return out, notice, {light["name"]: light for light in out["lights"]}

    def assertClose(self, a, b, tol=1e-9):
        a, b = (list(a), list(b)) if isinstance(a, (list, tuple)) else ([a], [b])
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertLessEqual(abs(x - y), tol * max(1.0, abs(y)), (a, b))

    def assertSameRotation(self, a, order_a, b, order_b="xyz"):
        ma = Quaternion.to_matrix(Quaternion.from_euler(order_a, a))
        mb = Quaternion.to_matrix(Quaternion.from_euler(order_b, b))
        self.assertClose([v for row in ma for v in row], [v for row in mb for v in row], 1e-9)

    def assertEmits(self, rotate_xyz, direction):
        """A light at *rotate_xyz* emits along *direction* (its local -Z)."""
        m = Quaternion.to_matrix(Quaternion.from_euler("xyz", rotate_xyz))
        self.assertClose([-row[2] for row in m], direction)

    def test_a_library_rig_reads_as_the_host_its_source_names(self):
        rig = _rig("rig_h4")
        out, notice, lights = self.upgrade("rig_h4")
        self.assertEqual(out["version"], 2)
        self.assertEqual(LightRigPayload.VERSION, 1)  # moves with the host builds
        self.assertEqual(out["source"]["host"], self.first)
        self.assertEqual(out["source"]["table"], LightFactors.VERSION)
        self.assertEqual(out["source"]["tool"], "look-match")
        self.assertEqual(out["source"]["mix"], rig["source"]["mix"])
        for key in ("group", "existing", "materials", "bake_gain"):
            self.assertEqual(out[key], rig[key])
        self.assertNotIn("host", out)
        self.assertEqual(len(out["lights"]), len(rig["lights"]))
        self.assertIn("look-match", notice)
        self.assertIn("ACEScg", notice)

    def test_a_point_light_is_a_normalized_sphere_in_meters(self):
        _out, _notice, lights = self.upgrade("rig_h4")
        corner = lights["L_CORNER_L"]
        self.assertEqual(corner["type"], "SphereLight")
        self.assertIs(corner["normalize"], True)
        self.assertClose(corner["intensity"], 0.28723751903638933 * 4e-4)
        self.assertEqual(corner["exposure"], 11)
        self.assertClose(corner["radius"], 0.04)
        self.assertClose(corner["translate"], [-3.68, 0.25, -0.82])
        self.assertClose(corner["color"], _rec709([1.0, 0.61832, 0.26531], "ACEScg"))

    def test_an_area_light_keeps_its_normalize_and_its_plate(self):
        _out, _notice, lights = self.upgrade("rig_h4")
        bar = lights["L_EDGEBAR"]
        self.assertEqual(bar["type"], "RectLight")
        self.assertIs(bar["normalize"], False)
        self.assertClose(bar["intensity"], 5.542581109265798)
        self.assertClose([bar["width"], bar["height"]], [2.30, 0.03])  # 2 cm x scale
        self.assertClose(bar["rotateXYZ"], [-90, 0, 0])
        self.assertEqual(bar["attrs"], {self.first: {"aiSpread": 0.6}})

    def test_a_spot_is_a_shaped_sphere_its_soft_edge_pending(self):
        rig = _rig("rig_h4")
        _out, notice, lights = self.upgrade("rig_h4")
        key = lights["L_KEYBR"]
        source = next(light for light in rig["lights"] if light["name"] == "L_KEYBR")
        self.assertEqual(key["type"], "SphereLight")
        self.assertClose(key["shaping:cone:angle"], 27.5)  # the half angle
        self.assertNotIn("shaping:cone:softness", key)
        self.assertEqual(key["attrs"][self.first]["penumbraAngle"], 25)
        self.assertClose(key["radius"], 0.15)
        self.assertClose(key["rotateXYZ"], LightRig.aim_rotation(source["pos"], source["aim"]))
        self.assertClose(lights["PL"]["specular"], 0.25)
        self.assertIn("cone edge", notice)
        self.assertIn("L_KEYBR", notice)

    def test_the_other_library_rig_reads_too(self):
        rig = _rig("rig_p6")
        out, _notice, lights = self.upgrade("rig_p6")
        self.assertEqual(out["source"]["host"], self.first)  # "look-match prototype"
        self.assertEqual(out["viewer"], rig["viewer"])
        self.assertEqual(len(lights), 27)

    def test_a_disk_and_a_point_with_normalize_off_upgrade_as_measured(self):
        """As the first host's renderer measured: a disk's radius is 1 cm by its
        X scale; a point with normalize off is a sphere of its own radiance."""
        payload = {
            "version": 1,
            "host": self.first,
            "lights": [
                {"name": "DISK", "type": "aiAreaLight", "pos": [0, 0, 0],
                 "scale": [25, 25, 25], "attrs": {"aiTranslator": "disk"}},
                {"name": "BULB", "type": "pointLight", "pos": [0, 0, 0],
                 "intensity": 2.0, "attrs": {"aiNormalize": False, "aiRadius": 5.0}},
            ],
        }
        out, _notice = LightRigPayload.upgrade(payload, "measured")
        lights = {light["name"]: light for light in out["lights"]}
        self.assertEqual(lights["DISK"]["type"], "DiskLight")
        self.assertClose(lights["DISK"]["radius"], 0.25)
        self.assertIs(lights["BULB"]["normalize"], False)
        self.assertClose(lights["BULB"]["intensity"], 2.0)
        self.assertClose(lights["BULB"]["radius"], 0.05)

    def test_a_rig_spelled_as_the_first_host_captures(self):
        out, notice, lights = self.upgrade("first_host")
        self.assertEqual(out["source"]["host"], self.first)
        key = lights["KEY"]
        level = LightFactors.kelvin_factor(self.first, 4500)
        self.assertClose(key["intensity"], 2.0 * 4e-4 * level)
        self.assertEqual(key["exposure"], 3.0)
        self.assertIs(key["enableColorTemperature"], True)
        self.assertEqual(key["colorTemperature"], 4500.0)
        # The first host's renderer writes the Rec.709 blackbody as ACEScg
        # primaries (measured): the color turns USD's blackbody into that.
        blackbody = ImgUtils.blackbody_rgb(4500.0)
        self.assertClose(
            [c * b for c, b in zip(key["color"], blackbody)], _rec709(blackbody, "ACEScg")
        )
        self.assertClose(key["radius"], 0.05)
        self.assertClose(key["translate"], [1.0, 2.0, 0.0])
        self.assertSameRotation([30, 45, 60], "zxy", key["rotateXYZ"])
        self.assertEqual(key["attrs"], {self.first: {"decayRate": 2, "aiSamples": 3}})
        fill = lights["FILL"]
        self.assertEqual((fill["type"], fill["normalize"]), ("RectLight", False))
        self.assertClose([fill["width"], fill["height"]], [1.0, 0.5])
        self.assertClose(fill["color"], _rec709([0.5, 0.25, 1.0], "ACEScg"))
        sun = lights["SUN"]
        self.assertEqual((sun["type"], sun["intensity"], sun["angle"]), ("DistantLight", 3.0, 0.5))
        beam = lights["BEAM"]
        self.assertClose(beam["shaping:cone:angle"], 30.0)
        self.assertIs(beam["shadow:enable"], False)
        self.assertEmits(beam["rotateXYZ"], [0.0, -1.0, 0.0])  # at its aim, straight down
        # Maya's kelvin is measured (2700, 4500, 9000 K; Rec.709 and ACEScg).
        self.assertNotIn("(kelvin)", notice)

    def test_a_rig_spelled_as_the_second_host_captures(self):
        out, notice, lights = self.upgrade("second_host")
        self.assertEqual(out["source"]["host"], self.second)
        key = lights["KEY"]
        self.assertClose(key["intensity"], 100.0 / math.pi)
        self.assertClose(key["radius"], 0.1)
        self.assertEqual(key["exposure"], 1.0)
        beam = lights["BEAM"]
        self.assertClose(beam["shaping:cone:angle"], 30.0)
        self.assertEqual(beam["attrs"], {self.second: {"spot_blend": 0.15}})  # its default: soft
        panel = lights["PANEL"]
        self.assertEqual((panel["type"], panel["normalize"]), ("RectLight", True))
        self.assertClose([panel["width"], panel["height"]], [2.0, 0.5])
        self.assertClose(panel["color"], [1.0, 0.5, 0.25])  # its rendering space is Rec.709
        self.assertEqual((panel["enableColorTemperature"], panel["colorTemperature"]), (True, 3000.0))
        self.assertClose(panel["intensity"], 20.0 / math.pi)  # its renderer follows USD's blackbody
        disc = lights["DISC"]
        self.assertEqual((disc["type"], disc["normalize"]), ("DiskLight", False))
        self.assertClose([disc["radius"], disc["intensity"]], [0.2, 5.0 / math.pi])
        sun = lights["SUN"]
        self.assertClose([sun["intensity"], sun["angle"]], [3.0, 0.526])
        for said in ("cone edge", "BEAM", "kelvin", "one meter"):
            self.assertIn(said, notice)

    def test_a_neutral_rig_reads_as_the_host_it_names(self):
        out, _notice, lights = self.upgrade("named_neutral")
        self.assertEqual(out["source"]["host"], self.second)
        self.assertClose(lights["KEY"]["intensity"], 100.0 / math.pi)

    def test_a_neutral_kelvin_is_built_only_where_no_color_is_given(self):
        _out, notice, lights = self.upgrade("look_match_kelvin")
        warm = lights["WARM"]
        self.assertEqual((warm["enableColorTemperature"], warm["colorTemperature"]), (True, 2700))
        self.assertClose(warm["intensity"], 4e-4 * LightFactors.kelvin_factor(self.first, 2700))
        red = lights["RED"]
        self.assertNotIn("enableColorTemperature", red)
        self.assertEqual(red["colorTemperature"], 3000)
        self.assertClose(red["intensity"], 4e-4)
        self.assertIn("RED", notice)

    def assertRefused(self, name, *said):
        with self.assertRaises(ValueError) as caught:
            LightRigPayload.upgrade(_rig(name), name)
        message = str(caught.exception)
        self.assertIn(repr(name), message)
        for text in said:
            self.assertIn(text, message)
        return message

    def test_a_neutral_rig_naming_no_host_is_refused_with_its_cure(self):
        message = self.assertRefused("unnamed_neutral", '"version"')
        for host in LightFactors.hosts():
            self.assertIn(f'"host": "{host}"', message)

    def test_a_light_the_statement_does_not_hold_is_refused_with_its_cure(self):
        self.assertRefused("photometric", "IES", "photometric", "rebuild")
        self.assertRefused("ellipse", "OVAL", "ELLIPSE", "rebuild")
        self.assertRefused("gobo", "PATTERN", "gobo", "rebuild")

    def test_a_light_through_a_pending_factor_is_refused_by_name(self):
        self.assertRefused("point_normalize_off", "BULB", "point normalize off", "pending")

    def test_a_rig_that_names_no_one_host_is_refused(self):
        self.assertRefused("mixed", "pointLight", "POINT")
        self.assertRefused("unknown_host", "'other'")
        self.assertRefused("version_two", "version 2")


class TestTheContractsPublish(unittest.TestCase):
    def test_each_contract_is_a_json_schema_other_languages_read(self):
        """A typed contract publishes its shape (``json_schema``); one whose
        annotation and ``nested=`` disagreed raised instead."""
        for spec in (LightRigPayload, LightLayerInfo, LightRigStatement):
            with self.subTest(spec=spec.__name__):
                doc = spec.json_schema()
                json.dumps(doc)
                self.assertEqual(doc["title"], spec.__name__)


if __name__ == "__main__":
    unittest.main()

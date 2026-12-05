# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.core_utils.engines.lighting.light_rig: the light rig engine, written once.

The engine runs over :class:`PureLightRigHost` (a scene in memory); each host
library's adapter is tested in that library. A rig is version 2: each light a
``LightRigStatement`` (a light statement in UsdLux's terms, its name, and its
transform in meters, +Y up); a version 1 rig is upgraded at the door.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from pythontk.core_utils.engines.lighting.light_rig import (
    LightRig,
    LightRigHost,
    PureLightRigHost,
)
from pythontk.core_utils.engines.lighting.light_rig_payload import (
    LightRigLight,
    LightRigPayload,
)
from pythontk.core_utils.engines.lighting.light_factors import LightFactors
from pythontk.core_utils.presets.store import PresetStore

RIGS = Path(__file__).parent / "fixtures" / "light_rigs"


def _v1(name: str) -> dict:
    """A version 1 rig fixture (``fixtures/light_rigs``)."""
    path = RIGS / f"{name}_v1.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads((RIGS / "v1_rigs.json").read_text(encoding="utf-8"))[name]


def _sphere(name, **values):
    """A version 2 light: a normalized sphere at the origin."""
    return dict(
        {"name": name, "type": "SphereLight", "intensity": 1.0, "normalize": True},
        **values,
    )


class _FollowingHost(PureLightRigHost):
    """A pure host where ``Bridge.emission`` follows ``Mat.emission``."""

    def plug(self, node, attr):
        plug = f"{node}.{attr}"
        return plug, ("Mat.emission" if plug == "Bridge.emission" else plug)


class _NamedHost(PureLightRigHost):
    """A pure host that names itself, as a host's read adapter does."""

    def source(self):
        return {"host": "here", "version": "1.0"}


class _RigCase(unittest.TestCase):
    host_class = PureLightRigHost

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="ptk_light_rig_")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.host = self.host_class()
        LightRig._said.clear()

        class Bound(LightRig):
            HOST = self.host

        self.Rig = Bound
        self.store = PresetStore("light_rigs", user_dir=self.root)
        self.rig = Bound(store=self.store)

    def light(self, name, group="LIGHT_RIG", **values):
        entry = _sphere(name, **values)
        self.host.groups.setdefault(group, {})[name] = entry
        return entry


class TestBinding(unittest.TestCase):
    def test_pure_host_is_a_light_rig_host(self):
        self.assertIsInstance(PureLightRigHost(), LightRigHost)

    def test_a_rig_is_version_2(self):
        self.assertEqual(LightRig.PAYLOAD_VERSION, 2)
        self.assertEqual(LightRigPayload.VERSION, 2)

    def test_the_override_and_fixture_tables_are_the_bindings(self):
        class Bound(LightRig):
            DIFFUSE_VISIBILITY = ("seen",)
            HOST_SETTINGS = dict(LightRig.HOST_SETTINGS, intensity="energy")

        rig = Bound.normalize({"version": 2, "lights": [], "existing": {"l": {"intensity": 3}}})
        self.assertEqual(rig["existing"], {"l": {"energy": 3}})
        overrides = Bound.fixture_overrides(
            [{"name": "f", "mode": "lamp", "meshes": ["m"], "lamps": {"l": 2}}]
        )
        self.assertEqual(overrides, {"m": {"seen": False}, "l": {"energy": 2.0}})

    def test_a_setting_the_binding_does_not_map_fails_it(self):
        with self.assertRaises(KeyError):

            class Bound(LightRig):
                HOST_SETTINGS = {"intensity": "energy"}

    def test_the_version_1_light_tables_are_gone(self):
        """A light is a statement now: its type is UsdLux's, its color
        temperature the statement's own, so no binding maps them."""
        for name in ("HOST_TYPES", "TYPES", "KELVIN_ATTRS", "NOTES"):
            self.assertFalse(hasattr(LightRig, name), name)
        for name in ("defaults", "gobo_filter"):
            self.assertFalse(hasattr(PureLightRigHost, name), name)
        self.assertEqual(set(LightRig.FRIENDLY), set(LightRigLight.SETTINGS))

    def test_a_newer_payload_names_the_host_package(self):
        with self.assertRaisesRegex(ValueError, "update pythontk"):
            LightRig.normalize({"version": LightRig.PAYLOAD_VERSION + 1})


class TestTheDoor(_RigCase):
    """A version 1 rig is upgraded at the library's door; every reader past it
    reads version 2 only."""

    def test_a_version_1_rig_reads_as_version_2_its_notice_said_once(self):
        v1 = _v1("rig_h4")
        with self.assertLogs(self.Rig.logger, "WARNING") as said:
            canon = self.Rig.normalize(v1, name="rig_h4")
            again = self.Rig.normalize(v1, name="rig_h4")
        self.assertEqual(len(said.records), 1)
        self.assertIn("rig_h4", said.output[0])
        self.assertIn("version 1 to 2", said.output[0])
        self.assertEqual(canon, again)
        self.assertEqual(canon["version"], 2)
        self.assertEqual(canon["source"]["table"], LightFactors.VERSION)
        self.assertEqual(canon["source"]["host"], LightFactors.host_of("pointLight"))
        self.assertEqual(len(canon["lights"]), len(v1["lights"]))
        for light in canon["lights"]:
            self.assertIn(light["type"], ("SphereLight", "RectLight"))
            self.assertEqual(len(light["translate"]), 3)

    def test_a_payload_without_a_version_is_version_1(self):
        """Version 2 always writes its version; version 1's writers did not."""
        canon = self.Rig.normalize(
            {"lights": [{"name": "K", "type": "pointLight", "pos": [0, 100, 0]}]}
        )
        (light,) = canon["lights"]
        self.assertEqual((canon["version"], light["type"]), (2, "SphereLight"))
        self.assertAlmostEqual(light["translate"][1], 1.0)

    def test_the_library_loads_a_version_1_rig_as_version_2_and_saving_writes_2(self):
        self.store.save("old", _v1("first_host"))
        loaded = self.rig.load("old")
        self.assertEqual(loaded["version"], 2)
        self.assertEqual(self.store.load("old")["version"], 1)  # the file, until saved
        report = self.rig.apply("old")
        self.assertIn("version 1 to 2", report["notices"][0])
        self.assertEqual(sorted(report["lights"]), ["BEAM", "FILL", "KEY", "SUN"])
        self.rig.save("old", group="RIG")
        saved = self.store.load("old")
        self.assertEqual(saved["version"], 2)
        self.assertEqual(saved["source"]["table"], LightFactors.VERSION)

    def test_a_light_outside_the_statement_is_refused_by_name(self):
        for light, said in (
            (_sphere("K", konus=30), "konus"),
            (_sphere("K", width=2.0), "width"),
            ({"name": "K", "type": "laser"}, "laser"),
        ):
            with self.subTest(said=said):
                with self.assertRaises(ValueError) as caught:
                    self.Rig.normalize({"version": 2, "lights": [light]})
                self.assertIn("'K'", str(caught.exception))
                self.assertIn(said, str(caught.exception))

    def test_a_v1_rig_that_cannot_be_read_is_refused_with_its_cure(self):
        with self.assertRaisesRegex(ValueError, '"host"'):
            self.Rig.normalize(_v1("unnamed_neutral"))

    def test_a_version_that_is_no_number_is_refused_with_its_cure(self):
        """A ``"version"`` written as text (or no whole number) is refused as
        the door's other refusals are, naming the rig and the cure; it raised
        a TypeError. Added: 2026-12-05"""
        for version in ("2", "1", None, 1.5, True, 0):
            with self.subTest(version=version):
                with self.assertRaises(ValueError) as caught:
                    self.Rig.normalize({"version": version, "group": "G", "lights": []}, name="studio")
                said = str(caught.exception)
                self.assertIn("'studio'", said)
                self.assertIn(repr(version), said)
                self.assertIn('"version"', said)
        with self.assertRaises(ValueError) as caught:
            self.Rig.normalize({"version": "2", "group": "G", "lights": []})
        self.assertIn("'G'", str(caught.exception))
        self.assertEqual(self.Rig.normalize({"version": 2.0, "lights": []})["version"], 2)


class TestLibraryAndRecord(_RigCase):
    def test_save_records_the_scene_rig_and_edits_read_as_edited(self):
        light = self.light("Key", intensity=2.0)
        self.rig.save("one", description="first")
        self.assertEqual(self.rig.applied(), ("one", False))
        self.assertEqual(self.store.info("one")["lights"], 1)
        light["translate"] = [1.0, 0.0, 0.0]
        self.assertEqual(self.rig.applied(), ("one", True))
        self.assertEqual(self.rig.scene_rigs(), [("LIGHT_RIG", "one")])

    def test_a_saved_rig_records_who_read_its_lights(self):
        class Bound(LightRig):
            HOST = _NamedHost()

        Bound.HOST.groups["LIGHT_RIG"] = {"Key": _sphere("Key")}
        Bound(store=self.store).save("one")
        saved = self.store.load("one")
        self.assertEqual(saved["version"], 2)
        self.assertEqual(
            saved["source"], {"host": "here", "version": "1.0", "table": LightFactors.VERSION}
        )

    def test_no_rig_applied(self):
        self.assertEqual(self.rig.applied(), (None, False))
        self.assertFalse(self.rig.can_swap_back())
        self.assertEqual(self.rig.remove(), [])

    def test_rename_and_delete(self):
        self.light("Key")
        self.rig.save("one")
        self.assertTrue(self.rig.rename("one", "two"))
        self.assertEqual(self.rig.names(), ["two"])
        self.assertTrue(self.rig.delete("two"))
        self.assertEqual(self.rig.names(), [])


class TestSwap(_RigCase):
    def test_apply_then_swap_back_toggles(self):
        self.light("Key")
        self.host.nodes["Lamp"] = {"intensity": 1.0}
        self.rig.save("one")
        report = self.rig.apply(
            {
                "version": 2,
                "lights": [_sphere("Fill", translate=[0.0, 1.0, 0.0])],
                "existing": {"Lamp": {"intensity": 5.0}},
            },
            name="two",
        )
        self.assertEqual(report["lights"], ["Fill"])
        self.assertEqual(report["notices"], [])
        self.assertEqual(self.host.nodes["Lamp"]["intensity"], 5.0)
        self.assertEqual(self.rig.applied(), ("two", False))
        self.assertTrue(self.rig.can_swap_back("LIGHT_RIG"))
        back = self.rig.swap_back()
        self.assertEqual(back["lights"], ["Key"])
        self.assertEqual(self.host.nodes["Lamp"]["intensity"], 1.0)
        self.assertEqual(self.rig.applied(), ("one", False))
        self.assertEqual(self.rig.swap_back()["lights"], ["Fill"])  # and again

    def test_swap_back_with_nothing_replaced(self):
        with self.assertRaises(LookupError):
            self.rig.swap_back()

    def test_swap_back_with_several_groups_names_them(self):
        for group in ("A", "B"):
            self.light("L" + group, group=group)
            self.rig.apply({"version": 2, "lights": []}, group=group)
        with self.assertRaisesRegex(LookupError, "A, B"):
            self.rig.swap_back()

    def test_what_a_build_says_is_reported(self):
        """A light the host cannot build is left out (``skipped``); what a
        built light's build says rides ``notices``."""

        class Saying(PureLightRigHost):
            def build_light(self, light):
                if light["name"] == "X":
                    return None, ["X: not here"]
                name, _ = super().build_light(light)
                return name, [f"{name}: built through a pending factor"]

        class Bound(LightRig):
            HOST = Saying()

        report = Bound().apply({"version": 2, "lights": [_sphere("X"), _sphere("Y")]})
        self.assertEqual(report["lights"], ["Y"])
        self.assertEqual(report["skipped"], ["X: not here"])
        self.assertEqual(report["notices"], ["Y: built through a pending factor"])

    def test_the_group_keeps_its_parent(self):
        self.light("Key")
        self.host.parents["LIGHT_RIG"] = "RIGS"
        self.rig.apply({"version": 2, "lights": []})
        self.assertEqual(self.host.parents["LIGHT_RIG"], "RIGS")

    def test_carried_sections_ride_the_record(self):
        self.rig.apply({"version": 2, "lights": [], "viewer": {"fov": 40}})
        self.assertEqual(self.rig._entry("LIGHT_RIG")["extras"]["viewer"], {"fov": 40})

    def test_a_saved_rig_keeps_its_source_with_this_hosts_read_over_it(self):
        class Bound(LightRig):
            HOST = _NamedHost()

        rig = Bound(store=self.store)
        rig.apply(
            {
                "version": 2,
                "lights": [_sphere("Key")],
                "source": {"tool": "look-match", "host": "there", "table": 0},
            }
        )
        rig.save("one")
        self.assertEqual(
            self.store.load("one")["source"],
            {"tool": "look-match", "host": "here", "version": "1.0", "table": LightFactors.VERSION},
        )


class TestCompare(_RigCase):
    def test_a_key_left_out_compares_as_usdluxs_fallback(self):
        self.host.groups["LIGHT_RIG"] = {"Key": {"name": "Key", "type": "SphereLight"}}
        target = {"version": 2, "lights": [_sphere("Key", normalize=False)]}
        self.assertEqual(self.rig.compare(target), [])  # intensity 1, normalize off
        target["lights"][0]["intensity"] = 3.0
        self.assertEqual(self.rig.compare(target), ["Key: intensity 1 -> 3"])

    def test_a_small_intensity_is_compared_relatively(self):
        """A statement's intensity is nits: the first host's point light of
        intensity 1 is 4e-4, so a change of a fifth is a change however small the number."""
        self.light("Key", intensity=4e-4)
        target = {"version": 2, "lights": [_sphere("Key", intensity=4.8e-4)]}
        self.assertEqual(len(self.rig.compare(target)), 1)
        target["lights"][0]["intensity"] = 4e-4 * (1 + 1e-7)
        self.assertEqual(self.rig.compare(target), [])

    def test_compare_counts_only_the_plugs_the_rig_overrides(self):
        self.host.nodes["Lamp"] = {"intensity": 1.0, "color": [1, 1, 1]}
        changes = self.rig.compare(
            {"version": 2, "lights": [], "existing": {"Lamp": {"intensity": 2.0}}}
        )
        self.assertEqual(changes, ["existing Lamp.intensity 1 -> 2"])

    def test_another_hosts_settings_build_nothing_here(self):
        class Bound(LightRig):
            HOST = _NamedHost()

        Bound.HOST.groups["LIGHT_RIG"] = {"Key": _sphere("Key", attrs={"here": {"a": 1}})}
        target = {
            "version": 2,
            "lights": [_sphere("Key", attrs={"here": {"a": 1}, "there": {"b": 2}})],
        }
        self.assertEqual(Bound().compare(target), [])
        target["lights"][0]["attrs"]["here"]["a"] = 2
        self.assertEqual(Bound().compare(target), ["Key: here a 1 -> 2"])

    def test_diff_reads_two_eulers_of_one_orientation_as_the_same(self):
        a = {"version": 2, "lights": [_sphere("L", rotateXYZ=[135.1, 37.41, -180])]}
        b = {"version": 2, "lights": [_sphere("L", rotateXYZ=[-44.9, 142.59, 0])]}
        self.assertEqual(LightRig.diff(a, b), [])
        c = {"version": 2, "lights": [_sphere("L", rotateXYZ=[-44.9, 142.59, 10])]}
        self.assertEqual(len(LightRig.diff(a, c)), 1)

    def test_diff_names_what_changed(self):
        a = {"version": 2, "lights": [_sphere("L1", translate=[0, 1, 0])]}
        b = {
            "version": 2,
            "lights": [
                _sphere("L1", translate=[0, 2, 0], visible=False),
                {"name": "L2", "type": "DistantLight"},
            ],
        }
        changes = LightRig.diff(a, b)
        self.assertIn("+ L2 (DistantLight)", changes)
        self.assertIn("L1: translate [0, 1, 0] -> [0, 2, 0]", changes)
        self.assertIn("L1: visible True -> False", changes)
        self.assertEqual(LightRig.diff(a, a), [])


class TestLandedOverrides(_RigCase):
    host_class = _FollowingHost

    def test_a_follower_lands_on_what_it_follows_and_yields_to_it(self):
        self.host.nodes.update({"Bridge": {}, "Mat": {}})
        landed, yielded = self.Rig.landed_overrides(
            {"existing": {}, "materials": {"Bridge": {"emission": 2}, "Mat": {"emission": 1}}}
        )
        self.assertEqual(landed, {"materials": {"Mat": {"emission": 1}}})
        self.assertEqual(len(yielded), 1)
        self.assertIn("follows Mat.emission", yielded[0])


if __name__ == "__main__":
    unittest.main()

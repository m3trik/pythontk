# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.core_utils.engines.scene_export.material_reading`` --
``MaterialReading``: a material as its reader states it (its family, its values,
each image by the channel it drives and how it reaches it), the declared shape a
statement is built from.

``fixtures/material_statements.json`` holds the statements and the record
``MaterialFamilies`` built for seven inputs across its four families before the
reading was a declared shape: building them through a reading must give the
same, byte for byte.
"""

import copy
import json
import os
import unittest

from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies

_HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(_HERE, "fixtures", "material_statements.json"), encoding="utf-8") as _fh:
    FIXTURE = json.load(_fh)


def _reading(case):
    """A fixture case as a reading."""
    reading = {
        "name": case["name"],
        "family": case["family"],
        "props": case["props"],
        "maps": [{"channel": channel, "file": image} for channel, image in case["maps"].items()],
    }
    if case["unlit"]:
        reading["unlit"] = True
    return reading


class TestNoBehaviorChange(unittest.TestCase):
    def test_the_fixture_holds_every_family(self):
        self.assertEqual({c["family"] for c in FIXTURE["cases"]}, set(MaterialFamilies.FAMILIES))

    def test_a_reading_states_what_its_parts_stated_before(self):
        for case in FIXTURE["cases"]:
            with self.subTest(case=case["case"]):
                notes = []
                self.assertEqual(MaterialFamilies.statement(_reading(case), notes=notes), case["statement"])
                self.assertEqual(notes, case["notes"])

    def test_the_older_call_states_the_same(self):
        for case in FIXTURE["cases"]:
            with self.subTest(case=case["case"]):
                notes = []
                statement = MaterialFamilies.entry(
                    case["family"], case["name"], case["props"], case["maps"], unlit=case["unlit"], notes=notes
                )
                self.assertEqual(statement, case["statement"])
                self.assertEqual(notes, case["notes"])

    def test_the_record_is_byte_for_byte(self):
        statements = [MaterialFamilies.statement(_reading(case)) for case in FIXTURE["cases"]]
        built = json.dumps(MaterialFamilies.payload(statements), indent=1, sort_keys=True)
        self.assertEqual(built, json.dumps(FIXTURE["record"], indent=1, sort_keys=True))

    def test_a_reading_is_left_as_it_was(self):
        reading = _reading(FIXTURE["cases"][0])
        before = copy.deepcopy(reading)
        MaterialFamilies.statement(reading)
        self.assertEqual(reading, before)

    def test_an_unknown_family_is_still_a_key_error(self):
        with self.assertRaises(KeyError):
            MaterialFamilies.statement({"name": "a", "family": "toon", "props": {}, "maps": []})


class TestTheShape(unittest.TestCase):
    def test_every_fixture_reading_is_valid(self):
        for case in FIXTURE["cases"]:
            with self.subTest(case=case["case"]):
                self.assertEqual(MaterialReading.check(_reading(case)), [])

    def test_a_name_and_a_family_are_required(self):
        self.assertTrue(MaterialReading.check({"family": "pbr"}))
        self.assertTrue(MaterialReading.check({"name": "a"}))

    def test_a_family_is_one_the_model_holds(self):
        self.assertTrue(MaterialReading.check({"name": "a", "family": "toon"}))

    def test_a_channel_is_one_the_registry_names(self):
        """One vocabulary: a channel is a logical channel of the map registry,
        the base ones and every lobe alike."""
        lobes = {"name": "a", "family": "pbr", "maps": [{"channel": "coat", "file": "c.png"}, {"channel": "sheenColor", "file": "s.png"}]}
        self.assertEqual(MaterialReading.check(lobes), [])
        errors = MaterialReading.check({"name": "a", "family": "pbr", "maps": [{"channel": "nonsense", "file": "x.png"}]})
        self.assertEqual(len(errors), 1)
        self.assertIn("nonsense", errors[0])

    def test_a_channel_is_driven_by_one_map(self):
        twice = {"name": "a", "family": "pbr", "maps": [{"channel": "roughness", "file": "a.png"}, {"channel": "roughness", "file": "b.png"}]}
        self.assertTrue(MaterialReading.check(twice))

    def test_a_maps_path_is_in_the_texture_readers_terms(self):
        packed = {
            "name": "a",
            "family": "pbr",
            "maps": [
                {"channel": "roughness", "file": "orm.png", "output": "g", "map_type": "ORM"},
                {"channel": "metallic", "file": "orm.png", "output": "b", "map_type": "ORM"},
                {"channel": "specularWeight", "file": "spec.png", "scale": 2.0},
                {"channel": "opacity", "file": "gloss.png", "output": "r", "scale": -1.0, "bias": 1.0},
            ],
        }
        self.assertEqual(MaterialReading.check(packed), [])
        self.assertTrue(MaterialReading.check({"name": "a", "family": "pbr", "maps": [{"channel": "roughness", "file": "x.png", "output": "luma"}]}))

    def test_what_binds_a_reading_is_part_of_the_shape(self):
        """A manifest's material entry is a reading and what binds it."""
        entry = dict(
            _reading(FIXTURE["cases"][0]),
            objects=["|group|body", "|group|lid"],
            carrier_material="ns_Painted",
            shader_type="standardSurface",
            unread=["a mix of two images into roughness"],
        )
        self.assertEqual(MaterialReading.check(entry), [])
        self.assertTrue(MaterialReading.check(dict(entry, objects="body")))

    def test_the_gltf_converters_shader_type_is_the_pbr_family(self):
        self.assertEqual(MaterialReading.family_of("gltf_pbr"), "pbr")
        self.assertEqual(MaterialReading.family_of("stingray_pbs"), "stingray_pbs")
        self.assertIsNone(MaterialReading.family_of("some_host_shader"))


class TestWhatDeliveryStates(unittest.TestCase):
    """Delivery states a map only when its path fits what glTF holds; any
    other path it leaves out, and says so."""

    def _statement(self, maps, notes=None):
        return MaterialFamilies.statement({"name": "m", "family": "pbr", "props": {}, "maps": maps}, notes=notes)

    def test_a_packed_map_read_by_gltfs_channels_is_stated(self):
        plain = self._statement([{"channel": "roughness", "file": "orm.png"}, {"channel": "metallic", "file": "orm.png"}])
        by_channel = self._statement(
            [
                {"channel": "ambientOcclusion", "file": "orm.png", "output": "r"},
                {"channel": "roughness", "file": "orm.png", "output": "g"},
                {"channel": "metallic", "file": "orm.png", "output": "b"},
            ]
        )
        self.assertEqual(by_channel["roughnessTexture"], plain["roughnessTexture"])
        self.assertEqual(by_channel["metallicTexture"], plain["metallicTexture"])
        self.assertEqual(by_channel["occlusionTexture"], "orm.png")

    def test_a_whole_image_and_its_stated_rgb_are_one(self):
        self.assertEqual(
            self._statement([{"channel": "baseColor", "file": "c.png", "output": "rgb", "scale": 1.0, "bias": 0.0}]),
            self._statement([{"channel": "baseColor", "file": "c.png"}]),
        )

    def test_an_inverted_map_is_left_out_and_said(self):
        notes = []
        statement = self._statement([{"channel": "roughness", "file": "gloss.png", "scale": -1.0, "bias": 1.0}], notes)
        self.assertNotIn("roughnessTexture", statement)
        self.assertEqual(len(notes), 1)
        self.assertIn("roughness", notes[0])
        self.assertIn("gloss.png", notes[0])

    def test_a_channel_read_from_another_component_is_left_out_and_said(self):
        notes = []
        statement = self._statement([{"channel": "roughness", "file": "orm.png", "output": "r"}], notes)
        self.assertNotIn("roughnessTexture", statement)
        self.assertEqual(len(notes), 1)

    def test_a_lobe_map_is_left_out_as_before(self):
        """A channel glTF's model has no role for was never stated: no note is new."""
        notes = []
        statement = self._statement([{"channel": "coat", "file": "coat.png"}], notes)
        self.assertEqual(notes, [])
        self.assertEqual(statement, self._statement([]))


if __name__ == "__main__":
    unittest.main()

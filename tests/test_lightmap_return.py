# !/usr/bin/python
# coding=utf-8
"""Tests for a lightmap bake's document (``ptk.LightmapReturn``): what a bake run in
another app is asked and sends home, written and read by one template.

The only I/O is real files in a temp dir.
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pythontk as ptk


def returned(**changes):
    """A return of one object, as a bake writes it."""
    sections = {
        "lighting": {
            "hdri": "",
            "sky_dome": "",
            "world_strength": 0.0,
            "imported_lights": 1,
            "emissive_materials": 0,
            "scene_light_strength": 1.0,
            "scene_light_power": {"sun": 1.0},
            "warnings": [],
        },
        "meshes": {"boxShape": {"uv_set": "Lightmap", "poly_counts": [4, 4], "num_verts": 6, "uvs": "AAAA"}},
        "objects": {
            "box": {
                "map": "C:/maps/room_Lightmap.exr",
                "mesh": "boxShape",
                "node": "|room|box",
                "rect": [0.5, 0.5, 0.0, 0.25],
                "cell": [0.5, 0.5, 0.0, 0.25],
                "extent": [0.02, 0.03],
                "size": 64,
                "packing": "atlas",
            }
        },
        "probe": {"map": "C:/maps/room_Probe.exr", "position": [0.0, 150.0, 0.0], "box": None},
    }
    sections.update(changes)
    return sections


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = ptk.TempArtifacts("test_lightmap_return", policy="scoped")
        self.path = os.path.join(self._tmp.dir_path(), "room" + ptk.LightmapReturn.SPEC.suffix)

    def tearDown(self):
        self._tmp.cleanup()


class TestTheTemplate(_Case):
    def test_the_document_is_said_once(self):
        """Its file's name, its version and its sections: a section a field."""
        spec = ptk.LightmapReturn.SPEC
        self.assertEqual(spec.key, "lightmaps")
        self.assertEqual(spec.suffix, ".lightmaps.json")
        self.assertEqual([s.name for s in spec.sections], ["request", "lighting", "meshes", "objects", "probe"])
        self.assertEqual([s.name for s in spec.sections], list(ptk.LightmapReturn._specs()))
        self.assertEqual((spec.version, spec.oldest), (5, 5))

    def test_a_request_rides_the_scene_it_is_sent_with(self):
        """The asking app's request goes on the scene it sends, as the bake's own
        document: the transfer's document of that scene holds nothing of it.
        Added: 2026-12-18"""
        scene = os.path.join(self._tmp.dir_path(), "room.ma")
        text = ptk.MaText.new()
        text.make("transform", "box")
        text.write(scene)
        ptk.HandoffManifest.build(scene={"fps": 24.0}).write(scene)
        asked = {"exclude": ["|room|box"], "claims": {"room_LM.exr": ["|room|wall"]}}
        written = ptk.Sidecar.build(ptk.LightmapReturn.SPEC, request=asked).write(scene)
        self.assertEqual(written, scene)
        read = ptk.Sidecar.read(scene, ptk.LightmapReturn.SPEC)
        self.assertEqual(read["request"], asked)
        self.assertEqual(ptk.LightmapReturn.problems(read), [])
        said = ptk.HandoffManifest.read(scene)
        self.assertEqual(sorted(k for k in said if k not in (said.VERSION_KEY, said.VERSIONS_KEY)), ["scene"])

    def test_a_return_written_is_read_whole(self):
        written = ptk.Sidecar.build(ptk.LightmapReturn.SPEC, **returned()).write(self.path)
        self.assertEqual(written, self.path, "the file a script was asked for is the one written")
        self.assertEqual(os.listdir(os.path.dirname(self.path)), [os.path.basename(self.path)])
        read = ptk.Sidecar.read(self.path, ptk.LightmapReturn.SPEC)
        self.assertIsNone(read.refused)
        self.assertFalse(read.unreadable)
        self.assertEqual({name: read[name] for name in returned()}, returned())
        self.assertEqual(ptk.LightmapReturn.problems(read), [])

    def test_a_bake_with_no_probe_says_none(self):
        document = ptk.Sidecar.build(ptk.LightmapReturn.SPEC, **returned(probe=None))
        self.assertNotIn("probe", document)
        self.assertEqual(ptk.LightmapReturn.problems(document), [])

    def test_a_return_of_another_version_is_refused_with_its_cure(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(dict(returned(), version=3), handle)
        read = ptk.Sidecar.read(self.path, ptk.LightmapReturn.SPEC)
        self.assertTrue(read.unreadable)
        self.assertFalse(read.carries("objects"), "a shape this reader does not know is never read")
        self.assertIn("version 3", read.refused)
        self.assertIn("bake again", read.refused)


class TestAWritersCheck(_Case):
    def problems(self, **changes):
        return ptk.LightmapReturn.problems(ptk.Sidecar.build(ptk.LightmapReturn.SPEC, **returned(**changes)))

    def test_an_object_with_no_map_is_named(self):
        entry = dict(returned()["objects"]["box"])
        del entry["map"]
        found = self.problems(objects={"box": entry})
        self.assertEqual(len(found), 1, found)
        self.assertIn("objects.box", found[0])
        self.assertIn("map", found[0])

    def test_a_packing_outside_the_vocabulary_is_named(self):
        entry = dict(returned()["objects"]["box"], packing="stacked")
        found = self.problems(objects={"box": entry})
        self.assertEqual(len(found), 1, found)
        self.assertIn("stacked", found[0])

    def test_a_section_nobody_declared_is_named(self):
        found = self.problems(mode="separated")
        self.assertEqual(len(found), 1, found)
        self.assertIn("mode", found[0])


if __name__ == "__main__":
    unittest.main()

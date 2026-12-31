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
import tempfile
import unittest
import warnings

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

    def test_a_name_is_of_a_node_a_map_can_pass(self):
        """A map names its nodes by what each is (``MAP_NODES``), never by a host's type.
        Added: 2026-12-20"""
        named = {"channel": "roughness", "file": "r.png", "names": {"image": "wood_tex", "placement": "wood_place", "invert": "flip"}}
        self.assertEqual(MaterialReading.check({"name": "a", "family": "pbr", "maps": [named], "group": "wood_set"}), [])
        wrong = dict(named, names={"place2dTexture": "wood_place"})
        errors = MaterialReading.check({"name": "a", "family": "pbr", "maps": [wrong]})
        self.assertEqual(len(errors), 1)
        self.assertIn("place2dTexture", errors[0])

    def test_a_group_rides_the_entry(self):
        entry = MaterialReading.entry({"name": "a", "family": "pbr", "maps": [], "props": {"roughness": 0.5}, "group": "wood_set"})
        self.assertEqual(entry["group"], "wood_set")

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
            shader_type="standardSurface",
            unread=["a mix of two images into roughness"],
        )
        self.assertEqual(MaterialReading.check(entry), [])
        self.assertTrue(MaterialReading.check(dict(entry, objects="body")))

    def test_the_gltf_converters_shader_type_is_the_pbr_family(self):
        self.assertEqual(MaterialReading.family_of("gltf_pbr"), "pbr")
        self.assertEqual(MaterialReading.family_of("stingray_pbs"), "stingray_pbs")
        self.assertIsNone(MaterialReading.family_of("some_host_shader"))


class TestTheEntry(unittest.TestCase):
    """A hand-off's material entry is the reading itself, bound to a scene."""

    READING = {
        "name": "Crate",
        "family": "pbr",
        "maps": [
            {"channel": "baseColor", "file": "C:/src/crate.png"},
            {"channel": "roughness", "file": "C:/src/pack.png", "output": "g"},
        ],
        "unread": ["emission: two images mixed into one channel"],
    }

    def test_an_entry_is_the_reading_and_what_binds_it(self):
        entry = MaterialReading.entry(
            self.READING, objects=["body", "lid"], shader_type="standardSurface"
        )
        self.assertEqual(entry["maps"], self.READING["maps"])
        self.assertEqual((entry["name"], entry["family"]), ("Crate", "pbr"))
        self.assertEqual(entry["objects"], ["body", "lid"])
        self.assertEqual(entry["shader_type"], "standardSurface")
        self.assertEqual(entry["unread"], self.READING["unread"])
        self.assertEqual(MaterialReading.check(entry), [])

    def test_the_reading_is_left_as_it_was(self):
        before = copy.deepcopy(self.READING)
        MaterialReading.entry(self.READING, files=["C:/src/crate.png"], spell=lambda file: None)
        self.assertEqual(self.READING, before)

    def test_files_are_the_images_no_map_states(self):
        """A file the reader could not place still crosses: a receiver places it by its name.
        A map's file spelled another way this platform reads as the same path is no loose file."""
        pack = "c:\\SRC\\pack.png" if os.name == "nt" else "C:/src/./pack.png"
        entry = MaterialReading.entry(
            self.READING, files=["C:/src/crate.png", "C:/src/glow_a.png", pack, "C:/src/glow_a.png"]
        )
        self.assertEqual(entry["files"], ["C:/src/glow_a.png"])
        self.assertNotIn("files", MaterialReading.entry(self.READING, files=["C:/src/crate.png"]))

    def test_each_file_is_spelled_as_the_receiver_opens_it(self):
        entry = MaterialReading.entry(self.READING, spell=lambda file: file.replace("C:/src", "D:/sent"))
        self.assertEqual([stated["file"] for stated in entry["maps"]], ["D:/sent/crate.png", "D:/sent/pack.png"])

    def test_a_map_whose_image_is_not_on_disk_names_the_file_its_source_names(self):
        """The receiving material breaks as the source's does, on the same path. A
        real scene named 43 such files and none of them crossed. Fixed: 2026-12-07."""
        entry = MaterialReading.entry(
            self.READING, spell=lambda file: None if file.endswith("pack.png") else file.replace("C:/src", "D:/sent")
        )
        self.assertEqual(
            [(stated["channel"], stated["file"]) for stated in entry["maps"]],
            [("baseColor", "D:/sent/crate.png"), ("roughness", "C:/src/pack.png")],
        )
        self.assertEqual(entry["unread"], self.READING["unread"])
        self.assertEqual(MaterialReading.check(entry), [])

    def test_a_lost_tile_set_is_named_by_its_first_tile(self):
        """As one on disk is: a receiver turns a tile into its set."""
        read = {"name": "Wall", "family": "pbr", "maps": [{"channel": "baseColor", "file": "C:/gone/wall.<UDIM>.png"}]}
        entry = MaterialReading.entry(read, spell=lambda file: None)
        self.assertEqual(entry["maps"], [{"channel": "baseColor", "file": "C:/gone/wall.1001.png"}])

    def test_a_map_with_no_file_at_all_is_left_out_and_said(self):
        read = {"name": "Made", "family": "pbr", "maps": [{"channel": "roughness"}]}
        for spell in (None, lambda file: None):
            entry = MaterialReading.entry(read, spell=spell)
            self.assertEqual(entry["maps"], [])
            self.assertEqual(entry["unread"], ["roughness: its image has no file"])

    def test_images_an_entry_states_none_of_are_said_once(self):
        """A material that holds images, none of them in its entry (no map, no
        file): one line says so, or its values would build it with no word of
        them. A stated map's own line, or any other, already says it."""
        valued = {"name": "Packed", "family": "pbr", "props": {"metallic": 0.3}, "maps": []}
        entry = MaterialReading.entry(valued, images=2)
        self.assertEqual(entry["unread"], ["its 2 image(s) are not there to open"])
        self.assertEqual(MaterialReading.check(entry), [])
        self.assertNotIn("unread", MaterialReading.entry(valued, images=0))
        self.assertNotIn("unread", MaterialReading.entry(valued))
        self.assertNotIn("unread", MaterialReading.entry(valued, files=["C:/t/a.png"], images=1))
        gone = MaterialReading.entry(dict(self.READING, unread=[]), spell=lambda file: None, images=2)
        self.assertNotIn("unread", gone)  # each is named, on disk or not
        held = MaterialReading.entry(self.READING, images=2)
        self.assertEqual(held["unread"], self.READING["unread"])

    def test_a_reading_with_nothing_read_is_still_an_entry(self):
        entry = MaterialReading.entry({"name": "Bare", "family": "pbr", "maps": []}, files=["C:/t/a_Roughness.png"])
        self.assertEqual(entry, {"name": "Bare", "family": "pbr", "maps": [], "files": ["C:/t/a_Roughness.png"]})

    def test_a_readings_values_cross_in_its_entry(self):
        props = {"base_color": [0.2, 0.4, 0.6], "roughness": 0.45, "coat_weight": 0.5}
        entry = MaterialReading.entry({"name": "Flat", "family": "pbr", "props": props, "maps": []}, objects=["Box"])
        self.assertEqual(entry, {"name": "Flat", "family": "pbr", "props": props, "maps": [], "objects": ["Box"]})
        self.assertEqual(MaterialReading.check(entry), [])


class TestTheOlderEntry(unittest.TestCase):
    """The shape hand-offs wrote before the reading, read under a notice until
    its window closes: its files, and a channel for each (``slots``) that a
    receiver used only where the file's name said no map type and no named
    file already held it. ``HandoffManifest.OLDEST`` refuses the documents
    that wrote it; a caller reading an entry of its own still reaches here."""

    def _old(self, files, slots, **more):
        return dict({"name": "Crate", "shader_type": "principled_bsdf", "fbx_material": "Crate", "objects": ["body"], "files": files, "slots": slots}, **more)

    def _read(self, files, slots, **more):
        """An entry of the older shape, read under its notice."""
        with self.assertWarns(DeprecationWarning):
            return MaterialReading.from_entry(self._old(files, slots, **more))

    def test_an_entry_of_this_shape_is_itself_copied(self):
        entry = MaterialReading.entry(TestTheEntry.READING, files=["C:/t/x.png"], objects=["body"])
        read = MaterialReading.from_entry(entry)
        self.assertEqual(read, entry)
        self.assertIsNot(read, entry)

    def test_a_slot_whose_file_names_no_type_is_a_stated_map(self):
        read = self._read(["C:/t/crate.png"], {"baseColor": "C:/t/crate.png"})
        self.assertEqual(read["maps"], [{"channel": "baseColor", "file": "C:/t/crate.png"}])
        self.assertNotIn("files", read)
        self.assertEqual(MaterialReading.check(read), [])

    def test_a_slot_whose_file_names_a_type_is_left_to_the_name(self):
        """The name stood over the slot: a packed map wired into the metallic input is still its packing."""
        read = self._read(["C:/t/Crate_MSAO.png"], {"metallic": "C:/t/Crate_MSAO.png"})
        self.assertEqual(read["maps"], [])
        self.assertEqual(read["files"], ["C:/t/Crate_MSAO.png"])

    def test_a_slot_a_named_file_already_holds_is_not_stated(self):
        read = self._read(["C:/t/Crate_BaseColor.png", "C:/t/crate.png"], {"baseColor": "C:/t/crate.png"})
        self.assertEqual(read["maps"], [])
        self.assertEqual(read["files"], ["C:/t/Crate_BaseColor.png", "C:/t/crate.png"])

    def test_what_bound_it_is_read_by_its_newer_name(self):
        read = self._read([], {}, fbx_material="Crate_fbxsafe", shader_type="gltf_pbr")
        self.assertEqual((read["family"], read["shader_type"], read["objects"]), ("pbr", "gltf_pbr", ["body"]))
        self.assertNotIn("slots", read)
        self.assertNotIn("fbx_material", read)

    def test_the_older_shape_is_read_under_a_notice_that_names_its_release(self):
        """Its window is a version the release gate holds (``Deprecation``), not a
        sentence: 0.29.0 shipped inside it (not before 2027-01-03), so it
        moved to the next minor. An entry of this shape reads with no notice."""
        with self.assertWarns(DeprecationWarning) as caught:
            MaterialReading.from_entry(self._old([], {}))
        self.assertIn("0.30.0", str(caught.warning))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            MaterialReading.from_entry(MaterialReading.entry(TestTheEntry.READING))

    def test_a_host_shaders_entry_reads_as_the_pbr_family(self):
        self.assertEqual(self._read([], {}, shader_type="StingrayPBS")["family"], "pbr")


class TestPlacement(unittest.TestCase):
    """How a receiver takes an entry: a file whose name says what the reading
    states of it goes to the engine by that name (only a name tells a packing
    a sampler hides), unless the shader builds its maps as stated; any other
    stated map is built from its path."""

    def _place(self, maps, files=()):
        return MaterialReading.placement({"name": "m", "family": "pbr", "maps": maps, "files": list(files)})

    def test_a_file_named_for_what_it_states_goes_by_name(self):
        maps = [
            {"channel": "baseColor", "file": "C:/t/Crate_BaseColor.png"},
            {"channel": "roughness", "file": "C:/t/Crate_ORM.png", "output": "g"},
            {"channel": "metallic", "file": "C:/t/Crate_ORM.png", "output": "b"},
            {"channel": "normal", "file": "C:/t/Crate_Normal_DirectX.png"},
            {"channel": "bump", "file": "C:/t/Crate_Height.png"},
        ]
        placed = self._place(maps)
        self.assertEqual(
            placed["named"],
            ["C:/t/Crate_BaseColor.png", "C:/t/Crate_ORM.png", "C:/t/Crate_Normal_DirectX.png", "C:/t/Crate_Height.png"],
        )
        self.assertEqual(placed["stated"], [])

    def test_a_scalar_read_whole_or_from_red_is_one_read(self):
        """A host that feeds a scalar from an image's red states a gray map whole."""
        for read in ({}, {"output": "r"}, {"output": "rgb"}):
            placed = self._place([dict({"channel": "roughness", "file": "C:/t/Crate_Roughness.png"}, **read)])
            self.assertEqual(placed["named"], ["C:/t/Crate_Roughness.png"], read)

    def test_a_packed_name_may_say_more_than_the_reading_states(self):
        """A sampler that takes the whole packed image: its reader sees one channel."""
        placed = self._place([{"channel": "metallic", "file": "C:/t/Crate_MSAO.png"}])
        self.assertEqual((placed["named"], placed["stated"]), (["C:/t/Crate_MSAO.png"], []))

    def test_a_gloss_map_goes_by_name_only_where_it_is_stated_inverted(self):
        inverted = {"channel": "roughness", "file": "C:/t/Crate_Glossiness.png", "scale": -1.0, "bias": 1.0}
        self.assertEqual(self._place([inverted])["named"], ["C:/t/Crate_Glossiness.png"])
        plain = {"channel": "roughness", "file": "C:/t/Crate_Glossiness.png"}
        self.assertEqual(self._place([plain]), {"named": [], "stated": [plain], "left": []})

    def test_a_file_whose_name_says_nothing_is_built_as_stated(self):
        maps = [
            {"channel": "baseColor", "file": "C:/t/crate.png"},
            {"channel": "roughness", "file": "C:/t/pack.png", "output": "g", "scale": -1.0, "bias": 1.0},
        ]
        self.assertEqual(self._place(maps), {"named": [], "stated": maps, "left": []})

    def test_a_file_whose_name_says_otherwise_is_built_as_stated(self):
        wrong_channel = [{"channel": "metallic", "file": "C:/t/Crate_Roughness.png"}]
        self.assertEqual(self._place(wrong_channel)["stated"], wrong_channel)
        wrong_component = [
            {"channel": "roughness", "file": "C:/t/Crate_ORM.png", "output": "g"},
            {"channel": "metallic", "file": "C:/t/Crate_ORM.png", "output": "r"},
        ]
        placed = self._place(wrong_component)
        self.assertEqual((placed["named"], placed["stated"]), ([], wrong_component))

    def test_a_file_no_map_states_goes_by_name(self):
        placed = self._place([{"channel": "baseColor", "file": "C:/t/crate.png"}], ["C:/t/Crate_Emissive.png", "C:/t/notes.png"])
        self.assertEqual(placed["named"], ["C:/t/Crate_Emissive.png", "C:/t/notes.png"])
        self.assertEqual(placed["left"], [])

    def test_a_file_no_map_states_never_takes_a_channel_a_map_drives(self):
        """An image left unwired in the source graph, named for a channel another image is stated on."""
        maps = [{"channel": "roughness", "file": "C:/t/Crate_ORM.png", "output": "g"}]
        placed = self._place(maps, ["C:/t/Crate_Roughness.png", "C:/t/Crate_Emissive.png"])
        self.assertEqual(placed["named"], ["C:/t/Crate_ORM.png", "C:/t/Crate_Emissive.png"])
        self.assertEqual(placed["left"], ["C:/t/Crate_Roughness.png"])

    def test_a_file_the_shader_builds_as_stated_needs_no_name(self):
        """A shader that takes any read of an image through nodes: its engine
        prepares nothing for it, so the file is used where it lives."""
        maps = [
            {"channel": "baseColor", "file": "C:/t/Crate_BaseColor.png"},
            {"channel": "roughness", "file": "C:/t/Crate_Glossiness.png", "scale": -1.0, "bias": 1.0},
            {"channel": "normal", "file": "C:/t/Crate_Normal_DirectX.png"},
        ]
        entry = {"name": "m", "family": "pbr", "maps": maps, "files": ["C:/t/Crate_Emissive.png"]}
        placed = MaterialReading.placement(entry, built=lambda stated: True)
        self.assertEqual(placed, {"named": ["C:/t/Crate_Emissive.png"], "stated": maps, "left": []})
        asked = []
        MaterialReading.placement(entry, built=lambda stated: asked.append(stated) or True)
        self.assertEqual(asked, maps, "asked of each map, as the entry states it")

    def test_a_file_with_a_map_the_shader_does_not_build_goes_by_name_whole(self):
        """A packed image one of whose maps the shader has no input for: the
        engine takes the file by its name, every map of it."""
        packed = [
            {"channel": "ambientOcclusion", "file": "C:/t/Crate_ORM.png", "output": "r"},
            {"channel": "roughness", "file": "C:/t/Crate_ORM.png", "output": "g"},
            {"channel": "metallic", "file": "C:/t/Crate_ORM.png", "output": "b"},
        ]
        color = {"channel": "baseColor", "file": "C:/t/Crate_BaseColor.png"}
        placed = MaterialReading.placement(
            {"name": "m", "family": "pbr", "maps": [color] + packed},
            built=lambda stated: stated["channel"] != "ambientOcclusion",
        )
        self.assertEqual(placed, {"named": ["C:/t/Crate_ORM.png"], "stated": [color], "left": []})

    def test_a_name_that_tells_a_component_a_plain_read_hides_keeps_the_file(self):
        """A host that feeds every scalar from an image's red states a packed
        map's red as the whole image: only the name tells the component, so
        the engine takes the file by it, whatever the shader builds."""
        plain = [{"channel": "metallic", "file": "C:/t/Crate_MSAO.png"}]
        placed = MaterialReading.placement({"name": "m", "family": "pbr", "maps": plain}, built=lambda stated: True)
        self.assertEqual((placed["named"], placed["stated"]), (["C:/t/Crate_MSAO.png"], []))
        split = [{"channel": "metallic", "file": "C:/t/Crate_MSAO.png", "output": "r"}]
        placed = MaterialReading.placement({"name": "m", "family": "pbr", "maps": split}, built=lambda stated: True)
        self.assertEqual((placed["named"], placed["stated"]), ([], split))

    def test_a_packed_file_is_built_as_stated_though_its_name_says_more(self):
        """A glTF's roughness and metal in one image: the name (ORM) also says
        occlusion in red, which nothing states, so nothing reads it."""
        maps = [
            {"channel": "roughness", "file": "C:/t/Crate_ORM.png", "output": "g"},
            {"channel": "metallic", "file": "C:/t/Crate_ORM.png", "output": "b"},
        ]
        placed = MaterialReading.placement({"name": "m", "family": "pbr", "maps": maps}, built=lambda stated: True)
        self.assertEqual(placed, {"named": [], "stated": maps, "left": []})

    def test_a_map_no_name_places_is_built_as_stated_whatever_the_shader_builds(self):
        maps = [{"channel": "roughness", "file": "C:/t/pack.png", "output": "g"}]
        placed = MaterialReading.placement({"name": "m", "family": "pbr", "maps": maps}, built=lambda stated: False)
        self.assertEqual(placed, {"named": [], "stated": maps, "left": []})

    def test_the_older_shape_is_placed_as_it_was(self):
        old = {
            "name": "Crate",
            "shader_type": "host_shader",  # a host's own type: no family
            "fbx_material": "Crate",
            "objects": [],
            "files": ["C:/t/Crate_Normal.png", "C:/t/crate.png"],
            "slots": {"normal": "C:/t/Crate_Normal.png", "baseColor": "C:/t/crate.png"},
        }
        with self.assertWarns(DeprecationWarning):
            placed = MaterialReading.placement(old)
        self.assertEqual(placed["named"], ["C:/t/Crate_Normal.png"])
        self.assertEqual(placed["stated"], [{"channel": "baseColor", "file": "C:/t/crate.png"}])


class TestNamedMaps(unittest.TestCase):
    """The maps file names tell, for a receiver that builds maps from their
    images as they are. Added: 2026-12-07"""

    def test_a_name_is_read_as_a_reading_states_a_map(self):
        inverted = {"scale": -1.0, "bias": 1.0}
        self.assertEqual(
            MaterialReading.named_maps(["a_color.tga", "a_MSAO.png", "a_Normal_OpenGL.png", "a_notes.png"]),
            [
                {"channel": "baseColor", "file": "a_color.tga"},
                {"channel": "metallic", "file": "a_MSAO.png", "output": "r"},
                {"channel": "ambientOcclusion", "file": "a_MSAO.png", "output": "g"},
                {"channel": "roughness", "file": "a_MSAO.png", "output": "a", **inverted},
                {"channel": "normal", "file": "a_Normal_OpenGL.png"},
            ],
        )
        self.assertEqual(MaterialReading.named_maps([]), [])

    def test_the_set_is_reduced_and_nothing_is_written(self):
        """Two packings and a separate map of one channel: one file drives each."""
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            files = [os.path.join(folder, f) for f in ("a_ORM.png", "a_MSAO.png", "a_Roughness.png", "a_AO.png")]
            for file in files:
                Image.new("RGBA", (4, 4), (10, 20, 30, 40)).save(file)
            maps = MaterialReading.named_maps(files)
            self.assertEqual(len({m["file"] for m in maps}), 1, maps)
            self.assertEqual({m["channel"] for m in maps}, {"metallic", "roughness", "ambientOcclusion"})
            self.assertEqual(sorted(os.listdir(folder)), sorted(map(os.path.basename, files)))


class TestPlan(unittest.TestCase):
    """What a receiver builds of an entry, and what it says, decided once for both hosts."""

    COLOR = {"channel": "baseColor", "file": "/tex/wall_BaseColor.png"}
    ROUGH = {"channel": "roughness", "file": "/tex/wall_Roughness.png"}

    def _plan(self, maps=(), files=(), props=None, on_disk=None, **options):
        entry = {"name": "wall", "family": "pbr", "maps": list(maps), "files": list(files)}
        if props:
            entry["props"] = props
        placed = MaterialReading.placement(entry, built=options.pop("built", None))
        on_disk = set(m["file"] for m in maps) | set(files) if on_disk is None else set(on_disk)
        return MaterialReading.plan(entry, placed, exists=on_disk.__contains__, **options)

    def test_named_files_on_disk_go_to_the_engine(self):
        plan = self._plan(maps=[self.COLOR, self.ROUGH])
        self.assertEqual(plan["files"], [self.COLOR["file"], self.ROUGH["file"]])
        self.assertEqual(plan["maps"], [])
        self.assertTrue(plan["builds"])
        self.assertEqual(plan["said"], [])

    def test_a_receiver_that_prepares_nothing_builds_each_named_map(self):
        plan = self._plan(maps=[self.COLOR, self.ROUGH], prepared=False)
        self.assertEqual(plan["files"], [])
        self.assertEqual([m["channel"] for m in plan["maps"]], ["baseColor", "roughness"])

    def test_a_map_built_as_its_name_tells_it_keeps_the_names_it_stated(self):
        named = dict(self.ROUGH, names={"image": "wall_rough_tex", "placement": "wall_tiled"})
        plan = self._plan(maps=[self.COLOR, named], prepared=False)
        self.assertEqual(
            [m.get("names") for m in plan["maps"]], [None, {"image": "wall_rough_tex", "placement": "wall_tiled"}]
        )

    def test_a_lost_image_is_built_as_its_name_tells_it_and_said(self):
        plan = self._plan(maps=[self.COLOR, self.ROUGH], on_disk=[self.COLOR["file"]])
        self.assertEqual(plan["files"], [self.COLOR["file"]])
        self.assertEqual([m["file"] for m in plan["maps"]], [self.ROUGH["file"]])
        self.assertEqual(
            plan["said"],
            [("warning", "1 texture file(s) not on disk, e.g. /tex/wall_Roughness.png -- the material names it all the same.")],
        )

    def test_a_bake_leaves_out_occlusion_and_every_lost_image(self):
        occlusion = {"channel": "ambientOcclusion", "file": "/tex/wall_AO.png"}
        plan = self._plan(
            maps=[self.COLOR, self.ROUGH, occlusion], built=lambda stated: True,
            on_disk=[self.COLOR["file"], occlusion["file"]], ambient_occlusion=False,
        )
        self.assertEqual([m["channel"] for m in plan["maps"]], ["baseColor"])
        self.assertEqual(plan["said"], [("warning", "1 texture file(s) not on disk, e.g. /tex/wall_Roughness.png -- left out.")])

    def test_nothing_to_build_is_said_with_its_reason(self):
        lost = self._plan(maps=[self.COLOR], on_disk=[], ambient_occlusion=False, built=lambda stated: True)
        self.assertFalse(lost["builds"])
        self.assertEqual(
            lost["said"],
            [("warning", "manifest texture file(s) missing on disk, e.g. /tex/wall_BaseColor.png -- material stays untextured.")],
        )
        bare = self._plan(unresolved="the images may need relinking.")
        self.assertFalse(bare["builds"])
        self.assertEqual(
            bare["said"],
            [("warning", "no texture paths resolved during conversion -- the images may need relinking. Material stays untextured.")],
        )

    def test_a_material_of_values_alone_builds_and_warns_of_nothing(self):
        plan = self._plan(props={"baseColor": [1, 0, 0]})
        self.assertTrue(plan["builds"])
        self.assertEqual(plan["props"], {"baseColor": [1, 0, 0]})
        self.assertEqual(plan["said"], [])


class TestATileSet(unittest.TestCase):
    """glTF holds one image per map: a delivery states one tile of a tiled
    image, and says so."""

    def test_a_tile_set_is_stated_by_one_tile_and_said(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            for tile in (1002, 1003):
                open(os.path.join(folder, f"wall.{tile}.png"), "wb").close()
            notes = []
            statement = MaterialFamilies.statement(
                {
                    "name": "m",
                    "family": "pbr",
                    "maps": [{"channel": "baseColor", "file": os.path.join(folder, "wall.<UDIM>.png")}],
                },
                notes=notes,
            )
        self.assertEqual(statement["baseColorTexture"], "wall.1002.png")
        self.assertEqual(os.path.basename(statement["sources"]["wall.1002.png"]), "wall.1002.png")
        self.assertEqual(len(notes), 1)
        self.assertIn("wall.<UDIM>.png", notes[0])
        self.assertIn("wall.1002.png", notes[0])

    def test_a_set_with_no_tile_on_disk_is_stated_by_its_first_tiles_name(self):
        statement = MaterialFamilies.statement(
            {"name": "m", "family": "pbr", "maps": [{"channel": "baseColor", "file": "wall.<UDIM>.png"}]}
        )
        self.assertEqual(statement["baseColorTexture"], "wall.1001.png")

    def test_a_plain_file_is_stated_as_it_is(self):
        notes = []
        statement = MaterialFamilies.statement(
            {"name": "m", "family": "pbr", "maps": [{"channel": "baseColor", "file": "wall.png"}]}, notes=notes
        )
        self.assertEqual(statement["baseColorTexture"], "wall.png")
        self.assertEqual(notes, [])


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

    def test_a_whole_image_states_no_read(self):
        """So a statement of whole images is the one it always was."""
        statement = self._statement(
            [
                {"channel": "roughness", "file": "r.png"},
                {"channel": "metallic", "file": "m.png", "output": "rgb", "scale": 1.0, "bias": 0.0},
            ]
        )
        self.assertNotIn("reads", statement)

    def test_a_packed_roles_map_is_stated_with_the_read_its_reading_states(self):
        """Roughness, metal and occlusion are packed into a generated image, so
        the pack reads each as the graph does: any component, inverted or not."""
        notes = []
        statement = self._statement(
            [
                {"channel": "roughness", "file": "gloss.png", "output": "r", "scale": -1.0, "bias": 1.0},
                {"channel": "metallic", "file": "mask.png", "output": "a"},
                {"channel": "ambientOcclusion", "file": "ao.png"},
            ],
            notes,
        )
        self.assertEqual(notes, [])
        self.assertEqual(statement["roughnessTexture"], "gloss.png")
        self.assertEqual(statement["metallicTexture"], "mask.png")
        self.assertEqual(statement["occlusionTexture"], "ao.png")
        self.assertEqual(
            statement["reads"],
            {"roughness": {"output": "r", "scale": -1.0, "bias": 1.0}, "metallic": {"output": "a"}},
        )

    def test_a_read_goes_with_its_map(self):
        """A map a family does not state takes its read with it."""
        statement = MaterialFamilies.statement(
            {
                "name": "m",
                "family": "unlit",
                "props": {},
                "maps": [{"channel": "roughness", "file": "gloss.png", "output": "g"}],
            }
        )
        self.assertNotIn("roughnessTexture", statement)
        self.assertNotIn("reads", statement)

    def test_an_inverted_color_map_is_left_out_and_said(self):
        notes = []
        statement = self._statement([{"channel": "emission", "file": "glow.png", "scale": -1.0, "bias": 1.0}], notes)
        self.assertNotIn("emissiveTexture", statement)
        self.assertEqual(len(notes), 1)
        self.assertIn("emission", notes[0])
        self.assertIn("glow.png", notes[0])

    def test_a_color_role_read_from_one_component_is_left_out_and_said(self):
        notes = []
        statement = self._statement([{"channel": "baseColor", "file": "orm.png", "output": "r"}], notes)
        self.assertNotIn("baseColorTexture", statement)
        self.assertNotIn("reads", statement)
        self.assertEqual(len(notes), 1)

    def test_a_lobe_map_is_left_out_as_before(self):
        """A channel glTF's model has no role for was never stated: no note is new."""
        notes = []
        statement = self._statement([{"channel": "coat", "file": "coat.png"}], notes)
        self.assertEqual(notes, [])
        self.assertEqual(statement, self._statement([]))


class TestWhatPlays(unittest.TestCase):
    """What of a reading a scene moves, told at each frame. Added: 2026-12-22"""

    BELT = {"channel": "baseColor", "file": "C:/t/belt.png", "uv": {"offset": [0.25, 0.0]}, "tint": {"scale": [1.0, 0.5, 0.25]}}

    def test_a_tint_is_whole_and_a_point_turned_about_is_named(self):
        gray = {"channel": "roughness", "file": "C:/t/belt.png", "uv": {"rotation": 30.0, "about": [0.5, 0.5]}, "tint": {"bias": [0.1]}}
        playing = MaterialReading.playing({"maps": [self.BELT, gray]})
        self.assertEqual(playing["tint"], {"baseColor": {"scale": [1.0, 0.5, 0.25], "bias": [0.0] * 3}, "roughness": {"scale": [1.0], "bias": [0.1]}})
        self.assertNotIn("about", playing["uv"]["baseColor"])
        self.assertEqual(playing["uv"]["roughness"]["about"], [0.5, 0.5])
        self.assertNotIn("tint", MaterialReading.playing({"maps": [{"channel": "baseColor", "file": "C:/t/belt.png"}]}))

    def test_what_moves_is_named_by_its_word(self):
        there = {**self.BELT, "uv": {"offset": [0.75, 0.0], "rotation": 10.0}, "tint": {"scale": [1.0, 0.5, 0.5]}}
        plays = [MaterialReading.playing({"maps": [stated]}) for stated in (self.BELT, self.BELT, there)]
        self.assertEqual(MaterialReading.moved(plays), {"baseColor": {"offset.x", "rotation"}})
        self.assertEqual(MaterialReading.moved(plays, "tint"), {"baseColor": {"scale.z"}})
        self.assertEqual((MaterialReading.moved(plays[:2]), MaterialReading.moved([])), ({}, {}))

    def test_a_map_that_shares_a_placement_names_a_channel(self):
        reading = lambda channel: {"name": "m", "family": "pbr", "maps": [{**self.BELT, "uv": {"shares": channel}}]}  # noqa: E731
        self.assertEqual(MaterialReading.check(reading("roughness")), [])
        self.assertTrue(MaterialReading.check(reading("belt")))


if __name__ == "__main__":
    unittest.main()

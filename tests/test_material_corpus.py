# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.core_utils.engines.scene_export.material_corpus`` --
``MaterialCorpus``: the shading-graph cases every reader of a shading network
is held to, as host-free data, and the one rule that judges what a reader
stated against a case."""

import os
import shutil
import struct
import unittest

import pythontk as ptk
from pythontk.core_utils.engines.scene_export.material_corpus import MaterialCorpus
from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading

_HERE = os.path.dirname(os.path.abspath(__file__))


class TestTheCorpus(unittest.TestCase):
    def test_the_root_registers_it(self):
        self.assertIs(ptk.MaterialCorpus, MaterialCorpus)

    def test_it_states_nothing_wrong_of_itself(self):
        self.assertEqual(MaterialCorpus.problems(), [])

    def test_every_case_the_design_names_is_there(self):
        names = set(MaterialCorpus.names())
        for wanted in (
            "whole_image", "packed_by_channel", "bump", "normal_map", "inverted", "mixed",
            "tiled", "in_a_group", "packed_in_the_file", "lobe", "tinted", "through_a_pass",
        ):
            self.assertIn(wanted, names)

    def test_a_cases_expectation_is_a_valid_reading(self):
        for case in MaterialCorpus.CASES:
            with self.subTest(case=case["name"]):
                reading = {"name": case["name"], "family": "pbr", "maps": list(case["expect"])}
                self.assertEqual(MaterialReading.check(reading), [])

    def test_a_case_an_app_cannot_build_is_left_out_for_it(self):
        plain = MaterialCorpus.names(features=())
        self.assertNotIn("in_a_group", plain)
        self.assertNotIn("packed_in_the_file", plain)
        self.assertIn("in_a_group", MaterialCorpus.names(features=("group", "packed", "tiles")))
        self.assertNotIn("another_component", plain)
        self.assertEqual(MaterialCorpus.names(features=MaterialCorpus.FEATURES), MaterialCorpus.names())
        self.assertIn("whole_image", plain)

    def test_a_broken_case_is_named(self):
        broken = dict(MaterialCorpus.case("whole_image"), links=[("ghost", "rgb", "surface", "baseColor")])
        self.assertTrue(MaterialCorpus.problems([broken]))


class TestImages(unittest.TestCase):
    def setUp(self):
        self.out = os.path.join(_HERE, "temp_tests", "material_corpus")
        shutil.rmtree(self.out, ignore_errors=True)
        self.addCleanup(shutil.rmtree, self.out, True)

    def test_every_image_a_case_names_is_written_as_a_png(self):
        written = MaterialCorpus.write_images(MaterialCorpus.case("packed_by_channel"), self.out)
        self.assertEqual(list(written), ["T_Packed_ORM.png"])
        with open(written["T_Packed_ORM.png"], "rb") as fh:
            data = fh.read()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(struct.unpack(">II", data[16:24]), (4, 4))

    def test_a_tiled_image_is_a_file_per_tile(self):
        written = MaterialCorpus.write_images(MaterialCorpus.case("tiled"), self.out)
        self.assertEqual(sorted(os.path.basename(p) for p in written.values()), ["T_Tiled.1001.png", "T_Tiled.1002.png"])
        self.assertEqual(sorted(written), ["T_Tiled.1001.png", "T_Tiled.1002.png"])


class TestVerdict(unittest.TestCase):
    """One rule for every runner: what a reader stated, held to the case."""

    def test_every_map_stated_reads(self):
        case = MaterialCorpus.case("packed_by_channel")
        stated = {"roughness": "C:/x/T_Packed_ORM.png", "metallic": "c:\\x\\t_packed_orm.PNG"}
        self.assertEqual(MaterialCorpus.verdict(case, stated)["result"], "reads")

    def test_some_stated_is_partly_and_names_what_is_missing(self):
        verdict = MaterialCorpus.verdict(MaterialCorpus.case("packed_by_channel"), {"roughness": "T_Packed_ORM.png"})
        self.assertEqual((verdict["result"], verdict["missing"]), ("partly", ["metallic"]))

    def test_none_stated_is_nothing(self):
        self.assertEqual(MaterialCorpus.verdict(MaterialCorpus.case("whole_image"), {})["result"], "nothing")

    def test_another_file_or_an_unexpected_channel_is_wrong(self):
        case = MaterialCorpus.case("whole_image")
        self.assertEqual(MaterialCorpus.verdict(case, {"baseColor": "other.png"})["result"], "wrong")
        extra = MaterialCorpus.verdict(case, {"baseColor": "T_BaseColor.png", "roughness": "T_BaseColor.png"})
        self.assertEqual((extra["result"], extra["extra"]), ("wrong", ["roughness"]))

    def test_a_case_with_nothing_to_state_reads_when_nothing_is_stated(self):
        case = MaterialCorpus.case("mixed")
        self.assertEqual(MaterialCorpus.verdict(case, {})["result"], "reads")
        self.assertEqual(MaterialCorpus.verdict(case, {"baseColor": "T_MixA.png"})["result"], "wrong")

    def test_a_first_tile_for_a_tiled_image_is_named_as_such(self):
        verdict = MaterialCorpus.verdict(MaterialCorpus.case("tiled"), {"baseColor": "T_Tiled.1001.png"})
        self.assertEqual(verdict["result"], "one tile")
        self.assertEqual(MaterialCorpus.verdict(MaterialCorpus.case("tiled"), {"baseColor": "T_Tiled.<UDIM>.png"})["result"], "reads")

    def test_a_readings_maps_are_held_to_each_maps_path_too(self):
        case = MaterialCorpus.case("packed_by_channel")
        maps = [
            {"channel": "roughness", "file": "C:/x/T_Packed_ORM.png", "output": "g"},
            {"channel": "metallic", "file": "C:/x/T_Packed_ORM.png", "output": "b"},
        ]
        self.assertEqual(MaterialCorpus.verdict(case, maps), {"result": "reads", "missing": [], "wrong": [], "extra": [], "path": []})
        maps[1]["output"] = "r"
        verdict = MaterialCorpus.verdict(case, maps)
        self.assertEqual((verdict["result"], verdict["path"]), ("wrong", ["metallic"]))

    def test_an_inversion_is_part_of_a_maps_path(self):
        case = MaterialCorpus.case("inverted")
        plain = [{"channel": "roughness", "file": "T_Gloss.png"}]
        self.assertEqual(MaterialCorpus.verdict(case, plain)["path"], ["roughness"])
        self.assertEqual(MaterialCorpus.verdict(case, [dict(plain[0], scale=-1.0, bias=1.0)])["result"], "reads")

    def test_a_channel_to_file_statement_says_nothing_of_paths(self):
        verdict = MaterialCorpus.verdict(MaterialCorpus.case("inverted"), {"roughness": "T_Gloss.png"})
        self.assertEqual((verdict["result"], verdict["path"]), ("reads", []))


if __name__ == "__main__":
    unittest.main()

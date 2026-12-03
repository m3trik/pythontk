# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.core_utils.engines.scene_export.material_walk`` --
``MaterialWalk``: a material's graph, as data, read into a ``MaterialReading``.
The corpus's cases are graphs in that form, so each is the walk's own test, with
no host running."""

import copy
import unittest

import pythontk as ptk
from pythontk.core_utils.engines.scene_export.material_corpus import MaterialCorpus
from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.scene_export.material_walk import MaterialWalk


def _graph(case):
    return {"nodes": case["nodes"], "links": case["links"]}


class TestTheCorpus(unittest.TestCase):
    def test_the_root_registers_it(self):
        self.assertIs(ptk.MaterialWalk, MaterialWalk)

    def test_every_case_reads_as_the_corpus_says(self):
        for case in MaterialCorpus.CASES:
            with self.subTest(case=case["name"]):
                reading = MaterialWalk.read(_graph(case), name=case["name"])
                self.assertEqual(reading["maps"], case["expect"])
                for channel in case["unread"]:
                    self.assertTrue(any(channel in sentence for sentence in reading.get("unread", [])), reading)
                if not case["unread"]:
                    self.assertNotIn("unread", reading)

    def test_every_reading_is_a_valid_one(self):
        for case in MaterialCorpus.CASES:
            with self.subTest(case=case["name"]):
                self.assertEqual(MaterialReading.check(MaterialWalk.read(_graph(case), name=case["name"])), [])

    def test_the_graph_is_left_as_it_was(self):
        graph = _graph(MaterialCorpus.case("packed_by_channel"))
        before = copy.deepcopy(graph)
        MaterialWalk.read(graph, name="m")
        self.assertEqual(graph, before)


class TestPaths(unittest.TestCase):
    """How a file reaches its channel, read off the graph."""

    def _read(self, nodes, links):
        nodes = [{"id": i, "kind": kind, **extra} for i, kind, extra in nodes] + [{"id": "surface", "kind": "shader"}]
        return MaterialWalk.read({"nodes": nodes, "links": links}, name="m")

    def test_two_inverts_are_no_inversion(self):
        reading = self._read(
            [("tex", "image", {"file": "g.png"}), ("a", "invert", {}), ("b", "invert", {})],
            [("tex", "rgb", "a", "in"), ("a", "out", "b", "in"), ("b", "out", "surface", "roughness")],
        )
        self.assertEqual(reading["maps"], [{"channel": "roughness", "file": "g.png"}])

    def test_an_inverted_component_keeps_both(self):
        reading = self._read(
            [("tex", "image", {"file": "p.png"}), ("split", "separate", {}), ("inv", "invert", {})],
            [("tex", "rgb", "split", "in"), ("split", "g", "inv", "in"), ("inv", "out", "surface", "roughness")],
        )
        self.assertEqual(reading["maps"], [{"channel": "roughness", "file": "p.png", "output": "g", "scale": -1.0, "bias": 1.0}])

    def test_a_height_map_through_a_bump_is_never_the_normal(self):
        reading = self._read(
            [("tex", "image", {"file": "h.png"}), ("bmp", "bump", {})],
            [("tex", "rgb", "bmp", "in"), ("bmp", "out", "surface", "normal")],
        )
        self.assertEqual([m["channel"] for m in reading["maps"]], ["bump"])

    def test_a_normal_map_into_a_bumps_normal_input_is_not_read_as_height(self):
        """Only what feeds a bump's height is its height map."""
        reading = self._read(
            [("tex", "image", {"file": "n.png"}), ("nrm", "normal_map", {}), ("bmp", "bump", {})],
            [("tex", "rgb", "nrm", "in"), ("nrm", "out", "bmp", "normal"), ("bmp", "out", "surface", "normal")],
        )
        self.assertEqual(reading["maps"], [{"channel": "normal", "file": "n.png"}])

    def test_a_node_of_a_kind_the_walk_does_not_know_is_unread(self):
        reading = self._read(
            [("tex", "image", {"file": "c.png"}), ("odd", "other", {})],
            [("tex", "rgb", "odd", "in"), ("odd", "out", "surface", "baseColor")],
        )
        self.assertEqual(reading["maps"], [])
        self.assertEqual(len(reading["unread"]), 1)
        self.assertIn("baseColor", reading["unread"][0])

    def test_an_input_nothing_feeds_states_nothing(self):
        reading = self._read([("inv", "invert", {})], [("inv", "out", "surface", "roughness")])
        self.assertEqual(reading["maps"], [])
        self.assertIn("roughness", reading["unread"][0])

    def test_a_loop_ends(self):
        reading = self._read(
            [("a", "invert", {}), ("b", "invert", {})],
            [("a", "out", "b", "in"), ("b", "out", "a", "in"), ("b", "out", "surface", "roughness")],
        )
        self.assertEqual(reading["maps"], [])

    def test_the_name_family_and_values_ride_the_reading(self):
        case = MaterialCorpus.case("whole_image")
        reading = MaterialWalk.read(_graph(case), name="Painted", family="stingray_pbs", props={"roughness": 0.3})
        self.assertEqual((reading["name"], reading["family"], reading["props"]), ("Painted", "stingray_pbs", {"roughness": 0.3}))


class TestIntoAStatement(unittest.TestCase):
    """The walk's reading through the delivery reducer: what a delivery states."""

    def _statement(self, name):
        notes = []
        reading = MaterialWalk.read(_graph(MaterialCorpus.case(name)), name=name)
        return ptk.MaterialFamilies.statement(reading, notes=notes), notes

    def test_a_bump_is_no_normal_map_of_a_delivery(self):
        statement, _ = self._statement("bump")
        self.assertNotIn("normalTexture", statement)

    def test_a_packed_map_by_channel_is_stated(self):
        statement, _ = self._statement("packed_by_channel")
        self.assertEqual((statement["roughnessTexture"], statement["metallicTexture"]), ("T_Packed_ORM.png",) * 2)

    def test_an_inverted_map_is_left_out_and_said(self):
        statement, notes = self._statement("inverted")
        self.assertNotIn("roughnessTexture", statement)
        self.assertEqual(len(notes), 1)


if __name__ == "__main__":
    unittest.main()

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

    def test_a_name_a_person_gave_on_the_way_rides_the_map(self):
        """A node's own name, where its host states one (a name a person gave), is the
        map's, under what the node is: a returned material's ``file`` and
        ``place2dTexture`` came back under the writer's names. The nearest of a kind
        to the channel that states one names that kind. Added: 2026-12-20"""
        reading = self._read(
            [
                ("tex", "image", {"file": "g.png", "name": "wood_tex", "placement": "wood_place"}),
                ("a", "invert", {"name": "flip"}),
                ("b", "invert", {}),
            ],
            [("tex", "rgb", "a", "in"), ("a", "out", "b", "in"), ("b", "out", "surface", "roughness")],
        )
        named = {"image": "wood_tex", "placement": "wood_place", "invert": "flip"}
        self.assertEqual(reading["maps"], [{"channel": "roughness", "file": "g.png", "names": named}])

    def test_a_capture_hands_on_each_name_it_states(self):
        """A host states a name on a node of its capture, and a placement's on its image."""
        table = {
            "Shader": {"kind": "shader", "inputs": {"Color": "baseColor"}},
            "Image": {"kind": "image", "outputs": {"Color": "rgb"}},
            "Dot": {"kind": "pass", "inputs": {"In": "in"}, "outputs": {"Out": "out"}},
        }
        document = {
            "nodes": [
                {"id": "bsdf", "type": "Shader"},
                {"id": "n1", "type": "Image", "name": "wood_tex", "image": {"file": "c.png", "placement": "wood_place"}},
                {"id": "n2", "type": "Dot", "name": "a reroute is no kind a map names"},
            ],
            "links": [
                {"source": "n1", "output": "Color", "target": "n2", "input": "In"},
                {"source": "n2", "output": "Out", "target": "bsdf", "input": "Color"},
            ],
        }
        reading = MaterialWalk.read(MaterialWalk.graph(document, table), name="m")
        named = {"image": "wood_tex", "placement": "wood_place"}
        self.assertEqual(reading["maps"], [{"channel": "baseColor", "file": "c.png", "names": named}])
        self.assertEqual(ptk.MaterialReading.check(reading), [])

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

    _UNDER = [("hgt", "rgb", "bmp", "in"), ("tex", "rgb", "nrm", "in"), ("nrm", "out", "bmp", "normal")]

    def test_a_bump_over_a_normal_map_states_both(self):
        """The normal a bump perturbs is still the material's normal map."""
        reading = self._read(
            [("hgt", "image", {"file": "h.png"}), ("tex", "image", {"file": "n.png"}), ("nrm", "normal_map", {}), ("bmp", "bump", {})],
            self._UNDER + [("bmp", "out", "surface", "normal")],
        )
        self.assertEqual(reading["maps"], [{"channel": "bump", "file": "h.png"}, {"channel": "normal", "file": "n.png"}])
        self.assertNotIn("unread", reading)

    def test_the_normal_under_a_bump_is_stated_where_its_height_map_is_not(self):
        reading = self._read(
            [("hgt", "image", {}), ("tex", "image", {"file": "n.png"}), ("nrm", "normal_map", {}), ("bmp", "bump", {})],
            self._UNDER + [("bmp", "out", "surface", "normal")],
        )
        self.assertEqual(reading["maps"], [{"channel": "normal", "file": "n.png"}])
        self.assertIn("bump", reading["unread"][0])

    def test_two_bumps_one_over_the_other_state_no_bump(self):
        """A channel is one map: two height maps layered are none, and it is said."""
        reading = self._read(
            [("a", "image", {"file": "a.png"}), ("b", "image", {"file": "b.png"}), ("over", "bump", {}), ("under", "bump", {})],
            [
                ("a", "rgb", "over", "in"),
                ("b", "rgb", "under", "in"),
                ("under", "out", "over", "normal"),
                ("over", "out", "surface", "normal"),
            ],
        )
        self.assertEqual(reading["maps"], [])
        self.assertIn("bump", reading["unread"][0])

    def test_bumps_that_perturb_each_other_end(self):
        reading = self._read(
            [("a", "image", {"file": "a.png"}), ("b", "image", {"file": "b.png"}), ("one", "bump", {}), ("two", "bump", {})],
            [
                ("a", "rgb", "one", "in"),
                ("b", "rgb", "two", "in"),
                ("two", "out", "one", "normal"),
                ("one", "out", "two", "normal"),
                ("one", "out", "surface", "normal"),
            ],
        )
        self.assertEqual(reading["maps"], [])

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


class TestAGain(unittest.TestCase):
    """An image times one number is that image's map, the number its gain: the
    ``scale`` of its read. The number is what the multiply's other input holds, or
    what a ``value`` gives it: a number of the scene's, no pixel's."""

    TEX = {"id": "tex", "kind": "image", "file": "s.png"}
    OUT = ("gain", "out", "surface", "opacity")

    def _graph(self, *nodes, links=()):
        return {"nodes": [self.TEX, *nodes, {"id": "surface", "kind": "shader"}], "links": [*links, self.OUT]}

    def _maps(self, *nodes, links=()):
        return MaterialWalk.read(self._graph(*nodes, links=links), name="m")["maps"]

    def test_the_number_the_other_input_holds_is_the_gain(self):
        maps = self._maps({"id": "gain", "kind": "multiply", "values": {"b": 0.5}}, links=[("tex", "a", "gain", "a")])
        self.assertEqual(maps, [{"channel": "opacity", "file": "s.png", "output": "a", "scale": 0.5}])

    def test_a_color_of_one_number_is_that_gain_and_a_tint_is_none(self):
        gray = self._maps({"id": "gain", "kind": "multiply", "values": {"a": [0.25, 0.25, 0.25]}}, links=[("tex", "a", "gain", "b")])
        self.assertEqual(gray[0]["scale"], 0.25)
        tint = self._maps({"id": "gain", "kind": "multiply", "values": {"a": [0.8, 0.2, 0.2]}}, links=[("tex", "a", "gain", "b")])
        self.assertEqual(tint, [{"channel": "opacity", "file": "s.png", "output": "a"}])

    def test_a_color_no_tint_can_state_is_said_and_the_map_kept(self):
        """A color past another node, or past another color: the map stays, and what is lost is named."""
        red, green = {"b": [1.0, 0.0, 0.0]}, {"b": [0.0, 1.0, 0.0]}
        for name, first in (("a pass", {"id": "first", "kind": "pass"}), ("a color", {"id": "first", "kind": "multiply", "values": green})):
            with self.subTest(name):
                graph = {
                    "nodes": [self.TEX, first, {"id": "then", "kind": "multiply", "values": red}, {"id": "surface", "kind": "shader"}],
                    "links": [
                        ("tex", "rgb", "first", "in" if first["kind"] == "pass" else "a"),
                        ("first", "out", "then", "a"),
                        ("then", "out", "surface", "baseColor"),
                    ],
                }
                reading = MaterialWalk.read(graph, name="m")
                self.assertEqual([m["file"] for m in reading["maps"]], ["s.png"])
                self.assertEqual(len(reading.get("unread") or ()), 1, reading)
                self.assertTrue(reading["unread"][0].startswith("baseColor: a color multiplies"), reading)

    def test_how_much_of_the_product_is_taken_is_in_the_gain(self):
        maps = self._maps({"id": "gain", "kind": "multiply", "values": {"b": 0.5, "factor": 0.5}}, links=[("tex", "a", "gain", "a")])
        self.assertEqual(maps[0]["scale"], 0.75)

    def test_a_value_that_feeds_the_other_input_is_the_gain_and_is_found_there(self):
        graph = self._graph(
            {"id": "gain", "kind": "multiply"},
            {"id": "fade", "kind": "value", "value": 0.25},
            links=[("tex", "a", "gain", "a"), ("fade", "out", "gain", "b")],
        )
        self.assertEqual(MaterialWalk.read(graph, name="m")["maps"][0]["scale"], 0.25)
        self.assertEqual(MaterialWalk.gains(graph), {"opacity": ("gain", "b")})

    def test_a_value_the_graph_states_no_number_of_is_held_and_states_no_scale(self):
        graph = self._graph(
            {"id": "gain", "kind": "multiply"},
            {"id": "fade", "kind": "value"},
            links=[("tex", "a", "gain", "a"), ("fade", "out", "gain", "b")],
        )
        self.assertEqual(MaterialWalk.read(graph, name="m")["maps"], [{"channel": "opacity", "file": "s.png", "output": "a"}])
        self.assertEqual(MaterialWalk.gains(graph), {"opacity": ("gain", "b")})

    def test_a_product_of_values_is_a_value(self):
        graph = self._graph(
            {"id": "gain", "kind": "multiply"},
            {"id": "both", "kind": "multiply", "values": {"b": 0.5}},
            {"id": "fade", "kind": "value", "value": 0.5},
            links=[("tex", "a", "gain", "a"), ("both", "out", "gain", "b"), ("fade", "out", "both", "a")],
        )
        reading = MaterialWalk.read(graph, name="m")
        self.assertEqual(reading["maps"][0]["scale"], 0.25)
        self.assertNotIn("unread", reading)
        self.assertEqual(MaterialWalk.gains(graph), {"opacity": ("gain", "b")})

    def test_a_gain_of_one_states_no_scale_and_is_held_all_the_same(self):
        graph = self._graph({"id": "gain", "kind": "multiply", "values": {"b": 1.0}}, links=[("tex", "a", "gain", "a")])
        self.assertEqual(MaterialWalk.read(graph, name="m")["maps"], [{"channel": "opacity", "file": "s.png", "output": "a"}])
        self.assertEqual(MaterialWalk.gains(graph), {"opacity": ("gain", "b")})

    def test_a_gain_over_an_inversion_and_an_inversion_over_a_gain(self):
        over = self._maps(
            {"id": "inv", "kind": "invert"},
            {"id": "gain", "kind": "multiply", "values": {"b": 0.5}},
            links=[("tex", "a", "inv", "in"), ("inv", "out", "gain", "a")],
        )
        self.assertEqual((over[0]["scale"], over[0]["bias"]), (-0.5, 0.5))  # 0.5 * (1 - image)
        graph = {
            "nodes": [self.TEX, {"id": "gain", "kind": "multiply", "values": {"b": 0.5}}, {"id": "inv", "kind": "invert"}, {"id": "surface", "kind": "shader"}],
            "links": [("tex", "a", "gain", "a"), ("gain", "out", "inv", "in"), ("inv", "out", "surface", "opacity")],
        }
        under = MaterialWalk.read(graph, name="m")["maps"]
        self.assertEqual((under[0]["scale"], under[0]["bias"]), (-0.5, 1.0))  # 1 - 0.5 * image

    def test_two_images_are_still_no_map_and_a_value_alone_is_none(self):
        two = MaterialWalk.read(
            self._graph(
                {"id": "gain", "kind": "multiply"},
                {"id": "more", "kind": "image", "file": "m.png"},
                links=[("tex", "a", "gain", "a"), ("more", "a", "gain", "b")],
            ),
            name="m",
        )
        self.assertEqual(two["maps"], [])
        self.assertIn("two images", two["unread"][0])
        alone = MaterialWalk.read(
            {"nodes": [{"id": "fade", "kind": "value", "value": 0.5}, {"id": "surface", "kind": "shader"}], "links": [("fade", "out", "surface", "opacity")]},
            name="m",
        )
        self.assertEqual(alone["maps"], [])
        self.assertNotIn("unread", alone)

    def test_a_gain_is_where_the_product_is_a_plain_multiply(self):
        # A factor under 1 mixes the product in: the map still reads at that scale,
        # but the number on the other input is no gain a scene sets. Added: 2026-12-19
        mixed = self._graph({"id": "gain", "kind": "multiply", "values": {"b": 0.5, "factor": 0.5}}, links=[("tex", "a", "gain", "a")])
        self.assertEqual(MaterialWalk.read(mixed, name="m")["maps"][0]["scale"], 0.75)
        self.assertEqual(MaterialWalk.gains(mixed), {})
        whole = self._graph({"id": "gain", "kind": "multiply", "values": {"b": 0.5, "factor": 1.0}}, links=[("tex", "a", "gain", "a")])
        self.assertEqual(MaterialWalk.gains(whole), {"opacity": ("gain", "b")})

    def test_the_read_says_how_nodes_make_it(self):
        turn = ptk.MaterialFamilies.turn_of
        self.assertEqual(turn({"channel": "opacity", "file": "s.png"}), ptk.MaterialFamilies.AS_IT_IS)
        self.assertEqual(turn({"channel": "opacity", "file": "s.png"}), (1.0, False, 1.0))
        self.assertEqual(turn({"channel": "opacity", "file": "s.png", "scale": 0.5}), (1.0, False, 0.5))
        self.assertEqual(turn({"channel": "opacity", "file": "s.png", "scale": -1.0, "bias": 1.0}), (1.0, True, 1.0))
        self.assertEqual(turn({"channel": "opacity", "file": "s.png", "scale": -0.5, "bias": 0.5}), (1.0, True, 0.5))
        # Every scale and bias is a gain, an inversion and a gain: none is refused.
        self.assertEqual(turn({"channel": "opacity", "file": "s.png", "scale": -0.5, "bias": 1.0}), (0.5, True, 1.0))
        before, inverted, after = turn({"channel": "opacity", "file": "s.png", "scale": 2.0, "bias": 0.25})
        self.assertTrue(inverted)
        for image in (0.0, 0.3, 1.0):
            self.assertAlmostEqual(after * (1.0 - before * image), 2.0 * image + 0.25)


class TestANumberTheSceneSetsOnTheShader(unittest.TestCase):
    """A number the scene sets on a shader's own input (a key, a driver: a ``value``)
    is that input's value, read at what it gives now. A keyed Roughness lost its value
    from the reading, and a driven Emission Strength was said as an input no channel
    takes. Added: 2026-12-19"""

    TABLE = {
        "Shader": {
            "kind": "shader",
            "inputs": {"Roughness": "roughness", "Alpha": "opacity"},
            "values": {
                "Roughness": "roughness",
                "Alpha": "opacity",
                "Strength": "emission_weight",
                "Level": {"name": "specular_weight", "scale": 2.0},
            },
        },
        "Math": {"kind": "multiply", "inputs": {"A": "a", "B": "b"}, "outputs": {"Out": "out"}, "values": {"A": "a", "B": "b"}},
    }

    def _read(self, values, *given, links=()):
        document = {"nodes": [{"id": "bsdf", "type": "Shader", "values": values}, *given], "links": list(links)}
        return MaterialWalk.read(MaterialWalk.graph(document, self.TABLE), name="m")

    @staticmethod
    def _value(node_id, number=None):
        return {"id": node_id, "type": "NodeSocket", "kind": "value", **({} if number is None else {"value": number})}

    @staticmethod
    def _into(node_id, socket, target="bsdf"):
        return {"source": node_id, "output": "out", "target": target, "input": socket}

    def test_a_keyed_or_driven_input_keeps_its_value(self):
        reading = self._read(
            {"Roughness": 0.3, "Alpha": 0.6, "Strength": 2.0, "Level": 0.25},
            self._value("k1", 0.3),
            self._value("k2", 0.6),
            self._value("k3", 2.0),
            self._value("k4", 0.25),
            links=[self._into("k1", "Roughness"), self._into("k2", "Alpha"), self._into("k3", "Strength"), self._into("k4", "Level")],
        )
        self.assertEqual(reading["props"], {"roughness": 0.3, "opacity": 0.6, "emission_weight": 2.0, "specular_weight": 0.5})
        self.assertNotIn("unread", reading)

    def test_the_number_is_what_the_scene_gives_where_the_capture_states_it(self):
        # A node's own number for an input a node feeds is none it reads by.
        stale = self._read({"Roughness": 0.9}, self._value("k1", 0.2), links=[self._into("k1", "Roughness")])
        self.assertEqual(stale["props"], {"roughness": 0.2})
        untold = self._read({"Roughness": 0.4}, self._value("k1"), links=[self._into("k1", "Roughness")])
        self.assertEqual(untold["props"], {"roughness": 0.4})

    def test_a_number_through_other_nodes_is_said(self):
        reading = self._read(
            {"Roughness": 0.9},
            {"id": "times", "type": "Math", "values": {"A": 0.5}},
            self._value("k1", 0.5),
            links=[self._into("k1", "B", "times"), {"source": "times", "output": "Out", "target": "bsdf", "input": "Roughness"}],
        )
        self.assertNotIn("roughness", reading.get("props") or {})
        self.assertEqual(len([line for line in reading.get("unread") or () if line.startswith("roughness:")]), 1, reading)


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

    def test_an_inverted_roughness_map_is_stated_with_its_inversion(self):
        """The pack is a generated image: it reads the gloss map inverted."""
        statement, notes = self._statement("inverted")
        self.assertEqual(statement["roughnessTexture"], "T_Gloss.png")
        self.assertEqual(statement["reads"], {"roughness": {"scale": -1.0, "bias": 1.0}})
        self.assertEqual(notes, [])


class TestWiderPaths(unittest.TestCase):
    """What a host's dump needs of the walk beyond the first cases: a node
    that hands on what it is given, a component an image itself gives, a mix
    one image feeds, and a channel two shaders read."""

    def _read(self, nodes, links, extra=()):
        nodes = [{"id": i, "kind": kind, **more} for i, kind, more in nodes] + [{"id": "surface", "kind": "shader"}]
        return MaterialWalk.read({"nodes": nodes + list(extra), "links": links}, name="m")

    def test_a_pass_hands_the_image_on(self):
        reading = self._read(
            [("tex", "image", {"file": "c.png"}), ("dot", "pass", {})],
            [("tex", "rgb", "dot", "in"), ("dot", "out", "surface", "baseColor")],
        )
        self.assertEqual(reading["maps"], [{"channel": "baseColor", "file": "c.png"}])
        self.assertNotIn("unread", reading)

    def test_a_component_an_image_itself_gives_is_its_output(self):
        """A host whose image node has an output per component states it there."""
        reading = self._read([("tex", "image", {"file": "m.png"})], [("tex", "r", "surface", "roughness")])
        self.assertEqual(reading["maps"], [{"channel": "roughness", "file": "m.png", "output": "r"}])

    def test_a_component_of_an_images_component_is_no_map(self):
        reading = self._read(
            [("tex", "image", {"file": "m.png"}), ("split", "separate", {})],
            [("tex", "r", "split", "in"), ("split", "g", "surface", "roughness")],
        )
        self.assertEqual(reading["maps"], [])
        self.assertIn("roughness", reading["unread"][0])

    def test_a_mix_one_image_feeds_is_that_images_map(self):
        reading = self._read(
            [("tex", "image", {"file": "c.png"}), ("tint", "mix", {})],
            [("tex", "rgb", "tint", "b"), ("tint", "out", "surface", "baseColor")],
        )
        self.assertEqual(reading["maps"], [{"channel": "baseColor", "file": "c.png"}])

    def test_a_mix_whose_amount_a_node_drives_is_no_one_images_map(self):
        """A mask that blends an image toward a constant is a second image in
        the channel: the image alone is not what the surface shows."""
        reading = self._read(
            [("tex", "image", {"file": "c.png"}), ("mask", "image", {"file": "m.png"}), ("blend", "mix", {})],
            [("tex", "rgb", "blend", "a"), ("mask", "rgb", "blend", "factor"), ("blend", "out", "surface", "baseColor")],
        )
        self.assertEqual(reading["maps"], [])
        self.assertIn("baseColor", reading["unread"][0])
        self.assertIn("factor", MaterialWalk.INPUTS["mix"])

    def test_a_mix_nothing_feeds_states_nothing(self):
        reading = self._read([("tint", "mix", {})], [("tint", "out", "surface", "baseColor")])
        self.assertEqual(reading["maps"], [])
        self.assertIn("baseColor", reading["unread"][0])

    def test_a_channel_two_shaders_read_is_stated_by_neither(self):
        """A channel is driven by one map: two shaders each with their own is no reading."""
        reading = self._read(
            [("a", "image", {"file": "a.png"}), ("b", "image", {"file": "b.png"}), ("c", "image", {"file": "r.png"})],
            [("a", "rgb", "surface", "baseColor"), ("b", "rgb", "second", "baseColor"), ("c", "rgb", "surface", "roughness")],
            extra=[{"id": "second", "kind": "shader"}],
        )
        self.assertEqual(reading["maps"], [{"channel": "roughness", "file": "r.png"}])
        self.assertEqual(len(reading["unread"]), 1)
        self.assertIn("baseColor", reading["unread"][0])
        self.assertEqual(MaterialReading.check(reading), [])

    def test_one_file_reaching_a_channel_twice_is_one_map(self):
        reading = self._read(
            [("a", "image", {"file": "a.png"}), ("b", "image", {"file": "a.png"})],
            [("a", "rgb", "surface", "baseColor"), ("b", "rgb", "second", "baseColor")],
            extra=[{"id": "second", "kind": "shader"}],
        )
        self.assertEqual(reading["maps"], [{"channel": "baseColor", "file": "a.png"}])

    def test_what_the_graph_says_is_unread_rides_the_reading(self):
        graph = {"nodes": [{"id": "surface", "kind": "shader"}], "links": [], "unread": ["Tangent: no channel"]}
        self.assertEqual(MaterialWalk.read(graph, name="m")["unread"], ["Tangent: no channel"])


class TestAnOcclusionMultipliedIntoBaseColor(unittest.TestCase):
    """A shader with no occlusion input is given one by multiplying it into
    the base color. Of the two images the one its host reads as data is the
    occlusion, never by which input it is on; the base color read nothing
    there, so a delivery stated no base color map (2026-12-02)."""

    COLOR = ("tex", "image", {"file": "c.png"})
    AO = ("ao", "image", {"file": "ao.png", "data": True})
    OUT = ("occ", "out", "surface", "baseColor")

    def _read(self, nodes, links, **shader):
        nodes = [{"id": i, "kind": kind, **more} for i, kind, more in nodes]
        nodes.append({"id": "surface", "kind": "shader", **shader})
        return MaterialWalk.read({"nodes": nodes, "links": links}, name="m")

    def test_the_color_image_is_the_base_color_and_the_data_image_the_occlusion(self):
        for color, data in (("a", "b"), ("b", "a")):
            with self.subTest(color=color):
                reading = self._read(
                    [self.COLOR, self.AO, ("occ", "multiply", {})],
                    [("tex", "rgb", "occ", color), ("ao", "rgb", "occ", data), self.OUT],
                )
                self.assertEqual(
                    reading["maps"],
                    [{"channel": "baseColor", "file": "c.png"}, {"channel": "ambientOcclusion", "file": "ao.png"}],
                )
                self.assertNotIn("unread", reading)
                self.assertEqual(MaterialReading.check(reading), [])

    def test_the_multiply_that_puts_it_in_is_named_on_the_occlusion(self):
        """The multiply is there for the occlusion, whatever is under it: its name is
        that map's, never the base color's, whose own ``multiply`` is its gain's.
        Added: 2026-12-20"""
        gain = ("half", "multiply", {"name": "dim", "values": {"b": 0.5}})
        occ = ("occ", "multiply", {"name": "shade"})
        over_an_image = self._read(
            [self.COLOR, self.AO, gain, occ],
            [("tex", "rgb", "half", "a"), ("half", "out", "occ", "a"), ("ao", "rgb", "occ", "b"), self.OUT],
        )
        self.assertEqual(
            over_an_image["maps"],
            [
                {"channel": "baseColor", "file": "c.png", "names": {"multiply": "dim"}, "scale": 0.5},
                {"channel": "ambientOcclusion", "file": "ao.png", "names": {"multiply": "shade"}},
            ],
        )
        over_a_color = self._read([self.AO, occ], [("ao", "rgb", "occ", "b"), self.OUT])
        self.assertEqual(
            over_a_color["maps"], [{"channel": "ambientOcclusion", "file": "ao.png", "names": {"multiply": "shade"}}]
        )
        self.assertEqual(MaterialReading.check(over_an_image), [])

    def test_each_names_its_own_image_node(self):
        graph = {
            "nodes": [
                {"id": "tex", "kind": "image", "file": "c.png"},
                {"id": "ao", "kind": "image", "file": "ao.png", "data": True},
                {"id": "occ", "kind": "multiply"},
                {"id": "surface", "kind": "shader"},
            ],
            "links": [("tex", "rgb", "occ", "a"), ("ao", "rgb", "occ", "b"), self.OUT],
        }
        self.assertEqual(MaterialWalk.images(graph), {"baseColor": "tex", "ambientOcclusion": "ao"})

    def test_two_images_of_one_sort_are_no_map(self):
        for more in ({}, {"data": True}):
            with self.subTest(data=bool(more)):
                reading = self._read(
                    [("one", "image", {"file": "1.png", **more}), ("two", "image", {"file": "2.png", **more}), ("occ", "multiply", {})],
                    [("one", "rgb", "occ", "a"), ("two", "rgb", "occ", "b"), self.OUT],
                )
                self.assertEqual(reading["maps"], [])
                self.assertEqual(len(reading["unread"]), 1)
                self.assertIn("baseColor", reading["unread"][0])

    def test_a_packed_images_component_is_the_occlusion(self):
        reading = self._read(
            [self.COLOR, ("orm", "image", {"file": "orm.png", "data": True}), ("split", "separate", {}), ("occ", "multiply", {})],
            [
                ("tex", "rgb", "occ", "a"),
                ("orm", "rgb", "split", "in"),
                ("split", "r", "occ", "b"),
                self.OUT,
                ("split", "g", "surface", "roughness"),
            ],
        )
        self.assertEqual(
            reading["maps"],
            [
                {"channel": "baseColor", "file": "c.png"},
                {"channel": "roughness", "file": "orm.png", "output": "g"},
                {"channel": "ambientOcclusion", "file": "orm.png", "output": "r"},
            ],
        )
        self.assertNotIn("unread", reading)

    def test_an_occlusion_over_a_flat_color_states_the_color_as_the_base_colors_value(self):
        """The multiply's other input holds the color the surface shows: it is
        the base color's value, and the occlusion is no base color map."""
        reading = self._read(
            [self.AO, ("occ", "multiply", {"values": {"a": [0.2, 0.4, 0.6]}})],
            [("ao", "rgb", "occ", "b"), self.OUT],
            props={"base_color": [1.0, 1.0, 1.0], "metallic": 0.5},
        )
        self.assertEqual(reading["maps"], [{"channel": "ambientOcclusion", "file": "ao.png"}])
        self.assertEqual(reading["props"], {"base_color": [0.2, 0.4, 0.6], "metallic": 0.5})
        self.assertNotIn("unread", reading)

    def test_an_occlusion_over_a_color_no_listing_states_says_no_color(self):
        reading = self._read([self.AO, ("occ", "multiply", {})], [("ao", "rgb", "occ", "a"), self.OUT])
        self.assertEqual(reading["maps"], [{"channel": "ambientOcclusion", "file": "ao.png"}])
        self.assertNotIn("props", reading)
        self.assertNotIn("unread", reading)

    #: A shader's row: where it holds its base color, and its weight.
    ROW = {"values": {"Base": "base_color", "Weight": "base_weight", "Metal": "metallic"}}

    def test_a_host_sets_the_base_color_where_its_graph_holds_it(self):
        """On the multiply, the shader's own input being fed; each other
        value stays the shader's."""
        graph = {
            "nodes": [
                {"id": "ao", "kind": "image", "file": "ao.png", "data": True},
                {"id": "occ", "kind": "multiply"},
                {"id": "surface", "kind": "shader"},
            ],
            "links": [("ao", "rgb", "occ", "b"), self.OUT],
        }
        props = {"base_color": [0.2, 0.4, 0.6], "base_weight": 0.5, "metallic": 0.3}
        self.assertEqual(MaterialWalk.holders(graph, self.ROW, props), {("occ", "a"): [0.2, 0.4, 0.6]})
        self.assertEqual(MaterialWalk.holders(graph, self.ROW, {"metallic": 0.3}), {})
        graph["links"].append(("ao", "rgb", "occ", "a"))  # both fed: no input of it holds a value
        self.assertEqual(MaterialWalk.holders(graph, self.ROW, props), {})

    def test_the_number_held_there_is_the_one_the_shaders_input_would_take(self):
        """A shader with no base weight shows the product: so does the multiply."""
        graph = {
            "nodes": [
                {"id": "ao", "kind": "image", "file": "ao.png", "data": True},
                {"id": "occ", "kind": "multiply"},
                {"id": "surface", "kind": "shader"},
            ],
            "links": [("ao", "rgb", "occ", "a"), self.OUT],
        }
        held = MaterialWalk.holders(graph, {"values": {"Base": "base_color"}}, {"base_color": [0.2, 0.4, 0.6], "base_weight": 0.5})
        self.assertEqual(list(held), [("occ", "b")])
        for number, wanted in zip(held[("occ", "b")], (0.1, 0.2, 0.3)):
            self.assertAlmostEqual(number, wanted)

    def test_one_color_image_multiplied_by_a_constant_is_the_base_color(self):
        reading = self._read([self.COLOR, ("occ", "multiply", {})], [("tex", "rgb", "occ", "b"), self.OUT])
        self.assertEqual(reading["maps"], [{"channel": "baseColor", "file": "c.png"}])
        self.assertEqual(MaterialWalk.holders({"nodes": [], "links": []}, self.ROW, {"base_color": [1, 1, 1]}), {})

    def test_the_color_side_that_cannot_be_read_is_said_and_the_occlusion_still_stated(self):
        reading = self._read(
            [("odd", "Voronoi", {}), self.AO, ("occ", "multiply", {})],
            [("odd", "out", "occ", "a"), ("ao", "rgb", "occ", "b"), self.OUT],
        )
        self.assertEqual(reading["maps"], [{"channel": "ambientOcclusion", "file": "ao.png"}])
        self.assertEqual(len(reading["unread"]), 1)
        self.assertIn("baseColor", reading["unread"][0])
        self.assertIn("Voronoi", reading["unread"][0])

    def test_a_multiply_into_another_channel_is_a_mix(self):
        """Only the base color is occluded this way: two images multiplied
        into roughness are no one image's map."""
        reading = self._read(
            [self.COLOR, self.AO, ("occ", "multiply", {})],
            [("tex", "rgb", "occ", "a"), ("ao", "rgb", "occ", "b"), ("occ", "out", "surface", "roughness")],
        )
        self.assertEqual(reading["maps"], [])
        self.assertIn("roughness", reading["unread"][0])

    def test_a_multiply_whose_amount_a_node_drives_is_no_map(self):
        reading = self._read(
            [self.COLOR, self.AO, ("mask", "image", {"file": "m.png"}), ("occ", "multiply", {})],
            [("tex", "rgb", "occ", "a"), ("ao", "rgb", "occ", "b"), ("mask", "rgb", "occ", "factor"), self.OUT],
        )
        self.assertEqual(reading["maps"], [])
        self.assertIn("baseColor", reading["unread"][0])

    def test_a_product_that_is_changed_on_its_way_is_a_mix(self):
        """What reaches the shader inverted is the inverse of the product,
        which is neither image's map."""
        reading = self._read(
            [self.COLOR, self.AO, ("occ", "multiply", {}), ("inv", "invert", {})],
            [("tex", "rgb", "occ", "a"), ("ao", "rgb", "occ", "b"), ("occ", "out", "inv", "in"), ("inv", "out", "surface", "baseColor")],
        )
        self.assertEqual(reading["maps"], [])
        self.assertIn("baseColor", reading["unread"][0])

    def test_the_form_names_the_kind(self):
        self.assertIn("multiply", MaterialWalk.KINDS)
        self.assertEqual(MaterialWalk.INPUTS["multiply"], ("a", "b", "factor"))
        self.assertEqual(MaterialWalk.OUTPUTS["multiply"], ("out",))


#: A host's table, in a host's own words: its node types, and its names for
#: their outputs and inputs.
TABLE = {
    "Picture": {"kind": "image", "outputs": {"Color": "rgb", "Alpha": "a"}},
    "Split": {
        "kind": {"by": "mode", "when": {"RGB": "separate"}},
        "outputs": {"Red": "r", "Green": "g", "Blue": "b"},
        "inputs": {"Color": "in"},
    },
    "Flip": {"kind": "invert", "outputs": {"Color": "out"}, "inputs": {"Color": "in"}},
    "Tangent": {"kind": "normal_map", "outputs": {"Normal": "out"}, "inputs": {"Color": "in"}},
    "Relief": {
        "kind": {"by": "interp", "when": {"1": "normal_map"}, "else": "bump"},
        "outputs": {"Normal": "out"},
        "inputs": {"Height": "in", "Normal": "normal"},
    },
    "Dot": {"kind": "pass", "outputs": {"Output": "out"}, "inputs": {"Input": "in"}},
    "Surface": {"kind": "shader", "inputs": {"Base Color": "baseColor", "Roughness": "roughness", "Normal": "normal"}},
    "TreeIn": {"kind": "group_input"},
    "TreeOut": {"kind": "group_output"},
}


def _document(nodes, links, **more):
    return {
        "version": 1,
        "app": "host",
        "nodes": nodes,
        "links": [dict(zip(("source", "output", "target", "input"), link)) for link in links],
        **more,
    }


#: A second host's table: its plugs have a child per component, it reads a
#: scalar's plain map from the red, and some of its ends carry the inverse of
#: what the walk names (a clearness for an opacity).
PLUGS = {
    "Tex": {
        "kind": "image",
        "outputs": {
            "color": "rgb",
            "colorR": "r",
            "colorG": "g",
            "colorB": "b",
            "alpha": {"by": "alpha_is_gray", "when": {"True": "rgb"}, "else": "a"},
            "clear": {
                "by": "alpha_is_gray",
                "when": {"True": {"name": "rgb", "invert": True}},
                "else": {"name": "a", "invert": True},
            },
        },
    },
    "Negate": {"kind": "invert", "outputs": {"output": "out"}, "inputs": {"input": "in"}},
    "Blend": {
        "kind": {"by": "operation", "when": {"2": None}, "else": "mix"},
        "outputs": {"output": "out"},
        "inputs": {"first": "a", "second": "b", "amount": "factor"},
    },
    "Relief": {
        "kind": {"by": "interp", "when": {"1": "normal_map"}, "else": "bump"},
        "outputs": {"normal": "out"},
        "inputs": {"height": "in"},
    },
    "Lit": {
        "kind": "shader",
        "inputs": {
            "base": "baseColor",
            "rough": "roughness",
            "metal": "metallic",
            "normal": "normal",
            "opacity": "opacity",
            "clear": {"name": "opacity", "invert": True},
        },
        "plain": {"roughness": "r", "metallic": "r"},
    },
}


def _plugs(nodes, links):
    """A document of the second host: a link names a child plug as
    ``parent.N`` (``color.1`` is the second component of ``color``, spelled
    ``color1`` by the host), which the host's dump states beside the plug."""
    made = []
    for source, output, target, slot in links:
        link = {"source": source, "output": output, "target": target, "input": slot}
        for key in ("output", "input"):
            parent, dot, part = link[key].partition(".")
            if dot:
                link[key], link[key + "_of"] = parent + part, [parent, int(part)]
        made.append(link)
    return {"version": 1, "app": "host", "nodes": nodes, "links": made}


#: A third host's shader binds an image whole to each sampler and reads what
#: it wants of it: by a switch (a number, 0 or 1), its opacity is the alpha of
#: the image on its color sampler, and its mask sampler is then passed by.
SAMPLERS = {
    "Tex": {"kind": "image", "outputs": {"color": "rgb", "alpha": "a"}},
    "Through": {"kind": "pass", "outputs": {"color": "out"}, "inputs": {"color": "in"}},
    "Game": {
        "kind": "shader",
        "inputs": {
            "color_map": ["baseColor", {"by": "alpha_cutout", "when": {"1": {"name": "opacity", "output": "a"}}}],
            "mask_map": {"by": "alpha_cutout", "when": {"1": None}, "else": "opacity"},
        },
        "plain": {"opacity": "r"},
    },
}


class TestAnInputThatHoldsMoreThanOneChannel(unittest.TestCase):
    """A shader that reads two channels off the image on one input (its row
    lists both), the second by an output of the image no link names
    (``output``) and only where a switch says so: a game shader whose
    opacity is its color map's alpha while a selector is 1, where a cutout
    built that way read back opaque (2026-12-03)."""

    TEX = {"id": "T", "type": "Tex", "image": {"file": "t.png"}}
    MASK = {"id": "M", "type": "Tex", "image": {"file": "mask.png"}}
    COLOR = {"channel": "baseColor", "file": "t.png"}

    def _read(self, switch, links, *more):
        game = {"id": "S", "type": "Game", "values": {"alpha_cutout": switch}}
        return MaterialWalk.read(MaterialWalk.graph(_plugs([self.TEX, *more, game], links), SAMPLERS, shader="S"))

    def test_the_switch_off_the_image_is_the_color_alone(self):
        self.assertEqual(self._read(0.0, [("T", "color", "S", "color_map")]), {"name": "", "family": "pbr", "maps": [self.COLOR]})

    def test_the_switch_on_its_alpha_is_the_opacity_too(self):
        """The switch is a number in the host (1.0) and ``1`` in the table."""
        for switch in (1.0, 1, True):
            with self.subTest(switch=switch):
                reading = self._read(switch, [("T", "color", "S", "color_map")])
                self.assertEqual(reading["maps"], [self.COLOR, {"channel": "opacity", "file": "t.png", "output": "a"}])
                self.assertNotIn("unread", reading)

    def test_a_shader_with_no_such_switch_reads_the_color_alone(self):
        document = _plugs([self.TEX, {"id": "S", "type": "Game"}], [("T", "color", "S", "color_map")])
        self.assertEqual(MaterialWalk.read(MaterialWalk.graph(document, SAMPLERS))["maps"], [self.COLOR])

    def test_the_input_the_switch_passes_by_is_not_read_and_not_said(self):
        links = [("T", "color", "S", "color_map"), ("M", "color", "S", "mask_map")]
        on = self._read(1.0, links, self.MASK)
        self.assertEqual(on["maps"], [self.COLOR, {"channel": "opacity", "file": "t.png", "output": "a"}])
        self.assertNotIn("unread", on)
        off = self._read(0.0, links, self.MASK)
        self.assertEqual(off["maps"], [self.COLOR, {"channel": "opacity", "file": "mask.png"}])

    def test_an_output_of_what_is_no_image_is_said(self):
        """The shader samples the image bound to its input; a node between is
        nothing it could read an alpha of."""
        through = {"id": "P", "type": "Through"}
        reading = self._read(1.0, [("T", "color", "P", "color"), ("P", "color", "S", "color_map")], through)
        self.assertEqual(reading["maps"], [self.COLOR])
        self.assertEqual(len(reading["unread"]), 1)
        self.assertIn("opacity", reading["unread"][0])

    def test_each_map_names_the_one_image_node(self):
        graph = MaterialWalk.graph(
            _plugs([self.TEX, {"id": "S", "type": "Game", "values": {"alpha_cutout": 1.0}}], [("T", "color", "S", "color_map")]),
            SAMPLERS,
        )
        self.assertEqual(MaterialWalk.images(graph), {"baseColor": "T", "opacity": "T"})

    def test_a_table_asks_for_a_switch_inside_a_list(self):
        self.assertEqual(MaterialWalk.asks(SAMPLERS), ("alpha_cutout",))


#: A fourth host's table: its image node says how its image is read (a row's
#: ``data`` follows the color space the listing states with the image), a
#: node of it multiplies or divides by a setting, and its plugs have a child
#: per component.
OCCLUDED = {
    "Tex": {
        "kind": "image",
        "outputs": {"color": "rgb", "colorR": "r", "colorG": "g", "colorB": "b"},
        "data": {"by": "colorspace", "when": {"Raw": True}},
    },
    "Times": {
        "kind": {"by": "operation", "when": {"1": "multiply"}},
        "outputs": {"output": "out"},
        "inputs": {"first": "a", "second": "b"},
        "values": {"first": "a", "second": "b"},
    },
    "Negate": {"kind": "invert", "outputs": {"output": "out"}, "inputs": {"input": "in"}},
    "Lit": {
        "kind": "shader",
        "inputs": {"base": "baseColor", "rough": "roughness"},
        "plain": {"roughness": "r"},
        "values": {"base": "base_color"},
    },
}


class TestAnOcclusionFromADocument(unittest.TestCase):
    """What a host's listing and table state for the walk to tell an
    occlusion multiplied into the base color."""

    COLOR = {"id": "C", "type": "Tex", "image": {"file": "c.png", "colorspace": "sRGB"}}
    ORM = {"id": "O", "type": "Tex", "image": {"file": "orm.png", "colorspace": "Raw"}}
    LIT = {"id": "S", "type": "Lit", "values": {"base": [0.0, 0.0, 0.0]}}

    def _times(self, **values):
        return {"id": "M", "type": "Times", "values": {"operation": 1, **values}}

    def _graph(self, nodes, links):
        return MaterialWalk.graph(_plugs(nodes, links), OCCLUDED, shader="S")

    def test_an_image_its_host_reads_as_data_says_so(self):
        graph = self._graph([self.COLOR, self.ORM, self.LIT], [("C", "color", "S", "base")])
        by_id = {node["id"]: node for node in graph["nodes"]}
        self.assertIs(by_id["O"].get("data"), True)
        self.assertNotIn("data", by_id["C"])

    def test_the_color_space_is_the_images_and_no_value_to_ask_for(self):
        self.assertEqual(MaterialWalk.asks(OCCLUDED), ("base", "first", "operation", "second"))

    def test_both_images_are_read(self):
        links = [("C", "color", "M", "first"), ("O", "color", "M", "second"), ("M", "output", "S", "base")]
        reading = MaterialWalk.read(self._graph([self.COLOR, self.ORM, self._times(), self.LIT], links))
        self.assertEqual(
            reading["maps"],
            [{"channel": "baseColor", "file": "c.png"}, {"channel": "ambientOcclusion", "file": "orm.png"}],
        )
        self.assertNotIn("unread", reading)
        self.assertNotIn("props", reading)

    def test_a_plug_one_output_feeds_each_component_of_is_fed_whole(self):
        """A host with a child plug per component wires a packed image's red
        into all three of the multiply's: that is one input, fed whole, so the
        occlusion is seen (it was three lanes, and the whole node unfed)."""
        links = [
            ("C", "color", "M", "first"),
            ("O", "colorR", "M", "second.0"),
            ("O", "colorR", "M", "second.1"),
            ("O", "colorR", "M", "second.2"),
            ("M", "output", "S", "base"),
            ("O", "colorG", "S", "rough"),
        ]
        reading = MaterialWalk.read(self._graph([self.COLOR, self.ORM, self._times(), self.LIT], links))
        self.assertEqual(
            reading["maps"],
            [
                {"channel": "baseColor", "file": "c.png"},
                {"channel": "roughness", "file": "orm.png", "output": "g"},
                {"channel": "ambientOcclusion", "file": "orm.png", "output": "r"},
            ],
        )
        self.assertNotIn("unread", reading)

    def test_a_component_of_a_node_fed_so_is_still_its_own_lane(self):
        """One output into each component of an invert, and one component of
        the invert read: that lane's image, as before."""
        links = [
            ("O", "colorR", "N", "input.0"),
            ("O", "colorR", "N", "input.1"),
            ("O", "colorR", "N", "input.2"),
            ("N", "output.0", "S", "rough"),
        ]
        reading = MaterialWalk.read(self._graph([self.ORM, {"id": "N", "type": "Negate"}, self.LIT], links))
        self.assertEqual(reading["maps"], [{"channel": "roughness", "file": "orm.png", "scale": -1.0, "bias": 1.0}])
        self.assertNotIn("unread", reading)

    def test_the_flat_color_under_an_occlusion_is_read_off_the_multiply(self):
        links = [("O", "color", "M", "second"), ("M", "output", "S", "base")]
        graph = self._graph([self.ORM, self._times(first=[[0.2, 0.4, 0.6]], second=[[1.0, 1.0, 1.0]]), self.LIT], links)
        reading = MaterialWalk.read(graph)
        self.assertEqual(reading["maps"], [{"channel": "ambientOcclusion", "file": "orm.png"}])
        self.assertEqual(reading["props"], {"base_color": [0.2, 0.4, 0.6]})
        self.assertEqual(MaterialWalk.holders(graph, OCCLUDED["Lit"], {"base_color": [0.5, 0.5, 0.5]}), {("M", "a"): [0.5, 0.5, 0.5]})

    def test_a_node_that_does_not_multiply_is_no_kind(self):
        divide = {"id": "M", "type": "Times", "values": {"operation": 2}}
        links = [("C", "color", "M", "first"), ("O", "color", "M", "second"), ("M", "output", "S", "base")]
        reading = MaterialWalk.read(self._graph([self.COLOR, self.ORM, divide, self.LIT], links))
        self.assertEqual(reading["maps"], [])
        self.assertIn("baseColor", reading["unread"][0])


class TestWhatATableAsks(unittest.TestCase):
    def test_the_names_its_choices_follow_are_listed_once(self):
        self.assertEqual(MaterialWalk.asks(PLUGS), ("alpha_is_gray", "interp", "operation"))

    def test_a_table_of_no_choice_asks_nothing(self):
        self.assertEqual(MaterialWalk.asks({"Tex": {"kind": "image", "outputs": {"color": "rgb"}}}), ())


class TestALinkToNoNode(unittest.TestCase):
    def test_a_link_from_a_node_the_document_does_not_hold_is_nothing_fed(self):
        document = {
            "nodes": [{"id": "lit", "type": "Lit"}],
            "links": [{"source": "gone", "output": "color", "target": "lit", "input": "base"}],
        }
        reading = MaterialWalk.read(MaterialWalk.graph(document, PLUGS))
        self.assertEqual(reading["maps"], [])
        self.assertEqual(reading["unread"], ["baseColor: nothing feeds it"])

    def test_a_link_into_a_node_the_document_does_not_hold_is_left_out(self):
        document = {
            "nodes": [{"id": "tex", "type": "Tex", "image": {"file": "T.png"}}],
            "links": [{"source": "tex", "output": "color", "target": "gone", "input": "base"}],
        }
        self.assertEqual(MaterialWalk.read(MaterialWalk.graph(document, PLUGS))["maps"], [])


class TestAHostOfComponentPlugs(unittest.TestCase):
    """A host whose plugs have a child per component (``graph``'s
    ``output_of`` and ``input_of``), which reads a plain scalar map from one
    component (a shader's ``plain``) and names some ends by their inverse."""

    TEX = {"id": "T", "type": "Tex", "image": {"file": "t.png"}}
    LIT = {"id": "S", "type": "Lit"}

    def _read(self, nodes, links):
        return MaterialWalk.read(MaterialWalk.graph(_plugs(nodes, links), PLUGS), name="m")

    def _maps(self, links, *more):
        return self._read([self.TEX, *more, self.LIT], links)["maps"]

    def test_a_scalar_read_by_the_hosts_plain_component_is_the_whole_image(self):
        self.assertEqual(self._maps([("T", "colorR", "S", "rough")]), [{"channel": "roughness", "file": "t.png"}])

    def test_another_component_is_stated(self):
        self.assertEqual(
            self._maps([("T", "colorG", "S", "rough")]), [{"channel": "roughness", "file": "t.png", "output": "g"}]
        )

    def test_the_plain_component_is_a_channels_own(self):
        """Red is the plain read of a roughness, not of an opacity."""
        self.assertEqual(
            self._maps([("T", "colorR", "S", "opacity")]), [{"channel": "opacity", "file": "t.png", "output": "r"}]
        )

    def test_a_child_plug_of_a_shader_input_is_that_input(self):
        links = [("T", "alpha", "S", f"opacity.{part}") for part in range(3)]
        self.assertEqual(self._maps(links), [{"channel": "opacity", "file": "t.png", "output": "a"}])

    def test_children_of_one_input_fed_by_two_images_state_no_map(self):
        other = {"id": "U", "type": "Tex", "image": {"file": "u.png"}}
        reading = self._read(
            [self.TEX, other, self.LIT], [("T", "colorR", "S", "base.0"), ("U", "colorR", "S", "base.1")]
        )
        self.assertEqual(reading["maps"], [])
        self.assertIn("baseColor", reading["unread"][0])

    def test_an_output_can_follow_what_the_node_holds(self):
        gray = dict(self.TEX, values={"alpha_is_gray": True})
        self.assertEqual(
            self._read([gray, self.LIT], [("T", "alpha", "S", "opacity")])["maps"],
            [{"channel": "opacity", "file": "t.png"}],
        )

    def test_an_end_that_carries_the_inverse_inverts(self):
        inverted = [{"channel": "opacity", "file": "t.png", "scale": -1.0, "bias": 1.0}]
        self.assertEqual(self._maps([("T", "color", "S", "clear")]), inverted)
        self.assertEqual(self._maps([("T", "clear", "S", "opacity")]), [dict(inverted[0], output="a")])

    def test_two_inverse_ends_cancel(self):
        self.assertEqual(
            self._maps([("T", "clear", "S", f"clear.{part}") for part in range(3)]),
            [{"channel": "opacity", "file": "t.png", "output": "a"}],
        )

    def test_an_output_the_table_does_not_name_is_no_map(self):
        reading = self._read([self.TEX, self.LIT], [("T", "size", "S", "rough")])
        self.assertEqual(reading["maps"], [])
        self.assertIn("Tex.size", reading["unread"][0])

    def test_a_component_of_a_node_fed_whole_is_that_component(self):
        negate = {"id": "N", "type": "Negate"}
        inverted = {"channel": "roughness", "file": "t.png", "scale": -1.0, "bias": 1.0}
        self.assertEqual(
            self._maps([("T", "color", "N", "input"), ("N", "output.1", "S", "rough")], negate),
            [dict(inverted, output="g")],
        )
        self.assertEqual(
            self._maps([("T", "color", "N", "input"), ("N", "output.0", "S", "rough")], negate),
            [inverted],
            "the red is this host's plain read of a roughness",
        )

    def test_each_lane_of_a_node_is_read_on_its_own(self):
        """One node inverting two maps, a component each: neither map is the
        other's."""
        other = {"id": "U", "type": "Tex", "image": {"file": "u.png"}}
        links = [
            ("T", "alpha", "N", "input.0"),
            ("U", "colorR", "N", "input.1"),
            ("N", "output.0", "S", "rough"),
            ("N", "output.1", "S", "metal"),
        ]
        self.assertEqual(
            self._read([self.TEX, other, {"id": "N", "type": "Negate"}, self.LIT], links)["maps"],
            [
                {"channel": "roughness", "file": "t.png", "output": "a", "scale": -1.0, "bias": 1.0},
                {"channel": "metallic", "file": "u.png", "scale": -1.0, "bias": 1.0},
            ],
        )

    def test_a_lane_nothing_feeds_states_nothing(self):
        links = [("T", "alpha", "N", "input.0"), ("N", "output.1", "S", "rough")]
        reading = self._read([self.TEX, {"id": "N", "type": "Negate"}, self.LIT], links)
        self.assertEqual(reading["maps"], [])
        self.assertIn("roughness", reading["unread"][0])

    def test_a_whole_input_of_a_node_belongs_to_each_of_its_lanes(self):
        """A mix of one component whose amount a mask drives: the mask is on
        the node's whole input, and still says the image alone is no map."""
        mask = {"id": "M", "type": "Tex", "image": {"file": "mask.png"}}
        blend = {"id": "B", "type": "Blend"}
        links = [("T", "colorR", "B", "first.0"), ("B", "output.0", "S", "rough")]
        self.assertEqual(self._read([self.TEX, blend, self.LIT], links)["maps"], [{"channel": "roughness", "file": "t.png"}])
        reading = self._read([self.TEX, mask, blend, self.LIT], [*links, ("M", "alpha", "B", "amount")])
        self.assertEqual(reading["maps"], [])
        self.assertIn("roughness", reading["unread"][0])

    def test_a_choice_can_answer_no_kind(self):
        blend = {"id": "B", "type": "Blend", "values": {"operation": 2}}
        reading = self._read([self.TEX, blend, self.LIT], [("T", "color", "B", "first"), ("B", "output", "S", "base")])
        self.assertEqual(reading["maps"], [])
        self.assertIn("Blend", reading["unread"][0])

    def test_a_normal_map_reads_its_image_whole(self):
        """A host may feed its normal-map node from an image's alpha and read
        the image's color all the same: the map is the image."""
        relief = {"id": "R", "type": "Relief", "values": {"interp": 1}}
        links = [("T", "alpha", "R", "height"), ("R", "normal", "S", "normal")]
        self.assertEqual(self._maps(links, relief), [{"channel": "normal", "file": "t.png"}])
        self.assertEqual(
            self._maps(links, {"id": "R", "type": "Relief"}), [{"channel": "bump", "file": "t.png", "output": "a"}]
        )


class TestWhereAMapComesFrom(unittest.TestCase):
    """A host asks which of its own nodes drives a channel (to read that
    node's placement, or to rebind it): the walk names the node."""

    def test_each_channel_names_the_image_node_behind_it(self):
        case = MaterialCorpus.case("packed_by_channel")
        self.assertEqual(MaterialWalk.images(_graph(case)), {"roughness": "tex", "metallic": "tex"})

    def test_a_bump_names_its_height_map_under_the_bump_channel(self):
        self.assertEqual(MaterialWalk.images(_graph(MaterialCorpus.case("bump"))), {"bump": "tex"})

    def test_a_bump_over_a_normal_map_names_both_images(self):
        case = MaterialCorpus.case("bump_over_a_normal_map")
        self.assertEqual(MaterialWalk.images(_graph(case)), {"bump": "hgt", "normal": "tex"})

    def test_a_channel_with_no_map_names_no_node(self):
        self.assertEqual(MaterialWalk.images(_graph(MaterialCorpus.case("mixed"))), {})

    def test_it_names_the_nodes_of_the_maps_the_reading_states(self):
        for case in MaterialCorpus.CASES:
            with self.subTest(case=case["name"]):
                graph = _graph(case)
                stated = [m["channel"] for m in MaterialWalk.read(graph, name="m")["maps"]]
                self.assertEqual(list(MaterialWalk.images(graph)), stated)


class TestABumpIsTheNormals(unittest.TestCase):
    """A height map through a bump is the ``bump`` channel, which stands for
    the normal's. Another input a bump feeds has no bump channel of its own."""

    def _read(self, channel):
        nodes = [
            {"id": "tex", "kind": "image", "file": "h.png"},
            {"id": "bmp", "kind": "bump"},
            {"id": "surface", "kind": "shader"},
        ]
        links = [("tex", "rgb", "bmp", "in"), ("bmp", "out", "surface", channel)]
        return MaterialWalk.read({"nodes": nodes, "links": links}, name="m")

    def test_a_bump_on_the_normal_is_the_bump_channel(self):
        self.assertEqual(self._read("normal")["maps"], [{"channel": "bump", "file": "h.png"}])

    def test_a_bump_on_another_input_is_unread(self):
        reading = self._read("coatNormal")
        self.assertEqual(reading["maps"], [])
        self.assertEqual(len(reading["unread"]), 1)
        self.assertIn("coatNormal", reading["unread"][0])


class TestFromADocument(unittest.TestCase):
    """``MaterialWalk.graph``: a host's capture (a ``MaterialGraph`` document
    that kept its files) onto the walk's graph, by the host's table."""

    def _read(self, document, **kwargs):
        return MaterialWalk.read(MaterialWalk.graph(document, TABLE, **kwargs), name="m")

    def test_types_and_names_become_the_walks(self):
        document = _document(
            [
                {"id": "Tex", "type": "Picture", "image": {"file": "C:/t/a.png", "colorspace": "sRGB"}},
                {"id": "Shader", "type": "Surface"},
            ],
            [("Tex", "Color", "Shader", "Base Color"), ("Tex", "Alpha", "Shader", "Roughness")],
        )
        graph = MaterialWalk.graph(document, TABLE)
        self.assertEqual(
            graph["nodes"], [{"id": "Tex", "kind": "image", "file": "C:/t/a.png"}, {"id": "Shader", "kind": "shader"}]
        )
        self.assertEqual(
            sorted(graph["links"]), [("Tex", "a", "Shader", "roughness"), ("Tex", "rgb", "Shader", "baseColor")]
        )
        self.assertEqual(ptk.MaterialGraph.problems(document), [], "the document is one a host could have written")

    def test_a_tiled_images_tiles_are_kept(self):
        document = _document(
            [
                {"id": "Tex", "type": "Picture", "image": {"file": "C:/t/a.<UDIM>.png", "tiles": [1001, 1002]}},
                {"id": "Shader", "type": "Surface"},
            ],
            [("Tex", "Color", "Shader", "Base Color")],
        )
        self.assertEqual(MaterialWalk.graph(document, TABLE)["nodes"][0]["tiles"], [1001, 1002])
        self.assertEqual(self._read(document)["maps"], [{"channel": "baseColor", "file": "C:/t/a.<UDIM>.png"}])

    def test_a_kind_can_follow_what_the_node_holds(self):
        def through(node):
            return self._read(
                _document(
                    [{"id": "Tex", "type": "Picture", "image": {"file": "h.png"}}, node, {"id": "Shader", "type": "Surface"}],
                    [("Tex", "Color", "N", "Height"), ("N", "Normal", "Shader", "Normal")],
                )
            )

        self.assertEqual(through({"id": "N", "type": "Relief"})["maps"][0]["channel"], "bump")
        self.assertEqual(through({"id": "N", "type": "Relief", "values": {"interp": 1}})["maps"][0]["channel"], "normal")

    def test_a_node_the_table_gives_no_kind_is_listed_as_it_is(self):
        """A split in another mode, and a type the table lacks: each is named
        by its own type, and what it feeds is unread."""
        for node in ({"id": "S", "type": "Split", "settings": {"mode": "HSV"}}, {"id": "S", "type": "Noise"}):
            with self.subTest(type=node["type"]):
                document = _document(
                    [{"id": "Tex", "type": "Picture", "image": {"file": "p.png"}}, node, {"id": "Shader", "type": "Surface"}],
                    [("Tex", "Color", "S", "Color"), ("S", "Green", "Shader", "Roughness")],
                )
                reading = self._read(document)
                self.assertEqual(reading["maps"], [])
                self.assertIn(node["type"], reading["unread"][0])

    def test_a_split_in_its_own_mode_is_read(self):
        document = _document(
            [
                {"id": "Tex", "type": "Picture", "image": {"file": "p.png"}},
                {"id": "S", "type": "Split", "settings": {"mode": "RGB"}},
                {"id": "Shader", "type": "Surface"},
            ],
            [("Tex", "Color", "S", "Color"), ("S", "Green", "Shader", "Roughness")],
        )
        self.assertEqual(self._read(document)["maps"], [{"channel": "roughness", "file": "p.png", "output": "g"}])

    def test_a_shader_input_no_channel_takes_is_said(self):
        document = _document(
            [{"id": "Tex", "type": "Picture", "image": {"file": "t.png"}}, {"id": "Shader", "type": "Surface"}],
            [("Tex", "Color", "Shader", "Tangent")],
        )
        reading = self._read(document)
        self.assertEqual(reading["maps"], [])
        self.assertEqual(len(reading["unread"]), 1)
        self.assertIn("Tangent", reading["unread"][0])
        self.assertEqual(MaterialReading.check(reading), [])

    def test_a_shader_input_its_row_sets_aside_is_not_said(self):
        """An input a host feeds for itself (a lookup table, the engine's own
        holder of a packed map) is no map of the material nobody could place."""
        table = dict(TABLE, Surface=dict(TABLE["Surface"], inputs=dict(TABLE["Surface"]["inputs"], Lookup=None)))
        document = _document(
            [{"id": "Tex", "type": "Picture", "image": {"file": "t.png"}}, {"id": "Shader", "type": "Surface"}],
            [("Tex", "Color", "Shader", "Lookup"), ("Tex", "Color", "Shader", "Base Color")],
        )
        reading = MaterialWalk.read(MaterialWalk.graph(document, table), name="m")
        self.assertEqual(reading["maps"], [{"channel": "baseColor", "file": "t.png"}])
        self.assertNotIn("unread", reading)

    def test_a_group_is_opened(self):
        """A group's tree is listed under the group's id, joined to the graph
        through its own input and output nodes."""
        tree = _document(
            [
                {"id": "In", "type": "TreeIn"},
                {"id": "Grime", "type": "Picture", "image": {"file": "grime.png"}},
                {"id": "Flip", "type": "Flip"},
                {"id": "Out", "type": "TreeOut"},
            ],
            [("In", "Gloss", "Flip", "Color"), ("Flip", "Color", "Out", "Rough"), ("Grime", "Color", "Out", "Dirt")],
        )
        document = _document(
            [
                {"id": "Tex", "type": "Picture", "image": {"file": "gloss.png"}},
                {"id": "Wear", "type": "Bundle", "tree": tree},
                {"id": "Shader", "type": "Surface"},
            ],
            [("Tex", "Color", "Wear", "Gloss"), ("Wear", "Rough", "Shader", "Roughness"), ("Wear", "Dirt", "Shader", "Base Color")],
        )
        graph = MaterialWalk.graph(document, TABLE)
        self.assertEqual(
            [n["id"] for n in graph["nodes"]], ["Tex", "Wear/Grime", "Wear/Flip", "Shader"],
            "the group and its tree's input and output nodes are joins, not nodes",
        )
        reading = MaterialWalk.read(graph, name="m")
        self.assertEqual(
            sorted(reading["maps"], key=lambda m: m["channel"]),
            [
                {"channel": "baseColor", "file": "grime.png"},
                {"channel": "roughness", "file": "gloss.png", "scale": -1.0, "bias": 1.0},
            ],
        )

    def test_a_group_in_a_group_is_opened_too(self):
        inner = _document(
            [{"id": "Pic", "type": "Picture", "image": {"file": "deep.png"}}, {"id": "Out", "type": "TreeOut"}],
            [("Pic", "Color", "Out", "Color")],
        )
        outer = _document(
            [{"id": "Inner", "type": "Bundle", "tree": inner}, {"id": "Out", "type": "TreeOut"}],
            [("Inner", "Color", "Out", "Result")],
        )
        document = _document(
            [{"id": "Outer", "type": "Bundle", "tree": outer}, {"id": "Shader", "type": "Surface"}],
            [("Outer", "Result", "Shader", "Base Color")],
        )
        self.assertEqual(self._read(document)["maps"], [{"channel": "baseColor", "file": "deep.png"}])

    def test_a_group_input_nothing_feeds_states_nothing(self):
        tree = _document(
            [{"id": "In", "type": "TreeIn"}, {"id": "Out", "type": "TreeOut"}], [("In", "Color", "Out", "Color")]
        )
        document = _document(
            [{"id": "G", "type": "Bundle", "tree": tree}, {"id": "Shader", "type": "Surface"}],
            [("G", "Color", "Shader", "Base Color")],
        )
        reading = self._read(document)
        self.assertEqual(reading["maps"], [])
        self.assertNotIn("unread", reading, "a group's own default is a value, not a map nobody could place")

    def test_only_the_shader_named_is_the_shader(self):
        """A graph with two nodes of the shader's type: the host says which
        one the material renders through, and the other is no shader."""
        document = _document(
            [
                {"id": "A", "type": "Picture", "image": {"file": "a.png"}},
                {"id": "B", "type": "Picture", "image": {"file": "b.png"}},
                {"id": "Live", "type": "Surface"},
                {"id": "Spare", "type": "Surface"},
            ],
            [("A", "Color", "Live", "Base Color"), ("B", "Color", "Spare", "Base Color")],
        )
        self.assertEqual(self._read(document, shader="Live")["maps"], [{"channel": "baseColor", "file": "a.png"}])
        both = self._read(document)
        self.assertEqual(both["maps"], [])
        self.assertIn("baseColor", both["unread"][0])

    def test_the_document_is_left_as_it_was(self):
        document = _document(
            [{"id": "Tex", "type": "Picture", "image": {"file": "a.png"}}, {"id": "Shader", "type": "Surface"}],
            [("Tex", "Color", "Shader", "Base Color")],
        )
        before = copy.deepcopy(document)
        MaterialWalk.graph(document, TABLE)
        self.assertEqual(document, before)


#: A host's shader whose row says which of its inputs holds which value of the
#: family: most by the number as it is, one in another unit by its scale, one
#: under either of two names (a version of the host renamed it), and a color
#: beside the sampler that takes its map.
VALUED = {
    "Picture": TABLE["Picture"],
    "Glossy": {
        "kind": "shader",
        "inputs": {"Tint": "baseColor", "Sampler": "baseColor", "Rough": "roughness", "Glow": "emission"},
        "values": {
            "Tint": "base_color",
            "Rough": "roughness",
            "Level": {"name": "specular_weight", "scale": 2.0},
            "Glow": "emission_color",
            "Old Glow": "emission_color",
            "Glow Strength": "emission_weight",
        },
    },
}

_TEX = {"id": "Tex", "type": "Picture", "image": {"file": "a.png"}}


class TestValuesRead(unittest.TestCase):
    """A shader row's ``values``: the inputs that hold the family's values,
    read into the reading's ``props``."""

    def _read(self, values, links=(), nodes=(), shader=None, **kwargs):
        document = _document([*nodes, {"id": "Shader", "type": "Glossy", "values": values}], list(links))
        return MaterialWalk.read(MaterialWalk.graph(document, VALUED, shader=shader), name="m", **kwargs)

    def test_each_value_is_read_under_the_familys_name(self):
        reading = self._read({"Tint": [0.2, 0.4, 0.6], "Rough": 0.25, "Sheen": 3.0})
        self.assertEqual(reading["props"], {"base_color": [0.2, 0.4, 0.6], "roughness": 0.25})
        self.assertEqual(MaterialReading.check(reading), [])

    def test_a_value_in_another_unit_is_scaled(self):
        self.assertEqual(self._read({"Level": 0.25})["props"], {"specular_weight": 0.5})

    def test_a_color_is_three_numbers(self):
        # A host's color with an alpha, and one its API hands back as a list of one.
        self.assertEqual(self._read({"Tint": [0.2, 0.4, 0.6, 1.0]})["props"], {"base_color": [0.2, 0.4, 0.6]})
        self.assertEqual(self._read({"Tint": [[0.2, 0.4, 0.6]]})["props"], {"base_color": [0.2, 0.4, 0.6]})

    def test_what_is_no_number_is_left_out(self):
        self.assertNotIn("props", self._read({"Tint": "red", "Rough": None, "Level": True, "Glow": [1, "x", 0]}))

    def test_a_shader_with_no_values_states_none(self):
        self.assertNotIn("props", self._read({}))

    def test_a_value_whose_input_a_node_feeds_is_left_out(self):
        noise = {"id": "Noise", "type": "Cloud"}
        reading = self._read({"Tint": [1, 0, 0], "Rough": 0.5}, [("Noise", "Color", "Shader", "Rough")], [noise])
        self.assertEqual(reading["props"], {"base_color": [1.0, 0.0, 0.0]})

    def test_a_value_one_component_of_whose_input_is_fed_is_left_out(self):
        link = {"source": "Tex", "output": "Color", "target": "Shader", "input": "TintR", "input_of": ["Tint", 0]}
        document = _document([_TEX, {"id": "Shader", "type": "Glossy", "values": {"Tint": [1, 0, 0], "Rough": 0.5}}], [])
        document["links"] = [link]
        self.assertEqual(MaterialWalk.read(MaterialWalk.graph(document, VALUED))["props"], {"roughness": 0.5})

    def test_a_value_on_a_channel_a_map_drives_is_left_out(self):
        # The map is on the channel's sampler: the color beside it is not what shows.
        reading = self._read({"Tint": [1, 0, 0], "Rough": 0.5}, [("Tex", "Color", "Shader", "Sampler")], [_TEX])
        self.assertEqual(reading["maps"], [{"channel": "baseColor", "file": "a.png"}])
        self.assertEqual(reading["props"], {"roughness": 0.5})

    def test_a_weight_no_channel_holds_stays_beside_the_map(self):
        reading = self._read({"Glow": [1, 1, 1], "Glow Strength": 2.0}, [("Tex", "Color", "Shader", "Glow")], [_TEX])
        self.assertEqual(reading["props"], {"emission_weight": 2.0})

    def test_values_handed_in_stand_over_the_graphs(self):
        reading = self._read({"Tint": [1, 1, 1], "Rough": 0.25}, props={"roughness": 0.9})
        self.assertEqual(reading["props"], {"base_color": [1.0, 1.0, 1.0], "roughness": 0.9})

    def test_only_the_materials_shader_states_values(self):
        other = {"id": "Other", "type": "Glossy", "values": {"Rough": 0.9, "Level": 1.0}}
        reading = self._read({"Rough": 0.25}, nodes=[other], shader="Shader")
        self.assertEqual(reading["props"], {"roughness": 0.25})

    def test_a_table_asks_for_the_inputs_its_values_are_read_from(self):
        self.assertEqual(
            MaterialWalk.asks(VALUED), ("Glow", "Glow Strength", "Level", "Old Glow", "Rough", "Tint")
        )


class TestValuesSet(unittest.TestCase):
    """``MaterialWalk.inputs``: a reading's values as a shader's inputs hold
    them, by the same row they are read by."""

    ROW = VALUED["Glossy"]

    def test_each_value_goes_to_the_input_that_holds_it(self):
        self.assertEqual(
            MaterialWalk.inputs(self.ROW, {"base_color": [0.2, 0.4, 0.6], "roughness": 0.25}),
            {"Tint": [0.2, 0.4, 0.6], "Rough": 0.25},
        )

    def test_a_scaled_value_is_set_in_the_hosts_unit(self):
        self.assertEqual(MaterialWalk.inputs(self.ROW, {"specular_weight": 0.5}), {"Level": 0.25})

    def test_every_input_that_holds_a_value_is_named(self):
        # Two names of one value: the host sets the one its version has.
        self.assertEqual(
            MaterialWalk.inputs(self.ROW, {"emission_color": [1, 0, 0]}),
            {"Glow": [1.0, 0.0, 0.0], "Old Glow": [1.0, 0.0, 0.0]},
        )

    def test_what_a_reading_states_beside_a_map_is_all_there_is_to_set(self):
        """A reading states no value on a channel one of its maps drives, so
        its values are set as they come: the weight beside an emission map,
        and no color under it."""
        reading = TestValuesRead()._read(
            {"Glow": [1, 1, 1], "Glow Strength": 2.0}, [("Tex", "Color", "Shader", "Glow")], [_TEX]
        )
        self.assertEqual(MaterialWalk.inputs(self.ROW, reading["props"]), {"Glow Strength": 2.0})

    def test_a_value_the_shader_has_no_input_for_is_not_set(self):
        self.assertEqual(MaterialWalk.inputs(self.ROW, {"coat_weight": 1.0, "roughness": 0.3}), {"Rough": 0.3})

    def test_a_base_weight_the_shader_has_no_input_for_goes_into_its_color(self):
        props = {"base_color": [0.8, 0.4, 0.2], "base_weight": 0.5}
        self.assertEqual(MaterialWalk.inputs(self.ROW, props), {"Tint": [0.4, 0.2, 0.1]})

    def test_an_emission_weight_the_shader_has_no_input_for_goes_into_its_color(self):
        """As a base weight does: a shader with an emission color alone shows
        the color times the weight, so an emission at weight 0 stays dark
        (2026-12-04 review: the weight was dropped, and the color glowed)."""
        row = {"kind": "shader", "values": {"Glow": "emission_color"}}
        for weight, shown in ((0.0, [0.0, 0.0, 0.0]), (2.0, [2.0, 1.0, 0.0])):
            with self.subTest(weight=weight):
                props = {"emission_color": [1.0, 0.5, 0.0], "emission_weight": weight}
                self.assertEqual(MaterialWalk.inputs(row, props), {"Glow": shown})

    def test_a_base_weight_the_shader_holds_is_set_as_it_is(self):
        row = {"kind": "shader", "values": {"Tint": "base_color", "Weight": "base_weight"}}
        props = {"base_color": [0.8, 0.4, 0.2], "base_weight": 0.5}
        self.assertEqual(MaterialWalk.inputs(row, props), {"Tint": [0.8, 0.4, 0.2], "Weight": 0.5})

    def test_what_is_read_is_what_is_set(self):
        held = {"Tint": [0.2, 0.4, 0.6], "Rough": 0.25, "Level": 0.3, "Glow": [1.0, 0.5, 0.0], "Glow Strength": 4.0}
        document = _document([{"id": "Shader", "type": "Glossy", "values": held}], [])
        props = MaterialWalk.read(MaterialWalk.graph(document, VALUED))["props"]
        self.assertEqual(MaterialWalk.inputs(self.ROW, props), {**held, "Old Glow": [1.0, 0.5, 0.0]})

    def test_a_row_of_no_values_sets_nothing(self):
        self.assertEqual(MaterialWalk.inputs({"kind": "shader"}, {"roughness": 0.3}), {})
        self.assertEqual(MaterialWalk.inputs(self.ROW, None), {})


class TestATint(unittest.TestCase):
    """What an image gives, scaled and offset before anything else reads it, is its tint: a
    multiply and add right after it, the color a multiply takes, or what it does itself. A
    color's three were lost, unsaid. Added: 2026-12-22"""

    COLOR = [1.0, 0.5, 0.25]

    def _graph(self, *nodes, links=(), tint=None):
        image = {"id": "tex", "kind": "image", "file": "s.png", **({"tint": tint} if tint else {})}
        return {"nodes": [image, *nodes, {"id": "surface", "kind": "shader"}], "links": [*links, ("over", "out", "surface", "baseColor")]}

    def _maps(self, graph):
        return MaterialWalk.read(graph, name="m")["maps"]

    def test_a_multiply_and_add_right_after_an_image_is_its_tint(self):
        graph = self._graph({"id": "over", "kind": "multiply_add", "values": {"b": self.COLOR, "c": [0.0, 0.1, 0.0]}}, links=[("tex", "rgb", "over", "a")])
        (stated,) = self._maps(graph)
        self.assertEqual(stated, {"channel": "baseColor", "file": "s.png", "tint": {"scale": self.COLOR, "bias": [0.0, 0.1, 0.0]}})
        self.assertEqual(MaterialWalk.tints(graph), {"baseColor": ("over", {"scale": "b", "bias": "c"})})
        self.assertEqual(MaterialWalk.gains(graph), {}, "a tint is no gain")

    def test_past_another_node_it_is_none_and_is_said(self):
        graph = self._graph(
            {"id": "flip", "kind": "invert"},
            {"id": "over", "kind": "multiply_add", "values": {"b": self.COLOR}},
            links=[("tex", "rgb", "flip", "in"), ("flip", "out", "over", "a")],
        )
        reading = MaterialWalk.read(graph, name="m")
        self.assertEqual(reading["maps"], [])
        self.assertIn("scales and offsets", reading["unread"][0])

    def test_a_color_an_image_is_multiplied_by_is_its_tint_and_one_number_its_gain(self):
        links = [("tex", "rgb", "over", "a")]
        graph = self._graph({"id": "over", "kind": "multiply", "values": {"b": self.COLOR}}, links=links)
        self.assertEqual(self._maps(graph)[0]["tint"], {"scale": self.COLOR})
        self.assertEqual(MaterialWalk.tints(graph), {"baseColor": ("over", {"scale": "b"})})
        (gray,) = self._maps(self._graph({"id": "over", "kind": "multiply", "values": {"b": [0.5] * 3}}, links=links))
        self.assertEqual((gray.get("scale"), "tint" in gray), (0.5, False))

    def test_a_color_the_scene_sets_apart_is_a_tint_though_its_three_are_one_now(self):
        links = [("tex", "rgb", "over", "a"), ("set", "out", "over", "b")]
        for apart in (False, True):
            with self.subTest(apart=apart):
                (stated,) = self._maps(self._graph({"id": "over", "kind": "multiply"}, {"id": "set", "kind": "value", "value": [0.5] * 3, "apart": apart}, links=links))
                self.assertEqual("tint" in stated, apart)

    def test_an_image_tints_its_color_and_its_alpha_each_its_own_way(self):
        tint = {"rgb": {"scale": self.COLOR, "bias": [0.0] * 3}}
        for output, own in (("rgb", True), ("a", False), ("gray", False)):
            graph = {"nodes": self._graph(tint=tint)["nodes"], "links": [("tex", output, "surface", "baseColor")]}
            with self.subTest(output):
                self.assertEqual("tint" in self._maps(graph)[0], own)
                self.assertEqual(MaterialWalk.tints(graph), {"baseColor": ("tex", {})} if own else {})

    def test_an_images_own_and_a_nodes_after_it_are_the_two_as_one(self):
        own = {"rgb": {"scale": [2.0] * 3, "bias": [1.0, 0.0, 0.0]}}
        graph = self._graph({"id": "over", "kind": "multiply_add", "values": {"b": self.COLOR, "c": [0.0, 0.1, 0.0]}}, links=[("tex", "rgb", "over", "a")], tint=own)
        self.assertEqual(self._maps(graph)[0]["tint"], {"scale": [2.0, 1.0, 0.5], "bias": [1.0, 0.1, 0.0]})
        self.assertEqual(MaterialWalk.tints(graph), {}, "no one node holds it")


class TestMapsThatShareANode(unittest.TestCase):
    """One node that lays the images of several maps was built as one each: what drives it
    drove one of them. A map says whose placement is its own too. Added: 2026-12-22"""

    LAID = {"scale": [2.0, 1.0]}

    def _shares(self, *images):
        nodes = [{"id": f"tex{n}", "kind": "image", "uv": dict(self.LAID), **image} for n, image in enumerate(images)]
        links = [(node["id"], "rgb", "surface", channel) for node, channel in zip(nodes, ("baseColor", "roughness"))]
        maps = MaterialWalk.read({"nodes": [*nodes, {"id": "surface", "kind": "shader"}], "links": links}, name="m")["maps"]
        return [stated["uv"].get("shares") for stated in maps]

    def test_two_images_one_node_lays(self):
        self.assertEqual(self._shares({"file": "a.png", "placer": "lay"}, {"file": "b.png", "placer": "lay"}), [None, "baseColor"])

    def test_two_nodes_that_lay_two_images_alike_need_no_word(self):
        self.assertEqual(self._shares({"file": "a.png", "placer": "one"}, {"file": "b.png", "placer": "two"}), [None, None])

    def test_two_nodes_that_lay_one_file_alike_now_and_the_scene_moves_stay_two(self):
        one, two = {"file": "a.png", "placer": "one"}, {"file": "a.png", "placer": "two"}
        self.assertEqual(self._shares(one, two), [None, None])
        self.assertEqual(self._shares({**one, "moves": True}, two), [None, "roughness"])
        self.assertEqual(self._shares(one, {**two, "moves": True}), [None, "roughness"])


class TestMapsThatShowOneSequence(unittest.TestCase):
    """Which image of a sequence a map shows was no part of a reading. Added: 2026-12-23"""

    def _maps(self, *images):
        nodes = [{"id": f"tex{n}", "kind": "image", "file": "reel.0001.png", **image} for n, image in enumerate(images)]
        links = [(nodes[min(at, len(nodes) - 1)]["id"], "rgb", "surface", channel) for at, channel in enumerate(("baseColor", "roughness"))]
        return MaterialWalk.read({"nodes": [*nodes, {"id": "surface", "kind": "shader"}], "links": links}, name="m")["maps"]

    def test_two_maps_of_one_node_say_so_where_the_scene_moves_it(self):
        plays = {"image": 2, "start": 5}
        self.assertEqual([stated["sequence"] for stated in self._maps({"sequence": plays})], [plays, plays])
        self.assertEqual([stated["sequence"] for stated in self._maps({"sequence": plays, "sequence_moves": True})], [plays, {**plays, "shares": "baseColor"}])

    def test_two_nodes_that_show_one_now_and_the_scene_moves_stay_two(self):
        still = {"sequence": {"image": 2}}
        self.assertEqual([stated["sequence"].get("shares") for stated in self._maps(still, dict(still))], [None, None])
        self.assertEqual([stated["sequence"].get("shares") for stated in self._maps({**still, "sequence_moves": True}, dict(still))], [None, "roughness"])

    def test_an_image_that_is_no_sequence_says_none(self):
        self.assertNotIn("sequence", self._maps({})[0])


class TestTheUnitAnInputIsHeldIn(unittest.TestCase):
    """A weight a shader holds as half of a reading's was no number a rig could drive.
    Added: 2026-12-22"""

    def test_a_scale_and_an_offset_say_it_and_any_other_form_does_not(self):
        row = {"values": {"metalness": "metallic", "level": {"name": "specular_weight", "scale": 2.0}, "transparency": {"name": "opacity", "form": "inverse"}, "power": {"name": "roughness", "form": "shininess"}}}
        self.assertEqual(
            MaterialWalk.units(row),
            {"metalness": ("metallic", 1.0, 0.0), "level": ("specular_weight", 2.0, 0.0), "transparency": ("opacity", -1.0, 1.0)},
        )
        self.assertEqual(MaterialWalk.units(None), {})


if __name__ == "__main__":
    unittest.main()

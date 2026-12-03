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


#: A host's table, in a host's own words: its node types, and its names for
#: their outputs and inputs.
TABLE = {
    "Picture": {"kind": "image", "outputs": {"Color": "rgb", "Alpha": "a"}},
    "Split": {
        "kind": {"by": "mode", "kinds": {"RGB": "separate"}},
        "outputs": {"Red": "r", "Green": "g", "Blue": "b"},
        "inputs": {"Color": "in"},
    },
    "Flip": {"kind": "invert", "outputs": {"Color": "out"}, "inputs": {"Color": "in"}},
    "Tangent": {"kind": "normal_map", "outputs": {"Normal": "out"}, "inputs": {"Color": "in"}},
    "Relief": {
        "kind": {"by": "interp", "kinds": {"1": "normal_map"}, "else": "bump"},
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


class TestWhereAMapComesFrom(unittest.TestCase):
    """A host asks which of its own nodes drives a channel (to read that
    node's placement, or to rebind it): the walk names the node."""

    def test_each_channel_names_the_image_node_behind_it(self):
        case = MaterialCorpus.case("packed_by_channel")
        self.assertEqual(MaterialWalk.images(_graph(case)), {"roughness": "tex", "metallic": "tex"})

    def test_a_bump_names_its_height_map_under_the_bump_channel(self):
        self.assertEqual(MaterialWalk.images(_graph(MaterialCorpus.case("bump"))), {"bump": "tex"})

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


if __name__ == "__main__":
    unittest.main()

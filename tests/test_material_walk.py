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


if __name__ == "__main__":
    unittest.main()

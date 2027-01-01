# coding=utf-8
"""The names of a Maya scene's nodes, which a namespace, or two of them, may be a part of: what a rig calls a node by, what
is made out of a name, and names an id spells alike. ``fixtures/ma_names_apart.ma.gz`` is one rig five times, as Maya 2025
imported it: under its own names, in ``one``, ``two`` and ``two:sub``, and with ``one_`` before each name."""

import gzip
import re
import sys
import tempfile
import unittest
from pathlib import Path

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_mutes import MaMutes
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_rigging import MaRigBuilder
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_text import MaText

FIXTURES = Path(__file__).parent / "fixtures"
#: What each copy of the rig in the fixture has before its names.
COPIES = ("", "one:", "two:", "two:sub:", "one_")


def fixture(name):
    return MaText.parse(gzip.decompress((FIXTURES / f"{name}.ma.gz").read_bytes()))


class TestOneRigByFiveNames(unittest.TestCase):
    """Added: 2026-12-30, for a spline IK in a namespace that gained a parent constraint on its way home, and what
    else a search for its kind found."""

    @classmethod
    def setUpClass(cls):
        cls.scene = fixture("ma_names_apart")
        cls.graph = MaRigReading(MaTextScene(cls.scene)).graph()

    def test_each_node_has_an_id_of_its_own_and_its_name_by_it(self):
        """Bug: ``one:lead`` and ``one_lead`` were one node of the graph, so a constraint to the one held to the other."""
        nodes, graph = self.graph["nodes"], ptk.RigGraph.from_dict(self.graph)
        self.assertEqual(len({node["id"] for node in nodes}), len(nodes))
        self.assertEqual(len({node["path"] for node in nodes}), len(nodes))
        for node in nodes:
            if not node["id"].startswith("#"):
                self.assertEqual(graph.leaf(node["id"]), node["path"].rpartition("|")[2])
        self.assertEqual({node["id"] for node in nodes if node["path"] in ("|one:rig", "|one_rig")}, {"/one_rig", "/one_rig_1"})

    def test_each_is_told_as_the_plain_one_is(self):
        graph, told = ptk.RigGraph.from_dict(self.graph), {}
        for record in graph.records:
            called = record.called(graph.leaf)
            before = next(copy for copy in ("two:sub:", "two:", "one:", "one_", "") if f" on {copy}" in called)
            told.setdefault(before, []).append((record.op, called.replace(before, "") if before else called, sorted(set(record.params) - {"effector"})))  # Maya's own number for it names it in no namespace alone
        self.assertEqual(set(told), set(COPIES))
        for copy in COPIES[1:]:
            self.assertEqual(sorted(map(repr, told[copy])), sorted(map(repr, told[""])), copy)


class TestANameManyHave(unittest.TestCase):
    """Added: 2026-12-31. A thousand groups with a child of one name each took 13 s to name."""

    @staticmethod
    def told(text):
        scene = MaTextScene(text)
        return [scene.name(node) for node in text.nodes.values() if node.type == "transform"]

    @staticmethod
    def parts(count):
        """*count* assemblies, in each a group and in that a part, both of one name."""
        return MaText.parse("".join(f'createNode transform -n "at{n}";\ncreateNode transform -n "geo" -p "at{n}";\ncreateNode transform -n "part" -p "|at{n}|geo";\n' for n in range(count)).encode())

    def test_each_is_told_by_the_shortest_path_that_ends_at_it_alone(self):
        text = self.parts(2)
        said = 'createNode transform -n "lone";\ncreateNode transform -n "part" -p "lone";\ncreateNode transform -n "part";\ncreateNode network -n "geo";\n'
        (lone,), more = text.find("lone") or (None,), MaText.parse(said.encode())
        self.assertIsNone(lone)
        self.assertEqual(self.told(text), ["at0", "at0|geo", "at0|geo|part", "at1", "at1|geo", "at1|geo|part"])
        self.assertEqual(self.told(more), ["lone", "lone|part", "|part"])
        self.assertEqual([MaTextScene(more).name(node) for node in more.find("geo")], ["geo"])

    def test_one_hung_twice_and_one_at_another_place_are_told_as_they_are_read(self):
        text = self.parts(2)
        (part,), (other,) = text.find("at0|geo|part"), text.find("at1")
        text.hang(part, other)
        scene = MaTextScene(text)
        self.assertEqual([scene.name(node) for node in text.find("part")], ["at0|geo|part", "at1|geo|part"])
        self.assertEqual(scene.name(scene._at(text.chains(part.id)[1])), "|at1|part")

    def test_a_node_made_renamed_moved_or_dropped_since_is_counted(self):
        text = self.parts(2)
        name = lambda path: MaTextScene(text).name(text.find(path)[0])  # noqa: E731
        self.assertEqual(name("at0|geo"), "at0|geo")
        text.rename(text.find("at1")[0], "at9")
        self.assertEqual(name("at9|geo"), "at9|geo")
        text.drop(text.find("at9|geo")[0].id)
        self.assertEqual((name("at0|geo"), name("at0|geo|part")), ("geo", "part"))
        text.make("transform", "geo", text.find("at9")[0])
        self.assertEqual(name("at0|geo"), "at0|geo")
        top = text.make("transform", "top")
        text.hang(text.find("at0")[0], top, [text.find("at0")[0].id])
        self.assertEqual((name("at0|geo"), name("at0")), ("at0|geo", "at0"))

    def test_to_name_them_all_costs_their_number_once(self):
        few, many = (self.calls(self.parts(count)) for count in (50, 400))
        self.assertLess(many / few, 12)  # 8 times the parts

    def calls(self, text):
        """How many calls it takes to name the nodes of *text*, whatever else the machine does."""
        count = 0

        def meet(_frame, event, _arg):
            nonlocal count
            count += event in ("call", "c_call")

        self.told(self.parts(3))  # what is worked out once is
        sys.setprofile(meet)
        try:
            self.told(text)
        finally:
            sys.setprofile(None)
        return count


class TestNamesMadeOfNames(unittest.TestCase):
    def test_siblings_spelled_alike_are_told_apart(self):
        alike = ptk.UsdLayers.told_apart
        self.assertEqual(alike(["one:hand", "one:foot", "hand"]), {})
        self.assertEqual(alike(["one:hand", "one_hand"]), {"one:hand": "one_hand_1"})  # the one called so keeps it
        self.assertEqual(alike(["b a", "b:a", "b_a_1"]), {"b:a": "b_a_2"})  # none is, and a name another has is passed by
        self.assertEqual(alike(["one:hand"] * 2), {})

    def test_an_id_with_a_number_finds_its_name(self):
        graph = ptk.RigGraph(nodes=[ptk.RigNode(id="/one_hand_1", path="|one:hand"), ptk.RigNode(id="/one_hand", path="|one_hand"), ptk.RigNode(id="/hand_2", path="|hand_2")])
        self.assertEqual([graph.leaf(node.id) for node in graph.nodes], ["one:hand", "one_hand", "hand_2"])

    def test_a_name_after_two_is_in_the_namespace_of_the_first(self):
        after = MaText.named_after
        self.assertEqual(after("mute_{}_{}", "one:hand", "two:lift"), "one:mute_hand_lift")
        self.assertEqual(after("{}_{}", "hand", "two:lift"), "hand_lift")

    def test_a_weight_is_called_after_its_target_with_no_namespace(self):
        """Bug: the attribute a constraint is given for it was named with the target's namespace in it, which Maya refuses."""
        text = MaText.new()
        nodes = [text.make("transform", f"one:{name}") for name in ("lead", "far", "cube")]
        graph = MaRigReading(MaTextScene(text)).graph()
        lead, far, cube = (f"/one_{name}" for name in ("lead", "far", "cube"))
        record = {
            "id": "rec", "shape": "transform", "op": "blend", "name": "one:mix", "target": {"id": cube, "channels": ["translate", "rotate"]},
            "sources": [{"id": node_id, "role": "space", "weight": 0.5} for node_id in (lead, far)],
        }  # fmt: skip
        said = MaRigBuilder(text).build({**graph, "nodes": [{"id": id, "path": f"|{node.name}"} for id, node in zip((lead, far, cube), nodes)], "records": [record]}, nodes)
        self.assertEqual(said["built"], ["rec"], said["report"])
        self.assertEqual([attr for attr in text.find("one:mix")[0].added if re.search(r"W\d$", attr)], ["leadW0", "farW1"])

    def test_an_attribute_a_person_calls_by_a_word_of_ours_is_its_own(self):
        """Bug: one called ``drawn``, ``stated`` or ``limit`` was looked for on the node's shape, in what a light says or among
        its limits, for a plug of those starts with that word."""
        text = MaText.new()
        dial, reads = text.make("transform", "dial"), text.make("transform", "reads")
        for name in ("drawn", "stated", "limit"):
            text.say(dial, f'addAttr -ci true -k true -sn "{name}" -ln "{name}" -at "double"')
        graph = MaRigReading(MaTextScene(text)).graph()
        links = [("/reads.translate.x", "/dial.drawn"), ("/dial.stated", "/reads.translate.y"), ("/dial.limit", "/reads.translate.z")]
        records = [{"id": f"r{at}", "shape": "channel", "op": "linear", "target": to, "sources": [{"plug": by, "role": "a"}], "params": {"scale": 2.0, "offset": 0.0}} for at, (to, by) in enumerate(links)]
        said = MaRigBuilder(text).build({**graph, "nodes": [{"id": f"/{node.name}", "path": f"|{node.name}"} for node in (dial, reads)], "records": records}, [dial, reads])
        self.assertEqual(said["built"], ["r0", "r1", "r2"], said["report"])
        self.assertTrue({"stated", "limit"} <= set(dial.sources) and "drawn" in dial.outs)

    def test_a_muted_channel_is_named_in_the_namespace(self):
        text = MaText.new()
        hand = text.make("transform", "one:hand")
        self.assertTrue(MaMutes.write(text, MaEval(text), hand, "translateX", ptk.KeyCurve([ptk.CurveKey(1.0, 0.0), ptk.CurveKey(9.0, 2.0)])))
        self.assertEqual([node.name for node in text.nodes.values() if node.type == "mute"], ["one:mute_hand_translateX"])

    def test_keys_of_a_second_curve_are_called_after_it_at_home(self):
        """Bug: they were called after the first, whose attribute they had ridden, the second's namespace in that."""
        text = MaText.new()
        ring = text.make("transform", "one:ring")
        first, cross = (text.make("nurbsCurve", f"one:{name}", ring) for name in ("ringShape", "crossShape"))
        text.say(cross, 'addAttr -ci true -k true -sn "reach" -ln "reach" -at "double"')
        keys = text.make("animCurveTU", "one:crossShape_reach")
        text.run(keys, "ktv[]", ["1", "0", "9", "2"], 2)
        text.wire(keys, "o", cross, "reach")
        ptk.MaSeveralCurves(text, MaEval(text)).fold()
        text.rename(keys, f"{first.name}_{next(name for name in first.added if name.endswith('_reach'))}")  # as home makes them
        ptk.MaSeveralCurves(text, MaEval(text)).part()
        self.assertEqual((keys.name, [text.nodes[uid].name for uid, _into in keys.outs["output"]]), ("one:crossShape_reach", ["one:crossShape"]))


class TestLayersOfANamespace(unittest.TestCase):
    KEYS = ptk.KeyCurve([ptk.CurveKey(1.0, 0.0), ptk.CurveKey(9.0, 2.0)])

    def written(self, base, *layers):
        text = MaText.new()
        if base:
            text.make("animLayer", base, None, 'setAttr ".ovrd" yes')
        cube = text.make("transform", "one:cube")
        ptk.MaLayers.write(text, layers, {(cube, "translateX"): [(None, self.KEYS), *((layer, self.KEYS) for layer in layers)]})
        with tempfile.TemporaryDirectory() as folder:
            return MaText.load(text.write(str(Path(folder) / "layers.ma")))

    def test_the_layer_under_all_is_told_by_its_place(self):
        """Bug: it was looked for by Maya's own name for it, so one of a namespace, or one a person named, was a layer
        that plays over itself."""
        for base in ("", "one:BaseAnimation", "ground"):
            with self.subTest(base=base):
                text = self.written(base, ptk.AnimationLayer("one:lift", weight=0.5))
                layers = ptk.MaLayers(MaEval(text))
                self.assertEqual([layer.name for layer in layers.held.values()], ["one:lift"])
                self.assertEqual(ptk.MaLayers.base(text).name, base or "BaseAnimation")
                self.assertEqual(len([node for node in text.nodes.values() if node.type == "animLayer"]), 2)
                self.assertEqual([node.name for node in text.nodes.values() if node.type.startswith("animBlendNode")], ["one:cube_translateX_lift"])

    def test_a_layer_that_only_holds_others_is_there_again(self):
        """Bug: Maya puts the layers of a file it imports in one that plays nothing (``one:AnimLayerRoot``); it was
        lost, and each it held was told of its keys as a clip too, for naming it."""
        held = [ptk.AnimationLayer(name, weight=0.5, own={"parentLayer": "one:AnimLayerRoot"}) for name in ("one:lift", "one:sway")]
        text = self.written("", *held)
        values = MaEval(text)
        layers = ptk.MaLayers(values)
        made = {node.name: node for node in text.nodes.values() if node.type == "animLayer"}
        self.assertEqual(sorted(made), ["BaseAnimation", "one:AnimLayerRoot", "one:lift", "one:sway"])
        self.assertEqual([ptk.MaLayers.says(values, made[layer.name], "parentLayer", "one:AnimLayerRoot") for layer in held], [True, True])
        self.assertIs(layers.holder(made["one:AnimLayerRoot"]), made["BaseAnimation"])
        values.go(9.0)
        self.assertAlmostEqual(values.number(text.find("one:cube")[0], "translateX"), 4.0)


if __name__ == "__main__":
    unittest.main()

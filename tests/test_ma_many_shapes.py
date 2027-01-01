# !/usr/bin/python
# coding=utf-8
"""A transform that draws more than one thing: each past the first has a transform of its own as the
file is read (``MaManyShapes.part``), and its shapes hang under the one again as a file is written
(``MaManyShapes.join``). Held to what Maya wrote (``fixtures/ma_many.ma.gz``)."""

import gzip
import json
import os
import shutil
import tempfile
import unittest

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_scene import MaTextScene

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_many")


class TestManyShapes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp(prefix="ptk_many_")
        cls.path = os.path.join(cls.folder, "many.ma")
        with gzip.open(FIXTURE + ".ma.gz", "rb") as packed, open(cls.path, "wb") as plain:
            shutil.copyfileobj(packed, plain)
        with gzip.open(FIXTURE + ".json.gz", "rt", encoding="utf-8") as held:
            cls.truth = json.load(held)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)

    @staticmethod
    def tree(text):
        """``{a transform: [[a shape's type, its name], ...]}`` in order, of all but Maya's own cameras."""
        held = [node for node in text.nodes.values() if text.is_a(node, "transform") and not node.shared]
        return {node.name: [[text.nodes[kid].type, text.nodes[kid].name] for kid in node.children if text.is_a(text.nodes[kid], "shape")] for node in held}

    def folded(self):
        text = ptk.MaText.load(self.path)
        many = ptk.MaManyShapes(MaTextScene(text, ptk.MaEval(text)))
        many.part()
        return text, many

    def test_each_thing_lands_on_a_node_of_its_own(self):
        nodes = ptk.MaReading(self.path).nodes
        by = {held.path: held for held in nodes.nodes.values()}
        kinds = {path: held.drawn.type if held.drawn is not None else held.locator and held.locator.type for path, held in by.items()}
        for path, kind in {
            "|lamp": "mesh", "|lamp|bulbShape": "pointLight", "|shade": "nurbsSurface", "|shade|glowShape": "pointLight",
            "|frame": "nurbsCurve", "|frame|panelShape": "areaLight", "|pair": "pointLight", "|pair|farShape": "spotLight",
            "|cage": "mesh", "|cage|ringShape": "nurbsCurve", "|twins": "mesh", "|twins|twoShape": "mesh", "|all": "mesh",
            "|all|sheetShape": "nurbsSurface", "|all|bandShape": "nurbsCurve", "|all|sunShape": "directionalLight", "|knee": None,
            "|knee|kneeShape": "mesh", "|twice|sparkShape": "pointLight", "|again|sparkShape": "pointLight", "|lamp|tip": "locator",
        }.items():  # fmt: skip
            self.assertEqual(kinds.get(path, "not there"), kind, path)
        self.assertEqual([shape.name for shape in by["|cage|ringShape"].curves], ["ringShapeShape", "rungShape"], "curves are drawn as one")

    def test_a_node_is_a_lights_only_where_it_draws_no_more(self):
        """What a light's node is told by (its own frame, no pivot) is not a mesh's that has one beside it."""
        nodes = ptk.MaReading(self.path).nodes
        by = {held.path: uid for uid, held in nodes.nodes.items()}
        self.assertFalse(any(nodes.frames_own(by[path]) for path in ("|lamp", "|shade", "|frame", "|all", "|dim")))
        self.assertTrue(all(nodes.frames_own(by[path]) for path in ("|lamp|bulbShape", "|pair", "|frame|panelShape", "|lamp|own")))
        self.assertIsNotNone(nodes.origin(by["|lamp"]), "it turns about its pivot")

    def test_what_is_parted_says_so_and_what_a_person_hung_there_does_not(self):
        nodes = ptk.MaReading(self.path).nodes
        said = {held.path: nodes.node_type(uid) for uid, held in nodes.nodes.items()}
        self.assertEqual({path for path, kind in said.items() if kind == ptk.MaManyShapes.KIND}, {
            "|lamp|bulbShape", "|shade|glowShape", "|frame|panelShape", "|pair|farShape", "|cage|ringShape", "|twins|twoShape", "|all|sheetShape",
            "|all|bandShape", "|all|sunShape", "|dim|offShape", "|knee|kneeShape", "|twice|sparkShape", "|again|sparkShape",
        })  # fmt: skip
        self.assertEqual(ptk.MaReading(self.path).unread(), [], "nothing is left out")

    def test_a_curve_something_goes_by_or_bends_alone_is_one(self):
        """Bugs, fixed 2026-12-30: what ran along the second curve of a control started along the first, and what
        bent one of them moved none, or all."""
        for name, want in {
            "ma_curve_ways": {"way|wayArc", "way|wayRing", "limb|limbArc"},
            "ma_curve_bends": {"pts|ptsBox", "clu|cluBox", "ski|skiBox", "ble|bleBox", "all|allBox", "arm|armBox"},
        }.items():
            with self.subTest(name), gzip.open(os.path.join(os.path.dirname(FIXTURE), f"{name}.ma.gz"), "rb") as packed:
                text = ptk.MaText.parse(packed.read())
                read = MaTextScene(text, ptk.MaEval(text))
                ptk.MaPlayedSteps(read).fold()  # points that play are bent by what plays them
                many = ptk.MaManyShapes(read)
                many.part()
                self.assertEqual({"|".join(text.nodes[at].name for at in (text.nodes[uid].parents[0], uid)) for uid in many.parted}, want)

    def test_joined_again_they_are_as_they_were(self):
        was = ptk.MaText.load(self.path)
        text, many = self.folded()
        self.assertEqual(self.tree(was)["lamp"], [["mesh", "lampShape"], ["pointLight", "bulbShape"]])
        self.assertEqual(self.tree(text)["lamp"], [["mesh", "lampShape"]])
        ptk.MaManyShapes.join(text, [text.nodes[uid] for uid in many.parted])
        self.assertEqual({name: sorted(held) for name, held in self.tree(text).items()}, {**{name: sorted(held) for name, held in self.tree(was).items()}, "cage": [["mesh", "cageShape"], ["nurbsCurve", "ringShape"], ["nurbsCurve", "rungShape"]]})
        path = os.path.join(self.folder, "joined.ma")
        text.write(path)
        wires = lambda held: sorted((held.path_to(wire.source), wire.out, held.path_to(wire.target), wire.into.split("[")[0]) for wire in held.wires)  # noqa: E731
        self.assertEqual(wires(ptk.MaText.load(path)), wires(was), "each wire where it was, an instance's own too")

    def test_one_that_says_more_stays_a_node(self):
        for what, change in {
            "moved": lambda text, node: text.put(node, "t", 1.0, 0.0, 0.0, kind="double3"),
            "given something": lambda text, node: text.give(node, "tag", 2.5),
            "keyed": lambda text, node: text.wire(text.make("animCurveTL", "keys"), "o", node, "tx"),
            "holding a node": lambda text, node: text.make("transform", "held", node),
        }.items():
            with self.subTest(what):
                text, _many = self.folded()
                node = text.find("glowShape")[0]
                change(text, node)
                ptk.MaManyShapes.join(text, [node])
                self.assertEqual([kid.name for kid in map(text.nodes.get, text.find("shade")[0].children)], ["shadeShape", "glowShape"])

    def test_whether_it_shows_goes_with_its_shape(self):
        text, _many = self.folded()
        node, other = text.find("glowShape")[0], text.find("offShape")[0]
        text.put(node, "v", False)
        ptk.MaManyShapes.join(text, [node, other])
        self.assertEqual([text.find(name)[0].type for name in ("glowShape", "offShape")], ["pointLight", "pointLight"])
        values = ptk.MaEval(text)
        self.assertEqual([values.get(text.find(name)[0], "visibility") for name in ("glowShape", "offShape", "shade")], [False, False, True])


if __name__ == "__main__":
    unittest.main()

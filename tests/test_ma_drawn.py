#!/usr/bin/python
# coding=utf-8
"""What a rig sets of what a node draws, its shape's own numbers and its shape's switch, is
said as a plug of the node (``<node>.drawn.<attribute>``), and built from what was said. The
scenes were written by Maya (``fixtures/ma_drawn``, ``fixtures/ma_shown``)."""

import gzip
import os
import tempfile
import unittest

import pythontk as ptk
from pythontk import MaEval, MaNodes, MaRigBuilder, MaText

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class TestDrawn(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def unpacked(self, name):
        path = os.path.join(self.folder.name, f"{name}.ma")
        with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        return path

    @staticmethod
    def leaf(plug):
        return plug.rsplit("/", 1)[-1]

    def said(self, graph):
        """``{what a record sets: what it reads}`` of the records on what a node draws, or off it."""
        rows = {self.leaf(r["target"]): sorted(self.leaf(s["plug"]) for s in r["sources"]) for r in graph["records"]}
        return {target: sources for target, sources in rows.items() if any(".drawn." in plug for plug in (target, *sources))}

    def test_a_number_a_rig_sets_of_a_shape_is_said_of_the_node_that_draws_it(self):
        self.assertEqual(
            self.said(ptk.MaReading(self.unpacked("ma_drawn")).graph()),
            {
                "box.drawn.overrideDisplayType": ["ctl.meshDisplay"],
                "box.drawn.overrideColorR": ["ctl.size"],
                "box.drawn.wear": ["ctl.size"],
                "mark.drawn.overrideColor": ["ctl.hue"],
                "hip.drawn.overrideColor": ["ctl.hue"],
                "box.translate.y": ["mark.drawn.lift"],
                "box.translate.x": ["hip.drawn.sway"],
            },
        )

    def test_a_shape_s_moving_switch_is_said_apart_from_its_node_s_own(self):
        said = self.said(ptk.MaReading(self.unpacked("ma_shown")).graph())
        sets = {"ctl.show": ("wired", "leaf", "both", "hip", "pair", "heel", "mark", "grip"), "ctl.fk": ("one", "two", "three")}
        self.assertEqual(said, {f"{name}.drawn.visibility": [plug] for plug, names in sets.items() for name in names})

    def test_a_switch_is_one_where_one_thing_or_like_keys_set_every_shape(self):
        scene = MaText.load(self.unpacked("ma_shown"))
        blinks = lambda: {held.node.name for uid, held in nodes.nodes.items() if nodes.blinks(uid)}  # noqa: E731
        nodes = MaNodes(MaEval(scene), [n for n in scene.nodes.values() if not n.parents and scene.is_a(n, "transform")])
        moving = {"wired", "leaf", "both", "keyed", "hip", "pair", "heel", "one", "two", "three", "pulse", "late", "mark", "beam", "post", "grip"}
        self.assertEqual(blinks(), moving)
        ends = [(scene.find(name)[0], "visibility") for name in ("pairShape", "pairShape1")]
        scene.unwire(ends[1:])  # one shape switched, its other shape not
        nodes = MaNodes(MaEval(scene), [n for n in scene.nodes.values() if not n.parents and scene.is_a(n, "transform")])
        self.assertNotIn("pair", blinks())
        for uneven, like in ((0.0, True), (1.0, False)):
            scene = MaText.load(self.unpacked("ma_shown"))
            ends = [(scene.find(name)[0], "visibility") for name in ("pairShape", "pairShape1")]
            scene.unwire(ends)
            for at, (shape, plug) in enumerate(ends):
                curve = scene.make("animCurveTU", f"{shape.name}_visibility")
                scene.run(curve, "ktv[]", [repr(v) for v in (1.0, 1.0, 5.0 + at * uneven, 0.0)], 2)
                scene.wire(curve, "o", shape, plug)
            nodes = MaNodes(MaEval(scene), [n for n in scene.nodes.values() if not n.parents and scene.is_a(n, "transform")])
            self.assertEqual("pair" in blinks(), like)

    def test_what_was_said_is_built_on_the_shapes_and_said_again(self):
        for name in ("ma_drawn", "ma_shown"):
            with self.subTest(name):
                path = self.unpacked(name)
                graph, scene = ptk.MaReading(path).graph(), MaText.load(path)
                sent = self.said(graph)
                graph["records"] = [r for r in graph["records"] if ".drawn." in r["target"]]
                values, shapes = MaEval(scene), [node for node in scene.nodes.values() if scene.is_a(node, "shape")]
                ends = [(s, plug) for s in shapes for plug in list(s.sources) if not (values.source(s, plug) or [s])[0].type.startswith("animCurveT")]
                self.assertGreaterEqual(len(ends), 4)
                scene.unwire(ends)
                built = MaRigBuilder(scene).build(graph, [n for n in scene.nodes.values() if scene.is_a(n, "transform")])
                self.assertEqual(sorted(built["built"]), sorted(r["id"] for r in graph["records"]), built["report"])
                self.assertEqual(self.said(ptk.MaReading(scene.write(os.path.join(self.folder.name, "again.ma"))).graph()), sent)


if __name__ == "__main__":
    unittest.main()

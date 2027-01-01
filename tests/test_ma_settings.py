# !/usr/bin/python
# coding=utf-8
"""``MaEval.settings``: what a ``.ma`` sets of a node that no other app has a word for; and what a
mesh's creases, a row of numbers and a choice by its word are in the text."""

import os
import tempfile
import unittest

import pythontk as ptk

HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'
QUAD = '\tsetAttr -s 4 ".vt[0:3]"  0 0 0 1 0 0 1 1 0 0 1 0;\n\tsetAttr -s 4 ".ed[0:3]"  0 1 0 1 2 0 2 3 0 3 0 0;\n\tsetAttr -ch 4 ".fc[0]" -type "polyFaces" f 4 0 1 2 3 ;\n'


class MaSettingsTest(unittest.TestCase):
    def values(self, text):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        path = os.path.join(holder.name, "scene.ma")
        with open(path, "w", encoding="utf-8") as held:
            held.write(HEAD + text)
        return ptk.MaEval(ptk.MaText.load(path))

    def told(self, said, node_type="transform"):
        values = self.values(f'createNode {node_type} -n "a";\n{said}')
        return sorted(values.settings(values.scene.find("a")[0]))

    def test_what_a_person_sets_is_told(self):
        cases = {
            "a color": ('\tsetAttr ".ove" yes;\n\tsetAttr ".ovc" 13;\n', "transform", ["overrideColor", "overrideEnabled"]),
            "one number of a vector": ('\tsetAttr ".oclrg" 0.5;\n', "transform", ["outlinerColor"]),
            "a limit in force": ('\tsetAttr ".mntl" -type "double3" -5 -1 -1 ;\n\tsetAttr ".mtxe" yes;\n', "transform", ["minTransLimit", "minTransXLimitEnable"]),
            "a limit that is off": ('\tsetAttr ".mnrl" -type "double3" -360 -360 -360 ;\n', "joint", []),
            "where it stands": ('\tsetAttr ".t" -type "double3" 1 2 3 ;\n\tsetAttr ".v" no;\n\tsetAttr ".ro" 3;\n', "transform", []),
            "what it is made with": ('\tsetAttr ".ovc" 0;\n', "transform", []),
            "what Maya sets of each it makes": ('\tsetAttr ".vir" yes;\n\tsetAttr ".vif" yes;\n\tsetAttr ".dcc" -type "string" "Ambient+Diffuse";\n', "mesh", []),
            "a rounding of what it is made with": ('\tsetAttr ".pa" -type "double3" 5.0089561379920224e-06 -1.2e-20 0 ;\n', "joint", []),
            "a turn a person prefers": ('\tsetAttr ".pa" -type "double3" 0 0 5 ;\n', "joint", ["preferredAngle"]),
            "a renderer's say": ('\tsetAttr ".ai_subdiv_type" 1;\n', "mesh", ["aiSubdivType"]),
            "one keyed": ('createNode animCurveTU -n "c";\n\tsetAttr -s 2 ".ktv[0:1]"  1 1 24 2;\nconnectAttr "c.o" "a.lls";\n', "transform", []),
        }
        for name, (said, node_type, want) in cases.items():
            with self.subTest(name):
                self.assertEqual(self.told(said, node_type), want)

    def test_one_a_layer_or_a_rig_says_is_not_its_own(self):
        values = self.values('createNode transform -n "a";\n\tsetAttr ".ovc" 4;\ncreateNode displayLayer -n "l";\n\tsetAttr ".c" 6;\nconnectAttr "l.c" "a.ovc";\n')
        self.assertEqual(values.settings(values.scene.find("a")[0]), {})

    def test_creases(self):
        values = self.values(
            f'createNode mesh -n "a";\n{QUAD}\tsetAttr ".cd" -type "dataPolyComponent" Index_Data Edge 2 0 3 2 0 ;\n\tsetAttr ".cvd" -type "dataPolyComponent" Index_Data Vertex 1 3 1.5 ;\n'
        )
        mesh = ptk.MaMesh.of(values, values.scene.find("a")[0])
        self.assertEqual((mesh.edge_creases, mesh.point_creases), ({0: 3.0}, {3: 1.5}))

    def test_what_plays_is_said_at_each_frame_with_the_keys_behind_it(self):
        """A value worked out of a keyed one is said over the whole span its keys play; the
        curve behind it is as a person set it, and one nothing moves is no replay."""
        values = self.values(
            'createNode transform -n "dial";\n\taddAttr -ci true -k true -sn "grip" -ln "grip" -at "double";\n'
            'createNode multDoubleLinear -n "twice";\n\tsetAttr ".i2" 2;\ncreateNode transform -n "led";\ncreateNode transform -n "still";\n'
            'createNode animCurveTU -n "c";\n\tsetAttr ".tan" 2;\n\tsetAttr -s 2 ".ktv[0:1]"  1 0 5 4;\n'
            'connectAttr "c.o" "dial.grip";\nconnectAttr "dial.grip" "twice.i1";\nconnectAttr "twice.o" "led.tx";\n'
        )
        nodes = ptk.MaNodes(values, [node for node in values.scene.nodes.values() if node.type == "transform"], (1.0, 5.0))
        led, still = (values.scene.find(name)[0] for name in ("led", "still"))
        said = nodes.replays({"led": ([led], lambda: values.number(led, "translateX")), "still": ([still], lambda: 0.0)})
        self.assertEqual(list(said), ["led"])
        self.assertEqual((said["led"].frames, [round(value, 6) for value in said["led"].said]), ([1, 2, 3, 4, 5], [0.0, 2.0, 4.0, 6.0, 8.0]))
        self.assertEqual([[(key.time, key.value) for key in curve.keys] for curve in said["led"].keys], [[(1.0, 0.0), (5.0, 4.0)]])

    def test_an_attribute_a_plug_in_gives_is_lacking_until_it_is_added(self):
        """Arnold's own on Maya's nodes are there only while it is loaded: a file that sets
        one adds it. Those of its own nodes, and Maya's, are never added."""
        text = ptk.MaText.new()
        light, node = text.make("pointLight", "a"), text.make("transform", "b")
        self.assertTrue(text.lacks(light, "aiRadius"))
        self.assertTrue(text.lacks(node, "grip"))
        self.assertFalse(text.lacks(node, "translateX"))
        text.give(light, "aiRadius", 0.5)
        self.assertFalse(text.lacks(light, "aiRadius"))

    def test_what_is_given_is_read(self):
        text = ptk.MaText.new()
        node = text.make("transform", "a")
        shape = text.make("mesh", "aShape", node)
        given = {"pair": [0.5, 1.5], "count": [1, 2, 3, 4], "place": [1.0, 2.0, 3.0], "word": "x"}
        for name, value in given.items():
            text.give(node, name, value)
        text.give(shape, "aiSubdivType", "catclark")
        text.give(node, "useObjectColor", "Indexed")
        with self.assertRaises(ValueError):
            text.give(shape, "aiSubdivType", "none of them")
        with tempfile.TemporaryDirectory() as home:
            path = os.path.join(home, "a.ma")
            text.write(path)
            nodes = ptk.MaReading(path).nodes
        uid = next(iter(nodes.nodes))
        self.assertEqual(nodes.notes(uid), {**given, "useObjectColor": "Indexed"})
        back = nodes.scene.find("aShape")[0]
        self.assertEqual(nodes.values.get(back, "aiSubdivType"), 1)


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""``MaSky``: a sky dome of a ``.ma`` as the world it lights, and one written of a world."""

import math
import os
import tempfile
import unittest

import numpy as np

import pythontk as ptk

HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'
FLAT = 'createNode transform -n "sky"{under};\n{said}createNode aiSkyDomeLight -n "skyShape" -p "sky";\n\tsetAttr ".sc" -type "float3" 0.2 0.4 0.6 ;\n'
SKY = FLAT + 'createNode file -n "file1";\n\tsetAttr ".ftn" -type "string" "sky.hdr";\nconnectAttr "file1.oc" "skyShape.sc";\n'
TURNED = '\tsetAttr ".r" -type "double3" 0 30 0 ;\n'
KEYED = 'createNode animCurveTA -n "spin";\n\tsetAttr -s 2 ".ktv[0:1]"  1 0 24 720;\nconnectAttr "spin.o" "sky.ry";\n'


class MaSkyTest(unittest.TestCase):
    def reading(self, text):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        path, image = (os.path.join(holder.name, name) for name in ("sky.ma", "sky.hdr"))
        with open(image, "wb"):
            pass  # it need only be there
        with open(path, "w", encoding="utf-8") as held:
            held.write(HEAD + text.replace("sky.hdr", image.replace("\\", "/")))
        return ptk.MaReading(path)

    def test_a_turn_there_and_back(self):
        for up in "yz":
            for angles in ((0, 0, 0), (0, 70, 0), (20, -35, 140)):
                turn = np.array(ptk.MaMatrix.rotation([math.radians(a) for a in angles])).reshape(4, 4)[:3, :3].T
                with self.subTest(up=up, angles=angles):
                    seen = ptk.MaSky.seen(turn, up)
                    self.assertAlmostEqual(np.linalg.det(seen), 1.0)
                    np.testing.assert_allclose(ptk.MaSky.turned(seen, up), turn, atol=1e-12)

    def test_the_center_of_an_image_faces_where_its_dome_does(self):
        """A dome's image looks out of its Z; a world's center lies along X (``MaLights.dome``'s
        ``center``, held to a render of each)."""
        np.testing.assert_allclose(ptk.MaSky.seen(np.eye(3), "y") @ [0, -1, 0], [1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(ptk.MaSky.seen(np.eye(3), "y") @ [0, 0, 1], [0, 0, 1], atol=1e-12)

    def test_an_angle_says_what_its_turn_does(self):
        for angle in (0.0, 30.0, 200.0):
            turn = np.array(ptk.MaMatrix.rotation([0, math.radians(angle), 0])).reshape(4, 4)[:3, :3].T
            about = math.radians(ptk.MaSky.about(angle))
            want = [[math.cos(about), -math.sin(about), 0], [math.sin(about), math.cos(about), 0], [0, 0, 1]]
            np.testing.assert_allclose(ptk.MaSky.seen(turn, "y"), want, atol=1e-12)

    def test_one_that_is_only_turned_is_no_node(self):
        reading = self.reading(SKY.format(under="", said=TURNED))
        sky = reading.sky()
        self.assertTrue(sky.alone and sky.seat is None and sky.centered)
        self.assertEqual(sky.said["name"], "sky")
        self.assertAlmostEqual(sky.said["angle"], 30.0)
        self.assertEqual([held.name for held in reading.nodes.nodes.values()], [])

    def test_one_that_holds_more_keeps_its_node(self):
        rig = 'createNode transform -n "rig";\n{}'
        cases = {
            "moved": (SKY.format(under="", said='\tsetAttr ".t" -type "double3" 0 5 0 ;\n'), False),
            "sized": (SKY.format(under="", said='\tsetAttr ".s" -type "double3" 2 2 2 ;\n'), True),
            "holds another": (SKY.format(under="", said="") + 'createNode transform -n "kid" -p "sky";\n', True),
            "read": (SKY.format(under="", said="") + 'createNode transform -n "kid";\nconnectAttr "sky.r" "kid.r";\n', True),
            "given to": (SKY.format(under="", said='\taddAttr -ci true -sn "mood" -ln "mood" -at "double";\n'), True),
            "under one that is moved": (rig.format('\tsetAttr ".t" -type "double3" 3 0 0 ;\n') + SKY.format(under=' -p "rig"', said='\tsetAttr ".v" no;\n\tsetAttr ".v" yes;\n\tsetAttr ".s" -type "double3" 1 1 2 ;\n'), False),
        }
        for name, (text, centered) in cases.items():
            with self.subTest(name):
                reading = self.reading(text)
                sky = reading.sky()
                self.assertFalse(sky.alone)
                self.assertEqual((sky.seat.name, sky.centered), ("sky", centered))
                self.assertIn("sky", [held.name for held in reading.nodes.nodes.values()])

    def test_one_of_one_color_has_no_turn(self):
        """No turn shows on one color, and no world holds one: a dome that has one keeps its
        node, which does, and one that has none is that world."""
        sky = self.reading(FLAT.format(under="", said="")).sky()
        self.assertTrue(sky.alone)
        self.assertFalse({"turn", "angle"} & set(sky.said))
        for name, text in (("turned", FLAT.format(under="", said=TURNED)), ("keyed", FLAT.format(under="", said="") + KEYED)):
            with self.subTest(name):
                sky = self.reading(text).sky()
                self.assertEqual((sky.alone, sky.seat.name), (False, "sky"))

    def test_one_under_a_node_keeps_its_own(self):
        """A dome that stands still in what it is seen from sits on that node only where it
        has its name."""
        for name, nodes in (("rig", ["rig"]), ("sky", ["rig", "sky"])):
            with self.subTest(name):
                text = ptk.MaText.new()
                rig = text.make("transform", "rig")
                ptk.MaLanding(text, {"rig": [rig]}).land(sky={"name": name, "strength": 1.0, "color": [0.2, 0.3, 0.6], "seat": "rig"})
                self.assertEqual(sorted(node.name for node in text.nodes.values() if node.type == "transform" and not node.default), nodes)

    def test_what_plays_it(self):
        sky = self.reading(SKY.format(under="", said=TURNED) + KEYED).sky()
        self.assertTrue(sky.alone)
        self.assertAlmostEqual(max(said["angle"] for said in sky.replay.said), 720.0)
        self.assertEqual([len(curve.keys) for curve in sky.replay.keys], [2])

    def test_a_hidden_one_lights_nothing(self):
        reading = self.reading(SKY.format(under="", said='\tsetAttr ".v" no;\n'))
        self.assertIsNone(reading.sky())
        self.assertEqual([held.name for held in reading.nodes.nodes.values()], ["sky"])
        self.assertTrue(any("sky" in said for said in reading.notices))

    def test_written_and_read_back(self):
        said = {"name": "Dusk", "strength": 2.0, "exposure": 1.0, "color": [0.2, 0.3, 0.6], "attrs": {"resolution": 512, "mood": "calm"}}
        text = ptk.MaText.new()
        ptk.MaLanding(text, {}).land(sky=said)
        with tempfile.TemporaryDirectory() as home:
            path = os.path.join(home, "dusk.ma")
            text.write(path)
            back = ptk.MaReading(path).sky()
        self.assertTrue(back.alone)
        self.assertNotIn("angle", back.said)
        np.testing.assert_allclose(back.said["color"], said["color"], atol=1e-6)
        self.assertEqual({name: back.said[name] for name in ("name", "strength", "exposure", "attrs")}, {name: said[name] for name in ("name", "strength", "exposure", "attrs")})


if __name__ == "__main__":
    unittest.main()

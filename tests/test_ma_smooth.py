# !/usr/bin/python
# coding=utf-8
"""``MaSmooth``: what Maya's smooth mesh preview says of a mesh in a ``.ma``, and the settings that
have Maya show a cage as another app does. What the two apps draw by the same settings was measured
in Maya 2025 and Blender 5.1: the same points, at levels 1 to 3."""

import itertools
import os
import tempfile
import unittest

import numpy as np

import pythontk as ptk
from pythontk import MaSmooth

HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'
#: Two faces side by side; ``{}``: whether the edge between them is hard, then what the mesh is set to.
PAIR = """createNode transform -n "a";
createNode mesh -n "aShape" -p "a";
\tsetAttr ".vir" yes;
\tsetAttr ".vif" yes;
{}\tsetAttr -s 6 ".vt[0:5]"  0 0 0 1 0 0 2 0 0 0 1 0 1 1 0 2 1 0;
\tsetAttr -s 7 ".ed[0:6]"  0 1 1 1 2 1 3 4 1 4 5 1 0 3 1 1 4 {} 2 5 1;
\tsetAttr -s 2 -ch 8 ".fc[0:1]" -type "polyFaces" f 4 0 5 -3 -5 f 4 1 6 -4 -6 ;
"""
FOLLICLE = 'createNode follicle -n "f";\nconnectAttr "aShape.outMesh" "f.inm";\nconnectAttr "aShape.wm" "f.iwm";\n'


def said(**settings):
    return "".join(f'\tsetAttr ".{name}" {value};\n' for name, value in settings.items())


class SmoothTest(unittest.TestCase):
    def values(self, text):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        path = os.path.join(holder.name, "scene.ma")
        with open(path, "w", encoding="utf-8") as held:
            held.write(HEAD + text)
        return ptk.MaEval(ptk.MaText.load(path))

    def held(self, text):
        values = self.values(text)
        return ptk.MaNodes(values, [node for node in values.scene.nodes.values() if not node.parents and values.scene.is_a(node, "transform")])

    def nodes(self, settings="", hard=False, more=""):
        nodes = self.held(PAIR.format(settings, int(not hard)) + more)
        return nodes, next(uid for uid, node in nodes.nodes.items() if node.name == "a")

    def shown(self, *args, **kwargs):
        nodes, uid = self.nodes(*args, **kwargs)
        return nodes.smooth(uid)

    def test_a_mesh_as_maya_makes_it_is_shown_by_its_cage(self):
        self.assertIsNone(self.shown())
        self.assertIsNone(self.shown(said(ai_subdiv_type=1)))

    def test_each_setting_is_what_maya_shows(self):
        cases = {
            "the preview, as key 3 turns it on": (said(dsm=2), MaSmooth(2, 2)),
            "with its cage, as key 2 does": (said(dsm=1), MaSmooth(2, 2)),
            "at a level": (said(dsm=2, lev=3), MaSmooth(3, 3)),
            "at another in a render": (said(dsm=2, lev=1, uspr="no", rsl=4), MaSmooth(1, 4)),
            "off, at a level for when it is on": (said(lev=3), MaSmooth(3, 3, False, False)),
            "a border with no corners": (said(dsm=2, ovb=2), MaSmooth(corners=False)),
            "a map that keeps nothing": (said(dsm=2, ofb=2), MaSmooth(keeps="nothing")),
            "a map as the cage's": (said(dsm=2, ofb=0), MaSmooth(keeps="everything")),
            "a map that keeps its corners": (said(dsm=2, ofb=1), MaSmooth(keeps="corners")),
            "a map that keeps its joints too": (said(dsm=2, ofb=1, ofc=1), MaSmooth(keeps="joints")),
            "Maya's older way": (said(dsm=2, ugsdt="no", sdt=0, bnr=2, kmb=0), MaSmooth(corners=False, keeps="nothing")),
            "that way picked, and not used": (said(dsm=2, sdt=0, bnr=2, peh=1), MaSmooth()),
        }
        for name, (settings, want) in cases.items():
            with self.subTest(name):
                self.assertEqual(self.shown(settings), want)

    def test_a_hard_edge_shows_soft_but_by_the_older_way_that_keeps_it(self):
        self.assertTrue(self.shown(said(dsm=2), hard=True).soft)
        self.assertTrue(self.shown(said(dsm=2, peh=1), hard=True).soft, "OpenSubdiv keeps none")
        self.assertTrue(self.shown(said(dsm=2, ugsdt="no", sdt=0), hard=True).soft)
        self.assertFalse(self.shown(said(dsm=2, ugsdt="no", sdt=0, peh=1), hard=True).soft)
        self.assertFalse(self.shown(said(dsm=2)).soft, "none is hard")

    def test_a_border_is_no_hard_edge(self):
        self.assertFalse(MaSmooth.parted([True, False, True], [0, 1, 1, 2]))
        self.assertTrue(MaSmooth.parted([True, False, True], [0, 1, 2, 2]))
        self.assertFalse(MaSmooth.parted([], []))

    def test_what_it_shows_by_does_not_ride_as_well_and_all_else_does(self):
        settings = said(dsm=2, lev=3, ovb=2, kb=1, ost=1)
        nodes, uid = self.nodes(settings)
        self.assertEqual(sorted(nodes.notes(uid, drawn=True)), ["keepBorder", "osdSmoothTriangles"])
        nodes, uid = self.nodes(said(dsm=1, ugsdt="no", sdt=3))
        self.assertEqual(nodes.notes(uid, drawn=True), {"displaySmoothMesh": "Base and Smooth Mesh", "useGlobalSmoothDrawType": False, "smoothDrawType": 3})

    def test_what_stands_on_it_stands_on_its_cage_which_is_shown(self):
        # Bug, fixed 2026-12-24: elsewhere a rivet stands on what is shown, so off by the rounding.
        nodes, uid = self.nodes(said(dsm=2, lev=1), more=FOLLICLE)
        self.assertEqual(nodes.smooth(uid), MaSmooth(1, 1, False, False))
        self.assertIn("displaySmoothMesh", nodes.notes(uid, drawn=True), "Maya shows it smooth: that rides")
        sentences = ptk.MaUnread(nodes.scene, nodes.values).sentences()
        self.assertEqual(len([line for line in sentences if "(a)" in line and "stands on" in line]), 1, sentences)

    def test_what_only_maya_smooths_by_is_told(self):
        for settings, name in ((said(dsm=2, ost=1), "osdSmoothTriangles"), (said(dsm=2, ugsdt="no", sdt=0, kb=1), "keepBorder")):
            nodes, _uid = self.nodes(settings)
            self.assertTrue(any(name in line for line in ptk.MaUnread(nodes.scene, nodes.values).sentences()))
        nodes, _uid = self.nodes(more='createNode transform -n "ctl";\n\taddAttr -ci true -k true -sn "lod" -ln "lod" -at "long";\nconnectAttr "ctl.lod" "aShape.lev";\n')
        self.assertTrue(any("smoothLevel" in line and "plays" in line for line in ptk.MaUnread(nodes.scene, nodes.values).sentences()))
        for settings in (said(ost=1), said(dsm=2, kb=1), said(dsm=2)):  # off, by the way that does not read it, none
            nodes, _uid = self.nodes(settings)
            self.assertFalse(ptk.MaUnread(nodes.scene, nodes.values).sentences())

    def test_the_words_say_the_same_again(self):
        """Every way to show one, stated and read: the same, but what Maya's older way of a hard
        edge has no word for, and what its render has no level for."""
        for levels, render, shown, rendered, corners, keeps, soft, hard in itertools.product((0, 1, 2, 5), (0, 2, 7), (0, 1), (0, 1), (0, 1), MaSmooth.MAPS, (0, 1), (0, 1)):
            how = MaSmooth(levels, render, bool(shown), bool(rendered), bool(corners), keeps, bool(soft and hard))
            read = MaSmooth.of(how.words(bool(hard)), bool(hard))
            if shown == rendered:
                want = how
            else:  # Maya has one switch: what is not shown is cut no times
                want = how._replace(levels=levels if shown else 0, render_levels=render if rendered else 0, shown=True, rendered=True)
            if hard and not soft and keeps in ("corners", "joints"):
                want = want._replace(keeps="borders")
            self.assertEqual(read, want, how)

    def test_what_a_file_said_is_said_again_where_it_still_holds(self):
        ridden = {"useGlobalSmoothDrawType": False, "smoothDrawType": 3, "keepMapBorders": "All", "displaySmoothMesh": "Base and Smooth Mesh"}
        told = MaSmooth(1, 1).told(ridden)
        self.assertEqual(told, {"useGlobalSmoothDrawType": 0, "smoothDrawType": 3, "keepMapBorders": 2, "displaySmoothMesh": 1, "smoothLevel": 1})
        self.assertEqual(MaSmooth.of(told), MaSmooth(1, 1))
        self.assertNotIn("displaySmoothMesh", MaSmooth(1, 1, False, False).told(ridden), "a person turned it off since")
        kept = MaSmooth(1, 1).told({"useGlobalSmoothDrawType": False, "smoothDrawType": 3}, hard=True)
        self.assertEqual(MaSmooth.of(kept, True), MaSmooth(1, 1), "a person softened no edge since: the way that keeps them is needed")

    def test_a_crease_counts_levels_there_and_the_root_of_their_share_here(self):
        # Measured on what each app shows of a cube and an open sheet, 0.0000 apart at each.
        levels = np.array([0.0, 0.5, 1.0, 2.5, 5.0, 10.0])
        shares = MaSmooth.share(levels)
        np.testing.assert_allclose(shares, [0.0, 0.223607, 0.316228, 0.5, 0.707107, 1.0], atol=1e-6)
        np.testing.assert_allclose(MaSmooth.level(shares), levels, atol=1e-12)
        self.assertEqual((MaSmooth.share(50.0), MaSmooth.share(-1.0)), (1.0, 0.0))

    def test_the_whole_scene_lands_as_it_says(self):
        import gzip

        with gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_smooth_preview.ma.gz"), "rt", encoding="utf-8") as held:
            nodes = self.held(held.read())
        found = {node.name: nodes.smooth(uid) for uid, node in nodes.nodes.items() if node.kind == "Mesh"}
        face = MaSmooth(2, 4, corners=False, keeps="joints")
        self.assertEqual(found, {"arm": MaSmooth(1, 1, soft=True), "face": face, "face_twin": face, "crate": MaSmooth(3, 3), "still": MaSmooth(3, 3, False, False, soft=True), "plain": None})


if __name__ == "__main__":
    unittest.main()

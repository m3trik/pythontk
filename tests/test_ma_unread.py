# !/usr/bin/python
# coding=utf-8
"""What the way in says of a ``.ma`` that lands near to Maya's, or stays behind (``MaUnread``): each was silent."""

import unittest

import pythontk as ptk

HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'
#: Two faces side by side, whose points 1 and 4 are on both; each face with UVs of its own in {sets}.
PAIR = (
    'createNode transform -n "cloth";\ncreateNode mesh -n "clothShape" -p "cloth";\n{smooth}{sets}'
    '\tsetAttr -s 6 ".vt[0:5]"  0 0 0 1 0 0 2 0 0 0 1 0 1 1 0 2 1 0;\n'
    '\tsetAttr -s 7 ".ed[0:6]"  0 1 1 1 2 1 3 4 1 4 5 1 0 3 1 1 4 1 2 5 1;\n'
    '\tsetAttr -s 2 -ch 8 ".fc[0:1]" -type "polyFaces" f 4 0 5 -3 -5 mu 0 4 {left} f 4 1 6 -4 -6 mu 0 4 {right};\n'
)
SHOWN = '\tsetAttr ".dsm" 2;\n'
UVS = '\tsetAttr ".uvst[0].uvsn" -type "string" "map1";\n\tsetAttr -s 8 ".uvst[0].uvsp[0:7]" -type "float2" 0 0 .5 0 1 0 0 1 .5 1 1 1 {} 0 {} 1;\n'
SEWN, CUT = dict(left="0 1 4 3", right="1 2 5 4"), dict(left="0 1 4 3", right="6 2 5 7")


def said(text):
    scene = ptk.MaText.parse((HEAD + text).encode())
    return ptk.MaUnread(scene, ptk.MaEval(scene)).sentences()


class TestMaps(unittest.TestCase):
    def test_a_seam_cut_and_not_moved_apart_is_named_on_a_mesh_shown_smooth(self):
        told = ["1 mesh (cloth) has a UV seam cut and not moved apart, which another app smooths as if it were sewn: move its two sides apart in Maya (map1)."]
        rows = (
            ("cut", SHOWN, 0.5, CUT, told),
            ("sewn", SHOWN, 0.5, SEWN, []),
            ("moved apart", SHOWN, 0.6, CUT, []),
            ("shown by its cage", "", 0.5, CUT, []),
            ("each corner kept", SHOWN + '\tsetAttr ".ofb" 0;\n', 0.5, CUT, []),
        )
        for what, smooth, at, loops, want in rows:
            with self.subTest(what):
                self.assertEqual(said(PAIR.format(smooth=smooth, sets=UVS.format(at, at), **loops)), want)

    def test_a_set_with_nothing_in_it_is_named(self):
        for what, held, want in (
            ("made by a person", '\tsetAttr ".uvst[1].uvsn" -type "string" "spare";\n\tsetAttr ".clst[0].clsn" -type "string" "tint";\n', ["2 sets (cloth.spare, cloth.tint) stay behind, empty (UV set, color set)."]),
            ("none", "", []),
        ):
            with self.subTest(what):
                self.assertEqual(said(PAIR.format(smooth="", sets=UVS.format(0.5, 0.5) + held, **SEWN)), want)
        bare = PAIR.format(smooth="", sets='\tsetAttr ".uvst[0].uvsn" -type "string" "map1";\n', left="", right="").replace(" mu 0 4 ", "")
        self.assertEqual(said(bare), [])  # Maya makes each mesh with that one


class TestCurves(unittest.TestCase):
    CURVE = 'createNode transform -n "a";\ncreateNode animCurveTL -n "a_translateY";\n\tsetAttr ".tan" {};\n{}\tsetAttr -s 3 ".ktv[0:2]"  1 0 10 5 24 0;\nconnectAttr "a_translateY.o" "a.ty";\n'

    def test_a_tangent_a_studio_may_have_its_own_script_for_is_named(self):
        sloped = "".join(f'\tsetAttr -s 3 ".k{way}{axis}[0:2]"  {value} {value} {value};\n' for way in "io" for axis, value in (("x", 1), ("y", 0)))
        (told,) = said(self.CURVE.format(29, ""))
        self.assertTrue(told.startswith("1 curve (a_translateY) plays Auto (Custom) tangents as Auto Ease"), told)
        self.assertEqual((said(self.CURVE.format(28, "")), said(self.CURVE.format(29, sloped))), ([], []))


class TestNames(unittest.TestCase):
    """What a file sets or wires by a name nothing read here has. Added: 2026-12-31"""

    BODY = 'createNode transform -n "a";\n{}createNode transform -n "b";\n'

    def test_an_attribute_no_node_has_is_named(self):
        """Bug: such a value, and such a wire, was dropped with no word."""
        rows = (
            ('connectAttr "a.bogus" "b.tx";\n', "1 attribute (a.bogus) is", "connectAttr"),
            ('connectAttr "nothing.tx" "a.tx";\nconnectAttr "a.tx" "b.bogus";\n', "2 attributes (nothing.tx, b.bogus) are", "connectAttr"),
            ('setAttr "a.bogus" 1;\nsetAttr "nothing.tx" 1;\nconnectAttr "a.tx" "|a|none.tx";\n', "3 attributes (a.bogus, nothing.tx, |a|none.tx) are", "connectAttr, setAttr"),
        )
        for wires, listed, verbs in rows:
            with self.subTest(wires):
                self.assertEqual(said(self.BODY.format("") + wires), [f"{listed} left out: no node read here has what the file names so ({verbs})."])
        self.assertEqual(said(self.BODY.format('\tsetAttr -k on ".bogus" 2;\n')), ["1 attribute (a.bogus) is left out: no node read here has what the file names so (setAttr)."])

    def test_what_is_said_otherwise_or_is_every_scenes_is_not(self):
        rows = (
            ("a node every scene has", 'select -ne :time1;\n\tsetAttr ".bogus" 1;\nconnectAttr ":noSuch1.msg" ":time1.bogus" -na;\n'),
            ("a plug-in's", 'createNode odd -n "c";\n\tsetAttr ".bogus" 1;\nconnectAttr "c.bogus" "a.tx";\n'),
            ("one the file adds", '\taddAttr -ln "own" -at "double";\n\tsetAttr ".own" 1;\nconnectAttr "b.own" "a.tx";\n'),
        )
        for what, more in rows:
            with self.subTest(what):
                self.assertEqual(said(self.BODY.format("") + more), [])

    def test_a_file_not_there_is_said_once(self):
        lost = 'file -r -ns "far" -rfn "farRN" -typ "mayaAscii" "O:/none/far.ma";\ncreateNode reference -n "farRN";\nsetAttr "far:hand.tx" 1;\nconnectAttr "far:hand.tx" "a.tx";\n'
        (told,) = said(self.BODY.format("") + lost)
        self.assertIn("1 referenced file(s) not read", told)


if __name__ == "__main__":
    unittest.main()

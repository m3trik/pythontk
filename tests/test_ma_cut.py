# !/usr/bin/python
# coding=utf-8
"""Some objects of a ``.ma`` cut out as a file of their own: ``MaCut``. What Maya makes of
one is held by its toolkit's ``test_hierarchy_sync.py``, which imports each."""

import os
import re
import shutil
import tempfile
import textwrap
import unittest

from pythontk import MaText
from pythontk import MaCut

HEAD = """\
    //Maya ASCII 2025 scene
    //Codeset: 1252
    requires maya "2024";
    requires -nodeType "aiStandardSurface" "mtoa" "5.3";
    currentUnit -l meter -a degree -t ntsc;
    fileInfo "application" "maya";
    """


class TestMaCut(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)

    def file(self, body, head=HEAD, name="whole.ma", end="// End of whole.ma\n"):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding="cp1252", newline="\n") as fh:
            fh.write(textwrap.dedent(head) + textwrap.dedent(body) + end)
        return path

    def cut(self, body, *paths, below=False):
        """The file the objects at *paths* are cut out as."""
        out = MaCut(self.file(body)).write(paths, os.path.join(self.folder, "part.ma"), below=below)
        with open(out, encoding=MaText.codec(out)) as fh:
            self.said = fh.read()
        return MaText.load(out)

    @staticmethod
    def made(text):
        """The nodes of the file by their first path."""
        nodes = [node for node in text.nodes.values() if not node.default]
        return sorted("|".join(text.nodes[uid].name for uid in text.chains(node.id)[0]) for node in nodes)

    TREE = """\
        createNode transform -n "top";
        	setAttr ".tx" 5;
        createNode transform -n "a" -p "top";
        	setAttr ".t" -type "double3" 1 2 3 ;
        createNode mesh -n "aShape" -p "a";
        	setAttr -s 2 ".vt[0:1]"  0 0 0 1 0 0;
        createNode transform -n "below" -p "a";
        createNode transform -n "b" -p "top";
        """

    # ------------------------------------------------------------------ what comes
    def test_an_object_comes_under_its_parents_without_what_is_beside_or_below_it(self):
        text = self.cut(self.TREE, "|top|a")
        self.assertEqual(self.made(text), ["top", "top|a", "top|a|aShape"])
        self.assertEqual(text.find("top")[0].values["translateX"], 5.0)
        self.assertIn('".vt[0:1]"  0 0 0 1 0 0', self.said, "a statement is written as it stands")

    def test_with_what_is_below_it_where_that_is_asked_for(self):
        self.assertIn("top|a|below", self.made(self.cut(self.TREE, "|top|a", below=True)))

    def test_one_file_read_once_gives_any_of_its_objects(self):
        cut = MaCut(self.file(self.TREE))
        for leaf in "ab":
            out = cut.write([f"|top|{leaf}"], os.path.join(self.folder, f"{leaf}.ma"))
            self.assertIn(f"top|{leaf}", self.made(MaText.load(out)))

    def test_what_an_object_is_worked_out_from_comes_and_what_reads_it_does_not(self):
        text = self.cut(
            """\
            createNode transform -n "goal";
            createNode transform -n "held";
            createNode transform -n "reader";
            createNode pointConstraint -n "aim" -p "held";
            createNode animCurveTL -n "keys";
            	setAttr -s 2 ".ktv[0:1]"  1 0 10 5;
            createNode animCurveTL -n "other";
            createNode script -n "runs";
            	setAttr ".b" -type "string" "print 1";
            connectAttr "keys.o" "goal.ty";
            connectAttr "goal.t" "aim.tg[0].tt";
            connectAttr "aim.ctx" "held.tx";
            connectAttr "held.ty" "reader.ty";
            connectAttr "other.o" "reader.tx";
            """,
            "|held",
        )
        self.assertEqual(self.made(text), ["goal", "held", "held|aim", "keys"])
        self.assertEqual(len(text.wires), 3)

    def test_a_material_comes_with_its_lists_and_without_its_other_wearers(self):
        text = self.cut(
            """\
            createNode transform -n "a";
            createNode mesh -n "aShape" -p "a";
            createNode transform -n "b";
            createNode mesh -n "bShape" -p "b";
            createNode lambert -n "paint";
            createNode shadingEngine -n "paintSG";
            createNode materialInfo -n "note";
            createNode file -n "picture";
            createNode objectSet -n "kept";
            createNode displayLayer -n "shown";
            select -ne :time1;
            	setAttr ".o" 7;
            connectAttr "shown.di" "a.do";
            connectAttr "aShape.iog" "paintSG.dsm" -na;
            connectAttr "bShape.iog" "paintSG.dsm" -na;
            connectAttr "a.iog" "kept.dsm" -na;
            connectAttr "picture.oc" "paint.c";
            connectAttr ":defaultColorMgtGlobals.cme" "picture.cme";
            connectAttr "paint.oc" "paintSG.ss";
            connectAttr "paintSG.msg" "note.sg";
            connectAttr "paintSG.pa" ":renderPartition.st" -na;
            connectAttr "paint.msg" ":defaultShaderList1.s" -na;
            connectAttr "picture.oc" ":lambert1.c";
            """,
            "|a",
        )
        self.assertEqual(self.made(text), ["a", "a|aShape", "paint", "paintSG", "picture"])
        self.assertIn('connectAttr "paintSG.pa" ":renderPartition.st" -na;', self.said)
        self.assertIn('connectAttr ":defaultColorMgtGlobals.cme" "picture.cme";', self.said)
        self.assertNotIn(":lambert1.c", self.said, "one of the scene's own nodes takes no value of the file's")
        self.assertNotIn("select -ne", self.said, "nor is anything set of one")

    def test_a_layer_brings_the_keys_of_what_was_asked_for_alone(self):
        text = self.cut(
            """\
            createNode transform -n "a";
            createNode transform -n "b";
            createNode animLayer -n "base";
            createNode animLayer -n "lay";
            createNode animBlendNodeAdditiveDL -n "mixA";
            createNode animBlendNodeAdditiveDL -n "mixB";
            connectAttr "base.csol" "lay.sslo";
            connectAttr "base.cdly[0]" "lay.prnt";
            connectAttr "a.tx" "lay.dsm" -na;
            connectAttr "b.tx" "lay.dsm" -na;
            connectAttr "lay.fgwt" "mixA.wb";
            connectAttr "lay.fgwt" "mixB.wb";
            connectAttr "mixA.o" "a.tx";
            connectAttr "mixB.o" "b.tx";
            """,
            "|a",
        )
        self.assertEqual(self.made(text), ["a", "base", "lay", "mixA"])

    def test_a_pose_comes_where_all_that_it_poses_does(self):
        body = """\
            createNode joint -n "hip";
            createNode joint -n "knee" -p "hip";
            createNode transform -n "skin";
            createNode mesh -n "skinShape" -p "skin";
            createNode skinCluster -n "bind";
            createNode dagPose -n "pose";
            connectAttr "bind.og[0]" "skinShape.i";
            connectAttr "hip.wm" "bind.ma[0]";
            {knee}
            connectAttr "pose.msg" "bind.bp";
            connectAttr "hip.msg" "pose.m[0]";
            connectAttr "knee.msg" "pose.m[1]";
            connectAttr "pose.w" "pose.p[0]";
            connectAttr "pose.m[0]" "pose.p[1]";
            """
        whole = self.cut(body.format(knee='connectAttr "knee.wm" "bind.ma[1]";'), "|skin")
        self.assertIn("pose", self.made(whole))
        part = self.cut(body.format(knee=""), "|skin")
        self.assertNotIn("pose", self.made(part))
        self.assertNotIn("hip|knee", self.made(part))

    def test_an_instance_stays_one_and_each_way_to_it_is_wired_as_it_was(self):
        text = self.cut(
            """\
            createNode transform -n "a";
            createNode mesh -n "form" -p "a";
            createNode transform -n "b";
            createNode shadingEngine -n "redSG";
            createNode shadingEngine -n "blueSG";
            parent -s -nc -r -add "|a|form" "b" ;
            connectAttr "|a|form.iog" "redSG.dsm" -na;
            connectAttr "|b|form.iog" "blueSG.dsm" -na;
            """,
            "|b",
        )
        (form,) = text.find("form")
        self.assertEqual([text.nodes[uid].name for uid in form.parents], ["a", "b"])
        ends = {(tuple(text.nodes[uid].name for uid in wire.source), text.nodes[wire.target[-1]].name) for wire in text.wires}
        self.assertEqual(ends, {(("a", "form"), "redSG"), (("b", "form"), "blueSG")})

    def test_an_assets_member_leaves_it_and_its_lock(self):
        text = self.cut(
            """\
            createNode container -n "asset";
            createNode transform -n "member";
            	setAttr ".tx" 2;
            lockNode -l 1 -lu 1;
            createNode transform -n "locked";
            lockNode -l 1 ;
            createNode hyperLayout -n "layout";
            connectAttr "layout.msg" "asset.hl";
            connectAttr "member.msg" "layout.hyp[0].dn";
            """,
            "|member",
            "|locked",
        )
        self.assertEqual({node.name: node.locked for node in text.nodes.values() if not node.default}, {"member": False, "locked": True})

    def test_a_light_that_skips_an_object_still_does_where_both_come(self):
        body = """\
            createNode transform -n "lamp";
            createNode pointLight -n "lampShape" -p "lamp";
            createNode transform -n "a";
            createNode mesh -n "aShape" -p "a";
            relationship "link" ":lightLinker1" ":initialShadingGroup.message" ":defaultLightSet.message";
            relationship "ignore" ":lightLinker1" "aShape.message" "lampShape.message";
            """
        self.cut(body, "|a", "|lamp")
        self.assertEqual([line for line in self.said.splitlines() if "relationship" in line], ['relationship "ignore" ":lightLinker1" "aShape.message" "lampShape.message";'])
        self.cut(body, "|a")
        self.assertNotIn("relationship", self.said)

    def test_the_metadata_of_an_object_comes_with_the_structures_it_is_of(self):
        said = 'applyMetadata -fmt "raw" -v "channel\\nname vertex\\nstream\\nname ws\\nstructure {}\\nendStream\\n" \n\t\t{};\n'
        body = (
            'createNode transform -n "a";\ncreateNode mesh -n "aShape" -p "a";\ncreateNode transform -n "b";\n'
            'createNode mesh -n "bShape" -p "b";\ndataStructure -fmt "raw" -as "name=weight:float=weight";\n'
            'dataStructure -fmt "raw" -as "name=other:int32=id";\n' + said.format("weight", "aShape") + said.format("other", "bShape")
        )
        self.cut(body, "|a")
        kept = re.findall(r"^(?:dataStructure|applyMetadata)[^;]*;", self.said, re.M)
        self.assertEqual(len(kept), 2, kept)
        self.assertIn("name=weight:", kept[0])
        self.assertRegex(kept[1], r"structure weight(.|\n)*aShape;$")
        self.cut('createNode transform -n "c";\n' + body, "|c")
        self.assertNotRegex(self.said, "dataStructure|applyMetadata")

    # ------------------------------------------------------------------ as the file has it
    def test_units_are_the_files_and_its_settings_stay_behind(self):
        text = self.cut(self.TREE, "|top|b")
        self.assertEqual(text.units, {"linear": "meter", "angle": "degree", "time": "ntsc"})

    def test_a_plugin_is_required_where_something_cut_out_is_of_it(self):
        """Maya notes in the scene each one that a file it imports names, there or not."""
        head = HEAD + 'requires -nodeType "ghost" -dataType "ghostData" "ghosts" "1";\n    requires "old" "2";\n    '
        body = self.TREE + """\
        createNode ghost -n "of_a_type" -p "top";
        createNode transform -n "of_data" -p "top";
        	addAttr -ci true -sn "notes" -ln "notes" -dt "ghostData";
        	setAttr ".notes" -type "ghostData" 1 ;
        createNode transform -n "arnolds" -p "top";
        	setAttr ".ai_translator" -type "string" "x";
        createNode transform -n "strange" -p "top";
        	setAttr ".who_gave_it" 1;
        createNode transform -n "added" -p "top";
        	addAttr -ci true -sn "own" -ln "own" -at "double";
        	setAttr ".own" 1;
        createNode unheard -n "nobodys" -p "top";
        """
        cut = MaCut(self.file(body, head))
        for leaf, wanted in {
            "b": set(), "added": set(), "of_a_type": {"ghosts"}, "of_data": {"ghosts"}, "arnolds": {"mtoa"},
            "strange": {"mtoa", "ghosts", "old"}, "nobodys": {"mtoa", "ghosts", "old"},
        }.items():  # fmt: skip
            with self.subTest(leaf), open(cut.write([f"|top|{leaf}"], os.path.join(self.folder, "part.ma"))) as fh:
                required = [line for line in fh.read().splitlines() if line.startswith("requires")]
                self.assertEqual({re.findall(r'"([^"]+)" "[^"]+";$', line)[0] for line in required[1:]}, wanted)
                self.assertEqual(required[0], 'requires maya "2024";')

    def test_a_plugin_is_required_where_its_attribute_is_only_wired(self):
        """Bug: with the plug-in not loaded such an object did not import: its wire was
        refused."""
        head = HEAD + 'requires -nodeType "ghost" "ghosts" "1";\n    '
        body = """\
        createNode transform -n "keyed";
        createNode animCurveTU -n "keys";
        connectAttr "keys.o" "keyed.aiExposure";
        createNode transform -n "read";
        createNode transform -n "reader";
        connectAttr "read.ai_opaque" "reader.v";
        createNode transform -n "plain";
        createNode transform -n "other";
        connectAttr "plain.tx" "other.tx";
        connectAttr "plain.m" "other.opm";
        connectAttr "plain.msg" "other.who_gave_it";
        """
        cut = MaCut(self.file(body, head))
        for leaf, wanted in {"keyed": {"mtoa"}, "read": set(), "reader": {"mtoa"}, "plain": set(), "other": {"mtoa", "ghosts"}}.items():
            with self.subTest(leaf), open(cut.write([f"|{leaf}"], os.path.join(self.folder, "part.ma"))) as fh:
                required = re.findall(r'requires.* "([^"]+)" "[^"]+";', fh.read())
                self.assertEqual(set(required), wanted)

    def test_a_wire_onto_a_locked_channel_is_said_as_maya_takes_it(self):
        """Maya refuses the wire where the word of its lock is quoted, and drops it."""
        self.cut(
            """\
            createNode transform -n "a";
            createNode animCurveTL -n "x";
            createNode animCurveTL -n "y";
            connectAttr "x.o" "a.tx" -l on;
            connectAttr -lock yes "y.o" "a.ty";
            connectAttr "x.o" "a.tz" -rd "a.rd";
            """,
            "|a",
        )
        for said in ('connectAttr "x.o" "a.tx" -l on;', 'connectAttr "y.o" "a.ty" -lock yes;', '-rd "a.rd";'):
            self.assertIn(said, self.said)

    def test_what_is_said_of_one_node_and_never_read_comes_with_it(self):
        self.cut('createNode transform -n "a";\ninstanceable -a 0;\ncreateNode transform -n "b";\n', "|a", "|b")
        self.assertRegex(self.said, r'-n "a";\s+instanceable -a 0;')
        self.assertEqual(self.said.count("instanceable"), 1)

    def test_a_caller_may_have_a_node_say_something_of_its_own(self):
        whole = self.file(self.TREE)

        def said(node):
            return [text.replace("1 2 3", "4 5 6") for text in node.text]

        out = MaCut(whole).write(["|top|a"], os.path.join(self.folder, "part.ma"), said=said)
        text = MaText.load(out)
        self.assertEqual([text.find("a")[0].values[f"translate{axis}"] for axis in "XYZ"], [4.0, 5.0, 6.0])
        self.assertEqual(text.find("top")[0].values["translateX"], 5.0, "the others say what they said")
        with open(whole, encoding="cp1252") as fh:
            self.assertIn("1 2 3", fh.read(), "the file itself is left alone")

    def test_a_view_of_the_files_is_an_object_like_another(self):
        """Shared (``-s``), it would be the camera of the scene that the part is imported into."""
        self.cut(
            """\
            createNode transform -s -n "persp";
            createNode camera -s -n "perspShape" -p "persp";
            createNode transform -n "follows";
            connectAttr "persp.t" "follows.t";
            """,
            "|follows",
        )
        self.assertNotRegex(self.said, r"createNode \w+ -s ")
        self.assertIn('-n "persp"', self.said)

    def test_what_nothing_declares_is_kept_by_the_files_word(self):
        """A plug-in's node, and an attribute a plug-in gives one of Maya's own."""
        self.cut(
            """\
            createNode transform -n "a";
            createNode mesh -n "aShape" -p "a";
            	setAttr ".odd_switch" yes;
            createNode ghostNode -n "ghost";
            	setAttr ".amount" 3;
            connectAttr "ghost.out" "aShape.odd_level";
            """,
            "|a",
        )
        for said in ("createNode ghostNode", 'setAttr ".odd_switch" yes', 'connectAttr "ghost.out" "aShape.odd_level"'):
            self.assertIn(said, self.said)

    def test_a_name_with_a_namespace_and_a_letter_of_its_own_code_page(self):
        text = self.cut('createNode transform -n "set:chaise_é";\n', "|set:chaise_é")
        self.assertEqual(self.made(text), ["set:chaise_é"])

    # ------------------------------------------------------------------ what is refused
    def test_whether_a_file_is_all_of_its_scene(self):
        self.assertTrue(MaCut.alone(self.file(self.TREE)))
        head = HEAD.replace("requires maya", 'file -r -ns "rig" -dr 1 -rfn "rigRN" -typ "mayaAscii" "rig.ma";\n    requires maya')
        self.assertFalse(MaCut.alone(self.file(self.TREE, head)))

    def test_a_file_that_ends_halfway_is_refused(self):
        for end in ('createNode transform -n "c', 'createNode transform -n "c" -p "top"\n'):
            with self.subTest(end), self.assertRaisesRegex(ValueError, "halfway"):
                MaCut(self.file(self.TREE, end=end))

    def test_an_object_the_file_has_not_is_an_error(self):
        with self.assertRaisesRegex(ValueError, re.escape("|top|gone")):
            MaCut(self.file(self.TREE)).write(["|top|a", "|top|gone"], os.path.join(self.folder, "part.ma"))


if __name__ == "__main__":
    unittest.main()

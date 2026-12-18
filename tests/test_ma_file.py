# !/usr/bin/python
# coding=utf-8
"""A ``.ma`` written with no Maya (``MaText``): what is authored, spliced in from another
file, and read back. What Maya makes of such a file is held by ``m3trik/tests/rig_transfer``."""

import math
import os
import sys
import tempfile
import unittest
from unittest import mock

import pythontk as ptk
from pythontk import MaEval, MaLanding, MaParts, MaShading, MaText

#: A keyed control over a joint it turns, in meters and radians, the shape of one worn twice.
METERS = """//Maya ASCII 2025 scene
requires maya "2025";
requires -nodeType "odd" "someplug" "1.0";
currentUnit -l meter -a radian -t ntsc;
createNode transform -n "ctl";
	rename -uid "11111111-1111-1111-1111-111111111111";
	setAttr ".ty" 2;
	setAttr -l on -k off ".sx";
createNode transform -n "kid" -p "ctl";
	setAttr ".rz" 1.5707963267948966;
createNode transform -n "twin";
createNode mesh -n "shape" -p "kid";
	addAttr -ci true -sn "note" -ln "note" -dt "string";
	setAttr ".note" -type "string" "a \\"b\\"\\n\\\\c";
parent -s -nc -r -add "|ctl|kid|shape" "twin" ;
createNode animCurveTL -n "ctl_tx";
	setAttr -s 2 ".ktv[0:1]"  0 0 30 1;
connectAttr "ctl_tx.o" "ctl.tx";
connectAttr "|ctl|kid|shape.iog" ":initialShadingGroup.dsm" -na;
connectAttr "|twin|shape.iog" ":initialShadingGroup.dsm" -na;
"""


class _Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def read(self, text, name="a.ma"):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        return MaText.load(path)

    def again(self, scene):
        return MaText.load(scene.write(os.path.join(self.folder, "again.ma")))


class TestAuthoring(_Case):
    def test_what_is_said_of_a_node_is_read_back(self):
        scene = MaText.new()
        top = scene.make("transform", "top")
        scene.put(top, "t", 1, 2.5, -3, kind="double3")
        scene.put(top, "sx", 2, flags="-l on")
        scene.say(top, 'addAttr -ci true -sn "note" -ln "note" -dt "string"')
        scene.put(top, "note", 'a "b"\n\\c', kind="string")
        joint = scene.make("joint", "top", top)
        scene.wire(top, "s", joint, "is")
        back = self.again(scene)
        found = back.find("|top")[0]
        self.assertEqual([found.values[f"translate{x}"] for x in "XYZ"], [1.0, 2.5, -3.0])
        self.assertTrue(found.flags["scaleX"]["lock"])
        self.assertEqual(found.values["note"], 'a "b"\n\\c')
        self.assertEqual(back.find("|top|top")[0].sources["inverseScale"], (found.id, "scale"))

    def test_a_letter_no_code_page_has_is_lost_and_the_file_still_written(self):
        """Maya reads every ``.ma`` in the system's code page, whatever it says of itself."""
        scene = MaText.new()
        top = scene.make("transform", "top")
        scene.say(top, 'addAttr -ci true -sn "note" -ln "note" -dt "string"')
        scene.put(top, "note", "caf\u00e9", kind="string")
        with mock.patch.object(MaText, "codeset", return_value="1252"):
            back = self.again(scene)
            self.assertEqual(back.find("top")[0].values["note"], "caf\u00e9")
            scene.put(top, "note", "\u0142 x", kind="string")
            self.assertEqual(self.again(scene).find("top")[0].values["note"], "? x")

    def test_a_taken_name_is_numbered_as_maya_does(self):
        scene = MaText.new()
        one, two = scene.make("transform", "box"), scene.make("transform", "box")
        under = scene.make("transform", "box", one)
        curve = scene.make("animCurveTL", "box1")
        self.assertEqual([n.name for n in (one, two, under, curve)], ["box", "box1", "box", "box2"])

    def test_a_name_is_spelled_as_maya_holds_it_and_its_namespaces_stay(self):
        spelled = {name: MaText.spelled(name) for name in ("hand.L", "charA:hand.L", "a:b:2 up", ":root", "", "caf\u00e9")}
        wanted = {"hand.L": "hand_L", "charA:hand.L": "charA:hand_L", "a:b:2 up": "a:b:_2_up", ":root": "root", "": "_", "caf\u00e9": "caf_"}
        self.assertEqual(spelled, wanted)
        scene = MaText.new()
        scene.make("transform", MaText.spelled("charA:hand.L"), scene.make("transform", "charA:rig"))
        self.assertEqual([n.name for n in self.again(scene).find("charA:hand_L")], ["charA:hand_L"])

    def test_an_attribute_the_node_has_not_is_refused(self):
        scene = MaText.new()
        node = scene.make("transform", "a")
        with self.assertRaisesRegex(ValueError, "a transform has no nope"):
            scene.put(node, "nope", 1)
        with self.assertRaisesRegex(ValueError, "no such plug"):
            scene.wire(node, "t", node, "nope")

    def test_a_long_run_is_written_in_parts_and_read_whole(self):
        scene = MaText.new()
        curve = scene.make("animCurveTL", "keys")
        words = [str(n) for at in range(3000) for n in (at, at * 2)]
        scene.run(curve, "ktv[]", words, 2)
        top = scene.make("transform", "top")
        scene.wire(curve, "o", top, "tx")
        for held in (scene, self.again(scene)):
            values = MaEval(held)
            values.go(2500)
            self.assertEqual(values.number(held.find("top")[0], "translateX"), 5000.0)


class TestReadingText(_Case):
    """What a file may say that a careless reader trips on."""

    def test_a_string_that_ends_in_a_backslash_ends_its_statement(self):
        scene = MaText.new()
        node = scene.make("network", "a")
        scene.give(node, "folder", "C:\\dir\\")
        scene.give(node, "said", 'a "b" \\"')
        scene.make("network", "b")
        again = self.again(scene)
        self.assertEqual(len(again.find("b")), 1)
        self.assertEqual([again.find("a")[0].values[k] for k in ("folder", "said")], ["C:\\dir\\", 'a "b" \\"'])

    def test_files_that_reference_each_other_are_read_once_each(self):
        text = '//Maya ASCII 2025 scene\nrequires maya "2025";\nfile -r -ns "{0}" -rfn "{0}RN" "{0}.ma";\ncreateNode transform -n "in_{1}";\n'
        for one, other in (("a", "b"), ("b", "a")):
            with open(os.path.join(self.folder, f"{one}.ma"), "w") as fh:
                fh.write(text.format(other, one))
        scene = MaText.load(os.path.join(self.folder, "a.ma"))
        self.assertEqual([len(scene.find(n)) for n in ("in_a", "b:in_b")], [1, 1])
        self.assertEqual([os.path.basename(p) for p in scene.missing], ["a.ma"])

    def test_a_number_is_written_as_one(self):
        self.assertEqual([MaText.word(v) for v in (2.0, -0.5, 1e300, True, 3)], ["2", "-0.5", "1e+300", "yes", "3"])
        scene = MaText.new()
        node = scene.make("network", "a")
        for value in (float("nan"), float("inf"), (0.0, float("nan"), 1.0)):
            with self.assertRaises(ValueError):
                scene.give(node, "n", value)
        self.assertNotIn("n", node.added)


class TestReferences(_Case):
    """A file that reads another, and what it changes of it. Held against Maya where Maya runs."""

    RIG = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l meter -a degree -t ntsc;
createNode transform -n "root";
createNode transform -n "ctl" -p "root";
	addAttr -ci true -sn "gn" -ln "gone" -at "double";
	setAttr ".gn" 4;
createNode transform -n "lead";
	setAttr ".tx" 0.5;
createNode shadingEngine -n "paintSG";
createNode mesh -n "ctlShape" -p "ctl";
connectAttr "lead.tx" "ctl.ty";
connectAttr "ctlShape.iog" "paintSG.dsm" -na;
"""
    #: As Maya writes one: what is changed is a list the reference's node holds, and a wire
    #: to a referenced node goes by a place there.
    SHOT = r"""//Maya ASCII 2025 scene
file -rdi 1 -ns "a" -rfn "aRN" -op "v=0;" -typ "mayaAscii" "C:/nowhere//scenes/rig.ma{1}";
file -rdi 1 -ns "off" -dr 1 -rfn "offRN" -typ "mayaAscii" "rig.ma";
file -rdi 1 -ns "bin" -rfn "binRN" -typ "mayaBinary" "rig.mb";
file -r -ns "a" -dr 1 -rfn "aRN" -op "v=0;" -typ "mayaAscii" "C:/nowhere//scenes/rig.ma{1}";
file -r -ns "off" -dr 1 -rfn "offRN" -typ "mayaAscii" "rig.ma";
file -r -ns "bin" -dr 1 -rfn "binRN" -typ "mayaBinary" "rig.mb";
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
createNode transform -n "mine";
	setAttr ".tx" 3;
createNode transform -n "twin";
createNode fosterParent -n "aRNfosterParent1";
createNode transform -n "hat" -p "aRNfosterParent1";
createNode animCurveTL -n "ctl_tx";
	setAttr -s 2 ".ktv[0:1]"  0 0 24 10;
createNode reference -n "aRN";
	setAttr -s 2 ".phl";
	setAttr ".phl[1]" 0;
	setAttr ".ed" -type "dataReferenceEdits" 
		"aRN"
		"aRN" 0
		"aRN" 12
		0 "|a:root" "|mine" "-s -r "
		0 "|mine|a:root|a:ctl|a:ctlShape" "|twin" "-s -r -add "
		0 "|aRNfosterParent1|hat" "|mine|a:root|a:ctl" "-s -r "
		1 "|mine|a:root|a:ctl" "howFar" "hf" " -ci 1 -k 1 -at \"double\""
		2 "|mine|a:root|a:ctl" "howFar" " -k 1 5"
		2 "|mine|a:root" "translate" " -type \"double3\" 0 0 250"
		2 "|mine|a:root|a:ctl" "translateY" " 8"
		2 "|mine|a:root|a:lost" "translateY" " 8"
		3 "|a:lead.translateX" "|mine|a:root|a:ctl.translateY" ""
		3 "|mine|a:root|a:ctl|a:ctlShape.instObjGroups" "a:paintSG.dagSetMembers" "-na"
		4 "|mine|a:root|a:ctl" "gone" ""
		5 4 "aRN" "|mine|a:root|a:ctl.translateX" "aRN.placeHolderList[1]" ""
		5 3 "aRN" "|mine|a:root|a:ctl|a:ctlShape.instObjGroups" "aRN.placeHolderList[2]" 
		"a:paintSG.dsm"
		7 "ignore" ":lightLinker1" 2 "|mine|a:root.message" "|key|keyShape.message" 0
		9 "|mine|a:root|a:ctl" "rotateX";
lockNode -l 1 ;
connectAttr "ctl_tx.o" "aRN.phl[1]";
connectAttr "aRN.phl[2]" ":initialShadingGroup.dsm" -na;
connectAttr "aRNfosterParent1.msg" "aRN.fp";
"""

    def shot(self):
        with open(os.path.join(self.folder, "rig.ma"), "w") as fh:
            fh.write(self.RIG)
        return self.read(self.SHOT, "shot.ma")

    def test_what_is_changed_of_it_is_made(self):
        scene = self.shot()
        values = MaEval(scene)
        values.go(24)
        (ctl,), (hat,) = scene.find("|mine|a:root|a:ctl"), scene.find("a:ctl|hat")
        for node in (ctl, hat):  # what each is stated in is its own file's
            self.assertEqual([round(v, 6) for v in values.world(node)[12:15]], [13.0, 8.0, 250.0])
        self.assertEqual(values.number(ctl, "howFar"), 5.0)
        self.assertNotIn("gone", ctl.added)
        self.assertFalse([plug for plug in scene.find("a:paintSG")[0].sources if plug.startswith("dagSetMembers")])
        self.assertEqual(len(scene.ways("a:ctlShape")), 2)
        shape = scene.find("a:ctlShape")[0].id
        self.assertIn((shape, "instObjGroups"), scene.find("initialShadingGroup")[0].sources.values())

    def test_nothing_of_the_reference_is_left(self):
        scene = self.shot()
        self.assertFalse([node.name for node in scene.nodes.values() if node.type in ("reference", "fosterParent")])
        self.assertFalse(scene.find("off:root"))
        self.assertEqual(scene.units["linear"], "centimeter")
        (said, links) = ptk.MaReading(scene.path).unread()
        self.assertIn("rig.mb", said)
        self.assertIn("1 light link", links)

    def test_it_is_written_as_one_file(self):
        again, values = self.again(self.shot()), None
        values = MaEval(again)
        values.go(24)
        self.assertEqual([round(v, 6) for v in values.world(again.find("a:ctl|hat")[0])[12:15]], [13.0, 8.0, 250.0])

    def test_a_namespace_the_file_itself_has_is_kept(self):
        for name, text in (("in", 'createNode transform -n "a:ctl";\n'), ("out", 'file -r -ns "a" -rfn "aRN" "in.ma";\n')):
            path = os.path.join(self.folder, f"{name}.ma")
            with open(path, "w") as fh:
                fh.write(text)
        self.assertEqual(len(MaText.load(path).find("a:a:ctl")), 1)

    def test_a_name_many_have_is_found_by_its_parent(self):
        lines = [f'createNode transform -n "p{n}";\ncreateNode transform -n "kid" -p "p{n}";\n' for n in range(40)]
        scene = self.read("".join(lines))
        self.assertEqual([scene.nodes[node.parents[0]].name for node in scene.find("|p33|kid") + scene.find("p7|kid")], ["p33", "p7"])
        self.assertEqual((len(scene.find("kid")), scene.find("|kid"), scene.find("nope|kid")), (40, [], []))


class TestEditing(_Case):
    """A file read, changed and written again."""

    def test_wires_taken_out_go_in_again(self):
        scene = self.read(METERS)
        ctl, before = scene.find("ctl")[0], sorted(scene.stated())
        taken = scene.unwire([(ctl, "translateX"), (ctl, "translateY")])  # the second has none
        self.assertEqual([wire.into for wire in taken], ["tx"])
        self.assertNotIn("translateX", ctl.sources)
        self.assertEqual(scene.find("ctl_tx")[0].outs, {"output": []})
        self.assertTrue(all(map(scene.join, taken)))
        self.assertEqual(sorted(scene.stated()), before)

    def test_what_goes_takes_what_hangs_under_it_alone_and_its_wires(self):
        scene = self.read(METERS)
        scene.drop(*(node.id for name in ("ctl", "ctl_tx") for node in scene.find(name)))
        back = self.again(scene)
        self.assertEqual([back.find(name) for name in ("ctl", "kid", "ctl_tx")], [[], [], []])
        shape = back.find("shape")[0]  # the twin still wears it
        self.assertEqual([back.nodes[uid].name for uid in shape.parents], ["twin"])
        worn = [plug for plug in back.find("initialShadingGroup")[0].sources if plug.startswith("dagSetMembers")]
        self.assertEqual(len(worn), 1)

    def test_taking_one_out_costs_what_it_holds_and_not_the_whole_file(self):
        scene = MaText.new()
        for index in range(400):
            scene.wire(scene.make("transform", f"a{index}_"), "tx", scene.make("transform", f"b{index}_"), "ty")
        seen, canon = [], MaText.canon
        with mock.patch.object(MaText, "canon", autospec=True, side_effect=lambda *asked: seen.append(asked) or canon(*asked)):
            scene.drop(scene.find("a7_")[0].id)
            scene.unwire([(scene.find("b9_")[0], "translateY")])
        self.assertLess(len(seen), 5)
        self.assertNotIn("a7_", "".join(scene.stated()))
        self.assertEqual(len(scene.wires), 398)

    def _calls(self, work, *asked) -> int:
        """How many calls *work* makes: its cost, whatever else the machine does."""
        count = 0

        def meet(_frame, event, _arg):
            nonlocal count
            count += event in ("call", "c_call")

        sys.setprofile(meet)
        try:
            work(*asked)
        finally:
            sys.setprofile(None)
        return count

    def test_many_instances_and_many_of_a_name_cost_their_number_once(self):
        """4,000 instances of a mesh of two materials took 109 s to write, each wire looking
        through all of them. Fixed: 2026-12-17"""

        def build(number):
            scene = MaText.new()
            parts, first = MaParts(scene), scene.make("transform", "at0")
            shape = scene.make("mesh", "shape", first)
            groups = [(scene.make("shadingEngine", f"worn{k}"), k) for k in range(2)]
            for index in range(number):
                above = scene.make("transform", f"at{index}") if index else first
                if index:
                    scene.hang(shape, above)
                parts.wear(above, shape, groups, [0, 1])
            self.text = "".join(scene.stated())

        def read():
            self.back = MaText.parse(self.text.encode())

        build(20)  # what is worked out once is
        read()
        for work in (build, lambda number: (build(number), read())):
            few, many = self._calls(work, 50), self._calls(work, 400)
            self.assertLess(many / few, 12)  # 8 times the instances
        (shape,) = self.back.find("shape")
        self.assertEqual((len(shape.parents), len(self.back.find("worn1")[0].sources)), (400, 800))

    def test_a_file_held_as_bytes_is_read_the_same(self):
        path = os.path.join(self.folder, "a.ma")
        text = "//Codeset: 1252\n" + METERS.replace('"ctl"', '"st\u00e4nder"').replace("|ctl|", "|st\u00e4nder|").replace("ctl.tx", "st\u00e4nder.tx")
        with open(path, "wb") as fh:
            fh.write(text.encode("cp1252"))
        with open(path, "rb") as fh, mock.patch.object(MaText, "codeset", staticmethod(lambda: "cp1252")):
            held = MaText.parse(fh.read())
            self.assertEqual(sorted(held.stated()), sorted(MaText.load(path).stated()))
        self.assertTrue(held.find("st\u00e4nder"))

    def test_an_attribute_is_given_whether_it_is_there_or_not(self):
        scene = self.read(METERS)
        shape = scene.find("shape")[0]
        for name, value in (("note", "new"), ("grip", 0.5), ("count", 3), ("way", (1.0, 2.0, 3.0)), ("word", "said")):
            scene.give(shape, name, value)
        back = self.again(scene).find("shape")[0]
        self.assertEqual([back.values[n] for n in ("note", "grip", "count", "word")], ["new", 0.5, 3, "said"])
        self.assertEqual([back.values[f"way{axis}"] for axis in "XYZ"], [1.0, 2.0, 3.0])
        for name, value in (("note", 1.0), ("grip", "one"), ("way", 2.0)):
            with self.subTest(name), self.assertRaises(ValueError):
                scene.give(shape, name, value)


class TestCodePage(_Case):
    @unittest.skipUnless(os.name == "nt", "Maya on Linux reads UTF-8")
    def test_the_code_page_is_the_systems_and_not_this_process_s(self):
        with mock.patch.object(ptk.AppLauncher, "_ANSI_CODEC", "cp1250"):
            scene = MaText.new()
            note = scene.make("transform", "top")
            scene.say(note, 'addAttr -ci true -sn "note" -ln "note" -dt "string"')
            scene.put(note, "note", "\u0159e\u00f1", kind="string")
            path = scene.write(os.path.join(self.folder, "page.ma"))
        with open(path, "rb") as fh:
            said = fh.read()
        self.assertIn(b"//Codeset: 1250\n", said)
        self.assertIn("\u0159e?".encode("cp1250"), said)


class TestDocument(_Case):
    def test_a_tools_document_rides_the_file_and_no_scene_reads_it(self):
        scene = MaText.new()
        scene.make("transform", "box")
        path = self.again(scene).path
        said = {"notes": ["\u00e9 \"quoted\"", 1.5], "long": "x" * 9000}
        for data in ({"first": 1}, said):  # the second takes the first's place
            MaText.set_document(path, "tool", data)
        self.assertEqual(MaText.document(path, "tool"), said)
        self.assertIsNone(MaText.document(path, "other"))
        back = MaText.load(path)
        self.assertTrue(back.find("box"))
        self.assertEqual(back.unread, {})
        with open(path, encoding="ascii") as fh:
            self.assertEqual(fh.readline(), "//Maya ASCII 2025 scene\n")

    def test_a_document_of_long_backslash_runs_is_kept_whole(self):
        """No line may end in a backslash, and none of the document is lost for it."""
        path = self.again(MaText.new()).path
        for run in (1, 3000, 9000):
            said = {"path": "\\" * run + "end", "tail": "\\" * run}
            MaText.set_document(path, "tool", said)
            self.assertEqual(MaText.document(path, "tool"), said, run)
            with open(path, "rb") as fh:
                self.assertFalse([line for line in fh if line.rstrip(b"\r\n").endswith(b"\\")], run)

    def test_a_hand_offs_manifest_is_kept_inside(self):
        path = self.again(MaText.new()).path
        self.assertEqual(ptk.HandoffManifest.build(visibility={"box": 0}).write(path), path)
        self.assertEqual(ptk.HandoffManifest.read(path)["visibility"], {"box": 0})


class TestShading(_Case):
    def wires(self, scene, name):
        node = scene.find(name)[0]
        return {plug: f"{scene.nodes[uid].name}.{out}" for plug, (uid, out) in node.sources.items()}

    def test_a_packed_image_is_one_node_read_by_its_parts(self):
        scene = MaText.new()
        maps = [
            {"channel": "roughness", "file": "O:/t/part.png", "output": "g", "scale": -1.0, "bias": 1.0},
            {"channel": "metallic", "file": "O:/t/part.png", "output": "b"},
            {"channel": "ambientOcclusion", "file": "O:/t/part.png", "output": "r"},
            {"channel": "normal", "file": "O:/t/bumps.png"},
            {"channel": "baseColor", "file": "O:/t/paint.png"},
        ]
        shading = MaShading(scene)
        group = shading.material("brass", {"name": "brass", "maps": maps, "props": {"base_weight": 0.5, "metallic": 1.0}})
        self.assertEqual((group.name, shading.notices), ("brassSG", []))
        back = self.again(scene)
        brass = self.wires(back, "brass")
        self.assertEqual(brass["metalness"], "file1.outColorB")
        self.assertEqual(brass["specularRoughness"], "reverse1.outputX")
        self.assertEqual(brass["normalCamera"], "bump2d1.outNormal")
        self.assertEqual(brass["baseColor"], "multiplyDivide1.output")
        over = self.wires(back, "multiplyDivide1")
        self.assertEqual([over[f"input2{axis}"] for axis in "XYZ"], ["file1.outColorR"] * 3)
        images = {node.name: node.values["fileTextureName"] for node in back.nodes.values() if node.type == "file"}
        self.assertEqual(sorted(images.values()), ["O:/t/bumps.png", "O:/t/paint.png", "O:/t/part.png"])
        self.assertEqual(back.find(over["input1"].split(".")[0])[0].values["fileTextureName"], "O:/t/paint.png")
        self.assertEqual(back.find("file1")[0].values["colorSpace"], "Raw")
        self.assertEqual(back.find("brass")[0].values["base"], 0.5)
        self.assertNotIn("metalness", back.find("brass")[0].values)  # a map drives it

    def test_values_alone_and_an_opacity(self):
        scene = MaText.new()
        shading = MaShading(scene)
        shading.material("glass", {"props": {"base_color": [0.1, 0.2, 0.3], "opacity": 0.25}})
        shading.material("leaf", {"maps": [{"channel": "opacity", "file": "O:/t/cut.png"}]})
        shading.material("odd", {"maps": [{"channel": "baseColor", "file": "O:/t/a.png", "scale": 2.0}]})
        glass = scene.find("glass")[0].values
        self.assertEqual([glass[f"opacity{part}"] for part in "RGB"], [0.25] * 3)
        self.assertEqual(glass["baseColorG"], 0.2)
        leaf = self.wires(scene, "leaf")
        self.assertEqual([leaf[f"opacity{part}"] for part in "RGB"], ["file1.outAlpha"] * 3)
        self.assertIs(scene.find("file1")[0].values["alphaIsLuminance"], True)
        self.assertIs(scene.find("leaf")[0].values["thinWalled"], True)
        self.assertEqual(len(shading.notices), 1)
        self.assertIn("odd: baseColor: a scale of 2", shading.notices[0])


class TestLanding(_Case):
    def setUp(self):
        super().setUp()
        self.scene = MaText.new()
        self.top = self.scene.make("transform", "top")
        self.kid = self.scene.make("transform", "kid", self.top)

    def land(self, **sections):
        nodes = {name: self.scene.find(name) for name in ("top", "kid", "hand", "rod")}
        landing = MaLanding(self.scene, {name: found for name, found in nodes.items() if found})
        return landing, landing.land(sections)

    def test_an_empty_is_a_group_or_a_mark(self):
        bare = self.scene.make("transform", "mark", self.kid)
        self.assertEqual(bare.children, [])
        self.land(empties=[{"name": "top", "display_type": "ARROWS"}, {"name": "kid", "display_type": "PLAIN_AXES"}])
        self.assertEqual(self.scene.nodes[self.top.children[-1]].type, "locator")
        self.assertEqual([self.scene.nodes[uid].name for uid in self.kid.children], ["mark"])

    def test_what_is_hidden_takes_nothing_that_shows_with_it(self):
        mesh = self.scene.make("mesh", "topShape", self.top)
        self.land(visibility={"top": 0})
        self.assertNotIn("visibility", self.top.values)
        self.assertIs(mesh.values["visibility"], False)
        self.land(visibility={"top": 0, "kid": 0})
        self.assertIs(self.top.values["visibility"], False)

    def test_a_hidden_rig_takes_its_joints_and_leaves_its_skin(self):
        joint = self.scene.make("joint", "hip", self.top)
        self.land(visibility={"top": 0})
        self.assertIs(joint.values["visibility"], False)
        for shown in (self.top, self.kid):
            self.assertNotIn("visibility", shown.values)

    def test_a_show_and_hide_holds_between_its_keys(self):
        self.land(visibility={"kid": [[1, 1], [10, 0], [20, 1]]})
        back = self.again(self.scene)
        values = MaEval(back)
        seen = []
        for frame in (1, 9, 10, 19, 20):
            values.go(frame)
            seen.append(values.number(back.find("kid")[0], "visibility"))
        self.assertEqual(seen, [1, 1, 0, 0, 1])

    def test_a_hand_set_curve_takes_the_place_of_its_samples(self):
        key = ptk.CurveKey
        said = ptk.KeyCurve(
            [
                key(1, 0.0, (-3, 0), (3, 0)),
                key(10, 1.0, (-3, 0), (4, 0.5), broken=True),
                key(20, 0.0, (-2, 0.2), (3, 0), interpolation="step"),
                key(25, 2.0, (-1, 0), (1, 0)),
            ]
        )
        frames = range(1, 26)
        samples = self.scene.make("animCurveTA", "kid_rotateX")
        self.scene.run(samples, "ktv[]", [str(n) for f in frames for n in (f, math.degrees(said.evaluate(f)))], 2)
        self.scene.wire(samples, "o", self.kid, "rx")
        self.land(keys={"kid": {"rotateX": said.to_dict()}})
        back = self.again(self.scene)
        curve = back.find("kid_rotateX")[0]
        values = MaEval(back)
        self.assertEqual(len(values.run(curve, "keyTimeValue", 2)), 4)
        for frame in (1, 4, 7.5, 13, 18, 22, 25):
            values.go(frame)
            self.assertAlmostEqual(values.number(back.find("kid")[0], "rotateX"), said.evaluate(frame), 5, frame)

    def test_a_light_is_mayas_own_and_the_rest_is_left(self):
        lamp = self.scene.make("transform", "lamp", self.top)
        self.scene.put(self.top, "s", 2, 2, 2, kind="double3")
        statement = {
            "type": "RectLight", "color": [1.0, 1.0, 1.0], "intensity": 10.0, "exposure": 1.0, "normalize": True,
            "width": 1.0, "height": 0.5,
        }  # fmt: skip
        entry = {"path": ["top", "lamp"], "light": statement, "hidden": True}
        landing = MaLanding(self.scene, {"lamp": [lamp]})
        left = landing.land({"lights": [entry], "records": {"a": 1}})
        self.assertEqual(sorted(left), ["lights", "records"])
        shape = self.scene.nodes[lamp.children[0]]
        self.assertEqual((shape.type, shape.values["visibility"]), ("areaLight", False))
        given = ptk.LightFactors.from_statement("maya", "areaLight", 10.0, normalize=True).intensity
        self.assertAlmostEqual(shape.values["intensity"], given * 2.0, 3)
        self.assertEqual([lamp.values[f"scale{axis}"] for axis in "XYZ"], [25.0, 12.5, 1.0])

    def test_what_is_left_names_a_light_by_its_path_in_the_file(self):
        # The sender has one name for each object; the file keeps a name two share under two parents.
        other = self.scene.make("transform", "other")
        lamp = self.scene.make("transform", "kid", other)
        entry = {"path": ["other_1", "kid_1"], "light": {"type": "SphereLight", "color": [1.0, 1.0, 1.0], "intensity": 1.0}}
        landing = MaLanding(self.scene, {"other_1": [other], "kid_1": [lamp], "kid": [self.kid]})
        left = landing.land({"lights": [entry]})
        self.assertEqual(self.scene.nodes[lamp.children[0]].type, "pointLight")
        self.assertEqual([self.scene.nodes[uid].type for uid in self.kid.children], ["locator"])
        self.assertEqual(left["lights"][0]["path"], ["other", "kid"])
        self.assertEqual(entry["path"], ["other_1", "kid_1"])  # the sender's own is not rewritten

    def test_an_attribute_plays_on_the_node_a_path_of_the_file_names(self):
        other = self.scene.make("transform", "other")
        twin = self.scene.make("transform", "kid", other)
        self.scene.give(twin, "grip", 0.0)
        self.scene.give(self.kid, "grip", 0.0)
        keys = [[1, 0.0], [20, 3.0]]
        landing = MaLanding(self.scene, {"kid": [self.kid], "kid_1": [twin]})
        left = landing.land({"shots": {"channels": {"other|kid": {"grip": {"keys": keys}}}}})
        self.assertEqual(left["shots"], {"channels": {}})
        self.assertIn("grip", twin.sources)
        self.assertNotIn("grip", self.kid.sources)

    def test_an_attribute_plays_where_a_node_has_it(self):
        self.scene.give(self.kid, "grip", 0.0)
        keys = [[1, 0.0, "linear"], [11, 10.0, "step"], [20, 3.0]]
        shots = {"channels": {"kid": {"grip": {"keys": keys}, "other": {"keys": keys}}}, "more": 1}
        _landing, left = self.land(shots=shots)
        self.assertEqual(left["shots"], {"channels": {"kid": {"other": {"keys": keys}}}, "more": 1})  # its own maker's
        back = self.again(self.scene)
        values, played = MaEval(back), []
        for frame in (1, 6, 11, 19, 20):
            values.go(frame)
            played.append(round(values.number(back.find("kid")[0], "grip"), 4))
        self.assertEqual(played, [0.0, 5.0, 10.0, 10.0, 3.0])

    def test_a_channel_keyed_at_one_value_has_its_keys(self):
        def keyed(*pairs):
            keys = [ptk.CurveKey(float(t), v, interpolation="linear") for t, v in pairs]
            return ptk.KeyCurve(keys=keys).to_dict()

        driver = self.scene.make("transform", "driver")
        self.scene.wire(driver, "sy", self.kid, "sy")
        self.scene.put(self.kid, "ty", 4.0)
        self.scene.put(self.kid, "ry", 30.0)
        moves = {"translateX": keyed((1, 0.0), (11, 3.0)), "translateY": keyed((1, 4.0), (5, 4.0)), "translateZ": keyed((3, 0.0))}
        moves["rotateY"] = keyed((2, 0.5), (7, 0.5))  # as the sender's own unit has it
        curve = self.scene.make("animCurveTL", "kid_tx")
        self.scene.run(curve, "ktv[]", ["1", "0", "11", "3"], 2)
        self.scene.wire(curve, "o", self.kid, "tx")
        self.land(keys={"kid": {**moves, "scaleY": keyed((1, 1.0), (9, 1.0))}})
        back = self.again(self.scene)
        values, kid = MaEval(back), back.find("kid")[0]
        got = {plug: back.nodes[uid] for plug, (uid, _out) in kid.sources.items()}
        self.assertEqual(sorted(got), ["rotateY", "scaleY", "translateX", "translateY", "translateZ"])
        times = {p: [round(x * values.fps, 3) for x in values.curve(got[p]).xs] for p in moves}
        self.assertEqual(times, {"translateX": [1, 11], "translateY": [1, 5], "translateZ": [3], "rotateY": [2, 7]})
        self.assertEqual((values.number(kid, "translateY"), round(math.degrees(values.number(kid, "rotateY")), 6)), (4.0, 30.0))
        self.assertEqual(got["scaleY"].name, "driver")  # what drives it goes on doing so

    def test_a_roots_keys_are_on_the_axis_the_file_plays_them_on(self):
        """Bug (2026-12-17): a sender keys in its own axes, Z up; a root stands turned in a
        file that is Y up, so keys it held on its Z landed on the file's Z, at 0."""
        keys = [ptk.CurveKey(float(t), 0.03, interpolation="linear") for t in (1, 10)]
        held = {"translateZ": ptk.KeyCurve(keys=keys).to_dict()}

        def landed(up=None):
            scene = MaText.new()
            if up:
                scene.file_info[MaEval.UP] = up
            top = scene.make("transform", "top")
            kid = scene.make("transform", "kid", top)
            for node, plug in ((top, "tz" if up else "ty"), (kid, "tz")):
                scene.put(node, plug, 3.0)
            MaLanding(scene, {"top": [top], "kid": [kid]}).land({"keys": {"top": held, "kid": held}})
            back = self.again(scene)
            return {name: sorted(back.find(name)[0].sources) for name in ("top", "kid")}, back

        got, back = landed()
        self.assertEqual(got, {"top": ["translateY"], "kid": ["translateZ"]})  # what hangs under one keeps its axes
        self.assertEqual(MaEval(back).number(back.find("top")[0], "translateY"), 3.0)
        self.assertEqual(landed("z")[0], {"top": ["translateZ"], "kid": ["translateZ"]})  # a file that stands as its sender

    def rig(self, scale=1.0):
        """A rod keyed as its hand carries it, and the rig that says so; where it is sampled
        *scale* times as far, a rig that does not hold."""
        hand, rod = self.scene.make("transform", "hand"), self.scene.make("transform", "rod")
        for node, plug, turn in ((hand, "tx", 100.0), (rod, "tx", 100.0 * scale)):
            curve = self.scene.make("animCurveTL", f"{node.name}_{plug}")
            self.scene.run(curve, "ktv[]", ["1", "0", "10", repr(turn)], 2)
            self.scene.wire(curve, "o", node, plug)
        sources = [{"role": "space", "id": "/hand", "weight": 1.0}]
        params = {"compose": "matrix", "maintain_offset": True}
        record = {"id": "hold", "shape": "transform", "op": "blend", "target": {"id": "/rod", "channels": ["translate", "rotate"]}, "sources": sources, "params": params}
        source = {"app": "blender", "linear_unit": "m", "up_axis": "z", "angular_unit": "rad", "fps": 24, "census": {}}
        graph = {"version": 1, "source": source, "policy": {"fallback": "bake"}, "nodes": [{"id": "/hand"}, {"id": "/rod"}], "records": [record]}
        samples = {f"/{name}": {"1": [0.0, 0.0, 0.0], "10": [far, 0.0, 0.0]} for name, far in (("hand", 1.0), ("rod", scale))}
        return {"graph": graph, "coverage": {}, "verify_samples": samples, "verify_axes": {}}

    def test_a_rig_that_holds_takes_the_keys_place(self):
        _landing, left = self.land(rig=self.rig())
        self.assertNotIn("rig", left)
        back = self.again(self.scene)
        self.assertEqual([node.type for node in back.nodes.values() if node.name == "rod_parentConstraint1"], ["parentConstraint"])
        self.assertEqual(back.find("rod_tx"), [])
        self.assertTrue(back.find("hand_tx"))

    def test_one_that_does_not_leaves_the_keys(self):
        self.land(rig=self.rig(scale=2.0))
        back = self.again(self.scene)
        self.assertFalse([node.name for node in back.nodes.values() if back.is_a(node, "constraint")])
        self.assertEqual(back.find("rod")[0].sources["translateX"], (back.find("rod_tx")[0].id, "output"))

    def test_the_clock_a_scene_opens_with(self):
        self.land(scene={"frame_start": 5, "frame_end": 50, "anim_start": 1, "anim_end": 90, "frame_current": 7})
        script = self.again(self.scene).find("sceneConfigurationScriptNode")[0]
        self.assertEqual(script.values["before"], "playbackOptions -min 5 -max 50 -ast 1 -aet 90 ")


class TestMeshWriting(_Case):
    """``MaParts.mesh``: what it writes is what a reader of Maya's own files reads back."""

    #: Two squares that meet at a right angle, each cut in two.
    CORNERS = [0, 1, 2, 0, 2, 3, 0, 4, 5, 0, 5, 1]
    POINTS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1)]

    def _read(self, normals, soft=None):
        scene = MaText.new()
        shape = scene.make("mesh", "aShape", scene.make("transform", "a"))
        totals = [3] * 4
        ends, stated, sides = ptk.MaParts.edges(self.CORNERS, totals, normals)
        ptk.MaParts(scene).mesh(shape, self.POINTS, ends, stated if soft is None else [soft] * len(ends), sides, totals, normals=normals)
        again = self.again(scene)
        return ptk.MaMesh.of(MaEval(again), again.find("aShape")[0])

    def test_a_normal_is_stated_once_where_soft_edges_share_it(self):
        """Maya numbers a mesh's normals by what its soft edges join, not by its corners."""
        normals = [(0, 0, 1)] * 6 + [(0, 1, 0)] * 6
        mesh = self._read(normals)
        self.assertEqual(sum(not hard for _a, _b, hard in mesh.edges), 2)
        self.assertEqual(mesh.normals, [tuple(map(float, n)) for n in normals])

    def test_an_edge_whose_normals_differ_is_hard_whatever_is_said_of_it(self):
        normals = [(0, 0, 1)] * 6 + [(0, 1, 0)] * 6
        mesh = self._read(normals, soft=True)
        self.assertEqual(mesh.normals, [tuple(map(float, n)) for n in normals])

    def test_a_lone_face_is_named_by_itself(self):
        """Maya reads no face of a range of one (``fc[0:0]``)."""
        for count in (1, 513):
            scene = MaText.new()
            shape = scene.make("mesh", "aShape", scene.make("transform", "a"))
            totals, corners = [3] * count, list(range(3 * count))
            ends, soft, sides = ptk.MaParts.edges(corners, totals)
            ptk.MaParts(scene).mesh(shape, [(i, 0, i % 3) for i in corners], ends, soft, sides, totals)
            text = "".join(shape.text)
            self.assertIn(f'.fc[{count - 1}]"', text)
            self.assertNotRegex(text, r"\.\w+\[(\d+):\1\]")


class TestSkinWriting(_Case):
    """``MaParts.skin``: a skin stated as the app it leaves blends it."""

    STILL = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    def _skin(self, volume):
        scene = MaText.new()
        shape, joint = scene.make("mesh", "aShape", scene.make("transform", "a")), scene.make("joint", "j")
        parts = MaParts(scene)
        pose = parts.pose({joint.id: self.STILL}, lambda node: self.STILL)
        parts.skin(shape, (shape, "o"), "a_skin", [(joint, self.STILL)], [["0", "1"]], pose, volume=volume)
        again = self.again(scene)
        values, skin = MaEval(again), again.find("a_skin")[0]
        return int(values.number(skin, "skinningMethod")), bool(values.get(skin, "dqsSupportNonRigid"))

    def test_a_skin_that_keeps_its_volume_blends_a_stretch_apart(self):
        """Blender's dual quaternions blend what the bones stretch apart from how they
        turn. Maya's do only where the skin says so: without, a tube whose joints
        stretch came back up to 1.2 cm off its rig. Fixed: 2026-12-17"""
        self.assertEqual(self._skin(True), (1, True))
        self.assertEqual(self._skin(False), (0, False))


class TestMatrixParts(unittest.TestCase):
    def test_a_matrix_parts_into_what_makes_it_again_mirrored_and_sheared_too(self):
        """Added: 2026-12-17. A mirrored matrix's shear came out with its sign turned."""
        matrix = ptk.MaMatrix
        for sizes in ((2.0, 0.5, 1.5), (-2.0, 0.5, 1.5), (2.0, -0.5, -1.5)):
            with self.subTest(sizes):
                made = matrix.mul(matrix.mul(matrix.scaling(sizes), matrix.shearing((0.3, -0.2, 0.4))), matrix.rotation((0.4, -0.7, 1.1)))
                size, shear, turn, _move = matrix.parts(made)
                again = matrix.mul(matrix.mul(matrix.scaling(size), matrix.shearing(shear)), turn)
                self.assertLess(max(abs(a - b) for a, b in zip(made, again)), 1e-9)


class TestAMapsPlacement(unittest.TestCase):
    """A tiled map crossed a ``.ma`` as one that fills its UVs once. Added: 2026-12-17"""

    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = held.name

    def _there_and_back(self, maps):
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene
        from pythontk.file_utils.ma_file.ma_shading import MaShading
        from pythontk.file_utils.ma_file.ma_text import MaText

        scene = MaText.new()
        MaShading(scene).material("wood", {"name": "wood", "family": "pbr", "maps": maps})
        path = scene.write(os.path.join(self.folder, "wood.ma"))
        read = MaTextScene(MaText.load(path))
        (shader,) = read.scene.find("wood")
        return {stated["channel"]: stated for stated in MaMaterials(read, path).reading(shader)["maps"]}

    def test_each_map_keeps_its_own_placement(self):
        # Named as maps of a known kind, where a name alone tells nothing of how one is tiled.
        files = {name: f"{self.folder}/wood_{name}.png".replace("\\", "/") for name in ("BaseColor", "Roughness", "Normal")}
        for file in files.values():
            open(file, "wb").close()
        tiled = {"scale": [4.0, 2.0], "rotation": 30.0, "offset": [0.25, 0.1]}
        found = self._there_and_back(
            [
                {"channel": "baseColor", "file": files["BaseColor"], "uv": tiled},
                {"channel": "roughness", "file": files["Roughness"], "uv": {"scale": [8.0, 8.0]}},
                {"channel": "normal", "file": files["Normal"]},
            ]
        )
        self.assertEqual(found["baseColor"].get("uv"), tiled)
        self.assertEqual(found["roughness"].get("uv"), {"scale": [8.0, 8.0]})
        self.assertNotIn("uv", found["normal"])
        for stated in found.values():
            self.assertEqual(ptk.MaterialReading.check({"name": "wood", "family": "pbr", "maps": [stated]}), [])

    def test_a_map_reads_the_set_it_names_of_each_mesh_that_has_it_past_its_first(self):
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene

        file = f"{self.folder}/wood_BaseColor.png".replace("\\", "/")
        light = f"{self.folder}/wood_light.png".replace("\\", "/")
        uv = {"scale": [0.5, 0.5], "offset": [0.25, 0.0], "set": "lightmap"}
        scene = MaText.new()
        parts, shading = ptk.MaParts(scene), MaShading(scene)
        maps = [{"channel": "baseColor", "file": file}, {"channel": "ambientOcclusion", "file": light, "uv": uv}]
        group = shading.material("wood", {"name": "wood", "family": "pbr", "maps": maps})
        for name, sets in (("a", ["map1", "lightmap"]), ("b", ["lightmap"]), ("c", ["map1", "x", "lightmap"]), ("d", ["map1"])):
            shape = scene.make("mesh", f"{name}Shape", scene.make("transform", name))
            parts.sets(shape, sets, [])
            for _again in range(2):  # worn by two of its instances
                shading.read_sets(group, shape)
        path = scene.write(os.path.join(self.folder, "wood.ma"))
        read = MaTextScene(MaText.load(path))
        (chooser,) = [node for node in read.scene.nodes.values() if node.type == "uvChooser"]
        told = sorted((plug, read.scene.nodes[uid].name, name) for plug, (uid, name) in chooser.sources.items())
        self.assertEqual(told, [("uvSets[0]", "aShape", "uvSet[1].uvSetName"), ("uvSets[1]", "cShape", "uvSet[2].uvSetName")])
        found = {m["channel"]: m for m in MaMaterials(read, path).reading(read.scene.find("wood")[0])["maps"]}
        self.assertNotIn("uv", found["baseColor"])
        self.assertEqual(found["ambientOcclusion"]["uv"], uv)

    def test_what_a_placement_does_beside_that_is_said(self):
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene
        from pythontk.file_utils.ma_file.ma_shading import MaShading
        from pythontk.file_utils.ma_file.ma_text import MaText

        file = f"{self.folder}/wood_BaseColor.png".replace("\\", "/")
        open(file, "wb").close()
        scene = MaText.new()
        MaShading(scene).material("wood", {"name": "wood", "family": "pbr", "maps": [{"channel": "baseColor", "file": file}]})
        placed = next(node for node in scene.nodes.values() if node.type == "place2dTexture")
        shader = scene.find("wood")[0]
        self.assertNotIn("unread", MaMaterials(MaTextScene(scene)).entry(shader))
        scene.put(placed, "mirrorU", True)
        scene.put(placed, "wrapV", False)
        told = MaMaterials(MaTextScene(scene)).entry(shader)["unread"]
        self.assertEqual(told, ["place2dTexture1.mirrorU is left out", "place2dTexture1.wrapV is left out"])

    def test_one_image_tiled_two_ways_is_two_images(self):
        file = f"{self.folder}/grain_mask.png".replace("\\", "/")
        open(file, "wb").close()
        found = self._there_and_back(
            [
                {"channel": "roughness", "file": file, "output": "g", "uv": {"scale": [2.0, 2.0]}},
                {"channel": "metallic", "file": file, "output": "b"},
            ]
        )
        self.assertEqual((found["roughness"]["uv"], found["metallic"].get("uv")), ({"scale": [2.0, 2.0]}, None))


class TestAFileOnDisk(unittest.TestCase):
    """``MaFile``: a scene file asked and edited where it lies, byte for byte, with no
    application and without reading it whole."""

    def setUp(self):
        self.store = ptk.TempArtifacts("ma_file_on_disk_test", policy="scoped")
        self.addCleanup(self.store.cleanup)

    def _write(self, text, codec="utf-8", extension=".ma"):
        path = self.store.path(extension=extension)
        with open(path, "wb") as fh:
            fh.write(text.encode(codec) if isinstance(text, str) else text)
        return path

    def _cp1252(self):
        """What a computer on code page 1252 writes: its header names the code page, and a
        letter outside ASCII is one byte."""
        return self._write(
            "//Maya ASCII 2025 scene\r\n"
            "//Codeset: 1252\r\n"
            'fileInfo "source" "../scenes/caf\u00e9.ma";\r\n'
            'fileInfo "note" "a \\"b\\"";\r\n'
            'createNode transform -n "caf\u00e9_root";\r\n'
            'fileInfo "late" "never read";\r\n',
            codec="cp1252",
        )

    def test_the_header_records_are_read_in_the_files_code_page(self):
        info = ptk.MaFile.file_info(self._cp1252())

        self.assertEqual(info, {"source": "../scenes/caf\u00e9.ma", "note": 'a "b"'})

    def test_a_file_of_another_kind_or_gone_has_no_records(self):
        other = self._write('fileInfo "source" "x";\n', extension=".txt")

        self.assertEqual(ptk.MaFile.file_info(other), {})
        self.assertEqual(ptk.MaFile.file_info(other[:-4] + "_gone.ma"), {})

    def test_a_record_is_stamped_and_every_other_byte_kept(self):
        path = self._cp1252()
        with open(path, "rb") as fh:
            before = fh.read()

        ptk.MaFile.stamp_file_info(path, {"key": "caf\u00e9"})

        with open(path, "rb") as fh:
            after = fh.read()
        stamped = 'fileInfo "key" "caf\u00e9";\r\n'.encode("cp1252")
        self.assertEqual(after.replace(stamped, b""), before, "only the record added")
        self.assertLess(after.index(stamped), after.index(b"createNode"), "in the header")
        self.assertEqual(ptk.MaFile.file_info(path)["key"], "caf\u00e9")

    def test_a_stamp_replaces_the_record_of_its_key(self):
        path = self._cp1252()

        ptk.MaFile.stamp_file_info(path, {"source": "elsewhere.ma"})

        with open(path, "rb") as fh:
            self.assertEqual(fh.read().count(b'fileInfo "source"'), 1)
        self.assertEqual(ptk.MaFile.file_info(path)["source"], "elsewhere.ma")

    def test_a_file_with_no_node_is_stamped_at_its_end(self):
        path = self._write("//Maya ASCII 2025 scene\n")

        ptk.MaFile.stamp_file_info(path, {"key": "k1"})

        with open(path, "rb") as fh:
            self.assertEqual(fh.read(), b'//Maya ASCII 2025 scene\nfileInfo "key" "k1";\n')

    def test_a_value_the_code_page_cannot_spell_leaves_the_file_as_it_was(self):
        path = self._cp1252()
        with open(path, "rb") as fh:
            before = fh.read()

        with self.assertRaises(ValueError):
            ptk.MaFile.stamp_file_info(path, {"key": "\u0151"})  # a letter code page 1252 has no byte for

        with open(path, "rb") as fh:
            self.assertEqual(fh.read(), before)

    def test_the_textures_a_caller_moves_are_named_where_they_went(self):
        path = self._write(
            "//Maya ASCII 2025 scene\r\n"
            "//Codeset: 1252\r\n"
            'createNode file -n "file1";\r\n'
            '\tsetAttr ".ftn" -type "string" "C:/tmp/caf\u00e9.png";\r\n'
            'createNode file -n "file2";\r\n'
            '\tsetAttr ".ftn" -type "string" "C:/kept/b.png";\r\n'
            'createNode transform -n "ftn";\r\n'
            '\tsetAttr ".note" -type "string" "C:/tmp/caf\u00e9.png";\r\n',
            codec="cp1252",
        )
        with open(path, "rb") as fh:
            before = fh.read()
        asked = []

        def repath(texture):
            asked.append(texture)
            return "D:/home/caf\u00e9 \"1\".png" if "/tmp/" in texture else None

        changed = ptk.MaFile.repath_textures(path, repath)

        self.assertEqual(changed, 1)
        self.assertEqual(asked, ["C:/tmp/caf\u00e9.png", "C:/kept/b.png"])
        with open(path, "rb") as fh:
            after = fh.read()
        old = '\tsetAttr ".ftn" -type "string" "C:/tmp/caf\u00e9.png";\r\n'.encode("cp1252")
        new = '\tsetAttr ".ftn" -type "string" "D:/home/caf\u00e9 \\"1\\".png";\r\n'.encode("cp1252")
        self.assertEqual(after, before.replace(old, new, 1), "only that line, in its code page")

    def test_a_file_whose_textures_all_stay_is_not_written(self):
        path = self._write(
            'createNode file -n "file1";\n\tsetAttr ".ftn" -type "string" "C:/kept/b.png";\n'
        )
        with mock.patch.object(ptk.FileUtils, "atomic_write") as write:
            self.assertEqual(ptk.MaFile.repath_textures(path, lambda texture: None), 0)
        write.assert_not_called()


class TestAFilesRigLogic(unittest.TestCase):
    """``MaFile.has_rig_logic``: whether a scene file declares what moves a node by rule,
    answered from its node types alone."""

    def setUp(self):
        self.store = ptk.TempArtifacts("ma_file_rig_logic_test", policy="scoped")
        self.addCleanup(self.store.cleanup)

    def _write(self, data, extension=".ma"):
        path = self.store.path(extension=extension)
        with open(path, "wb") as fh:
            fh.write(data)
        return path

    def test_every_declared_kind_is_found_in_a_text_scene(self):
        for kind in sorted(ptk.MaFile.RIG_LOGIC_TYPES):
            with self.subTest(kind=kind):
                path = self._write(
                    f'createNode transform -n "a";\ncreateNode {kind} -n "n";\n'.encode()
                )
                self.assertTrue(ptk.MaFile.has_rig_logic(path))

    def test_keys_and_still_nodes_are_no_rig_logic(self):
        path = self._write(
            b'createNode transform -n "parentConstraint1";\n'
            b'createNode animCurveTL -n "cube_translateX";\n'
            b'createNode animCurveTU -n "cube_visibility";\n'
            b'\tsetAttr ".note" -type "string" "createNode ikHandle";\n'
        )

        self.assertFalse(ptk.MaFile.has_rig_logic(path))

    def test_a_binary_scene_is_asked_by_its_type_names(self):
        driven = self._write(b"\x00\x01FOR4junk parentConstraint junk\x02", ".mb")
        keyed = self._write(b"FOR4 transform mesh animCurveTL cube_translateX", ".mb")

        self.assertTrue(ptk.MaFile.has_rig_logic(driven))
        self.assertFalse(ptk.MaFile.has_rig_logic(keyed))

    def test_a_type_name_cut_by_a_read_is_still_found(self):
        path = self._write(b"AAAAA" + b"parentConstraint", ".mb")

        self.assertTrue(ptk.MaFile.has_rig_logic(path, chunk_size=8))

    def test_a_file_of_another_kind_or_gone_has_none(self):
        other = self._write(b'createNode parentConstraint -n "n";\n', ".fbx")

        self.assertFalse(ptk.MaFile.has_rig_logic(other))
        self.assertFalse(ptk.MaFile.has_rig_logic(other[:-4] + "_gone.ma"))


if __name__ == "__main__":
    unittest.main()

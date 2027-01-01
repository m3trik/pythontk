# !/usr/bin/python
# coding=utf-8
"""A ``.ma`` written with no Maya (``MaText``): what is authored, spliced in from another
file, and read back. What Maya makes of such a file is held by ``m3trik/tests/rig_transfer``."""

import gzip
import itertools
import json
import math
import os
import shutil
import sys
import tempfile
import tracemalloc
import unittest
from unittest import mock

import pythontk as ptk
from pythontk import MaEval, MaFile, MaLanding, MaParts, MaShading, MaText
from pythontk.file_utils.ma_file.ma_scene import MaTextScene  # internal: what a reader reads a text through
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaSkin  # internal: what the evaluator reads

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
    def test_what_is_set_again_is_stated_once(self):
        """The later word holds; what was said of it by other flags, its lock, stays."""
        scene = MaText.new()
        top = scene.make("transform", "top")
        scene.put(top, "tx", 1, flags="-l on")
        scene.put(top, "t", 1, 2, 3, kind="double3")
        scene.put(top, "sx", 2)
        scene.put(top, "t", 4, -0.0, 6, kind="double3")
        said = "".join(top.text)
        self.assertEqual(said.count('".t" -type "double3"'), 1, said)
        self.assertIn('setAttr ".t" -type "double3" 4 0 6;', said)
        self.assertIn('setAttr -l on ".tx" 1;', said)
        self.assertEqual([top.values[f"translate{x}"] for x in "XYZ"], [4, 0, 6])

    def test_a_new_file_says_of_mayas_own_nodes_what_a_new_scene_holds(self):
        """Bug, fixed 2026-12-24: unsaid, Maya opens the file with their types' own: pixels of
        no width, a viewport that rounds its light, a default group no longer a renderable set."""
        back = self.again(MaText.new())
        held = {(name, attr): back.find(name)[0].values.get(attr) for name, attr in (
            ("defaultResolution", "pixelAspect"), ("hardwareRenderingGlobals", "floatingPointRTEnable"),
            ("initialShadingGroup", "renderableOnlySet"), ("initialParticleSE", "renderableOnlySet"),
            ("defaultColorMgtGlobals", "workingSpaceName"),
        )}
        self.assertEqual(list(held.values()), [1, True, True, True, "ACEScg"], held)

    def test_many_places_of_one_node_are_set_as_fast_as_one(self):
        """What is set for the first time asks nothing of what the node says already."""
        scene = MaText.new()
        node = scene.make("mesh", "shape", scene.make("transform", "top"))
        looked = []

        class Text(list):
            def __iter__(self):
                looked.append(len(self))
                return super().__iter__()

        node.text = Text(node.text)
        for k in range(50):
            scene.put(node, f"pt[{k}]", 1, 2, 3, kind="float3")
        self.assertEqual(looked, [])
        scene.put(node, "pt[7]", 0, 0, 0, kind="float3")
        self.assertEqual(sum('".pt[7]"' in statement for statement in node.text), 1)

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

    def test_a_letter_the_code_page_has_not_is_written_by_its_number(self):
        """Maya reads every ``.ma`` in the system's code page, whatever it says of itself, and
        holds the number as any text. Bug, fixed 2026-12-24: such a letter became ``?``."""
        scene = MaText.new()
        top = scene.make("transform", "top")
        scene.say(top, 'addAttr -ci true -sn "note" -ln "note" -dt "string"')
        scene.put(top, "note", "caf\u00e9", kind="string")
        with mock.patch.object(MaText, "codeset", return_value="1252"):
            back = self.again(scene)
            self.assertEqual(back.find("top")[0].values["note"], "caf\u00e9")
            self.assertFalse(scene.numbered)
            words = "\u0142 \u2603\u2602 \U0001f600 &#233; &#99999999; caf\u00e9"  # a number of a letter it has is a person's words
            scene.put(top, "note", words, kind="string")
            scene.file_info["title"] = "\u2603"
            back = self.again(scene)
            self.assertTrue(scene.numbered)
            self.assertEqual((back.find("top")[0].values["note"], back.file_info["title"]), (words, "\u2603"))
            self.assertEqual(self.again(back).find("top")[0].values["note"], words)
            with open(scene.write(os.path.join(self.folder, "told.ma")), "rb") as fh:
                self.assertIn(b'"&#322; &#9731;&#9730; &#128512; &#233;', fh.read())

    def test_a_taken_name_is_numbered_as_maya_does(self):
        scene = MaText.new()
        one, two = scene.make("transform", "box"), scene.make("transform", "box")
        under = scene.make("transform", "box", one)
        curve = scene.make("animCurveTL", "box1")
        self.assertEqual([n.name for n in (one, two, under, curve)], ["box", "box1", "box", "box2"])

    def test_a_name_maya_numbers_takes_a_number_no_node_has(self):
        """Bug/Fixed 2026-12-19: ``#`` is a number no node of the scene has, as Maya's own
        tools name what they make (two IK handles make ``effector1`` and ``effector2``);
        two effectors under two joints were both written ``effector1``."""
        scene = MaText.new()
        joints = [scene.make("joint", name) for name in ("a", "b")]
        made = [scene.make("ikEffector", "effector#", joint).name for joint in joints]
        self.assertEqual(made, ["effector1", "effector2"])

    def test_a_name_a_dropped_node_had_is_free_again(self):
        """Bug/Fixed 2026-12-20: a node taken out of the scene left its name taken for ``#``:
        a HumanIK network made again after the first was dropped was numbered from 2."""
        scene = MaText.new()
        scene.drop(scene.make("HIKFK2State", "HIKFK2State#").id)
        self.assertEqual(scene.make("HIKFK2State", "HIKFK2State#").name, "HIKFK2State1")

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


class TestOrientedTransforms(_Case):
    """A transform whose type holds a joint orient (HumanIK's effector) composes it after its
    turn, as Maya does: its matrix and where its children stand are Maya's own."""

    #: Maya 2025's ``hikIKEffector.matrix`` at t (1, 2, 3), r (10, 20, 30) in yzx, ra (-90,
    #: -90, 0), jo (90, 0, 90), rp (0.5, 0.2, 0.1): measured in Maya.
    MAYA = [0.895720991, 0.418412044, -0.150383733, 0.0, -0.296198133, 0.813797681, 0.5, 0.0,
            0.331587956, -0.403317115, 0.852868532, 0.0, 1.078220335, 1.868366153, 2.989905013, 1.0]  # fmt: skip

    def test_only_a_type_that_is_no_joint_holds_its_orient_as_one(self):
        from pythontk.file_utils.ma_file.ma_text import MaNodeTypes

        table = MaNodeTypes.get()
        found = [kind for kind in ("hikIKEffector", "hikFKJoint", "joint", "transform", "ikHandle", "no_such_type") if table.oriented(kind)]
        self.assertEqual(found, ["hikIKEffector"])

    def scene(self):
        scene = MaText.new()
        node = scene.make("hikIKEffector", "eff")
        for short, value in (("t", (1, 2, 3)), ("r", (10, 20, 30)), ("ra", (-90, -90, 0)), ("jo", (90, 0, 90)), ("rp", (0.5, 0.2, 0.1))):
            scene.put(node, short, *map(float, value), kind="double3")
        scene.put(node, "ro", 3)
        return scene

    def test_an_effector_composes_its_joint_orient_as_maya_does(self):
        scene = self.scene()
        values = MaEval(scene)
        place = values.local(scene.find("eff")[0])
        self.assertEqual([round(v, 6) for v in place], [round(v, 6) for v in self.MAYA])

    def test_a_landed_effector_stands_where_maya_has_it(self):
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        scene = self.scene()
        values = MaEval(scene)
        nodes = MaNodes(values, scene.find("eff"))
        (uid,) = list(nodes.nodes)
        self.assertEqual([round(float(v), 6) for v in nodes.world(uid).T.flatten()], [round(v, 6) for v in self.MAYA])


    def test_a_node_of_another_type_returns_as_its_type(self):
        """A transform or a joint of a type Blender has no word for says its type, so the way
        back makes it again; a rig's apparatus, which its record writes, says none."""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        scene = MaText.new()
        top = scene.make("transform", "top")
        for kind, name in (("hikIKEffector", "eff"), ("hikFKJoint", "ctl"), ("ikHandle", "handle"), ("transform", "grp")):
            scene.make(kind, name, top)
        nodes = MaNodes(MaEval(scene), [top], plain=("ikHandle",))
        typed = {held.node.name: nodes.node_type(uid) for uid, held in nodes.nodes.items()}
        self.assertEqual(typed, {"top": "group", "eff": "hikIKEffector", "ctl": "hikFKJoint", "handle": "group", "grp": "group"})


    def test_a_node_of_another_type_carries_the_settings_its_type_holds(self):
        """What the file sets of the attributes a transform's type holds beyond a transform's
        rides as its notes, a choice by its word; what places it (its joint orient) does not:
        the place has it."""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        scene = self.scene()
        node = scene.find("eff")[0]
        scene.put(node, "rt", 1.0)
        scene.put(node, "pin", 3)
        scene.put(node, "lk", 2)
        nodes = MaNodes(MaEval(scene), [node])
        self.assertEqual(nodes.notes(next(iter(nodes.nodes))), {"reachTranslation": 1.0, "pinning": "pinAll", "look": "Square"})

    def test_what_a_handles_or_a_constraints_record_says_is_no_setting_of_it(self):
        """The pole a constraint holds, a twist and a share a control drives, a target's
        weight: each is a part of the record its IK or its constraint is. Told as the
        handle's own too, they landed keyed on every frame and were written back as keys, and
        Maya refused the pole's constraint beside them. Added: 2026-12-22"""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        scene = MaText.new()
        control, handle = scene.make("transform", "ctl"), scene.make("ikHandle", "leg_IK")
        for name in ("roll", "ikfk", "follow"):
            scene.give(control, name, 1.0)
        pole, point = (scene.make(kind, name, handle) for kind, name in (("poleVectorConstraint", "leg_IK_pole"), ("pointConstraint", "leg_IK_point")))
        scene.put(handle, "poleVectorX", 0.0)  # as a hand-made file may state beside its wire
        for axis in "XYZ":
            scene.wire(pole, f"constraintTranslate{axis}", handle, f"poleVector{axis}")
        scene.wire(control, "roll", handle, "twist")
        scene.wire(control, "ikfk", handle, "ikBlend")
        scene.wire(control, "follow", point, "rotateOrder")
        nodes = MaNodes(MaEval(scene), [control, handle, pole, point])
        said = {held.node.name: set(nodes.notes(uid)) for uid, held in nodes.nodes.items()}
        self.assertEqual(said["ctl"], {"roll", "ikfk", "follow"})
        for node in (handle, pole, point):
            self.assertEqual([plug for plug in node.sources if nodes.crosses(node, plug)], [], node.name)
            self.assertFalse(said.get(node.name, set()) & set(node.sources), node.name)
        self.assertNotIn("poleVector", said["leg_IK"])

    def test_a_choice_is_given_by_its_word(self):
        scene = MaText.new()
        node = scene.make("hikIKEffector", "eff")
        scene.give(node, "look", "Square")
        self.assertEqual(MaEval(scene).number(node, "look"), 2)
        with self.assertRaises(ValueError):
            scene.give(node, "look", "Star")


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

    def test_a_chain_a_thousand_deep_is_read(self):
        joints = [f'createNode joint -n "g{i}"' + (f' -p "g{i - 1}"' if i else "") + ';\n\tsetAttr ".tx" 1;' for i in range(1200)]
        scene = ptk.MaText.parse(("//Maya ASCII 2025 scene\ncurrentUnit -l centimeter -a degree -t film;\n" + "\n".join(joints) + "\n").encode())
        self.assertAlmostEqual(ptk.MaEval(scene).world(scene.find("g1199")[0])[12], 1200.0)

    def test_a_statement_ends_where_it_does_and_not_where_a_line_does(self):
        """Bug: a comment after a statement, or another one on its line, lost the node it made. Fixed: 2026-12-31"""
        rows = (
            ("one a line", ['createNode transform -n "a";\n', '\tsetAttr ".tx" 3;\n'], None),
            ("a comment after one", ['createNode transform -n "a"; // hello; "b\n', '\tsetAttr ".tx" 3;\n'], ['createNode transform -n "a";\n', '\tsetAttr ".tx" 3;\n']),
            ("two on a line", ['createNode transform -n "a"; setAttr ".tx" 3;\n'], ['createNode transform -n "a";\n', 'setAttr ".tx" 3;\n']),
            ("a comment within one", ['setAttr ".t" // of a\n', '  1 2 3;\n'], ['setAttr ".t" \n  1 2 3;\n']),
            ("a comment by itself", ['\t// a; b\n', 'select -ne :time1; ;\n', '  \n'], ['select -ne :time1;\n']),
            ("what a string holds", ['setAttr ".b" -type "string" "http://a; // \\"; b\n', 'c; d // e\n', '" ; setAttr ".c" 1;\n'], ['setAttr ".b" -type "string" "http://a; // \\"; b\nc; d // e\n" ;\n', 'setAttr ".c" 1;\n']),
            ("a last one not ended", ['select "a"; select "b"'], ['select "a";\n', 'select "b"']),
            ("held with its lines", ['setAttr ".b"\n\t1; // x\nsetAttr ".c" 2;\n'], ['setAttr ".b"\n\t1;\n', 'setAttr ".c" 2;\n']),
        )
        for what, lines, want in rows:
            with self.subTest(what):
                self.assertEqual(list(MaText.statements(lines)), lines if want is None else want)
        scene = MaText.parse(b'createNode transform -n "a"; // hello\ncreateNode transform -n "b"; createNode transform -n "c";\n\tsetAttr ".tx" 3;\n')
        self.assertEqual([scene.find(name)[0].values.get("translateX") for name in "abc"], [None, None, 3.0])

    def test_a_long_string_costs_its_letters(self):
        """Bug: a string took 230 bytes a letter to read, so one of 20 MB several GB. Fixed: 2026-12-31"""
        long, said = "a" * 400_000, 'a \\"b\\" \\\\'
        for what, work, want in (
            ("a statement", lambda: MaText.tokens(f'setAttr ".b" -type "string" "{said}{long}";'), [("setAttr", False), (".b", True), ("-type", False), ("string", True), (f'a "b" \\{long}', True)]),
            ("a word of the file", lambda: MaFile._FILE_INFO.match(f'fileInfo "{said}" "{long}";').groups(), (said, long)),
            ("a texture", lambda: MaFile._TEXTURE.match(f'\tsetAttr ".ftn" -type "string" "{said}{long}";\n').group(2), said + long),
        ):
            with self.subTest(what):
                tracemalloc.start()
                try:
                    told, most = work(), tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertEqual(told, want)
                self.assertLess(most, 20 * len(long))

    def test_a_number_that_is_none_is_read_however_it_is_spelled(self):
        """Bug: the way C++ on Windows spells one failed the file, or was a word. Fixed: 2026-12-31"""
        for said, want in (("-nan(ind)", math.nan), ("nan", math.nan), ("1.#QNAN", math.nan), ("-1.#IND00", math.nan), ("1.#INF", math.inf), ("-1.#INF00", -math.inf), ("-inf", -math.inf), ("2.5e1", 25.0)):
            with self.subTest(said):
                self.assertEqual(repr(MaText.real(said)), repr(want))
                scene = MaText.parse(f'createNode transform -n "a";\n\tsetAttr ".tx" {said};\n\tsetAttr ".t" -type "double3" 1 {said} 3 ;\n'.encode())
                self.assertEqual([repr(scene.find("a")[0].values[f"translate{axis}"]) for axis in "XYZ"], ["1.0", repr(want), "3.0"])
        for word in ("1.#", "ind", "1.#INFO", "a"):
            self.assertRaises(ValueError, MaText.real, word)

    def test_a_wire_a_file_cuts_moves_nothing(self):
        """Added: 2026-12-23"""
        for name, cut, at in (("wired", "", 100.0), ("cut", 'disconnectAttr "ctl_tx.o" "ctl.tx";\n', 0.0)):
            with self.subTest(name):
                text = self.read(METERS + cut)
                values = MaEval(text)
                values.go(30.0)
                self.assertAlmostEqual(values.number(text.find("ctl")[0], "translateX"), at)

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


class TestDefaultShader(_Case):
    """Bug/Fixed 2026-12-19: a file that names no default shader (Maya writes none when it
    exports a selection) was read as giving every bare face ``lambert1``, so a send from
    Maya 2025 landed that material in Blender and its return made a ``lambert2``."""

    @staticmethod
    def shader_of(version):
        scene = MaText.parse(
            f'//Maya ASCII {version} scene\nrequires maya "{version}";\n'
            'createNode transform -n "box";\ncreateNode mesh -n "boxShape" -p "box";\n'
            'connectAttr "boxShape.iog" ":initialShadingGroup.dsm" -na;\n'.encode()
        )
        group = scene.find("initialShadingGroup")[0]
        return scene.nodes[group.sources["surfaceShader"][0]].name

    def test_from_maya_2024_on_it_is_standard_surface(self):
        self.assertEqual(self.shader_of("2025"), "standardSurface1")
        self.assertEqual(self.shader_of("2025ff03"), "standardSurface1")

    def test_before_it_is_lambert(self):
        self.assertEqual(self.shader_of("2023"), "lambert1")

    def test_the_default_as_maya_makes_it_is_no_material_of_its_own(self):
        """Its values stated as a new scene's (a file Maya saved) are still the default;
        changed, it is a material. Added: 2026-12-20: a mesh with none, made in Blender,
        came back from Maya wearing ``standardSurface1``."""
        head = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncreateNode blinn -n "paint";\n'

        def default(said=""):
            scene = MaText.parse((head + said).encode())
            return [MaShading.as_maya_makes(scene, scene.find(name)[0]) for name in ("standardSurface1", "paint")]

        self.assertEqual(default(), [True, False])
        saved = 'select -ne :standardSurface1;\n\tsetAttr ".bc" -type "float3" 0.40000001 0.40000001 0.40000001 ;\n\tsetAttr ".sr" 0.5;\n'
        self.assertEqual(default(saved), [True, False])
        self.assertEqual(default(saved.replace(".sr\" 0.5", ".sr\" 0.9")), [False, False])

    def test_a_mesh_on_the_default_reads_as_wearing_nothing(self):
        """Bug/Fixed 2026-12-21: the reading still listed Maya's default as what a mesh wears,
        so the other app made it a material: a mesh made with none came back wearing it."""
        import os
        import tempfile

        text = (
            '//Maya ASCII 2025 scene\nrequires maya "2025";\n'
            'createNode transform -n "box";\ncreateNode mesh -n "boxShape" -p "box";\n'
            'createNode transform -n "ball";\ncreateNode mesh -n "ballShape" -p "ball";\n'
            'createNode standardSurface -n "paint";\ncreateNode shadingEngine -n "paintSG";\n'
            'connectAttr "paint.oc" "paintSG.ss";\n'
            'connectAttr "boxShape.iog" ":initialShadingGroup.dsm" -na;\n'
            'connectAttr "ballShape.iog" "paintSG.dsm" -na;\n'
            'select -ne :standardSurface1;\n\tsetAttr ".bc" -type "float3" 0.40000001 0.40000001 0.40000001 ;\n'
            'select -ne paint;\n\tsetAttr ".bc" -type "float3" 0.8 0.1 0.1 ;\n'
        )
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, "worn.ma")
        with open(path, "w") as f:
            f.write(text)
        worn = ptk.MaReading(path).materials()
        names = repr(worn)
        self.assertIn("paint", names)
        self.assertNotIn("standardSurface1", names)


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

    #: As Maya writes two made with *Group*: the group is wired to the reference's node, and an
    #: edit names what it changes with the group before it, or as the file it is in has it.
    GROUPED = r"""//Maya ASCII 2025 scene
file -rdi 1 -ns "one" -rfn "oneRN" -shd "displayLayers" -shd "shadingNetworks" -typ "mayaAscii" "part.ma";
file -rdi 1 -ns "three" -rfn "threeRN" -typ "mayaAscii" "part.ma";
file -r -ns "one" -dr 1 -rfn "oneRN" -shd "displayLayers" -shd "shadingNetworks"
		 -typ "mayaAscii" "part.ma";
file -r -ns "three" -dr 1 -rfn "threeRN" -typ "mayaAscii" "part.ma";
currentUnit -l centimeter -a degree -t film;
createNode transform -n "holder";
	setAttr ".t" -type "double3" 0 0 5 ;
createNode transform -n "oneGroup" -p "holder";
	setAttr ".t" -type "double3" 3 0 0 ;
createNode transform -n "threeGroup";
	setAttr ".t" -type "double3" -3 0 0 ;
createNode reference -n "oneRN";
	setAttr ".ed" -type "dataReferenceEdits" 
		"oneRN"
		"oneRN" 0
		"oneRN" 1
		2 "|holder|oneGroup|one:body|one:block" "translate" " -type \"double3\" 0 4 0";
createNode reference -n "threeRN";
	setAttr ".ed" -type "dataReferenceEdits" 
		"threeRN"
		"threeRN" 0
		"threeRN" 3
		0 "|three:body" "|holder" "-s -r "
		2 "|holder|three:body" "translate" " -type \"double3\" -2 0 -5"
		2 "|three:mark" "translate" " -type \"double3\" -3 7 0";
connectAttr "oneGroup.msg" "oneRN.asn[0]";
connectAttr "threeGroup.msg" "threeRN.asn[0]";
"""

    def test_what_a_reference_brought_hangs_under_the_group_it_was_made_with(self):
        self.read(
            """//Maya ASCII 2025 scene
currentUnit -l centimeter -a degree -t film;
createNode transform -s -n "persp";
createNode transform -n "body";
	setAttr ".t" -type "double3" 1 0 0 ;
createNode transform -n "block" -p "body";
createNode transform -n "mark";
	setAttr ".t" -type "double3" 0 2 0 ;
""",
            "part.ma",
        )
        scene = self.read(self.GROUPED)
        values = MaEval(scene)
        self.assertEqual(scene.missing, [])
        self.assertEqual({scene.nodes[uid].name for uid in scene.roots} - {"persp"}, {"holder", "threeGroup"})
        stands = {
            "|holder|oneGroup|one:body|one:block": (4, 4, 5),
            "|holder|oneGroup|one:mark": (3, 2, 5),
            "|holder|three:body|three:block": (-2, 0, 0),
            "|threeGroup|three:mark": (-6, 7, 0),
        }
        for path, place in stands.items():
            with self.subTest(path=path):
                [node] = scene.find(path)
                self.assertEqual(tuple(round(v, 6) for v in values.world(node)[12:15]), place)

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


class TestPlugins(unittest.TestCase):
    """A file names each plug-in that gives a node of it, so Maya loads that before it reads the
    node. Bug, fixed 2026-12-23: only Arnold's lights did, and a Maya with no plug-in loaded
    kept a quaternion node as one of no type it knows."""

    HEAD = '//Maya ASCII 2025 scene\n{}requires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'

    def _requires(self, text):
        return [line for line in "".join(text.stated()).splitlines() if line.startswith("requires") and "requires maya" not in line]

    def test_each_plug_in_a_node_needs_is_named_with_its_types(self):
        text = ptk.MaText.parse(self.HEAD.format("").encode())
        for node_type in ("quatToEuler", "transform", "quatProd", "quatProd", "inverseMatrix", "multMatrix"):
            text.make(node_type, node_type)
        self.assertEqual(
            self._requires(text),
            ['requires -nodeType "inverseMatrix" "matrixNodes" "1.0";', 'requires -nodeType "quatProd" -nodeType "quatToEuler" "quatNodes" "1.0";'],
        )

    def test_one_the_file_names_already_is_left_as_it_says(self):
        said = 'requires -nodeType "quatToEuler" "quatNodes" "1.0";'
        text = ptk.MaText.parse(self.HEAD.format(said + "\n").encode())
        text.make("quatProd", "turn")
        self.assertEqual(self._requires(text), [said])

    def test_a_node_taken_out_again_needs_none(self):
        text = ptk.MaText.parse(self.HEAD.format("").encode())
        text.drop(text.make("quatProd", "turn").id)
        self.assertEqual(self._requires(text), [])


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

    def test_an_attribute_no_key_goes_on_is_given_as_one(self):
        """Shown in the channel box, or not, a vector's parts each."""
        scene = self.read(METERS)
        shape = scene.find("shape")[0]
        for name, value in (("grip", 0.5), ("way", (1.0, 2.0, 3.0))):
            for keying in ("shown", "hidden", None):
                scene.give(shape, f"{name}_{keying}", value, {"keying": keying} if keying else None)
        again = self.again(scene)
        back = again.find("shape")[0]
        for name in ("grip", "way"):
            self.assertEqual([again.about(back, f"{name}_{keying}").get("keying") for keying in ("shown", "hidden", None)], ["shown", "hidden", None])

    def test_what_is_said_of_an_attribute_stands_beside_it(self):
        """Its description, and what another app holds of its choices beyond their words. (Bug, never
        released: an attribute of a person's own that is only called so was taken for either.)"""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        scene = MaText.new()
        node, held = scene.make("transform", "ctl"), json.dumps([["CHEST_X", "Chest", "", 0, 0], ["HIP_X", "Hip", "", 0, 1]])
        scene.give(node, "space", 1, {"items": [(0, "Chest"), (1, "Hip")], "choices": held, "description": "what it follows"})
        scene.give(node, "mode", 1, {"items": [(0, "walk"), (1, "run")]})
        for name, value in (("mode_choices", "walk, run"), ("grip", 0.5), ("grip_choices", held), ("grip_description", 2)):
            scene.give(node, name, value)
        again = self.again(scene)
        back = again.find("ctl")[0]
        self.assertEqual({word: again.about(back, "space").get(word) for word in MaText.BESIDE}, {"description": "what it follows", "choices": held})
        self.assertEqual([again.beside(back, name) for name in ("mode", "grip")], [{}, {}])
        nodes = MaNodes(MaEval(again), [back])
        self.assertEqual(nodes.notes(next(iter(nodes.nodes))), {"space": 1, "mode": 1, "mode_choices": "walk, run", "grip": 0.5, "grip_choices": held, "grip_description": 2})

    def test_a_link_is_given_as_an_attribute_of_the_kind_message(self):
        """2026-12-20: a link from a node to another is an attribute of the kind ``message``
        the other's ``message`` is wired into, one place each where it takes many."""
        scene = MaText.new()
        rig, one, two = (scene.make("transform", name) for name in ("rig", "one", "two"))
        scene.link(rig, "rigEnd", {0: one})
        scene.link(rig, "rigParts", {0: one, 2: two}, many=True)
        scene.link(rig, "rigNone", {}, many=True)
        scene.give(rig, "grip", 0.5)
        back = self.again(scene)
        held = back.find("rig")[0]
        self.assertEqual({name: (row[1], "a" in row[2]) for name, row in held.added.items()}, {"rigEnd": ("message", False), "rigParts": ("message", True), "rigNone": ("message", True), "grip": ("Double", False)})
        linked = {plug: back.nodes[end].name for plug, (end, _out) in held.sources.items()}
        self.assertEqual(linked, {"rigEnd": "one", "rigParts[0]": "one", "rigParts[2]": "two"})
        # Said again it is the same link, moved; an attribute of another kind is no link.
        scene.link(rig, "rigEnd", {0: two})
        self.assertEqual(self.again(scene).nodes[self.again(scene).find("rig")[0].sources["rigEnd"][0]].name, "two")
        for name, to, many in (("grip", {0: one}, False), ("rigEnd", {0: one, 1: two}, True), ("rigParts", {0: one}, False)):
            with self.subTest(name), self.assertRaises(ValueError):
                scene.link(rig, name, to, many=many)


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
        self.assertIn("\u0159e&#241;".encode("cp1250"), said)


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

    @unittest.skipUnless(os.name == "nt", "a reader blocks no rename elsewhere")
    def test_a_file_another_program_reads_is_written_once_it_lets_go(self):
        path = self.again(MaText.new()).path
        with open(path, "rb") as reader, mock.patch("time.sleep", side_effect=lambda _: reader.close()):
            MaText.set_document(path, "tool", {"a": 1})
            self.assertTrue(reader.closed, "the write met the reader")
        self.assertEqual(MaText.document(path, "tool"), {"a": 1})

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
        # Bug, fixed 2026-12-24: unsaid, and Maya opens a file that leaves it so with none.
        (paint,) = [node for node in back.nodes.values() if str(node.values.get("fileTextureName")).endswith("paint.png")]
        self.assertEqual(paint.values["colorSpace"], "sRGB")
        self.assertEqual(back.find("brass")[0].values["base"], 0.5)
        self.assertNotIn("metalness", back.find("brass")[0].values)  # a map drives it

    def test_an_occlusions_multiply_is_named_by_the_occlusions_map(self):
        """The multiply that puts an occlusion into the color is the occlusion's node: it
        takes the name that map states, and the color's own gain the color's.
        Added: 2026-12-20"""
        scene = MaText.new()
        maps = [
            {"channel": "baseColor", "file": "O:/t/paint.png", "scale": 0.5, "names": {"multiply": "dim"}},
            {"channel": "ambientOcclusion", "file": "O:/t/occ.png", "names": {"multiply": "shade"}},
        ]
        shading = MaShading(scene)
        shading.material("brass", {"name": "brass", "maps": maps})
        back = self.again(scene)
        self.assertEqual(self.wires(back, "brass")["baseColor"], "shade.output")
        self.assertEqual(self.wires(back, "shade")["input1"], "dim.output")
        entry = ptk.MaMaterials(MaTextScene(back)).entry(back.find("brass")[0])
        self.assertEqual(
            {m["channel"]: m.get("names") for m in entry["maps"]},
            {"baseColor": {"multiply": "dim"}, "ambientOcclusion": {"multiply": "shade"}},
        )

    def test_the_names_a_material_states_are_its_nodes(self):
        """A name an entry states of a map's node, and of the material's group, is that
        node's; one it does not state is Maya's own for it; a name is spelled as Maya
        takes one, and read back as given. Added: 2026-12-20"""
        scene = MaText.new()
        maps = [
            {"channel": "baseColor", "file": "O:/t/paint.png", "names": {"image": "paint tex", "placement": "paint_place"}},
            {"channel": "roughness", "file": "O:/t/rough.png", "scale": -1.0, "bias": 1.0, "names": {"invert": "flip"}},
            {"channel": "normal", "file": "O:/t/bumps.png", "names": {"normal_map": "dents"}},
            {"channel": "metallic", "file": "O:/t/metal.png", "scale": 0.5, "names": {"multiply": "half"}},
        ]
        shading = MaShading(scene)
        group = shading.material("brass", {"name": "brass", "maps": maps, "group": "brass_set"})
        self.assertEqual((group.name, shading.notices), ("brass_set", []))
        back = self.again(scene)
        types = {node.name: node.type for node in back.nodes.values()}
        named = ("paint_tex", "paint_place", "flip", "dents", "half", "brass_set")
        self.assertEqual([types.get(name) for name in named], ["file", "place2dTexture", "reverse", "bump2d", "multiplyDivide", "shadingEngine"])
        self.assertEqual(sorted(n for n, t in types.items() if t == "file" and n != "paint_tex"), ["file1", "file2", "file3"])
        materials = ptk.MaMaterials(MaTextScene(back))
        entry = materials.entry(back.find("brass")[0])
        stated = {m["channel"]: m.get("names") for m in entry["maps"]}
        self.assertEqual(stated["baseColor"], {"image": "paint_tex", "placement": "paint_place"})
        self.assertEqual((stated["roughness"], stated["normal"], stated["metallic"]), ({"invert": "flip"}, {"normal_map": "dents"}, {"multiply": "half"}))
        self.assertEqual(entry["group"], "brass_set")

    def test_the_nodes_made_under_a_stated_name_are_told_by_it(self):
        """What a material's entry names is found again by that name, material by material
        (``named_of``): two materials may each name a node alike, and Maya numbers the
        second. What a link to a named node of a material is wired to (RIG_GRAPH_SCHEMA
        15.32). Added: 2026-12-20"""
        scene = MaText.new()
        shading = MaShading(scene)
        maps = [{"channel": "baseColor", "file": "O:/t/paint.png", "names": {"image": "paint tex", "placement": "lay"}}]
        one = shading.material("brass", {"name": "brass", "maps": maps})
        two = shading.material("tin", {"name": "tin", "maps": maps + [{"channel": "roughness", "file": "O:/t/r.png", "scale": -1.0, "bias": 1.0, "names": {"invert": "flip"}}]})
        told = [{name: (node.type, node.name) for name, node in shading.named_of(group).items()} for group in (one, two)]
        self.assertEqual(told[0], {"paint tex": ("file", "paint_tex"), "lay": ("place2dTexture", "lay")})
        self.assertEqual(told[1], {"paint tex": ("file", "paint_tex1"), "lay": ("place2dTexture", "lay1"), "flip": ("reverse", "flip")})
        own = shading.material("standardSurface1")
        self.assertEqual(shading.named_of(own), {})

    def test_two_images_of_one_file_keep_their_own_names(self):
        """Two ``file`` nodes of one image, each named, stay two. Added: 2026-12-20"""
        scene = MaText.new()
        maps = [
            {"channel": "roughness", "file": "O:/t/part.png", "output": "g", "names": {"image": "rough_tex"}},
            {"channel": "metallic", "file": "O:/t/part.png", "output": "b", "names": {"image": "metal_tex"}},
            {"channel": "ambientOcclusion", "file": "O:/t/part.png", "output": "r", "names": {"image": "metal_tex"}},
        ]
        MaShading(scene).material("brass", {"name": "brass", "maps": maps})
        back = self.again(scene)
        self.assertEqual(sorted(node.name for node in back.nodes.values() if node.type == "file"), ["metal_tex", "rough_tex"])

    def test_a_material_named_as_the_files_default_shader_is_that_shader(self):
        """A mesh on Maya's default material comes back on it: the shader the file has
        already, in the shading group every scene has, not a numbered copy. A material of
        another name is made as before."""
        scene = MaText.new()
        shading = MaShading(scene)
        group = shading.material("standardSurface1", {"props": {"base_color": [0.4, 0.4, 0.4]}})
        back = self.again(scene)
        self.assertEqual(group.name, "initialShadingGroup")
        shaders = sorted(node.name for node in back.nodes.values() if node.type == "standardSurface")
        self.assertEqual(shaders, ["standardSurface1"])
        self.assertEqual(back.find("standardSurface1")[0].values["baseColorG"], 0.4)
        made = shading.material("standardSurface2", {})
        self.assertEqual(made.name, "standardSurface2SG")
        # Each group's shader is asked of the shading: the default group's wire to the
        # default shader is one no file states (a writer read it and stopped, 2026-12-18).
        self.assertEqual(shading.shader_of(group).name, "standardSurface1")
        self.assertEqual(shading.shader_of(made).name, "standardSurface2")

    def test_a_default_shader_a_person_changed_is_a_material_of_its_own(self):
        """Bug/Fixed 2026-12-19: Maya's import leaves a scene's default nodes as they are
        (measured in Maya 2025: a file's ``setAttr`` on ``:standardSurface1`` changes
        nothing), so a roughness a person set on the material named as it never arrived.
        One that no longer reads as Maya makes the shader is made as any other material:
        its own shader, numbered where the file has the name, in its own group."""
        scene = MaText.new()
        shading = MaShading(scene)
        made = {"base_color": [0.4, 0.4, 0.4], "roughness": 0.5, "metallic": 0.0, "opacity": 1.0}
        kept = shading.material("standardSurface1", {"props": dict(made)})
        self.assertEqual(kept.name, "initialShadingGroup")
        self.assertEqual(scene.find("standardSurface1")[0].text, [], "nothing is said on a node an import leaves alone")
        scene = MaText.new()
        shading = MaShading(scene)
        group = shading.material("standardSurface1", {"props": dict(made, roughness=0.93)})
        self.assertEqual(group.name, "standardSurface2SG")
        self.assertEqual(shading.shader_of(group).name, "standardSurface2")
        back = self.again(scene)
        self.assertAlmostEqual(back.find("standardSurface2")[0].values["specularRoughness"], 0.93)
        self.assertNotIn("specularRoughness", "".join(back.find("standardSurface1")[0].text))
        # A map makes it one too: the shader Maya makes reads no image.
        scene = MaText.new()
        mapped = MaShading(scene).material("standardSurface1", {"props": dict(made), "maps": [{"channel": "baseColor", "file": "O:/t/paint.png"}]})
        self.assertEqual(mapped.name, "standardSurface2SG")

    def test_the_default_shader_reads_as_maya_makes_it(self):
        """What ``standardSurface1`` holds that its type does not (measured in a new scene of
        Maya 2025: a base color of 0.4, a specular roughness of 0.5) is read of a file that
        says nothing of it, as Maya has it; a file that states either is read as it says."""
        bare = MaText.parse(b'//Maya ASCII 2025 scene\nrequires maya "2025";\n')
        held = bare.find("standardSurface1")[0].values
        self.assertEqual((held["baseColorG"], held["specularRoughness"]), (0.4, 0.5))
        said = MaText.parse(b'//Maya ASCII 2025 scene\nrequires maya "2025";\nselect -ne :standardSurface1;\n\tsetAttr ".sr" 0.25;\n')
        self.assertEqual(said.find("standardSurface1")[0].values["specularRoughness"], 0.25)
        self.assertEqual("".join(MaText.new().find("standardSurface1")[0].text), "")

    def test_a_material_named_as_an_older_maya_s_default_is_this_one_s(self):
        """Bug/Fixed 2026-12-19: ``lambert1``, the default of a file from before Maya 2024,
        is a name Maya made, so it comes back as the default this file's Maya makes (the
        names rule), not as a ``lambert2`` that left the default group bare."""
        scene = MaText.new()
        group = MaShading(scene).material("lambert1", {"props": {"base_color": [0.4, 0.4, 0.4]}})
        self.assertEqual(group.name, "initialShadingGroup")
        back = self.again(scene)
        self.assertEqual(sorted(n.name for n in back.nodes.values() if n.type in ("standardSurface", "lambert")), ["lambert1", "standardSurface1"])

    def test_an_image_of_the_project_is_named_by_its_path_in_it(self):
        """Given the project the file is written in, an image inside it is named as Maya names
        a file of its project, there or lost; one outside, and every image without a project,
        keeps its whole path."""
        with tempfile.TemporaryDirectory() as root:
            project = ptk.Workspace.create(os.path.join(root, "project"))
            inside = os.path.join(project.root, "sourceimages", "gone.png")
            outside = os.path.join(root, "far.png")
            def named(shading, path):
                return shading.image(path)[0].values["fileTextureName"]
            shading = MaShading(MaText.new(), project)
            self.assertEqual(named(shading, inside), "sourceimages/gone.png")
            self.assertEqual(named(shading, outside), outside.replace("\\", "/"))
            self.assertEqual(named(MaShading(MaText.new()), inside), inside.replace("\\", "/"))

    def test_values_alone_and_an_opacity(self):
        scene = MaText.new()
        shading = MaShading(scene)
        shading.material("glass", {"props": {"base_color": [0.1, 0.2, 0.3], "opacity": 0.25}})
        shading.material("leaf", {"maps": [{"channel": "opacity", "file": "O:/t/cut.png"}]})
        shading.material("odd", {"maps": [{"channel": "normal", "file": "O:/t/a.png", "scale": 2.0}]})
        shading.material("bright", {"maps": [{"channel": "baseColor", "file": "O:/t/a.png", "scale": 2.0}]})
        glass = scene.find("glass")[0].values
        self.assertEqual([glass[f"opacity{part}"] for part in "RGB"], [0.25] * 3)
        self.assertEqual(glass["baseColorG"], 0.2)
        leaf = self.wires(scene, "leaf")
        self.assertEqual([leaf[f"opacity{part}"] for part in "RGB"], ["file1.outAlpha"] * 3)
        self.assertIs(scene.find("file1")[0].values["alphaIsLuminance"], True)
        self.assertIs(scene.find("leaf")[0].values["thinWalled"], True)
        self.assertEqual(shading.notices, ["odd: normal: a normal map is read whole, as it is"])
        over = scene.nodes[scene.find("bright")[0].sources["baseColor"][0]]  # a gain is a multiply
        self.assertEqual((over.type, over.values["input2Y"]), ("multiplyDivide", 2.0))


class TestLanding(_Case):
    def setUp(self):
        super().setUp()
        self.scene = MaText.new()
        self.top = self.scene.make("transform", "top")
        self.kid = self.scene.make("transform", "kid", self.top)

    def land(self, **sections):
        """Land *sections*: a writer's own statements (``MaLanding.STATEMENTS``) as its
        words, the rest as the transfer's document."""
        nodes = {name: self.scene.find(name) for name in ("top", "kid", "hand", "rod")}
        landing = MaLanding(self.scene, {name: found for name, found in nodes.items() if found})
        said = {word: sections.pop(word) for word in MaLanding.STATEMENTS if word in sections}
        return landing, landing.land(sections, **said)

    def test_an_empty_is_a_group_or_a_mark(self):
        bare = self.scene.make("transform", "mark", self.kid)
        self.assertEqual(bare.children, [])
        self.land(empties=[{"name": "top", "display_type": "ARROWS"}, {"name": "kid", "display_type": "PLAIN_AXES"}])
        self.assertEqual(self.scene.nodes[self.top.children[-1]].type, "locator")
        self.assertEqual([self.scene.nodes[uid].name for uid in self.kid.children], ["mark"])

    def test_what_is_hidden_takes_nothing_that_shows_with_it(self):
        mesh = self.scene.make("mesh", "topShape", self.top)
        self.land(shown={"top": 0})
        self.assertNotIn("visibility", self.top.values)
        self.assertIs(mesh.values["visibility"], False)
        self.land(shown={"top": 0, "kid": 0})
        self.assertIs(self.top.values["visibility"], False)

    def test_what_a_hidden_node_holds_says_nothing_of_its_own(self):
        """Maya hides a node with all it holds: one hidden under a node switched off whole
        is hidden by it, and a visibility stated on it too would be one nobody set."""
        low = self.scene.make("transform", "low", self.kid)
        nodes = {"top": [self.top], "kid": [self.kid], "low": [low]}
        MaLanding(self.scene, nodes).land(shown={"top": 0, "kid": 0, "low": 0})
        self.assertIs(self.top.values["visibility"], False)
        for held in (self.kid, low):
            self.assertNotIn("visibility", held.values)

    def test_a_constraint_hung_under_a_hidden_joint_keeps_nothing_shown(self):
        """Added: 2026-12-20: Maya hangs a constraint under what it drives, and it draws
        nothing: a hidden joint holding one was left shown (the trip check, a spline rig)."""
        joint = self.scene.make("joint", "hip", self.top)
        self.scene.make("parentConstraint", "hip_parentConstraint1", joint)
        MaLanding(self.scene, {"hip": [joint]}).land(shown={"hip": 0})
        self.assertIs(joint.values["visibility"], False)

    def test_a_hidden_rig_takes_its_joints_and_leaves_its_skin(self):
        joint = self.scene.make("joint", "hip", self.top)
        self.land(shown={"top": 0})
        self.assertIs(joint.values["visibility"], False)
        for shown in (self.top, self.kid):
            self.assertNotIn("visibility", shown.values)

    def test_a_show_and_hide_holds_between_its_keys(self):
        self.land(shown={"kid": [[1, 1], [10, 0], [20, 1]]})
        back = self.again(self.scene)
        values = MaEval(back)
        seen = []
        for frame in (1, 9, 10, 19, 20):
            values.go(frame)
            seen.append(values.number(back.find("kid")[0], "visibility"))
        self.assertEqual(seen, [1, 1, 0, 0, 1])

    def test_a_show_and_hide_its_own_keys_play_is_wired_once(self):
        """Bug: where a switch stands on a property a person keyed, both the property's keys
        and what shows were wired to it, and Maya refused the second as it opened the file.
        Fixed: 2026-12-22"""
        said = ptk.KeyCurve(keys=[ptk.CurveKey(1.0, 1.0, interpolation="step"), ptk.CurveKey(10.0, 0.0, interpolation="step")]).to_dict()
        self.land(keys={"kid": {"visibility": said}}, shown={"kid": [[1, 1], [10, 0]]})
        back = self.again(self.scene)
        into = [wire for wire in back.wires if wire.into in ("v", "visibility")]
        self.assertEqual(len(into), 1, into)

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

    def test_a_light_is_whole_in_the_file_and_left_to_no_receiver(self):
        lamp = self.scene.make("transform", "lamp", self.top)
        self.scene.put(self.top, "s", 2, 2, 2, kind="double3")
        statement = {
            "type": "RectLight", "color": [1.0, 1.0, 1.0], "intensity": 10.0, "exposure": 1.0, "normalize": True,
            "width": 1.0, "height": 0.5,
        }  # fmt: skip
        entry = {"path": ["top", "lamp"], "light": statement, "hidden": True}
        landing = MaLanding(self.scene, {"lamp": [lamp]})
        landing.land({"lights": [entry]})
        shape = self.scene.nodes[lamp.children[0]]
        self.assertEqual((shape.type, shape.values["visibility"]), ("areaLight", False))
        given = ptk.LightFactors.from_statement("maya", "areaLight", 10.0, normalize=True).intensity
        self.assertAlmostEqual(shape.values["intensity"], given, 3)
        self.assertEqual(shape.values["aiExposure"], 1.0)  # Arnold's own, added: a file needs no Arnold
        self.assertEqual([lamp.values[f"scale{axis}"] for axis in "XYZ"], [25.0, 12.5, 1.0])

    def test_a_light_whose_name_two_share_lands_on_its_own_node(self):
        # The sender has one name for each object; the file keeps a name two share under two parents.
        other = self.scene.make("transform", "other")
        lamp = self.scene.make("transform", "kid", other)
        entry = {"path": ["other_1", "kid_1"], "light": {"type": "SphereLight", "color": [1.0, 1.0, 1.0], "intensity": 1.0}}
        landing = MaLanding(self.scene, {"other_1": [other], "kid_1": [lamp], "kid": [self.kid]})
        landing.land({"lights": [entry]})
        self.assertEqual(self.scene.nodes[lamp.children[0]].type, "pointLight")
        self.assertEqual([self.scene.nodes[uid].type for uid in self.kid.children], ["locator"])

    def lit(self, statement):
        """*statement* landed on a node of its own: its shape, and what a reader of the file states."""
        lamp = self.scene.make("transform", "lamp")
        landing = MaLanding(self.scene, {"lamp": [lamp]})
        landing.land({"lights": [{"path": ["lamp"], "light": {"color": [1.0, 1.0, 1.0], "intensity": 1.0, **statement}}]})
        self.assertEqual(landing.notices, [])
        home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, home, True)
        path = os.path.join(home, "lit.ma")
        self.scene.write(path)
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        light = next(entry["light"] for entry in reversed(ptk.MaReading(path).lights()))
        return self.scene.nodes[lamp.children[0]], light, text

    def test_a_disk_says_what_it_is_on_mayas_own_plate(self):
        """Maya's area light is a plate alone: the outline rides it by the other
        application's name and word (``MaLights.OUTLINES``). Added: 2026-12-21"""
        shape, back, _read = self.lit({"type": "DiskLight", "radius": 0.5})
        self.assertEqual((shape.type, shape.values["shape"]), ("areaLight", "DISK"))
        self.assertEqual((back["type"], round(back["radius"], 6)), ("DiskLight", 0.5))
        self.assertNotIn("attrs", back)

    def test_a_light_of_a_color_temperature_keeps_its_level(self):
        """Maya's renderer dims a light its temperature lights by the brightest channel
        (``LightFactors.kelvin_factor``), which the writer had left out: each lap was darker. Its
        color is then unused, and stays the white one Maya makes. Added: 2026-12-29"""
        for space in (None, "ACEScg"):
            with self.subTest(space):
                self.setUp()
                self.scene.put(self.scene.find("defaultColorMgtGlobals")[0], "cme", space is not None)
                said = {"type": "SphereLight", "radius": 0.1, "intensity": 2.5, "color": ptk.LightFactors.kelvin_color(3000.0, space), "enableColorTemperature": True, "colorTemperature": 3000.0}
                shape, back, _read = self.lit(said)
                self.assertAlmostEqual(back["intensity"], 2.5, 5)
                self.assertEqual((shape.values["aiUseColorTemperature"], shape.values["aiColorTemperature"]), (True, 3000.0))
                self.assertNotIn("color", shape.values)
                for got, want in zip(back["color"], said["color"]):
                    self.assertAlmostEqual(got, want, 6)

    def test_an_ellipse_is_the_plate_it_fits_in(self):
        said = {"blender": {"shape": "ELLIPSE"}}
        shape, back, _read = self.lit({"type": "RectLight", "width": 1.0, "height": 0.5, "attrs": said})
        self.assertEqual(shape.type, "areaLight")
        self.assertEqual((back["type"], back["width"], back["height"], back["attrs"]), ("RectLight", 1.0, 0.5, said))

    def test_a_file_answers_all_a_light_is_read_by(self):
        """What an application's open scene answers too (each host's own test)."""
        self.assertIsInstance(MaTextScene(self.scene), ptk.MaLightScene)

    def test_a_light_is_named_where_its_statement_builds_another(self):
        """An Arnold light always; one of Maya's own only for a reader that builds it again."""
        built = ptk.MaLightTable.built_as
        self.assertEqual(built({"type": "SphereLight"}), "pointLight")
        self.assertEqual(built({"type": "SphereLight", "shaping:cone:angle": 20.0}), "spotLight")
        self.assertIsNone(built({"type": "CylinderLight"}))
        shape, _back, _text = self.lit({"type": "DiskLight", "radius": 0.5})
        lamp, scene = self.scene.nodes[shape.parents[0]], MaTextScene(self.scene)

        class Rebuilding(ptk.MaLights):
            NAMES_REBUILT = True

        self.assertNotIn("nodeType", str(ptk.MaLights(scene).read([lamp])))
        (_lamp, statement), = Rebuilding(scene).read([lamp])[0]
        self.assertEqual(statement["attrs"], {"maya": {"nodeType": "areaLight"}})

    def test_a_light_that_was_arnolds_is_arnolds_again(self):
        """The file names the plug-in it takes, as Maya writes it. One made another light
        since is that light. Added: 2026-12-21"""
        arnolds = {"attrs": {"maya": {"nodeType": "aiAreaLight"}}}
        shape, back, text = self.lit({"type": "DiskLight", "radius": 0.5, "exposure": 2.0, **arnolds})
        self.assertEqual((shape.type, shape.values["aiTranslator"], shape.values["aiExposure"]), ("aiAreaLight", "disk", 2.0))
        self.assertIn('requires maya "2025";\nrequires -nodeType "aiAreaLight" "mtoa"', text)
        self.assertEqual((back["type"], back["exposure"], back["attrs"]), ("DiskLight", 2.0, arnolds["attrs"]))
        self.assertEqual(self.lit({"type": "SphereLight", "radius": 0.1, **arnolds})[0].type, "pointLight")

    def test_a_sun_and_a_warm_colored_lamp_read_back_as_they_were(self):
        """A sun has no decay to tell; a temperature beside a color is in Maya's color and
        comes out of it. Added: 2026-12-21"""
        _shape, sun, _read = self.lit({"type": "DistantLight", "normalize": True, "angle": 0.5})
        self.assertNotIn("attrs", sun)
        warm = {"type": "SphereLight", "radius": 0.1, "color": [0.2, 0.5, 1.0], "enableColorTemperature": True, "colorTemperature": 3000.0}
        shape, back, _read = self.lit(warm)
        self.assertNotIn("aiUseColorTemperature", shape.values)
        self.assertEqual((back["enableColorTemperature"], back["colorTemperature"]), (True, 3000.0))
        for got, want in zip(back["color"], warm["color"]):
            self.assertAlmostEqual(got, want, 5)

    def test_an_attribute_plays_on_the_node_a_path_of_the_file_names(self):
        other = self.scene.make("transform", "other")
        twin = self.scene.make("transform", "kid", other)
        self.scene.give(twin, "grip", 0.0)
        self.scene.give(self.kid, "grip", 0.0)
        keys = [[1, 0.0], [20, 3.0]]
        landing = MaLanding(self.scene, {"kid": [self.kid], "kid_1": [twin]})
        landing.land({"shots": {"channels": {"other|kid": {"grip": {"keys": keys}}}}})
        self.assertIn("grip", twin.sources)
        self.assertNotIn("grip", self.kid.sources)

    def test_an_attribute_plays_where_a_node_has_it(self):
        self.scene.give(self.kid, "grip", 0.0)
        keys = [[1, 0.0, "linear"], [11, 10.0, "step"], [20, 3.0]]
        self.land(shots={"channels": {"kid": {"grip": {"keys": keys}, "other": {"value": 1.0, "keys": keys}}}})
        back = self.again(self.scene)
        values = MaEval(back)
        for name in ("grip", "other"):  # one the node had, and one it is given
            played = []
            for frame in (1, 6, 11, 19, 20):
                values.go(frame)
                played.append(round(values.number(back.find("kid")[0], name), 4))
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
            MaLanding(scene, {"top": [top], "kid": [kid]}).land(keys={"top": held, "kid": held})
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
        self.land(rig=self.rig())
        back = self.again(self.scene)
        self.assertEqual([node.type for node in back.nodes.values() if node.name == "rod_parentConstraint1"], ["parentConstraint"])
        self.assertEqual(back.find("rod_tx"), [])
        self.assertTrue(back.find("hand_tx"))

    def test_one_that_does_not_leaves_the_keys(self):
        self.land(rig=self.rig(scale=2.0))
        back = self.again(self.scene)
        self.assertFalse([node.name for node in back.nodes.values() if back.is_a(node, "constraint")])
        self.assertEqual(back.find("rod")[0].sources["translateX"], (back.find("rod_tx")[0].id, "output"))

    def test_what_a_record_took_in_is_told_by_what_was_made_of_it(self):
        """A record names what it took in (its ``provenance``), and a landing says what it
        made of each (``stands``), the node that takes the record's own name first: what a
        link to one of them is wired to (RIG_GRAPH_SCHEMA 15.32). A record that does not
        hold made nothing. Added: 2026-12-20"""
        took = ["COPY_LOCATION:rod.follow", "COPY_ROTATION:rod.turn"]
        for scale, made in ((1.0, ["rod_parentConstraint1"]), (2.0, None)):
            with self.subTest(scale=scale):
                self.setUp()
                section = self.rig(scale=scale)
                section["graph"]["records"][0]["provenance"] = took
                landing, _left = self.land(rig=section)
                found = {word: [node.name for node in landing.stands.get(word, ())][:1] or None for word in took}
                self.assertEqual(found, dict.fromkeys(took, made))

    def test_the_clock_a_scene_opens_with(self):
        self.land(scene={"frame_start": 5, "frame_end": 50, "anim_start": 1, "anim_end": 90, "frame_current": 7})
        script = self.again(self.scene).find("sceneConfigurationScriptNode")[0]
        self.assertEqual(script.values["before"], "playbackOptions -min 5 -max 50 -ast 1 -aet 90 ")

    def test_the_clock_the_file_states_is_left_to_no_receiver(self):
        """The file states the clock (``MaFile.clock`` reads it back), so no section restates it."""
        self.land(scene={"frame_start": 5, "frame_end": 50})


class TestMeshWriting(_Case):
    """``MaParts.mesh``: what it writes is what a reader of Maya's own files reads back."""

    #: Two squares that meet at a right angle, each cut in two.
    CORNERS = [0, 1, 2, 0, 2, 3, 0, 4, 5, 0, 5, 1]
    POINTS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1)]

    def _read(self, normals, soft=None, points=None):
        scene = MaText.new()
        shape = scene.make("mesh", "aShape", scene.make("transform", "a"))
        totals = [3] * 4
        ends, stated, sides = ptk.MaParts.edges(self.CORNERS, totals, normals)
        ptk.MaParts(scene).mesh(shape, points or self.POINTS, ends, stated if soft is None else [soft] * len(ends), sides, totals, normals=normals)
        again = self.again(scene)
        return ptk.MaMesh.of(MaEval(again), again.find("aShape")[0])

    def test_a_normal_is_stated_once_where_soft_edges_share_it(self):
        """Maya numbers a mesh's normals by what its soft edges join, not by its corners."""
        normals = [(0, 0, 1)] * 6 + [(0, 1, 0)] * 6
        mesh = self._read(normals)
        self.assertEqual(sum(not hard for _a, _b, hard in mesh.edges), 2)
        self.assertEqual(mesh.corner_normals().tolist(), [list(map(float, n)) for n in normals])

    def test_only_a_normal_maya_would_not_show_is_locked(self):
        """Every mesh of a scene came with each of its normals locked, set by hand or not:
        it shaded wrong as soon as a point of it moved. Fixed: 2026-12-21"""
        self.assertEqual(self._read([(0, 0, 1)] * 6 + [(0, 1, 0)] * 6).normals, [])
        corners, totals = self.CORNERS, [3] * 4
        ends, _soft, sides = ptk.MaParts.edges(corners, totals)
        fans = ptk.MaParts.fans([True] * len(ends), sides, totals)
        points = [*self.POINTS[:5], (3, 0, 1)]  # faces of several sizes and angles
        for method in range(4):
            shown = ptk.MaMesh.smoothed(points, corners, totals, fans, method)
            with self.subTest(method=method):
                mesh = self._read(shown, soft=True, points=points)
                self.assertEqual((mesh.method, mesh.normals), (method, []))
                self.assertLess(abs(mesh.corner_normals() - shown).max(), 1e-6)
        turned = shown.copy()
        turned[[i for i, point in enumerate(corners) if point == 4]] = (1.0, 0.0, 0.0)
        mesh = self._read(turned, soft=True, points=points)
        self.assertEqual({point for point, held in zip(corners, mesh.normals) if held}, {4})
        self.assertLess(abs(mesh.corner_normals() - turned).max(), 1e-6)

    def test_an_edge_whose_normals_differ_is_hard_whatever_is_said_of_it(self):
        normals = [(0, 0, 1)] * 6 + [(0, 1, 0)] * 6
        mesh = self._read(normals, soft=True)
        self.assertEqual(sum(hard for _a, _b, hard in mesh.edges), 1)
        self.assertEqual(mesh.corner_normals().tolist(), [list(map(float, n)) for n in normals])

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

    def test_only_a_joint_the_skin_binds_holds_its_lock(self):
        """Maya gives ``lockInfluenceWeights`` to each joint a skin binds, which the skin
        reads. The bind pose gave it to every joint it holds, so a joint that binds nothing
        (and a group among the joints) came back with an attribute it never had (25 on a
        tube rig, measured). Fixed: 2026-12-20"""
        scene = MaText.new()
        shape, bound, spare = scene.make("mesh", "aShape", scene.make("transform", "a")), scene.make("joint", "bound"), scene.make("joint", "spare")
        parts = MaParts(scene)
        pose = parts.pose({bound.id: self.STILL, spare.id: self.STILL}, lambda node: self.STILL)
        parts.skin(shape, (shape, "o"), "a_skin", [(bound, self.STILL)], [["0", "1"]], pose)
        again = self.again(scene)
        locked = {name: bool(again.long(again.find(name)[0], "lockInfluenceWeights")) for name in ("bound", "spare")}
        self.assertEqual(locked, {"bound": True, "spare": False})
        # A second skin on the same joint adds it no second time.
        parts.skin(shape, (shape, "o"), "b_skin", [(bound, self.STILL)], [["0", "1"]], pose)
        self.assertEqual(str(scene.find("bound")[0].text).count("lockInfluenceWeights"), 1)

    def test_a_locked_influence_is_locked_again(self):
        """A joint's lock keeps its weights as they are while others are painted. It came to
        another app as a property on the bone and stayed one on the way home. One lock is
        wired to each skin its joint is in: a skin that holds it another way says so itself.
        Fixed: 2026-12-24"""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        scene = MaText.new()
        shapes = [scene.make("mesh", f"{name}Shape", scene.make("transform", name)) for name in "ab"]
        joints = [scene.make("joint", name) for name in ("free", "held", "either")]
        parts = MaParts(scene)
        pose = parts.pose({joint.id: self.STILL for joint in joints}, lambda node: self.STILL)
        binds = [(joint, self.STILL) for joint in joints]
        for shape, locked in zip(shapes, ((1,), (1, 2))):
            parts.skin(shape, (shape, "o"), f"{shape.name}_skin", binds, [["0", "1"]], pose, locked=locked)
        again = self.again(scene)
        values = MaEval(again)
        skins = [MaSkin(values, again.find(f"{shape.name}_skin")[0]) for shape in shapes]
        self.assertEqual([skin.locked for skin in skins], [{1}, {1, 2}])
        self.assertEqual([bool(values.get(again.find(joint.name)[0], "lockInfluenceWeights")) for joint in joints], [False, True, False])
        nodes = MaNodes(values, [again.find(joint.name)[0] for joint in joints])
        self.assertNotIn("lockInfluenceWeights", {name for joint in joints for name in nodes.notes(nodes.of_node[again.find(joint.name)[0].id])})

    def test_a_skinned_curve_bends_in_its_own_frame(self):
        """A skin moves its input's own points, the curve's place riding as its geometry
        matrix, though Maya wires the curve's world to it: a turned curve's world was taken
        twice, its end landing turned once more. Fixed: 2026-12-18"""
        scene = MaText.new()
        joint, held = scene.make("joint", "j"), scene.make("transform", "way")
        scene.put(held, "r", 90.0, 0.0, 0.0, kind="double3")  # its local Y is the world's Z
        shape = scene.make("nurbsCurve", "wayShape", held)
        orig = scene.make("nurbsCurve", "wayShapeOrig", held, 'setAttr ".io" yes')
        scene.say(orig, 'setAttr ".cc" -type "nurbsCurve" \n\t\t1 1 0 no 3\n\t\t2 0 1\n\t\t2\n\t\t0 0 0\n\t\t0 10 0\n\t\t')
        turned = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        parts = MaParts(scene)
        pose = parts.pose({joint.id: self.STILL}, lambda node: self.STILL)
        skinned = parts.skin(orig, (orig, "ws"), "way_skin", [(joint, self.STILL)], [["0", "1"], ["0", "1"]], pose, turned)
        scene.wire(*skinned, shape, "cr")
        scene.put(joint, "t", 5.0, 0.0, 0.0, kind="double3")
        values = MaEval(scene)
        drawn = MaCurveShape.of(values, shape, "worldSpace")
        self.assertEqual([round(v, 6) + 0.0 for v in drawn.at(drawn.domain[1])], [5.0, 0.0, 10.0])

    def test_a_transform_binds_as_a_joint_does(self):
        """Maya binds a skin to any transform (a curve's hooks are Blender's Empties); one
        has no bind pose of its own, so the pose holds where it stood. It refused to be
        written. Fixed: 2026-12-18"""
        scene = MaText.new()
        shape, held = scene.make("mesh", "aShape", scene.make("transform", "a")), scene.make("transform", "handle")
        parts = MaParts(scene)
        pose = parts.pose({held.id: self.STILL}, lambda node: self.STILL)
        parts.skin(shape, (shape, "o"), "a_skin", [(held, self.STILL)], [["0", "1"]], pose)
        again = self.again(scene)
        stated = again.find("bindPose1")[0]
        self.assertEqual(MaEval(again).matrix(stated, "worldMatrix[0]"), [float(v) for row in self.STILL for v in row])

    def test_a_skeleton_no_skin_binds_rests_in_its_bind_pose(self):
        """A bone a constraint moves off its rest came home resting where it stood: a joint
        says no place it rests at but by a bind pose, which was read through a skin alone.
        Fixed: 2026-12-22"""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        scene = MaText.new()
        joint = scene.make("joint", "j")
        scene.put(joint, "t", 5.0, 0.0, 0.0, kind="double3")
        stands = lambda text: next(iter(MaNodes(MaEval(text), text.find("j")).nodes))  # noqa: E731
        nodes = MaNodes(MaEval(scene), [joint])
        self.assertEqual(nodes.bound(stands(scene))[:3, 3].tolist(), [5.0, 0.0, 0.0])
        MaParts(scene).pose({joint.id: self.STILL}, lambda node: self.STILL)
        again = self.again(scene)
        nodes = MaNodes(MaEval(again), again.find("j"))
        self.assertEqual(nodes.bound(stands(again))[:3, 3].tolist(), [0.0, 0.0, 0.0])

    def test_a_joint_says_how_its_bone_stands_from_it(self):
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        scene = MaText.new()
        plain, told = scene.make("joint", "plain"), scene.make("joint", "told")
        scene.give(told, MaNodes.BONE_AXES, (180.0, 0.0, 90.0))
        nodes = MaNodes(MaEval(scene), [plain, told])
        said = {nodes.nodes[uid].node.name: nodes.bone_axes(uid) for uid in nodes.nodes}
        self.assertIsNone(said["plain"])
        self.assertEqual(said["told"][:3, 1].tolist(), [1.0, 0.0, 0.0])  # its bone runs along the joint's X
        self.assertEqual([nodes.notes(uid) for uid in nodes.nodes], [{}, {}])  # no note a person gave it

    def test_a_skin_moves_its_points_before_the_file_is_read_again(self):
        """A rig built on the scene as it is written (a spline chain on a skinned curve)
        is measured before the file is saved: the skin's weights are stated as the file
        reads them. Its curve stood still until the file was read again. Fixed: 2026-12-18"""
        scene = MaText.new()
        joint = scene.make("joint", "j")
        held = scene.make("transform", "way")
        shape = scene.make("nurbsCurve", "wayShape", held)
        scene.say(shape, 'setAttr ".cc" -type "nurbsCurve" \n\t\t1 1 0 no 3\n\t\t2 0 1\n\t\t2\n\t\t0 0 0\n\t\t10 0 0\n\t\t')
        parts = MaParts(scene)
        pose = parts.pose({joint.id: self.STILL}, lambda node: self.STILL)
        parts.skin(shape, (shape, "l"), "way_skin", [(joint, self.STILL)], [["0", "1"], ["0", "1"]], pose)
        for name, read in (("in memory", scene), ("read again", self.again(scene))):
            with self.subTest(name):
                skin = MaSkin(MaEval(read), read.find("way_skin")[0])
                self.assertEqual(skin.weights, {0: {0: 1.0}, 1: {0: 1.0}})


class TestAKindOfJoint(unittest.TestCase):
    def test_a_node_whose_type_is_a_kind_of_joint_is_placed_as_a_joint(self):
        """Maya has joints of other types (a HumanIK control is a ``hikFKJoint``), and each
        turns from an orient as a joint does. One was read as a plain transform: its orient
        left out, what hangs under it stood off by its whole reach (148 cm on a stock
        HumanIK character). Fixed: 2026-12-19"""
        import numpy as np

        from pythontk.file_utils.ma_file.ma_nodes import MaNodes  # internal: the placed nodes of a file

        scene = MaText.new()
        for kind in ("joint", "hikFKJoint"):
            top = scene.make(kind, f"{kind}_top")
            scene.say(top, 'setAttr ".jo" -type "double3" 0 0 90')
            scene.say(scene.make(kind, f"{kind}_tip", top), 'setAttr ".t" -type "double3" 10 0 0')
        nodes = MaNodes(MaEval(scene), [scene.find(f"{kind}_top")[0] for kind in ("joint", "hikFKJoint")])
        placed = {nodes.nodes[uid].node.name: uid for uid in nodes.nodes}
        for name in ("hikFKJoint_top", "hikFKJoint_tip"):
            with self.subTest(name):
                self.assertTrue(nodes.nodes[placed[name]].is_joint)
        np.testing.assert_allclose(np.asarray(nodes.world(placed["joint_tip"]))[:3, 3], [0.0, 10.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(nodes.world(placed["hikFKJoint_tip"]), nodes.world(placed["joint_tip"]), atol=1e-9)
        np.testing.assert_allclose(nodes.axes(placed["hikFKJoint_top"])[0], nodes.axes(placed["joint_top"])[0], atol=1e-9)


class TestOwnBeneath(unittest.TestCase):
    """What a node holds that its file has no word for where it stands, read back."""

    def test_a_bone_s_length_is_read_where_the_file_says_it_and_is_no_note(self):
        """Bug/Fixed 2026-12-21: a joint holds no length, so a bone that ends its chain came
        back as long as its parent (a hand 1.02 m that left at 0.40 m). The writer marks
        the joint where a reader would draw it otherwise (``MaNodes.BONE_LENGTH``)."""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes  # internal: the placed nodes of a file

        scene = MaText.new()
        arm = scene.make("joint", "arm")
        hand = scene.make("joint", "hand", arm)
        scene.say(hand, 'setAttr ".t" -type "double3" 100 0 0', f'addAttr -ci true -sn "{MaNodes.BONE_LENGTH}" -ln "{MaNodes.BONE_LENGTH}" -at "doubleLinear"')
        scene.put(hand, MaNodes.BONE_LENGTH, 40.0)
        nodes = MaNodes(MaEval(scene), [arm])
        placed = {nodes.nodes[uid].node.name: uid for uid in nodes.nodes}
        self.assertAlmostEqual(nodes.length(placed["hand"]), 40.0)
        self.assertIsNone(nodes.length(placed["arm"]))
        self.assertNotIn(MaNodes.BONE_LENGTH, nodes.notes(placed["hand"]))

    def test_a_bone_that_only_stands_at_its_parents_tail_is_joined_to_it_by_nothing(self):
        """Bug/Fixed 2026-12-23: where the two meet a reader joined them, and a hand could move
        the bone no more. The writer marks the joint (``MaNodes.BONE_JOINED``)."""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes  # internal: the placed nodes of a file

        scene = MaText.new()
        arm = scene.make("joint", "arm")
        scene.give(scene.make("joint", "free", arm), MaNodes.BONE_JOINED, False)
        scene.make("joint", "hand", arm)
        nodes = MaNodes(MaEval(scene), [arm])
        placed = {nodes.nodes[uid].node.name: uid for uid in nodes.nodes}
        self.assertEqual([nodes.joins(placed[name]) for name in ("arm", "free", "hand")], [True, False, True])
        self.assertNotIn(MaNodes.BONE_JOINED, nodes.notes(placed["free"]))

    def test_a_control_at_its_parents_tail_is_joined_only_where_the_file_says_so(self):
        """Bug/Fixed 2026-12-30: a joint a curve draws, or a transform among bones, that rests at the
        end of the bone it hangs from was joined to it, and a hand could not move it."""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes  # internal: the placed nodes of a file

        scene = MaText.new()
        arm = scene.make("joint", "arm")
        for name, kind, shape, said in (("drawn", "joint", "nurbsCurve", None), ("grip", "transform", "nurbsCurve", None), ("home", "transform", None, None), ("seen", "joint", "locator", None), ("glued", "joint", "nurbsCurve", True)):
            node = scene.make(kind, name, arm)
            if shape:
                scene.make(shape, f"{name}Shape", node)
            if said is not None:
                scene.give(node, MaNodes.BONE_JOINED, said)
        nodes = MaNodes(MaEval(scene), [arm])
        joined = {held.node.name: nodes.joins(uid) for uid, held in nodes.nodes.items()}
        self.assertEqual(joined, {"arm": True, "drawn": False, "grip": False, "home": False, "seen": False, "glued": True})

    def test_a_new_scene_says_what_a_bare_face_wears(self):
        """Bug: 2026-12-23: Maya opens a file that does not say so with ``lambert1``, its default
        of before 2024, on every face no material was given."""
        path = os.path.join(tempfile.mkdtemp(), "new.ma")
        self.addCleanup(shutil.rmtree, os.path.dirname(path), True)
        MaText.new().write(path)
        scene = MaText.load(path)
        self.assertEqual(scene.find("defaultRenderGlobals")[0].values["defaultSurfaceShader"], "standardSurface1")
        (group,) = scene.find("initialShadingGroup")
        self.assertEqual(scene.nodes[group.sources["surfaceShader"][0]].name, "standardSurface1")

    def test_a_name_maya_folds_is_read_as_given_while_the_node_keeps_its_fold(self):
        """Bug/Fixed 2026-12-21: a name Maya cannot hold (``1st cube``, ``a b``, ``Cube.001``)
        came back folded (``_1st_cube``, ``a_b_1``, ``Cube``). The writer gives the node the
        name as its author gave it (``MaNodes.GIVEN_NAME``), read while the node's name is
        still the fold of it (numbered or not); a rename made in Maya since wins. No note."""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes  # internal: the placed nodes of a file

        scene = MaText.new()
        made = {}
        for leaf, given in (("_1st_cube", "1st cube"), ("a_b_1", "a b"), ("Cube", "Cube.001"), ("door", "a-b"), ("plain", None)):
            made[leaf] = node = scene.make("transform", leaf)
            if given is not None:
                scene.give(node, MaNodes.GIVEN_NAME, given)
        nodes = MaNodes(MaEval(scene), list(made.values()))
        names = {nodes.nodes[uid].node.name: nodes.nodes[uid].name for uid in nodes.nodes}
        self.assertEqual(names, {"_1st_cube": "1st cube", "a_b_1": "a b", "Cube": "Cube.001", "door": "door", "plain": "plain"})
        for uid in nodes.nodes:
            self.assertNotIn(MaNodes.GIVEN_NAME, nodes.notes(uid))

    def test_a_switch_that_hides_is_carried_by_name(self):
        """Bug/Fixed 2026-12-21: Maya's drawing override, level of detail and shape switch
        each came back as the node's own visibility, and another app's switches (a hide in
        its viewport, its renders) as Maya's. Each is carried by name where it hides
        (``MaNodes.hides``): what the node holds, and what it draws. No note."""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes  # internal: the placed nodes of a file

        scene = MaText.new()
        made = {name: scene.make("transform", name) for name in ("by_override", "by_lod", "by_shape", "by_eye", "shown", "off")}
        made["off_too"] = scene.make("transform", "off_too", made["off"], 'setAttr ".v" no')
        made["held"] = scene.make("transform", "held", made["off"])
        scene.say(made["off"], 'setAttr ".v" no')
        scene.say(made["by_override"], 'setAttr ".ove" yes', 'setAttr ".ovv" no')
        scene.say(made["by_lod"], 'setAttr ".lodv" no')
        scene.make("mesh", "by_shapeShape", made["by_shape"], 'setAttr ".v" no')
        scene.give(made["by_eye"], "hideInViewport", True)
        scene.say(made["by_eye"], 'setAttr ".v" no')
        nodes = MaNodes(MaEval(scene), list(made.values()))
        hides = {nodes.nodes[uid].node.name: nodes.hides(uid) for uid in nodes.nodes}
        self.assertEqual(
            hides,
            {
                "by_override": ({"overrideEnabled": True, "overrideVisibility": False}, {}),
                "by_lod": ({"lodVisibility": False}, {}),
                "by_shape": ({}, {"visibility": False}),
                "by_eye": ({"hideInViewport": True}, {}),
                "shown": ({}, {}),
                "off": ({}, {}),
                "off_too": ({"visibility": False}, {}),  # by itself too, which what hides both says once
                "held": ({}, {}),
            },
        )
        self.assertNotIn("hideInViewport", nodes.notes(next(uid for uid in nodes.nodes if nodes.nodes[uid].node.name == "by_eye")))

    def test_what_a_person_shows_in_maya_is_shown(self):
        """Bugs, fixed 2026-12-30: a node keyed in the view alone was hidden for good once its keys were taken off in
        Maya, and one hidden in the view, or in renders, alone stayed so when a person showed it there. What another
        app's switch says holds while Maya hides the node by it, and what stands still beside one that plays
        (``MaNodes.STILL``) while it does."""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes  # internal: the placed nodes of a file

        scene = MaText.new()
        made, shapes = {}, {}
        for name in ("by_eye", "by_monitor", "by_render", "played", "played_by_eye", "layered"):
            made[name] = scene.make("transform", name)
            shapes[name] = scene.make("mesh", f"{name}Shape", made[name])
        for name in ("by_eye", "by_monitor"):
            scene.put(made[name], "v", False)
        for name, mark in (("by_eye", "hideInViewport"), ("by_monitor", "disableInViewports"), ("by_render", "disableInRenders"), ("played_by_eye", "hideInViewport"), ("layered", "disableInViewports")):
            scene.give(made[name], mark, True)
        for plug in MaNodes.UNRENDERED:
            scene.put(shapes["by_render"], plug, 0)
            scene.put(shapes["played"], plug, 0)
        scene.give(made["played"], MaNodes.STILL[1], True)
        keys = scene.make("animCurveTU", "keys")
        for name in ("played", "played_by_eye"):
            scene.wire(keys, "o", made[name], "v")
        layer = scene.make("displayLayer", "layer", None, 'setAttr ".v" no')
        scene.wire(layer, "di", made["layered"], "do")

        def read():
            nodes = MaNodes(MaEval(scene), list(made.values()))
            at = {nodes.nodes[uid].node.name: uid for uid in nodes.nodes}
            return {name: nodes.hides(uid)[0] for name, uid in at.items()}, {name: nodes.still(uid) for name, uid in at.items()}, set(nodes.notes(at["played"], drawn=True))

        hides, still, notes = read()
        self.assertEqual(hides, {"by_eye": {"hideInViewport": True}, "by_monitor": {"disableInViewports": True}, "by_render": {"disableInRenders": True}, "played": {}, "played_by_eye": {"hideInViewport": True}, "layered": {"disableInViewports": True}})
        self.assertEqual(still.pop("played"), (None, True))
        self.assertEqual(set(still.values()), {(None, None)})
        self.assertFalse(notes, "what says it is never rendered is no note")
        scene.unwire([(made["played"], "visibility"), (made["played_by_eye"], "visibility")])
        for name in ("by_eye", "by_monitor"):
            scene.put(made[name], "v", True)
        for plug in MaNodes.UNRENDERED:
            scene.put(shapes["by_render"], plug, 1)
        scene.put(layer, "v", True)
        hides, still, notes = read()
        self.assertEqual((set(map(str, hides.values())), set(still.values())), ({"{}"}, {(None, None)}))
        self.assertEqual(notes, set(MaNodes.UNRENDERED), "Maya still does not render it")

    def test_a_display_layer_is_read_whole_and_hides_its_members_itself(self):
        """Bug/Fixed 2026-12-21: a display layer was lost, its members each hidden as by a
        switch of their own. It is read with its members and what the file sets of it
        (``MaNodes.layers``); what it hides is its own, not its members'
        (``MaNodes.undrawn``). A set carries another app's switches (``MaNodes.set_switches``)."""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes  # internal: the placed nodes of a file

        scene = MaText.load(os.path.join(os.path.dirname(__file__), "fixtures", "ma_layer.ma"))
        roots = [n for n in scene.nodes.values() if n.type == "transform" and not n.parents and not n.default]
        nodes = MaNodes(MaEval(scene), roots)
        placed = {nodes.nodes[uid].node.name: uid for uid in nodes.nodes}
        layers = {name: (sorted(nodes.nodes[uid].node.name for uid in uids), said) for name, (uids, said) in nodes.layers().items()}
        self.assertEqual(layers, {"odd_layer": (["a", "b"], {"displayType": 2, "visibility": False, "color": 13, "displayOrder": 1})})
        self.assertFalse(nodes.undrawn(placed["a"]))
        self.assertEqual(nodes.hides(placed["a"]), ({}, {}))
        self.assertEqual(nodes.set_switches("my_set"), {"disableInViewports": True})

    def test_a_word_maya_keeps_for_itself_is_numbered_as_maya_numbers_it(self):
        """Bug/Fixed 2026-12-21: a collection named ``off`` was written as a set Maya renamed
        ``off1`` on opening: Maya holds no node named for a word of its own (measured in Maya
        2025, ``MaText.MAYA_WORDS``). It is written so, and its name given."""
        self.assertEqual([MaText.spelled(name) for name in ("off", "Off", "in", "a b")], ["off1", "Off", "in1", "a_b"])
        # Bug, fixed 2026-12-25: one named as a namespace of Maya's own lost its shape as it opened.
        self.assertEqual([MaText.spelled(name) for name in ("shared", "UI", "ui", "shared:a", "a:shared")], ["shared1", "UI1", "ui", "shared:a", "a:shared"])
        # Bug, fixed 2026-12-30: a namespace of such a word was numbered too, though Maya keeps it (measured in 2025).
        self.assertEqual([MaText.spelled(name) for name in ("in:arm", "a:on:x", "in:off")], ["in:arm", "a:on:x", "in:off1"])
        self.assertTrue(MaText.folds_to("off", "off1"))

    def test_a_constrained_node_holds_its_constraint_s_rest(self):
        """Bug/Fixed 2026-12-21: Maya keeps no value of a channel a constraint drives, so a
        node's own (where it stands with the weights off) was read as where the constraint
        put it. It is the constraint's rest, where its rest is on (``MaNodes.rest``)."""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes  # internal: the placed nodes of a file

        scene = MaText.new()
        lead, kid = scene.make("transform", "lead"), scene.make("transform", "kid")
        scene.say(lead, 'setAttr ".t" -type "double3" 4 0 0')
        made = scene.make("parentConstraint", "kid_parentConstraint1", kid)
        scene.say(made, 'setAttr ".erp" yes', 'setAttr ".rst" -type "double3" 0 2 0', 'setAttr ".rsrr" -type "double3" 0 0 30')
        for axis in "xyz":
            scene.wire(made, f"ct{axis}", kid, f"t{axis}")
            scene.wire(made, f"cr{axis}", kid, f"r{axis}")
        nodes = MaNodes(MaEval(scene), [lead, kid])
        placed = {nodes.nodes[uid].node.name: uid for uid in nodes.nodes}
        rest = nodes.rest(placed["kid"])
        self.assertEqual(sorted(rest), ["rotate", "translate"])
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(rest["translate"], (0, 2, 0))))
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(rest["rotate"], (0, 0, 30))))
        self.assertEqual(nodes.rest(placed["lead"]), {})
        # 2026-12-23: a scale constraint's rest was no setting's, so its node let go at the
        # size the constraint gave it.
        sized = scene.make("scaleConstraint", "kid_scaleConstraint1", kid)
        scene.say(sized, 'setAttr ".erp" yes', 'setAttr ".restScale" -type "double3" 2 3 4')
        for axis in "xyz":
            scene.wire(sized, f"cs{axis}", kid, f"s{axis}")
        rests = MaNodes(MaEval(scene), [lead, kid])
        self.assertEqual([float(v) for v in rests.rest(placed["kid"])["scale"]], [2, 3, 4])
        self.assertEqual(len(MaNodes.RESTED), len(MaNodes.RESTS))  # each said by Maya's own name
        # Bug, fixed 2026-12-23: an axis a constraint skips took its rest too, where the node
        # stood when it was made: a wheel's hub, held in height alone, 0.4 cm off.
        hub = scene.make("transform", "hub")
        scene.say(hub, 'setAttr ".t" -type "double3" 5 6 7')
        lifted = scene.make("pointConstraint", "hub_pointConstraint1", hub)
        scene.say(lifted, 'setAttr ".erp" yes', 'setAttr ".rst" -type "double3" 1 2 3')
        scene.wire(lifted, "cty", hub, "ty")
        hubs = MaNodes(MaEval(scene), [hub])
        self.assertEqual([[float(v) for v in hubs.rest(uid)["translate"]] for uid in hubs.nodes], [[5, 2, 7]])
        for held in (made, sized):
            scene.put(held, "erp", False)
        self.assertEqual(MaNodes(MaEval(scene), [lead, kid]).rest(placed["kid"]), {})


class TestMatrixParts(unittest.TestCase):
    def test_a_matrix_parts_into_what_makes_it_again_mirrored_and_sheared_too(self):
        """Added: 2026-12-17. A mirrored matrix's shear came out with its sign turned."""
        matrix = ptk.MaMatrix
        for sizes in ((2.0, 0.5, 1.5), (-2.0, 0.5, 1.5), (2.0, -0.5, -1.5)):
            with self.subTest(sizes):
                made = matrix.mul(matrix.mul(matrix.scaling(sizes), matrix.shearing((0.3, -0.2, 0.4))), matrix.rotation((0.4, -0.7, 1.1)))
                size, shear, turn, _move = matrix.parts(made)
                again = matrix.mul(matrix.mul(matrix.scaling(size), matrix.shearing(shear)), turn)
                self.assertLess(ptk.RigVerify.worst(abs(a - b) for a, b in zip(made, again)), 1e-9)

    @staticmethod
    def _rows(frame):
        """A 3 x 3 (rows) as a 4 x 4 of 16 numbers."""
        return [*frame[0], 0.0, *frame[1], 0.0, *frame[2], 0.0, 0.0, 0.0, 0.0, 1.0]

    def test_many_matrices_part_as_one_does(self):
        """Added: 2026-12-19. A play's places were parted by a copy of :meth:`MaMatrix.parts`
        kept in a host library, held to it only by a test that needed that host."""
        import numpy as np

        matrix = ptk.MaMatrix
        frames = np.random.default_rng(7).normal(size=(8, 3, 3))
        frames[1] = np.diag((-2.0, 0.5, 1.5)) @ frames[1]  # mirrored
        size, shear, turn = matrix.parts_each(frames)
        for at, frame in enumerate(frames):
            with self.subTest(at):
                sizes, shears, turns, _move = matrix.parts(self._rows(frame))
                np.testing.assert_allclose(size[at], sizes, atol=1e-9)
                np.testing.assert_allclose(shear[at], shears, atol=1e-9)
                np.testing.assert_allclose(turn[at], np.reshape(turns, (4, 4))[:3, :3], atol=1e-9)

    def test_an_axis_of_no_size_makes_no_mirror(self):
        """Bug, fixed 2026-12-29: a node sized to nothing along one axis came home, half the time, with its
        other sizes below 0 and another turn: the one nearest what was left of it was a mirror."""
        import numpy as np

        matrix, dice = ptk.MaMatrix, np.random.default_rng(3)
        for size in ((0, 1, 1), (2, 0, 1), (1, 3, 0), (0, 0, 1), (0, 2, 0), (1, 0, 0), (0, 0, 0)):
            with self.subTest(size):
                turns = np.array([np.reshape(matrix.rotation(angles), (4, 4))[:3, :3] for angles in dice.uniform(-3, 3, (40, 3)).tolist()])
                sizes, shears, turned = matrix.parts_each(np.array(size, "f8")[None, :, None] * turns)
                known = np.flatnonzero(size)
                np.testing.assert_allclose(sizes, np.tile(size, (40, 1)), atol=1e-9)
                np.testing.assert_allclose(shears, 0.0, atol=1e-9)
                np.testing.assert_allclose(np.linalg.det(turned), 1.0, atol=1e-9)
                np.testing.assert_allclose(turned[:, known], turns[:, known], atol=1e-9)
                if len(known) == 2:  # the third goes across them
                    np.testing.assert_allclose(turned, turns, atol=1e-9)
                if len(known) == 1:  # by the least turn
                    angles = np.arccos(np.clip((np.trace(turned, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))
                    np.testing.assert_allclose(np.cos(angles), turns[:, known[0], known[0]], atol=1e-9)
                skewed = np.array([np.reshape(matrix.shearing(by), (4, 4))[:3, :3] for by in dice.uniform(-1, 1, (40, 3)).tolist()])
                frames = np.array(size, "f8")[None, :, None] * (skewed @ turns)
                sizes, shears, turned = matrix.parts_each(frames)
                put = [np.reshape(matrix.product(matrix.scaling(a), matrix.shearing(b), np.pad(c, ((0, 1), (0, 1))).ravel().tolist()), (4, 4))[:3, :3] for a, b, c in zip(sizes.tolist(), shears.tolist(), turned)]
                np.testing.assert_allclose(put, frames, atol=1e-9)

    def test_many_turns_read_in_each_order_as_one_does(self):
        """Added: 2026-12-19. Each reading makes its turn again, and is the one
        :meth:`MaMatrix.euler` reads, spelled nearest it."""
        import numpy as np

        matrix = ptk.MaMatrix
        _size, _shear, turns = matrix.parts_each(np.random.default_rng(11).normal(size=(6, 3, 3)))
        for order, letters in enumerate(matrix.ORDERS):
            angles = matrix.euler_each(turns, order)
            for at, turn in enumerate(turns):
                with self.subTest(letters, at=at):
                    made = np.reshape(matrix.rotation(angles[at].tolist(), order), (4, 4))[:3, :3]
                    np.testing.assert_allclose(made, turn, atol=1e-9)
                    one = matrix.nearest(matrix.euler(self._rows(turn), order), angles[at].tolist(), order)
                    np.testing.assert_allclose(one, angles[at], atol=1e-9)

    def test_a_play_of_turns_reads_on_from_the_last_and_as_it_is_held(self):
        """Added: 2026-12-19. A turn past half a circle reads on, not back by a whole one,
        and the first is spelled as its channels hold it."""
        import numpy as np

        matrix = ptk.MaMatrix
        spun = np.linspace(0.0, 3.0 * math.pi, 13)
        turns = np.array([np.reshape(matrix.rotation([angle, 0.0, 0.0]), (4, 4))[:3, :3] for angle in spun])
        np.testing.assert_allclose(matrix.euler_each(turns)[:, 0], spun, atol=1e-9)
        held = [0.3 + 2.0 * math.pi, -0.2, 0.5]
        turn = np.reshape(matrix.rotation(held), (4, 4))[None, :3, :3]
        np.testing.assert_allclose(matrix.euler_each(turn, 0, held)[0], held, atol=1e-12)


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

    def test_a_map_that_names_no_set_reads_the_one_its_mesh_is_drawn_by(self):
        """Bug, fixed 2026-12-25: it was left to a mesh's first, whichever set the app that stated it draws by."""
        scene = MaText.new()
        parts, shading = ptk.MaParts(scene), MaShading(scene)
        group = shading.material("wood", {"name": "wood", "family": "pbr", "maps": [{"channel": "baseColor", "file": f"{self.folder}/wood.png"}]})
        for name, shown in (("a", "lightmap"), ("b", "map1"), ("c", "")):
            shape = scene.make("mesh", f"{name}Shape", scene.make("transform", name))
            parts.sets(shape, ["map1", "lightmap"], [])
            shading.read_sets(group, shape, shown)
        (chooser,) = scene.find("uvChooser1")
        told = [(plug, scene.nodes[uid].name, name) for plug, (uid, name) in chooser.sources.items()]
        self.assertEqual([(name, attr) for _plug, name, attr in told], [("aShape", "uvSet[1].uvSetName")])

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

    def _way(self, node_type, taken, given, held, image=()):
        """The entry of a material whose color map goes through a *node_type* set to *held*."""
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials

        file = f"{self.folder}/wood_BaseColor.png".replace("\\", "/")
        open(file, "wb").close()
        scene = MaText.new()
        MaShading(scene).material("wood", {"name": "wood", "family": "pbr", "maps": [{"channel": "baseColor", "file": file}]})
        (shader,), source = scene.find("wood"), next(node for node in scene.nodes.values() if node.type == "file")
        for attr, value in image:
            scene.put(source, attr, *value, **({"kind": "float3"} if len(value) == 3 else {}))
        if node_type:
            node = scene.make(node_type, "way")
            node.values.update(held)
            plug = next(plug for plug, (uid, _out) in shader.sources.items() if uid == source.id)
            scene.disconnect((shader.id, plug))
            scene.connect((source.id, "outColor"), (node.id, taken))
            scene.connect((node.id, given), (shader.id, plug))
        return MaMaterials(MaTextScene(scene)).entry(shader)

    def test_an_images_exposure_is_part_of_its_gain(self):
        """Maya multiplies an image by its gain and by 2 to its exposure (measured, 2025, in its
        own shading and in what Arnold is handed); it was read as it is. Added: 2026-12-25"""
        (stated,) = self._way("", "", "", {}, [("exposure", [-2.0]), ("colorGain", [1.0, 0.5, 0.25]), ("colorOffset", [0.1, 0.1, 0.1])])["maps"]
        for word, expected in (("scale", [0.25, 0.125, 0.0625]), ("bias", [0.1, 0.1, 0.1])):
            for got, want in zip(stated["tint"][word], expected):
                self.assertAlmostEqual(got, want, places=6)

    def test_a_node_that_alters_an_image_on_its_way_is_said(self):
        """An image went on as if nothing stood between it and its shader. Added: 2026-12-25"""
        ramp = {"value[0].value_Position": 0.0, "value[0].value_FloatValue": 0.0, "value[0].value_Interp": 1}
        ramp.update({"value[1].value_Position": 1.0, "value[1].value_FloatValue": 1.0, "value[1].value_Interp": 1})
        cases = (
            ("gammaCorrect", "value", "outValue", {"gamma": (1.0, 1.0, 1.0)}, False),
            ("gammaCorrect", "value", "outValue", {"gamma": (2.2, 2.2, 2.2)}, True),
            ("colorCorrect", "inColor", "outColor", {}, False),
            ("colorCorrect", "inColor", "outColor", {"hueShift": 90.0}, True),
            ("remapHsv", "color", "outColor", ramp, False),
            ("remapHsv", "color", "outColor", {**ramp, "value[1].value_FloatValue": 0.5}, True),
            ("remapHsv", "color", "outColor", {**ramp, "outputMin": 0.2}, True),
            ("clamp", "input", "output", {"min": (0.0, 0.0, 0.0), "max": (1.0, 1.0, 1.0)}, False),
            ("clamp", "input", "output", {}, True),
            ("projection", "image", "outColor", {}, True),
            ("blendColors", "color1", "output", {"blender": 1.0}, False),
            ("blendColors", "color2", "output", {"blender": 0.0}, False),
            ("blendColors", "color1", "output", {}, True),
        )
        for node_type, taken, given, held, said in cases:
            with self.subTest(node_type=node_type, held=held):
                entry = self._way(node_type, taken, given, held)
                self.assertEqual([stated["channel"] for stated in entry["maps"]], ["baseColor"])
                self.assertEqual(entry.get("unread"), [f"way: what this {node_type} does to its image is left out"] if said else None)

    def test_how_a_normal_map_leans_is_said(self):
        """Its strength and a flipped green crossed without a word. Added: 2026-12-25"""
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials

        file = f"{self.folder}/wood_Normal.png".replace("\\", "/")
        open(file, "wb").close()
        for node_type, taken, given, held, said in (
            ("aiNormalMap", "input", "outValue", {}, None),
            ("aiNormalMap", "input", "outValue", {"strength": 0.4, "invertY": True}, ["way.strength is left out", "way.invertY is left out"]),
            ("bump2d", "", "", {}, None),
            ("bump2d", "", "", {"aiFlipG": True}, ["{}.aiFlipG is left out"]),
        ):
            with self.subTest(node_type=node_type, held=held):
                scene = MaText.new()
                MaShading(scene).material("wood", {"name": "wood", "family": "pbr", "maps": [{"channel": "normal", "file": file}]})
                (shader,), node = scene.find("wood"), next(node for node in scene.nodes.values() if node.type == "bump2d")
                if node_type != "bump2d":
                    plug = next(plug for plug, (uid, _out) in shader.sources.items() if uid == node.id)
                    image = next(uid for uid, _out in node.sources.values())
                    scene.disconnect((shader.id, plug))
                    node = scene.make(node_type, "way")
                    scene.connect((image, "outColor"), (node.id, taken))
                    scene.connect((node.id, given), (shader.id, plug))
                node.values.update(held)
                entry = MaMaterials(MaTextScene(scene)).entry(shader)
                self.assertEqual([stated["channel"] for stated in entry["maps"]], ["normal"])
                self.assertEqual(entry.get("unread"), said and [line.format(node.name) for line in said])

    def test_what_stands_past_the_edges_of_a_clipped_map_is_black_and_clear(self):
        """Maya draws the ``file`` node's *Default Color* there, a gray by default, with its
        luminance for an alpha (measured, Maya 2025); another color is said."""
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene
        from pythontk.file_utils.ma_file.ma_shading import MaShading
        from pythontk.file_utils.ma_file.ma_text import MaText

        file = f"{self.folder}/leaf_BaseColor.png".replace("\\", "/")
        open(file, "wb").close()
        scene = MaText.new()
        MaShading(scene).material("leaf", {"name": "leaf", "family": "pbr", "maps": [{"channel": "baseColor", "file": file}]}, seen={"baseColor": {"beyond": "clip"}})
        image = next(node for node in scene.nodes.values() if node.type == "file")
        materials, shader = MaMaterials(MaTextScene(scene)), scene.find("leaf")[0]
        self.assertEqual(tuple(materials.scene.get(image, "defaultColor")), (0.0, 0.0, 0.0))
        self.assertEqual(materials.seen(shader), {"baseColor": {"beyond": "clip"}})
        self.assertNotIn("unread", materials.entry(shader))
        scene.put(image, "defaultColor", 0.5, 0.5, 0.5, kind="float3")
        self.assertEqual(MaMaterials(MaTextScene(scene)).entry(shader)["unread"], [f"{image.name}.defaultColor is left out"])

    def _seen(self, maps, seen, change=None, plays=(), then=None):
        """``(how many placements and file nodes, what is read of how each map is seen, the maps
        read, what the writer says)`` of a material of *maps*, each *seen* so as it *plays*, once
        *change* is made to its file; *then*, what else is asked of its text and its shader."""
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene
        from pythontk.file_utils.ma_file.ma_shading import MaShading
        from pythontk.file_utils.ma_file.ma_text import MaText

        for stated in maps:
            open(stated["file"], "wb").close()
        shading = MaShading(MaText.new())
        shading.material("belt", {"name": "belt", "family": "pbr", "maps": maps}, plays, seen)
        read = MaTextScene(MaText.load(shading.scene.write(os.path.join(self.folder, "belt.ma"))))
        if change:
            change(read.scene)
        materials, (shader,) = MaMaterials(read), read.scene.find("belt")
        count = tuple(sum(node.type == kind for node in read.scene.nodes.values()) for kind in ("place2dTexture", "file"))
        if then:
            then(read, shader)
        return count, materials.seen(shader), {m["channel"]: m for m in materials.reading(shader)["maps"]}, shading.notices

    def test_maps_that_lie_alike_and_are_seen_apart_are_a_node_each(self):
        """Bug, fixed 2026-12-24: what one map is shown by past its edges, or between its pixels,
        was set on the nodes it shared with another."""
        belt = [f"{self.folder}/belt_{name}.png".replace("\\", "/") for name in ("c", "r", "n")]
        lies = {"scale": [2.0, 1.0]}
        pair = [
            {"channel": "baseColor", "file": belt[0], "uv": lies},
            {"channel": "roughness", "file": belt[1], "uv": {**lies, "shares": "baseColor"}},
        ]
        packed = [{"channel": "roughness", "file": belt[2], "output": "g"}, {"channel": "metallic", "file": belt[2], "output": "b"}]
        clip, mirror, near = {"beyond": "clip"}, {"beyond": "mirror"}, {"filter": "nearest"}
        for maps, seen, nodes in (
            (pair, {}, (1, 2)),
            (pair, {"roughness": clip}, (2, 2)),
            (pair, {"baseColor": clip}, (2, 2)),
            (pair, {"baseColor": mirror, "roughness": clip}, (2, 2)),
            (pair, {"baseColor": clip, "roughness": clip}, (1, 2)),
            (pair, {"roughness": near}, (1, 2)),
            (packed, {}, (1, 1)),
            (packed, {"metallic": {**clip, **near}}, (2, 2)),
            (packed, {"roughness": near, "metallic": near}, (1, 1)),
        ):
            with self.subTest(maps=len(maps), seen=seen):
                count, told, read, _said = self._seen(maps, seen)
                self.assertEqual((count, told), (nodes, seen))
                self.assertEqual({channel: stated.get("uv") for channel, stated in read.items()}, {stated["channel"]: stated.get("uv") for stated in maps})

    def test_a_placement_that_takes_all_it_lays_by_from_another_is_that_one(self):
        belt = [f"{self.folder}/belt_{name}.png".replace("\\", "/") for name in ("c", "r")]
        lies = {"scale": [2.0, 1.0]}
        maps = [
            {"channel": "baseColor", "file": belt[0], "uv": lies},
            {"channel": "roughness", "file": belt[1], "uv": {**lies, "shares": "baseColor"}},
        ]

        def tiled(ma):
            ma.put(ma.find("place2dTexture1")[0], "repeatUV", 3.0, 5.0, kind="float2")

        for beyond, turn in (("mirror", "rotateUV"), ("clip", "rotateFrame")):
            with self.subTest(beyond=beyond):
                told = self._seen(maps, {"roughness": {"beyond": beyond}}, tiled)[2]
                self.assertEqual([told[of]["uv"] for of in ("baseColor", "roughness")], [{"scale": [3.0, 5.0]}, {"scale": [3.0, 5.0], "shares": "baseColor"}])
                told = self._seen(maps, {"roughness": {"beyond": beyond}}, lambda ma: ma.unwire([(ma.find("place2dTexture2")[0], turn)]))[2]
                self.assertEqual([told[of].get("uv") for of in ("baseColor", "roughness")], [lies, lies] if beyond == "mirror" else [lies, None])  # one that turns by itself is its own

    CUT = "cut off in Maya at the edges of its frame, not where the image ends"

    @staticmethod
    def _drawn(read, placer, u, v):
        """Where of its image Maya draws from at *u*, *v* by the ``place2dTexture`` *placer*, its
        *Wrap* off; ``None`` for nothing (measured, Maya 2025, over random numbers)."""
        coverage, translate, turn, repeat, offset, rotate = (read.get(placer, attr) for attr in ("coverage", "translateFrame", "rotateFrame", "repeatUV", "offset", "rotateUV"))

        def turned(u, v, degrees):
            sway = math.radians(degrees)
            return (u - 0.5) * math.cos(sway) - (v - 0.5) * math.sin(sway) + 0.5, (u - 0.5) * math.sin(sway) + (v - 0.5) * math.cos(sway) + 0.5

        inside = [(at - by) / size for at, by, size in zip(turned(u, v, turn), translate, coverage)]
        if not all(0.0 <= at <= 1.0 for at in inside):
            return None
        return turned(*(at * by + to for at, by, to in zip(inside, repeat, offset)), rotate)

    def _drawn_alike(self, read, shader, channel, uv):
        """Whether Maya draws the map of *channel* where an image that is clipped, and lies as *uv* says, is."""
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials

        materials = MaMaterials(read)
        image = next(node for node in materials.network(shader) if node.type == "file" and f"_{channel[0]}." in materials.file(node))
        for u, v in itertools.product([at / 7.0 for at in range(-9, 17)], repeat=2):
            there, here = uv.at(u, v), self._drawn(read, materials._placer(image), u, v)
            if min(abs(at - edge) for at in there for edge in (0.0, 1.0)) < 1e-3:
                continue
            self.assertEqual(here is not None, all(0.0 < at < 1.0 for at in there), (u, v, uv))
            if here is not None:
                self.assertLess(max(abs(a - b) for a, b in zip(here, there)), 1e-3, (u, v, uv))

    def test_a_clipped_map_is_one_picture_in_its_placements_frame(self):
        """Bug, fixed 2026-12-24: it was tiled by *Repeat UV* inside the UVs' square, which *Wrap*
        cuts. One no frame is the picture of is said, and comes home all the same."""
        leaf, clip = f"{self.folder}/leaf_b.png".replace("\\", "/"), {"baseColor": {"beyond": "clip"}}
        for uv, framed in (
            (None, True),
            ({"scale": [2.0, 1.0]}, True),
            ({"offset": [0.25, 0.0]}, True),
            ({"scale": [3.0, 3.0], "rotation": 30.0, "offset": [-1.0, -0.5]}, True),
            ({"scale": [2.0, 0.5], "rotation": 90.0, "offset": [0.5, -0.25]}, True),
            ({"scale": [-2.0, 2.0], "rotation": 200.0, "offset": [0.5, 0.75]}, True),
            ({"scale": [-2.0, -0.5], "rotation": 270.0, "offset": [0.5, 0.75]}, True),
            ({"scale": [2.0, 1.0], "rotation": 30.0}, False),
            ({"scale": [0.0, 1.0]}, False),
        ):
            with self.subTest(uv=uv):
                then = (lambda read, shader: self._drawn_alike(read, shader, "baseColor", ptk.UvPlacement.of(uv))) if framed else None
                count, told, read, notices = self._seen([{"channel": "baseColor", "file": leaf, **({"uv": uv} if uv else {})}], clip, then=then)
                self.assertEqual((count, told, read["baseColor"].get("uv")), ((1, 1), clip, uv))
                self.assertEqual(notices, [] if framed else [f"belt: baseColor: {self.CUT}"])

    def test_a_clipped_map_that_lies_with_another_is_one_picture_too(self):
        """The two are one placement in another app, which holds what is past an image's edges on
        the image: read as one of the numbers alone, live as either is set again."""
        maps, uv = [f"{self.folder}/leaf_{name}.png".replace("\\", "/") for name in "br"], {"scale": [2.0, 2.0], "rotation": 30.0, "offset": [-0.5, 0.0]}
        maps = [{"channel": "baseColor", "file": maps[0], "uv": uv}, {"channel": "roughness", "file": maps[1], "uv": {**uv, "shares": "baseColor"}}]
        for flips in (1.0, -1.0):
            lies = {**uv, "scale": [2.0 * flips, 2.0]}
            for stated in maps:
                stated["uv"] = {**stated["uv"], "scale": lies["scale"]}
            for clipped, other in (("baseColor", {}), ("roughness", {}), ("roughness", {"baseColor": {"beyond": "mirror"}}), ("baseColor", {"roughness": {"beyond": "mirror"}})):
                with self.subTest(clipped=clipped, other=other, flips=flips):
                    seen = {clipped: {"beyond": "clip"}, **other}
                    count, told, read, notices = self._seen(maps, seen, then=lambda read, shader: self._drawn_alike(read, shader, clipped, ptk.UvPlacement.of(lies)))
                    self.assertEqual((count, told, notices), ((2, 2), seen, []))
                    self.assertEqual([read[of]["uv"] for of in ("baseColor", "roughness")], [lies, {**lies, "shares": "baseColor"}])

                    def moved(ma):
                        (lays,) = [node for node in ma.nodes.values() if node.type == "place2dTexture" and "rotateUV" not in node.sources and "coverageU" not in node.sources]
                        ma.put(lays, "repeatUV", 3.0 * flips, 3.0, kind="float2")
                        ma.put(lays, "rotateUV", 100.0)

                    def then(read, shader):
                        told = {m["channel"]: m["uv"] for m in MaMaterials(read).reading(shader)["maps"]}
                        self.assertEqual((told["baseColor"]["rotation"], told["roughness"]["shares"]), (100.0, "baseColor"))
                        self._drawn_alike(read, shader, clipped, ptk.UvPlacement.of(told["baseColor"]))

                    from pythontk.file_utils.ma_file.ma_materials import MaMaterials

                    self._seen(maps, seen, moved, then=then)

    def test_a_clipped_map_that_moves_is_one_picture_all_along(self):
        """What slides is its frame's own number; what turns or grows is worked out live of the
        numbers another app holds, so its keys and what drives it are those numbers' own."""
        from pythontk.file_utils.ma_file.ma_shading import MaShading
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene
        from pythontk.file_utils.ma_file.ma_text import MaText

        leaf, clip = f"{self.folder}/leaf_b.png".replace("\\", "/"), {"baseColor": {"beyond": "clip"}}
        open(leaf, "wb").close()
        rest = {"scale": [2.0, 2.0], "rotation": 20.0, "offset": [-0.5, 0.0]}
        for ends, nodes, held in (
            ({"offset": [1.0, 0.0]}, 1, {"translateFrameU"}),
            ({"rotation": 380.0, "offset": [1.0, 0.0]}, 2, {"rotateUV"}),  # its offset, an input of what swings it
            ({"scale": [0.5, 0.5]}, 2, {"repeatU", "repeatV"}),
            ({"scale": [-2.0, 2.0]}, 1, None),  # through a scale of 0
        ):
            with self.subTest(ends=ends):
                poses = [{**rest, **{word: [a + (b - a) * at / 4 for a, b in zip(rest[word], end)] if isinstance(end, list) else rest[word] + (end - rest[word]) * at / 4 for word, end in ends.items()}} for at in range(5)]
                plays = [ptk.MaterialReading.playing({"maps": [{"channel": "baseColor", "file": leaf, "uv": uv}]}) for uv in poses]
                shading = MaShading(MaText.new())
                group = shading.material("belt", {"name": "belt", "family": "pbr", "maps": [{"channel": "baseColor", "file": leaf, "uv": rest}]}, plays, clip)
                self.assertEqual(shading.notices, [] if held else [f"belt: baseColor: {self.CUT}"])
                self.assertEqual(len([node for node in shading.scene.nodes.values() if node.type == "place2dTexture"]), nodes)
                if held is None:
                    continue
                ptk.MaParts(shading.scene).replay(range(5), [lambda said=said: shading.say(group, said) for said in plays])
                self.assertEqual({plug for node in shading.scene.nodes.values() if node.type == "place2dTexture" for plug, (uid, _out) in node.sources.items() if shading.scene.nodes[uid].type.startswith("animCurveT")}, held)
                for uv, said in zip(poses, plays):
                    shading.say(group, said)
                    text = MaText.load(shading.scene.write(os.path.join(self.folder, "belt.ma")))
                    for node in text.nodes.values():  # at the pose, with no key
                        text.unwire([(node, plug) for plug, (uid, _out) in node.sources.items() if text.nodes[uid].type.startswith("animCurveT")])
                    self._drawn_alike(MaTextScene(text), text.find("belt")[0], "baseColor", ptk.UvPlacement.of(uv))

    def test_a_placement_in_a_frame_of_its_own_lies_by_itself(self):
        """One that takes its *Repeat UV* and its moves from another, and has a frame that other
        has not, or the other way around, lays no image as it does."""
        belt = [f"{self.folder}/belt_{name}.png".replace("\\", "/") for name in ("c", "r")]
        lies = {"scale": [2.0, 1.0]}
        maps = [{"channel": "baseColor", "file": belt[0], "uv": lies}, {"channel": "roughness", "file": belt[1], "uv": {**lies, "shares": "baseColor"}}]
        halved = {"scale": [1.0, 0.5]}
        for of, uvs in (("place2dTexture2", [lies, halved]), ("place2dTexture1", [halved, lies])):
            with self.subTest(of=of):
                told = self._seen(maps, {"roughness": {"beyond": "mirror"}}, lambda ma: ma.put(ma.find(of)[0], "coverage", 2.0, 2.0, kind="float2"))[2]
                self.assertEqual([told[channel]["uv"] for channel in ("baseColor", "roughness")], uvs)

    def test_a_frame_a_person_set_is_where_the_image_lies(self):
        """*Coverage*, *Translate Frame* and *Rotate Frame*, whoever set them: clipped, or
        repeated, which a frame of the whole square or more is with no gap (measured, Maya 2025)."""
        leaf = f"{self.folder}/leaf_b.png".replace("\\", "/")
        gaps = "place2dTexture1.coverage leaves gaps between its images, which are closed"
        for clip, set_, uv, said in (
            (True, {"coverage": (0.5, 0.5), "translateFrame": (0.25, 0.25)}, {"scale": [2.0, 2.0], "offset": [-0.5, -0.5]}, []),
            (True, {"coverage": (0.5, 0.25), "rotateFrame": (90.0,)}, {"scale": [4.0, 2.0], "rotation": 90.0, "offset": [2.0, 0.0]}, []),
            (False, {"coverage": (2.0, 2.0)}, {"scale": [0.5, 0.5]}, []),
            (False, {"translateFrame": (0.25, 0.0)}, {"offset": [-0.25, 0.0]}, []),
            (False, {"coverage": (0.5, 1.0)}, {"scale": [2.0, 1.0]}, [gaps]),
            (True, {"coverage": (0.5, 0.25), "rotateFrame": (30.0,)}, None, ["place2dTexture1.coverage is left out", "place2dTexture1.rotateFrame is left out"]),
            (True, {"repeatUV": (4.0, 4.0)}, {"scale": [4.0, 4.0]}, [f"file1: {self.CUT}"]),
        ):
            with self.subTest(clip=clip, set_=set_):

                def change(ma):
                    for attr, values in set_.items():
                        ma.put(ma.find("place2dTexture1")[0], attr, *values, **({"kind": "float2"} if len(values) > 1 else {}))

                def then(read, shader):
                    from pythontk.file_utils.ma_file.ma_materials import MaMaterials

                    self.assertEqual(MaMaterials(read).entry(shader).get("unread") or [], said)

                seen = {"baseColor": {"beyond": "clip"}} if clip else {}
                _count, told, read, _notices = self._seen([{"channel": "baseColor", "file": leaf}], seen, change, then=then)
                self.assertEqual((told, read["baseColor"].get("uv")), (seen, uv))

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


class TestAFilesClock(_Case):
    """``MaFile.clock``: the time setup a file states, read at the cost of its lines; and
    ``MaText.load(only=)``, the part of a file it is read from."""

    STATED = {"fps": 30.0, "frame_start": 5.0, "frame_end": 50.0, "anim_start": 1.0, "anim_end": 90.0, "frame_current": 7.0, "linear_unit": None, "angular_unit": None, "image_size": None, "color_management": None}

    def written(self, **settings):
        scene = MaText.new(linear="centimeter", angle="degree", time="ntsc")
        top = scene.make("transform", "top")
        scene.put(scene.make("mesh", "topShape", top), "visibility", False)
        curve = scene.make("animCurveTL", "top_tx")
        scene.wire(curve, "o", top, "tx")
        MaLanding(scene, {}).clock({**{key: value for key, value in self.STATED.items() if key != "fps"}, **settings})
        return scene.write(os.path.join(self.folder, "timed.ma"))

    def test_the_clock_is_the_one_the_whole_reading_gives(self):
        path = self.written()
        self.assertEqual(ptk.MaFile.clock(path), self.STATED)
        self.assertEqual(ptk.MaFile.clock(path), ptk.MaReading(path).clock())

    def test_it_opens_in_the_units_it_is_worked_in(self):
        """Its numbers stay stated in centimeters and degrees, and the last word of the file is
        the unit Maya shows them in: after its wires, which a conversion would be put on. A
        unit Maya has none of rides by its name. Each unit goes by its whole name: a file that
        says ``in``, a word of MEL's, does not open (measured in 2025). Added: 2026-12-23"""
        for units, line, kept in (
            (("in", "rad"), "currentUnit -l inch -a radian -t ntsc;", None),
            (("m", None), "currentUnit -l meter -a degree -t ntsc;", None),
            (("thou", None), None, "thou"),
            (("cm", None), None, "cm"),
            ((None, None), None, None),
        ):
            with self.subTest(units=units):
                stated = dict(zip(("linear_unit", "angular_unit"), units))
                path = self.written(**stated)
                self.assertEqual(ptk.MaFile.clock(path), {**self.STATED, **stated})
                self.assertEqual(ptk.MaReading(path).clock(), {**self.STATED, **stated})
                with open(path, encoding="utf-8") as fh:
                    text = fh.read()
                said = [said for said in text.splitlines() if said.startswith("currentUnit")]
                self.assertEqual(said[1:], [line] if line else [])
                self.assertEqual(said[0], "currentUnit -l centimeter -a degree -t ntsc;")
                if line:
                    self.assertGreater(text.index(line), text.rindex("connectAttr"))
                self.assertEqual(ptk.MaFile.file_info(path).get(ptk.SceneUnit.KEPT), kept)

    def test_it_renders_an_image_of_the_size_it_is_told(self):
        """The shape of the whole is said beside its size: Maya works it out of that only as a
        person sets it (measured in 2025). Added: 2026-12-24"""
        for size, lines, kept in (
            ("1080x1920", ['\tsetAttr ".width" 1080;', '\tsetAttr ".height" 1920;', '\tsetAttr ".deviceAspectRatio" 0.5625;'], None),
            ("960x540", [], "960x540"),
            (None, [], None),
        ):
            with self.subTest(size=size):
                path = self.written(image_size=size)
                self.assertEqual(ptk.MaFile.clock(path), {**self.STATED, "image_size": size})
                with open(path, encoding="utf-8") as fh:
                    said = fh.read().partition("select -ne :defaultResolution;")[2].partition("select")[0].splitlines()
                self.assertEqual(sorted(line for line in said if line and '".pa"' not in line), sorted(lines))
                self.assertEqual(ptk.MaFile.file_info(path).get(ptk.SceneImage.KEPT), kept)

    def test_its_colors_are_managed_as_it_is_told(self):
        """A file that is opened in Maya 2025 takes these of it; one imported leaves the scene's.
        Added: 2026-12-30"""
        raw = {"viewTransformName": "Raw (sRGB)", "viewName": "Raw", "workingSpaceName": "scene-linear Rec.709-sRGB", "outputTransformName": "Raw (sRGB)"}
        for managed, space in ((None, "ACEScg"), ({"cmEnabled": False}, None), (raw, "scene-linear Rec.709-sRGB"), ({"configFileEnabled": False}, "ACEScg")):
            with self.subTest(managed=managed):
                path = self.written(color_management=managed)
                self.assertEqual(ptk.MaFile.clock(path), {**self.STATED, "color_management": managed})
                scene = ptk.MaText.load(path)
                self.assertEqual(ptk.MaTextScene(scene, ptk.MaEval(scene)).colors, space)
        scene = ptk.MaText.parse(b'//Maya ASCII 2025 scene\nrequires maya "2025";\n')
        self.assertIsNone(ptk.MaTextScene(scene, ptk.MaEval(scene)).color_management(), "a file that says nothing of it")
        path = self.written(color_management={"managed": False})
        self.assertIsNone(ptk.MaFile.clock(path)["color_management"], "a setting Maya has none of")

    def test_a_name_every_scene_of_mayas_has_is_numbered(self):
        """Measured in Maya 2025: of what a new scene holds, a file that is opened cannot name
        a node of its own as these; Maya would number it itself, unsaid. Added: 2026-12-24"""
        scene = MaText.new()
        names = [scene.make("transform", name).name for name in ("hardwareRenderGlobals", "defaultLightList1", "shaderGlow1", "time1", "defaultLayer")]
        self.assertEqual(names, ["hardwareRenderGlobals1", "defaultLightList2", "shaderGlow2", "time2", "defaultLayer"])
        self.assertNotIn("shaderGlow1", "\n".join(scene.stated()))

    def test_a_rate_maya_has_no_unit_for_plays_at_the_nearest(self):
        """Added: 2026-12-24"""
        for fps, word in ((17.0, "16fps"), (24.0, "film"), (24000 / 1001, "23.976fps"), (120000 / 1001, "119.88fps"), (18.0, "20fps"), (1.0, "sec"), (0.5, "sec")):
            with self.subTest(fps=fps):
                self.assertEqual(ptk.MaEval.rate(fps)[0], word)
        scene = MaText.new(time="16fps")
        MaLanding(scene, {}).clock({**self.STATED, "fps": 17.0})
        path = scene.write(os.path.join(self.folder, "odd.ma"))
        self.assertEqual(ptk.MaFile.clock(path), {**self.STATED, "fps": 17.0})
        self.assertEqual(ptk.MaReading(path, fps=32.0).clock()["fps"], 32.0)  # told in a scene of another rate
        self.assertEqual(ptk.MaFile.file_info(path).get(ptk.SceneUnit.KEPT_RATE), "17")
        scene = MaText.load(path)
        scene.units["time"] = "film"  # one a person picked since
        self.assertEqual(ptk.MaTextScene(scene).time_setup()["fps"], 24.0)

    def test_a_file_that_states_none_has_a_scenes_own(self):
        path = MaText.new().write(os.path.join(self.folder, "bare.ma"))
        self.assertEqual(ptk.MaFile.clock(path), ptk.MaReading(path).clock())

    def test_a_file_that_is_no_ma_or_is_not_there_states_none(self):
        self.assertEqual(ptk.MaFile.clock(os.path.join(self.folder, "scene.fbx")), {})
        self.assertEqual(ptk.MaFile.clock(os.path.join(self.folder, "gone.ma")), {})

    def test_only_the_types_named_are_read_of_a_file(self):
        part = MaText.load(self.written(), only=("script",))
        self.assertEqual(part.units["time"], "ntsc")  # its header is read either way
        self.assertTrue(part.find("sceneConfigurationScriptNode"))
        self.assertEqual(part.find("time1")[0].values["outTime"], 7.0)  # a node every scene has, too
        self.assertEqual([part.find(name) for name in ("top", "topShape", "top_tx")], [[], [], []])
        whole = MaText.load(self.written())
        self.assertTrue(whole.find("top") and whole.find("top_tx"))

    def test_a_part_reads_no_statement_of_a_node_it_leaves(self):
        """A statement that follows a node left out is that node's: it lands on no other."""
        text = METERS + 'createNode script -n "note";\n\tsetAttr ".st" 6;\ncreateNode transform -n "late";\n\tsetAttr ".ty" 9;\n\tlockNode -l 1 ;\n'
        part = self.read(text)
        self.assertTrue(part.find("late")[0].locked)
        part = MaText.load(os.path.join(self.folder, "a.ma"), only=("script",))
        note = part.find("note")[0]
        self.assertEqual((note.values["scriptType"], note.locked), (6, False))
        self.assertEqual(part.find("late"), [])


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

    def test_a_rig_of_rivets_alone_is_one(self):
        """Bug, fixed 2026-12-25: a scene whose rig is what rides a surface was told to have
        none, so nobody was asked how it is to travel."""
        for name in ("ma_rivets_bones", "ma_rivets_deformed", "ma_rivets_left"):
            with self.subTest(name), gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", f"{name}.ma.gz"), "rb") as held:
                self.assertTrue(ptk.MaFile.has_rig_logic(self._write(held.read())))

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

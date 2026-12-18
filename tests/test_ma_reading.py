# !/usr/bin/python
# coding=utf-8
"""A ``.ma`` read whole with no Maya (``MaReading``): its nodes placed and keyed, and the
transfer's document of the rest. What a host makes of it is held by the host's own tests
and ``m3trik/tests/rig_transfer``."""

import json
import os
import tempfile
import unittest
import wave
from unittest import mock

import numpy as np

import pythontk as ptk
from pythontk import HandoffManifest, MaReading
from pythontk.file_utils.ma_file.ma_expression import MaExpression

HEAD = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
"""


class _Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def read(self, body, said=None, **options):
        """The scene *body* states, *said* being the document its writer left in it."""
        path = os.path.join(self.folder, "scene.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(HEAD + body)
        if said:
            HandoffManifest.build(schema_version=HandoffManifest.VERSION, **said).write(path)
        return MaReading(path, **options)

    def node(self, reading, name):
        """The placed node called *name*."""
        (found,) = [uid for uid, node in reading.nodes.nodes.items() if node.name == name]
        return found


class TestNodes(_Case):
    def test_a_place_is_the_files_own_terms(self):
        reading = self.read(
            """
            createNode transform -n "over";
                setAttr ".t" -type "double3" 1 2 3 ;
            createNode transform -n "kid" -p "over";
                setAttr ".r" -type "double3" 0 90 0 ;
                setAttr ".rp" -type "double3" 1 0 0 ;
                setAttr ".s" -type "double3" 2 2 2 ;
            """
        )
        nodes = reading.nodes
        kid = self.node(reading, "kid")
        held = np.array(reading.values.world(reading.text.find("kid")[0])).reshape(4, 4).T
        np.testing.assert_allclose(nodes.world(kid), held, atol=1e-9)
        np.testing.assert_allclose(nodes.setting(kid, "rotate"), (0, 90, 0), atol=1e-9)
        self.assertTrue(nodes.swings(kid))
        self.assertFalse(nodes.swings(self.node(reading, "over")))

    def test_the_up_axis_is_the_files_word_else_its_top_cameras(self):
        """Maya keeps the axis in no file: a Z-up scene arrived lying down."""
        top = 'createNode transform -s -n "top";\n\tsetAttr ".r" -type "double3" {} 0 0 ;\n'
        post = 'createNode transform -n "post";\n\tsetAttr ".t" -type "double3" 100 200 300 ;\n'
        for head, up in (
            ("", "y"),
            (top.format(-90), "y"),
            (top.format(0), "z"),
            ('fileInfo "upAxis" "y";\n' + top.format(0), "y"),
            ('fileInfo "upAxis" "z";\n', "z"),
        ):
            with self.subTest(head=head):
                reading = self.read(head + post)
                self.assertEqual(reading.values.up, up)
                (held,) = [way for way in reading.nodes.nodes.values() if way.name == "post"]
                stood = reading.nodes.upright @ np.array(reading.nodes.world(held.uid))
                want = (1, 2, 3) if up == "z" else (1, -3, 2)
                np.testing.assert_allclose(stood[:3, 3], want, atol=1e-9)

    def test_a_shape_worn_twice_is_one_mesh_at_two_places(self):
        reading = self.read(
            """
            createNode transform -n "one";
            createNode mesh -n "shape" -p "one";
                setAttr -s 3 ".vt[0:2]"  0 0 0 1 0 0 0 1 0;
                setAttr -s 3 ".ed[0:2]"  0 1 0 1 2 0 2 0 0;
                setAttr ".fc[0]" -type "polyFaces" f 3 0 1 2 ;
            createNode transform -n "two";
            parent -s -nc -r -add "|one|shape" "two" ;
            """
        )
        one, two = (reading.nodes.nodes[self.node(reading, name)] for name in ("one", "two"))
        self.assertEqual(one.geometry_id, two.geometry_id)
        self.assertEqual(one.kind, "Mesh")
        self.assertEqual(len(reading.nodes.mesh(one.uid).points), 3)

    def test_a_curve_keeps_its_keys_and_a_rigged_channel_is_worked_out(self):
        reading = self.read(
            """
            createNode transform -n "lead";
            createNode animCurveTL -n "lead_tx";
                setAttr -s 2 ".ktv[0:1]"  1 0 11 10;
            createNode transform -n "tail";
            createNode multiplyDivide -n "half";
                setAttr ".i2" -type "float3" 0.5 1 1 ;
            createNode script -n "sceneConfigurationScriptNode";
                setAttr ".b" -type "string" "playbackOptions -min 1 -max 11 -ast 1 -aet 11 ";
            connectAttr "lead_tx.o" "lead.tx";
            connectAttr "lead.tx" "half.i1x";
            connectAttr "half.ox" "tail.tx";
            """
        )
        ticks = []
        reading.nodes.tick = lambda done, of: ticks.append((done, of))
        curves = reading.nodes.curves()
        lead, tail = (curves[self.node(reading, name)]["translate"][0] for name in ("lead", "tail"))
        self.assertEqual(list(lead.times), [1.0, 11.0])
        self.assertEqual(list(tail.times), [float(f) for f in range(1, 12)])
        np.testing.assert_allclose(tail.values, lead.sample(tail.times) / 2, atol=1e-6)
        self.assertEqual((ticks[0], ticks[-1]), ((0, 11), (10, 11)))

    def test_a_tick_that_raises_leaves_the_motion_to_be_worked_out_again(self):
        reading = self.read(
            """
            createNode transform -n "lead";
            createNode transform -n "tail";
            createNode animCurveTL -n "lead_tx";
                setAttr -s 2 ".ktv[0:1]"  1 0 11 10;
            createNode multiplyDivide -n "half";
            connectAttr "lead_tx.o" "lead.tx";
            connectAttr "lead.tx" "half.i1x";
            connectAttr "half.ox" "tail.tx";
            """
        )

        def stop(_done, _of):
            raise ptk.OperationCancelled("stopped")

        reading.nodes.tick = stop
        with self.assertRaises(ptk.OperationCancelled):
            reading.nodes.curves()
        reading.nodes.tick = None
        self.assertIn(self.node(reading, "tail"), reading.nodes.curves())

    def test_a_switched_off_animation_leaves_each_node_where_it_rests(self):
        body = """
            createNode transform -n "lead";
            createNode animCurveTL -n "lead_tx";
                setAttr -s 2 ".ktv[0:1]"  1 0 11 10;
            connectAttr "lead_tx.o" "lead.tx";
            """
        self.assertEqual(self.read(body, animation=False).nodes.takes(), [])
        self.assertEqual(len(self.read(body).nodes.takes()), 1)


class TestDocument(_Case):
    def test_a_group_a_mark_and_a_name_two_share(self):
        manifest = self.read(
            """
            createNode transform -n "group";
            createNode transform -n "mark" -p "group";
            createNode locator -n "markShape" -p "mark";
            createNode transform -n "other";
            createNode transform -n "mark" -p "other";
            """
        ).manifest()
        kinds = manifest[HandoffManifest.TRANSFORMS]
        self.assertEqual(kinds, {"group": "group", "group|mark": "locator", "other": "group", "other|mark": "group"})

    def test_two_nodes_of_one_name_keep_it(self):
        """A name two nodes share is no fault of the file: each stays as it is named, and what
        is said of one names it as its own scene does, by the shortest path that tells it apart."""
        reading = self.read(
            """
            createNode transform -n "left";
            createNode transform -n "arm" -p "left";
            createNode transform -n "right";
            createNode transform -n "arm" -p "right";
            createNode transform -n "hand" -p "|right|arm";
            """
        )
        placed = sorted(node.path for node in reading.nodes.nodes.values())
        self.assertEqual(placed, ["|left", "|left|arm", "|right", "|right|arm", "|right|arm|hand"])
        self.assertEqual(sorted(node.name for node in reading.text.nodes.values() if node.type == "transform").count("arm"), 2)
        told = {path: reading.spell(path) for path in placed}
        self.assertEqual(told, {"|left": "left", "|left|arm": "left|arm", "|right": "right", "|right|arm": "right|arm", "|right|arm|hand": "hand"})
        # A path that tells a node apart names that node, and one that names two names none.
        self.assertEqual([reading.spell(path) for path in ("right|arm", "arm|hand", "arm")], ["right|arm", "hand", "arm"])
        self.assertEqual(reading.unsent, set())

    def test_what_an_override_hides_no_visibility_tells(self):
        manifest = self.read(
            """
            createNode transform -n "layered";
                setAttr ".ove" yes;
                setAttr ".ovv" no;
            createNode transform -n "under" -p "layered";
            createNode transform -n "off";
                setAttr ".v" no;
            """
        ).manifest()
        self.assertEqual(manifest[HandoffManifest.VISIBILITY], {"layered": 0, "under": 0})

    def test_a_temperature_is_the_color_the_scene_renders_it(self):
        body = """
            createNode transform -n "lamp";
            createNode pointLight -n "lampShape" -p "lamp";
                addAttr -ci true -sn "ai_use_color_temperature" -ln "aiUseColorTemperature" -at "bool";
                addAttr -ci true -sn "ai_color_temperature" -ln "aiColorTemperature" -at "float";
                setAttr ".ai_use_color_temperature" yes;
                setAttr ".ai_color_temperature" 6500;
            select -ne :defaultColorMgtGlobals;
                setAttr ".cme" %s;
                setAttr ".wsn" -type "string" "ACEScg";
            """
        colors = {}
        for managed in ("yes", "no"):
            (light,) = self.read(body % managed).manifest()[HandoffManifest.LIGHTS]
            colors[managed] = light["light"]["color"]
        np.testing.assert_allclose(colors["yes"], (1.0363, 0.9915, 1.0062), atol=1e-3)
        np.testing.assert_allclose(colors["no"], (1.0, 1.0, 1.0), atol=1e-3)

    def test_a_material_brings_the_pictures_it_is_made_of(self):
        picture = os.path.join(self.folder, "paint_BaseColor.png").replace("\\", "/")
        open(picture, "wb").close()
        manifest = self.read(
            f"""
            createNode transform -n "box";
            createNode mesh -n "boxShape" -p "box";
            createNode lambert -n "paint";
            createNode shadingEngine -n "paintSG";
                setAttr ".ihi" 0;
                setAttr ".ro" yes;
            createNode file -n "paint_file";
                setAttr ".ftn" -type "string" "{picture}";
            connectAttr "paint_file.oc" "paint.c";
            connectAttr "paint.oc" "paintSG.ss";
            connectAttr "boxShape.iog" "paintSG.dsm" -na;
            """
        ).manifest()
        (entry,) = manifest[HandoffManifest.MATERIALS]
        self.assertEqual(entry["name"], "paint")
        self.assertEqual([m["channel"] for m in entry["maps"]], ["baseColor"])
        self.assertTrue(os.path.samefile(entry["maps"][0]["file"], picture))
        self.assertIn("paint", manifest[HandoffManifest.SCENE_MATERIALS])

    def test_a_constraint_is_a_rig_asked_for_and_its_apparatus_named(self):
        body = """
            createNode transform -n "lead";
            createNode animCurveTL -n "lead_tx";
                setAttr -s 2 ".ktv[0:1]"  1 0 11 10;
            createNode transform -n "box";
            createNode mesh -n "boxShape" -p "box";
            createNode pointConstraint -n "box_pointConstraint1" -p "box";
                addAttr -ci true -k true -sn "w0" -ln "leadW0" -dv 1 -min 0 -at "double";
                setAttr -k on ".w0";
            connectAttr "lead_tx.o" "lead.tx";
            connectAttr "box_pointConstraint1.ctx" "box.tx";
            connectAttr "box_pointConstraint1.cty" "box.ty";
            connectAttr "box_pointConstraint1.ctz" "box.tz";
            connectAttr "lead.t" "box_pointConstraint1.tg[0].tt";
            connectAttr "lead.pm" "box_pointConstraint1.tg[0].tpm";
            connectAttr "box_pointConstraint1.w0" "box_pointConstraint1.tg[0].tw";
            """
        reading = self.read(body)
        self.assertNotIn(HandoffManifest.RIG, reading.manifest())
        rig = reading.manifest(rig_mode="rig")[HandoffManifest.RIG]
        self.assertEqual(len(rig["graph"]["records"]), 1)
        self.assertIn("|lead", reading.manifest()[HandoffManifest.MACHINERY])
        self.assertNotIn(HandoffManifest.MACHINERY, reading.manifest(rig_mode="raw"))

    def test_what_only_maya_works_out_is_said(self):
        reading = self.read(
            """
            createNode transform -n "puppet";
            createNode transform -n "lead";
            createNode noSuchNode -n "brain";
            connectAttr "lead.tx" "brain.input";
            connectAttr "brain.output" "puppet.tx";
            """
        )
        (said,) = reading.unread()
        self.assertIn("puppet", said)
        self.assertIn("noSuchNode", said)

    def test_a_face_with_a_hole_keeps_its_own_corners_and_is_named(self):
        reading = self.read(
            """
            createNode transform -n "frame";
            createNode mesh -n "frameShape" -p "frame";
                setAttr ".uvst[0].uvsn" -type "string" "map1";
                setAttr -s 8 ".uvst[0].uvsp[0:7]" -type "float2" 0 0 1 0 1 1 0 1 0.3 0.3 0.3 0.7 0.7 0.7 0.7 0.3;
                setAttr -s 8 ".vt[0:7]"  0 0 0 10 0 0 10 10 0 0 10 0 3 3 0 3 7 0 7 7 0 7 3 0;
                setAttr -s 8 ".ed[0:7]"  0 1 0 1 2 0 2 3 0 3 0 0 4 5 0 5 6 0 6 7 0 7 4 0;
                setAttr -ch 8 ".fc[0]" -type "polyFaces"
                    f 4 0 1 2 3
                    mu 0 4 0 1 2 3
                    h 4 4 5 6 7
                    mu 0 4 4 5 6 7;
            """
        )
        (mesh,) = reading.nodes.meshes.values()
        self.assertEqual((mesh.faces, mesh.uv_sets[0][2]), ([[0, 1, 2, 3]], [[0, 1, 2, 3]]))
        (said,) = reading.unread()
        self.assertIn("1 face(s) with a hole in them are filled (frame)", said)

    def test_an_expression_that_never_ends_is_left(self):
        for loop in ("while (1) {{ $a = 1; }}", "for ($i = 0; $i < 2; ) {{ $a = 1; }}"):
            reading = self.read(
                f"""
                createNode transform -n "top";
                createNode expression -n "turn";
                    setAttr -k on ".nds";
                    setAttr ".ixp" -type "string" "float $a; int $i; {loop} .O[0] = 1;";
                connectAttr "turn.out[0]" "top.tx";
                """.replace("{{", "{").replace("}}", "}")
            )
            with mock.patch.object(MaExpression, "TURNS", 1000):
                self.assertEqual(reading.values.number(reading.text.find("top")[0], "translateX"), 0.0)

    def test_a_keyed_attribute_of_its_own_is_in_the_units_the_file_is_in(self):
        reading = self.read(
            """
            createNode transform -n "top";
                addAttr -ci true -k true -sn "tw" -ln "twist" -at "doubleAngle";
                addAttr -ci true -k true -sn "fr" -ln "far" -at "doubleLinear";
            createNode animCurveTA -n "top_tw";
                setAttr -s 2 ".ktv[0:1]"  1 0 24 90;
            createNode animCurveTL -n "top_fr";
                setAttr -s 2 ".ktv[0:1]"  1 0 24 10;
            connectAttr "top_tw.o" "top.tw";
            connectAttr "top_fr.o" "top.fr";
            """
        )
        ((uid, _held),) = reading.nodes.nodes.items()
        moves = reading.nodes.curves()[uid]
        self.assertAlmostEqual(moves["twist"][0].curve.keys[-1].value, 90.0)
        self.assertAlmostEqual(moves["far"][0].curve.keys[-1].value, 10.0)

    #: A cube's shape, as Maya states it.
    CUBE = """setAttr -s 3 ".vt[0:2]"  0 0 0 1 0 0 0 1 0;
                setAttr -s 3 ".ed[0:2]"  0 1 0 1 2 0 2 0 0;
                setAttr ".fc[0]" -type "polyFaces" f 3 0 1 2 ;
                """

    def test_what_is_not_stated_is_found_to_the_node_and_the_channel(self):
        """For a Maya to state it there: the geometry where what is carried of it begins
        (a skin goes on deforming it), and the channels of what moves."""
        reading = self.read(
            f"""
            createNode transform -n "shaped";
            createNode mesh -n "shapedShape" -p "shaped";
            createNode mesh -n "shapedShapeOrig" -p "shaped";
                setAttr ".io" yes;
                {self.CUBE}
            createNode polyBevel3 -n "step";
            createNode skinCluster -n "skin";
                setAttr -s 3 ".wl";
            createNode joint -n "bone";
            connectAttr "shapedShapeOrig.w" "step.ip";
            connectAttr "step.out" "skin.ip[0].ig";
            connectAttr "bone.wm" "skin.ma[0]";
            connectAttr "skin.og[0]" "shapedShape.i";
            createNode transform -n "plain";
            createNode mesh -n "plainShape" -p "plain";
                {self.CUBE}
            createNode transform -n "puppet";
            createNode noSuchNode -n "brain";
            connectAttr "shaped.tx" "brain.input";
            connectAttr "brain.output" "puppet.ty";
            connectAttr "brain.other" "puppet.v";
            connectAttr "shaped.tz" "puppet.rx";
            """
        )
        unread = ptk.MaUnread(reading.text, reading.values)
        named = {reading.text.nodes[uid].name: held for uid, held in unread.shapes().items()}
        self.assertEqual({name: (kind, node.name) for name, (kind, node, _plug) in named.items()}, {"shapedShape": ("polyBevel3", "skin")})
        self.assertEqual(named["shapedShape"][2], "input[0].inputGeometry")
        moved = {reading.text.nodes[uid].name: held for uid, held in unread.motion().items()}
        self.assertEqual(moved, {"puppet": ("noSuchNode", ["translate", "visibility"])})

    SENT = """
            createNode transform -n "over";
            createNode transform -n "kid" -p "over";
            createNode transform -n "beside" -p "over";
            createNode transform -n "target";
            """

    def test_a_file_tells_what_came_along_and_where_it_was_taken_from(self):
        home = os.path.join(self.folder, "project", "scenes", "room.ma")
        reading = self.read(self.SENT, said={"source": {"path": home, "unsent": ["|over|beside", "|target", "|gone"]}})
        self.assertEqual([node.name for node in reading.nodes.nodes.values()], ["over", "kid"])
        self.assertEqual(reading.home, home)
        self.assertEqual(reading.manifest()[HandoffManifest.TRANSFORMS], {"over": "group", "kid": "group"})

    def test_what_a_files_writer_told_stands_for_the_reading(self):
        """Each section it carries, whole; the rest is read. What an older release kept in
        one to bring its nodes home (``native``) is no section: the file is read as it
        stands, and none of that is told."""
        lights = [{"name": "lamp", "type": "point"}]
        kept = {"arrivals": [{"app": "maya", "nodes": {"over": "0"}, "copy": {"format": "ma", "data": "eJ"}}]}
        said = {"lights": lights, "native": kept, HandoffManifest.VERSIONS_KEY: {"native": 6}}
        manifest = self.read(self.SENT, said=said).manifest()
        self.assertEqual(manifest.get(HandoffManifest.LIGHTS), lights)
        self.assertEqual(manifest[HandoffManifest.TRANSFORMS]["target"], "group")
        self.assertNotIn("native", manifest)

    def test_a_section_that_cannot_be_read_costs_itself_alone(self):
        reading = self.read('createNode transform -n "group";\n')
        reading.lights = lambda: 1 / 0
        with self.assertLogs(reading.logger, "WARNING"):
            manifest = reading.manifest()
        self.assertEqual(manifest[HandoffManifest.TRANSFORMS], {"group": "group"})
        self.assertNotIn(HandoffManifest.LIGHTS, manifest)


class TestClock(_Case):
    """A scene told in another one's frames: each time is the same second, as Maya imports it."""

    BODY = """
        createNode transform -n "top";
            addAttr -ci true -k true -sn "fr" -ln "far" -at "double";
        createNode transform -n "by_hand";
        createNode animCurveTL -n "top_tx";
            setAttr ".tan" 18;
            setAttr -s 3 ".ktv[0:2]"  0 0 12 5 48 2;
        createNode animCurveTU -n "top_fr";
            setAttr -s 2 ".ktv[0:1]"  12 1 24 2;
        createNode expression -n "turn";
            setAttr -k on ".nds";
            setAttr ".ixp" -type "string" ".O[0] = frame * 2 + time;";
        createNode script -n "sceneConfigurationScriptNode";
            setAttr ".b" -type "string" "playbackOptions -min 12 -max 24 -ast 0 -aet 48 ";
        connectAttr "top_tx.o" "top.tx";
        connectAttr "top_fr.o" "top.fr";
        connectAttr "turn.out[0]" "by_hand.tx";
        """

    def test_each_time_is_told_in_the_frames_asked_for(self):
        own, half = self.read(self.BODY), self.read(self.BODY, fps=12)
        self.assertEqual((own.nodes.fps, half.nodes.fps), (24.0, 12.0))
        moves = [reading.nodes.curves()[self.node(reading, "top")] for reading in (own, half)]
        there, here = (move["translate"][0] for move in moves)
        self.assertEqual(list(here.times), [0.0, 6.0, 24.0])
        at = np.linspace(0.0, 48.0, 33)
        np.testing.assert_allclose(here.sample(at / 2), there.sample(at), atol=1e-9)
        self.assertEqual(list(moves[1]["far"][0].times), [6.0, 12.0])
        clock = half.clock()
        self.assertEqual([clock[k] for k in ("fps", "frame_start", "frame_end", "anim_start", "anim_end")], [12.0, 6.0, 12.0, 0.0, 24.0])
        self.assertEqual(half.scene.clock()["time_unit"], "12fps")

    def test_the_range_it_plays_in_is_whole_frames(self):
        reading = self.read(self.BODY, fps=10)
        self.assertEqual(reading.scene.span(), (0.0, 20.0))
        self.assertEqual(self.read(self.BODY.replace("-aet 48", "-aet 47"), fps=10).scene.span(), (0.0, 20.0))

    def test_an_expression_still_reads_its_own_frame(self):
        for fps, frame in ((None, 24.0), (12, 12.0)):
            reading = self.read(self.BODY, fps=fps)
            reading.values.go(frame)
            self.assertAlmostEqual(reading.values.number(reading.text.find("by_hand")[0], "translateX"), 49.0)

    def test_a_scene_with_no_shot_tells_its_keys_on_its_own_rate(self):
        section = self.read("currentUnit -l centimeter -a degree -t ntsc;" + self.BODY).records()["shots"]
        self.assertEqual(section["store"]["scene_fps"], 30.0)

    def test_the_shots_and_what_rides_them_are_on_one_clock(self):
        """The section states one rate; a scene with no shot had its keys on the file's
        and the rate of a store made of nothing."""
        for fps, want in ((None, [12.0, 24.0]), (60, [30.0, 60.0])):
            for shots in ([], [{"shot_id": 1, "name": "one", "start": 12, "end": 24, "objects": []}]):
                store = json.dumps({"version": 1, "scene_fps": 24.0, "shots": shots}).replace('"', '\\"')
                held = f"""createNode network -n "data_internal";
                    addAttr -ci true -sn "shot_store" -ln "shot_store" -dt "string";
                    setAttr ".shot_store" -type "string" "{store}";
                """
                with self.subTest(fps=fps, shots=len(shots)):
                    section = self.read(self.BODY + (held if shots else ""), fps=fps).records()["shots"]
                    (channel,) = [row for rows in section["channels"].values() for row in rows.values()]
                    self.assertEqual([key[0] for key in channel["keys"]], want)
                    self.assertEqual(section["store"]["scene_fps"], fps or 24.0)
                    self.assertEqual([[s["start"], s["end"]] for s in section["store"]["shots"]], [want] if shots else [])


class TestRecords(_Case):
    def sound(self, name, seconds):
        path = os.path.join(self.folder, name)
        with wave.open(path, "wb") as clip:
            clip.setnchannels(1)
            clip.setsampwidth(2)
            clip.setframerate(8000)
            clip.writeframes(b"\0\0" * int(8000 * seconds))
        return path.replace("\\", "/")

    def test_a_sound_plays_to_its_stop_or_to_its_end(self):
        clip = self.sound("hum.wav", 2.0)
        files = json.dumps({"hum": clip}).replace('"', '\\"')
        records = self.read(
            f"""
            createNode network -n "data_internal";
                addAttr -ci true -sn "audio_file_map" -ln "audio_file_map" -dt "string";
                addAttr -ci true -h true -sn "audio_clip_hum" -ln "audio_clip_hum" -min 0 -max 1 -en "off:on" -at "enum";
                setAttr ".audio_file_map" -type "string" "{files}";
            createNode animCurveTU -n "hum_keys";
                setAttr -s 3 ".ktv[0:2]"  10 1 20 0 40 1;
                setAttr -s 3 ".kot[0:2]"  5 5 5;
            connectAttr "hum_keys.o" "data_internal.audio_clip_hum";
            """
        ).records()
        sounds = [clip for section in records.values() if isinstance(section, dict) for clip in section.get("audio", ())]
        self.assertEqual([(s["name"], s["start"], s["end"]) for s in sounds], [("hum", 10.0, 20.0), ("hum", 40.0, 88.0)])


if __name__ == "__main__":
    unittest.main()

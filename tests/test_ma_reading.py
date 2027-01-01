# !/usr/bin/python
# coding=utf-8
"""A ``.ma`` read whole with no Maya (``MaReading``): its nodes placed and keyed, and the
transfer's document of the rest. What a host makes of it is held by the host's own tests
and ``m3trik/tests/rig_transfer``."""

import gzip
import json
import os
import tempfile
import unittest
import wave
from unittest import mock

import numpy as np

import pythontk as ptk
from pythontk import HandoffManifest, MaReading
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_expression import MaExpression
from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_scene import MaTextScene

HEAD = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
"""
#: Frames 1 to 11 played.
RANGE = """createNode script -n "sceneConfigurationScriptNode";
    setAttr ".b" -type "string" "playbackOptions -min 1 -max 11 -ast 1 -aet 11 ";
    setAttr ".st" 6;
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

    @staticmethod
    def by_path(reading, told):
        """``{path: told(uid)}`` of each placed node *told* says anything of."""
        out = {node.path: told(uid) for uid, node in reading.nodes.nodes.items()}
        return {path: said for path, said in out.items() if said}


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

    def test_a_lock_is_read_by_the_axes_it_holds(self):
        """2026-12-20: a channel a person locked is the scene's (HumanIK's controls lock
        their translate and scale): a lock of a whole channel holds its three axes, a lock
        of one axis that one; a lock a node never had, or took off, is none."""
        reading = self.read(
            """
            createNode transform -n "ctl";
                setAttr -l on ".t";
                setAttr -l on ".rx";
                setAttr -l on ".rz";
                setAttr -l off ".rz";
                setAttr -l on ".sy";
            createNode transform -n "free";
                setAttr -k off ".tx";
            """
        )
        nodes = reading.nodes
        self.assertEqual(nodes.locks(self.node(reading, "ctl")), {"translate": (True, True, True), "rotate": (True, False, False), "scale": (False, True, False)})
        self.assertEqual(nodes.locks(self.node(reading, "free")), {})

    def test_a_set_a_person_made_names_its_members(self):
        """2026-12-19: a set of whole nodes (a rig's controls) is a grouping the other app
        keeps; the sets Maya keeps itself, a set of faces and what is not sent are none."""
        reading = self.read(
            """
            createNode transform -n "rig";
            createNode transform -n "ctl_a" -p "rig";
            createNode transform -n "ctl_b" -p "rig";
            createNode transform -n "box";
            createNode mesh -n "boxShape" -p "box";
            createNode objectSet -n "controls_SET";
                setAttr ".ihi" 0;
                setAttr -s 2 ".dsm";
            createNode objectSet -n "faces_SET";
                setAttr ".ihi" 0;
            createNode objectSet -n "rig_SET";
            createNode objectSet -n "empty_SET";
            connectAttr "ctl_a.iog" "controls_SET.dsm" -na;
            connectAttr "ctl_b.iog" "controls_SET.dsm" -na;
            connectAttr "boxShape.iog.og[0]" "faces_SET.dsm" -na;
            connectAttr "box.iog" ":initialShadingGroup.dsm" -na;
            connectAttr "controls_SET.msg" "rig_SET.dnsm" -na;
            connectAttr "faces_SET.msg" "rig_SET.dnsm" -na;
            connectAttr "empty_SET.msg" "rig_SET.dnsm" -na;
            """
        )
        nodes = reading.nodes
        named = {name: (sorted(nodes.nodes[uid].name for uid in uids), sets) for name, (uids, sets) in nodes.sets().items()}
        # A set of sets holds those that are groupings themselves.
        self.assertEqual(named, {"controls_SET": (["ctl_a", "ctl_b"], []), "rig_SET": ([], ["controls_SET"])})

    def test_two_of_one_given_name_are_two(self):
        """Bug, fixed 2026-12-29: a set or a display layer duplicated in Maya keeps the name its original was
        given, and the first of the two was lost with its members. A name holds for the first that has it."""
        named = '\taddAttr -ci true -sn "givenName" -ln "givenName" -dt "string";\n\tsetAttr ".givenName" -type "string" "my rig";\n'
        note = '\taddAttr -ci true -k true -sn "nth" -ln "nth" -at "long";\n\tsetAttr -k on ".nth" %d;\n'
        body = "".join(f'createNode transform -n "{name}";\n' for name in "abcd")
        body += "".join(f'createNode objectSet -n "{name}";\n{given}{note % nth}' for nth, (name, given) in enumerate((("my_rig", named), ("my_rig1", named), ("my_rig2", named.replace("my rig", "my_rig")), ("holds", ""))))
        body += "".join(f'createNode displayLayer -n "{name}";\n{named}' for name in ("my_rig3", "my_rig4"))
        body += "".join(f'connectAttr "{node}.iog" "{name}.dsm" -na;\n' for node, name in (("a", "my_rig"), ("b", "my_rig1"), ("c", "my_rig2")))
        body += 'connectAttr "my_rig1.msg" "holds.dnsm" -na;\nconnectAttr "my_rig3.di" "a.do";\nconnectAttr "my_rig4.di" "d.do";\n'
        nodes = self.read(body).nodes
        told = lambda held: {name: ["".join(nodes.nodes[uid].name for uid in row[0]), *row[1:]] for name, row in held.items()}  # noqa: E731
        self.assertEqual(told(nodes.sets()), {"my rig": ["a", []], "my_rig1": ["b", []], "my_rig2": ["c", []], "holds": ["", ["my_rig1"]]})
        self.assertEqual([nodes.set_notes(name) for name in nodes.sets()], [{"nth": n} for n in range(4)])
        self.assertEqual({name: row[0] for name, row in told(nodes.layers()).items()}, {"my rig": "a", "my_rig4": "d"})

    def test_what_another_app_calls_by_a_word_kept_here_is_told_by_its_own(self):
        """Bug, fixed 2026-12-29: what a light, or a set, was given under a name this app spells, or keeps
        for itself, was told by the name it has here. A nice name an artist chose is no such name."""
        given = lambda nice, name: f'\taddAttr -ci true -k true -sn "{name}" -ln "{name}" -nn "{nice}" -at "double";\n\tsetAttr -k on ".{name}" 4;\n'  # noqa: E731
        body = given("givenName", "givenName_") + given("plain one", "plain_one") + given("Roll", "footRoll")
        reading = self.read('createNode transform -n "sun";\ncreateNode pointLight -n "sunShape" -p "sun";\n' + body + 'createNode objectSet -n "kept";\n' + body + 'connectAttr "sun.iog" "kept.dsm" -na;\n')
        light = reading.lights()[0][ptk.LightTransfer.LIGHT]
        self.assertIn({"givenName": 4.0, "plain one": 4.0, "footRoll": 4.0}, light["attrs"].values())
        self.assertEqual({name: reading.nodes.set_abouts("kept")[name].get("label") for name in reading.nodes.set_notes("kept")}, {"givenName_": "givenName", "plain_one": "plain one", "footRoll": "Roll"})
        self.assertEqual(reading.nodes.set_abouts("none"), {})

    def test_an_end_what_plays_an_attribute_goes_past_is_said(self):
        """Added: 2026-12-30. Maya holds a value a person sets at an attribute's ends, and none that keys or a wire give it
        (measured in Maya 2025); an app that holds those too is told which ends they pass."""
        keyed = {"kept": "1 0 12 1", "over": "1 0.5 12 1.25", "under": "1 0.5 12 -0.25", "bend": "1 0 12 120", "goes": "1 0 12 0.5"}
        body = 'createNode transform -n "dial";\n'
        for name in (*keyed, "led", "still"):
            most, kind = ("1.5707963", "doubleAngle") if name == "bend" else ("1", "double")
            body += f'addAttr -ci true -k true -sn "{name}" -ln "{name}" -min 0 -max {most} -at "{kind}";\n'
        for name, told in keyed.items():
            goes = "setAttr \".pst\" 4;\n" if name == "goes" else ""  # and climbs with each repeat
            kind = "animCurveTA" if name == "bend" else "animCurveTU"
            body += f'createNode {kind} -n "dial_{name}";\nsetAttr ".tan" 2;\nsetAttr -s 2 ".ktv[0:1]" {told};\n{goes}'
        body += 'createNode transform -n "hand";\n'
        body += "".join(f'connectAttr "dial_{name}.o" "dial.{name}";\n' for name in keyed) + 'connectAttr "hand.tx" "dial.led";\n'
        reading = self.read(body)
        abouts = reading.nodes.abouts(self.node(reading, "dial"))
        self.assertEqual({name: said.get("past") for name, said in abouts.items()}, {"kept": None, "over": ("max",), "under": ("min",), "bend": ("max",), "goes": ("max",), "led": ("min", "max"), "still": None})
        self.assertEqual((abouts["over"]["min"], abouts["over"]["max"]), (0.0, 1.0))

    def test_what_a_person_gives_data_is_never_set_on_maya_s_own(self):
        """Bug, fixed 2026-12-29: a number a person gave a spot light as `ca` turned its cone, one given a
        mesh as `face` was lost: only the short names of what is common to every light were kept, and of
        long ones only what a conversion states of a transform or a shape. A setting's long name stays that
        setting, but what the statement of a light, or the reading of a material, says of it. Every other
        setting of a light rides by its own name, and one Maya has came home beside Maya's own."""
        for kind, free, kept in (
            ("mesh", ("castsShadows", "aiOpaque", "grip"), ("face", "outMesh", "worldMatrix", "csh")),
            ("transform", ("overrideColor", "overrideColorR", "ghosting"), ("drawOverride", "boundingBoxMinX", "rotateQuaternionX", "publishedNode")),
            ("light", ("grip", "decayRate", "dropoff", "penumbraAngle", "aiSamples", "aiSpread", "useRayTraceShadows", "shadColorR"), ("ca", "coneAngle", "dro", "intensity", "colorG", "aiExposure", "aiRadius", "aiAngle", "aiNormalize", "worldMatrix")),
            ("standardSurface", ("grip", "aiEnableMatte", "refractiveIndex"), ("outColor", "bc", "opacity", "emissionColorR", "color", "roughness")),
        ):
            with self.subTest(kind):
                self.assertEqual({name: ptk.MaNodes.own_name(name, kind) for name in (*free, *kept)}, {**{name: name for name in free}, **{name: f"{name}_" for name in kept}})

    def test_a_text_called_as_what_is_said_of_another_is_told_by_its_own_name(self):
        """Bug, fixed 2026-12-29: a text a person called `grip_description` beside a property `grip` was read
        as what is said of that one."""
        names = ("grip", "grip_description", "arm length", "arm length_description", "reach_description")
        said = {name: ptk.MaNodes.own_name(name, among=names) for name in names}
        self.assertEqual([*said.values()], ["grip", "grip_description_", "arm_length", "arm_length_description_", "reach_description"])
        self.assertEqual([ptk.MaNodes.own_label(attr, name if attr != name else "") for name, attr in said.items()], ["grip", "grip_description", "arm length", "arm length_description", "reach_description"])
        given = lambda nice, name: f'\taddAttr -ci true -sn "{name}" -ln "{name}" -nn "{nice}" -dt "string";\n\tsetAttr ".{name}" -type "string" "{nice}";\n'  # noqa: E731
        body = '\taddAttr -ci true -k true -sn "grip" -ln "grip" -at "double";\n\tsetAttr -k on ".grip" 1;\n' + given("grip_description", "grip_description_") + given("Told", "grip_description")
        reading = self.read('createNode transform -n "sun";\ncreateNode pointLight -n "sunShape" -p "sun";\n' + body)
        self.assertIn({"grip": 1.0, "grip_description": "grip_description"}, reading.lights()[0][ptk.LightTransfer.LIGHT]["attrs"].values())
        self.assertEqual(reading.text.about(reading.text.find("sunShape")[0], "grip")["description"], "Told")

    def test_what_a_set_was_given_is_told_apart_from_its_marks(self):
        reading = self.read(
            """
            createNode transform -n "ctl";
            createNode objectSet -n "controls_SET";
                setAttr ".ihi" 0;
                addAttr -ci true -sn "layerNo" -ln "layerNo" -at "long";
                setAttr -k on ".layerNo" 4;
                addAttr -ci true -sn "disableInRenders" -ln "disableInRenders" -at "bool";
                setAttr ".disableInRenders" yes;
            connectAttr "ctl.iog" "controls_SET.dsm" -na;
            """
        )
        self.assertEqual(reading.nodes.set_notes("controls_SET"), {"layerNo": 4})
        self.assertEqual(reading.nodes.set_switches("controls_SET"), {"disableInRenders": True})
        self.assertEqual(reading.nodes.set_notes("none"), {})

    def test_a_link_names_the_nodes_it_points_at(self):
        """2026-12-20: an added attribute of the kind ``message`` is a link from its node to
        another (a rig tool finds its parts by them), which the other app keeps as a pointer:
        the reader names what each points at, by its place where the link takes many. One
        that points at nothing is none; no link is a note (``notes``)."""
        reading = self.read(
            """
            createNode transform -n "rig";
                addAttr -s false -ci true -sn "rigEnd" -ln "rigEnd" -at "message";
                addAttr -s false -ci true -m -sn "rigParts" -ln "rigParts" -at "message";
                addAttr -s false -ci true -sn "rigSpare" -ln "rigSpare" -at "message";
                addAttr -s false -ci true -m -sn "rigNone" -ln "rigNone" -at "message";
                addAttr -ci true -sn "grip" -ln "grip" -at "double";
            createNode transform -n "ctl_a" -p "rig";
            createNode transform -n "ctl_b" -p "rig";
            createNode locator -n "ctl_bShape" -p "ctl_b";
            createNode multiplyDivide -n "gear";
            connectAttr "ctl_a.msg" "rig.rigEnd";
            connectAttr "ctl_b.msg" "rig.rigParts[3]";
            connectAttr "gear.msg" "rig.rigParts[1]";
            connectAttr "ctl_bShape.msg" "rig.rigParts" -na;
            """
        )
        nodes, rig = reading.nodes, self.node(reading, "rig")
        links = {name: (many, {at: node.name for at, node in to.items()}) for name, (many, to) in nodes.links(rig).items()}
        self.assertEqual(links, {"rigEnd": (False, {0: "ctl_a"}), "rigParts": (True, {1: "gear", 3: "ctl_b", 4: "ctl_bShape"}), "rigNone": (True, {})})
        self.assertEqual(nodes.notes(rig), {"grip": 0.0})
        self.assertEqual(nodes.links(self.node(reading, "ctl_a")), {})

    def test_what_a_shape_was_given_is_told_apart_from_its_nodes(self):
        """2026-12-20: an attribute added to the shape a node draws (its mesh, its camera, the
        first of its curves) is the shape's own, which the other app keeps on the object's
        data: it is told with ``drawn``, apart from what the node was given, and a further
        curve's beside it, by the name of its shape (``MaSeveralCurves``). A node that draws
        none of them (a locator's) has none."""
        reading = self.read(
            """
            createNode transform -n "pot";
                addAttr -ci true -sn "word" -ln "word" -dt "string";
                setAttr ".word" -type "string" "left";
            createNode mesh -n "potShape" -p "pot";
                addAttr -ci true -sn "glaze" -ln "glaze" -dt "string";
                setAttr ".glaze" -type "string" "blue";
            createNode transform -n "ring";
            createNode nurbsCurve -n "ringShape" -p "ring";
                setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 1 0 0;
                addAttr -ci true -sn "gauge" -ln "gauge" -at "long";
                setAttr ".gauge" 3;
            createNode nurbsCurve -n "ringShape2" -p "ring";
                setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 0 1 0;
                addAttr -ci true -sn "spare" -ln "spare" -at "long";
            createNode transform -n "mark";
            createNode locator -n "markShape" -p "mark";
                addAttr -ci true -sn "kind" -ln "kind" -at "long";
            """
        )
        nodes = reading.nodes
        pot, ring, mark = (self.node(reading, name) for name in ("pot", "ring", "mark"))
        self.assertEqual((nodes.notes(pot), nodes.notes(pot, drawn=True)), ({"word": "left"}, {"glaze": "blue"}))
        self.assertEqual((nodes.notes(ring), nodes.notes(ring, drawn=True)), ({}, {"gauge": 3, "curveNames": "ringShape ringShape2", "ringShape2_spare": 0}))
        self.assertEqual(nodes.notes(mark, drawn=True), {})

    #: A triangle skinned to two joints under ``rig``, its node made by ``{mesh}``.
    SKINNED = """
        createNode transform -n "bay";
        {skeleton}
        createNode joint -n "root" -p "rig";
        createNode joint -n "tip" -p "root";
            setAttr ".t" -type "double3" 10 0 0 ;
        {mesh}
        createNode mesh -n "hideShapeOrig" -p "hide";
            setAttr ".io" yes;
            setAttr -s 3 ".vt[0:2]"  0 0 0 10 0 0 20 0 0;
            setAttr -s 3 ".ed[0:2]"  0 1 0 1 2 0 2 0 0;
            setAttr ".fc[0]" -type "polyFaces" f 3 0 1 2 ;
        createNode mesh -n "hideShape" -p "hide";
        createNode skinCluster -n "skinCluster1";
            setAttr -s 3 ".wl";
            setAttr ".wl[0].w[0]"  1;
            setAttr ".wl[1].w[1]"  1;
            setAttr ".wl[2].w[1]"  1;
            setAttr -s 2 ".pm";
            setAttr ".pm[0]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1;
            setAttr ".pm[1]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 -10 0 0 1;
        createNode animCurveTL -n "bay_ty";
            setAttr -s 2 ".ktv[0:1]"  1 0 11 5;
        connectAttr "bay_ty.o" "bay.ty";
        connectAttr "root.wm" "skinCluster1.ma[0]";
        connectAttr "tip.wm" "skinCluster1.ma[1]";
        connectAttr "hideShapeOrig.w" "skinCluster1.ip[0].ig";
        connectAttr "hideShapeOrig.o" "skinCluster1.orggeom[0]";
        connectAttr "skinCluster1.og[0]" "hideShape.i";
        """
    UNDER_BAY = 'createNode transform -n "rig" -p "bay";'
    GEO = 'createNode transform -n "geo" -p "bay";\n    setAttr ".it" no;\n'

    def test_a_deformed_mesh_is_bent_in_its_first_place_alone(self):
        """2026-12-23: Maya draws a shape in each place it hangs in as its deformers leave it. A
        second place was told as skinned itself, so the other app bent it from there."""
        path = os.path.join(self.folder, "scene.ma")
        packed = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_instances.ma.gz")
        with gzip.open(packed) as held, open(path, "wb") as out:
            out.write(held.read())
        nodes = MaReading(path).nodes
        named = {uid: node.name for uid, node in nodes.nodes.items()}
        self.assertEqual({named[uid]: named[first] for uid, first in nodes.shows.items()}, {"armB": "arm", "ballB": "ball"})
        self.assertEqual([named[uid] for uid in nodes.skins], ["arm"])

    def test_a_group_that_takes_nothing_of_its_parent_rides_where_a_skin_alone_places_what_it_holds(self):
        """2026-12-19: a rig's geometry group has ``inheritsTransform`` off so its skinned
        meshes do not move twice. The other app's skin places a mesh against its armature,
        so there the group moves with the rig: it is told by its channels, like any group.
        It came back at the world, and its group keyed to stand still.

        2026-12-21: any other node that takes nothing of its parent is free
        (:attr:`MaPlaced.free`): told by its channels, which place it in the world, the other
        app holding it at its root with its parent named, as nothing there takes nothing of
        what it hangs under. It was told whole, off its world, and so moved with its parent."""
        hide = 'createNode transform -n "hide" -p "geo";'
        cases = {
            "a geometry group": (self.UNDER_BAY, self.GEO + hide, False),
            "one that also holds what no skin places": (
                self.UNDER_BAY,
                self.GEO + 'createNode transform -n "prop" -p "geo";\ncreateNode locator -n "propShape" -p "prop";\n' + hide,
                True,
            ),
            "one whose joints hang under nothing it ignores": ('createNode transform -n "rig";', self.GEO + hide, True),
            "one under a group of its own that is keyed": (
                self.UNDER_BAY,
                'createNode transform -n "mid" -p "bay";\ncreateNode animCurveTL -n "mid_tx";\n    setAttr -s 2 ".ktv[0:1]"  1 0 11 5;\n'
                'createNode transform -n "geo" -p "mid";\n    setAttr ".it" no;\n' + hide + '\nconnectAttr "mid_tx.o" "mid.tx";',
                True,
            ),
        }
        keyed = 'createNode animCurveTL -n "geo_tx";\n    setAttr -s 2 ".ktv[0:1]"  1 0 11 5;\n'
        cases["one whose own channel is keyed"] = (self.UNDER_BAY, keyed + self.GEO + hide + '\nconnectAttr "geo_tx.o" "geo.tx";', True)
        for name, (skeleton, mesh, composed) in cases.items():
            with self.subTest(name):
                reading = self.read(self.SKINNED.format(skeleton=skeleton, mesh=mesh))
                geo = reading.nodes.nodes[self.node(reading, "geo")]
                self.assertEqual((geo.composed, geo.rides, geo.free), (False, not composed, composed))
                self.assertTrue(reading.nodes.rides(self.node(reading, "geo")), "its channels place it in the world")

    def test_a_bound_joint_rests_in_its_own_still_frame(self):
        """2026-12-27: where a joint was bound was split into channels as if it hung straight in
        its parent, its still frame left out: a bone rested turned from its own channels, and
        what drove it came over as keys on the second trip."""
        body = self.SKINNED.format(skeleton='createNode transform -n "rig";', mesh='createNode transform -n "hide";')
        for old, new in (
            ('".t" -type "double3" 10 0 0 ;', '".t" -type "double3" 10 0 0 ;\nsetAttr ".opm" -type "matrix" 0 1 0 0 -1 0 0 0 0 0 1 0 2 0 0 1;'),
            ('1 0 0 0 0 1 0 0 0 0 1 0 -10 0 0 1;', "0 -1 0 0 1 0 0 0 0 0 1 0 -10 2 0 1;"),  # bound at (10, 0, 0) in that frame
        ):
            self.assertEqual(body.count(old), 1)
            body = body.replace(old, new)
        (rest,) = [node["rest"] for node in self.read(body).graph()["nodes"] if node["id"].endswith("/tip")]
        np.testing.assert_allclose(rest["translate"], (10, 0, 0), atol=1e-6)
        np.testing.assert_allclose(rest["rotate"], (0, 0, 0), atol=1e-6)

    def test_a_skin_with_numbers_of_its_own_stays_in_the_rig(self):
        """2026-12-29: a skin whose envelope or node state another app may play was no driver of
        its rig any more, as a node that holds a material's number is none: its joints rested
        otherwise than they were bound."""
        skeleton, mesh = 'createNode transform -n "rig";', 'createNode transform -n "hide";'
        keys = 'createNode animCurveTU -n "k";\n    setAttr -s 2 ".ktv[0:1]"  1 1 11 0;\nconnectAttr "k.o" "skinCluster1.{}";\n'
        for name, plays in {"still": "", "envelope": keys.format("en"), "node state": keys.format("nds")}.items():
            with self.subTest(name):
                graph = self.read(self.SKINNED.format(skeleton=skeleton, mesh=mesh) + plays).graph()
                self.assertEqual(graph["source"]["census"].get("skinCluster"), 1)
                self.assertEqual([record["op"] for record in graph["records"]], ["skin"])

    def test_a_node_in_a_still_frame_is_told_in_it_wherever_it_hangs(self):
        """2026-12-26: a node whose offset parent matrix is still, at the top of the file or
        taking nothing of its parent, was told whole: a key on every frame, and a joint moved
        with the parent it ignores. It counts from that frame where the other app has a like of
        it (a parent's inverse, a bone's rest); any other is told where it stands, the frame
        going with it (:meth:`MaNodes.frame`), a bone's that sizes or mirrors among them."""
        frames = {"turned": "0 0 -1 0 0 1 0 0 1 0 0 0 -11 -18 22 1", "sized": "2 0 0 0 0 1 0 0 0 0 1 0 3 0 0 1"}
        keyed = 'createNode animCurveTL -n "{0}_tx";\n    setAttr -s 2 ".ktv[0:1]"  1 0 11 5;\nconnectAttr "{0}_tx.o" "{0}.tx";\n'
        # (the frame, its kind, where it hangs, whether it is keyed): (told whole, counted from the frame, a root here)
        cases = {
            ("turned", "transform", "top", True): (False, True, True),
            ("turned", "transform", "top", False): (True, False, True),
            ("turned", "transform", "free", True): (False, True, True),
            ("turned", "transform", "under", False): (False, True, False),
            ("turned", "joint", "top", False): (False, True, True),
            ("turned", "joint", "free", True): (False, True, True),
            ("sized", "joint", "top", True): (True, False, True),
            ("sized", "joint", "free", False): (True, False, True),
            ("sized", "joint", "under", True): (True, False, False),
        }
        for (frame, kind, where, plays), (composed, within, root) in cases.items():
            with self.subTest(f"a {frame} {kind}, {where}, {'keyed' if plays else 'still'}"):
                under = "" if where == "top" else ' -p "bay"'
                reading = self.read(
                    RANGE
                    + 'createNode transform -n "bay";\n    setAttr ".t" -type "double3" 7 0 0 ;\n'
                    + f'createNode {kind} -n "held"{under};\n    setAttr ".opm" -type "matrix" {frames[frame]};\n'
                    + ('    setAttr ".it" no;\n' if where == "free" else "")
                    + (keyed.format("held") if plays else "")
                )
                nodes, uid, bay = reading.nodes, self.node(reading, "held"), self.node(reading, "bay")
                held, still = nodes.nodes[uid], np.reshape([float(v) for v in frames[frame].split()], (4, 4)).T
                self.assertEqual((held.composed, held.within is not None, held.parent is None), (composed, within, root))
                self.assertEqual(nodes.hangs_under(uid), None if where == "top" else bay, "the file's parent, whatever holds it here")
                np.testing.assert_allclose(nodes.frame(uid), still, atol=1e-9, err_msg="its frame goes with it either way")
                np.testing.assert_allclose(nodes.world(uid), (nodes.world(bay) if where == "under" else np.eye(4)) @ still, atol=1e-9)

    def test_a_shear_rides_its_node_by_name_with_its_keys(self):
        """2026-12-21: a sheared node was placed whole, off its world, and its shear was lost
        to what it draws. The other app has no shear: Maya's own attributes ride its node by
        name (:attr:`MaNodes.CARRIED`), keys too, and its channels place it as they do."""
        reading = self.read(
            RANGE
            + 'createNode transform -n "bent";\n    setAttr ".t" -type "double3" 1 2 3 ;\n    setAttr ".sh" -type "double3" 0.5 0 -0.25 ;\n'
            'createNode transform -n "plain";\n'
            'createNode animCurveTU -n "bent_shearXZ";\n    setAttr -s 2 ".ktv[0:1]"  1 0 11 1;\n'
            'connectAttr "bent_shearXZ.o" "bent.shxz";\n'
        )
        bent, plain = self.node(reading, "bent"), self.node(reading, "plain")
        nodes = reading.nodes
        self.assertFalse(nodes.nodes[bent].composed, "its channels place it")
        self.assertEqual(nodes.carried(bent), {"shearXY": 0.5, "shearXZ": 0.0, "shearYZ": -0.25})
        self.assertEqual(nodes.carried(plain), {})
        keyed = nodes.curves().get(bent, {}).get("shearXZ")
        self.assertIsNotNone(keyed, "its keys are read by its name")
        self.assertEqual([(k.time, k.value) for k in keyed[0].curve.keys][-1], (11.0, 1.0))

    POSE = """
        createNode dagPose -n "bindPose1";
            setAttr -s {count} ".wm";
        {stood}
            setAttr -s {count} ".m";
            setAttr -s {count} ".p";
            setAttr ".bp" yes;
        connectAttr "bindPose1.msg" "skinCluster1.bp";
        {wired}
        """

    def test_a_group_stood_where_the_bind_pose_says_what_its_joint_hung_under_stood(self):
        """2026-12-19: a group put over a skeleton after its skin was bound, then moved, was
        read as bound where it stands now. Each joint then rested off where it was bound,
        its channels no longer the file's, and the skinned mesh could not keep its place.
        The bind pose says what each joint hung under then: the world, or one of its own."""
        moved = 'createNode transform -n "rig";\n    setAttr ".t" -type "double3" 0 5 0 ;'
        hide = 'createNode transform -n "hide";'
        joints = 'connectAttr "root.msg" "bindPose1.m[0]";\nconnectAttr "tip.msg" "bindPose1.m[1]";\n'
        rows = '    setAttr ".wm[{}]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 {} 0 0 1;'
        cases = {
            "the world then": (
                "\n".join(rows.format(i, x) for i, x in enumerate((0, 10))),
                joints + 'connectAttr "bindPose1.w" "bindPose1.p[0]";\nconnectAttr "bindPose1.m[0]" "bindPose1.p[1]";',
                np.eye(4),
            ),
            "the group, where the pose has it": (
                "\n".join(rows.format(i, x) for i, x in enumerate((0, 10, 3))),
                joints + 'connectAttr "rig.msg" "bindPose1.m[2]";\nconnectAttr "bindPose1.w" "bindPose1.p[2]";\n'
                'connectAttr "bindPose1.m[2]" "bindPose1.p[0]";\nconnectAttr "bindPose1.m[0]" "bindPose1.p[1]";',
                np.array([[1, 0, 0, 3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "f8"),
            ),
        }
        for name, (stood, wired, want) in cases.items():
            with self.subTest(name):
                pose = self.POSE.format(count=stood.count("wm["), stood=stood, wired=wired)
                reading = self.read(self.SKINNED.format(skeleton=moved, mesh=hide) + pose)
                rig = self.node(reading, "rig")
                np.testing.assert_allclose(reading.nodes.bound(rig), want, atol=1e-9)
                np.testing.assert_allclose(reading.nodes.world(rig)[:3, 3], (0, 5, 0), atol=1e-9)
        with self.subTest("a pose of another time: over the group as it stood then"):
            # 2026-12-22: a hose's second skeleton, bound once its group had been carried away, rested
            # as far from its armature as the group had gone.
            stood = "\n".join(rows.format(i, x) for i, x in enumerate((0, 10, 3)))
            wired = cases["the group, where the pose has it"][1]
            later = self.POSE.format(count=2, stood="\n".join(rows.format(i, x) for i, x in enumerate((400, 402))), wired=(
                'connectAttr "rig.msg" "bindPose1.m[0]";\nconnectAttr "aim.msg" "bindPose1.m[1]";\n'
                'connectAttr "bindPose1.w" "bindPose1.p[0]";\nconnectAttr "bindPose1.m[0]" "bindPose1.p[1]";'
            )).replace("bindPose1", "bindPose2").replace('connectAttr "bindPose2.msg" "skinCluster1.bp";', "")
            aim = 'createNode joint -n "aim" -p "rig";\n    setAttr ".t" -type "double3" 2 0 0 ;\n'
            reading = self.read(self.SKINNED.format(skeleton=moved, mesh=aim + hide) + self.POSE.format(count=3, stood=stood, wired=wired) + later)
            np.testing.assert_allclose(reading.nodes.bound(self.node(reading, "rig"))[:3, 3], (3, 0, 0), atol=1e-9)
            np.testing.assert_allclose(reading.nodes.bound(self.node(reading, "aim"))[:3, 3], (5, 0, 0), atol=1e-9)
        with self.subTest("no pose: as it stands"):
            reading = self.read(self.SKINNED.format(skeleton=moved, mesh=hide))
            rig = self.node(reading, "rig")
            np.testing.assert_allclose(reading.nodes.bound(rig), reading.nodes.world(rig), atol=1e-9)

    def test_a_group_bound_moved_counts_its_translate_from_where_it_hung(self):
        """2026-12-19: a group that had been moved when a skin was bound to the joints
        under it rested there on its bone, so a bone's one rest stood for its translate and
        its pivot both, and one of the two came back as the other. Its translate counts
        from where it hung, turned as it was bound, about its pivot: a bone resting there
        has the translate as its location and the pivot as where it rests."""
        move = lambda x, y, z: np.array([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])  # noqa: E731
        quarter = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        hide = 'createNode transform -n "hide";'
        turned = '    setAttr ".t" -type "double3" 0 5 0 ;\n    setAttr ".r" -type "double3" 0 0 90 ;\n'
        pivot = '    setAttr ".rp" -type "double3" 3 0 0 ;\n    setAttr ".sp" -type "double3" 3 0 0 ;\n'
        top = 'createNode transform -n "top";\n    setAttr ".t" -type "double3" 1 2 3 ;\n    setAttr ".s" -type "double3" 2 2 2 ;\n'
        cases = {
            "moved and turned": ('createNode transform -n "rig";\n' + turned, quarter),
            "about a pivot": ('createNode transform -n "rig";\n' + turned + pivot, move(3, 0, 0) @ quarter @ move(-3, 0, 0)),
            # Its skin was bound at size 1, so the group over it was sized since (2026-12-22).
            "under a group": (top + 'createNode transform -n "rig" -p "top";\n' + turned + pivot, move(1, 2, 3) @ move(3, 0, 0) @ quarter @ move(-3, 0, 0)),
        }
        for name, (skeleton, want) in cases.items():
            with self.subTest(name):
                reading = self.read(self.SKINNED.format(skeleton=skeleton, mesh=hide))
                rig = self.node(reading, "rig")
                np.testing.assert_allclose(reading.nodes.unmoved(rig), want, atol=1e-9)
                self.assertFalse(np.allclose(reading.nodes.bound(rig), want))

    def test_a_joint_no_bind_names_stood_where_what_is_bound_under_it_says(self):
        """2026-12-19: a root joint that holds no weight (so no skin states where it was
        bound) and was moved and sized after the bind was read as bound where it stands
        now, at the size it has now. Its size then came back as 1, the joint under it
        restated, and that joint carried the root's move as a pose of its own. No joint is
        bound at a size the file does not state; and where the joint bound under it was
        bound somewhere else than its own translate puts it, the root has moved since."""
        hide = 'createNode transform -n "hide";'
        moved = 'createNode joint -n "rig";\n    setAttr ".t" -type "double3" 3 2 1 ;\n'
        turned = '    setAttr ".r" -type "double3" 10 40 -25 ;\n'
        sized = '    setAttr ".s" -type "double3" 1.5 1.5 1.5 ;\n'
        there = np.array([[1, 0, 0, 3], [0, 1, 0, 2], [0, 0, 1, 1], [0, 0, 0, 1.0]])
        bound_there = '".pm[0]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 -3 -2 -1 1', '".pm[1]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 -13 -2 -1 1'
        cases = {
            "moved, turned and sized since": (moved + turned + sized, None, np.eye(4)),
            "sized since": ('createNode joint -n "rig";\n' + sized, None, np.eye(4)),
            "where it stands, the joint under it turned since": (moved + sized, bound_there, there),
        }
        for name, (skeleton, binds, want) in cases.items():
            with self.subTest(name):
                body = self.SKINNED.format(skeleton=skeleton, mesh=hide)
                if binds:
                    body = body.replace('".pm[0]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1', binds[0])
                    body = body.replace('".pm[1]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 -10 0 0 1', binds[1])
                    body = body.replace('createNode joint -n "root" -p "rig";', 'createNode joint -n "root" -p "rig";\n    setAttr ".r" -type "double3" 0 0 45 ;')
                reading = self.read(body)
                np.testing.assert_allclose(reading.nodes.bound(self.node(reading, "rig")), want, atol=1e-9)

    def test_a_joint_no_bind_states_rests_at_its_orient(self):
        """2026-12-19: a joint with a rotate and no skin rested as it stood, so the rotate
        was folded into its rest and came back from the other app as its orient, its rotate
        zero. A joint turns from its orient: there it rests, and its rotate is its pose."""
        reading = self.read(
            """
            createNode joint -n "hip";
                setAttr ".jo" -type "double3" 0 0 30 ;
                setAttr ".r" -type "double3" 0 0 25 ;
                setAttr ".s" -type "double3" 2 2 2 ;
            createNode joint -n "knee" -p "hip";
                setAttr ".t" -type "double3" 10 0 0 ;
                setAttr ".r" -type "double3" 0 40 0 ;
            """
        )
        hip, knee = (self.node(reading, name) for name in ("hip", "knee"))
        def turn(z):
            return np.array([[np.cos(z), -np.sin(z), 0, 0], [np.sin(z), np.cos(z), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        np.testing.assert_allclose(reading.nodes.bound(hip), turn(np.radians(30)), atol=1e-9)
        rested = turn(np.radians(30)) @ np.array([[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        np.testing.assert_allclose(reading.nodes.bound(knee), rested, atol=1e-9)
        self.assertFalse(np.allclose(reading.nodes.world(hip), reading.nodes.bound(hip)))

    def test_a_node_is_measured_from_the_point_it_turns_about(self):
        """2026-12-19: a pivot crossed as part of a node's place, so a frozen mesh came back
        with its translate moved and no pivot. A node whose turn and size are about one
        point says so: what it holds is measured from there (its origin), and its place is
        its translate and how far that point stands from it (its offset)."""
        reading = self.read(
            """
            createNode transform -n "frozen";
                setAttr ".rp" -type "double3" 0 12.5 0 ;
                setAttr ".sp" -type "double3" 0 12.5 0 ;
            createNode transform -n "moved";
                setAttr ".rp" -type "double3" 5 0 0 ;
                setAttr ".rpt" -type "double3" 1 2 0 ;
                setAttr ".sp" -type "double3" 5 0 0 ;
            createNode transform -n "apart";
                setAttr ".rp" -type "double3" 5 0 0 ;
                setAttr ".sp" -type "double3" 2 0 0 ;
                setAttr ".spt" -type "double3" 3 0 0 ;
            createNode transform -n "split";
                setAttr ".rp" -type "double3" 5 0 0 ;
            createNode transform -n "sized";
                setAttr ".s" -type "double3" 2 4 1 ;
                setAttr ".spt" -type "double3" 0 1 0 ;
                setAttr ".rp" -type "double3" 5 0 0 ;
                setAttr ".sp" -type "double3" 1 1 0 ;
            createNode transform -n "grows";
                setAttr ".rp" -type "double3" 5 0 0 ;
            createNode animCurveTU -n "grows_scaleX";
                setAttr -s 2 ".ktv[0:1]"  1 1 10 2;
            connectAttr "grows_scaleX.o" "grows.sx";
            createNode transform -n "sheared";
                setAttr ".s" -type "double3" 2 -3 1 ;
                setAttr ".sh" -type "double3" 0.4 -0.2 0.1 ;
                setAttr ".ra" -type "double3" 0 0 30 ;
                setAttr ".rp" -type "double3" 5 0 0 ;
                setAttr ".sp" -type "double3" 0 5 0 ;
                setAttr ".spt" -type "double3" 0 1 0 ;
            createNode transform -n "slides";
                setAttr ".rp" -type "double3" 5 0 0 ;
                setAttr ".sp" -type "double3" 5 0 0 ;
            createNode animCurveTL -n "slides_rpx";
                setAttr -s 2 ".ktv[0:1]"  1 5 10 9;
            connectAttr "slides_rpx.o" "slides.rpx";
            createNode transform -n "lamp";
                setAttr ".rp" -type "double3" 5 0 0 ;
                setAttr ".sp" -type "double3" 5 0 0 ;
            createNode pointLight -n "lampShape" -p "lamp";
            createNode transform -n "plain";
            createNode joint -n "hip";
            """
        )
        nodes = reading.nodes
        found = {name: nodes.origin(self.node(reading, name)) for name in ("frozen", "moved", "apart", "split", "sized", "sheared", "slides", "lamp", "grows", "plain", "hip")}
        for name, (origin, offset) in (("frozen", ((0, 12.5, 0), (0, 12.5, 0))), ("moved", ((5, 0, 0), (6, 2, 0))), ("apart", ((2, 0, 0), (5, 0, 0)))):
            with self.subTest(name):
                np.testing.assert_allclose(found[name][0], origin, atol=1e-9)
                np.testing.assert_allclose(found[name][1], offset, atol=1e-9)
        # A turn about one point and a size about another are both about a third while the size
        # stands still, sheared or not; one that moves, a pivot that does, a light (which shines
        # from its node, wherever that turns about), and no pivot, none.
        for name in ("split", "sized", "sheared"):
            uid = self.node(reading, name)
            origin, offset = found[name]
            whole = np.array(reading.values.local(nodes.nodes[uid].node)).reshape(4, 4)
            np.testing.assert_allclose(((*origin, 1) @ whole)[:3], offset, atol=1e-9)
            np.testing.assert_allclose(offset, (5, 0, 0), atol=1e-9)
            self.assertEqual(nodes.apart(uid)["rotatePivot"], [5.0, 0.0, 0.0])
        without = ("slides", "lamp", "grows", "plain", "hip")
        self.assertEqual({name: found[name] for name in without}, dict.fromkeys(without))
        self.assertEqual([nodes.apart(self.node(reading, name)) for name in ("frozen", "apart", *without)], [{}] * 7)

    def test_a_point_a_node_turns_about_is_told_apart_from_what_it_holds(self):
        """Bugs, fixed 2026-12-27: a keyed pivot was read as it rested, its node up to 7 cm off; and of a node
        that turns about no one point there was no word of how far that is from what it holds."""
        reading = self.read(
            """
            createNode transform -n "box";
                setAttr ".r" -type "double3" 20 -30 40 ;
                setAttr ".ra" -type "double3" 0 0 30 ;
                setAttr ".s" -type "double3" 2 -3 0.5 ;
                setAttr ".rp" -type "double3" 5 0 1 ;
                setAttr ".rpt" -type "double3" 0.3 0.2 0.1 ;
                setAttr ".sp" -type "double3" 0 5 0 ;
                setAttr ".spt" -type "double3" 0 1 0 ;
            createNode transform -n "slides";
                setAttr ".rp" -type "double3" 5 0 0 ;
            createNode animCurveTL -n "slides_rpx";
                setAttr -s 2 ".ktv[0:1]"  1 5 10 9;
            connectAttr "slides_rpx.o" "slides.rpx";
            createNode transform -n "view";
            createNode camera -n "viewShape" -p "view";
            createNode transform -n "lamp";
            createNode spotLight -n "lampShape" -p "lamp";
            createNode transform -n "led";
            createNode orientConstraint -n "led_orientConstraint1" -p "led";
            connectAttr "led_orientConstraint1.crx" "led.rx";
            createNode transform -n "mixed";
            createNode pointConstraint -n "mixed_pointConstraint1" -p "mixed";
            createNode pairBlend -n "pairBlend1";
            connectAttr "mixed_pointConstraint1.ctx" "pairBlend1.itx2";
            connectAttr "pairBlend1.otx" "mixed.tx";
            """
        )
        nodes = reading.nodes
        uids = {name: self.node(reading, name) for name in ("box", "slides", "view", "lamp", "led", "mixed")}
        # Where a point of it stands: at its translate and the first, less the second as it is turned.
        box, center = uids["box"], np.array((1.0, 2.0, 3.0))
        about, off = nodes.hinged(nodes.pivots(box), nodes.setting(box, "scale"), center)
        turned = nodes.local(box, {"scale": np.ones((1, 3))})[0, :3, :3]
        np.testing.assert_allclose(nodes.setting(box, "translate") + about - turned @ off, (nodes.local(box) @ (*center, 1.0))[:3], atol=1e-9)
        # And back: about one point or about what it is measured from, whichever was moved the least.
        for pivots, size, at in ((((4, 0, 0), (0, 0, 0), (4, 0, 0), (0, 0, 0)), (2, 1, 3), (0, 0, 0)), (((4, 0, 0), (0, 0, 0), (1, 2, 0), (0, 0, 0)), (2, 1, 3), (1, 2, 0))):
            np.testing.assert_allclose(nodes.unhinged(*nodes.hinged(pivots, size, at), size, at), pivots, atol=1e-9)
        self.assertEqual({name for name, uid in uids.items() if nodes.frames_own(uid)}, {"view", "lamp"})
        self.assertEqual({name for name, uid in uids.items() if nodes.constrained(uid)}, {"led", "mixed"})
        moves = nodes.curves(next(iter(nodes.takes())))[uids["slides"]]
        self.assertEqual({name: sorted(axes) for name, axes in moves.items()}, {"rotatePivot": [0]})
        np.testing.assert_allclose(nodes.sampled(uids["slides"], moves, moves["rotatePivot"][0].times)["rotatePivot"][-1], (9, 0, 0), atol=1e-6)
        self.assertEqual(nodes.apart(box, lost=True), dict(zip(nodes.PIVOTS, ([5.0, 0.0, 1.0], [0.3, 0.2, 0.1], [0.0, 5.0, 0.0], [0.0, 1.0, 0.0]))))

    def test_a_point_a_sheared_node_holds_is_asked_for_where_it_is_drawn(self):
        """Bug, fixed 2026-12-27: a node's shear rides it by name, so what stands on it from another
        point than its own (a mesh another node draws too) stood off by what that shear moves it."""
        reading = self.read(
            """
            createNode transform -n "sheared";
                setAttr ".t" -type "double3" 1 2 3 ;
                setAttr ".r" -type "double3" 20 -30 40 ;
                setAttr ".s" -type "double3" 2 -3 0.5 ;
                setAttr ".sh" -type "double3" 0.4 -0.2 0.1 ;
                setAttr ".rp" -type "double3" 5 0 0 ;
                setAttr ".sp" -type "double3" 0 5 0 ;
            createNode transform -n "square";
                setAttr ".sp" -type "double3" 0 5 0 ;
            """
        )
        nodes, center = reading.nodes, (1.0, 2.0, 3.0)
        uid = self.node(reading, "sheared")
        whole = np.array(reading.values.local(nodes.nodes[uid].node)).reshape(4, 4)
        np.testing.assert_allclose((nodes.local(uid) @ (*nodes.leaned(uid, center), 1.0))[:3], ((*center, 1.0) @ whole)[:3], atol=1e-9)
        self.assertEqual(nodes.leaned(self.node(reading, "square"), center), center)

    def test_a_node_a_rig_places_keeps_the_point_it_turns_about(self):
        """A constraint writes a node's translate, and Maya turns the node about its pivot
        still: its place is read as that translate and the pivot, never the two as one."""
        reading = self.read(
            """
            createNode transform -n "lead";
                setAttr ".t" -type "double3" 3 0 0 ;
            createNode transform -n "box";
                setAttr ".r" -type "double3" 0 0 90 ;
                setAttr ".rp" -type "double3" 5 0 0 ;
                setAttr ".sp" -type "double3" 5 0 0 ;
            createNode pointConstraint -n "box_pointConstraint1" -p "box";
                addAttr -ci true -k true -sn "w0" -ln "leadW0" -dv 1 -min 0 -at "double";
                setAttr -k on ".w0";
            connectAttr "box_pointConstraint1.ctx" "box.tx";
            connectAttr "box_pointConstraint1.cty" "box.ty";
            connectAttr "box_pointConstraint1.ctz" "box.tz";
            connectAttr "box.rp" "box_pointConstraint1.crp";
            connectAttr "box.rpt" "box_pointConstraint1.crt";
            connectAttr "box.pim" "box_pointConstraint1.cpim";
            connectAttr "lead.t" "box_pointConstraint1.tg[0].tt";
            connectAttr "lead.rp" "box_pointConstraint1.tg[0].trp";
            connectAttr "lead.rpt" "box_pointConstraint1.tg[0].trt";
            connectAttr "lead.pm" "box_pointConstraint1.tg[0].tpm";
            connectAttr "box_pointConstraint1.w0" "box_pointConstraint1.tg[0].tw";
            """
        )
        nodes, box = reading.nodes, self.node(reading, "box")
        origin, offset = nodes.origin(box)
        np.testing.assert_allclose((origin, offset), ((5, 0, 0), (5, 0, 0)), atol=1e-9)
        # Its pivot stands on the lead: the translate the constraint writes is 3 - 5.
        np.testing.assert_allclose(nodes.setting(box, "translate"), (-2, 0, 0), atol=1e-9)
        np.testing.assert_allclose(nodes.local(box) @ (5, 0, 0, 1), (3, 0, 0, 1), atol=1e-9)
        np.testing.assert_allclose(nodes.local(box) @ (6, 0, 0, 1), (3, 1, 0, 1), atol=1e-9)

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

    def test_a_transform_drawing_curves_alone_is_a_curve_and_its_splines_are_read(self):
        reading = self.read(
            """
            createNode transform -n "ctrl";
            createNode nurbsCurve -n "ctrlShape" -p "ctrl";
                setAttr ".cc" -type "nurbsCurve"
                    3 1 0 no 3
                    6 0 0 0 1 1 1
                    4
                    0 0 0
                    1 0 0
                    2 1 0
                    3 1 0
                    ;
            createNode transform -n "spot";
            createNode locator -n "spotShape" -p "spot";
            """
        )
        ctrl, spot = (reading.nodes.nodes[self.node(reading, name)] for name in ("ctrl", "spot"))
        self.assertEqual((ctrl.kind, spot.kind), ("Curve", "Null"))
        ((name, curve),) = reading.nodes.splines(ctrl.uid)
        self.assertEqual((name, curve.degree, len(curve.points), curve.knots), ("ctrlShape", 3, 4, [0, 0, 0, 1, 1, 1]))
        self.assertEqual(reading.nodes.splines(spot.uid), [])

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

    def test_a_size_of_nothing_lands_as_the_least_that_is_told_there(self):
        """Bug, fixed 2026-12-30: an object of no size at all landed as small as Maya makes one, 1e-12, of which singles hold
        no inverse; what a constraint holds away from it is as far off in the size it lands with."""
        keys = {name: [f"{name}_s{axis}" for axis in axes] for name, axes in (("popped", "xyz"), ("flat", "x"), ("bone", "xyz"))}
        reading = self.read(
            """
            createNode transform -n "goal";
                setAttr ".t" -type "double3" 3 4 5 ;
            createNode transform -n "popped";
                setAttr ".t" -type "double3" 1 0 0 ;
            createNode transform -n "held" -p "popped";
                setAttr ".s" -type "double3" 2 2 2 ;
            createNode pointConstraint -n "held_point" -p "held";
                addAttr -ci true -k true -sn "w0" -ln "goalW0" -dv 1 -at "double";
            createNode transform -n "flat";
            createNode joint -n "bone";
            createNode script -n "sceneConfigurationScriptNode";
                setAttr ".b" -type "string" "playbackOptions -min 1 -max 5 -ast 1 -aet 5 ";
            connectAttr "held_point.ctx" "held.tx";
            connectAttr "held_point.cty" "held.ty";
            connectAttr "held_point.ctz" "held.tz";
            connectAttr "held.pim" "held_point.cpim";
            connectAttr "goal.t" "held_point.tg[0].tt";
            connectAttr "goal.pm" "held_point.tg[0].tpm";
            connectAttr "held_point.w0" "held_point.tg[0].tw";
            """
            + "".join(f'createNode animCurveTU -n "{curve}";\n    setAttr -s 2 ".ktv[0:1]"  1 1 5 0;\n' for curves in keys.values() for curve in curves)
            + "".join(f'connectAttr "{curve}.o" "{name}.{curve[-2:]}";\n' for name, curves in keys.items() for curve in curves)
        )
        nodes = reading.nodes
        at = {name: self.node(reading, name) for name in (*keys, "held")}
        nodes.play_solves([at["held"]])
        for name, least in (("popped", MaMatrix.LANDED), ("flat", 1e-12), ("bone", 1e-12)):
            with self.subTest(name):
                for channel in nodes.curves()[at[name]]["scale"].values():
                    self.assertEqual(channel.values.tolist(), [1.0, least])
        np.testing.assert_allclose([nodes.curves()[at["held"]]["translate"][axis].values[-1] * MaMatrix.LANDED for axis in range(3)], (2, 4, 5), rtol=1e-9)

    def test_a_scene_is_measured_at_a_frame_of_its_own_wherever_it_was_saved(self):
        """Bugs, fixed 2026-12-30: a character sized 0 as its file was saved stood its rig by where nothing under it stands, and lost it;
        and one file saved at two frames was measured at each, so what was told of it hung on where its person had left it."""
        keys = "".join(f'createNode animCurveTU -n "{name}_s{axis}";\n    setAttr -s 3 ".ktv[0:2]"  1 0 4 {at} 6 1;\n    setAttr -s 3 ".kot[0:2]"  5 5 5;\n    connectAttr "{name}_s{axis}.o" "{name}.s{axis}";\n' for name, at in (("late", 0), ("soon", 1)) for axis in "xyz")
        nodes = 'createNode transform -n "late";\ncreateNode transform -n "soon";\ncreateNode transform -n "never";\n    setAttr ".s" -type "double3" 0 0 0;\n'
        script = 'createNode script -n "sceneConfigurationScriptNode";\n    setAttr ".b" -type "string" "playbackOptions -min 1 -max 9 -ast 1 -aet 9 ";\n'
        still = nodes + 'createNode animCurveTL -n "late_tx";\n    setAttr -s 2 ".ktv[0:1]"  1 0 6 1;\nconnectAttr "late_tx.o" "late.tx";\n'
        # The first where each whose size plays has one, one that never has saying nothing; the first where none plays.
        for held, saved, stands in ((nodes + keys, 1, 6.0), (nodes + keys, 5, 6.0), (nodes + keys, 8, 6.0), (still, 1, 1.0), (still, 5.5, 1.0)):
            with self.subTest(saved, stands=stands):
                reading = self.read(held + script + f'select -ne :time1;\n    setAttr ".o" {saved};\n')
                self.assertEqual((reading.values.stands_at, reading.values.frame, reading.scene.time_setup()["frame_current"]), (stands, stands, float(saved)))

    def test_a_scene_is_measured_where_nothing_is_a_tenth_of_what_it_comes_to(self):
        """Bug, fixed 2026-12-30: a group keyed 0.001, or 0.00001, before it pops in was measured while that small, and the live rig under
        it baked: single precision holds nothing of a rig that size (measured: 0.22 degrees off at 0.001, none from a tenth on)."""
        script = 'createNode script -n "sceneConfigurationScriptNode";\n    setAttr ".b" -type "string" "playbackOptions -min 1 -max 20 -ast 1 -aet 20 ";\n'
        step, still = " 5 5 5 5", " 1 1 1 1"

        def keyed(name, keys, out):
            said = " ".join(f"{frame} {size}" for frame, size in keys.items())
            return f'createNode transform -n "{name}";\n' + "".join(
                f'createNode animCurveTU -n "{name}_s{axis}";\n    setAttr ".tan" 2;\n    setAttr -s {len(keys)} ".ktv[0:{len(keys) - 1}]"  {said};\n    setAttr -s {len(keys)} ".kot[0:{len(keys) - 1}]" {out[: 2 * len(keys)]};\n'
                f'connectAttr "{name}_s{axis}.o" "{name}.s{axis}";\n' for axis in "xyz"
            )

        cases = {
            "tiny, then whole": ({1: 1e-3, 4: 1e-3, 6: 1}, step, 6.0),
            "tinier": ({1: 1e-5, 4: 1e-5, 6: 1}, step, 6.0),
            "never more than tiny": ({1: 1e-3, 6: 1.1e-3}, still, 1.0),  # in a scene of another unit, say
            "breathing": ({1: 0.9, 6: 1.1, 12: 0.9}, still, 1.0),
            "growing slowly": ({1: 0.2, 20: 1}, still, 1.0),
            "growing out of nothing": ({1: 0, 20: 1}, still, 3.0),  # a tenth of it, on the way
            "gone at the end": ({1: 1, 12: 1, 20: 0}, still, 1.0),
            "turned over, through nothing": ({1: 1, 13: -1}, still, 1.0),
        }
        for case, (keys, out, stands) in cases.items():
            for saved in (1, 5.5, 10, 20):
                with self.subTest(case, saved=saved):
                    reading = self.read(keyed("pop", keys, out) + keyed("beside", {1: 1, 20: 1}, still) + script + f'select -ne :time1;\n    setAttr ".o" {saved};\n')
                    self.assertEqual((reading.values.stands_at, reading.scene.time_setup()["frame_current"]), (stands, float(saved)))

    def test_a_size_no_keys_say_is_looked_at_in_a_few_frames(self):
        """A long scene is not played through for limbs that stretch, and for what comes near nothing in one of the frames looked
        at till it has a size alone. Bug, fixed 2026-12-31: one such size had the whole scene played, twice a write."""
        asked, looks, measured = [], ptk.MaEval.LOOKS, ptk.MaEval.measured_at
        said = {
            "limb": lambda frame: (1.0 + frame / 1000,) * 3,
            "pops": lambda frame: (1.0 if frame > 300 else 1e-3,) * 3,
            "blinks": lambda frame: (float(500 <= frame < 520),) * 3,  # nothing in each of the frames looked at
            "flat": lambda frame: (1.0, 0.0, 1.0),
            "first": lambda frame: (float(frame < 400),) * 3,
            "last": lambda frame: (float(frame >= 400),) * 3,
        }

        def sizes(frame, those):
            asked.append((frame, tuple(those)))
            return [said[one](frame) for one in those]

        for those, stands, read in (
            (("limb",), 1.0, 0),
            (("limb", "pops"), 301.0, 301),
            (("first",), 1.0, 1),
            (("blinks",), 500.0, 500),
            (("flat", "pops"), 301.0, 1000),  # no frame tells that one axis is never any size
            (("first", "last", "pops"), 301.0, 1000),  # no frame has all three: the first with the most
        ):
            with self.subTest(those):
                del asked[:]
                self.assertEqual(measured((1, 1000), dict.fromkeys(those), sizes), stands)
                self.assertEqual((len(asked) - looks, asked[0][0], asked[looks - 1][0]), (read, 1.0, 1000.0))
                self.assertNotIn("limb", {one for _frame, held in asked[looks:] for one in held})
        del asked[:]
        self.assertEqual(measured((1, 1000), {"limb": [[1.0, 2.0], [], []], "still": [[], [], []]}, sizes), 1.0)  # its keys say it
        self.assertEqual(asked, [])
        self.assertEqual(measured((1, 1000), {"pops": [[1e-3, 1.0]] * 3}, sizes), 301.0)
        self.assertEqual([frame for frame, _those in asked], [float(frame) for frame in range(1, 302)])
        self.assertEqual((measured((3, 9)), measured((5, 5), {"limb": None}, sizes)), (3.0, 5.0))

    def test_a_size_that_goes_on_past_its_keys_is_looked_at_there(self):
        """Keyed 1 and 1.9, and on along a line before that: nothing where the scene begins. Bug, fixed 2026-12-31: its keys alone were
        looked at, and the scene measured there."""
        words = 'createNode transform -n "grows";\ncreateNode transform -n "goes";\ncreateNode animCurveTL -n "goes_tx";\n    setAttr -s 2 ".ktv[0:1]"  1 0 20 5;\nconnectAttr "goes_tx.o" "goes.tx";\n'
        curves = "".join(
            f'createNode animCurveTU -n "grows_s{axis}";\n    setAttr ".tan" 2;\n    setAttr -s 2 ".ktv[0:1]"  11 1 20 1.9;\n    setAttr ".pre" 1;\n'
            f'    setAttr -s 2 ".kit[0:1]"  1 2;\n    setAttr -s 2 ".kix[0:1]"  1 1;\n    setAttr -s 2 ".kiy[0:1]"  2.4 2.4;\nconnectAttr "grows_s{axis}.o" "grows.s{axis}";\n' for axis in "xyz"
        )
        for held, stands in ((words + curves, 3.0), (words + curves.replace('    setAttr ".pre" 1;\n', ""), 1.0)):
            with self.subTest(stands=stands):
                reading = self.read(held)
                self.assertEqual(reading.values.stands_at, stands, reading.values.three(reading.values.scene.find("grows")[0], "scale"))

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
        """Each node is told by its own path: two that share a name are each what they are."""
        reading = self.read(
            """
            createNode transform -n "group";
            createNode transform -n "mark" -p "group";
            createNode locator -n "markShape" -p "mark";
            createNode transform -n "other";
            createNode transform -n "mark" -p "other";
            """
        )
        kinds = self.by_path(reading, reading.nodes.node_type)
        self.assertEqual(kinds, {"|group": "group", "|group|mark": "locator", "|other": "group", "|other|mark": "group"})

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
        reading = self.read(
            """
            createNode transform -n "layered";
                setAttr ".ove" yes;
                setAttr ".ovv" no;
            createNode transform -n "under" -p "layered";
            createNode transform -n "off";
                setAttr ".v" no;
            """
        )
        self.assertEqual(set(self.by_path(reading, reading.nodes.undrawn)), {"|layered", "|layered|under"})

    def test_one_number_that_sets_two_lights_is_a_record_of_each(self):
        """Bug, fixed 2026-12-30: two lights, or two cameras, one number set alike were told as one, so
        the second stood still, or came as a key a frame, where the other played."""
        body = 'createNode transform -n "dial";\ncreateNode animCurveTL -n "dial_tx";\nsetAttr -s 2 ".ktv[0:1]" 1 1 10 2;\nconnectAttr "dial_tx.o" "dial.tx";\n'
        for name, kind, plug in (("lampA", "pointLight", "in"), ("lampB", "pointLight", "in"), ("camA", "camera", "fl"), ("camB", "camera", "fl")):
            body += f'createNode transform -n "{name}";\ncreateNode {kind} -n "{name}Shape" -p "{name}";\nconnectAttr "dial.tx" "{name}Shape.{plug}";\n'
        records = self.read(body).graph()["records"]
        self.assertEqual({record["target"].partition(".")[0] for record in records}, {"/lampA", "/lampB", "/camA", "/camB"}, records)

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

    def test_a_sky_dome_is_the_world_it_lights(self):
        """A sky dome is no light: it reads as the world (its image, its level, where its
        image's center faces), a hidden one as hidden, and one whose image is not there
        as none, said. Added: 2026-12-18"""
        sky = os.path.join(self.folder, "sky.exr").replace("\\", "/")
        open(sky, "wb").close()
        body = """
            createNode transform -n "dome";
                setAttr ".r" -type "double3" 0 90 0;
                setAttr ".v" %s;
            createNode aiSkyDomeLight -n "domeShape" -p "dome";
                setAttr ".intensity" 2;
                setAttr ".ai_exposure" 1;
            createNode file -n "sky_file";
                setAttr ".ftn" -type "string" "%s";
            connectAttr "sky_file.oc" "domeShape.sc";
            """
        reading = self.read(body % ("yes", sky))
        manifest, world = reading.manifest(), reading.world()
        self.assertEqual((world["name"], world["hdri"], world["axis_up"]), ("dome", sky, "Y"))
        self.assertAlmostEqual(world["strength"], 4.0)
        np.testing.assert_allclose(world["center"], (1.0, 0.0, 0.0), atol=1e-6)
        self.assertNotIn("hidden", world)
        self.assertNotIn(HandoffManifest.LIGHTS, manifest)
        self.assertEqual(reading.notices, [])
        self.assertTrue(self.read(body % ("no", sky)).world()["hidden"])
        gone = self.read(body % ("yes", sky.replace("sky.exr", "gone.exr")))
        self.assertEqual(gone.world(), {})
        self.assertEqual(len(gone.notices), 1)
        self.assertIn("gone.exr", gone.notices[0])

    def test_a_notice_is_said_once_however_often_it_is_read(self):
        """A reader asked again for what it cannot carry says it once."""
        body = """
            createNode transform -n "dome";
            createNode aiSkyDomeLight -n "domeShape" -p "dome";
            createNode file -n "sky_file";
                setAttr ".ftn" -type "string" "%s";
            connectAttr "sky_file.oc" "domeShape.sc";
            """
        reading = self.read(body % os.path.join(self.folder, "gone.exr").replace("\\", "/"))
        for _ in range(2):
            reading.world()
        self.assertEqual(len(reading.notices), 1)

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
        self.assertEqual(reading.apparatus("bake")[0], {})
        rig = reading.apparatus()[0]
        self.assertEqual(len(rig["graph"]["records"]), 1)
        # Maya's own name for it crosses as none, for the other app to give its own; another
        # crosses as itself, for that app to keep and give back.
        self.assertNotIn("name", rig["graph"]["records"][0])
        renamed = self.read(body.replace("box_pointConstraint1", "hold")).apparatus("rig")[0]
        self.assertEqual(renamed["graph"]["records"][0]["name"], "hold")
        self.assertIn("|lead", reading.apparatus("bake")[1])
        self.assertEqual(reading.apparatus("raw"), ({}, {}))

    def test_the_nodes_a_rig_reads_or_drives_are_named_by_their_paths(self):
        """What the other app needs to land as a rig's part (an armature's bone): every
        node a record reads or drives, whatever travels of the rig."""
        reading = self.read(
            """
            createNode transform -n "lead";
            createNode transform -n "box";
            createNode transform -n "idle";
            connectAttr "lead.rz" "box.rz";
            """
        )
        self.assertEqual(reading.rigged(), {"|lead", "|box"})
        self.assertEqual(self.read('createNode transform -n "idle";').rigged(), set())

    def test_a_rig_is_what_its_records_tie_together(self):
        """Each rig apart, as the nodes records reach through one another: what the other
        app holds as one armature (a control and the joints it moves)."""
        reading = self.read(
            """
            createNode transform -n "lead";
            createNode transform -n "box";
            createNode transform -n "lid";
            createNode transform -n "far";
            createNode transform -n "near";
            createNode transform -n "idle";
            connectAttr "lead.rz" "box.rz";
            connectAttr "box.tx" "lid.tx";
            connectAttr "far.rz" "near.rz";
            """
        )
        self.assertEqual(sorted(sorted(rig) for rig in reading.rigs()), [["|box", "|lead", "|lid"], ["|far", "|near"]])
        self.assertEqual(reading.rigged(), {"|lead", "|box", "|lid", "|far", "|near"})

    def test_a_rig_that_reads_a_node_it_carries_is_told_apart(self):
        """A rig lands as one rig's parts only where an app that places an object whole can
        hold it no other way: a record reads a node's own channel while the rig moves what
        that node hangs under (RIG_GRAPH_SCHEMA 15.26). Added: 2026-12-19"""
        reading = self.read(
            """
            createNode transform -n "grp";
            createNode transform -n "ctl" -p "grp";
            createNode transform -n "far";
            createNode transform -n "near";
            connectAttr "ctl.rz" "grp.rz";
            connectAttr "far.rz" "near.rz";
            """
        )
        self.assertEqual(len(reading.rigs()), 2)
        self.assertEqual([sorted(rig) for rig in reading.rigs(carried=True)], [["|grp", "|grp|ctl"]])

    def test_a_wire_onto_a_visibility_is_a_record(self):
        """A rig's switch that shows its controls (a settings node's flag wired to each
        control's visibility) is part of the rig, read as any wire is."""
        reading = self.read(
            """
            createNode transform -n "settings";
                addAttr -ci true -sn "controlsVis" -ln "controlsVis" -min 0 -max 1 -at "bool";
                setAttr -k on ".controlsVis" yes;
            createNode transform -n "ctrl";
            connectAttr "settings.controlsVis" "ctrl.v";
            """
        )
        (record,) = reading.graph()["records"]
        self.assertEqual((record["op"], record["target"]), ("linear", "/ctrl.visibility"))
        self.assertEqual(record["sources"], [{"plug": "/settings.controlsVis", "role": "a"}])

    def test_a_skin_is_named_as_its_node_where_a_person_named_it(self):
        """Bug/Fixed 2026-12-19: a curve's skin, which the other app holds in helpers of its own,
        came back as ``skinCluster1``: its record now names it, and names none where Maya
        made the name (``skinCluster3``), so each app's own default stands."""

        def named(skin):
            reading = self.read(
                f"""
                createNode transform -n "wire";
                createNode nurbsCurve -n "wireShape" -p "wire";
                    setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 0 1 0;
                createNode nurbsCurve -n "wireShapeOrig" -p "wire";
                    setAttr ".io" yes;
                    setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 0 1 0;
                createNode joint -n "bone";
                createNode skinCluster -n "{skin}";
                    setAttr -s 2 ".wl";
                    setAttr ".wl[0:1].w" 1 0 1 1 0 1;
                    setAttr ".pm[0]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1;
                connectAttr "wireShapeOrig.ws" "{skin}.ip[0].ig";
                connectAttr "wireShapeOrig.l" "{skin}.orggeom[0]";
                connectAttr "bone.wm" "{skin}.ma[0]";
                connectAttr "{skin}.og[0]" "wireShape.cr";
                """
            )
            (record,) = [r for r in reading.graph()["records"] if r["op"] == "skin"]
            return record.get("name", "")

        self.assertEqual(named("wire_skinCluster"), "wire_skinCluster")
        self.assertEqual(named("skinCluster3"), "")

    def test_a_skin_that_mixes_two_methods_says_how_much_of_each_a_point_takes(self):
        """Bug, fixed 2026-12-30: a curve bound by *Weight Blended* came without them, which no app could
        build, and stood still. Bound any other way they count for nothing, and are not said."""
        said = """
            createNode transform -n "wire";
            createNode nurbsCurve -n "wireShape" -p "wire";
                setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 0 1 0;
            createNode nurbsCurve -n "wireShapeOrig" -p "wire";
                setAttr ".io" yes;
                setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 0 1 0;
            createNode joint -n "bone";
            createNode skinCluster -n "skin";
                setAttr -s 2 ".wl";
                setAttr ".wl[0:1].w" 1 0 1 1 0 1;
                setAttr ".pm[0]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1;
                setAttr ".skm" 2;
                setAttr ".bw[1]" 0.25;
            connectAttr "wireShapeOrig.ws" "skin.ip[0].ig";
            connectAttr "wireShapeOrig.l" "skin.orggeom[0]";
            connectAttr "bone.wm" "skin.ma[0]";
            connectAttr "skin.og[0]" "wireShape.cr";
            """
        for how, method, blends in ((2, "weightBlended", [0.0, 0.25]), (1, "dualQuaternion", None), (0, "classicLinear", None)):
            (record,) = [r for r in self.read(said.replace('".skm" 2', f'".skm" {how}')).graph()["records"] if r["op"] == "skin"]
            self.assertEqual((record["params"]["method"], record["params"].get("blends")), (method, blends))

    def test_a_skin_ends_in_what_it_binds_though_another_deformer_bends_more(self):
        """Bug, fixed 2026-12-29: of a skinned mesh and a plain one under one cluster, a skin was recorded on
        the plain one too, which the log then said had failed."""
        shapes = "".join(f'createNode transform -n "{name}";\ncreateNode mesh -n "{name}Shape" -p "{name}";\n' for name in "ab")
        reading = self.read(
            shapes
            + """
            createNode joint -n "bone";
            createNode skinCluster -n "skin";
                setAttr ".pm[0]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1;
            createNode cluster -n "pull";
            connectAttr "bone.wm" "skin.ma[0]";
            connectAttr "skin.og[0]" "pull.ip[1].ig";
            connectAttr "pull.og[0]" "aShape.i";
            connectAttr "pull.og[1]" "bShape.i";
            """
        )
        self.assertEqual([record["target"]["id"] for record in reading.graph()["records"] if record["op"] == "skin"], ["/b"])

    def test_a_node_a_rig_reads_for_its_shape_is_no_part_of_it(self):
        """A path a rig follows is read for its curve, the geometry an app keeps as an
        object (a spline's path), never as a transform the rig moves."""
        reading = self.read(
            """
            createNode transform -n "way";
            createNode nurbsCurve -n "wayShape" -p "way";
                setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 10 0 0;
            createNode transform -n "car";
            createNode motionPath -n "ride";
                setAttr ".u" 0.5;
            connectAttr "wayShape.ws" "ride.gp";
            connectAttr "ride.ac" "car.t";
            """
        )
        self.assertEqual(reading.rigged(), {"|car"})

    def test_a_matrix_network_crosses_under_its_own_name(self):
        """A ``multMatrix`` placing a node is one record named as the network, its own name
        Maya's default crossing as none (the other app gives its own)."""
        body = """
            createNode transform -n "rig";
            createNode transform -n "lead";
            createNode transform -n "box" -p "rig";
            createNode mesh -n "boxShape" -p "box";
            createNode multMatrix -n "follow_MMX";
                setAttr -s 3 ".i";
                setAttr ".i[0]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 2 0 0 1;
            connectAttr "lead.wm" "follow_MMX.i[1]";
            connectAttr "rig.wim" "follow_MMX.i[2]";
            connectAttr "follow_MMX.o" "box.opm";
            """

        def record(text):
            (one,) = self.read(text).apparatus("rig")[0]["graph"]["records"]
            return one

        named = record(body)
        self.assertEqual((named["op"], named["target"]["channels"], named.get("name")), ("matrix", ["offset_parent"], "follow_MMX"))
        self.assertNotIn("name", record(body.replace("follow_MMX", "multMatrix3")))

    def test_a_node_a_matrix_moves_keeps_what_a_constraint_gives_it(self):
        """Bug, fixed 2026-12-23: a node its offset parent matrix moves, turned by a constraint as
        well, told the turn both make as its own, and the matrix then turned it once more."""
        reading = self.read(
            """
            createNode transform -n "lead";
                setAttr ".r" -type "double3" 0 0 90;
            createNode animCurveTA -n "lead_rx";
                setAttr -s 2 ".ktv[0:1]" 1 0 10 40;
            createNode transform -n "lift";
                setAttr ".r" -type "double3" 0 0 90;
            createNode transform -n "box";
            createNode mesh -n "boxShape" -p "box";
            createNode orientConstraint -n "held" -p "box";
            connectAttr "lead_rx.o" "lead.rx";
            connectAttr "lift.wm" "box.opm";
            connectAttr "lead.r" "held.tg[0].tr";
            connectAttr "lead.ro" "held.tg[0].tro";
            connectAttr "lead.pm" "held.tg[0].tpm";
            connectAttr "box.ro" "held.cro";
            connectAttr "box.pim" "held.cpim";
            connectAttr "held.crx" "box.rx";
            connectAttr "held.cry" "box.ry";
            connectAttr "held.crz" "box.rz";
            """
        )
        uid = self.node(reading, "box")
        own, solved = reading.nodes.curves()[uid]["rotate"], reading.nodes.solved_curves(uid)["rotate"]
        self.assertEqual([[round(v, 3) + 0.0 for v in (own[axis].curve.keys[0].value, own[axis].curve.keys[-1].value)] for axis in range(3)], [[0, 40], [0, 0], [0, 0]])
        self.assertEqual([round(solved[axis].curve.keys[-1].value, 3) + 0.0 for axis in range(3)], [40, 0, 90])  # with the matrix

    def test_a_still_mix_stands_over_the_keys_beneath_it(self):
        """Half of a turn held still by keys, half a constraint's that does not move. Bug, fixed 2026-12-29:
        left to the bake it played those keys alone, for no frame said another place."""
        reading = self.read(
            """
            createNode transform -n "lead";
                setAttr ".r" -type "double3" 0 0 90;
            createNode transform -n "box";
            createNode animCurveTA -n "box_rz";
                setAttr -s 2 ".ktv[0:1]" 1 30 10 30;
            createNode orientConstraint -n "held" -p "box";
            createNode pairBlend -n "mix";
                setAttr ".w" 0.5;
                setAttr ".ri" 1;
            connectAttr "lead.r" "held.tg[0].tr";
            connectAttr "lead.ro" "held.tg[0].tro";
            connectAttr "lead.pm" "held.tg[0].tpm";
            connectAttr "box.ro" "held.cro";
            connectAttr "box.pim" "held.cpim";
            connectAttr "box_rz.o" "mix.irz1";
            connectAttr "held.crx" "mix.irx2";
            connectAttr "held.cry" "mix.iry2";
            connectAttr "held.crz" "mix.irz2";
            connectAttr "mix.orx" "box.rx";
            connectAttr "mix.ory" "box.ry";
            connectAttr "mix.orz" "box.rz";
            """
        )
        uid = self.node(reading, "box")
        self.assertEqual([round(key.value, 6) for key in reading.nodes.curves()[uid]["rotate"][2].curve.keys], [30.0, 30.0])
        reading.nodes.play_solves([uid])
        self.assertEqual(reading.nodes.solved_curves(uid), {})
        self.assertNotIn("rotate", reading.nodes.curves().get(uid, {}), "nor where the rig is left out, and the node told by what it plays")

    def test_every_way_a_rig_reads_another_node_s_place_is_read(self):
        """Bugs: where a node stands in another's frame, a twist, a quaternion, a moved pivot
        and a matrix aim were each opaque, or read off by a pivot or an offset matrix, and the
        whole of each rig came baked. Each is a record; none is refused. Fixed: 2026-12-22

        The scene is the hosts' own trip suite's, which holds what each plays; here, what each says."""
        path = os.path.join(self.folder, "ma_place_reads.ma")
        with gzip.open(os.path.join(os.path.dirname(__file__), "fixtures", "ma_place_reads.ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        graph = MaReading(path).apparatus("rig")[0]["graph"]
        self.assertEqual([r for r in graph["records"] if r["op"] == "opaque"], [])
        said = {str(r["target"].get("id") if isinstance(r["target"], dict) else r["target"]): r for r in graph["records"]}

        def place(plug):
            (source,) = said[plug]["sources"]
            self.assertEqual(source["measure"], "place")
            return tuple(source.get(word) for word in ("id", "space", "part", "order"))

        self.assertEqual(place("/in_rotateZ.rotate.z"), ("/in_lead", "/in_space", "rz", "zxy"))
        self.assertEqual(place("/wo_scaleY.scale.y"), ("/wo_top/wo_kid", None, "sy", None))
        self.assertEqual(place("/twist_X.rotate.x"), ("/q_base/q_ctl", "/q_base", "ax", None))
        self.assertEqual(place("/raw_out.translate.y"), ("/q_base/q_ctl", "/q_base", "qx", None))
        self.assertEqual(place("/am_turn.rotate.x"), ("#am", None, "rx", "xyz"))
        exprs = {plug: r["params"]["expr"] for plug, r in said.items() if r["op"] == "matrix"}
        self.assertEqual(exprs["#am"], "aim(a, to=b, up_mode='aim', up=c)")
        self.assertEqual(exprs["/ax_offed"], "aim(a, on=0, to=b, up_mode='aim', up=c)")
        self.assertEqual(exprs["#ax_ikfk_mix"], "blend(a, b, c)")
        self.assertEqual(exprs["#ax_seen_mult"], "a * inverse(k0 * b)")  # its own offset matrix is in what it counts from
        self.assertEqual(said["/pv_far.translate.y"]["sources"][0]["measure"], "distance")
        self.assertEqual(exprs["#pv_lead_inMatrix1"], "k0 * a")  # from a point that is no pivot

    def _said_by(self, name):
        """The rig records of the fixture *name*, by what each sets."""
        path = os.path.join(self.folder, name + ".ma")
        with gzip.open(os.path.join(os.path.dirname(__file__), "fixtures", name + ".ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        records = MaReading(path).apparatus("rig")[0]["graph"]["records"]
        self.assertEqual([r for r in records if r["op"] == "opaque"], [])
        return {str(r["target"].get("id") if isinstance(r["target"], dict) else r["target"]): r for r in records}

    def test_what_the_scene_s_time_drives_reads_the_clock(self):
        """Bug: the time node was no source a record could name, so an expression over the frame,
        a wire from it and a driven key on it were opaque, and what each moved came baked.
        Every number is in frames, whatever unit it was typed in. Fixed: 2026-12-23"""
        said = self._said_by("ma_clock")
        clock = {"measure": "clock"}
        for plug, op, expr in (
            ("/typed.translate.x", "expr", "a * 0.1"),
            ("/typed.translate.z", "expr", "sin(a / 30)"),  # its seconds, at 30 a second
            ("/gate.visibility", "expr", "a % 10.0 < 5.0"),
            ("/ride.uValue", "expr", "a * 0.041666666666666664"),
            ("/swap/swap_pointConstraint1.lead_aW0", "expr", "1.0 - a * 0.041666666666666664"),
            ("/wired.translate.x", "linear", None),
            ("/ramped.translate.y", "curve", None),
        ):
            with self.subTest(plug):
                (source,) = said[plug]["sources"]
                self.assertEqual((said[plug]["op"], said[plug]["params"].get("expr")), (op, expr))
                self.assertEqual({word: value for word, value in source.items() if word != "role"}, clock)
        self.assertEqual([source.get("plug") or source.get("measure") for source in said["/mixed.translate.x"]["sources"]], ["/typed.translate.x", "clock"])
        self.assertEqual(said["/seconds.translate.y"]["params"]["expr"], "select(a > 5.0, 3.0, a * 0.2)")  # an ``if`` over its frame

    def test_a_number_of_a_constraint_s_own_is_a_plug_of_the_constraint(self):
        """Bug: a weight, a path's position or twist and a node's share, each driven, were told
        as a rig of a node beside it, and came home as one more. Fixed: 2026-12-23"""
        said = self._said_by("ma_driven_numbers")
        for plug, op in (
            ("/held/held_parentConstraint1.lead_aW0", "curve"),
            ("/rider_key_path.uValue", "curve"),
            ("/rider_mult_path.uValue", "linear"),
            ("/rider_twist_path.frontTwist", "linear"),
            ("/share.blendParent1", "curve"),
        ):
            with self.subTest(plug):
                self.assertEqual(said[plug]["op"], op)
        self.assertEqual(said["/rider_key"]["params"]["u"], {"plug": "/rider_key_path.uValue"})
        self.assertEqual(said["/rider_tkey"]["params"]["u"], {"plug": "/ctrl.along"})  # wired straight in: no record of its own
        self.assertNotIn("/rider_tkey_path.uValue", said)
        self.assertEqual(said["/share"]["params"]["blend"], {"plug": "/share.blendParent1"})

    def test_a_driven_key_says_how_it_goes_on_past_its_keys(self):
        """Each end of a driven curve says whether it holds its key or goes on along its
        tangent there; a curve keyed straight from key to key is ``linear``."""
        body = """
            createNode transform -n "lead";
            createNode transform -n "box";
            createNode mesh -n "boxShape" -p "box";
            createNode animCurveUL -n "box_translateX";
                setAttr ".tan" %d;
                setAttr ".pst" 1;
                setAttr -s 3 ".ktv[0:2]"  0 0 10 5 20 15;
            connectAttr "lead.ty" "box_translateX.i";
            connectAttr "box_translateX.o" "box.tx";
            """

        def params(tangents):
            (record,) = self.read(body % tangents).apparatus("rig")[0]["graph"]["records"]
            return record["params"]

        spline = params(9)  # a spline's last key goes on along its last span
        self.assertEqual((spline["interp"], spline.get("pre"), spline.get("post")), ("bezier", None, "linear"))
        straight = params(2)  # a straight key's tangent past the last key is flat: it holds
        self.assertEqual((straight["interp"], straight.get("pre"), straight.get("post")), ("linear", None, None))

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

    def test_what_a_node_only_holds_is_worked_out_whatever_the_node_is(self):
        """Bug, fixed 2026-12-30: an object keyed by way of an attribute of a node no other app has was
        said to stand still, as if that node had worked its number out."""
        made = """
            createNode transform -n "puppet";
            createNode transform -n "lead";
                addAttr -ci true -sn "by" -ln "by" -at "double" -k true;
            createNode animCurveTU -n "keys";
                setAttr -s 2 ".ktv[0:1]"  1 0 10 1;
            createNode noSuchNode -n "brain";
            createNode %s -n "sets";
                addAttr -ci true -sn "by" -ln "by" -at "%s" -k true;
                addAttr -ci true -sn "to" -ln "to" -at "double" -k true;
                addAttr -ci true -sn "at" -ln "at" -at "double3" -nc 3;
                addAttr -ci true -sn "atx" -ln "atX" -at "double" -p "at";
                addAttr -ci true -sn "aty" -ln "atY" -at "double" -p "at";
                addAttr -ci true -sn "atz" -ln "atZ" -at "double" -p "at";
                setAttr ".to" 3;
            connectAttr "lead.tx" "brain.input";
            connectAttr "brain.output" "sets.to";
            """
        moved = {"puppet": ("noSuchNode", ["translate"])}
        for name, kind, attribute, wires, stands in (
            ("rounded on the way", "network", "long", 'connectAttr "keys.o" "sets.by";\nconnectAttr "sets.by" "puppet.tx";', {}),
            ("a vector, a part of it fed", "network", "double", 'connectAttr "keys.o" "sets.aty";\nconnectAttr "sets.at" "puppet.t";', {}),
            ("by a node nobody knows", "noSuchOther", "double", 'connectAttr "keys.o" "sets.by";\nconnectAttr "sets.by" "puppet.tx";', {}),
            ("what sets it is not worked out", "network", "double", 'connectAttr "sets.to" "puppet.tx";', moved),
            ("nor is that of a part", "network", "double", 'connectAttr "brain.output" "sets.aty";\nconnectAttr "sets.at" "puppet.t";', moved),
            ("nor is that of a control's own", "network", "double", 'connectAttr "brain.output" "lead.by";\nconnectAttr "lead.by" "puppet.tx";', moved),
            ("by way of itself", "network", "double", 'connectAttr "sets.by" "sets.atx";\nconnectAttr "sets.atx" "sets.by";\nconnectAttr "sets.by" "puppet.tx";', {}),
        ):
            with self.subTest(name):
                text = self.read(made % (kind, attribute) + wires).text
                self.assertEqual({text.nodes[uid].name: held for uid, held in ptk.MaUnread(text, MaEval(text)).motion().items()}, stands)

    def test_what_stands_still_of_an_object_that_moves_is_named(self):
        """Bug, fixed 2026-12-30: one keyed on a channel, and moved on another by what only Maya works
        out, was said to stand still."""
        body = """
            createNode transform -n "puppet";
            createNode transform -n "whole";
            createNode noSuchNode -n "brain";
            createNode animCurveTL -n "keys";
                setAttr -s 2 ".ktv[0:1]"  1 0 10 1;
            connectAttr "whole.tx" "brain.input";
            connectAttr "keys.o" "puppet.tx";
            connectAttr "brain.up" "puppet.ty";
            connectAttr "brain.turn" "puppet.rz";
            connectAttr "brain.up" "whole.ty";
            """
        (said,) = self.read(body).unread()
        self.assertEqual(said.partition(":")[0], "2 objects (puppet in translateY and rotateZ, whole) stand still")

    def test_a_character_set_passes_on_what_it_holds_but_for_its_clips(self):
        """2026-12-23: the log said an object in a character set stands still, which plays by the
        keys that set passes on: only what its clips play does."""
        held = """
            createNode transform -n "box";
            createNode animCurveTL -n "slide";
                setAttr -s 2 ".ktv[0:1]"  1 0 11 5;
            createNode character -n "hero";
            connectAttr "hero.lv[3]" "box.tx";
            connectAttr "box.tx" "hero.dnsm[0]";
            """
        reading = self.read(held + 'connectAttr "slide.o" "hero.lv[3]";')
        behind = "1 node (hero) stays behind (a character set)."
        self.assertEqual(reading.unread(), [behind])
        said, also = self.read(held + 'createNode clipScheduler -n "clips";\nconnectAttr "clips.ce" "hero.cer";').unread()
        self.assertIn("box", said)
        self.assertEqual(also, behind)

    def test_a_number_read_whole_is_worked_out_where_its_parts_are(self):
        """The log said each joint of a spline IK that fits its curve stands still: how far two of
        the curve's places are apart sizes it, each read whole (``allCoordinates``)."""
        reading = self.read(
            """
            createNode transform -n "rail";
            createNode nurbsCurve -n "railShape" -p "rail";
                setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 10 0 0;
            createNode transform -n "box";
            createNode motionPath -n "start";
                setAttr ".fm" yes;
            createNode motionPath -n "end";
                setAttr ".fm" yes;
                setAttr ".u" 0.5;
            createNode distanceBetween -n "apart";
            connectAttr "railShape.ws" "start.gp";
            connectAttr "railShape.ws" "end.gp";
            connectAttr "start.ac" "apart.p1";
            connectAttr "end.ac" "apart.p2";
            connectAttr "apart.d" "box.sx";
            """
        )
        self.assertEqual(reading.unread(), [])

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

    def test_what_follows_from_itself_is_maya_s_to_work_out(self):
        """Two objects held each at where the other stands: Maya gives a place by the order it
        works them out in, and the file none. Two that aim at each other read no more than where
        each stands, which no aim moves. Fixed: 2026-12-24"""

        def held(kind, gives, on, by):
            name = f"{on}_{kind}"
            wires = "\n".join(f'connectAttr "{name}.c{gives}{axis}" "{on}.{gives}{axis}";' for axis in "xyz")
            return f"""
                createNode {kind}Constraint -n "{name}" -p "{on}";
                connectAttr "{by}.t" "{name}.tg[0].tt";
                connectAttr "{by}.pm" "{name}.tg[0].tpm";
                connectAttr "{on}.pim" "{name}.cpim";
                {wires}
                """

        two = """
            createNode transform -n "one";
                setAttr ".t" -type "double3" 1 0 0;
            createNode transform -n "two";
                setAttr ".t" -type "double3" 0 4 0;
            createNode transform -n "carried" -p "one";
            """
        for kind, gives, moved in (("point", "t", {"one": "a loop", "two": "a loop"}), ("aim", "r", {})):
            with self.subTest(kind):
                reading = self.read(two + held(kind, gives, "one", "two") + held(kind, gives, "two", "one"))
                unread = ptk.MaUnread(reading.text, reading.values)
                self.assertEqual({reading.text.nodes[uid].name: held for uid, (held, _channels) in unread.motion().items()}, moved)
                self.assertEqual([reading.values.loop(reading.text.find(name)[0]) for name in ("one", "two", "carried")], [bool(moved)] * 3)

    def test_a_skin_under_another_is_told(self):
        """The other app weighs a mesh to a joint once: the last skin lands, the one it
        goes on from does not, and is no loss in silence."""
        body = f"""
            createNode transform -n "twice";
            createNode mesh -n "twiceShape" -p "twice";
            createNode mesh -n "twiceShapeOrig" -p "twice";
                setAttr ".io" yes;
                {self.CUBE}
            createNode skinCluster -n "under";
                setAttr -s 3 ".wl";
            createNode skinCluster -n "over";
                setAttr -s 3 ".wl";
            createNode joint -n "bone";
            connectAttr "twiceShapeOrig.w" "under.ip[0].ig";
            connectAttr "bone.wm" "under.ma[0]";
            connectAttr "bone.wm" "over.ma[0]";
            connectAttr "%s.og[0]" "over.ip[0].ig";
            connectAttr "over.og[0]" "twiceShape.i";
            """
        reading = self.read(body.replace("%s", "under"))
        (said,) = ptk.MaUnread(reading.text, reading.values).sentences()
        self.assertIn("(twice)", said)
        self.assertIn("(skinCluster)", said)
        alone = self.read(body.replace('connectAttr "%s.og[0]"', 'connectAttr "twiceShapeOrig.w"'))
        self.assertEqual(ptk.MaUnread(alone.text, alone.values).sentences(), [])

    def test_a_curve_gives_a_keys_value_at_its_time_whatever_rounding_the_time_took(self):
        """A frame's time is worked out, and may stand a last digit off the key's: past the
        last key of one that cycles that is its start again, and before a step the value
        that step leaves."""
        kinds = [ptk.MaCurve.STEP, ptk.MaCurve.STEP]
        curve = ptk.MaCurve([1 / 24, 20 / 24], [0.0, 5.0], kinds, kinds, [None] * 2, [None] * 2, False, (3, 3))
        for near in (20 / 24, 20 / 24 * (1 + 4e-16), 20 / 24 * (1 - 4e-16)):
            self.assertEqual(curve.at(near), 5.0)
        self.assertEqual(curve.at(1 / 24 * (1 - 4e-16)), 0.0)
        self.assertEqual(curve.at(20.001 / 24), 0.0)
        self.assertEqual(curve.at(19.999 / 24), 0.0)

    def test_a_shape_nothing_states_is_named(self):
        """What lands as an empty object is told; what a file only holds for its history, a
        locator and what each has a conversion for (a light has its own words) are not."""
        reading = self.read(
            """
            createNode transform -n "sail";
            createNode nurbsSurface -n "sailShape" -p "sail";
            createNode transform -n "plan";
            createNode imagePlane -n "planShape" -p "plan";
            createNode transform -n "maker";
            createNode nurbsSurface -n "makerShape" -p "maker";
                setAttr ".io" yes;
            createNode transform -n "mark";
            createNode locator -n "markShape" -p "mark";
            createNode transform -n "glow";
            createNode aiMeshLight -n "glowShape" -p "glow";
            createNode transform -n "path";
            createNode nurbsCurve -n "pathShape" -p "path";
            """
        )
        said = ptk.MaUnread(reading.text, reading.values).sentences()
        self.assertEqual(said, ["2 objects (sail, plan) land empty: what it draws is left out (imagePlane, nurbsSurface)."])

    def test_what_a_person_made_and_no_app_is_told_of_is_named(self):
        """Bug: 2026-12-23: a clip, an asset or a render layer stayed behind unsaid.
        The layer Maya writes in every scene is the scene."""
        reading = self.read(
            """
            createNode renderLayer -n "defaultRenderLayer";
                setAttr ".g" yes;
            createNode renderLayer -n "beauty";
            createNode character -n "body";
            """
        )
        self.assertEqual(
            ptk.MaUnread(reading.text, reading.values).sentences(),
            ["2 nodes (beauty, body) stay behind (a character set, a render layer)."],
        )

    def test_a_notice_lists_some_of_what_it_is_about(self):
        """Bug, fixed 2026-12-30: a layer over a whole rig was told of by each of its channels, a page of them."""
        said = ptk.MaUnread.told({"Over": [f"c{at}.rotateX" for at in range(1, 10)]}, "layer stays", "layers stay", "behind")
        self.assertEqual(said, "1 layer (Over) stays behind (" + ", ".join(f"c{at}.rotateX" for at in range(1, 9)) + " and 1 more).")

    def test_a_joint_no_bone_rests_like_is_named(self):
        """Bugs, fixed 2026-12-30: a joint whose still offset parent matrix sizes, mirrors or skews it is
        keyed on each frame, and stands with no skew; nothing said so. Then one a constraint turns, or another's
        channel, was told of as keyed, which plays live, and one that only stands or is only sized as unskewed."""
        body = 'createNode joint -n "root";\ncreateNode transform -n "goal";\ncreateNode animCurveTA -n "swing";\n    setAttr -s 2 ".ktv[0:1]" 1 0 10 40;\n'
        body += 'createNode animCurveTA -n "holds";\n    setAttr -s 2 ".ktv[0:1]" 1 0 10 0;\nconnectAttr "swing.o" "goal.rz";\n'
        rows = {"skewed": "1 0 0 0 0.4 1 0 0 0 0 1 0 1 0 0 1", "sized": "2 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1", "mirrored": "-1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1", "moved": "1 0 0 0 0 1 0 0 0 0 1 0 0 2 0 1"}
        for name, matrix in rows.items():
            for still in ("", "_still"):
                body += f'createNode joint -n "{name}{still}" -p "root";\n    setAttr ".opm" -type "matrix" {matrix};\n'
            body += f'connectAttr "swing.o" "{name}.rz";\n'
        for name in ("driven", "held", "turned"):
            body += f'createNode joint -n "{name}" -p "root";\n    setAttr ".opm" -type "matrix" {rows["sized"]};\n'
        body += 'connectAttr "goal.rz" "driven.rz";\nconnectAttr "holds.o" "held.rz";\ncreateNode orientConstraint -n "turns" -p "turned";\n'
        for source, into in (("goal.r", "turns.tg[0].tr"), ("goal.pm", "turns.tg[0].tpm"), ("turned.pim", "turns.cpim"), ("turns.crx", "turned.rx"), ("turns.cry", "turned.ry"), ("turns.crz", "turned.rz")):
            body += f'connectAttr "{source}" "{into}";\n'
        why = "a bone rests by a move and a turn alone, where the offset parent matrix does more"
        told = [f"3 joints (skewed, sized, mirrored) play as a key a frame: {why} (mirrors, sizes, skews).", f"2 joints (skewed, skewed_still) stand unskewed: {why} (skews)."]
        self.assertEqual(self.read(body).unread(), told)

    def test_a_keyed_setting_of_a_characters_solver_is_named(self):
        """Bug, fixed 2026-12-30: it crossed as the number it held, unsaid; one whose keys hold it loses nothing."""
        body = 'createNode HIKProperty2State -n "solver";\n'
        for name, plug, last in (("moves", "leftKneeRoll", 1), ("holds", "rightKneeRoll", 0)):
            body += f'createNode animCurveTU -n "{name}";\n    setAttr -s 2 ".ktv[0:1]" 1 0 10 {last};\nconnectAttr "{name}.o" "solver.{plug}";\n'
        self.assertEqual(self.read(body).unread(), ["1 setting (solver.leftKneeRoll) stays at its number: the node it is on is Maya's alone (keyed)."])

    def test_the_cameras_a_file_renders_are_told(self):
        """Maya renders each camera left *Renderable*, its own views aside."""
        shot = 'createNode transform -n "{0}";\ncreateNode camera -n "{0}Shape" -p "{0}";\n    setAttr ".rnd" {1};\n'
        reading = self.read(shot.format("close", "yes") + shot.format("spare", "no"))
        self.assertEqual([node.name for node in reading.cameras()], ["close"])

    def test_hair_in_several_materials_is_named(self):
        """Another app's hair wears one material: strands of one node in two are told."""
        strand = 'createNode nurbsCurve -n "{0}" -p "{1}";\n    setAttr ".rcurve" yes;\nconnectAttr "{2}.oc" "{0}.ai_curve_shader";\n'
        strands = "".join(strand.format(*row) for row in (("a", "fur", "red"), ("b", "fur", "blue"), ("c", "tail", "red"), ("d", "tail", "red")))
        reading = self.read(
            'createNode transform -n "fur";\ncreateNode transform -n "tail";\ncreateNode lambert -n "red";\ncreateNode lambert -n "blue";\n' + strands
        )
        said = ptk.MaUnread(reading.text, reading.values).sentences()
        self.assertEqual(said, ["1 hair (fur) lands in the first material of its strands, the one a hair wears (blue, red)."])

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
        self.assertEqual(self.by_path(reading, reading.nodes.node_type), {"|over": "group", "|over|kid": "group"})

    def test_what_a_note_says_of_the_scene_is_no_part_of_the_reading(self):
        """The file is read as it stands, whatever an older release's document says beside
        it of its lights, its records, its materials or its nodes: with the notes and
        without them it is one scene."""
        lights = [{"name": "lamp", "type": "point"}]
        kept = {"arrivals": [{"app": "maya", "nodes": {"over": "0"}, "copy": {"format": "ma", "data": "eJ"}}]}
        named = [{"name": "told", "family": "pbr"}]
        said = {"lights": lights, "records": {"a": 1}, "materials": named, "native": kept, HandoffManifest.VERSIONS_KEY: {"native": 6}}
        reading = self.read(self.SENT, said=said)
        manifest = reading.manifest()
        self.assertEqual(dict(manifest), dict(self.read(self.SENT).manifest()))
        self.assertEqual(self.by_path(reading, reading.nodes.node_type)["|target"], "group")
        self.assertNotIn("native", manifest)

    def test_a_section_that_cannot_be_read_costs_itself_alone(self):
        reading = self.read('createNode transform -n "group";\n')
        reading.lights = lambda: 1 / 0
        reading.faults.strict = False  # as outside a run of tests
        with self.assertLogs(reading.logger, "WARNING"):
            manifest = reading.manifest()
        self.assertEqual(manifest[HandoffManifest.SCENE], reading.clock())
        self.assertNotIn(HandoffManifest.LIGHTS, manifest)


class TestApparatus(_Case):
    def test_apparatus_that_shares_a_short_name_with_content_is_not_listed(self):
        """A rig's apparatus is stripped by short name on the far side, so a control
        whose short name a content node shares is left off the list: the content node
        can never go with it. A control of its own name is listed."""
        reading = self.read(
            '''createNode transform -n "rig";
createNode transform -n "ctrl" -p "rig";
createNode nurbsCurve -n "ctrlShape" -p "|rig|ctrl";
createNode transform -n "other_ctrl" -p "rig";
createNode nurbsCurve -n "other_ctrlShape" -p "other_ctrl";
createNode transform -n "props";
createNode transform -n "ctrl" -p "props";
createNode mesh -n "ctrlShape" -p "|props|ctrl";
createNode controller -n "tag1";
createNode controller -n "tag2";
connectAttr "|rig|ctrl.message" "tag1.controllerObject";
connectAttr "other_ctrl.message" "tag2.controllerObject";
'''
        )
        kinds = reading.machinery()
        self.assertEqual(kinds.get("|rig|other_ctrl"), "control")
        self.assertEqual(kinds.get("|rig|ctrl"), "control", "a path tells it from the mesh of its name")
        self.assertNotIn("|props|ctrl", kinds)

    def test_where_the_rig_is_rebuilt_every_node_a_person_made_arrives(self):
        """Where the rig is rebuilt, the scene arrives whole (a node lands as the kind it
        is): only Maya's own constraint and IK nodes are named, which the other
        app holds as constraints of what they drive, never as objects. A control, a settings
        node, a helper the rig drives, a group of nothing else and what a solver feeds all
        arrive. A bake names them all. Named where no record read or keyed them, a joint
        that only ended an IK chain was gone from the scene that came back. Fixed: 2026-12-19"""
        reading = self.read(
            '''createNode transform -n "rig";
createNode transform -n "ctrls" -p "rig";
createNode transform -n "lead" -p "ctrls";
createNode nurbsCurve -n "leadShape" -p "lead";
createNode transform -n "settings" -p "ctrls";
    addAttr -ci true -k true -sn "follow" -ln "follow" -dv 1 -at "double";
createNode transform -n "helpers" -p "rig";
createNode transform -n "aim_loc" -p "helpers";
createNode locator -n "aim_locShape" -p "aim_loc";
createNode pointConstraint -n "aim_loc_pointConstraint1" -p "aim_loc";
    addAttr -ci true -k true -sn "w0" -ln "leadW0" -dv 1 -min 0 -at "double";
createNode transform -n "box";
createNode mesh -n "boxShape" -p "box";
createNode pointConstraint -n "box_pointConstraint1" -p "box";
    addAttr -ci true -k true -sn "w0" -ln "aim_locW0" -dv 1 -min 0 -at "double";
createNode animCurveTL -n "lead_tx";
    setAttr -s 2 ".ktv[0:1]"  1 0 11 10;
connectAttr "lead_tx.o" "lead.tx";
connectAttr "lead.t" "aim_loc_pointConstraint1.tg[0].tt";
connectAttr "lead.pm" "aim_loc_pointConstraint1.tg[0].tpm";
connectAttr "aim_loc_pointConstraint1.w0" "aim_loc_pointConstraint1.tg[0].tw";
connectAttr "aim_loc_pointConstraint1.ctx" "aim_loc.tx";
connectAttr "aim_loc_pointConstraint1.cty" "aim_loc.ty";
connectAttr "aim_loc_pointConstraint1.ctz" "aim_loc.tz";
connectAttr "aim_loc.t" "box_pointConstraint1.tg[0].tt";
connectAttr "aim_loc.pm" "box_pointConstraint1.tg[0].tpm";
connectAttr "settings.follow" "box_pointConstraint1.w0";
connectAttr "box_pointConstraint1.w0" "box_pointConstraint1.tg[0].tw";
connectAttr "box_pointConstraint1.ctx" "box.tx";
connectAttr "box_pointConstraint1.cty" "box.ty";
connectAttr "box_pointConstraint1.ctz" "box.tz";
createNode transform -n "solved" -p "rig";
createNode geometryConstraint -n "solved_geometryConstraint1" -p "solved";
createNode transform -n "foot" -p "solved";
createNode nurbsCurve -n "footShape" -p "foot";
createNode animCurveTL -n "foot_tx";
    setAttr -s 2 ".ktv[0:1]"  1 0 11 10;
connectAttr "foot_tx.o" "foot.tx";
connectAttr "solved_geometryConstraint1.ctx" "solved.tx";
connectAttr "solved_geometryConstraint1.cty" "solved.ty";
connectAttr "solved_geometryConstraint1.ctz" "solved.tz";
createNode HIKState2Effector -n "state";
createNode transform -n "wrist" -p "foot";
createNode locator -n "wristShape" -p "wrist";
createNode animCurveTL -n "wrist_tx";
    setAttr -s 2 ".ktv[0:1]"  1 0 11 10;
connectAttr "wrist_tx.o" "wrist.tx";
connectAttr "state.LeftWristEffectorGXM[0]" "wrist.opm";
'''
        )
        baked = reading.apparatus("bake")[1]
        self.assertLessEqual({"|rig", "|rig|ctrls", "|rig|ctrls|lead", "|rig|ctrls|settings", "|rig|helpers|aim_loc"}, set(baked))
        self.assertIn("|rig|solved|foot|wrist", baked)
        rebuilt = reading.apparatus("rig")[1]
        self.assertEqual(
            rebuilt,
            {
                "|rig|helpers|aim_loc|aim_loc_pointConstraint1": "constraint",
                "|box|box_pointConstraint1": "constraint",
                "|rig|solved|solved_geometryConstraint1": "constraint",
            },
        )

    def test_where_the_rig_is_rebuilt_a_chain_s_end_joint_arrives(self):
        reading = self.read(
            '''createNode transform -n "rig";
createNode joint -n "hip" -p "rig";
createNode joint -n "knee" -p "hip";
    setAttr ".t" -type "double3" 0 -5 1;
createNode joint -n "foot" -p "knee";
    setAttr ".t" -type "double3" 0 -5 -1;
createNode ikEffector -n "effector1" -p "knee";
createNode ikHandle -n "leg_IK" -p "rig";
createNode ikRPsolver -n "ikRPsolver";
connectAttr "hip.msg" "leg_IK.hsj";
connectAttr "effector1.hp" "leg_IK.hee";
connectAttr "ikRPsolver.msg" "leg_IK.hsv";
connectAttr "foot.tx" "effector1.tx";
connectAttr "foot.ty" "effector1.ty";
connectAttr "foot.tz" "effector1.tz";
'''
        )
        rebuilt = reading.apparatus("rig")[1]
        # The handle is the IK's goal, a node of the scene as any a person moves: it arrives.
        self.assertEqual(rebuilt, {"|rig|hip|knee|effector1": "ik"})
        self.assertIn("|rig|leg_IK", reading.apparatus("bake")[1])
        self.assertIn("|rig|hip|knee|foot", reading.apparatus("bake")[1])

    def test_a_solver_gives_a_joint_its_turn_and_no_place(self):
        """Maya's solvers turn the joints of a chain; none moves one along its parent (a
        spline's first joint alone is stood, on its curve). So a chain plays by its turns:
        each joint's place read as played too came back as keys that never change, on
        every bone of a chain made in the other app. Fixed: 2026-12-19"""
        reading = self.read(
            '''createNode transform -n "rig";
createNode joint -n "hip" -p "rig";
createNode joint -n "knee" -p "hip";
    setAttr ".t" -type "double3" 0 -5 1;
createNode joint -n "foot" -p "knee";
    setAttr ".t" -type "double3" 0 -5 -1;
createNode ikEffector -n "effector1" -p "knee";
createNode ikHandle -n "leg_IK" -p "rig";
    setAttr ".t" -type "double3" 0 -10 0;
createNode ikRPsolver -n "ikRPsolver";
createNode animCurveTL -n "leg_IK_ty";
    setAttr -s 2 ".ktv[0:1]"  1 -10 11 -6;
connectAttr "leg_IK_ty.o" "leg_IK.ty";
connectAttr "hip.msg" "leg_IK.hsj";
connectAttr "effector1.hp" "leg_IK.hee";
connectAttr "ikRPsolver.msg" "leg_IK.hsv";
connectAttr "foot.tx" "effector1.tx";
connectAttr "foot.ty" "effector1.ty";
connectAttr "foot.tz" "effector1.tz";
'''
        )
        played = reading.nodes.curves()
        moved = {name: sorted(played.get(self.node(reading, name), {})) for name in ("hip", "knee", "foot")}
        self.assertEqual(moved, {"hip": ["rotate"], "knee": ["rotate"], "foot": []})

    def test_a_keyed_joint_under_a_solve_plays_the_solve_where_no_rig_is_built(self):
        """Where its rig is rebuilt, a joint keyed under a solve holds its keys, which the
        solve lies over; baked or raw, nothing solves it, so it is told by what the solve
        plays. It stood on its own keys, off by the whole solve. Fixed: 2026-12-21"""
        text = '''createNode transform -n "rig";
createNode joint -n "hip" -p "rig";
    setAttr ".t" -type "double3" 0 10 0;
createNode joint -n "knee" -p "hip";
    setAttr ".t" -type "double3" 0 -5 1;
createNode joint -n "foot" -p "knee";
    setAttr ".t" -type "double3" 0 -5 -1;
createNode ikEffector -n "effector1" -p "knee";
createNode ikHandle -n "leg_IK" -p "rig";
createNode ikRPsolver -n "ikRPsolver";
createNode animCurveTL -n "leg_IK_ty";
    setAttr -s 2 ".ktv[0:1]"  1 0 11 4;
createNode animCurveTA -n "hip_rx";
    setAttr -s 2 ".ktv[0:1]"  1 7 11 7;
connectAttr "leg_IK_ty.o" "leg_IK.ty";
connectAttr "hip_rx.o" "hip.rx";
connectAttr "hip.msg" "leg_IK.hsj";
connectAttr "effector1.hp" "leg_IK.hee";
connectAttr "ikRPsolver.msg" "leg_IK.hsv";
connectAttr "foot.tx" "effector1.tx";
connectAttr "foot.ty" "effector1.ty";
connectAttr "foot.tz" "effector1.tz";
'''

        def turn(mode):
            reading = self.read(text)
            reading.apparatus(mode)
            hip = self.node(reading, "hip")
            keys = reading.nodes.curves()[hip]["rotate"][0].curve.keys
            return [key.value for key in keys], reading.nodes.solved_curves(hip)["rotate"][0].curve.keys

        held, plays = turn("rig")
        self.assertEqual(held, [7.0, 7.0])
        self.assertGreater(abs(plays[-1].value - plays[0].value), 10.0)
        for mode in ("bake", "raw"):
            with self.subTest(mode=mode):
                self.assertEqual(turn(mode)[0], [key.value for key in plays])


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

    def test_keys_that_wait_widen_no_range(self):
        """Bug, fixed 2026-12-27: a curve set aside (held by its message alone) and one that waits
        in the Time Editor's bin play nothing, and each stretched what is sampled to its own keys."""
        aside = """
        createNode animCurveTL -n "aside";
            setAttr -s 2 ".ktv[0:1]"  9000 1 9010 2;
        createNode network -n "stash";
            addAttr -ci true -m -sn "kept" -ln "kept" -at "message";
        createNode animCurveTL -n "waits";
            setAttr -s 2 ".ktv[0:1]"  5000 1 5010 2;
        createNode timeEditorAnimSource -n "bin";
        connectAttr "aside.msg" "stash.kept[0]";
        connectAttr "waits.o" "bin.an[0].as";
        """
        own, held = self.read(self.BODY), self.read(self.BODY + aside)
        self.assertEqual(held.scene.span(), own.scene.span())

    def test_what_a_time_warp_is_keyed_at_beyond_the_range_plays_there(self):
        """Bug, fixed 2026-12-29: the warp's own keys, which the clock reads by a plug no other curve is read
        by, widened no range: what it plays past the end the file gives stood still there."""
        warp = """
        createNode animCurveTT -n "warp";
            setAttr -s 2 ".ktv[0:1]"  0 0 90 48;
        connectAttr "warp.a" ":time1.twir";
        select -ne :time1;
            setAttr ".etw" yes;
        """
        self.assertEqual(self.read(self.BODY + warp).scene.span(), (0.0, 90.0))
        self.assertEqual(self.read(self.BODY + warp.replace("yes", "no")).scene.span(), (0.0, 48.0))

    def test_what_is_keyed_beyond_the_range_plays_there(self):
        """Bug, fixed 2026-12-26: a person narrows the range to work on a part, and what no curve of
        its own plays was read in it alone: it stood still where the keys behind it play on."""
        body = self.BODY.replace("-ast 0 -aet 48", "-ast 12 -aet 24") + """
        createNode transform -n "twice";
        createNode multiplyDivide -n "times";
            setAttr ".i2" -type "float3" 2 1 1 ;
        connectAttr "top_tx.o" "times.i1x";
        connectAttr "times.ox" "twice.tx";
        createNode animCurveTL -n "parked";
            setAttr -s 2 ".ktv[0:1]"  0 0 900 5;
        createNode animCurveUL -n "driven";
            setAttr -s 2 ".ktv[0:1]"  0 0 900 5;
        connectAttr "top_fr.o" "driven.i";
        connectAttr "driven.o" "twice.tz";
        """
        reading = self.read(body)
        self.assertEqual(reading.scene.span(), (0.0, 48.0))
        self.assertEqual({k: reading.clock()[k] for k in ("anim_start", "anim_end")}, {"anim_start": 12.0, "anim_end": 24.0})
        reading.apparatus("bake")
        own, twice = (reading.nodes.curves()[self.node(reading, name)]["translate"][0] for name in ("top", "twice"))
        at = np.linspace(0.0, 48.0, 49)
        np.testing.assert_allclose(twice.sample(at), 2 * own.sample(at), atol=1e-6)

    def test_a_rig_is_checked_all_along_where_its_keys_are(self):
        """Bug, fixed 2026-12-27: keys far outside the range were met at one end alone, for the
        frames a rig is checked at parted the whole way from the range to them. What lands is
        measured at the first of them, wherever the file stood as it was saved (at 0, here)."""
        reading = self.read('''
        createNode transform -n "lead";
        createNode transform -n "led";
        createNode parentConstraint -n "held" -p "led";
        createNode animCurveTL -n "lead_tx";
            setAttr -s 2 ".ktv[0:1]"  4758 0 4768 5;
        createNode script -n "sceneConfigurationScriptNode";
            setAttr ".b" -type "string" "playbackOptions -min 1 -max 24 -ast 1 -aet 24 ";
        connectAttr "lead_tx.o" "lead.tx";
        connectAttr "lead.t" "held.tg[0].tt";
        connectAttr "lead.pm" "held.tg[0].tpm";
        connectAttr "lead.r" "held.tg[0].tr";
        connectAttr "held.ct" "led.t";
        connectAttr "held.cr" "led.r";
        ''')
        rig = reading.rig()
        (samples,) = rig["verify_samples"].values()
        self.assertEqual(rig["verify_stood"], 1.0)
        self.assertEqual(sorted(map(float, samples)), [1.0, 7.0, 12.0, 18.0, 24.0, 4758.0, 4760.0, 4763.0, 4766.0, 4768.0])

    def test_an_expression_still_reads_its_own_frame(self):
        for fps, frame in ((None, 24.0), (12, 12.0)):
            reading = self.read(self.BODY, fps=fps)
            reading.values.go(frame)
            self.assertAlmostEqual(reading.values.number(reading.text.find("by_hand")[0], "translateX"), 49.0)

    def test_a_scene_with_no_shot_tells_its_keys_on_its_own_rate(self):
        section = self.read("currentUnit -l centimeter -a degree -t ntsc;" + self.BODY).records()["shots"]
        self.assertEqual(section["store"]["scene_fps"], 30.0)

    def test_a_length_is_told_in_centimeters_whatever_the_file_counts_in(self):
        """Each unit a file may be in (``MaEval.TOLD``)."""
        for word, centimeters in MaEval.LENGTHS.items():
            with self.subTest(unit=word):
                said = HEAD.replace("centimeter", word) + 'createNode transform -n "far";\n\tsetAttr ".tx" 1;\n'
                scene = MaTextScene(ptk.MaText.parse(said.encode()))
                (far,) = scene.named("far")
                self.assertEqual((scene.get(far, "translateX"), scene.world(far)[12]), (centimeters, centimeters))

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


class TestStanding(_Case):
    """What a rig plays of a node stands there till its record falls (``MaNodes.standing``)."""

    BODY = (
        RANGE
        + """
        createNode transform -n "lead";
        createNode transform -n "led";
            addAttr -ci true -k true -sn "fk" -ln "fk" -at "double";
        createNode transform -n "next";
        createNode pointConstraint -n "held" -p "led";
        createNode pointConstraint -n "held_too" -p "next";
        createNode multiplyDivide -n "half";
            setAttr ".i2" -type "float3" 0.5 1 1 ;
        createNode animCurveTL -n "lead_tx";
            setAttr -s 2 ".ktv[0:1]"  1 0 11 10;
        connectAttr "lead_tx.o" "lead.tx";
        connectAttr "lead.t" "held.tg[0].tt";
        connectAttr "lead.pm" "held.tg[0].tpm";
        connectAttr "held.ct" "led.t";
        connectAttr "led.t" "held_too.tg[0].tt";
        connectAttr "led.pm" "held_too.tg[0].tpm";
        connectAttr "held_too.ct" "next.t";
        connectAttr "lead.tx" "half.i1x";
        connectAttr "half.ox" "led.fk";
        """
    )

    def landed(self, rig_mode="rig"):
        """The scene read as a landing asks for it, the frames it went to since, and its nodes."""
        reading = self.read(self.BODY)
        gone, go, rig = [], reading.values.go, reading._rig_reading().section
        reading._rig_reading().section = lambda *args: (rig(*args), gone.clear())[0]  # where the rig stands is looked at apart
        reading.values.go = lambda frame: (gone.append(frame), go(frame))[1]
        rig, _machinery = reading.apparatus(rig_mode)
        return reading, rig, gone, *(self.node(reading, name) for name in ("led", "next"))

    def test_what_a_rig_plays_is_worked_out_on_no_frame(self):
        """Bug, fixed 2026-12-27: each channel a rig drives was sampled on every frame, for keys
        the build deleted once its record stood."""
        reading, rig, gone, led, follows = self.landed()
        self.assertTrue(rig["graph"]["records"])
        self.assertEqual([frame for frame in gone if frame != reading.values.saved_frame], [])
        self.assertEqual(reading.nodes.standing, {led: {"translate": {0, 1, 2}, "fk": {0}}, follows: {"translate": {0, 1, 2}}})
        self.assertEqual({uid for uid in reading.nodes.curves()}, {self.node(reading, "lead")})
        self.assertEqual(sorted(reading.nodes.played_by_rig(led)), ["fk", "translate"])

    def test_what_fell_is_worked_out_together_and_nothing_else(self):
        """Added: 2026-12-27"""
        reading, _rig, gone, led, follows = self.landed()
        gone.clear()
        self.assertEqual(reading.nodes.play_solves([led], ["/led.fk"]), {led: {"translate", "rotate", "scale", "fk"}})
        self.assertEqual(sorted(set(gone)), [float(frame) for frame in range(1, 12)], "each it plays on")
        self.assertLessEqual(len(gone), 12, "each frame once")
        self.assertEqual(reading.nodes.standing, {follows: {"translate": {0, 1, 2}}}, "what follows it stays the rig's")
        played = reading.nodes.curves()[led]
        self.assertEqual([played["translate"][0].curve.evaluate(frame) for frame in (1.0, 11.0)], [0.0, 10.0])
        self.assertEqual([played["fk"][0].curve.evaluate(frame) for frame in (1.0, 11.0)], [0.0, 5.0])
        gone.clear()
        self.assertEqual(reading.nodes.play_solves([led], ["/led.fk"]), {}, "told once")
        self.assertEqual(gone, [])

    def test_a_number_told_by_itself_leaves_the_place_of_its_node_to_be_asked_for(self):
        """Bug, fixed 2026-12-30: a node named by a number alone (what a rig plays of its limit) had its
        place worked out and dropped, so the node, asked for later, was keyed by nothing and stood still."""
        both = {}
        for order in ("place first", "number first"):
            reading, _rig, gone, led, _follows = self.landed()
            number, place = ((), ["/led.fk"]), ([led], ())
            told = [reading.nodes.play_solves(*asked) for asked in ((place, number) if order == "place first" else (number, place))]
            if order == "number first":
                self.assertEqual(told, [{led: {"fk"}}, {led: {"translate", "rotate", "scale"}}])
            both[order] = {(prop, axis): [round(move.curve.evaluate(frame), 6) for frame in (1.0, 6.0, 11.0)] for prop, moves in reading.nodes.curves()[led].items() for axis, move in moves.items()}
            self.assertEqual(reading.nodes.standing.get(led), None, order)
        self.assertEqual(both["number first"], both["place first"])
        self.assertEqual(both["number first"]["translate", 0], [0.0, 5.0, 10.0])

    def test_all_that_stands_is_told_where_no_rig_can_be_built(self):
        """Added: 2026-12-27"""
        reading, _rig, _gone, led, follows = self.landed()
        self.assertEqual(set(reading.nodes.play_solves()), {led, follows})
        self.assertEqual(reading.nodes.standing, {})

    def test_it_stands_where_a_surface_leaves_it(self):
        """Bug, fixed 2026-12-27: a node a constraint places and a surface lays rested beneath the
        surface, which the check of what was built took for the point it is held by, up to 5.9 cm off."""
        path = os.path.join(self.folder, "laid.ma")
        with gzip.open(os.path.join(os.path.dirname(__file__), "fixtures", "ma_laid_keyed.ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        reading = MaReading(path)
        reading.apparatus("rig")
        nodes, values = reading.nodes, reading.values
        laid = {uid: axes["translate"] for uid, axes in nodes.standing.items() if values.laid_by(nodes.nodes[uid].node)}
        self.assertEqual(len(laid), 14)
        for uid, axes in laid.items():
            node = nodes.nodes[uid].node
            stands, own = values.three(node, "translate"), values.own_move(node)
            for axis in range(3):
                self.assertAlmostEqual(nodes.setting(uid, "translate")[axis], (stands if axis in axes else own)[axis], msg=f"{nodes.nodes[uid].name} {axis}")

    def test_what_no_rig_is_built_over_plays_by_its_keys(self):
        """Added: 2026-12-27"""
        for mode in ("bake", "raw"):
            with self.subTest(mode=mode):
                reading, rig, _gone, led, follows = self.landed(mode)
                self.assertEqual((rig, reading.nodes.standing), ({}, {}))
                self.assertLessEqual({led, follows}, set(reading.nodes.curves()))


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

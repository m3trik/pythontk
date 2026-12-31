# !/usr/bin/python
# coding=utf-8
"""The kinds of node a person rigs with by Maya's own menus, each held to what Maya plays of it:
driven keys, one or a sum of several, over a plug, over math and over another curve; ramps; what
stands on a surface; clusters; and nodes in a still frame of their own."""

import gzip
import json
import math
import os
import random
import re
import tempfile
import unittest
from unittest import mock

import numpy as np
import pythontk as ptk
from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph
from pythontk.core_utils.engines.rig_graph.rig_program import RigProgram
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_expression import MaExpression
from pythontk.file_utils.ma_file.ma_file import MaFile
from pythontk.file_utils.ma_file.ma_functions import MaFunctions
from pythontk.file_utils.ma_file.ma_layers import MaLayers
from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_nodes import MaNodes
from pythontk.file_utils.ma_file.ma_quaternions import MaQuaternions
from pythontk.file_utils.ma_file.ma_ramp import MaStops
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_rigging import MaRigBuilder
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape
from pythontk.file_utils.ma_file.ma_text import MaText
from pythontk.file_utils.ma_file.ma_unread import MaUnread

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'


class _Case(unittest.TestCase):
    def parse(self, body):
        return MaText.parse((HEAD + body).encode())

    def graph(self, scene):
        return RigGraph.from_dict(MaRigReading(MaTextScene(scene)).graph())

    def built(self, scene, graph):
        return MaRigBuilder(scene).build(graph, [node for node in scene.nodes.values() if scene.is_a(node, "transform")])

    def fixture(self, name):
        with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as fh:
            scene = MaText.parse(fh.read())
        with gzip.open(os.path.join(FIXTURES, f"{name}.json.gz"), "rt") as fh:
            truth = json.load(fh)
        truth.pop("moved", None)  # by a hand: no frame of what plays
        return scene, truth

    def again(self, scene):
        """*scene* as its file says it."""
        with tempfile.TemporaryDirectory() as folder:
            return MaText.load(scene.write(os.path.join(folder, "again.ma")))

    def off(self, scene, truth, near=1e-3):
        """``{node: how far it plays from where Maya has it}``, of each that does."""
        values, out = MaEval(scene), {}
        for frame, rows in truth.items():
            values.go(float(frame))
            for name, want in rows.items():
                far = max(abs(a - b) for a, b in zip(values.world(scene.find(name)[0]), want))
                if far > near:
                    out[name] = max(far, out.get(name, 0.0))
        return out


class TestScenes(_Case):
    """Each scene as Maya plays it: ``test_maya_scene_trip.py`` takes them to the other app and home."""

    def test_each_stands_as_in_maya(self):
        """Bugs, fixed 2026-12-24: a normal and a tangent constraint stood still, a curve that
        another gives the time played by the scene's, and a spline chain whose curve clusters
        move ran by the curve as it was: each unsaid."""
        for name in ("ma_driven_keys", "ma_own_frames", "ma_surface_aims", "ma_clusters", "ma_ramps", *TestAimedByAShape.SCENES):
            with self.subTest(name):
                scene, truth = self.fixture(name)
                self.assertEqual(self.off(scene, truth), {})
                self.assertEqual(MaUnread(scene, MaEval(scene)).sentences(), [])

    def test_what_a_copy_of_a_group_gives_is_told_as_that_copy(self):
        """Bug, fixed 2026-12-26: a constraint to a group's second place (an instance of it) was
        told as one to its first, so what it held stood where that is."""
        scene, truth = self.fixture("ma_instanced_target")
        self.assertEqual(self.off(scene, truth), {})
        record = self.graph(scene).records[0]
        self.assertEqual((record.target["id"], [source["id"] for source in record.sources]), ("/bird", ["/spin_a/tree_i1/crown"]))

    def test_where_a_copy_of_a_group_stands_is_told_of_that_copy(self):
        """Bug, fixed 2026-12-31: a rig that reads a group's second place was held to where its first stands, so its build
        was taken back wherever the two are turned apart at the frame the scene is measured at."""
        scene, truth = self.fixture("ma_instanced_target")
        for frame, rows in truth.items():
            with self.subTest(frame=frame):
                values = MaEval(scene)
                values.stand(float(frame))
                axes = MaRigReading(MaTextScene(scene, values)).section([float(frame)])["verify_axes"]["/spin_a/tree_i1/crown"][str(float(frame))]
                bird = np.reshape(rows["bird"][:16], (4, 4))[:3, :3]  # held to that one's turn
                self.assertLess(np.abs(axes / np.linalg.norm(axes, axis=1, keepdims=True) - bird).max(), 1e-5)

    def test_laid_on_a_surface_that_what_they_follow_is_keyed_over(self):
        scene, truth = self.fixture("ma_laid_keyed")
        self.assertEqual(self.off(scene, truth), {})

    def test_laid_on_a_curve(self):
        """Bug, fixed 2026-12-27: the nearest place of a curve was looked for in the curve's own
        space, as a mesh's is, where Maya looks for it in the world: off on one sized unevenly."""
        for name, laid in (("ma_laid_curves", 25), ("ma_laid_curves_held", 16)):
            with self.subTest(name):
                scene, truth = self.fixture(name)
                self.assertEqual(self.off(scene, truth), {})
                records = [record for record in self.graph(scene).records if record.key == "transform/surface"]
                self.assertEqual([source["role"] for record in records for source in record.sources], ["curve"] * laid)

    def test_a_warp_of_one_channel_or_of_the_scene(self):
        """Bug, fixed 2026-12-24: nothing played by the scene's Time Warp, 7.8 cm off, unsaid."""
        for name, told in (("ma_channel_warps", []), ("ma_time_warp", ["time warp (timewarp)"])):
            with self.subTest(name):
                scene, truth = self.fixture(name)
                self.assertEqual(self.off(scene, truth), {})
                said = MaUnread(scene, MaEval(scene)).sentences()
                self.assertEqual([word in one for word, one in zip(told, said)], [True] * len(said), said)

    def test_a_clock_whose_warp_has_no_keys_stands_still(self):
        """Bug, fixed 2026-12-28: with no key on the scene's Time Warp, Maya's clock tells 0 at every
        frame; the keys were handed on as if there were no warp."""
        scene, truth = self.fixture("ma_still_clock")
        self.assertEqual(self.off(scene, truth), {})
        values = MaEval(scene)
        curve = values.key_curve(values.source(scene.find("ctl")[0], "translateX")[0], values.fps)
        self.assertEqual({round(value, 6) for value in curve.values_at([1.0, 12.0, 24.0])}, {0.0})
        self.assertEqual([key.value for key in MaTextScene(scene).warp().keys], [0.0])

    def test_a_turn_played_as_a_quaternion_goes_through_the_warp(self):
        """Bug, fixed 2026-12-25: the keys of a node Maya turns as a quaternion were handed on
        by the scene's bare frames, up to 68 degrees off, unsaid."""
        scene, truth = self.fixture("ma_warped_turns")
        self.assertEqual(self.off(scene, truth), {})
        values = MaEval(scene)
        for frame, rows in truth.items():
            for name, want in rows.items():
                node, at = scene.find(name)[0], [float(frame)]
                curves = [values.source(node, f"rotate{axis}")[0] for axis in "XYZ"]
                for how, given in (
                    ("the keys", [values.key_curve(curve, values.fps).values_at(at)[0] for curve in curves]),
                    ("each frame", [values.played(curve, at)[0] for curve in curves]),
                ):
                    with self.subTest(name, frame=frame, how=how):
                        np.testing.assert_allclose(np.reshape(MaMatrix.rotation(given), (4, 4))[:3, :3], np.reshape(want[:16], (4, 4))[:3, :3], atol=5e-4)

    def test_a_deformed_curve_stands_as_in_maya(self):
        """Bugs, fixed 2026-12-25: a curve that kept its history was deformed as if it stood at
        the scene's origin, 4 cm off, unsaid, and a delta mush on a curve, which moves no
        point of one in Maya, stopped the whole reading."""
        scene, truth = self.fixture("ma_curve_histories")
        self.assertEqual(self.off(scene, truth), {})
        (said,) = MaUnread(scene, MaEval(scene)).sentences()
        self.assertIn("2 curves (line, soft) arrive without", said)

    def test_a_curve_no_shape_stands_above_is_met_where_the_one_it_makes_stands(self):
        """A file with no original shape kept: what makes the circle deforms straight into it."""
        scene, truth = self.fixture("ma_curve_histories")
        maker, orig = scene.find("makeNurbCircle1")[0], scene.find("ringShapeOrig")[0]
        for out, ends in list(orig.outs.items()):
            for uid, plug in list(ends):
                scene.wire(maker, "outputCurve", scene.nodes[uid], plug)
        self.assertIs(MaEval(scene).source(scene.find("cage")[0], "input[0].inputGeometry")[0], maker)
        self.assertEqual(self.off(scene, {frame: {"on_ring": rows["on_ring"]} for frame, rows in truth.items()}), {})

    def test_a_warped_curve_drives_and_is_no_key(self):
        """Bug, fixed 2026-12-24: a constraint's weight, how much a node takes of one, an IK's
        blend and twist and a path's place, each under a time warp of its own, were read as
        keys on the scene's time, unsaid."""
        scene, _truth = self.fixture("ma_channel_warps")
        records = self.graph(scene).records
        told = [value for r in records for value in (*r.params.values(), *(s.get("weight") for s in r.sources))]
        self.assertFalse(any(map(RigGraph.is_keyed, told)))
        self.assertEqual(
            {r.target for r in records if r.op == "expr" and r.params["expr"] == "keyed(c, keyed(b, a))"},
            {"/held/held_parentConstraint1.bW1", "/mixed.blendPoint1", "/ik.twist", "/ik.ikBlend", "/motionPath1.uValue"},
        )

    def test_what_a_node_tells_of_itself(self):
        """Bugs, fixed 2026-12-24: a measured length or angle, a curve's own numbers and what
        ``pointOnCurveInfo`` and ``nearestPointOnCurve`` give held still, some unsaid. Each here
        over four curves, past their ends too. (Of a curve of straight spans Maya picks a normal
        by a rule of its own; a bend is read a hair inside the ends.)"""
        for name, picked in (("ma_curve_numbers", {f"d1{by}_{which}" for by in "01" for which in ("normal", "normalizedNormal")}), ("ma_tree_numbers", set())):
            with self.subTest(name):
                scene, truth = self.fixture(name)
                self.assertEqual(set(self.off(scene, truth, near=2e-2)) - picked, set())

    def test_a_number_only_maya_works_out_is_said(self):
        """Bug, fixed 2026-12-24: what a node's own box drives stood at the scene's origin, unsaid."""
        scene = self.parse('createNode transform -n "box";\ncreateNode transform -n "held";\nconnectAttr "box.bbxx" "held.tx";\n')
        (said,) = MaUnread(scene, MaEval(scene)).sentences()
        self.assertIn("(transform.boundingBoxMaxX)", said)

    def test_what_an_ik_handle_drives_is_asked_of_the_handle(self):
        """Bug, fixed 2026-12-24: a handle whose chain was solved held its joints' pose where a
        node's results stand, and a channel it drives stopped the whole reading."""
        scene = self.parse(
            'createNode joint -n "a";\ncreateNode joint -n "b" -p "a";\n    setAttr ".t" 5 1 0;\ncreateNode joint -n "c" -p "b";\n    setAttr ".t" 5 -1 0;\n'
            'createNode ikEffector -n "end" -p "b";\ncreateNode ikHandle -n "handle";\n    setAttr ".t" 7 0 0;\ncreateNode ikRPsolver -n "solver";\n'
            'createNode transform -n "held";\nconnectAttr "c.t" "end.t";\nconnectAttr "a.msg" "handle.hsj";\nconnectAttr "end.hp" "handle.hee";\n'
            'connectAttr "solver.msg" "handle.hsv";\nconnectAttr "handle.off" "held.tx";\n'
        )
        values = MaEval(scene)
        self.assertGreater(abs(values.get(scene.find("a")[0], "rotateY")), 0.5)  # solved first
        self.assertEqual(MaUnread(scene, values).sentences(), [])

    def test_a_joint_an_ik_let_go_of_with_keys_on_one_axis_alone_is_told(self):
        """A joint split to bend about one of its axes, whose keys leave that one to an IK taken in part: Maya
        leaves it as that last stood it, which no file says, so it is told. Said by none of the scenes that are
        converted: a scene saved so stands as it last stood. Added: 2026-12-31"""
        lines = (
            'createNode joint -n "a";\ncreateNode joint -n "b" -p "a";\n    addAttr -ci true -ln "restsWhole" -at "bool";\n    setAttr ".t" 5 1 0;\n'
            'createNode joint -n "c" -p "b";\n    setAttr ".t" 5 -1 0;\ncreateNode ikEffector -n "end" -p "b";\ncreateNode ikHandle -n "handle";\n    setAttr ".t" 7 0 0;\n'
            '    setAttr ".ikb" {share};\ncreateNode ikRPsolver -n "solver";\ncreateNode animCurveTA -n "turns";\n    setAttr -s 2 ".ktv[0:1]" 1 0 10 5;\n'
            'connectAttr "c.t" "end.t";\nconnectAttr "a.msg" "handle.hsj";\nconnectAttr "end.hp" "handle.hee";\nconnectAttr "solver.msg" "handle.hsv";\n{keyed}'
        )
        said = "1 joint (b) holds the turn it was saved with where an IK lets go of its other axes: Maya leaves them as that last stood them (Z)."
        wired = lambda axes: "".join(f'connectAttr "turns.o" "b.r{axis}";\n' for axis in axes)  # noqa: E731
        for share, axes, told in ((0.5, "x", True), (1.0, "x", False), (0.5, "xyz", False), (0.5, "", False)):
            with self.subTest(share=share, axes=axes), tempfile.TemporaryDirectory(prefix="ptk_let_go_") as home:
                path = os.path.join(home, "a.ma")
                self.parse(lines.format(share=share, keyed=wired(axes))).write(path)
                heard = ptk.MaReading(path).unread()
                self.assertEqual(any(said in line for line in heard), told, heard)

    def test_each_is_read_as_records(self):
        """Bug, fixed 2026-12-24: two driven keys on one channel, one over another curve, a bent
        ramp and a curve's clusters were each opaque, and their rig came baked."""
        for name in ("ma_driven_keys", "ma_own_frames", "ma_clusters", "ma_ramps", "ma_channel_warps", "ma_time_warp"):
            with self.subTest(name):
                scene, _truth = self.fixture(name)
                self.assertEqual([str(r.target) for r in self.graph(scene).records if r.shape == "opaque"], [])


class TestConstraintTables(unittest.TestCase):
    """What the parts of the converter each say of a kind of constraint, held to what the
    builder wires of one (``MaRigBuilder.CONSTRAINTS``)."""

    def test_they_say_the_same(self):
        gives = {kind: tuple(name for name in ("translate", "rotate", "scale") if name[0] in row[2]) for kind, row in MaRigBuilder.CONSTRAINTS.items()}
        for kind, names in MaRigReading.BLENDS.items():
            self.assertEqual(names, gives[kind], kind)
        self.assertEqual({name: set(kinds) for name, kinds in MaNodes.RESTS.items()}, {name: {kind for kind in gives if name in gives[kind]} for name in MaNodes.RESTS})
        self.assertLessEqual({*MaEval.MIXES, *MaLayers.GIVES} - {*MaEval.RIDDEN}, {kind for kind, names in gives.items() if names})
        self.assertLessEqual({*MaEval.RIDDEN}, {*MaEval.MIXES})

    def test_each_is_the_logic_of_a_rig(self):
        """Bug, fixed 2026-12-25: a node on a surface was left out of the kinds that make a rig."""
        kinds = {*MaRigBuilder.CONSTRAINTS, "poleVectorConstraint"}
        self.assertEqual({kind for kind in MaFile.RIG_LOGIC_TYPES if kind.endswith("Constraint")}, kinds)


class TestAimedByAShape(_Case):
    """A node a mesh turns as it faces, or a curve as it runs, where it comes nearest to it
    (``normalConstraint``, ``tangentConstraint``): an ``aim`` whose sources are shapes."""

    SCENES = ("ma_normals", "ma_normals_bent", "ma_tangents", "ma_aims_laid", "ma_aims_on_shapes")

    def aims(self, scene):
        """``({a node: its record}, the graph)`` of those of *scene* a shape turns."""
        graph = self.graph(scene)
        ours = [record for record in graph.records if record.op == "aim" and {source.get("role") for source in record.sources} & {"surface", "curve"}]
        return {record.target["id"].rsplit("/", 1)[1]: record for record in ours}, graph

    def held(self, scene):
        """``{a node: the constraint by a shape it hangs over}``."""
        return {scene.nodes[node.parents[0]].name: node for node in scene.nodes.values() if node.type in MaEval.ON_SHAPE}

    def test_each_is_read_and_none_is_opaque(self):
        for name in self.SCENES:
            with self.subTest(name):
                scene, _truth = self.fixture(name)
                aims, graph = self.aims(scene)
                self.assertEqual(sorted(aims), sorted(self.held(scene)))
                self.assertEqual([record.id for record in graph.records if record.op == "opaque"], [])

    def test_each_is_written_back_as_what_it_was(self):
        for name in self.SCENES:
            with self.subTest(name):
                scene, truth = self.fixture(name)
                aims, graph = self.aims(scene)
                aims = {one: record for one, record in aims.items() if "blend" not in record.params}  # its own keys went into what mixes it
                was = {one: node for one, node in self.held(scene).items() if one in aims}
                values = MaEval(scene)
                stood = {one: values.three(scene.find(one)[0], "rotate") for one in was}
                scene.drop(*(node.id for node in was.values()))
                for one, turn in stood.items():
                    scene.put(scene.find(one)[0], "r", *map(math.degrees, turn), kind="double3")
                graph.records = list(aims.values())
                said = self.built(scene, graph.to_dict())
                self.assertEqual((said["baked"], [entry for entry in said["report"] if entry["severity"] == "error"]), ([], []))
                home = self.again(scene)
                kinds = [{one: (node.type, node.name, list(node.added)) for one, node in held.items()} for held in (self.held(home), was)]
                self.assertEqual(kinds[0], {**kinds[0], **kinds[1]})
                self.assertEqual(self.off(home, truth), {})


    def test_a_shape_only_maya_knows_the_way_of_is_opaque(self):
        """A skinned mesh that holds a locked normal: how it faces once bent is Maya's own."""
        scene, _truth = self.fixture("ma_normals_bent")
        scene.say(scene.find("clothShapeOrig")[0], 'setAttr ".n[0]" -type "float3" 0 1 0')
        aims, graph = self.aims(scene)
        self.assertEqual(sorted(aims), ["onpuff"])
        self.assertEqual(sorted(record.target_ids()[0] for record in graph.records if record.op == "opaque"), ["/oncloth", "/still_on"])

    def test_at_a_corner_a_curve_runs_as_its_later_span_does(self):
        """Measured in Maya 2025. Bug, fixed 2026-12-26: which span was taken went by the last bit
        of where the search for the nearest place ended."""
        bars = MaCurveShape(1, 0, [0.0, 1.0, 2.0, 3.0], [(0, 0, 0), (10, 0, 0), (10, 0, 10), (0, 0, 10)])
        runs = {(12, 0, -2): (0, 0, 10), (11, 0, -3): (0, 0, 10), (10.5, 0, -7): (0, 0, 10), (12, 0, 12): (-10, 0, 0), (13, 1, 11): (-10, 0, 0), (-3, 0, 0): (10, 0, 0), (-2, 0, 12): (-10, 0, 0)}
        self.assertEqual({at: bars.at(bars.nearest(at), slope=True) for at in runs}, runs)

    def test_along_its_own_up_an_aim_takes_the_shortest_turn(self):
        """Measured in Maya 2025, over the three constraints that aim: an up its way lies along, to
        a sine of 1e-5, is none; straight behind, it turns over about ``MaMatrix.aside``. Bug, fixed
        2026-12-26: it was turned toward the scene's Y or X there."""
        wants = {
            ((1, 0, 0), (0, 5, 0), (0, 1, 0)): ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
            ((1, 0, 0), (0, 5, 4e-5), (0, 1, 0)): ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
            ((1, 0, 0), (0, 5, 5e-4), (0, 1, 0)): ((0, 1, 0), (0, 0, -1), (-1, 0, 0)),
            ((0, 1, 0), (0, 5, 0), (0, 1, 0)): ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            ((0, 1, 0), (0, -5, 0), (0, 1, 0)): ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
            ((1, 2, 3), (-4, -8, -12), (1, 2, 3)): ((0.8, 0, -0.6), (0, -1, 0), (-0.6, 0, -0.8)),
        }
        for (aim, at, up), axes in wants.items():
            with self.subTest(aim=aim, at=at):
                numbers = {name: " ".join(map(str, held)) for name, held in (("a", aim), ("t", at), ("wu", up), ("u", (0, 1, 0) if aim[0] else (1, 0, 0)))}
                scene = self.parse(
                    f'''createNode transform -n "goal";
	setAttr ".t" -type "double3" {numbers["t"]};
createNode transform -n "eye";
createNode aimConstraint -n "eye_aim" -p "eye";
	addAttr -ln "goalW0" -dv 1 -at "double";
	setAttr ".a" -type "double3" {numbers["a"]};
	setAttr ".u" -type "double3" {numbers["u"]};
	setAttr ".wu" -type "double3" {numbers["wu"]};
connectAttr "goal.t" "eye_aim.tg[0].tt";
connectAttr "goal.pm" "eye_aim.tg[0].tpm";
connectAttr "eye_aim.goalW0" "eye_aim.tg[0].tw";
connectAttr "eye.t" "eye_aim.ct";
connectAttr "eye.pim" "eye_aim.cpim";
connectAttr "eye_aim.cr" "eye.r";
'''
                )
                stands = MaTextScene(scene)
                world = stands.world(next(node for node in scene.nodes.values() if node.name == "eye"))
                np.testing.assert_allclose([world[row : row + 3] for row in (0, 4, 8)], axes, atol=2e-4)

    def looked(self, scene, *frames):
        """``{node name: the frames between *frames* a reading has a build checked at}``."""
        section = MaRigReading(MaTextScene(scene)).section(frames)
        self.assertFalse([record for record in section["graph"]["records"] if "unsteered" in record["params"]])  # it is the file's to say, not the rig's
        return {node_id.rsplit("/", 1)[1]: sorted({*map(float, rows)}.difference(frames)) for node_id, rows in section["verify_samples"].items()}

    def test_an_aim_is_checked_where_nothing_says_how_what_it_turns_stands(self):
        """Along its up, or straight back by none, whatever takes it there: another app turns it by a
        rule of its own in that frame. Bug, fixed 2026-12-28: only the keys of its node and its
        targets were looked at, so one a weight, a matrix, a solve or a driven key took there was
        wrong in that one frame, and nothing said so."""
        scene, truth = self.fixture("ma_aims_led")
        self.assertEqual(self.off(scene, truth), {})
        looked = self.looked(scene, 1.0, 240.0)
        alone = {"shifted": 57.0, "reaches": 77.0, "upheld": 87.0, "keyed": 67.0, "looks_down": 75.0}
        self.assertEqual({name: looked[name] for name in alone}, {name: [frame] for name, frame in alone.items()})
        self.assertEqual((looked["weighed"], looked["weighed_back"]), ([67.0, 104.0, 141.0], [31.0, 68.0, 105.0]))  # and where a strength is keyed
        self.assertEqual((looked["ahead"], looked["swung"]), ([], [10.0, 84.0]))  # always so: where it starts and stops moving
        scene, truth = self.fixture("ma_aims_back")
        self.assertEqual(self.off(scene, truth), {})
        looked = self.looked(scene, 1.0, 24.0)
        self.assertEqual((looked["through"], looked["up_across"], looked["front1"]), ([7.0], [12.0], []))  # one comes there and goes, one stays till then

    def test_an_aim_whose_target_stands_on_the_node_turns_it_by_its_offset_alone(self):
        """Measured in Maya 2025, by each kind of up, under a turned and an uneven parent, on a joint with an orient, for some
        frames and for one. Bug, fixed 2026-12-31: it was read as going back to its rest, and no build was checked there."""
        scene, truth = self.fixture("ma_aims_nowhere")
        self.assertEqual(self.off(scene, truth), {})
        looked = self.looked(scene, 1.0, 24.0)
        self.assertEqual({name: looked[name] for name in ("plain", "offset", "jointed", "freely", "slanted", "uneven")}, dict.fromkeys(("plain", "offset", "jointed", "freely", "slanted", "uneven"), [4.0, 8.0]))
        self.assertEqual((looked["passed"], looked["between"]), ([14.0], [12.0]))

    @staticmethod
    def keyed(name, plug, pairs, kind="TL", tangent=2, slopes=()):
        """The words of a curve of *pairs* on *plug*, with the *slopes* it goes through each at, or a *tangent* of Maya's."""
        held, many = " ".join(f"{at} {value}" for at, value in pairs), f"-s {len(pairs)}"
        said = '\tsetAttr ".wgt" no;\n' * bool(slopes) + "".join(f'\tsetAttr {many} ".k{way}x[0:{len(pairs) - 1}]" {"1 " * len(pairs)};\n\tsetAttr {many} ".k{way}y[0:{len(pairs) - 1}]" {" ".join(map(str, slopes))};\n' for way in "io" if slopes)
        return f'''createNode animCurve{kind} -n "{name}";\n\tsetAttr ".tan" {1 if slopes else tangent};\n\tsetAttr {many} ".ktv[0:{len(pairs) - 1}]" {held};\n{said}connectAttr "{name}.o" "{plug}";\n'''

    #: An aim at what stands straight beneath it, so along its up.
    EYE = '''createNode transform -n "goal";
	setAttr ".ty" -5;
createNode transform -n "eye";
createNode aimConstraint -n "eye_aim" -p "eye";
	addAttr -ln "goalW0" -dv 1 -at "double";
	setAttr ".a" -type "double3" 1 0 0;
	setAttr ".u" -type "double3" 0 1 0;
connectAttr "goal.t" "eye_aim.tg[0].tt";
connectAttr "goal.pm" "eye_aim.tg[0].tpm";
connectAttr "eye_aim.goalW0" "eye_aim.tg[0].tw";
connectAttr "eye.t" "eye_aim.ct";
connectAttr "eye.pim" "eye_aim.cpim";
connectAttr "eye_aim.cr" "eye.r";
'''

    #: The same at what hangs in what may turn.
    SWUNG = EYE.replace('createNode transform -n "goal";', 'createNode transform -n "swings";\ncreateNode transform -n "goal" -p "swings";')

    def looks_at(self, words, last, eye=EYE):
        """``(the frames the aim of *words* is found where nothing steers it, how many were gone to)``."""
        scene, went, go = MaTextScene(self.parse(f"{eye}{words}")), [], MaEval.go
        with mock.patch.object(MaEval, "go", lambda values, frame: (went.append(frame), go(values, frame))[1]):
            return scene.unsteered([scene.values.scene.find("eye_aim")[0]], 1.0, last)[0], len(went)

    def test_an_aim_that_comes_there_between_two_whole_frames_is_seen(self):
        """In a half frame, whatever takes it there: keys, a weight. Bug, fixed 2026-12-29: whole frames
        alone were looked at, so what a half one stood wrong in was never told."""
        side = '''createNode transform -n "side";
	setAttr ".t" -type "double3" 0 5 0;
connectAttr "side.t" "eye_aim.tg[1].tt";
connectAttr "side.pm" "eye_aim.tg[1].tpm";
'''
        for what, words, want in (
            ("between keys a frame apart", self.keyed("goes", "goal.tx", ((2, 8), (3, -8))), [2.5]),
            ("between keys far apart", self.keyed("goes", "goal.tx", ((3, 8), (20, -8))), [11.5]),
            ("in a whole one", self.keyed("goes", "goal.tx", ((3, 8), (19, -8))), [11.0]),
            ("near by alone", self.keyed("goes", "goal.tx", ((3, 8), (20, -7.9))), []),
            ("with what holds it", self.keyed("turns", "goal.rz", ((1, 0), (24, 90)), "TA") + self.keyed("goes", "goal.tx", ((3, 8), (20, -8))), [11.5]),
            ("by a formula", 'createNode transform -n "side";\n' + self.keyed("goes", "side.tx", ((3, 8), (20, -8))) + 'connectAttr "side.tx" "goal.tx";\n' + 'createNode multDoubleLinear -n "half";\n\tsetAttr ".i2" 0.5;\nconnectAttr "side.tx" "half.i1";\nconnectAttr "half.o" "goal.tz";\n', [11.5]),
            ("by its weights", self.keyed("goes", "goal.tx", ((1, 8), (24, 8))) + side + self.keyed("lets", "eye_aim.tg[1].tw", ((3, 0), (20, 1)), "TU"), []),
        ):  # fmt: skip
            with self.subTest(what):
                self.assertEqual(self.looks_at(words, 24.0)[0], want)
                self.assertLessEqual({*want}, {*self.looked(self.parse(f"{self.EYE}{words}"), 1.0, 24.0)["eye"]})

    def test_an_aim_is_found_there_however_it_comes(self):
        """In each frame it lies along its up, by whatever way it came. Bug, fixed 2026-12-29: how far it could
        stray between two frames was judged by the keys, or by the turn of a line, and none of these was looked
        for: each stood up to half a turn off in one frame, and nothing said so."""
        turn, move = (lambda pairs: self.keyed("turns", "swings.rz", pairs, "TA")), (lambda *pairs, **how: self.keyed(f"goes{pairs[0]}", f"goal.{pairs[0]}", pairs[1:], **how))
        up = 'createNode transform -n "upper";\n\tsetAttr ".tx" 1;\nconnectAttr "upper.wm" "eye_aim.wum";\nselect -ne "eye_aim";\n\tsetAttr ".wut" 1;\nselect -ne "goal";\n\tsetAttr ".t" -type "double3" 100 0 0;\n'
        back = 'select -ne "swings";\n\tsetAttr ".t" -type "double3" -91.63442018588162 10 0;\n' + turn(((1, 0), (21, 60)))
        for what, eye, words, last, want in (
            ("what holds it turns, and it is moved back", self.SWUNG, back + move("tx", (1, 100), (21, 50)) + move("ty", (1, 0), (21, -86.60254037844386)), 21.0, [5.0, 17.0]),
            ("by whole turns", self.SWUNG, turn(((1, 0), (23, 360), (45, 720))), 45.0, [1.0, 12.0, 23.0, 34.0, 45.0]),
            ("by half turns", self.SWUNG, turn(((1, 0), (14, 180), (33, 360), (47, 540), (60, 720))), 60.0, [1.0, 14.0, 33.0, 47.0, 60.0]),
            ("from where it points nowhere", self.EYE, move("ty", (1, 0), (45, 10)) + move("tx", (1, 0), (45, -5.5), slopes=(26.632653061224474, -3.0)), 45.0, [1.0, 31.0]),
            ("after a key between two frames", self.EYE, move("tx", (1, 1), (10, 1), (10.4, -1), (40, 65 / 9)), 40.0, [14.0]),
            ("its up, between two keys", self.EYE, up + self.keyed("dips", "upper.ty", ((1, 1), (41, 1)), slopes=(-3.2, 3.2)), 41.0, [11.0, 31.0]),
            ("at its keys, and off between them", self.EYE, move("tx", (1, 0), (23, 0), (45, 0), slopes=(16, -16, 16)), 45.0, [1.0, 23.0, 45.0]),
        ):  # fmt: skip
            with self.subTest(what):
                self.assertEqual(self.looks_at(words, last, eye)[0], want)

    def test_an_aim_that_touches_there_and_turns_back_is_found(self):
        """In a whole frame or between two, over few frames or more than are each looked at; one that turns back
        before is not looked for. Bug, fixed 2026-12-29: by a curve another channel drives, or a formula, it
        touched there between two frames unseen, and stood half a turn off."""
        for what, low, last, want, most in (("between two", 0.0, 40, [20.5], 50), ("in a whole one", 0.0, 41, [21.0], 50), ("turned back before", 1.0, 40, [], 50), ("among many", 0.0, 1000, [500.5], 300)):
            with self.subTest(what):
                drives = self.keyed("goes", "side.tx", ((1, 3), (last, -3)))
                driven = self.keyed("bends", "goal.tx", ((-3, 6), (0, low), (3, 6)), kind="UL")
                found, went = self.looks_at('createNode transform -n "side";\n' + drives + driven + 'connectAttr "side.tx" "bends.i";\n', float(last))
                self.assertEqual(found, want)
                self.assertLessEqual(went, most)

    def test_a_few_frames_tell_of_an_aim_places_alone_move_what_each_would(self):
        """Whatever its keys do between them and past them, and whatever stands still above it."""
        dice, came = random.Random(5), 0
        for turn in range(40):
            moved = [(plug, sorted(dice.sample(range(4, 160), dice.randint(2, 4)))) for plug in dice.sample(("goal.tx", "goal.ty", "goal.tz", "eye.tx", "eye.tz", "swings.tx", "swings.ty"), dice.randint(1, 4))]
            words = "".join(
                self.keyed(f"c{index}", plug, [(at / 4, dice.uniform(-9, 9)) for at in frames], tangent=dice.choice((1, 2, 3, 5, 9, 10, 16, 18))).replace('\tsetAttr ".tan"', f'\tsetAttr ".wgt" {dice.choice(("yes", "no"))};\n\tsetAttr ".pst" {dice.choice((0, 0, 1, 3, 4, 5))};\n\tsetAttr ".tan"')
                for index, (plug, frames) in enumerate(moved)
            )
            still = "createNode transform -n \"laid\";\n\tsetAttr \".t\" -type \"double3\" {};\n"
            eye = still + self.SWUNG.replace('-n "swings";', '-n "swings" -p "laid";\n\tsetAttr ".r" -type "double3" 20 -70 110;\n\tsetAttr ".s" -type "double3" 2 -1 0.5;')
            at, stands = dice.randrange(2, 80) / 2, MaEval(self.parse(eye.format("0 0 0") + words))
            stands.go(at)
            goal, own = (stands.world(stands.scene.find(name)[0])[12:15] for name in ("goal", "eye"))
            laid = eye.format(f"{own[0] - goal[0]!r} {own[1] - goal[1] + 6!r} {own[2] - goal[2]!r}")  # so it is straight above, then
            scene = MaTextScene(self.parse(laid + words))
            values, aim = scene.values, scene.values.scene.find("eye_aim")[0]
            frames, lies = values.stirs(aim, 1.0, 40.0)[0], [False]
            every = sorted({*map(float, frames), *(a + 0.5 for a, b in zip(frames, frames[1:]) if b - a == 1)})
            for frame in every:
                values.go(frame)
                lies.append(values.steers(aim)[2])
            lies.append(False)
            seen = [frame for index, frame in enumerate(every, 1) if lies[index] and not (lies[index - 1] and lies[index + 1])]  # where it stays so: where that starts and ends
            with self.subTest(turn, at=at, plugs=[plug for plug, _frames in moved]):
                self.assertIsNotNone(values.carried_by(aim))
                self.assertEqual(self.looks_at(words, 40.0, laid)[0], seen)
            came += at in seen
        self.assertGreater(came, 25)

    #: Two that hang in nothing, one turned as the other is, in an order of its own, whose one angle moves a third.
    LED = '''createNode transform -n "swings";
createNode transform -n "lead" -p "swings";
createNode transform -n "led";
	setAttr ".ro" 5;
createNode orientConstraint -n "led_orient" -p "led";
	addAttr -ln "leadW0" -dv 1 -at "double";
	setAttr ".cro" 5;
connectAttr "lead.r" "led_orient.tg[0].tr";
connectAttr "lead.ro" "led_orient.tg[0].tro";
connectAttr "lead.pm" "led_orient.tg[0].tpm";
connectAttr "led_orient.leadW0" "led_orient.tg[0].tw";
connectAttr "led.pim" "led_orient.cpim";
connectAttr "led_orient.crx" "led.rx";
connectAttr "led_orient.cry" "led.ry";
connectAttr "led_orient.crz" "led.rz";
createNode transform -n "moved";
createNode multDoubleLinear -n "half";
	setAttr ".i2" 0.5;
connectAttr "led.rz" "half.i1";
connectAttr "half.o" "moved.tx";
playbackOptions -min 1 -max 400 -ast 1 -aet 400;
'''

    def test_a_turn_read_by_its_angles_is_looked_at_where_it_nears_a_half_turn_alone(self):
        """Bug, fixed 2026-12-29: at each frame of the scene, which took a minute for a hundred of them."""
        for what, pairs, want, most in (("goes nowhere near", ((1, -60), (400, 100)), None, 60), ("comes there once", ((1, 0), (201, 180), (400, 20)), {"z": 1}, 110)):
            with self.subTest(what):
                scene, went, go = MaTextScene(self.parse(self.LED + self.keyed("turns", "lead.rz", pairs, "TA"))), [], MaEval.go
                with mock.patch.object(MaEval, "go", lambda values, frame: (went.append(frame), go(values, frame))[1]):
                    reading = MaRigReading(scene)
                    params = next(record["params"] for record in reading.graph()["records"] if record["target"]["id"] == "/led")
                self.assertEqual(params.get("half_turns"), want)
                self.assertEqual([frame for held in reading._edges.values() for frame, way in held.items() if way], [201.0] if want else [])
                self.assertLess(len(went), most)

    def test_a_driver_of_two_angles_is_held_to_each_where_it_is_a_half_turn(self):
        """Read off two places, each half round in a frame of its own."""
        words = "".join(f'''createNode transform -n "{name}";
createNode decomposeMatrix -n "{name}_parts";
connectAttr "{name}.wm" "{name}_parts.imat";
connectAttr "{name}_parts.or{axis}" "adds.{into}";
{self.keyed(f"{name}_turns", f"{name}.r{axis}", pairs, "TA")}''' for name, axis, into, pairs in (("one", "z", "i1", ((1, 0), (10, -180), (24, -300))), ("two", "x", "i2", ((1, 0), (17, -180), (24, -200)))))
        ends = 'createNode addDoubleLinear -n "adds";\ncreateNode transform -n "moved";\nconnectAttr "adds.o" "moved.tx";\nplaybackOptions -min 1 -max 24 -ast 1 -aet 24;\n'
        reading = MaRigReading(MaTextScene(self.parse(ends.partition("connectAttr")[0] + words + "".join(ends.partition("connectAttr")[1:]))))
        graph = reading.graph()
        (record,) = graph["records"]
        self.assertEqual([source["half_turns"] for source in record["sources"]], [{"z": -1}, {"x": -1}])
        self.assertEqual({frame for frame, nodes in reading._looks(RigGraph.from_dict(graph), [1.0, 24.0]).items() if nodes}, {10.0, 17.0})

    def test_a_few_looks_tell_of_a_turn_what_one_at_every_frame_would(self):
        """Where an outer angle is a half turn, whichever way it is told there, however it comes there: over keys of
        any kind, turn upon turn, by what it hangs in, by a formula no key says the pace of, by a goal that goes
        by behind it; and by two, whose weights stand still, are keyed, or are driven, mixed any way."""
        dice, came = random.Random(11), 0
        aimed = self.EYE.replace("eye", "led").replace("led_aim", "led_orient").replace('createNode aim', '\tsetAttr ".ro" 1;\ncreateNode aim').replace('\tsetAttr ".a"', '\tsetAttr ".cro" 1;\n\tsetAttr ".a"')

        def edges(scene, looks):
            found = []
            with mock.patch.object(MaTextScene, "GLANCED", looks):
                for told in scene.picked([scene.values.scene.find("led_orient")[0]], 1.0, 200.0):
                    for frame, (order, angles) in told.items():
                        ways = [(axis, angles["xyz".index(axis)] > 0) for axis in order[::2] if abs(abs(angles["xyz".index(axis)]) - math.pi) < scene.HALF]
                        found += [(frame, ways)] * bool(ways or abs(sum(map(abs, angles)) - 1.5 * math.pi) < scene.HALF)
            return sorted(found)

        for turn in range(24):
            words, looks, plugs = "", dice.choice((3, 10, 40)), dice.sample(("lead.rx", "lead.ry", "lead.rz", "swings.rx", "swings.rz"), dice.randint(1, 2))
            for index, plug in enumerate(plugs):
                frames, by = sorted(dice.sample(range(1, 201), dice.randint(2, 4))), dice.choice((90, 180, 180))
                keys = [(at, by * dice.randint(-9, 9)) for at in frames]
                words += self.keyed(f"c{index}", plug, keys, "TA", tangent=dice.choice((1, 2, 5, 9, 18))).replace('\tsetAttr ".tan"', f'\tsetAttr ".pst" {dice.choice((0, 1, 3, 4, 5))};\n\tsetAttr ".tan"')
            if turn % 6 == 5:  # a whole turn from one look to the next
                looks, words = 10, f'''createNode unitConversion -n "spun";\n\tsetAttr ".cf" {math.pi / 180!r};\ncreateNode expression -n "spins";\n\tsetAttr ".ixp" -type "string" ".O[0] = frame * {dice.choice((18, 36))}";\nconnectAttr ":time1.o" "spins.tim";\nconnectAttr "spins.out[0]" "spun.i";\nconnectAttr "spun.o" "lead.rz";\n'''
            elif turn % 6 == 4:
                first, far = dice.randint(1, 50), dice.choice((-6, 3))
                words = self.keyed("goes", "goal.tz", ((first, far), (first + 2 * dice.randint(30, 70), -far)), tangent=2) + 'select -ne "goal";\n\tsetAttr ".tx" -5;\n\tsetAttr ".ty" 0;\n'
            with self.subTest(turn, plugs=plugs):
                scene = MaTextScene(self.parse((aimed if turn % 6 == 4 else self.LED) + words))
                every = edges(scene, 10**9)
                self.assertEqual(edges(scene, looks), every)
                came += bool(every)
        self.assertGreater(came, 18)
        came = 0
        for turn in range(36):
            how, looks, words = dice.choice(("still", "keys", "driven")), dice.choice((3, 10, 40)), f'select -ne "led_orient";\n\tsetAttr ".int" {dice.randrange(1, 4)};\n'
            for index, plug in enumerate(dice.sample(("lead.rz", "other.rz", "lead.rx", "other.ry", "swings.rz"), dice.randint(1, 3))):
                frames, by = sorted(dice.sample(range(1, 201), dice.randint(2, 4))), dice.choice((30, 90, 180))
                words += self.keyed(f"c{index}", plug, [(at, by * dice.randint(-6, 6)) for at in frames], "TA", tangent=dice.choice((1, 2, 5, 9, 18)))
            if how == "still":
                words += f'select -ne "led_orient";\n\tsetAttr -k on ".leadW0" {dice.choice((1, 3))};\n\tsetAttr -k on ".otherW1" {dice.choice((1, 2))};\n'
            else:
                words += self.weighed(how, [(at, dice.choice((0, 0.5, 1))) for at in sorted(dice.sample(range(1, 201), 5))])
            with self.subTest(turn, weights=how):
                scene = MaTextScene(self.parse(self.BOTH + words))
                every = edges(scene, 10**9)
                self.assertEqual(edges(scene, looks), every)
                came += bool(every)
        self.assertGreater(came, 12)

    #: :attr:`LED`, by a second as well, and what moves the weights of the two.
    BOTH = LED.replace('createNode transform -n "led";', 'createNode transform -n "other";\ncreateNode transform -n "led";').replace(
        '\taddAttr -ln "leadW0" -dv 1 -at "double";\n', '\taddAttr -ln "leadW0" -dv 1 -at "double";\n\taddAttr -ln "otherW1" -dv 1 -at "double";\n'
    ) + "".join(f'connectAttr "{own}" "led_orient.tg[1].{into}";\n' for own, into in (("other.r", "tr"), ("other.ro", "tro"), ("other.pm", "tpm"), ("led_orient.otherW1", "tw"))) + 'createNode transform -n "driver";\n'

    def weighed(self, how, pairs, near="led_orient"):
        """The weights of the two, the first by *pairs*, the second what that leaves of one: keyed over time, by what a
        keyed channel says, or by a formula."""
        words = ""
        for index, plug in enumerate((f"{near}.leadW0", f"{near}.otherW1")):
            said = [(at, abs(index - weight)) for at, weight in pairs]
            if how == "keys":
                words += self.keyed(f"weighs{index}", plug, said, "TU", tangent=2)
            elif how == "driven":
                words += self.keyed(f"weighs{index}", plug, said, "UU", tangent=2) + f'connectAttr "driver.tx" "weighs{index}.i";\n'
            else:
                inside = f"frame >= {pairs[1][0]} && frame <= {pairs[-2][0]}"
                words += f'createNode expression -n "weighs{index}";\n\tsetAttr ".ixp" -type "string" ".O[0] = ({inside}) ? {said[1][1]} : {said[0][1]}";\nconnectAttr ":time1.o" "weighs{index}.tim";\nconnectAttr "weighs{index}.out[0]" "{plug}";\n'
        return words + self.keyed("goes", "driver.tx", ((1, 1), (400, 400)), tangent=2)

    def test_a_half_turn_that_weights_make_is_seen(self):
        """Bug, fixed 2026-12-29: between two looks a turn no angle had moved was taken to stand still, and a
        weight another channel drives, a formula or two keys had led it past a half turn there, unsaid."""
        swap = 'select -ne "lead";\n\tsetAttr ".r" -type "double3" 0 0 {};\nselect -ne "other";\n\tsetAttr ".r" -type "double3" 0 0 {};\n'
        for how in ("keys", "driven", "formula"):
            for one, two, pairs in ((150, 210, ((162, 1), (163, 0.5), (166, 0.5), (167, 1))), (0, 180, ((162, 1), (163, 0), (166, 0), (167, 1)))):
                with self.subTest(how, turns=(one, two)):
                    reading = MaRigReading(MaTextScene(self.parse(self.BOTH + swap.format(one, two) + self.weighed(how, pairs))))
                    reading.graph()
                    want = {163.0, 166.0} if how == "keys" else {163.0, 164.0, 165.0, 166.0}  # between two keys that hold it, it stands
                    self.assertEqual({frame for held in reading._edges.values() for frame, way in held.items() if way}, want)

    def test_one_of_an_array_is_a_plug_of_its_own(self):
        """Bug, fixed 2026-12-29: each was told by the array's name alone. Two weights driven where the constraint
        reads them, not by an attribute of its own, were one ``target``, which the last told set for both (45 where
        Maya turns it 90), and what read one of a person's own array read another of it."""
        words, row = self.BOTH, 'createNode transform -n "driver";\ncreateNode transform -n "ctl";\n\taddAttr -ci true -m -k true -sn "w" -ln "w" -at "double";\n\tsetAttr -s 2 ".w";\n'
        for index, plug in enumerate((".leadW0", ".otherW1")):
            wire = f'connectAttr "led_orient{plug}" "led_orient.tg[{index}].tw";\n'
            self.assertIn(wire, words)
            words = words.replace(wire, "") + self.keyed(f"weighs{index}", f"led_orient.tg[{index}].tw", ((1, 1 - index), (5, index)), "UU") + f'connectAttr "driver.tx" "weighs{index}.i";\n'
            row += f'createNode transform -n "led{index}";\ncreateNode multDoubleLinear -n "by{index}";\n\tsetAttr ".i2" {index + 2};\nconnectAttr "driver.tx" "by{index}.i1";\nconnectAttr "by{index}.o" "ctl.w[{index}]";\nconnectAttr "ctl.w[{index}]" "led{index}.tx";\n'
        for body, holder in ((words, "led_orient"), (row, "ctl")):
            with self.subTest(holder):
                records = MaRigReading(MaTextScene(self.parse(body))).graph()["records"]
                read = [*(source["weight"]["plug"] for record in records if record["op"] == "blend" for source in record["sources"])]
                read += [source["plug"] for record in records for source in record["sources"] if holder in source.get("plug", "")]
                self.assertEqual(len(set(read)), 2)
                self.assertEqual({record["target"] for record in records if isinstance(record["target"], str) and holder in record["target"]}, set(read))

    def test_an_aim_is_looked_at_no_more_than_it_must(self):
        """What key curves of places alone move at a few frames, which tell the rest, and any other at each whole
        one alone where it does not cross its up. Bug, fixed 2026-12-29: every frame was, or up to twice as
        many near an up, so 300 aims keyed every other frame took twice as long to read, and more where
        their target turned by itself, or a layer drew it."""
        rows = [(at, 8 * math.cos(at) + 9 * (-1) ** (at // 2)) for at in range(1, 241, 2)]
        near = self.keyed("goes", "goal.tx", ((1, 0.001), (240, 0.0011))) + self.keyed("nears", "goal.tz", ((1, -0.001), (240, 0.0009)))
        for what, words, most in (
            ("two keys", self.keyed("goes", "goal.tx", ((1, 8), (240, 1))), 4),
            ("two keys that ease", self.keyed("goes", "goal.tx", ((1, 8), (240, 1)), tangent=3) + self.keyed("rises", "goal.ty", ((1, -5), (240, -9))), 5),
            ("keys every other frame", self.keyed("goes", "goal.tx", rows) + self.keyed("rises", "goal.tz", [(at, 3 + x / 9) for at, x in rows]), 5),
            ("near its up all the way", near, 5),
            ("and its target turns by itself", near + self.keyed("spins", "goal.ry", ((1, 0), (240, 3600)), "TA"), 5),
            ("and a layer draws it", near + 'createNode displayLayer -n "layer1";\nconnectAttr "layer1.di" "goal.do";\n', 5),
            ("and what holds it is sized", near + 'select -ne "swings";\n\tsetAttr ".s" -type "double3" 2 2 2;\n', 5),
            ("what holds it turns", near + self.keyed("spins", "swings.ry", ((1, 0), (240, 3600)), "TA"), 242),
        ):
            with self.subTest(what):
                found, went = self.looks_at(words, 240.0, self.SWUNG)
                self.assertEqual(found, [])
                self.assertLessEqual(went, most)

    def test_an_aim_that_comes_there_in_one_frame_of_many_is_seen(self):
        """Of 5000 frames, those its keys are at are looked at, and again only where it could have come there."""
        for pairs, want in (
            (((1, 8), (3334, 0), (5000, -6)), [3334.0]),
            (((1, 8), (2001, 8), (2012, 0), (2020, 9), (5000, 9)), [2012.0]),  # quick, and back
            (((1, 8), (1001, 0), (1500, 0), (5000, 3)), [1001.0, 1500.0]),
            (((1, 8), (5000, 1)), []),
        ):
            with self.subTest(pairs):
                found, went = self.looks_at(self.keyed("goes", "goal.tx", pairs), 5000.0)
                self.assertEqual(found, want)
                self.assertLess(went, 60)

    def test_what_hangs_on_how_the_file_plays_is_told_in_one_pass(self):
        """Bug, fixed 2026-12-28: each aim went over the frames by itself, and at each one all that
        moves was worked out again: 120 aims took over 100 seconds to read, for 2.5 now."""
        scene, _truth = self.fixture("ma_aims_back")
        went, go = [], MaEval.go
        with mock.patch.object(MaEval, "go", lambda values, frame: (went.append(frame), go(values, frame))[1]):
            looked = self.looked(scene, 1.0, 24.0)
        self.assertGreater(len(looked), 20)
        self.assertLessEqual(len(went), 2 * 24 + 3)  # once to look, once to say how each stands there, and back to where the scene stood


class TestAxisAngles(_Case):
    """A turn as an angle about an axis (``quatToAxisAngle``, ``axisAngleToQuat``)."""

    #: ``{a type: [(what it is given, what Maya 2025 gives)]}``: of any length, past half a turn, and of no turn or no axis.
    MEASURED = {
        "quatToAxisAngle": (
            ((0.245803, 0.483574, 0.590387, 0.884901), (0.30658, 0.60314, 0.736363, 84.356049)),
            ((0.886713, 0.297949, 0.801801, -0.773588), (0.719712, 0.241834, 0.650792, 244.248824)),
            ((0.0, -2.0, 0.0, 0.0), (0.0, -1.0, 0.0, 180.0)),
            ((1e-4, 0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.011459)),
            ((0.0, 0.0, 0.0, 2.0), (0.0, 0.0, 1.0, 0.0)),
            ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
        ),
        "axisAngleToQuat": (
            ((0.0, 0.0, 3.0, 90.0), (0.0, 0.0, 0.707107, 0.707107)),
            ((0.99918, 1.379524, -1.92773, 230.190643), (0.351748, 0.485643, -0.678632, -0.424125)),
            ((0.0, 0.0, 1e-4, 90.0), (0.0, 0.0, 0.707107, 0.707107)),
            ((0.0, 0.0, 1e-6, 90.0), (0.0, 0.0, 0.0, 1.0)),
            ((0.0, 0.0, 0.0, 90.0), (0.0, 0.0, 0.0, 1.0)),
        ),
    }

    def test_each_gives_what_maya_s_does(self):
        for kind, rows in self.MEASURED.items():
            for given, want in rows:
                with self.subTest(kind, given=given):
                    angled = lambda said, by: (*said[:3], by(said[3]))  # noqa: E731
                    held = dict(zip(MaQuaternions.reads(kind), angled(given, math.radians) if kind == "axisAngleToQuat" else given))
                    got = [RigExpr.value(MaQuaternions.given(kind, attr), held) for attr in MaQuaternions.outputs(kind)]
                    np.testing.assert_allclose(angled(got, math.degrees) if kind == "quatToAxisAngle" else got, want, atol=1e-4)

    def test_what_they_move_plays_as_in_maya(self):
        """Bugs, fixed 2026-12-25: nothing worked them out, and what they move stood still; and what
        they say of a quaternion one of them makes was too long for a driver, and came baked."""
        scene, truth = self.fixture("ma_axis_angles")
        self.assertEqual(self.off(scene, truth), {})
        self.assertEqual(MaUnread(scene, MaEval(scene)).sentences(), [])
        records = self.graph(scene).records
        self.assertNotIn("opaque", {r.shape for r in records})
        self.assertLessEqual({"/axis", "/dial", "/half", "/spun"}, {str(r.target).partition(".")[0] for r in records})


class TestLongNetworks(_Case):
    """Bug, fixed 2026-12-25: a network of math nodes too long, or too deep, for one expression came
    baked. One too long is a ``program`` now, a step a node."""

    #: A channel of the graph by the name the tree has it by.
    NAMES = {f"{part}.{axis}": f"{part}{axis.upper()}" for part in ("translate", "rotate", "scale") for axis in "xyz"}

    def said(self, body):
        """The records of a scene of *body*, on a ``lead`` and a ``held``."""
        return self.graph(self.parse('createNode transform -n "lead";\ncreateNode transform -n "held";\n' + body)).records

    @staticmethod
    def row(count, kind, into, out, first="lead.tx", more=""):
        """*count* nodes of *kind*, each reading the one before at every plug of *into*."""
        body = ""
        for k in range(count):
            body += f'createNode {kind} -n "n{k}";\n{more}' + "".join(f'connectAttr "{first}" "n{k}.{plug}";\n' for plug in into)
            first = f"n{k}.{out}"
        return body, first

    def test_each_stands_as_in_maya_and_none_is_baked(self):
        scene, truth = self.fixture("ma_long_networks")
        self.assertEqual(self.off(scene, truth), {})
        graph = self.graph(scene)
        self.assertEqual(RigGraph.validate(graph.to_dict()).errors, [])
        shapes = {str(r.target).rstrip("."): r.op for r in graph.records}
        self.assertNotIn("opaque", shapes.values())
        self.assertEqual({target for target, op in shapes.items() if op == "program"}, {"/across4.O", "/more11.O", "/on11.O"})
        self.assertEqual(shapes["/deep.translate.y"], "linear")  # ninety in a row are a factor and a sum

    def test_each_program_gives_what_the_nodes_do(self):
        for name in ("ma_axis_angles", "ma_long_networks"):
            scene, truth = self.fixture(name)
            values = MaEval(scene)
            read = MaTextScene(scene, values)
            records = MaRigReading(read).graph()["records"]
            for frame in map(float, truth):
                values.go(frame)
                held = lambda plug: float(read.get(scene.find(plug.partition(".")[0].rpartition("/")[2])[0], self.NAMES[plug.partition(".")[2]]))  # noqa: E731
                given = {}
                for record in records:
                    if record["op"] == "program":
                        fed = {int(s["role"][1:]): held(s["plug"]) if "plug" in s else ptk.KeyCurve.from_dict(s["weight"]["keys"]).evaluate(frame) for s in record["sources"]}
                        given.update({f"{record['target']}[{k}]": out for k, out in RigProgram.run(record["params"]["program"], fed, frame=frame).items()})
                for record in records:
                    plug = record["sources"][0].get("plug")
                    if plug in given:
                        with self.subTest(name, target=record["target"], frame=frame):
                            self.assertAlmostEqual(given[plug] * record["params"]["scale"] + record["params"]["offset"], held(record["target"]), 5)

    def test_a_number_many_read_is_worked_out_once(self):
        """What two nodes read of one network, halfway and at its end, is one program of two outputs."""
        body, last = self.row(14, "multiplyDivide", ("i1x", "i2x"), "ox")
        records = self.said(body + f'connectAttr "{last}" "held.ty";\nconnectAttr "n12.ox" "held.tz";\n')
        programs = [r.params["program"] for r in records if r.op == "program"]
        self.assertEqual(len(programs), 1)
        self.assertEqual(programs[0].count(": float ="), 14)
        self.assertEqual(sorted(RigProgram.outputs(programs[0])), [0, 1])
        self.assertEqual({str(r.target): r.op for r in records if r.op != "program"}, {"/held.translate.y": "linear", "/held.translate.z": "linear"})

    def test_what_reads_one_goes_on_in_it(self):
        """A node past the end of a long one is one more step, not a program over a program."""
        body, last = self.row(14, "multiplyDivide", ("i1x", "i2x"), "ox")
        records = self.said(body + f'createNode sin -n "past";\nconnectAttr "{last}" "past.i";\nconnectAttr "past.o" "held.ty";\n')
        (program,) = (r.params["program"] for r in records if r.op == "program")
        self.assertEqual(program.count(": float ="), 15)

    def test_a_short_one_is_an_expression_still(self):
        body, last = self.row(5, "multiplyDivide", ("i1x", "i2x"), "ox")
        self.assertEqual([r.op for r in self.said(body + f'connectAttr "{last}" "held.ty";\n')], ["expr"])

    def test_an_expression_with_a_loop_reads_a_keyed_number(self):
        """Bug, fixed 2026-12-25: one that a key curve feeds straight came baked."""
        keys = 'createNode animCurveTU -n "pull";\n\tsetAttr -s 2 ".ktv[0:1]" 1 0 24 3;\n'
        said = 'createNode expression -n "e";\n\tsetAttr ".ixp" -type "string" "float $v = .I[0]; int $k; for ($k = 0; $k < 3; $k++) $v = $v * .I[1]; .O[0] = $v;";\n'
        records = self.said(keys + said + 'connectAttr "pull.o" "e.in[0]";\nconnectAttr "lead.tx" "e.in[1]";\nconnectAttr "e.out[0]" "held.ty";\n')
        (program,) = (r for r in records if r.op == "program")
        self.assertEqual([sorted(source) for source in program.sources], [["role", "weight"], ["plug", "role"]])

    def test_a_program_says_each_word_an_expression_does(self):
        for word, means in RigExpr.MEANS.items():
            if word != "keyed":  # through a curve: no program's
                with self.subTest(word):
                    given = [f"I[{k}]" for k in range(means.__code__.co_argcount if hasattr(means, "__code__") else 2 if word in ("min", "max", "atan2") else 1)]
                    names = "abcde"[: len(given)]
                    said = RigExpr.to_python(RigExpr.restated(f"{word}({', '.join(names)})", RigExpr.RESTATED), dict(zip(names, given)))
                    text = f"v: float = {said}\nO[0] = v"
                    self.assertEqual(RigProgram.validate(text), [])
                    held = [0.3, 0.7, 0.9, 1.5, 2.5][: len(given)]
                    self.assertAlmostEqual(RigProgram.run(text, dict(enumerate(held)))[0], means(*held), 9)


class TestPersonTimes(_Case):
    """What goes by a time a person's own attribute holds: an offset, a clip's own clock."""

    #: The nodes a person's own channels need, of the fixture's: the rest is the rig.
    KEPT = ("transform", "ctl_played", "ctl_translateX")

    def setUp(self):
        self.scene, self.truth = self.fixture("ma_person_times")
        with gzip.open(os.path.join(FIXTURES, "ma_person_times.ma.gz"), "rt") as fh:
            blocks = re.split(r"^(?=createNode |connectAttr |select |// End)", fh.read(), flags=re.M)
        named = lambda block: re.match(r'createNode (\w+)(?: -s)? -n "(\w+)"', block)  # noqa: E731
        dropped = {hit.group(2) for hit in map(named, blocks) if hit and not set(hit.groups()) & set(self.KEPT)}
        ends = lambda block: set(re.findall(r'"(\w+)\.', block)) if block.startswith("connectAttr") else {hit.group(2) for hit in [named(block)] if hit}  # noqa: E731
        self.bare = MaText.parse("".join(block for block in blocks if not ends(block) & dropped).encode())
        for name, row in self.truth["1"].items():  # each where the rig stands it
            if name != "ctl":
                node = self.bare.find(name)[0]
                self.bare.put(node, "t", *row[12:15], kind="double3")
                self.bare.put(node, "r", *map(math.degrees, MaMatrix.euler(row[:16])), kind="double3")

    def test_each_is_read_as_maya_plays_it(self):
        """Bug, fixed 2026-12-25: a wire from such an attribute, with no math on it, was opaque
        and came baked."""
        self.assertEqual(self.off(self.scene, self.truth), {})
        records = self.graph(self.scene).records
        self.assertEqual([str(r.target) for r in records if r.shape == "opaque"], [])
        self.assertEqual(len(records), 14)

    def test_each_is_built_again(self):
        """Bug, fixed 2026-12-25: whatever went by such an attribute was built to play by the scene's own
        clock, and named as built."""
        report = self.built(self.bare, self.graph(self.scene).to_dict())
        self.assertEqual((report["baked"], len(report["built"])), ([], 14))
        self.assertEqual(self.off(self.again(self.bare), self.truth), {})
        (curve, attr), (other, _attr) = (MaEval(self.bare).source(self.bare.find(f"{name}_curve")[0], "translateX") for name in ("myTime", "played"))
        self.assertEqual((curve.type, attr, other.type), ("animCurveTL", "output", "animCurveTL"))
        self.assertEqual([MaEval(self.bare).source(node, "input")[1] for node in (curve, other)], ["myTime", "played"])  # straight in, as Maya wires one

    def test_a_time_the_clock_gives_is_wired_straight(self):
        """Bug, fixed 2026-12-25: such an attribute was given the frame's number as a time: 1/250
        of a frame for each."""
        scene = self.parse('createNode transform -n "ctl";\n\taddAttr -ci true -k true -sn "late" -ln "late" -at "time";\nconnectAttr ":time1.o" "ctl.late";\n')
        graph = self.graph(scene)
        self.assertEqual([(r.op, r.target) for r in graph.records], [("linear", "/ctl.late")])
        bare = self.parse('createNode transform -n "ctl";\n\taddAttr -ci true -k true -sn "late" -ln "late" -at "time";\n')
        self.built(bare, graph.to_dict())
        values = MaEval(bare)
        values.go(9.0)
        self.assertEqual(MaTextScene(bare, values).get(bare.find("ctl")[0], "late"), 9.0)


class TestDrivenKeys(_Case):
    LEAD = 'createNode transform -n "lead";\n\tsetAttr ".t" -type "double3" 2 4 0 ;\ncreateNode transform -n "held";\n'
    ONE = 'createNode animCurveUL -n "one";\n\tsetAttr ".tan" 2;\n\tsetAttr ".wgt" no;\n\tsetAttr -s 2 ".ktv[0:1]"  0 0 4 8;\n'
    TWO = 'createNode animCurveUL -n "two";\n\tsetAttr ".tan" 2;\n\tsetAttr ".wgt" no;\n\tsetAttr -s 2 ".ktv[0:1]"  0 1 8 -7;\n'
    SUM = (
        'createNode blendWeighted -n "both";\n\tsetAttr -s 2 ".i";\n%s'
        'connectAttr "lead.tx" "one.i";\nconnectAttr "lead.ty" "two.i";\nconnectAttr "one.o" "both.i[0]";\nconnectAttr "two.o" "both.i[1]";\nconnectAttr "both.o" "held.tz";\n'
    )

    def summed(self, weights=""):
        scene = self.parse(self.LEAD + self.ONE + self.TWO + self.SUM % weights)
        (record,) = self.graph(scene).records
        return scene, record

    def test_two_on_one_channel_are_a_sum_of_curves(self):
        scene, record = self.summed()
        self.assertEqual((record.shape, record.op, record.target), ("channel", "expr", "/held.translate.z"))
        self.assertEqual(sum("keys" in source for source in record.sources), 2)
        self.assertEqual({source["plug"] for source in record.sources if "plug" in source}, {"/lead.translate.x", "/lead.translate.y"})
        self.assertAlmostEqual(MaEval(scene).world(scene.find("held")[0])[14], 4.0 + -3.0)

    def test_each_part_is_weighed(self):
        scene, record = self.summed('\tsetAttr -s 2 ".w[0:1]"  0.5 3;\n')
        self.assertAlmostEqual(MaEval(scene).world(scene.find("held")[0])[14], 4.0 * 0.5 + -3.0 * 3)
        self.assertIn("0.5", record.params["expr"])

    def test_they_return_as_the_nodes_they_were(self):
        """The whole rig built again in a file with the two transforms alone."""
        for weights in ("", '\tsetAttr -s 2 ".w[0:1]"  0.5 3;\n'):
            with self.subTest(weights=weights):
                scene, _record = self.summed(weights)
                graph, stands = MaRigReading(MaTextScene(scene)).graph(), MaEval(scene).world(scene.find("held")[0])[14]
                back = self.parse(self.LEAD + f'\tsetAttr ".t" -type "double3" 0 0 {stands!r} ;\n')
                said = self.built(back, graph)
                self.assertEqual(len(said["built"]), 1, said["report"])
                kinds = sorted(node.type for node in back.nodes.values() if node.type.startswith(("anim", "blend")) or "Average" in node.type)
                self.assertEqual(kinds, ["animCurveUL", "animCurveUL", "blendWeighted"])
                self.assertAlmostEqual(MaEval(back).world(back.find("held")[0])[14], MaEval(scene).world(scene.find("held")[0])[14])

    def test_one_alone_is_a_curve_of_points(self):
        """However its file spells its tangents' lengths, where they are a third of their span."""
        for weighted in ('\tsetAttr ".wgt" no;\n', ""):
            scene = self.parse(self.LEAD + self.ONE.replace('\tsetAttr ".wgt" no;\n', weighted) + 'connectAttr "lead.tx" "one.i";\nconnectAttr "one.o" "held.tz";\n')
            (record,) = self.graph(scene).records
            self.assertEqual(record.op, "curve")

    def test_a_curve_plays_by_what_gives_it_its_time(self):
        """One keyed in time that another curve drives: a warp of one channel."""
        body = (
            self.LEAD
            + 'createNode animCurveTL -n "moves";\n\tsetAttr ".tan" 2;\n\tsetAttr ".wgt" no;\n\tsetAttr -s 2 ".ktv[0:1]"  0 0 24 24;\n'
            + 'createNode animCurveUT -n "when";\n\tsetAttr ".tan" 2;\n\tsetAttr ".wgt" no;\n\tsetAttr -s 2 ".ktv[0:1]"  0 0 4 24;\n'
            + 'connectAttr "lead.tx" "when.i";\nconnectAttr "when.o" "moves.i";\nconnectAttr "moves.o" "held.tz";\n'
        )
        scene = self.parse(body)
        values = MaEval(scene)
        for frame in (1.0, 20.0):  # whatever the scene's own time
            values.go(frame)
            self.assertAlmostEqual(values.world(scene.find("held")[0])[14], 12.0, 6)
        (record,) = self.graph(scene).records
        self.assertEqual(RigExpr.lifted(record.params["expr"])[1].keys(), {"keyed1", "keyed2"})

    def test_what_drives_one_stands_on_a_key_as_near_as_single_precision_tells(self):
        """As measured in Maya 2025: a step a switch rests on is taken, however an app of single
        precision held the switch. Bug, fixed 2026-12-24: it was not, and its rig came baked."""
        for key, near in ((2.0, ((1e-9, 3), (2.7e-8, 3), (1e-7, 0))), (200.0, ((1e-6, 3), (1e-5, 0))), (0.02, ((1e-9, 3), (2.7e-8, 0)))):
            steps = f'createNode animCurveUL -n "one";\n\tsetAttr ".tan" 2;\n\tsetAttr ".wgt" no;\n\tsetAttr -s 3 ".ktv[0:2]"  0 0 {key} 3 {2 * key} 1;\n\tsetAttr -s 3 ".kot[0:2]"  5 5 5;\n'
            for off, want in near:
                with self.subTest(key=key, off=off):
                    scene = self.parse(steps + f'\tsetAttr ".i" {key - off!r};\n')
                    self.assertEqual(MaEval(scene).get(scene.find("one")[0], "output"), want)

    def test_a_key_is_told_as_it_was_typed(self):
        for typed, held in ((2.9, 2.9000000283122063), (5.0, 5.000000049010712), (90.0, 90.00000240783284), (0.4, 0.4000000059604645), (-30.0, -30.00000080261095), (0.0, 0.0)):
            self.assertEqual(MaText.typed(held), typed)
        self.assertEqual(MaText.typed(123.45678901), 123.45678901)  # no six digits say it
        # Bug, fixed 2026-12-30: 24 mm of film, in inches, was taken for a typed 0.944882, and was 24.000002 mm at home.
        self.assertEqual(MaText.typed(24.0 / 25.4), 24.0 / 25.4)
        rng = np.random.default_rng(1)
        for unit in (1.0, 0.01, 25.4, np.pi / 180.0):  # whatever unit the app holds it in
            numbers = [float(f"{number:.6g}") for number in rng.uniform(0.001, 1000.0, 2000)]
            self.assertEqual([MaText.typed(float(np.float32(number * unit)) / unit) for number in numbers], numbers)
        self.assertEqual([MaText.typed(float(np.float32(small))) for small in (1e-8, -1e-12, 0.0)], [1e-8, -1e-12, 0.0])  # a number, however small

    def test_a_number_is_written_as_it_was_typed(self):
        """What an app of single precision held as 0.23999999463558197 is 0.24 in the file, a
        setting's as a key's, and in what an expression says. Bug, fixed 2026-12-30: a slider's
        limit, a color and a joint's radius were not."""
        held, exact = MaText.new(), 0.23999999463558197
        for single in (False, True):
            held.single = single
            node = held.make("multiplyDivide", "one")
            held.put(node, "input1", exact, 0.7654321, 1e-12, kind="float3")
            held.put(node, "input2", 10000001.0, float(np.float32(-1.05)), math.pi, kind="float3")
            said = node.text[-2:]
            self.assertIn(f"{'0.24' if single else exact} 0.7654321 1e-12", said[0])  # what no such app rounded is left
            self.assertIn(f"10000001 {'-1.05' if single else float(np.float32(-1.05))} {math.pi!r}", said[1])
            self.assertEqual(MaExpression.mel(f"O[0] = I[0] * {exact!r}", told=held.number).strip(), f".O[0] = .I[0] * {'0.24' if single else exact};")
        camera = held.make("camera", "lens")  # Maya's own default, whose last digit no typed number has
        held.put(camera, "cap", 1.4173200000000001, 0.94488, kind="double2")
        self.assertIn("1.4173200000000001 0.94488", camera.text[-1])
        held.put(camera, "cap", 1.4173200000000003, 0.94488, kind="double2")  # another is typed as any
        self.assertIn("1.41732 0.94488", camera.text[-1])

    def test_a_sum_is_only_of_curves(self):
        """What a ``blendWeighted`` is written for: any other sum is a ``plusMinusAverage``."""
        import ast

        def summed(expr, *curves):
            found = MaFunctions.summed(ast.parse(expr, mode="eval").body, curves)
            return found and {plug: ast.unparse(part) for plug, part in found.items()}

        self.assertEqual(summed("a + b", "a", "b"), {"input[0]": "a", "input[1]": "b"})
        self.assertEqual(summed("a * 0.5 + b * w", "a", "b"), {"input[0]": "a", "weight[0]": "0.5", "input[1]": "b", "weight[1]": "w"})
        self.assertIsNone(summed("a + b", "a"))
        self.assertIsNone(summed("a", "a"))


class TestRamps(_Case):
    #: ``(stops, {input: what Maya 2025 gives})``, by a range from 0 to 1.
    MEASURED = (
        ([(0.0, 0.946924, 0), (0.854685, 1.702701, 0), (1.0, -0.660382, 0)], [(0.025, 0.946924), (0.2, 0.946924), (0.375, 0.946924), (0.55, 0.946924), (0.725, 0.946924), (0.9, 1.702701), (1.05, -0.660382)]),
        ([(0.0, -0.583698, 0), (0.227683, 0.852358, 0), (0.737718, -0.619902, 0), (1.0, -0.994675, 0)], [(0.025, -0.583698), (0.2, -0.583698), (0.375, 0.852358), (0.55, 0.852358), (0.725, 0.852358), (0.9, -0.619902), (1.05, -0.994675)]),
        ([(0.108626, 0.80933, 1), (0.181132, -0.989851, 1), (0.19936, 1.033803, 1), (0.321223, 0.013691, 0), (0.375071, -0.070126, 1)], [(0.025, 0.80933), (0.2, 1.028449), (0.375, 0.013691), (0.55, -0.070126), (0.725, -0.070126), (0.9, -0.070126), (1.05, -0.070126)]),
        ([(0.0, 1.396321, 1), (0.344937, 0.880417, 1), (0.648773, 1.163405, 1), (1.0, -0.072089, 1)], [(0.025, 1.35893), (0.2, 1.097192), (0.375, 0.908418), (0.55, 1.07141), (0.725, 0.895264), (0.9, 0.279676), (1.05, -0.072089)]),
        ([(0.0, 1.020914, 2), (0.331061, 0.069712, 2), (0.500279, -0.178373, 2), (1.0, 0.036746, 2)], [(0.025, 1.007593), (0.2, 0.392505), (0.375, 0.03068), (0.55, -0.173161), (0.725, -0.087742), (0.9, 0.016181), (1.05, 0.036746)]),
        ([(0.0, 0.787813, 3), (0.21369, 0.691577, 3), (0.395554, 1.871638, 3), (1.0, 1.903991, 3)], [(0.025, 0.772704), (0.2, 0.659668), (0.375, 1.810537), (0.55, 2.0081), (0.725, 1.992953), (0.9, 1.921052), (1.05, 1.903991)]),
        ([(0.283842, 1.942942, 1), (0.391802, 0.488917, 1), (0.586229, 0.246475, 3), (0.872373, -0.042542, 1), (0.915025, 1.95283, 3)], [(0.025, 1.942942), (0.2, 1.942942), (0.375, 0.715215), (0.55, 0.291651), (0.725, -0.11211), (0.9, 1.249921), (1.05, 1.95283)]),
        ([(0.5, 1, 1), (0, 0.2, 1), (1, 0.7, 1), (0.5, 0.3, 1)], [(0.4, 0.84), (0.45, 0.92), (0.5, 1.0), (0.55, 0.97), (0.6, 0.94)]),
    )  # fmt: skip

    def test_each_kind_of_stop_gives_what_maya_s_does(self):
        for stops, gives in self.MEASURED:
            for place, want in gives:
                with self.subTest(stops=stops, place=place):
                    self.assertAlmostEqual(MaStops(stops).at(place), want, 4)

    def test_as_keys_it_gives_the_same_and_is_read_back(self):
        for stops, gives in self.MEASURED:
            curve = MaStops(stops).curve()
            if any(how in (MaStops.NONE, MaStops.SMOOTH) for _x, _y, how in stops[:-1]):
                self.assertIsNone(curve)  # no cubic draws it
                continue
            for place, want in gives:
                self.assertAlmostEqual(curve.evaluate(place), want, 4)
            self.assertEqual(MaStops.drawn(ptk.KeyCurve.from_dict(curve.to_dict())).stops, MaStops(stops).stops)

    def test_a_curve_past_a_share_or_of_another_slope_is_no_ramp(self):
        curve = MaStops([(0.0, 0.0, 3), (0.5, 1.0, 3), (1.0, 0.0, 3)]).curve()
        self.assertIsNotNone(MaStops.drawn(curve))
        self.assertIsNone(MaStops.drawn(curve.with_times_mapped(2.0)))
        curve.keys[1].out_handle = (curve.keys[1].out_handle[0], 0.5)
        self.assertIsNone(MaStops.drawn(curve))

    def test_a_bent_one_returns_as_itself(self):
        body = (
            'createNode transform -n "lead";\n\tsetAttr ".t" -type "double3" 2 4 0 ;\ncreateNode transform -n "held";\n%s'
            'connectAttr "lead.tx" "bend.i";\nconnectAttr "bend.ov" "held.tz";\nconnectAttr "bend.ov" "held.sx";\n'
        )
        bend = 'createNode remapValue -n "bend";\n\tsetAttr ".imx" 5;\n\tsetAttr ".omn" 1;\n\tsetAttr ".omx" 4;\n\tsetAttr -s 3 ".vl[0:2]"  0 0 3 0.6 1 3 1 0.2 3;\n'
        scene = self.parse(body % bend)
        stands = MaEval(scene).number(scene.find("bend")[0], "outValue")
        back = self.parse(body.partition("%s")[0] + f'\tsetAttr ".t" -type "double3" 0 0 {stands!r} ;\n\tsetAttr ".s" -type "double3" {stands!r} 1 1 ;\n')
        said = self.built(back, MaRigReading(MaTextScene(scene)).graph())
        self.assertEqual(len(said["built"]), 2, said["report"])
        self.assertEqual([node.type for node in back.nodes.values() if node.type in ("remapValue", "clamp", "plusMinusAverage", "multiplyDivide") or "Curve" in node.type], ["remapValue"])
        want, got = (MaEval(held).world(held.find("held")[0]) for held in (scene, back))
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, 6)

    def test_a_range_returns_as_itself(self):
        """Bug, fixed 2026-12-24: a ``setRange`` came home as a ``remapValue``."""
        lead = 'createNode transform -n "lead";\n\tsetAttr ".t" -type "double3" 2 4 0 ;\ncreateNode transform -n "held";\n'
        scene = self.parse(
            lead + 'createNode setRange -n "span";\n\tsetAttr ".n" -type "float3" 1 0 0 ;\n\tsetAttr ".m" -type "float3" 9 0 0 ;\n\tsetAttr ".on" -type "float3" -1 0 0 ;\n\tsetAttr ".om" -type "float3" 4 0 0 ;\n'
            'connectAttr "lead.tx" "span.vx";\nconnectAttr "span.ox" "held.tz";\n'
        )
        stands = MaEval(scene).number(scene.find("span")[0], "outValueX")
        self.assertAlmostEqual(stands, 1 + 8 * 3 / 5, 6)
        back = self.parse(lead + f'\tsetAttr ".t" -type "double3" 0 0 {stands!r} ;\n')
        said = self.built(back, MaRigReading(MaTextScene(scene)).graph())
        self.assertEqual(len(said["built"]), 1, said["report"])
        self.assertEqual([node.type for node in back.nodes.values() if node.type in ("remapValue", "setRange", "clamp", "plusMinusAverage", "multiplyDivide")], ["setRange"])
        self.assertAlmostEqual(MaEval(back).number(back.find("held")[0], "translateZ"), stands, 6)

    def test_an_output_not_worked_out_is_said(self):
        """Bug, fixed 2026-12-24: an output beside those worked out gave its default, unsaid."""
        values = MaEval(self.parse('createNode remapValue -n "bend";\n'))
        node = values.scene.find("bend")[0]
        self.assertTrue(values.works_out(node, "outValue"))
        self.assertTrue(values.works_out(node, "outColorG"))
        self.assertFalse(values.works_out(node, "outAlpha"))

    def test_a_sum_of_places_is_worked_out_whole(self):
        """Bug, fixed 2026-12-25: a ``plusMinusAverage``'s three numbers at once were taken for ones
        only Maya tells, so what it places was keyed on each frame by a send, its rig left out."""
        for size, into in (("3D", "translate"), ("2D", "uv")):
            with self.subTest(size):
                scene = self.parse(
                    f'createNode transform -n "held";\n\taddAttr -ci true -sn "uv" -ln "uv" -at "float2" -nc 2;\n\taddAttr -ci true -sn "uvX" -ln "uvX" -at "float" -p "uv";\n\taddAttr -ci true -sn "uvY" -ln "uvY" -at "float" -p "uv";\n'
                    f'createNode plusMinusAverage -n "sum";\n\tsetAttr ".input{size}[1].input{size}x" 32;\nconnectAttr "sum.output{size}" "held.{into}";\n'
                )
                values = MaEval(scene)
                self.assertTrue(values.works_out(scene.find("sum")[0], f"output{size}"))
                self.assertEqual(MaUnread(scene, values).motion(), {})


class TestSlerp(unittest.TestCase):
    #: ``(one, other, share, angle interpolation, what Maya 2025 gives)``.
    MEASURED = (
        ((-0.157221, 0.026538, -0.078027, 0.062352), (0.075432, -0.260683, -0.292099, 0.202481), 0.018708, 0, (-0.154886, 0.018934, -0.086449, 0.068183)),
        ((-0.787093, -0.596739, 1.433392, 0.063382), (0.145291, -1.465628, -0.254369, 0.239896), -0.459894, 0, (-0.938867, 0.158507, 1.704143, -0.063354)),
        ((-1.433453, -1.31827, 0.528061, 1.389917), (-0.746633, -0.131064, 0.278016, -0.539924), 0.22791, 0, (-1.361027, -1.108183, 0.502147, 0.993286)),
        ((0, 0, 0, 1.0), (-0.099833, 0, 0, -0.995004), 0.3, 0, (0.029996, 0.0, 0.0, 0.99955)),
        ((0.166578, 0.648128, -0.359286, -1.260296), (-0.964332, -0.380176, 0.313305, 0.847866), 0.260529, 1, (0.374416, 0.578319, -0.347306, -1.152846)),
        ((0, 0, 0, 1.0), (-0.003, 0, 0, -0.999996), 0.3, 1, (0.0009, 0.0, 0.0, 0.999999)),
        ((-0.724131, -0.938443, 0.614203, 1.075787), (1.19928, -0.734976, 1.095297, -0.55975), 0.346591, 2, (-1.180463, -0.412003, -0.030295, 1.157049)),
        ((0, 0, 0, 1.0), (0.003, 0, 0, 0.999996), 0.3, 2, (0.0009, 0.0, 0.0, 0.999999)),
    )  # fmt: skip

    def test_quaternions_of_any_length(self):
        """Bug, fixed 2026-12-24: two whose dot passes 1 (none of a turn's) were swept by an
        angle there is not; Maya mixes them, as it does two on one line."""
        for one, other, share, way, gives in self.MEASURED:
            held = {**{f"input1Quat{a}": v for a, v in zip("XYZW", one)}, **{f"input2Quat{a}": v for a, v in zip("XYZW", other)}, "inputT": share}
            for axis, want in zip("XYZW", gives):
                with self.subTest(one=one, other=other, axis=axis):
                    self.assertAlmostEqual(RigExpr.value(MaQuaternions.given("quatSlerp", f"outputQuat{axis}", 0, way), held), want, 5)


class TestClusters(_Case):
    """What moves a curve: its points stand where Maya's do, or it is said that they do not."""

    BODY = (
        'createNode transform -n "over";\n\tsetAttr ".t" -type "double3" 1 0 0 ;\n\tsetAttr ".r" -type "double3" 0 0 90 ;\n'
        'createNode transform -n "ctl" -p "over";\n\tsetAttr ".t" -type "double3" 0 2 0 ;\n\tsetAttr ".s" -type "double3" 3 1 1 ;\n\tsetAttr ".sp" -type "double3" 1 0 0 ;\n\tsetAttr ".rp" -type "double3" 1 0 0 ;\n'
        'createNode clusterHandle -n "ctlShape" -p "ctl";\n'
        'createNode transform -n "line";\n'
        'createNode nurbsCurve -n "lineShape" -p "line";\n'
        'createNode nurbsCurve -n "lineShapeOrig" -p "line";\n\tsetAttr ".io" yes;\n\tsetAttr ".cc" -type "nurbsCurve" 1 3 0 no 3 4 0 1 2 3 4 0 0 0 1 0 0 2 0 0 3 0 0;\n'
        'createNode %s -n "moves";\n\tsetAttr ".ip[0].gtg" -type "string" "*";\n%s'
        'connectAttr "lineShapeOrig.ws" "moves.ip[0].ig";\nconnectAttr "moves.og[0]" "lineShape.cr";\n'
    )
    WIRED = 'connectAttr "ctl.wm" "moves.ma";\nconnectAttr "ctlShape.x" "moves.x";\n'

    def line(self, *said, kind="cluster"):
        scene = self.parse(self.BODY % (kind, "".join(f"\t{one};\n" for one in said)) + (self.WIRED if kind == "cluster" else ""))
        values = MaEval(scene)
        return scene, values, MaCurveShape.of(values, scene.find("lineShape")[0], "local")

    def test_a_whole_point_rides_its_handle(self):
        _scene, _values, curve = self.line()
        # x sized 3 times about 1, moved 2 along y, then what it hangs under: a quarter turn, and 1 along x
        for got, x in zip(curve.points, (-2.0, 1.0, 4.0, 7.0)):
            for a, b in zip(got, (-1.0, x, 0.0)):
                self.assertAlmostEqual(a, b, 6)

    def test_one_of_a_share_rides_all_of_what_the_handle_hangs_under(self):
        _scene, _values, curve = self.line('setAttr ".wl[0].w[0:3]"  1 0.5 0 0')
        for got, want in zip(curve.points, ((-1.0, -2.0), (0.0, 1.0), (1.0, 2.0), (1.0, 3.0))):
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, 6)

    def test_what_moves_a_curve_otherwise_is_said(self):
        """Bug, fixed 2026-12-24: a curve a lattice bends played as it was drawn, unsaid."""
        for kind, count in (("cluster", 0), ("ffd", 1), ("sculpt", 1)):
            with self.subTest(kind):
                scene, values, _curve = self.line(kind=kind)
                said = MaUnread(scene, values).sentences()
                self.assertEqual(sum("arrives as it was before what only Maya works out" in one for one in said), count, said)


if __name__ == "__main__":
    unittest.main()

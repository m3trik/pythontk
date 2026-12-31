# !/usr/bin/python
# coding=utf-8
"""A mesh that numbers of its modeling history play, as a blend shape in the text itself
(``ma_played_steps``), beside where Maya 2025 has its points, and what rides it, at some frames."""

import gzip
import json
import os
import tempfile
import unittest

import numpy as np

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class _Case(unittest.TestCase):
    def load(self, name):
        with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as fh:
            return ptk.MaText.parse(fh.read())

    def points(self, values, name):
        """Where each point of the mesh *name* is, in its own space."""
        kids = [values.scene.nodes[uid] for uid in values.scene.find(name)[0].children]
        shape = next(kid for kid in kids if kid.type == "mesh" and not values.get(kid, "intermediateObject"))
        return np.array(MaDeforms.points(values, shape))[:, :3]

    def told(self, scene, held):
        """*held*, of each mesh by its id, by the name of its node."""
        return {scene.nodes[scene.nodes[uid].parents[0]].name: said for uid, said in held.items()}

    def folded(self, scene):
        """*scene* with such numbers folded, and that."""
        read = ptk.MaTextScene(scene)
        steps = ptk.MaPlayedSteps(read)
        steps.fold()
        return read.values, steps


class TestScene(_Case):
    #: What no shape does, and the numbers that would move it.
    STOOD = {
        "counted": {"points": ["polySphere1.subdivisionsAxis"]},  # how many faces
        "spun": {"points": ["polyMoveFace3.rotateY"]},  # a turn, no straight line
        "scaled": {"other moves": ["polyMoveFace4.scaleX"]},  # how far one goes is the other's
        "edges": {"hard edges": ["polySoftEdge2.angle"]},
        "slid": {"UVs": ["polyMoveUV1.translateU"]},
        "counted_on": {"points": ["polySphere1.subdivisionsAxis"]},  # what another mesh gives it
    }

    def setUp(self):
        self.scene = self.load("ma_played_steps")
        with gzip.open(os.path.join(FIXTURES, "ma_played_steps.json.gz"), "rt") as fh:
            self.truth = json.load(fh)

    def test_each_goes_as_in_maya_by_a_blend_shape(self):
        """Bug, fixed 2026-12-30: such a mesh stood still, as at the frame it was read at. Keyed,
        wired, driven by a key, by math, by a formula, by a layer, or turned by hand; several numbers at
        once; one over a skin, or under one, or under a blend shape of the scene's own; one of a step
        two meshes are made by, and of a mesh another takes its points from."""
        values, _steps = self.folded(self.scene)
        off = {}
        for frame, said in self.truth.items():
            if frame.endswith("turned"):  # by hand, what nothing plays
                for plug, number in (("wide", 3.0), ("up", -1.0)):
                    self.scene.put(self.scene.find("free")[0], plug, number)
                values.forget()
            values.go(float(frame.split()[0]))
            for name, want in said["points"].items():
                if not {"points", "other moves"} & set(self.STOOD.get(name, ())):
                    off[f"{name}'s points"] = max(off.get(f"{name}'s points", 0.0), float(np.abs(self.points(values, name) - want).max()))
            for name, want in said["nodes"].items():
                if name.replace("_pin", "") not in self.STOOD:
                    off[name] = max(off.get(name, 0.0), float(np.abs(np.ravel(values.world(self.scene.find(name)[0])) - want).max()))
        self.assertEqual({name: by for name, by in off.items() if by > 1e-4}, {})
        self.assertGreater(len(off), 50)

    def test_what_no_shape_does_stands_still_and_is_told_of(self):
        """A mesh by its points, or by the one thing of it that would play; each with its numbers held."""
        values, steps = self.folded(self.scene)
        self.assertEqual(self.told(self.scene, steps.stood), self.STOOD)
        self.assertEqual([plug for node in self.scene.nodes.values() if node.type.startswith("poly") for plug in node.sources if values.source(node, plug)[0].is_time_curve], [])
        self.assertEqual(ptk.MaUnread(self.scene, values).stood(steps.stood), [
            "3 meshes (counted, spun, counted_on) stand still, as at frame 1: only Maya plays a step of the history (polySphere1.subdivisionsAxis, polyMoveFace3.rotateY). "
            "What rides there keeps its place on that: counted_pin, spun_pin, counted_on_pin.",
            "1 mesh (scaled) keeps its other moves still, as at frame 1: only Maya plays a step of the history (polyMoveFace4.scaleX). What rides there keeps its place on that: scaled_pin.",
            "1 mesh (edges) keeps its hard edges still, as at frame 1: only Maya plays a step of the history (polySoftEdge2.angle). What rides there keeps its place on that: edges_pin.",
            "1 mesh (slid) keeps its UVs still, as at frame 1: only Maya plays a step of the history (polyMoveUV1.translateU). What rides there keeps its place on that: slid_pin.",
        ])  # fmt: skip

    def test_the_text_says_it_all(self):
        """The mesh that states its own points among it, some of them moved by hand: written and read again."""
        values, _steps = self.folded(self.scene)
        again, steps = self.folded(ptk.MaText.parse("".join(self.scene.stated()).encode()))
        self.assertEqual(steps.stood, {})
        for held in (values, again):
            held.go(5.0)
        for name in self.truth["1"]["points"]:
            np.testing.assert_array_equal(self.points(values, name), self.points(again, name))

    def test_each_rests_the_same_wherever_the_file_was_saved(self):
        """Bug, fixed 2026-12-30: a mesh rested, and what no shape follows was held, as at the frame the file was saved
        at, where all else of a scene is measured at one of its own."""
        with gzip.open(os.path.join(FIXTURES, "ma_played_steps.ma.gz"), "rt", encoding="utf-8") as fh:
            before, clock, after = fh.read().partition("select -ne :time1;")
        told = []
        for saved in (1, 12):
            now = after.replace('".o" 1;', f'".o" {saved};', 1).replace('".unw" 1;', f'".unw" {saved};', 1)
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "scene.ma")
                with open(path, "w", encoding="utf-8", newline="\n") as out:
                    out.write(before + clock + now)
                reading = ptk.MaReading(path)
            self.assertEqual((reading.values.saved_frame, reading.values.stands_at), (float(saved), 1.0))
            told.append({node.name: dict(node.values) for node in reading.text.nodes.values() if node.type in ("mesh", "polySphere", "polyMoveFace")})
        self.assertEqual([name for name, said in told[0].items() if said != told[1][name]], [])

    def test_what_rides_one_that_stands_still_stays_live(self):
        """Decided 2026-12-30: nothing is keyed for a fault that is the mesh's."""
        self.folded(self.scene)
        graph = MaRigReading(ptk.MaTextScene(self.scene)).graph()
        self.assertEqual([record["provenance"] for record in graph["records"] if record["op"] == "opaque"], [])
        self.assertLessEqual({f"/{name}_pin" for name in self.STOOD}, {record["target"].get("id") for record in graph["records"] if record["op"] == "rivet"})

    def test_a_history_nothing_plays_is_left_as_it_is(self):
        """Where its steps read, by a wire from where the mesh stands, only what a manipulator shows;
        where whether the mesh is seen plays; and where a set calls its part of one by a number."""
        for name in ("ma_point_steps", "ma_shown", "ma_rivets_faces"):
            with self.subTest(name):
                scene = self.load(name)
                was = {uid: (dict(node.sources), dict(node.values)) for uid, node in scene.nodes.items()}
                _values, steps = self.folded(scene)
                self.assertEqual(steps.stood, {})
                self.assertEqual({uid: (node.sources, node.values) for uid, node in scene.nodes.items()}, was)

    def test_a_matrix_that_plays_is_held(self):
        """A step that takes a mesh where a node goes stretches it as no one shape does."""
        scene = self.load("ma_rivets_steps")
        values, steps = self.folded(scene)
        self.assertEqual(steps.stood, {scene.find("turnedShape")[0].id: {"points": ["its_matrix.transform"]}})
        stood = [self.points(values, "turned") for frame in (1.0, 9.0) for _gone in (values.go(frame),)]
        np.testing.assert_array_equal(*stood)


class TestHeldAgainstTheHistory(_Case):
    """The shapes a mesh's numbers become are held against its history, all at once, over what the scene plays."""

    #: What of a mesh does not go as Maya has it, and the number that is told of.
    STOOD = {
        # out of the law its step has as the mesh rests
        "offset_and_ltz": {"other moves": ["polyMoveFace1.offset"]},
        "weight_keyed": {"points": ["polyMoveFace2.weight"]},
        "attraction_keyed": {"points": ["polyMoveFace3.attraction"]},
        "state_keyed": {"points": ["polyMoveVertex2.nodeState"]},
        # under a step that lays something by where the points stand
        "tweak_then_project": {"UVs": ["polyTweak4.tweak[5].tweakY"]},
        "tweak_then_soft": {"hard edges": ["polyTweak5.tweak[5].tweakY"]},
        # beside another
        "move_two_steps": {"other moves": ["polyMoveVertex5.scaleY"]},
        "scale_and_width": {"other moves": ["polyMoveFace5.scaleX"]},
        "ltz_and_size": {"other moves": ["polyCube3.width"]},
        "pipe_both": {"other moves": ["polyPipe1.thickness"]},
        "pipe_far": {"other moves": ["polyPipe2.thickness"]},
        "pose_share": {"other moves": ["tweak1.envelope"]},
        "two_by_hand": {"other moves": ["polyMoveVertex8.scaleY"]},
        # past the least a size may be
        "negative": {"points": ["polyPlane12.height"]},
        "from_nothing": {"points": ["polySphere1.radius"]},
        "to_nothing": {"points": ["polyPyramid1.sideLength"]},
    }

    def setUp(self):
        self.scene = self.load("ma_played_laws")
        with gzip.open(os.path.join(FIXTURES, "ma_played_laws.json.gz"), "rt") as fh:
            self.truth = json.load(fh)

    def off(self, values, name, want):
        """What of the mesh *name* is not as Maya has it."""
        kids = [values.scene.nodes[uid] for uid in values.scene.find(name)[0].children]
        mesh = ptk.MaMesh.of(values, next(kid for kid in kids if kid.type == "mesh" and not values.get(kid, "intermediateObject")))
        points, uvs = np.array(want["points"]), np.array(want["uvs"])
        return {what for what, right in (
            ("points", np.abs(self.points(values, name) - points).max() < 1e-4),
            ("hard edges", [at for at, edge in enumerate(mesh.edges) if edge[2]] == want["hard"]),
            ("UVs", np.abs(np.array(mesh.uv_sets[0][1])[:, :2] - uvs).max() < 1e-4),
        ) if not right}  # fmt: skip

    def test_a_mesh_is_mayas_or_what_of_it_is_not_is_told(self):
        """Bug, fixed 2026-12-30: each number was tried by itself, at a few values of its own, so one that moves the mesh
        only beside another, takes its step out of its law, or stands under another step landed wrong and unsaid."""
        values, steps = self.folded(self.scene)
        stood, off = self.told(self.scene, steps.stood), {}
        for frame in ("1", "4", "10", "16", "24"):
            values.go(float(frame))
            for name, want in self.truth[frame].items():
                off.setdefault(name, set()).update(self.off(values, name, want))
        self.assertEqual({name: {"points" if word == "other moves" else word for word in words} for name, words in stood.items() if name != "two_by_hand"}, {name: words for name, words in off.items() if words})
        self.assertEqual(stood, self.STOOD)

    def test_what_a_hand_moves_goes_on_and_where_it_ends_is_told(self):
        """Bug, fixed 2026-12-30: it stopped at ten times where it stood, unsaid."""
        values, steps = self.folded(self.scene)
        ends = {name: {plug: tuple(round(end, 6) for end in both) for plug, both in said.items()} for name, said in self.told(self.scene, steps.follows).items()}
        self.assertEqual(ends, {
            "by_hand": {"polyMoveVertex6.translateY": (-1000.0, 1000.0)},
            "by_attr": {"polyPlane15.height": (0.00001, 1000.1)},
            "pipe_by_hand": {"polyPipe3.thickness": (-999.8, 0.3)},
            "two_by_hand": {"polyMoveVertex7.translateY": (-1000.0, 1000.0)},
        })  # fmt: skip
        self.assertEqual(ptk.MaUnread(self.scene, values).followed({at: held for at, held in steps.follows.items() if "polyPipe3.thickness" in held}), [
            "1 mesh (pipe_by_hand) goes with a number of the history that a hand moves only as far as it was tried (polyPipe3.thickness from -999.8 to 0.3): "
            "there a shape's value ends, or Maya's step does another thing."
        ])  # fmt: skip
        for turned, said in self.truth["hand"].items():
            for plug, number in json.loads(turned):
                name, _dot, attr = plug.partition(".")
                self.scene.put(self.scene.find(name)[0], {"ty": "translateY"}.get(attr, attr), number)
            values.forget()
            for name, want in said.items():
                with self.subTest(f"{name} at {turned}"):
                    self.assertEqual(self.off(values, name, want), set())

    def test_a_layer_goes_on_playing(self):
        """Bug, fixed 2026-12-30: what a layer plays of such a number came by math, which another app has to bake."""
        values, _steps = self.folded(self.scene)
        (blend,) = (node for node in self.scene.nodes.values() if node.type == "blendShape" and any(self.scene.nodes[uid].type.startswith("animBlendNode") for uid, _plug in node.sources.values()))
        under, over = values.layers.of(blend, "weight[0]")
        self.assertEqual((under[0], over[0].name), (None, "layered_L"))
        self.assertEqual([len(given.keys) for _layer, given in (under, over)], [2, 2])


class TestAtAKey(_Case):
    #: A pipe whose wall is thicker than its radius at one key alone, and by a hair: there the step makes another shape.
    TEXT = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
createNode transform -n "a";
createNode mesh -n "aShape" -p "a";
createNode polyPipe -n "p";
	setAttr ".h" 2;
	setAttr ".sa" 6;
	setAttr ".sc" 0;
createNode animCurveTL -n "k0";
	setAttr -s 4 ".ktv[0:3]" 1 1 10 {least} 12 1 24 3;
createNode animCurveTL -n "k1";
	setAttr -s 4 ".ktv[0:3]" 1 0.8 10 0.99 12 0.9 24 2.5;
connectAttr "k0.o" "p.r";
connectAttr "k1.o" "p.t";
connectAttr "p.out" "aShape.i";
"""

    def test_each_key_is_held_however_near_another_place(self):
        for least, stood in ((0.97, {"a": {"other moves": ["p.thickness"]}}), (0.995, {})):
            scene = ptk.MaText.parse(self.TEXT.format(least=least).encode())
            _values, steps = self.folded(scene)
            self.assertEqual(self.told(scene, steps.stood), stood)


class TestEachTry(_Case):
    #: A cube whose edges a step softens until it is switched off, a step under it that something plays too.
    TEXT = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
createNode transform -n "a";
createNode mesh -n "aShape" -p "a";
createNode polyCube -n "p";
createNode polyMoveVertex -n "m";
	setAttr ".ics" -type "componentList" 1 "vtx[0:7]";
createNode polySoftEdge -n "s";
	setAttr ".uopa" yes;
	setAttr ".ics" -type "componentList" 1 "e[*]";
	setAttr ".a" 180;
createNode animCurveTL -n "k0";
	setAttr -s 2 ".ktv[0:1]" 1 0 24 2;
createNode animCurveTU -n "k1";
	setAttr -s 2 ".ktv[0:1]" 1 0 24 1;
	setAttr -s 2 ".kot[0:1]"  5 5;
connectAttr "k0.o" "m.ty";
connectAttr "k1.o" "s.nds";
connectAttr "p.out" "m.ip";
connectAttr "m.out" "s.ip";
connectAttr "s.out" "aShape.i";
"""

    def test_one_leaves_nothing_on_the_next(self):
        scene = ptk.MaText.parse(self.TEXT.encode())
        values, steps = self.folded(scene)
        self.assertEqual(self.told(scene, steps.stood), {"a": {"hard edges": ["s.nodeState"]}})
        values.go(24.0)
        np.testing.assert_allclose(self.points(values, "a")[0], (-0.5, 1.5, 0.5), atol=1e-9)


class TestCurve(_Case):
    """A curve whose own points something plays."""

    def setUp(self):
        self.scene = self.load("ma_point_keys")
        with gzip.open(os.path.join(FIXTURES, "ma_point_keys.json.gz"), "rt") as fh:
            self.truth = json.load(fh)

    def drawn(self, name):
        return next(self.scene.nodes[uid] for uid in self.scene.find(name)[0].children if self.scene.is_a(self.scene.nodes[uid], "nurbsCurve"))

    def test_each_point_goes_as_in_maya_by_a_blend_shape(self):
        """Bug, fixed 2026-12-30: such a curve stood still, unsaid. Keyed, with a history or none, open, closed or
        of Beziers; wired to where two controls stand, or to a number of one; over a blend shape of its own;
        and one its history makes wider."""
        values, steps = self.folded(self.scene)
        self.assertEqual(steps.stood, {})
        moved, off = self.truth.pop("moved"), {}
        for frame, said in self.truth.items():
            values.go(float(frame))
            for name in (name for name in said if name.endswith(".cv")):
                have = MaCurveShape.of(values, self.drawn(name[:-3]), "worldSpace[0]").points
                want = np.reshape(said[name], (-1, 3))
                off[name] = max(off.get(name, 0.0), float(np.abs(np.array(have)[: len(want)] - want).max()))
        self.assertEqual({name: by for name, by in off.items() if by > 1e-4}, {})
        self.assertEqual((len(off), bool(moved)), (8, True))

    #: A circle whose radius and sweep are keyed, a point of it wired to where a control stands.
    TEXT = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
createNode transform -n "hand";
createNode transform -n "ring";
createNode nurbsCurve -n "ringShape" -p "ring";
	setAttr -s 11 ".cp";
createNode makeNurbCircle -n "made";
	setAttr ".nr" -type "double3" 0 0 1 ;
createNode animCurveTL -n "k0";
	setAttr -s 2 ".ktv[0:1]" 1 1 24 3;
createNode animCurveTA -n "k1";
	setAttr -s 2 ".ktv[0:1]" 1 360 24 {sweep};
connectAttr "k0.o" "made.r";
connectAttr "k1.o" "made.sw";
connectAttr "hand.ty" "ringShape.cp[1].yv";
connectAttr "made.oc" "ringShape.cr";
"""

    def test_its_history_is_held_against_what_its_shape_makes_of_it_as_a_meshs_is(self):
        """Its points beside that need no trying: each goes straight, however far and whatever the rest does. (It was
        followed ten meters, until 2026-12-30.) Maya's blend shape stays as it is until a weight has moved by 1e-5, and
        a shape's value ends at 10 in another app: a hundredth of a centimeter moves it, and a hundred meters are followed.
        A number of its history that a hand moves is told of."""
        for sweep, stood in ((360, {}), (180, {"ring": {"other moves": ["made.sweep"]}})):
            self.scene = ptk.MaText.parse(self.TEXT.format(sweep=sweep).encode())
            values, steps = self.folded(self.scene)
            self.assertEqual(self.told(self.scene, steps.stood), stood)
            self.assertEqual(steps.follows, {})
            weights = []
            for by in (0.0, 0.01, 10000.0):
                self.scene.put(self.scene.find("hand")[0], "ty", by)
                values.forget()
                shape = next(node for node in self.scene.nodes.values() if node.type == "blendShape")
                weights.append([values.number(shape, f"weight[{at}]") for at in range(2)])
            (small,), (far,) = ([abs(to - at) for at, to in zip(weights[0], now) if to != at] for now in weights[1:])
            self.assertGreaterEqual(small, 1e-5 - 1e-12)
            self.assertLessEqual(far, 10.0)
            self.scene.put(self.scene.find("hand")[0], "ty", 40000.0)
            values.forget()
            for frame, size in ((1.0, 1.0), (24.0, 3.0)):
                values.go(frame)
                points = MaCurveShape.of(values, self.drawn("ring")).points
                np.testing.assert_allclose(points[:3], [(0.783612 * size, 0.783612 * size, 0), (0, 1.108194 * size + 40000, 0), (-0.783612 * size, 0.783612 * size, 0)], atol=1e-5)
        self.scene = ptk.MaText.parse(self.TEXT.format(sweep=360).replace('connectAttr "k0.o" "made.r"', 'connectAttr "hand.tx" "made.r"').encode())
        values, steps = self.folded(self.scene)
        self.assertEqual(ptk.MaUnread(self.scene, values).followed(steps.follows), [
            "1 curve (ring) goes with a number of the history that a hand moves only as far as it was tried (made.radius from -1000 to 1000): "
            "there a shape's value ends, or Maya's step does another thing."
        ])  # fmt: skip

    def test_what_a_hand_moves_far_moves_its_point_by_no_more_than_a_weight_holds(self):
        """The other application stops a weight at ten."""
        values, _steps = self.folded(self.scene)
        self.scene.put(self.scene.find("knee")[0], "tz", -900.0)
        values.forget()
        blend = values.source(self.drawn("lead"), "create")[0]
        self.assertAlmostEqual(MaCurveShape.of(values, self.drawn("lead"), "worldSpace[0]").points[0][2], -900.0, 3)
        self.assertLessEqual(max(abs(values.number(blend, f"weight[{at}]")) for at in range(6)), 10.0)

    def test_the_points_of_one_of_several_curves_play_alone(self):
        """Bug, fixed 2026-12-30: they stood still, and were told of. What bends an object of the other
        application bends all it draws, so the one that plays gets an object of its own (``MaManyShapes``)."""
        self.scene.make("nurbsCurve", "more", self.scene.find("line")[0]).values.update(self.drawn("line").values)
        read = ptk.MaTextScene(self.scene)
        steps = ptk.MaPlayedSteps(read)
        steps.fold()
        self.assertEqual(steps.stood, {})
        many = ptk.MaManyShapes(read)
        many.part()
        self.assertEqual([self.scene.nodes[uid].name for uid in many.parted], ["more"])
        self.assertEqual(len(MaCurveShape.worn(read.values, self.drawn("line")).deforms), 1)
        self.assertEqual(MaCurveShape.worn(read.values, self.drawn("more")).deforms, [])


class TestKeyedAndStill(_Case):
    #: A pipe keyed throughout, of which only how thick its wall is changes.
    TEXT = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
createNode transform -n "a";
createNode mesh -n "aShape" -p "a";
createNode polyPipe -n "p";
	setAttr ".h" 2;
	setAttr ".sc" 0;
createNode animCurveTL -n "k0";
	setAttr -s 2 ".ktv[0:1]" 1 1 24 1;
createNode animCurveTL -n "k1";
	setAttr -s 2 ".ktv[0:1]" 1 0.2 24 0.95;
createNode animCurveTU -n "k2";
	setAttr -s 2 ".ktv[0:1]" 1 6 24 6;
connectAttr "k0.o" "p.r";
connectAttr "k1.o" "p.t";
connectAttr "k2.o" "p.sa";
connectAttr "p.out" "aShape.i";
"""

    def test_one_that_never_changes_is_not_told_of_nor_stops_another(self):
        scene = ptk.MaText.parse(self.TEXT.encode())
        rows = []
        for fold in (False, True):
            values, steps = self.folded(scene) if fold else (ptk.MaEval(scene), None)
            values.go(24.0)
            rows.append(self.points(values, "a"))
        self.assertEqual((steps.stood, steps.follows), ({}, {}))
        np.testing.assert_allclose(*rows, atol=1e-6)


class TestUnits(_Case):
    #: A plane 4 cm wide whose height, how far a step moves two points, and where a point was put are keyed.
    TEXT = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l {unit} -a degree -t film;
createNode transform -n "a";
createNode mesh -n "aShape" -p "a";
	setAttr -s 2 ".pt";
	setAttr ".pt[1]" -type "float3" 0 {a} 0;
createNode polyPlane -n "p";
	setAttr ".w" {b};
	setAttr ".sw" 2;
	setAttr ".sh" 2;
createNode polyMoveVertex -n "m";
	setAttr ".ics" -type "componentList" 1 "vtx[3:4]";
createNode animCurveTL -n "k0";
	setAttr -s 2 ".ktv[0:1]" 1 {b} 11 {c};
createNode animCurveTL -n "k1";
	setAttr -s 2 ".ktv[0:1]" 1 0 11 {a};
createNode animCurveTL -n "k2";
	setAttr -s 2 ".ktv[0:1]" 1 {a} 11 {c};
connectAttr "k0.o" "p.h";
connectAttr "k1.o" "m.ltz";
connectAttr "k2.o" "aShape.pt[1].px";
connectAttr "p.out" "m.ip";
connectAttr "m.out" "aShape.i";
"""

    def test_one_saved_in_another_unit_goes_the_same(self):
        rows = {}
        for unit, by in (("centimeter", 1.0), ("meter", 0.01)):
            values, steps = self.folded(ptk.MaText.parse(self.TEXT.format(unit=unit, a=0.5 * by, b=4 * by, c=2 * by).encode()))
            self.assertEqual(steps.stood, {})
            for frame in (1.0, 6.0, 11.0):
                values.go(frame)
                rows.setdefault(frame, []).append(self.points(values, "a"))
        for ours, theirs in rows.values():
            np.testing.assert_allclose(ours, theirs, atol=1e-9)
        np.testing.assert_allclose(rows[11.0][0][[0, 1, 4]], [(-2, 0, 1), (2, 0.5, 1), (0, 0.5, 0)], atol=1e-9)

    def test_each_is_called_with_no_namespace(self):
        """Bug: a point's was called by its node with the namespace in it (``one_aShape_pnts_1_pntx``), as no attribute of
        Maya's is, and as the same scene without one does not call it."""
        rows = []
        for space in ("", "one:", "one:two:"):
            scene = ptk.MaText.parse(self.TEXT.format(unit="centimeter", a=0.5, b=4, c=2).encode())
            for node in list(scene.nodes.values()):
                scene.rename(node, space + node.name)
            self.folded(scene)
            blend = next(node for node in scene.nodes.values() if node.type == "blendShape")
            rows.append(sorted(ptk.MaShapeWeights.aliases(blend.values["attributeAliasList"]).values()))
        self.assertEqual(rows, [["aShape_pnts_1_pntx", "height", "localTranslateZ"]] * 3)

    def test_two_that_differ_by_their_namespace_alone_are_called_by_it(self):
        lines = self.TEXT.format(unit="centimeter", a=0.5, b=4, c=2).replace(".ltz", ".ty").replace('"m', '"one:m').replace('connectAttr "one:m.out" "aShape.i";', """createNode polyMoveVertex -n "two:m";
	setAttr ".ics" -type "componentList" 1 "vtx[1:2]";
connectAttr "one:m.out" "two:m.ip";
connectAttr "k1.o" "two:m.ty";
connectAttr "two:m.out" "aShape.i";""")
        scene = ptk.MaText.parse(lines.encode())
        self.assertEqual(self.folded(scene)[1].stood, {})
        blend = next(node for node in scene.nodes.values() if node.type == "blendShape")
        self.assertEqual(sorted(ptk.MaShapeWeights.aliases(blend.values["attributeAliasList"]).values())[2:], ["one_m_translateY", "two_m_translateY"])

    def test_what_a_control_sets_goes_the_same_in_any_unit(self):
        """Bug, fixed 2026-12-30: how far a target goes for each centimeter was written as a length in the unit the
        scene is worked in: points wired to a control, or a step one sets, 198 m off in a scene in meters."""
        for name in ("ma_units_m", "ma_units_mm"):
            self.scene, off = self.load(name), {}
            with gzip.open(os.path.join(FIXTURES, f"{name}.json.gz"), "rt") as fh:
                truth = json.load(fh)
            truth.pop("moved")
            values, steps = self.folded(self.scene)
            self.assertEqual(steps.stood, {})
            for frame, said in truth.items():
                values.go(float(frame))
                for plug in (plug for plug in said if "." in plug):
                    node = self.scene.find(plug.partition(".")[0])[0]
                    shape = next(kid for kid in map(self.scene.nodes.get, node.children) if not values.get(kid, "intermediateObject"))
                    have = MaCurveShape.of(values, shape).points if plug.endswith(".cv") else MaDeforms.points(values, shape)
                    have, want = [ptk.MaMatrix.point(point, values.world(node)) for point in have], np.reshape(said[plug], (-1, 3))
                    off[plug] = max(off.get(plug, 0.0), float(np.abs(np.array(have) - want).max()))
            self.assertEqual({plug: by for plug, by in off.items() if by > 1e-4}, {}, name)
            self.assertEqual(len(off), 6)


if __name__ == "__main__":
    unittest.main()

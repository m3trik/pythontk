# !/usr/bin/python
# coding=utf-8
"""What rides a mesh at a place of its map (``MaRivet``), held against real Maya: each scene's
``.json`` is where Maya 2025 stood its nodes at five frames."""

import gzip
import json
import math
import os
import re
import unittest
from collections import Counter
from unittest import mock

from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph
from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify
from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_rigging import MaRigBuilder
from pythontk.file_utils.ma_file.ma_rivets import MaRivet
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_shapes import MaMesh
from pythontk.file_utils.ma_file.ma_text import MaText
from pythontk.file_utils.ma_file.ma_unread import MaUnread

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class _Case(unittest.TestCase):
    #: What only Maya places: a follicle past the edge of its map, with nothing playing its place.
    MAYAS = {"off_f"}
    #: What turns a bone of ``ma_rivets_faces`` so far, at one frame alone, that a face crosses itself.
    CROSSES = 'setAttr -s 5 ".ktv[0:4]" 1 0 14 0 15 170 16 0 24 0'

    def load(self, name):
        with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as fh:
            scene = MaText.parse(fh.read())
        with gzip.open(os.path.join(FIXTURES, f"{name}.json.gz"), "rt") as fh:
            return scene, json.load(fh)

    def rivets(self, scene):
        return [node for node in scene.nodes.values() if node.type in MaRivet.LAST]

    def stand(self, scene, truth, leave=()):
        values, off = MaEval(scene), {}
        for frame, rows in truth.items():
            values.go(float(frame))
            for name, want in rows.items():
                if name not in leave:
                    got = values.world(scene.find(name)[0])
                    far = RigVerify.worst(abs(a - b) for a, b in zip(got, want))
                    if far > 1e-4:
                        off[name] = max(off.get(name, 0.0), round(far, 5))
        self.assertEqual(off, {})


class TestStands(_Case):
    def test_each_stands_as_in_maya(self):
        """Kinds, maps, hard edges, locked normals, ways to weigh them, mirrored and skewed
        meshes, one a skin bends, places on an edge and a point of the map; offsets, rotate
        orders, pivots, keyed and driven places."""
        self.stand(*self.load("ma_rivets"))

    def test_so_does_one_under_a_mirrored_or_an_uneven_parent(self):
        """Bug, fixed 2026-12-25: a point on poly constraint there was worked out as in the world, and
        taken into its parent: two of its axes ran backward in a mirror, all leaned under an uneven size."""
        self.stand(*self.load("ma_rivets_hung"))

    def test_so_does_one_on_several_or_on_none(self):
        """Bugs, fixed 2026-12-28: only Maya placed what rides several meshes, at the mean of their
        places and ways; what stands off the map of its mesh (a follicle where that is, a
        constraint at its rest, by no offset; of several, those before it alone count); and what
        is on a face of more than four corners that is flat, its map laid evenly on it."""
        self.stand(*self.load("ma_rivets_mixed"))
        scene, _truth = self.load("ma_rivets_mixed")
        self.assertEqual({scene.nodes[uid].name for uid in MaUnread(scene, MaEval(scene)).motion()}, set())

    def test_so_does_one_on_a_bent_face_of_many_corners(self):
        """Bug, fixed 2026-12-29: how Maya cuts such a face into triangles was not known, and one whose
        place is keyed onto it was not named. Of five to twelve corners, drawn in and not, still and
        bent by a skin, where each frame may cut it another way."""
        scene, truth = self.load("ma_rivets_faces")
        self.stand(scene, truth)
        self.assertEqual(MaUnread(scene, MaEval(scene)).motion(), {})

    def test_one_that_never_lets_go_needs_no_rest(self):
        """Bug, fixed 2026-12-29: one told not to rest was refused for any key of its place or weight,
        though none took it off its mesh; and one mixed with its node's keys angle by angle
        lost the angles it rests at past half a turn."""
        scene, truth = self.load("ma_rivets_rests")
        self.stand(scene, truth)
        self.assertEqual(MaUnread(scene, MaEval(scene)).motion(), {})
        graph = MaRigReading(MaTextScene(scene)).graph()
        self.assertEqual([record["provenance"] for record in graph["records"] if record["op"] == "opaque"], [])
        self.assertEqual(Counter(record["op"] for record in graph["records"])["rivet"], len(self.rivets(scene)))

    def test_one_that_does_not_rest_is_let_go_where_only_maya_knows(self):
        """Told not to rest (``enableRestPosition``), Maya leaves it where it last was."""
        for name, kept in (("let_go", 14.0), ("off_and_on", 12.0)):
            with self.subTest(name):
                scene, _truth = self.load("ma_rivets_mixed")
                (node,), values = scene.find(f"{name}_ride"), MaEval(scene)
                scene.put(node, "enableRestPosition", False)
                self.assertNotIn(f"/{name}", [record["target"].get("id") for record in MaRigReading(MaTextScene(scene)).graph()["records"] if record["op"] == "rivet"])
                stood = []
                for frame in (1.0, kept):
                    values.go(frame)
                    stood.append(MaRivet.stands(values, node) is not None)
                self.assertEqual(stood, [True, False])
                self.assertEqual(list(MaUnread(scene, values).motion()), [scene.find(name)[0].id])

    def test_one_on_a_face_that_comes_to_cross_itself_is_only_mayas(self):
        """Bug, fixed 2026-12-29: the mesh was asked before anything bends it, so what rides a face
        that crosses itself for a frame alone was taken over, stood off there, and no word said so."""
        scene, _truth = self.load("ma_rivets_faces")
        scene.say(scene.find("bone2_rotateZ")[0], self.CROSSES)
        values, lost = MaEval(scene), {"kfol4", "kfol4slid", "kcon4", "kcon4slid"}
        named = lambda nodes: {node.name.split("_")[0].replace("Shape", "") for node in nodes}  # noqa: E731
        read, stood = MaTextScene(scene, values), {}
        self.assertEqual(named(filter(read.strays, self.rivets(scene))), lost)
        for frame in (14.0, 15.0, 16.0):
            values.go(frame)
            stood[frame] = named(node for node in self.rivets(scene) if MaRivet.stands(values, node) is None)
        self.assertEqual(stood, {14.0: set(), 15.0: lost, 16.0: set()})
        self.assertEqual({scene.nodes[uid].name for uid in MaUnread(scene, MaEval(scene)).motion()}, lost)
        graph = MaRigReading(MaTextScene(scene)).graph()
        self.assertEqual({path for record in graph["records"] if record["op"] == "opaque" for path in record["target"]["ids"]}, {f"/{name}" for name in lost})

    def test_its_place_is_asked_as_it_plays_not_as_it_is_keyed(self):
        """A curve that runs smoothly passes the keys it is drawn by: 0.97 and 0.99 are on the map,
        what is played between them is not."""
        for last, told in ((0.3, False), (0.99, True)):
            with self.subTest(last):
                scene, _truth = self.load("ma_rivets_rests")
                (node,) = scene.find("eases_ride")
                scene.say(scene.find("eases_ride_xbV0")[0], 'setAttr ".tan" 9', f'setAttr -s 3 ".ktv[0:2]" 1 0.1 7 0.97 13 {last}')
                values = MaEval(scene)
                self.assertEqual(MaTextScene(scene, values).strays(node), told)
                self.assertEqual(list(MaUnread(scene, values).motion()), [scene.find("eases")[0].id] * told)

    def test_a_face_a_modeling_step_plays_is_followed_till_it_crosses_itself(self):
        """Bug, fixed 2026-12-29: only what a deformer bends was looked at frame by frame, so a
        follicle on a face the matrix of a ``transformGeometry`` stretches till it crosses itself
        stood off from there on, and no word said so."""
        scene, truth = self.load("ma_rivets_steps")
        self.stand(scene, {frame: rows for frame, rows in truth.items() if float(frame) < 7.0})
        self.stand(scene, truth, ("on_matrix", "rides_matrix"))
        read = MaTextScene(scene)
        self.assertEqual({node.name for node in self.rivets(scene) if read.strays(node)}, {"on_matrix_ride", "rides_matrixShape"})
        self.assertEqual({scene.nodes[uid].name for uid in MaUnread(scene, MaEval(scene)).motion()}, {"on_matrix", "rides_matrix"})

    def test_one_goes_by_the_map_the_history_leaves(self):
        """Bugs, fixed 2026-12-30: a step that lays a mesh's UVs was passed over, so one on such a map
        stood by the UVs from before it; and no word said so, nor that a mesh a step plays stands still."""
        scene, truth = self.load("ma_rivets_uvs")
        self.stand(scene, truth)
        unread = MaUnread(scene, MaEval(scene))
        self.assertEqual((unread.motion(), unread.unlaid()), ({}, {}))

    def test_one_nothing_moves_over_its_mesh_is_looked_at_once(self):
        """Bug, fixed 2026-12-29: a constraint wires its own dials to itself, so each on a mesh
        that bends was looked at frame by frame, though nothing plays where it is."""
        scene, _truth = self.load("ma_rivets_deformed")
        with mock.patch.object(MaRivet, "strays", side_effect=MaRivet.strays) as looked:
            read = MaTextScene(scene)
            self.assertEqual([node.name for node in self.rivets(scene) if read.strays(node)], [])
        self.assertEqual(Counter(call.args[1].name for call in looked.call_args_list), Counter(node.name for node in self.rivets(scene)))

    def test_one_held_by_nothing_that_does_not_rest_is_mayas_on_a_still_mesh_too(self):
        """Bug, fixed 2026-12-29: that was said only of one on a mesh that moves."""
        scene, _truth = self.load("ma_rivets")
        (node,) = scene.find("patch_p0_pointOnPolyConstraint1")
        scene.put(node, "enableRestPosition", False)
        scene.put(node, next(own for plug, (_uid, own) in node.sources.items() if plug.endswith("targetWeight")), 0.0)
        self.assertEqual([scene.nodes[uid].name for uid in MaUnread(scene, MaEval(scene)).motion()], ["patch_p0"])

    def test_the_corners_of_a_mesh_are_counted_once(self):
        """Bug, fixed 2026-12-29: whether a face has more than four was worked out from all of
        them for each that rides the mesh at each frame."""
        scene, _truth = self.load("ma_rivets_deformed")
        values = MaEval(scene)
        riders = [(node, ride.shape) for node in self.rivets(scene) for ride in MaRivet.ridden(values, node)]
        for node, shape in riders:
            self.assertFalse(MaRivet.cuts(values, node, shape))
            MaRivet.unbent(values, shape).mesh.faces = None  # none is left to count
        for frame in (5.0, 9.0):
            values.go(frame)
            for node, shape in riders:
                self.assertFalse(MaRivet.cuts(values, node, shape))

    def test_a_locked_normal_a_skin_turns_is_mayas_whatever_else_rides_the_mesh(self):
        """Bug, fixed 2026-12-29: once a pin beside it had asked for the same map, a rivet there was
        told as off that map, so what it moves stood still and the log did not say so."""
        scene, _truth = self.load("ma_rivets")
        rivet = MaRivet.of(MaEval(scene), scene.find("lockShape")[0])
        self.assertIsNotNone(rivet.pin(0.5, 0.5))
        rivet.mesh.order = [rivet.mesh]  # as one more step bends it
        self.assertEqual(len(rivet.matrices(0.5, 0.5)), 1)
        self.assertIsNone(rivet.pin(0.5, 0.5))

    def test_the_place_nearest_a_point_is_on_no_triangle_that_is_a_line(self):
        """Bug, fixed 2026-12-29: a face with a corner amid an edge may be cut into a triangle of no
        area, and a point there was told as the mesh's own middle, facing nowhere."""
        mesh = MaMesh()
        mesh.points, mesh.faces = [(0, 0, 0), (0, 0, 4), (2, 0, 4), (4, 0, 4), (4, 0, 0)], [[0, 1, 2, 3, 4]]
        mesh.edges, mesh.face_edges = [(at, (at + 1) % 5, False) for at in range(5)], [[0, 1, 2, 3, 4]]
        rivet = MaRivet(mesh, mesh.points)
        for spot in ((2.0, 1.0, 4.0), (1.0, 1.0, 3.9), (3.0, -1.0, 4.5)):
            with self.subTest(spot):
                self.assertEqual([round(v, 9) for v in rivet.faces(spot)], [0.0, 1.0, 0.0])
                for _face, corners, shares in rivet._nearest(spot):
                    place = shares @ rivet.points[rivet._ends()[corners]]
                    self.assertLess(max(abs(a - b) for a, b in zip(place, (spot[0], 0.0, min(spot[2], 4.0)))), 1e-9)

    def test_so_does_one_on_a_mesh_more_than_a_skin_bends(self):
        """Bug, fixed 2026-12-24: a rivet on a face with blend shapes, a mesh a lattice, a bend or a
        cluster moves, or several of them, stood still; so did the control its cluster is bound to."""
        scene, truth = self.load("ma_rivets_deformed")
        places = {frame: {name: row[:16] for name, row in rows.items() if "." not in name} for frame, rows in truth.items()}
        self.stand(scene, places)
        self.assertEqual({scene.nodes[uid].name for uid in MaUnread(scene, MaEval(scene)).motion()}, set())
        values, shapes = MaEval(scene), {name: next(iter(MaMesh.under(MaEval(scene), scene.find(name[:-7])[0]))) for name in truth["1"] if name.endswith(".points")}
        self.assertEqual(len(shapes), 5)
        for frame, rows in truth.items():
            values.go(float(frame))
            for name, shape in shapes.items():
                world = values.world(scene.find(name[:-7])[0])
                got = [v for point in MaDeforms.points(values, shape) for v in MaMatrix.point(point, world)]
                self.assertLess(max(abs(a - b) for a, b in zip(got, rows[name])), 1e-3, (name, frame))

    def test_one_on_a_mesh_as_it_was_before_what_bends_it_is_no_record(self):
        """Another app holds the mesh as it ends up alone, so what rides the one before (its *Orig*)
        would ride another. Bug, fixed 2026-12-24: it was told as riding that, found off when
        built, and what rode the mesh itself was baked with it."""
        with gzip.open(os.path.join(FIXTURES, "ma_deforms.json.gz"), "rt", encoding="utf-8") as fh:
            held = json.load(fh)["rv_orig"]
        scene = MaText.parse(held["ma"].encode("utf-8"))
        self.stand(scene, held["truth"])
        graph = MaRigReading(MaTextScene(scene)).graph()
        self.assertEqual([record["target"]["id"].rsplit("/", 1)[-1] for record in graph["records"] if record["op"] == "rivet"], ["r_pop"])

    def test_so_does_one_no_record_says(self):
        """Under what moves, on a joint with an orient, one that lets go, a map that is not there."""
        self.stand(*self.load("ma_rivets_left"), leave=self.MAYAS)

    def test_what_only_maya_places_is_told_of(self):
        for name, told in (("ma_rivets", set()), ("ma_rivets_left", self.MAYAS)):
            with self.subTest(name):
                scene, _truth = self.load(name)
                self.assertEqual({scene.nodes[uid].name for uid in MaUnread(scene, MaEval(scene)).motion()}, told)

    def test_a_mesh_is_worked_out_once_a_frame(self):
        scene, _truth = self.load("ma_rivets")
        values = MaEval(scene)
        (shape,) = [node for node in scene.nodes.values() if node.name == "clothShape"]
        values.go(6.0)
        first = MaRivet.of(values, shape)
        self.assertIs(MaRivet.of(values, shape), first)
        values.go(12.0)
        self.assertIsNot(MaRivet.of(values, shape), first)


class TestRecords(_Case):
    def graph(self, scene):
        return MaRigReading(MaTextScene(scene)).graph()

    def by_target(self, graph):
        return {record["target"]["id"].rsplit("/", 1)[-1]: record for record in graph["records"] if record["op"] == "rivet"}

    def test_each_is_a_record(self):
        scene, _truth = self.load("ma_rivets")
        graph = self.graph(scene)
        self.assertEqual(RigGraph.from_dict(graph).problems(), [])
        self.assertEqual([record["provenance"] for record in graph["records"] if record["op"] == "opaque"], [])
        held = self.by_target(graph)
        self.assertEqual(len(held), len(self.rivets(scene)))
        said = lambda name: {**held[name]["params"], **{key: value for key, value in held[name]["sources"][0].items() if key not in ("id", "role", "u", "v")}}  # noqa: E731
        self.assertEqual(said("hair0"), {"kind": "follicle"})
        self.assertEqual(said("pin0"), {"kind": "constraint"})
        self.assertEqual(said("other_map"), {"kind": "follicle", "map": "second", "normals": 1})
        self.assertEqual(said("flipped"), {"kind": "follicle", "flip": True, "normals": 1})
        self.assertEqual([said(name) for name in ("leans_f0", "turns_p0")], [{"kind": "follicle", "split": 0}, {"kind": "constraint", "split": 1}])
        self.assertEqual(said("lock_p0"), {"kind": "constraint", "locked": True})
        self.assertEqual(said("aside"), {"kind": "constraint", "offset": {"translate": [0.5, -0.3, 0.8], "rotate": [20.0, -35.0, 50.0]}})
        # A constraint stands its node's pivot there; a follicle gives the channels, which the pivot stands off.
        swung = scene.find("swung")[0]
        off = [a + b for a, b in zip(MaEval(scene).three(swung, "rotatePivot"), MaEval(scene).three(swung, "rotatePivotTranslate"))]
        self.assertGreater(max(map(abs, off)), 0.1)
        rests = {"translate": MaEval(scene).three(scene.find("pivoted")[0], "rotatePivot")}
        self.assertEqual((said("pivoted"), said("swung")), ({"kind": "constraint", "rest": rests}, {"kind": "follicle", "offset": {"translate": off}}))
        self.assertEqual(held["moved_only"]["target"]["channels"], ["translate"])
        along = lambda name: held[name]["sources"][0]["u"]  # noqa: E731
        self.assertEqual(along("hair3")["keys"]["values"], [0.1, 0.7, 0.9])
        self.assertEqual(along("wired_f"), along("wired_p"))
        self.assertTrue(along("wired_f")["plug"].endswith("slider.along"))
        self.assertEqual((held["named_one"].get("name"), held["pin0"].get("name"), held["hair0"].get("name")), ("my_rivet", None, None))

    def test_several_are_told_one_by_one(self):
        """Each with its own place, weight and mesh, and where it rests with none to hold it."""
        held = self.by_target(self.graph(self.load("ma_rivets_mixed")[0]))
        shares = {name: [source.get("weight", 1.0) for source in held[name]["sources"]] for name in ("both", "shares", "three", "stops")}
        self.assertEqual(shares, {"both": [1.0, 1.0], "shares": [0.7, 0.3], "three": [1.0, 2.0, 0.5], "stops": [1.0, 0.0, 1.0]})
        self.assertEqual([source["weight"]["keys"]["values"] for source in held["swaps"]["sources"]], [[1.0, 0.0], [0.0, 1.0]])
        self.assertTrue(held["mixed"]["sources"][1]["weight"]["plug"].endswith("slider.mix"))
        rested = held["let_go"]["params"]["rest"]
        self.assertEqual(rested["translate"], [1.0, 2.0, 3.0])
        self.assertGreater(max(map(abs, rested["rotate"])), 1.0)
        self.assertNotIn("rest", held["both"]["params"])

    def test_it_is_given_where_it_rests(self):
        scene, _truth = self.load("ma_rivets_mixed")
        graph = self.graph(scene)
        record = self.by_target(graph)["let_hung"]
        self.assertEqual(self.anew(scene, graph, [record])["baked"], [])
        (made,) = [node for node in self.rivets(scene) if self.moved(scene, node).name == "let_hung"]
        rested = [round(v, 6) for plug in ("restTranslate", "restRotate") for v in MaEval(scene).three(made, plug)]
        self.assertEqual(rested, [1.0, 2.0, 3.0, *(round(math.radians(v), 6) for v in (10.0, 20.0, 30.0))])

    def test_a_follicle_that_leaves_its_map_needs_a_mesh_with_no_pivot(self):
        """Bug, fixed 2026-12-29: Maya stands it where the mesh counts its points from, and an app whose
        mesh stands at its pivot stood it there, up to all that pivot off."""
        for pivot in (0.0, 2.0):
            scene, _truth = self.load("ma_rivets_mixed")
            (ride,) = MaRivet.ridden(MaEval(scene), scene.find("hair_goesShape")[0])
            for name in ("rotatePivot", "scalePivot"):
                scene.put(scene.nodes[ride.shape.parents[0]], name, pivot, 0.0, 0.0, kind="double3")
            self.assertEqual("hair_goes" in self.by_target(self.graph(scene)), not pivot)

    def test_a_follicle_tells_a_half_turn_as_maya_does(self):
        """Bug, fixed 2026-12-30: a follicle on a face that lies along the scene's axes was told as turned -180
        degrees, for Maya's 180 (measured, ``outRotate``): one turn, but by that sign a parent constraint
        knows which way it mixes it, and went the other way round."""
        scene, _truth = self.load("ma_handed_on")
        values = MaEval(scene)
        for name, gives in (("hook0", (0.0, -22.5, 180.0)), ("hook1", (90.0, 0.0, 180.0))):
            told = [math.degrees(v) for v in values.three(scene.find(name)[0], "rotate")]
            self.assertLess(max(abs(a - b) for a, b in zip(told, gives)), 1e-4, (name, told))

    def test_each_side_a_mix_goes_by_says_how_its_half_turns_are_told(self):
        """Bug, fixed 2026-12-30: two spaces an average mixes the long way say so (``far``), but what a mesh or
        a curve turns said nothing of its own half turns, which that side is told by."""
        scene, _truth = self.load("ma_handed_on")
        held = lambda: {record["target"]["id"][1:]: record for record in self.graph(scene)["records"] if record["op"] in ("blend", *RigGraph.SPELLS)}  # noqa: E731
        with mock.patch.object(MaTextScene, "picked", lambda _self, nodes, *_range: [{1.0: ("xyz", [0.0, 0.0, -math.pi])} for _node in nodes]):
            records = held()
        self.assertEqual([records[name]["params"].get("half_turns") for name in ("hook0", "cart", "hook1")], [{"z": -1}] * 3)

    def test_a_follicle_switched_off_gives_nothing(self):
        """Maya 2025 has a follicle work in each node state but *Blocking*, where what it
        placed stands at nothing. Bug, fixed 2026-12-29: it was worked out as ever."""
        for state in (0, 1, 2):
            with self.subTest(state):
                scene, truth = self.load("ma_rivets")
                (shape,), (node,) = scene.find("hair0Shape"), scene.find("hair0")
                scene.put(shape, "nodeState", state)
                values, held = MaEval(scene), self.by_target(self.graph(scene))
                values.go(1.0)
                want = truth["1"]["hair0"][12:15] if state != 2 else [0.0, 0.0, 0.0]
                self.assertLess(max(abs(a - b) for a, b in zip(values.world(node)[12:15], want)), 1e-4)
                self.assertEqual(("hair0" in held, MaUnread(scene, values).motion()), (state != 2, {}))

    def test_what_is_not_all_that_places_its_node_is_no_record(self):
        scene, _truth = self.load("ma_rivets_left")
        self.assertEqual(set(self.by_target(self.graph(scene))), {"both", "free_f", "half", "let_go", "ngon_f", "ngon_p", "no_such", "off_p", "plain_two", "under_f", "under_p"})

    def test_a_built_one_is_the_one_that_was_read(self):
        """The nodes taken out of the file and built again of the records: they stand as Maya
        stood the first, and read as the same records."""
        left = {"both", "free_f", "half", "let_go", "ngon_f", "ngon_p", "no_such", "off_p", "plain_two", "under_f"}
        for name, leave in (("ma_rivets", ()), ("ma_rivets_mixed", ()), ("ma_rivets_faces", ()), ("ma_rivets_left", left)):
            with self.subTest(name):
                scene, truth = self.load(name)
                graph = self.graph(scene)
                graph["records"] = [record for record in graph["records"] if record["shape"] == "channel" or record["op"] == "rivet" and (not leave or record["target"]["id"].rsplit("/", 1)[-1] in leave)]
                values = MaEval(scene)
                gone = [node for node in self.rivets(scene) if not leave or self.moved(scene, node).name in leave]
                stood = [(node, [values.three(node, what) for what in ("translate", "rotate")]) for node in (self.moved(scene, one) for one in gone)]
                scene.drop(*(node.id for node in gone))
                for node, held in stood:
                    for plug, numbers in zip(("translate", "rotate"), held):
                        scene.put(node, plug, *(v if plug == "translate" else math.degrees(v) for v in numbers), kind="double3")
                builder = MaRigBuilder(scene)
                out = builder.build(graph, list(scene.nodes.values()))
                self.assertEqual(([entry for entry in out["report"] if entry["severity"] == "error"], out["baked"]), ([], []))
                self.stand(scene, {frame: {node: rows[node] for node in rows if not leave or node in leave} for frame, rows in truth.items()})
                first, again = self.by_target(graph), self.by_target(self.graph(scene))
                for node, record in first.items():
                    self.assertEqual(self.rounded(again[node]), self.rounded(record))

    def setUp(self):
        self.said = {}  # the turn a test has a node stand by, in degrees

    def anew(self, scene, graph, records, stated=None):
        """*records* of *graph* built in *scene* in place of the nodes they were read from, each
        node standing still where those had it, *stated* besides: the builder's report."""
        values = MaEval(scene)
        names = [record["target"]["id"].rsplit("/", 1)[-1] for record in records]
        nodes = [scene.find(name)[0] for name in names]
        stood = [(node, [values.three(node, what) for what in ("translate", "rotate")]) for node in nodes]
        scene.drop(*(node.id for node in self.rivets(scene) if self.moved(scene, node) in nodes))
        for name, (node, (place, turn)) in zip(names, stood):
            scene.put(node, "translate", *place, kind="double3")
            scene.put(node, "rotate", *(self.said.get(name) or map(math.degrees, turn)), kind="double3")
            for plug, value in (stated or {}).items():
                scene.put(node, plug, *value, kind="double3") if isinstance(value, list) else scene.put(node, plug, value)
        self.builder = MaRigBuilder(scene)
        return self.builder.build({**graph, "records": records}, list(scene.nodes.values()))

    def test_one_whose_face_comes_to_cross_itself_does_not_hold(self):
        """Bug, fixed 2026-12-29: only where the scene stood was looked at, so one built on a face that
        crosses itself for a frame alone was left on it, though only Maya knows where that is."""
        scene, _truth = self.load("ma_rivets_faces")
        graph = self.graph(scene)
        scene.say(scene.find("bone2_rotateZ")[0], self.CROSSES)
        held = {name: record for name, record in self.by_target(graph).items() if name in ("kfol3", "kcon3", "kfol4", "kcon4")}
        self.assertEqual((len(held), self.anew(scene, graph, list(held.values()))["baked"]), (4, []))
        stands = {name: math.isfinite(self.builder.sample_world(record["target"]["id"], 1.0)[0]) for name, record in held.items()}
        self.assertEqual(stands, {"kfol3": True, "kcon3": True, "kfol4": False, "kcon4": False})

    def test_a_share_of_it_goes_beside_the_nodes_own(self):
        """Bug, fixed 2026-12-28: one taken in part was no record, and built whole. Mixed with the
        node's own as Maya's ``pairBlend`` mixes them, its three angles by themselves or given whole, or
        added to it as Maya's layers add one."""
        none = {"translate": [0.0, 0.0, 0.0], "rotate": [0.0, 0.0, 0.0]}
        for name in ("hair0", "pin0"):
            for more in (
                {"blend": 0.4, "blend_interp": "euler"}, {"blend": 0.4, "blend_whole": {"translate": ["y"], "rotate": ["x", "y", "z"]}},
                {"blend": 0.4, "blend_adds": none, "blend_interp": "euler"},
                {"blend": 0.4, "blend_interp": "euler", "blend_axes": {"translate": {"x": 0.1, "y": 0.2, "z": 0.3}, "rotate": {"y": 0.7}}},
                {"blend": 0.4, "blend_adds": none, "blend_interp": "euler", "blend_axes": {"translate": {"x": 0.1, "z": 0.0}, "rotate": {"y": 0.2}}, "blend_whole": {"translate": ["y"]}},
            ):  # fmt: skip
                with self.subTest(name, **more):
                    scene, _truth = self.load("ma_rivets")
                    graph = self.graph(scene)
                    record = self.by_target(graph)[name]
                    record["params"].update(more)
                    out = self.anew(scene, graph, [record])
                    self.assertEqual((out["built"], [entry for entry in out["report"] if entry["severity"] == "error"]), ([record["id"]], []))
                    self.assertEqual({word: value for word, value in self.by_target(self.graph(scene))[name]["params"].items() if word.startswith("blend")}, more)

    def test_an_axis_it_leaves_its_node_is_that_node_s_alone(self):
        """One axis keyed beside a follicle's wire of all three broke the reading of the whole scene
        (``KeyError: 'rotateZ'``): its rig arrived as keys. Fixed: 2026-12-29"""
        skip = {"skip": {"translate": ["x"], "rotate": ["z"]}}
        for name, kind in (("hair0", "follicle"), ("pin0", "pointOnPolyConstraint")):
            with self.subTest(name):
                scene, _truth = self.load("ma_rivets")
                graph = self.graph(scene)
                record = self.by_target(graph)[name]
                record["params"].update(skip)
                out, node = self.anew(scene, graph, [record]), scene.find(name)[0]
                self.assertEqual((out["built"], [entry for entry in out["report"] if entry["severity"] == "error"]), ([record["id"]], []))
                fed = {f"{what}{axis}": MaEval(scene).source(node, f"{what}{axis}") for what in ("translate", "rotate") for axis in "XYZ"}
                self.assertEqual({plug for plug, end in fed.items() if end is None}, {"translateX", "rotateZ"})
                self.assertEqual({end[0].type for end in fed.values() if end is not None}, {kind})
                self.assertEqual(self.by_target(self.graph(scene))[name]["params"].get("skip"), skip["skip"])

    def test_a_share_of_several_keeps_where_they_let_go_of_it(self):
        """Added 2026-12-29: on several meshes, by weights that let go of it, and mixed with keys: the rest
        is the constraint's own, apart from what its node holds."""
        scene, truth = self.load("ma_rivets_shares")
        self.stand(scene, truth)
        first = self.again(scene, ("two_part", "two_hung", "let_part", "let_turned", "two_let"))
        self.assertEqual({name for name, record in first.items() if "rest" in record["params"]}, {"let_part", "let_turned", "two_let"})

    def test_one_mixed_angle_by_angle_rests_by_the_angles_it_says(self):
        """Bug, fixed 2026-12-29: half of 200 degrees is not half of -160, the same turn."""
        scene, _truth = self.load("ma_rivets_rests")
        others = {record["target"]["id"].rsplit("/", 1)[-1]: self.rounded(record)["params"]["rest"]["angles"] for record in self.graph(scene)["records"] if record["op"] in ("blend", "aim")}
        self.assertEqual(others, dict.fromkeys(("turns_back", "aims_back", "faces_back", "aims_under"), [200.0, 30.0, -250.0]))
        first = self.again(scene, ("mx_off", "mx_rest", "mx_held", "mx_near", "mx_order"))
        self.assertEqual({name: self.rounded(record)["params"]["rest"].get("angles") for name, record in first.items()}, {
            "mx_off": [200.0, 30.0, -250.0], "mx_rest": [200.0, 30.0, -250.0], "mx_held": [20.0, 130.0, -40.0], "mx_near": None, "mx_order": [200.0, 120.0, -250.0],
        })  # fmt: skip

    def test_one_let_go_past_half_a_turn_says_the_angles_it_rests_at(self):
        """Bug, fixed 2026-12-29: what reads a rotate of its node read -160 degrees for Maya's 200."""
        scene, truth = self.load("ma_rivets_read")
        self.stand(scene, truth)
        rests = {name: self.rounded(record)["params"].get("rest", {}).get("angles") for name, record in self.by_target(self.graph(scene)).items() if record["op"] == "rivet"}
        self.assertEqual(rests, {"lead": None, "lets_go": [200.0, 30.0, -250.0]})

    def again(self, scene, names):
        """The records of *names* in *scene*, which those built of them read as again."""
        graph = self.graph(scene)
        first = {name: record for name, record in self.by_target(graph).items() if name in names}
        out = self.anew(scene, graph, list(first.values()))
        self.assertEqual((len(out["built"]), out["baked"]), (len(names), []))
        held = self.by_target(self.graph(scene))
        for name, record in first.items():
            self.assertEqual(self.rounded(held[name]), self.rounded(record))
        return first

    def test_how_a_mesh_is_parted_stays_while_one_rides_it(self):
        """Bug, fixed 2026-12-23: a mesh parted another way for what rides it stayed so once
        all that did was taken back."""
        scene, _truth = self.load("ma_rivets")
        graph, mesh, values = self.graph(scene), scene.find("leansShape")[0], MaEval(scene)
        records = [record for record in graph["records"] if record["op"] == "rivet" and record["target"]["id"] in ("/leans_f0", "/leans_p1")]
        nodes = [scene.find(record["target"]["id"][1:])[0] for record in records]
        stood = [[values.three(node, what) for what in ("translate", "rotate")] for node in nodes]
        scene.drop(*{uid for ends in mesh.outs.values() for uid, _plug in ends if scene.nodes[uid].type in (*MaRivet.LAST, "geometryConstraint")})
        for node, (place, turn) in zip(nodes, stood):
            scene.put(node, "translate", *place, kind="double3")
            scene.put(node, "rotate", *map(math.degrees, turn), kind="double3")
        scene.put(mesh, "quadSplit", 2)
        builder, held = MaRigBuilder(scene), []
        said = builder.build({**graph, "records": records}, list(scene.nodes.values()))
        self.assertEqual(said["built"], [record["id"] for record in records], said["report"])
        for record in records:
            builder.remove(record["id"])
            held.append(int(mesh.values["quadSplit"]))
        self.assertEqual(held, [0, 2])

    def rounded(self, record):
        """What *record* says, its numbers to the digits a key keeps."""
        short = lambda held: (  # noqa: E731
            round(held, 6) + 0.0 if isinstance(held, float)
            else {key: short(value) for key, value in held.items()} if isinstance(held, dict)
            else list(map(short, held)) if isinstance(held, list) else held
        )  # fmt: skip
        return {key: short(record.get(key)) for key in ("target", "sources", "params", "name")}

    @staticmethod
    def moved(scene, node):
        return scene.nodes[node.parents[0]]

    def test_a_follicle_under_a_group_gives_its_nodes_own_channels(self):
        """Bug, fixed 2026-12-25: it knows nothing of what its node hangs in, so what the mesh
        says is told in there. No record said that: under any group, evenly sized too, it was baked."""
        scene, truth = self.load("ma_hung_follicles")
        graph, values = self.graph(scene), MaEval(scene)
        self.assertEqual([record["provenance"] for record in graph["records"] if record["op"] == "opaque"], [])
        held = self.by_target(graph)
        self.assertEqual({name for name, record in held.items() if record["params"].get("own")}, {"on_even", "on_uneven", "on_mirror", "on_bone", "placed", "on_lip"})
        self.assertNotIn("own", held["plain"]["params"])  # it takes nothing of its group
        self.assertEqual(self.anew(scene, graph, list(held.values()))["baked"], [])
        self.assertEqual({name: self.rounded(record) for name, record in self.by_target(self.graph(scene)).items()}, {name: self.rounded(record) for name, record in held.items()})
        for frame, rows in truth.items():
            values.go(float(frame))
            for name in held:
                with self.subTest(name, frame=frame):
                    self.assertLess(max(abs(a - b) for a, b in zip(values.world(scene.find(name)[0]), rows[name])), 1e-5)

    def test_one_is_worked_out_in_what_its_node_hangs_in(self):
        """Bug, fixed 2026-12-26: one with an offset under a group that stands off the world was
        baked, and so was any that turned under an uneven or a mirrored group. Maya counts the
        offset along what the node hangs in, and turns it as that sees the mesh."""
        scene, truth = self.load("ma_rivets_under")
        graph, values = self.graph(scene), MaEval(scene)
        held = self.by_target(graph)
        self.assertEqual((set(held), [name for name, record in held.items() if record["params"].get("own")]), (set(truth["1"]), []))
        slid = {name for name, record in held.items() if record["params"].get("offset", {}).get("translate") == [0.5, -0.3, 0.8]}
        self.assertEqual(slid, {name for name in held if name.endswith("1")})
        self.assertEqual(self.anew(scene, graph, list(held.values()))["baked"], [])
        self.assertEqual({name: self.rounded(record) for name, record in self.by_target(self.graph(scene)).items()}, {name: self.rounded(record) for name, record in held.items()})
        for frame, rows in truth.items():
            values.go(float(frame))
            for name in held:
                with self.subTest(name, frame=frame):
                    self.assertLess(max(abs(a - b) for a, b in zip(values.world(scene.find(name)[0]), rows[name])), 1e-5)

    def test_a_follicle_holds_an_offset_as_its_nodes_rotate_axis(self):
        """It has none of its own, so it was refused."""
        for name, file in (("hair1", "ma_rivets"), ("free_f", "ma_rivets_left")):  # the second under another
            with self.subTest(name):
                scene, _truth = self.load(file)
                graph, values = self.graph(scene), MaEval(scene)
                (record,) = [record for record in graph["records"] if record["op"] == "rivet" and record["target"]["id"].endswith(name)]
                record["params"]["offset"] = {"rotate": [10.0, 80.0, 20.0]}
                turn = MaMatrix.rotation([math.radians(v) for v in record["params"]["offset"]["rotate"]])
                self.said[name] = [math.degrees(v) for v in MaMatrix.euler(MaMatrix.mul(turn, MaMatrix.rotation(values.three(scene.find(name)[0], "rotate"))))]
                self.assertEqual(self.anew(scene, graph, [record])["baked"], [])
                self.assertEqual(self.rounded(self.by_target(self.graph(scene))[name]), self.rounded(record))

    def test_a_node_with_a_rotate_axis_is_ridden_as_the_record_says(self):
        """Bug, fixed 2026-12-23: a root of a file up along Z holds the up axis change as its
        rotate axis, and each rivet on one was refused: a follicle as one with an offset, a
        constraint as standing elsewhere, the axis taken for degrees twice."""
        for order in (0, 3):
            with self.subTest(order=order):
                scene, truth = self.load("ma_rivets")
                graph, names = self.graph(scene), ("hair1", "pin1", "swung", "pivoted", "moved_only")
                records = [record for record in graph["records"] if record["op"] == "rivet" and record["target"]["id"].rsplit("/", 1)[-1] in names]
                axis = [math.radians(90.0), 0.0, 0.0]
                for name in names:  # the same stand, said with a rotate axis
                    node = scene.find(name)[0]
                    world = MaMatrix.mul(MaMatrix.inverse(MaMatrix.rotation(axis)), MaMatrix.rotation(MaEval(scene).three(node, "rotate"), int(MaEval(scene).number(node, "rotateOrder"))))
                    self.said[name] = [math.degrees(v) for v in MaMatrix.euler(world, order)]
                report = self.anew(scene, graph, records, {"ra": [90.0, 0.0, 0.0], "ro": order})
                self.assertEqual(([entry for entry in report["report"] if entry["severity"] == "error"], report["baked"]), ([], []))
                self.stand(scene, {frame: {node: rows[node] for node in names} for frame, rows in truth.items()})
                again = self.by_target(self.graph(scene))
                for record in records:
                    self.assertEqual(self.rounded(again[record["target"]["id"].rsplit("/", 1)[-1]]), self.rounded(record))

    def test_a_turn_is_told_past_its_nodes_rotate_axis(self):
        """What turns a node by itself is in the offset, whichever kind it rides as."""
        scene, _truth = self.load("ma_rivets")
        for name in ("hair1", "pin1"):
            scene.put(scene.find(name)[0], "ra", 0, 0, 90, kind="double3")
        held = self.by_target(self.graph(scene))
        for name in ("hair1", "pin1"):
            self.assertEqual(held[name]["params"]["offset"], {"rotate": [0.0, 0.0, 90.0]})
        frame = MaMatrix.rotation([0.0, 0.0, math.radians(90.0)])
        self.assertAlmostEqual(frame[1], 1.0)


class _Matrices(_Case):
    """What a network goes on with."""

    #: What a pin and what goes on with one is made of here, and the nodes they place.
    MADE = ("uvPin", "proximityPin", "multMatrix", "decomposeMatrix", "blendMatrix")

    def graph(self, scene):
        return MaRigReading(MaTextScene(scene)).graph()

    def by_target(self, graph):
        return {record["target"]["id"].rsplit("/", 1)[-1]: record for record in graph["records"] if record["op"] == "matrix"}

    def said(self, graph):
        return {name: record["params"]["expr"] for name, record in self.by_target(graph).items()}

    def told(self, graph):
        """What each record says, by the nodes and plugs it names, whatever word it has for each."""
        rows = self.by_target(graph)
        words = {name: {source["role"]: source.get("id") or str(source.get("plug")) for source in record["sources"]} for name, record in rows.items()}
        return {name: re.sub(r"\b[a-z]\b", lambda word: words[name].get(word[0], word[0]), expr) for name, expr in self.said(graph).items()}

    def rebuilt(self, scene, truth, left=()):
        """The *scene*, its networks dropped and built again from what was read of them, each
        node and channel they gave in *left* with what it was given."""
        graph = self.graph(scene)
        self.assertEqual((RigGraph.from_dict(graph).problems(), [record for record in graph["records"] if record["op"] == "opaque"]), ([], []))
        scene.drop(*(node.id for node in scene.nodes.values() if node.type in self.MADE))
        for node, what, numbers in left:
            scene.put(node, what, *numbers, kind="double3")
        out = MaRigBuilder(scene).build(graph, list(scene.nodes.values()))
        self.assertEqual(([entry for entry in out["report"] if entry["severity"] == "error"], out["baked"]), ([], []))
        self.stand(scene, truth)
        self.assertEqual(self.told(self.graph(scene)), self.told(graph))

    @staticmethod
    def wires(scene, node, *plugs):
        """What a pin is told: its wires but the matrix a network gives it, and its *plugs*."""
        values = MaEval(scene)
        ends = {plug: (scene.nodes[uid].name, out.split("[")[0]) for plug, (uid, out) in node.sources.items() if not plug.startswith("inputMatrix")}
        return ends, [values.get(node, plug) for plug in plugs]


class TestPins(_Matrices):
    """A ``uvPin``: a matrix, the mesh's own frame at a place."""

    def test_each_stands_as_in_maya(self):
        """Places inside a face, near an edge of it and on one, on faces of three and of four, by
        another map, mirrored; axes; a mesh sized unevenly, one two joints bend; in the world and
        in the mesh's own space; through a network. (Bug, fixed 2026-12-23: each stood at the
        world's origin, and nothing said so.)"""
        self.stand(*self.load("ma_pins"))

    def test_a_face_that_turns_inward_gives_its_triangles_place(self):
        """Maya 2025's own numbers for one flat face, its third corner drawn in past a half turn
        and, as far, not: there all four corners have a part of the place."""
        for third, at, along in ((1.02, (0.113333, 0.0, -1.58), (1.0, 0.0, 0.0)), (0.98, (0.108889, 0.0, -1.575556), (0.975716, 0.0, 0.219038))):
            mesh = MaMesh()
            mesh.points, mesh.faces, mesh.face_edges = [(0, 0, 0), (2, 0, 0), (third, 0, -third), (0, 0, -2)], [[0, 1, 2, 3]], [[0, 1, 2, 3]]
            mesh.edges = [(0, 1, False), (1, 2, False), (2, 3, False), (3, 0, False)]
            mesh.uv_sets = [("map1", [(0, 0), (1, 0), (0.45, 0.6), (0, 1)], [[0, 1, 2, 3]])]
            (frame,) = MaRivet(mesh, mesh.points).matrices(0.05, 0.8)
            for got, want in zip((frame[12:15], frame[8:11], frame[:3]), (at, along, (0.0, 1.0, 0.0))):
                self.assertLess(max(abs(a - b) for a, b in zip(got, want)), 2e-6, third)

    def test_one_told_no_original_on_a_mesh_that_bends_is_mayas(self):
        """It finds its place on the mesh as Maya first happens to see it, so no file says where."""
        scene, _truth = self.load("ma_pins")
        (pin,) = scene.find("button_pin")
        self.assertEqual(MaUnread(scene, MaEval(scene)).motion(), {})
        scene.unwire([(pin, "originalGeometry")])
        values = MaEval(scene)
        self.assertEqual({scene.nodes[uid].name: kind for uid, (kind, _channels) in MaUnread(scene, values).motion().items()}, {"button": "uvPin"})
        self.assertNotIn("button", self.by_target(self.graph(scene)))

    def test_one_on_an_edge_maya_may_turn_another_way_is_told_of(self):
        """Where faces meet that are not all of four, Maya follows the U of one of them it finds
        by a walk of its own; the place and the normal are the same on each."""
        for place, told in (((0.375, 0.375), True), ((0.75, 0.9), False), ((0.3, 0.36), False)):  # between two of three, two of four, in one
            with self.subTest(place):
                scene, _truth = self.load("ma_pins")
                scene.put(scene.find("plain_pin")[0], "coord[0]", *place, kind="double2")
                reading = MaRigReading(MaTextScene(scene))
                reading.graph()
                self.assertEqual([notice.split()[0] for notice in reading.notices], ["plain_pin"] * told)

    def test_each_is_a_word_of_a_matrix_record(self):
        said = self.said(self.graph(self.load("ma_pins")[0]))
        self.assertEqual(said["plain"], "pin(a, 0.3, 0.4) * a")
        self.assertEqual((said["alone"], said["local"]), ("pin(a, 0.55, 0.13)", "pin(a, 0.15, 0.85)"))
        self.assertEqual((said["ways"], said["other"]), ("k0 * pin(a, 0.8, 0.2) * a", "pin(a, 0.45, 0.6, map='second') * a"))
        self.assertEqual((said["slides"], said["kid"]), ("pin(c, a, b) * c", "k0 * pin(a, 0.25, 0.7) * a * inverse(b)"))
        self.assertEqual(said["blended"], "blend(pin(a, 0.7, 0.35) * a, pin(b, 0.7, 0.35) * b, c)")

    def test_a_built_one_is_the_one_that_was_read(self):
        scene, truth = self.load("ma_pins")
        kinds = Counter(node.type for node in scene.nodes.values())
        told = "normalAxis", "tangentAxis", "uvSetName"
        wired = {node.name: self.wires(scene, node, *told) for node in scene.nodes.values() if node.type == "uvPin"}
        whole, values = scene.find("whole")[0], MaEval(scene)
        stood = {what: values.three(whole, what) for what in ("translate", "rotate", "scale", "shear")}
        stood["rotate"] = [math.degrees(v) for v in stood["rotate"]]
        self.rebuilt(scene, truth, [(whole, what, numbers) for what, numbers in stood.items()])
        self.assertEqual(Counter(node.type for node in scene.nodes.values()), kinds)
        for name in ("plain_pin", "ways_pin", "inside_pin", "button_pin", "other_pin"):
            self.assertEqual(self.wires(scene, scene.find(name)[0], *told), wired[name])


class TestCarried(_Matrices):
    """A ``proximityPin``: a matrix, as the mesh takes it along."""

    def test_each_stands_as_in_maya(self):
        """As Maya's own *Proximity Pin* command wires one: over the inside of a face of three
        and of four, beyond the hem, sized, by either map, by numbers, on a mesh sized unevenly;
        slid over a mesh as it bends; two of one node; in the mesh's own space; told in the world
        its original stands in; through a network. (Bug, fixed 2026-12-23: each stood at the
        world's origin, and nothing said so.)"""
        self.stand(*self.load("ma_carried"))

    def test_one_where_faces_meet_goes_by_the_last(self):
        """Where Maya 2025 had each matrix nearest to an edge or a corner of a mesh, its faces of
        four or of three, by the first edge and by the map, before and after its points moved."""
        with gzip.open(os.path.join(FIXTURES, "ma_carried_ties.json.gz"), "rt") as fh:
            rows = json.load(fh)
        for at, row in enumerate(rows):
            mesh, corners = MaMesh(), iter(range(10**6))
            mesh.points, mesh.faces = row["rest"], row["faces"]
            mesh.uv_sets = [("map1", [tuple(place) for face in row["uvs"] for place in face], [[next(corners) for _place in face] for face in row["uvs"]])]
            rest = MaRivet(mesh, row["rest"])
            for given, want in zip(row["given"], row["carried"]):
                got = rest.bent(row["bent"]).carried(given, rest, "" if row["by_map"] else None)
                self.assertGreater(len(got), 1)
                self.assertLess(max(abs(a - b) for a, b in zip(got[0], want)), 2e-6, (at, given[12:15]))

    def test_what_only_maya_works_out_is_told_of(self):
        """One told no original, and one that takes a share of a thing along."""
        for untold in (True, False):
            with self.subTest(untold):
                scene, _truth = self.load("ma_carried")
                (pin,) = scene.find("inside_pin")
                self.assertEqual(MaUnread(scene, MaEval(scene)).motion(), {})
                if untold:
                    scene.unwire([(pin, "originalGeometry")])
                else:
                    scene.put(pin, "offsetOrientation", 0.5)
                told = MaUnread(scene, MaEval(scene)).motion()
                self.assertEqual({scene.nodes[uid].name: kind for uid, (kind, _channels) in told.items()}, {"inside": "proximityPin"})
                self.assertNotIn("inside", self.said(self.graph(scene)))

    def test_each_is_a_word_of_a_matrix_record(self):
        said = self.told(self.graph(self.load("ma_carried")[0]))
        sleeve, on = "carry({0} * inverse(/sleeve), /sleeve{1}) * /sleeve", "/sleeve/{}_input".format
        for name in ("badge", "patch", "fringe", "bead", "slides"):
            self.assertEqual(said[name], sleeve.format(on(name), ""))
        self.assertEqual((said["strap"], said["tab"]), (sleeve.format(on("strap"), ", along='u'"), sleeve.format(on("tab"), ", along='u', map='second'")))
        self.assertEqual((said["cone"], said["told"]), ("carry(/sheet/cone_input * inverse(/sheet), /sheet) * /sheet", sleeve.format("/lead", "")))
        self.assertEqual((said["numbered"], said["one"], said["other"]), ("carry(k0, /sleeve) * /sleeve",) * 3)
        self.assertEqual((said["inside"], said["kid"]), ("carry(k0, /sleeve)", "carry(k0, /sleeve) * /sleeve * inverse(/under)"))

    def test_a_built_one_is_the_one_that_was_read(self):
        scene, truth = self.load("ma_carried")
        kinds = Counter(node.type for node in scene.nodes.values())
        names = "badge", "patch", "fringe", "bead", "strap", "tab", "numbered", "slides", "both", "inside"
        wired = {name: self.wires(scene, scene.find(f"{name}_pin")[0], "uvSetName", "coordMode") for name in names}
        self.rebuilt(scene, truth)
        self.assertEqual({name: self.wires(scene, scene.find(f"{name}_pin")[0], "uvSetName", "coordMode") for name in names}, wired)
        made = Counter(node.type for node in scene.nodes.values())
        made.subtract(kinds)
        # One of two places is two of one; where a node stands under another is a product of its own.
        self.assertEqual({kind: more for kind, more in made.items() if more}, {"proximityPin": 1, "multMatrix": 9})


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""NURBS surfaces as a file states them (``MaNurbsSurface``), what bends them and what rides them,
held against real Maya: each scene's ``.json`` is where Maya 2025 had its points and its nodes."""

import gzip
import json
import math
import os
import tempfile
import unittest

import numpy as np

from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph
from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_nurbs_surface import MaNurbsSurface
from pythontk.file_utils.ma_file.ma_parts import MaParts
from pythontk.file_utils.ma_file.ma_reading import MaReading
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_rigging import MaRigBuilder
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaMesh
from pythontk.file_utils.ma_file.ma_stack import MaStack
from pythontk.file_utils.ma_file.ma_text import MaText
from pythontk.file_utils.ma_file.ma_unread import MaUnread

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

HEAD = '//Maya ASCII 2025ff03 scene\nrequires maya "2025ff03";\ncurrentUnit -l centimeter -a degree -t film;\n'


class _Case(unittest.TestCase):
    def load(self, name):
        with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as fh:
            scene = MaText.parse(fh.read())
        with gzip.open(os.path.join(FIXTURES, f"{name}.json.gz"), "rt") as fh:
            return scene, json.load(fh)

    def shape(self, values, name):
        return next(shape for shape in MaMesh.under(values, values.scene.find(name)[0]) if shape.type in ("nurbsSurface", "nurbsCurve"))

    def net(self, values, name):
        """The points of the surface, or the curve, the node *name* draws, in its own space."""
        shape = self.shape(values, name)
        return (MaNurbsSurface if shape.type == "nurbsSurface" else MaCurveShape).of(values, shape).points

    def off(self, name):
        """``{a node, or a shape's points: how far they stand from where Maya has them, at most}``."""
        scene, truth = self.load(name)
        truth.pop("moved", None)
        values, off = MaEval(scene), {}
        for frame, rows in truth.items():
            values.go(float(frame))
            for said, want in rows.items():
                node, _dot, plug = said.partition(".")
                world = values.world(scene.find(node)[0])
                if plug == "cv":
                    world = [v for point in self.net(values, node) for v in MaMatrix.point(point, world)]
                elif plug:
                    world = [v for point in MaDeforms.points(values, next(iter(MaMesh.under(values, scene.find(node)[0])))) for v in MaMatrix.point(point, world)]
                self.assertEqual(len(world), len(want[: len(world)]), said)
                off[said] = max(off.get(said, 0.0), float(np.abs(np.subtract(world, want[: len(world)])).max()))
        return off

    def scene(self, *words, kind="nurbsSurface", name="one", more=""):
        """A scene of one surface, stated by *words*."""
        cc = f'\tsetAttr ".cc" -type "nurbsSurface" {" ".join(map(str, words))} ;\n' if words else ""
        return MaText.parse((HEAD + f'createNode transform -n "{name}";\ncreateNode {kind} -n "{name}Shape" -p "{name}";\n{cc}{more}').encode())


class TestAgainstMaya(_Case):
    def test_a_skinned_ribbon_and_what_rides_it(self):
        """A skin over a blend shape, a point moved after both; one that comes round, a cluster over
        its skin; one its maker makes yet, bent by a lattice; follicles of each and a mesh on them."""
        off = self.off("ma_nurbs_ribbon")
        self.assertEqual({name: far for name, far in off.items() if far > 2e-6}, {})
        self.assertLessEqual({"ribbon.cv", "tube.cv", "flat.cv", "sleeve.points", "tack2", "slides", "turned", "ring1", "leaf0"}, set(off))

    def test_the_ribbon_most_rigs_have(self):
        """Shaped first by three of its like that bend apart from it, as they stand, then skinned."""
        off = self.off("ma_nurbs_flexi")
        self.assertEqual({name: far for name, far in off.items() if far > 2e-6}, {})

    def test_still_ones(self):
        """Open, closed, coming round one way and both, of degree 1 to 3, with uneven knots, of points
        that pull unevenly, under a mirrored and sized group, shown twice, made yet by their maker."""
        self.assertEqual({name: far for name, far in self.off("ma_nurbs_still").items() if far > 2e-6}, {})

    def test_the_other_deformers(self):
        """A blend shape to one that stands beside it and a wire after it, a bend, keys on its own
        points, a cluster that takes a point in part."""
        self.assertEqual({name: far for name, far in self.off("ma_nurbs_bent").items() if far > 2e-6}, {})

    def test_a_way_that_comes_round_on_few_spans(self):
        """Bug, fixed 2026-12-29: a point such a way has a third time or more is moved by nothing in Maya,
        and moved with the first here, up to 1.7 cm off: of a surface round one way, or both, and a
        curve, by a cluster, a skin, a target and a key."""
        off = self.off("ma_nurbs_few")
        self.assertLess(off["cart"], 2e-4)  # Maya's own measure of how far along a curve one is
        self.assertEqual({name: far for name, far in off.items() if far > 2e-6}, {"cart": off["cart"]})
        self.assertLessEqual({"clip.cv", "boot.cv", "bean.cv", "trio.cv", "quint.cv", "four.cv", "both.cv", "six.cv", "bead", "lace", "cart"}, set(off))

    def test_curves_of_uneven_knots(self):
        """Bent by a cluster or a skin, each ridden: open, with a knot twice, round on uneven knots and on fewer
        spans than their degree, of the 2nd to the 5th degree, of points that pull unevenly."""
        off = self.off("ma_curve_knots")
        riders = {name: far for name, far in off.items() if name.endswith("Bead")}
        self.assertEqual({name: far for name, far in riders.items() if far > 5e-4}, {})  # Maya's own measure of how far along a curve one is
        self.assertEqual({name: far for name, far in off.items() if not name.endswith("Bead") and far > 2e-6}, {})
        self.assertEqual((len(riders), sum(name.endswith(".cv") for name in off)), (18, 18))

    def test_a_curve_beside_a_surface_is_told_as_it_was_bound_whatever_frame_measures_the_scene(self):
        """Its points were read off as it stood bent at that frame, so its rig bent it twice: a rider was .006 cm off a lap."""
        with gzip.open(os.path.join(FIXTURES, "ma_skins_beside.ma.gz"), "rb") as fh:
            text = fh.read().decode("utf-8") + """
createNode transform -n "pop";
createNode animCurveTU -n "grows";
	setAttr -s 2 ".ktv[0:1]"  1 0 6 1;
""" + "".join(f'connectAttr "grows.o" "pop.s{axis}";\n' for axis in "xyz")
        scene = MaText.parse(text.encode("utf-8"))
        bound = {name: MaCurveShape.of(MaEval(scene), scene.find(f"{name}Orig")[0]).points for name in ("flagpoleWay", "bannerWay", "curveShape1", "curveShape2")}
        with tempfile.TemporaryDirectory() as home:
            reading = MaReading(scene.write(os.path.join(home, "late.ma")))
            told = {record["target"]["id"].rsplit("/", 1)[-1]: record["params"]["rest_points"] for record in reading.graph()["records"] if record["params"].get("geometry") == "curve"}
        self.assertGreater(reading.scene.sized_at(), 1.0)
        for name, held in (("flagpoleWay", "flagpoleWay"), ("bannerWay", "bannerWay"), ("cable", "curveShape1"), ("lead", "curveShape2")):
            np.testing.assert_allclose(told[name], bound[held], atol=1e-9, err_msg=name)

    def test_what_lies_on_one_faces_by_one_and_is_pinned_to_one(self):
        off = self.off("ma_nurbs_laid")
        self.assertEqual({name for name, by in off.items() if by > 1e-6}, set(), off)

    def test_what_is_told_of_a_place_of_one(self):
        """Each output Maya gives of a place told by its parameters or shares, past an end and round one
        that comes round too, of the place nearest to a point, of a pin in either space on a sized one, and
        of an aim by two."""
        scene, truth = self.load("ma_nurbs_told")
        values = MaEval(scene)
        for name, rows in truth.items():
            node = scene.find(name)[0]
            for plug, want in rows.items():
                got = values.world(node) if plug == "worldMatrix" else values.three(node, plug) if len(np.ravel(want)) == 3 else values.get(node, plug)
                np.testing.assert_allclose(got, want, atol=1e-6, err_msg=f"{name}.{plug}")

    def test_where_only_maya_finds_the_nearest_place(self):
        """On one that bends sharply Maya at times misses it, and it keeps to what a trim leaves."""
        square = MaNurbsSurface((1, 1), (0, 0), ([0, 1], [0, 1]), [(0, 0, 0), (0, 0, 2), (4, 0, 0), (4, 0, 2)])
        bent = MaNurbsSurface((1, 1), (0, 0), ([0, 1, 2], [0, 1]), [(0, 0, 0), (0, 0, 2), (2, 1, 0), (2, 1, 2), (4, 0, 0), (4, 0, 2)])
        self.assertEqual((square.sought, bent.sought), (True, False))
        square.trimmed = True
        self.assertFalse(square.sought)
        # what is nearest lies on the sharp line itself, or slides along it
        np.testing.assert_allclose(bent.nearest((2.0, 3.0, 0.5)), (1.0, 0.25), atol=1e-9)

    def test_the_place_of_a_rational_one(self):
        """As Maya's ``pointPosition`` of ``dome.uv[.5][.5]``."""
        scene, _truth = self.load("ma_nurbs_still")
        values = MaEval(scene)
        at = MaNurbsSurface.of(values, self.shape(values, "dome")).at(0.5, 0.5)[0]
        np.testing.assert_allclose(MaMatrix.point(at, values.world(scene.find("dome")[0])), (8.0, -3.370242214532872, 0.0), atol=1e-9)


class TestWords(_Case):
    #: Five points round, three of them there again at the end, by two along.
    ROUND = MaNurbsSurface((3, 1), (2, 0), ([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7], [0, 1]), [(a, b, 0.0) for a in (0, 1, 2, 3, 4, 0, 1, 2) for b in (0, 1)])

    def test_it_is_stated_as_it_is_read(self):
        for surface in (self.ROUND, MaNurbsSurface((1, 2), (0, 0), ([0, 2], [0, 0, 1, 1]), [(a, b, a * b) for a in (0, 1) for b in (0, 1, 2)], [1, 0.5, 1, 1, 0.5, 1])):
            text = MaText.new()
            MaParts(text).surface(surface, text.make("nurbsSurface", "oneShape", text.make("transform", "one")))
            values = MaEval(MaText.parse("".join(text.stated()).encode()))
            again = MaNurbsSurface.of(values, self.shape(values, "one"))
            self.assertEqual((again.degrees, again.forms, again.counts, again.knots), (surface.degrees, surface.forms, surface.counts, surface.knots))
            np.testing.assert_allclose(again.points, surface.points)
            self.assertEqual(again.weights is None, surface.weights is None)
            self.assertTrue(again.weights is None or np.allclose(again.weights, surface.weights))

    def test_a_point_that_is_there_twice_is_one(self):
        surface = self.ROUND
        self.assertEqual((surface.counts, surface.single), ((8, 2), (5, 2)))
        self.assertEqual(surface.own.tolist(), list(range(10)))
        self.assertEqual(surface.folded.tolist(), [*range(10), *range(6)])
        self.assertEqual(len(surface.faces), 5)
        self.assertEqual({point for face in surface.faces for point in face}, set(range(10)))

    def test_a_way_some_of_whose_points_stay_is_told_by_all_of_them(self):
        """On fewer spans than its degree a point is there three times, the last of which nothing moves."""
        short = MaNurbsSurface((3, 3), (2, 2), ([float(at) for at in range(-2, 5)], [float(at) for at in range(-2, 6)]), np.zeros((30, 3)))
        self.assertEqual((short.counts, short.folds, short.single), ((5, 6), (False, True), (5, 3)))
        self.assertEqual(short.own.tolist(), [6 * a + b for a in range(5) for b in range(3)])
        self.assertEqual(short.goes.tolist(), [6 * a + b for a in (0, 1, 0, 1) for b in (0, 1, 2, 0, 1, 2)] + [-1] * 6)
        self.assertEqual({point for face in short.faces for point in face}, set(short.own.tolist()))
        self.assertIsNone(MaNurbsSurface((1, 1), (0, 0), ([0, 1], [0, 1]), np.zeros((4, 3))).goes)

    def test_its_points_by_their_components(self):
        surface = self.ROUND
        self.assertEqual(surface.named("cv[1:2][0]"), [2, 4])
        self.assertEqual(surface.named("cv[*][1]"), list(range(1, 16, 2)))
        self.assertEqual(surface.named("vtx[1]"), [])
        self.assertEqual(surface.spans([2, 3, 4]), ["cv[1][0:1]", "cv[2][0]"])
        self.assertEqual([at for word in surface.spans([2, 3, 4]) for at in surface.named(word)], [2, 3, 4])

    def test_what_a_deformer_holds_of_its_points_is_said_of_each_twice(self):
        scene = MaText.new()
        parts, node = MaParts(scene), scene.make("transform", "one")
        shape, bent, mesh = scene.make("nurbsSurface", "oneShape", node), scene.make("nurbsSurface", "oneBent", node), scene.make("mesh", "other", node)
        parts.surface(self.ROUND, shape, bent)
        rows = [f"row{at}" for at in range(10)]
        self.assertEqual(parts.counted(shape, rows), rows + rows[:6])
        self.assertEqual(parts.counted(bent, rows), rows + rows[:6])
        self.assertEqual(parts.counted(mesh, rows), rows)
        self.assertEqual(parts.points(shape, [2, 3]), '1 "cv[1][0:1]"')


class TestShape(_Case):
    def curved(self, degrees=(3, 2), forms=(0, 0), weights=False):
        rng, knots, counts = np.random.default_rng(3), [], []
        for degree, form in zip(degrees, forms):
            held = [0.0] * (degree - 1) + [0.0, 1.0, 2.5, 3.0] + [3.0] * (degree - 1) if form == 0 else [float(at) for at in range(1 - degree, 5 + degree)]
            knots.append(held)
            counts.append(len(held) - degree + 1)
        surface = MaNurbsSurface(degrees, forms, knots, rng.uniform(-1, 1, (counts[0] * counts[1], 3)), rng.uniform(0.5, 2, counts[0] * counts[1]) if weights else None)
        surface.points = surface.points[surface.own][surface.folded]
        if weights:
            surface.weights = surface.weights[surface.own][surface.folded]
        return surface

    def places(self, surface, count=9):
        return np.array([[surface.at(surface.parameter(0, u), surface.parameter(1, v))[0] for v in np.linspace(0, 1, count)] for u in np.linspace(0, 1, count)])

    def test_the_way_it_runs_is_how_its_places_change(self):
        for surface in (self.curved(), self.curved((1, 3), (0, 2)), self.curved((2, 3), (0, 0), True)):
            u, v, by = surface.parameter(0, 0.4), surface.parameter(1, 0.7), 1e-5
            _at, along, beside = surface.at(u, v)
            np.testing.assert_allclose(along, (surface.at(u + by, v)[0] - surface.at(u - by, v)[0]) / (2 * by), atol=1e-6)
            np.testing.assert_allclose(beside, (surface.at(u, v + by)[0] - surface.at(u, v - by)[0]) / (2 * by), atol=1e-6)

    def test_the_nearest_place(self):
        for surface in (self.curved(), self.curved((3, 3), (2, 0)), self.curved((3, 2), (0, 0), True)):
            for spot in ((0.3, 0.2, 0.9), (-1.5, 0.4, 0.1)):
                far = np.linalg.norm(self.places(surface, 60) - spot, axis=2).min()
                near = float(np.linalg.norm(surface.at(*surface.nearest(spot))[0] - spot))
                self.assertLess(near, far + 1e-12)

    def test_told_by_its_pieces_it_is_the_same(self):
        for way in range(2):
            surface = self.curved((3, 3), (0, 0), True)
            np.testing.assert_allclose(self.places(surface.along(way, MaCurveShape.pieces)), self.places(surface), atol=1e-9)

    def test_what_another_apps_own_can_say(self):
        """Even knots, held at an end or not, coming round; or Bezier pieces of one length."""
        even = MaNurbsSurface((3, 1), (0, 0), ([0, 0, 0, 1, 2, 2, 2], [0, 1]), np.zeros((10, 3)))
        self.assertEqual(even.ways, ((False, True, False), (False, False, False)))  # of degree 1 it is at its ends either way
        self.assertEqual(TestWords.ROUND.ways[0], (True, False, False))
        self.assertIsNone(self.curved().ways)  # its knots stand unevenly
        self.assertIsNone(MaNurbsSurface((6, 1), (0, 0), ([*[0] * 6, *[1] * 6], [0, 1]), np.zeros((14, 3))).ways)

    def test_one_that_comes_round_on_few_points_is_none_of_another_apps_own(self):
        """That takes one more than its degree to come round, Maya two."""
        for count, own in ((2, False), (3, False), (4, True)):
            tube = MaNurbsSurface((3, 1), (2, 0), ([float(at) for at in range(-2, count + 3)], [0, 1]), np.zeros((2 * count + 6, 3)))
            self.assertEqual((tube.single[0], tube.ways is not None), (count if count > 2 else 5, own))

    def test_one_whose_knots_do_not_come_round_does_not(self):
        """A file may say of it that it does: Maya draws it by the knots it holds, open (measured)."""
        points = [(math.cos(0.4 * math.pi * at), math.sin(0.4 * math.pi * at), v) for at in range(8) for v in (0, 1)]
        for ends, form in (((-2, 6), 2), ((-2.5, 6.3), 0)):
            tube = MaNurbsSurface((3, 1), (2, 0), ([ends[0], *range(-1, 6), ends[1], 7], [0, 1]), points)
            self.assertEqual((tube.forms, len(tube.own)), ((form, 0), 10 if form else 16))

    def test_bezier_pieces_that_end_where_they_start_come_round(self):
        """Its points then are each there once; one that is open there has them all."""
        ring = [(1, 0, 0), (1, 1, 0), (-1, 1, 0), (-1, -1, 0), (1, -1, 0)]
        for last, form, round_, many in ((ring[0], 1, True, 4), ((1, 0, 0.5), 1, False, 5), (ring[0], 0, False, 5)):
            points = [(x, y, z + v) for x, y, z in (*ring[:4], last) for v in (0, 1)]
            tube = MaNurbsSurface((2, 1), (form, 0), ([0, 0, 1, 1, 2, 2], [0, 1]), points, [1, 1, 2, 2, 1, 1, 2, 2, 1, 1])
            self.assertEqual((tube.ways[0], tube.patch.shape), ((round_, True, True), (many, 2, 4)))


class TestCage(_Case):
    #: A flat one of one span each way.
    FLAT = (1, 1, 0, 0, "no", 2, 0, 1, 2, 0, 1, 4, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1)

    def caged(self, scene):
        values = MaEval(scene)
        return MaNurbsSurface.caged(values, scene.find("oneShape")[0])

    def test_only_one_that_is_bent_or_read_is_a_cage(self):
        self.assertFalse(self.caged(self.scene(*self.FLAT)))
        rider = 'createNode transform -n "rides";\ncreateNode follicle -n "ridesShape" -p "rides";\nconnectAttr "oneShape.l" "ridesShape.is";\n'
        self.assertTrue(self.caged(self.scene(*self.FLAT, more=rider)))
        keyed = 'createNode animCurveTL -n "k";\n\tsetAttr -s 2 ".ktv[0:1]"  1 0 24 1;\nconnectAttr "k.o" "oneShape.cp[1].yv";\n'
        self.assertTrue(self.caged(self.scene(*self.FLAT, more=keyed)))
        self.assertTrue(self.caged(self.scene(1, 1, 0, 0, "no", 3, 0, 1, 3, 2, 0, 1, 6, *[0] * 18)))  # uneven knots

    def test_what_does_not_arrive_is_said(self):
        """Keys on points something else moves too, and what a trim cuts away."""
        cut = self.scene(*self.FLAT, more='\tsetAttr ".tf[0]" -type "nurbsTrimface" no 0;\n')
        self.assertEqual(MaUnread(cut, MaEval(cut)).surfaces(), ({}, {"one": "a trim"}))
        self.assertIn("1 surface (one) arrives whole: what is cut away from one is left out (a trim).", MaUnread(cut, MaEval(cut)).sentences())
        plain = self.scene(*self.FLAT)
        self.assertEqual(MaUnread(plain, MaEval(plain)).sentences(), [])

    def test_a_cluster_over_keyed_points_is_said_by_those(self):
        """It was said to have weights that play, or past 0 or 1, and has neither."""
        text = f'createNode transform -n "one";\ncreateNode nurbsSurface -n "rest" -p "one";\n\tsetAttr ".io" yes;\n\tsetAttr ".cc" -type "nurbsSurface" {" ".join(map(str, self.FLAT))} ;\n'
        text += 'createNode nurbsSurface -n "oneShape" -p "one";\ncreateNode animCurveTL -n "k";\n\tsetAttr -s 2 ".ktv[0:1]"  1 0 9 1;\ncreateNode cluster -n "pulls";\n'
        text += 'createNode transform -n "grip";\ncreateNode clusterHandle -n "gripShape" -p "grip";\nconnectAttr "gripShape.x" "pulls.x";\nconnectAttr "grip.wm" "pulls.ma";\n'
        text += 'connectAttr "k.o" "oneShape.cp[1].yv";\nconnectAttr "rest.ws" "pulls.ip[0].ig";\nconnectAttr "pulls.og[0]" "oneShape.cr";\n'
        scene = MaText.parse((HEAD + text).encode())
        bent, _cut = MaUnread(scene, MaEval(scene)).surfaces()
        self.assertEqual(bent, {"one": ["cluster: the points it moves are keyed, or only Maya works them out", "keys on its own points, over what moves those"]})

    def test_one_only_maya_makes_is_said_by_what_makes_it(self):
        sail = self.scene(more='createNode loft -n "sews";\nconnectAttr "sews.os" "oneShape.cr";\n')
        said = "1 object (one) lands empty: what it draws is left out (nurbsSurface only Maya makes, by loft: delete its history there)."
        self.assertEqual(MaUnread(sail, MaEval(sail)).sentences(), [said])

    def test_one_that_bends_as_it_stands_is_followed(self):
        """A target that is a surface something bends is no shape of its own; another kind is none."""
        scene, _truth = self.load("ma_nurbs_flexi")
        values = MaEval(scene)
        stacks = {name: MaStack(values, MaNurbsSurface.worn(values, self.shape(values, name))) for name in ("strip", "hose")}
        self.assertEqual({name: (sorted(scene.nodes[live.mesh.parents[0]].name for live in stack.lives.values()), stack.why) for name, stack in stacks.items()}, {"strip": (["drawn", "waved", "wrung"], []), "hose": (["like"], [])})
        self.assertEqual({live.world for live in stacks["hose"].lives.values()}, {True})
        self.assertEqual(MaUnread(scene, values).sentences(), [])


    def test_a_hand_moves_the_points_of_a_bent_one_where_the_file_says_so(self):
        """Maya adds the moves of a surface's points, or of a curve's, to what its history gives by a
        switch of the shape alone (*Tweak*): unsaid, it draws it unmoved (measured in Maya 2025)."""
        sheet, line = f'-type "nurbsSurface" {" ".join(map(str, self.FLAT))}', '-type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 1 0 0'
        for kind, held, moves in (("nurbsSurface", sheet, MaNurbsSurface.of), ("nurbsCurve", line, MaCurveShape.of)):
            for said, by in (("", 0.0), ('\tsetAttr ".tw" yes;\n', 0.5)):
                text = f'createNode transform -n "one";\ncreateNode {kind} -n "restShape" -p "one";\n\tsetAttr ".io" yes;\n\tsetAttr ".cc" {held};\n'
                text += f'createNode {kind} -n "oneShape" -p "one";\n{said}\tsetAttr ".cp[1]" -type "double3" 0 0.5 0;\nconnectAttr "restShape.l" "oneShape.cr";\n'
                scene = MaText.parse((HEAD + text).encode())
                values = MaEval(scene)
                rest, one = (moves(values, scene.find(name)[0]).points[1][1] for name in ("restShape", "oneShape"))
                self.assertEqual((kind, bool(said), one - rest), (kind, bool(said), by))


class TestRecords(_Case):
    #: What a rig over a surface is built of.
    MADE = ("follicle",)

    def graph(self, scene):
        return MaRigReading(MaTextScene(scene)).graph()

    def test_what_rides_one_is_a_rivet_as_on_a_mesh(self):
        """At a share of the way along each side, with no map; and a skin says it is a surface's."""
        scene, _truth = self.load("ma_nurbs_ribbon")
        graph = self.graph(scene)
        self.assertEqual((RigGraph.from_dict(graph).problems(), [record for record in graph["records"] if record["op"] == "opaque"]), ([], []))
        rides = {record["target"]["id"]: record for record in graph["records"] if record["op"] == "rivet"}
        self.assertEqual(len(rides), 12)
        turned, slides = rides["/turned"], rides["/slides"]
        self.assertEqual((turned["sources"], turned["params"]["kind"], turned["params"]["flip"]), ([{"id": "/stand/ribbon", "role": "surface", "u": 0.63, "v": 0.2}], "follicle", True))
        self.assertIn("keys", slides["sources"][0]["u"])
        self.assertEqual({record["params"].get("geometry") for record in graph["records"] if record["op"] == "skin" and "sleeve" not in str(record["target"])}, {"surface"})

    def test_what_lies_on_one_is_as_on_a_mesh(self):
        """A pin as a mesh's, with no word of a map; what lays a node by its whole place, or by axes."""
        scene, _truth = self.load("ma_nurbs_laid")
        graph = self.graph(scene)
        self.assertEqual((RigGraph.from_dict(graph).problems(), [record for record in graph["records"] if record["op"] == "opaque"]), ([], []))
        by = {(record["target"]["id"], record["op"]): record for record in graph["records"]}
        self.assertEqual(by["/wheel", "surface"]["params"], {"by_axis": ["x", "y", "z"]})
        self.assertEqual({(source["id"], source["role"]) for key in (("/foot", "surface"), ("/foot", "aim")) for source in by[key]["sources"]}, {("/ground", "surface")})
        self.assertIn("pin(", by["/stud", "matrix"]["params"]["expr"])
        self.assertNotIn("map", by["/badge", "matrix"]["params"]["expr"])

    def test_one_that_is_sized_has_no_square_frame_told(self):
        """Handed a sized surface as it stands in the world, a pin has a frame no matrix of its own tells."""
        scene, _truth = self.load("ma_nurbs_told")
        said = MaTextScene(scene)
        held = {name: said.pinned(scene.find(name)[0]) for name in ("pin_a_w_0_0", "pin_a_w_1_0", "pin_a_l_0_0", "pin_c_w_0_0", "pin_c_w_1_0")}
        self.assertEqual({name: None if on is None else on["moved"] for name, on in held.items()}, {"pin_a_w_0_0": None, "pin_a_w_1_0": None, "pin_a_l_0_0": False, "pin_c_w_0_0": True, "pin_c_w_1_0": False})

    def test_it_is_built_again_as_it_was(self):
        scene, truth = self.load("ma_nurbs_ribbon")
        truth.pop("moved")
        graph = self.graph(scene)
        records = [record for record in graph["records"] if record["op"] == "rivet"]
        scene.drop(*(node.id for node in scene.nodes.values() if node.type in self.MADE))
        for name in (record["target"]["id"].strip("/") for record in records):  # each where it stood
            node, world = scene.find(name)[0], truth["1"][name][:16]
            scene.put(node, "translate", *world[12:15], kind="double3")
            scene.put(node, "rotate", *map(math.degrees, MaMatrix.euler(world, 0)), kind="double3")
        out = MaRigBuilder(scene).build({**graph, "records": records}, list(scene.nodes.values()))
        self.assertEqual(([entry for entry in out["report"] if entry["severity"] == "error"], out["baked"]), ([], []))
        made = [node for node in scene.nodes.values() if node.type == "follicle"]
        self.assertEqual({(scene.nodes[uid].type, plug.split("[")[0]) for node in made for to, (uid, plug) in node.sources.items() if to == "inputSurface"}, {("nurbsSurface", "local")})
        self.assertEqual([node.name for node in made if "inputMesh" in node.sources or "mapSetName" in node.values], [])
        values = MaEval(scene)
        for frame, rows in truth.items():
            values.go(float(frame))
            for name in (record["target"]["id"].strip("/") for record in records):
                np.testing.assert_allclose(values.world(scene.find(name)[0]), rows[name][:16], atol=1e-5, err_msg=name)


if __name__ == "__main__":
    unittest.main()

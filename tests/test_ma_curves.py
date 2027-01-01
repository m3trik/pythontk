# !/usr/bin/python
# coding=utf-8
"""``MaCurveShape``: a curve of a ``.ma``, and the same curve told another way."""

import gzip
import math
import os
import random
import tempfile
import unittest

import numpy as np

import pythontk as ptk

Curve = ptk.MaCurveShape
HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l {unit} -a degree -t film;\n'


def points(count, seed=2):
    pick = random.Random(seed)
    return [tuple(pick.uniform(-2, 2) for _ in range(3)) for _ in range(count)]


def walk(curve, steps=97):
    low, high = curve.domain
    return np.array([curve.at(low + (high - low) * i / steps) for i in range(steps + 1)])


def nodes(text, unit="cm"):
    """``(the nodes of the scene *text*, the id of the one called s)``."""
    with tempfile.TemporaryDirectory() as home:
        path = os.path.join(home, "s.ma")
        with open(path, "w", encoding="utf-8") as file:
            file.write(HEAD.format(unit=unit) + text)
        held = ptk.MaReading(path).nodes
    return held, next(uid for uid, node in held.nodes.items() if node.name == "s")


class MaCurvesTest(unittest.TestCase):
    def test_pieces_run_where_the_curve_does(self):
        weights = [0.4, 1.0, 2.0, 0.7, 1.0, 1.3, 0.5, 1.1]
        for degree in (2, 3, 4, 5):
            for closed in (False, True):
                for pull in (None, weights):
                    with self.subTest(degree=degree, closed=closed, weighed=bool(pull)):
                        curve = Curve.even(degree, points(8), closed, weights=pull)
                        self.assertTrue(curve.is_even)
                        held = curve.pieces()
                        self.assertTrue(held.is_bezier)
                        np.testing.assert_allclose(walk(held), walk(curve), atol=1e-12)
                        self.assertAlmostEqual(held.length(), curve.length(), 9)

    def test_uneven_knots_are_told_and_pieced(self):
        curve = Curve(3, 0, [0, 0, 0, 0.3, 1.7, 1.7, 4, 4, 4], points(7))
        self.assertFalse(curve.is_even or curve.is_bezier)
        np.testing.assert_allclose(walk(curve.pieces()), walk(curve), atol=1e-12)

    def test_one_that_comes_round_on_fewer_points_than_another_app_takes_is_told_by_all_of_them(self):
        """Another app's own takes one more than its degree to come round, Maya two. In pieces, as it was
        once told, no point of it was one a hook could take."""
        for degree in (2, 3, 5):
            for count in range(2, 8):
                with self.subTest(degree=degree, count=count):
                    curve = Curve.even(degree, points(count), closed=True)
                    self.assertEqual(len(curve.points), count + degree)
                    np.testing.assert_allclose(curve.at(curve.domain[0]), curve.at(curve.domain[1]), atol=1e-12)
                    self.assertEqual((curve.plain, curve.rounds, curve.holds_whole([0])), (True, count > degree, True))
                    np.testing.assert_allclose(walk(curve.pieces()), walk(curve), atol=1e-12)

    def test_a_point_it_has_twice_goes_with_the_first_and_one_more_with_none(self):
        """As Maya moves them, whatever does (measured): what is told of a point is that of the one it is
        again, and what a third has nothing moves."""
        for count, goes in ((4, [0, 1, 2, 3, 0, 1, 2]), (3, [0, 1, 2, 0, 1, 2]), (2, [0, 1, 0, 1, -1])):
            curve = Curve.even(3, points(count), closed=True)
            self.assertEqual(curve.goes.tolist(), goes)
            self.assertEqual(ptk.MaMesh.spread(curve.goes, {1: "held"}), {at: "held" for at, own in enumerate(goes) if own == 1})
        self.assertIsNone(Curve.even(3, points(5)).goes)
        held = ptk.MaMesh()
        self.assertEqual(held.settled([1, 2], 0), [1, 2])
        held.goes = curve.goes
        self.assertEqual(held.settled(np.array([5.0, 6.0, 7.0, 8.0, 9.0]), 0.0).tolist(), [5.0, 6.0, 5.0, 6.0, 0.0])
        self.assertEqual(held.settled(np.ones((5, 3)) * [[1], [2], [3], [4], [5]], np.zeros((5, 3)))[:, 1].tolist(), [1.0, 2.0, 1.0, 2.0, 0.0])

    def test_the_pieces_of_one_have_no_empty_ends(self):
        """Another app has Bezier pieces that start before the first point it draws: no curve of Maya's
        has a span of no length at an end, so those go with the points nothing else is drawn by."""
        for knots, first, last in (([-1, 0, 0, 0, 1, 1, 1, 2, 2], 1, 5), ([0, 0, 0, 1, 1, 1, 1, 1], 0, 4)):
            rows = points(len(knots) - 2)
            curve = Curve(3, 0, knots, rows).pieces()
            self.assertEqual((curve.knots, curve.points), ([0, 0, 0, 1, 1, 1], rows[first:last]))

    LINE = '\tsetAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 1 0 0;\n'

    def reading(self, text):
        with tempfile.TemporaryDirectory() as home:
            path = os.path.join(home, "s.ma")
            with open(path, "w", encoding="utf-8") as file:
                file.write(HEAD.format(unit="cm") + text)
            return ptk.MaReading(path)

    def said(self, text):
        """What the reader of the scene *text* says it leaves."""
        return self.reading(text).unread()

    def test_one_beside_what_its_object_draws_arrives(self):
        """It was dropped without a word, as a second mesh was, then left out and said; curves are one object's."""
        sheet = '\tsetAttr ".cc" -type "nurbsSurface" 1 1 0 0 no 2 0 1 2 0 1 4 0 0 0 0 0 2 4 0 0 4 0 2;\n'
        line = f'createNode nurbsCurve -n "way" -p "s";\n{self.LINE}'
        top = 'createNode transform -n "s";\n'
        for others, lands in (
            (f'createNode nurbsSurface -n "a" -p "s";\n{sheet}{line}', ["s", "way"]),
            (f'createNode camera -n "a" -p "s";\n{line}', ["s", "way"]),
            (f'createNode locator -n "a" -p "s";\n{line}', ["s", "a"]),
            (f'createNode camera -n "a" -p "s";\ncreateNode nurbsSurface -n "b" -p "s";\n{sheet}', ["s", "b"]),
            (line, ["s"]),
            (f'{line}createNode nurbsCurve -n "back" -p "s";\n{self.LINE}', ["s"]),
            (f'{line}createNode clusterHandle -n "a" -p "s";\n', ["s"]),
        ):
            with self.subTest(others=others):
                reading = self.reading(top + others)
                self.assertEqual([held.name for held in reading.nodes.nodes.values()], lands)
                self.assertEqual([one for one in reading.unread() if "way" in one], [])

    def test_the_points_a_hand_moved_over_what_bends_one_are_said(self):
        """No hook of the other app comes after those that bend it: they were lost without a word. Bug, fixed
        2026-12-29: it was said too of a curve that arrives with them, and without what bends it."""
        head = 'createNode transform -n "s";\ncreateNode nurbsCurve -n "rest" -p "s";\n\tsetAttr ".io" yes;\n%screateNode nurbsCurve -n "way" -p "s";\n%s'
        pulls = 'createNode transform -n "h";\ncreateNode clusterHandle -n "hShape" -p "h";\ncreateNode cluster -n "pulls";\nconnectAttr "h.wm" "pulls.ma";\nconnectAttr "hShape.x" "pulls.x";\n'
        binds = 'createNode joint -n "j";\ncreateNode skinCluster -n "pulls";\nconnectAttr "j.wm" "pulls.ma[0]";\n'
        last = 'connectAttr "rest.ws" "pulls.ip[0].ig";\nconnectAttr "pulls.og[0]" "way.cr";\n'
        move, tweak = '\tsetAttr ".cp[1]" -type "double3" 0 0.5 0;\n', '\tsetAttr ".tw" yes;\n'
        round_ = self.LINE.replace(" 0 no 3", " 1 no 3")
        self.assertNotEqual(round_, self.LINE)
        lost = ["1 curve (s) arrives without the points moved by hand over what bends a curve (cv[1])."]
        for name, line, more, bends, said in (
            ("cluster", self.LINE, move + tweak, pulls, lost),
            ("skin", self.LINE, move + tweak, binds, lost),
            ("Maya moves none unsaid", self.LINE, move, pulls, []),
            ("none is moved", self.LINE, tweak, pulls, []),
            ("no record binds a closed one", round_, move + tweak, pulls, []),
            ("a bend is none", self.LINE, move + tweak, 'createNode nonLinear -n "pulls";\n', []),
            ("shapes take them along", self.LINE, move + tweak, 'createNode blendShape -n "pulls";\n', []),
        ):
            with self.subTest(name):
                self.assertEqual([one for one in self.said(head % (line, more) + bends + last) if "by hand" in one], said)

    def test_a_smooth_curve_passes_its_points_and_is_told_by_them(self):
        for closed in (False, True):
            passes = points(6)
            curve = Curve.smooth(passes, closed)
            low, _high = curve.domain
            np.testing.assert_allclose([curve.at(low + i) for i in range(6)], passes, atol=1e-12)
            np.testing.assert_allclose(curve.passes(), passes, atol=1e-12)
        bent = Curve.smooth(points(6))
        bent.points[4] = (9.0, 0.0, 0.0)
        self.assertIsNone(bent.passes())

    def test_a_weighed_curve_is_written_where_its_points_stand(self):
        """Measured in Maya 2025: a file holds a weighed point where it stands, unmultiplied."""
        words = "2 1 0 yes 3 4 0 0 1 1 3 0 0 0 1 2 0 0 0.5 2 2 0 1".split()
        curve = Curve.read(words)
        self.assertEqual((curve.points[1], curve.weights), ((2.0, 0.0, 0.0), [1.0, 0.5, 1.0]))
        np.testing.assert_allclose(curve.at(0.5), (4 / 3, 2 / 3, 0), atol=1e-12)  # as Maya says it
        self.assertEqual([ptk.MaText.word(word) for word in curve.words()], words)
        arc = Curve(2, 0, [0, 0, 1, 1], [(1, 0, 0), (1, 1, 0), (0, 1, 0)], [1.0, math.sqrt(0.5), 1.0])  # a quarter circle
        self.assertAlmostEqual(arc.length(), math.pi / 2, 5)

    CURVE = 'createNode transform -n "s";\ncreateNode {kind} -n "sShape" -p "s";\n{said}\tsetAttr ".cc" -type "nurbsCurve" \n\t\t3 1 0 no 3\n\t\t6 0 0 0 1 1 1\n\t\t4\n\t\t0 0 0\n\t\t0 1 0\n\t\t1 2 0\n\t\t2 2 0\n\t\t;\n'

    def test_a_curve_drawn_by_handles_is_a_curve(self):
        held, uid = nodes(self.CURVE.format(kind="bezierCurve", said=""))
        self.assertEqual(held.nodes[uid].kind, "Curve")
        ((_name, curve),) = held.splines(uid)
        self.assertTrue(curve.by_handles)

    def test_a_curve_arnold_renders_is_a_strand_as_thick_as_it_says(self):
        """Measured in Arnold 5.4.5: its radius is half the width, in centimeters whatever the
        scene's unit, and its node's scale reaches it. Bug, fixed 2026-12-23: told in the
        file's unit beside points in centimeters, one of a file in meters was 100 times too thin."""
        for unit, apart in (("cm", 1.0), ("m", 100.0)):
            said = '\tsetAttr ".rcurve" yes;\n\tsetAttr ".cwdth" 0.25;\n'
            held, uid = nodes(self.CURVE.format(kind="nurbsCurve", said=said), unit)
            self.assertEqual(held.nodes[uid].kind, "Strands")
            ((curve, radii, given),) = held.strands(uid)
            self.assertEqual((len(radii), given), (1, {}))
            self.assertAlmostEqual(math.dist(*curve.points[:2]), apart)
            self.assertAlmostEqual(radii[0], 0.125)

    def test_a_row_of_numbers_there_and_back(self):
        held, uid = nodes(self.CURVE.format(kind="nurbsCurve", said=""))
        scene, shape = held.scene, held.nodes[uid].curves[0]
        self.assertIsNone(scene.array_of(shape, "tilt"))
        scene.give_array(shape, "tilt", [0.0, 0.5, 1.0, 2.0])
        self.assertEqual(scene.array_of(shape, "tilt"), [0.0, 0.5, 1.0, 2.0])
        ((_curve, given),) = held.given_curves(uid)
        self.assertEqual(given, {"tilt": [0.0, 0.5, 1.0, 2.0]})

    def test_a_curve_that_says_its_points_is_a_run_of_a_mesh(self):
        """Maya fails on a mesh with an edge no face has: a writer states each run of them so.
        Added: 2026-12-21"""
        held, uid = nodes(self.CURVE.format(kind="nurbsCurve", said=""))
        self.assertEqual(held.wires(uid), [])
        held.scene.give_array(held.nodes[uid].curves[0], held.VERTEX, [4, 7, 5, 6])
        ((curve, points),) = held.wires(uid)
        self.assertEqual((len(curve.points), points), (4, [4, 7, 5, 6]))
        self.assertNotIn(held.VERTEX, held.notes(uid, True))

    def test_a_joint_is_drawn_by_its_curves(self):
        """Drawn by them alone unless it says another way, which is then a note of it.
        Added: 2026-12-21"""
        for said, note in (("\tsetAttr \".ds\" 2;\n", None), ("", "Bone")):
            text = self.CURVE.format(kind="nurbsCurve", said="").replace('transform -n "s";\n', f'joint -n "s";\n{said}')
            held, uid = nodes(text)
            self.assertEqual((held.nodes[uid].kind, len(held.nodes[uid].curves)), ("Joint", 1))
            self.assertEqual(held.notes(uid).get("drawStyle"), note)


class BentTest(unittest.TestCase):
    """A curve another app's shape keys and hooks move, as it is stated: a blend shape of its
    ``cv``, then clusters. Bug, fixed 2026-12-24: one was read as it lay before them."""

    #: Two points of a Bezier, at 0 and 6, and the handle between that each has.
    ROWS = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (4.0, 0.0, 0.0), (6.0, 0.0, 0.0)]

    def read(self, still=True, takes=(2, 3), kinds=None, put=(), envelope=1.0, relative=None, wherever=True, turned=90.0):
        """``(the nodes, its id)`` of the curve under *s*: a shape that lifts its last two
        points by 1, half on, then *h*, which was at 6 as it was bound, three higher now and
        *turned* by 90 degrees, holding those it *takes*. *still*, or *s* is keyed from 0 to 5 by
        frame 11 and is counted from as it stands (*wherever*, else from where it stood). *kinds*
        of its handles, of which *put* are keyed 0 to 2 over all that. *relative*: what is keyed
        so in place of *s*, the group *g* the two hang under or that of a cluster so named."""
        ma = ptk.MaText.new()
        above = ma.make("transform", "g") if relative else None
        owner, handle = ma.make("transform", "s", above), ma.make("transform", "h", above)
        shape, held = ma.make("bezierCurve", "sShape", owner), ma.make("bezierCurve", "sShapeOrig", owner, 'setAttr ".io" yes')
        ma.put(held, "cc", *Curve.bezier(self.ROWS).words(), kind="nurbsCurve")
        ma.put(handle, "t", 0 if relative else 6, 3, 0, kind="double3")
        for pivot in ("rp", "sp") if relative else ():  # as Maya's tool makes one
            ma.put(handle, pivot, 6, 0, 0, kind="double3")
        ma.put(handle, "r", 0, 0, turned, kind="double3")
        parts, frames = ptk.MaParts(ma), [1.0, 11.0]
        if not still:
            parts.play(above if relative == "g" else owner, "tx", frames, [0.0, 5.0])
        last = parts.targets(held, (held, "l"), "keys", [("lift", [2, 3], np.array([[0, 1, 0], [0, 1, 0]], "f8"), 0.5, None)])
        cluster = ptk.MaCluster.make(ma, "holds", handle, bool(relative))
        into = ptk.MaMatrix.IDENTITY if relative else ptk.MaMatrix.translation((-6, 0, 0))
        ptk.MaCluster.count(ma, cluster, owner, into, ptk.MaMatrix.IDENTITY if still or relative or not wherever else None)
        ma.put(cluster, "en", envelope)
        if not relative:  # where its handle stood as it was bound
            ma.put(cluster, "wcm", *ptk.MaMatrix.translation((6, 0, 0)), kind="matrix")
        ma.wire(*last, cluster, "ip[0].ig")
        ma.wire(held, "l", cluster, "orggeom[0]")
        ma.put(held, "gtag[0].gtagnm", "taken", kind="string")
        ma.say(held, f'setAttr ".gtag[0].gtagcmp" -type "componentList" {parts.spans("cv", np.array(takes))}')
        ma.put(cluster, "ip[0].gtg", "taken", kind="string")
        ma.wire(cluster, "og[0]", shape, "cr")
        for name, row in (kinds or {}).items():
            ma.give_array(shape, name, row)
        for at in put:
            parts.play(shape, f"controlPoints[{at}].yValue", frames, [0.0, 2.0])
        with tempfile.TemporaryDirectory() as home:
            reading = ptk.MaReading(ma.write(os.path.join(home, "s.ma")))
        return reading.nodes, next(uid for uid, node in reading.nodes.nodes.items() if node.name == "s")

    def stands(self, held, uid, frame=1.0):
        held.values.go(frame)
        return np.array(Curve.of(held.values, held.nodes[uid].curves[0]).points)

    def test_it_stands_where_its_shapes_and_its_clusters_take_it(self):
        held, uid = self.read()
        self.assertTrue(held.bent(uid))
        np.testing.assert_allclose(self.stands(held, uid), [(0, 0, 0), (2, 0, 0), (5.5, 1, 0), (5.5, 3, 0)], atol=1e-6)

    def test_it_is_given_as_it_lies_before_them(self):
        held, uid = self.read()
        ((curve, _given),) = held.given_curves(uid)
        np.testing.assert_allclose(curve.points, self.ROWS)
        self.assertTrue(curve.by_handles)
        mesh, (step,) = held.mesh(uid), [step for step in held.mesh(uid).deforms if step.type == "cluster"]
        _cluster, points, into, *_how = ptk.MaDeforms(held.values, held.nodes[uid].curves[0], mesh).holds(step)
        self.assertEqual(points.tolist(), [2, 3])
        np.testing.assert_allclose(np.reshape(into, (4, 4))[3, :3], (-6, 0, 0), atol=1e-9)

    def test_one_that_moves_is_held_where_its_handle_is(self):
        """What a cluster holds stands by the handle, and so goes back in the curve's own space."""
        held, uid = self.read(still=False)
        self.assertTrue(held.bent(uid))
        still, moved = self.stands(held, uid), self.stands(held, uid, 11.0)
        np.testing.assert_allclose(moved - still, [(0, 0, 0), (0, 0, 0), (-5, 0, 0), (-5, 0, 0)], atol=1e-6)

    def test_one_moved_whole_with_its_handle_is_held(self):
        """The usual rig, moved by a group: a *relative* cluster counts its points from there, and is
        no hook where its curve moves in that. Maya reads no *Bind Pre Matrix* of a relative one.
        Any other counts from where its curve stood, and says so where that moves on: its points go
        as far again. Bug, fixed 2026-12-26: it was told as no hook."""
        held, uid = self.read(still=False, relative="g")
        held.scene.put(held.scene.find("holds")[0], "pm", *ptk.MaMatrix.translation((-6, 0, 0)), kind="matrix")
        held.values.forget()
        self.assertTrue(held.bent(uid))
        still, moved = self.stands(held, uid), self.stands(held, uid, 11.0)
        np.testing.assert_allclose(moved, still, atol=1e-6)
        np.testing.assert_allclose(still[2:], [(5.5, 1, 0), (5.5, 3, 0)], atol=1e-6)
        held, uid = self.read(still=False, relative="s")
        self.assertFalse(held.bent(uid))
        held, uid = self.read(still=False, wherever=False)
        self.assertTrue(held.bent(uid))
        ((*_held, stood),) = ptk.MaDeforms(held.values, held.nodes[uid].curves[0], held.mesh(uid)).held()
        self.assertEqual(tuple(stood), tuple(ptk.MaMatrix.IDENTITY))
        np.testing.assert_allclose(self.stands(held, uid, 11.0), self.stands(held, uid), atol=1e-6)

    def test_an_uneven_curve_is_held_whole_by_all_of_it_alone(self):
        """One whose knots are uneven has a point for a mix of these in another app, which no hook
        takes in part: it is no curve of hooks, but its clusters are told for a rig to make."""
        uneven = Curve(3, 0, [0, 0, 0, 1, 3, 3, 3], [(float(at), 0.0, 0.0) for at in range(5)])
        self.assertFalse(uneven.holds_whole([1, 2]))
        self.assertTrue(uneven.holds_whole(range(5)))
        self.assertTrue(Curve.even(3, uneven.points).holds_whole([1, 2]))
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_clusters.ma.gz")
        with tempfile.TemporaryDirectory() as home, gzip.open(path, "rb") as packed:
            with open(os.path.join(home, "s.ma"), "wb") as out:
                out.write(packed.read())
            nodes = ptk.MaReading(out.name).nodes
        self.assertFalse(any(nodes.bent(uid) for uid in nodes.nodes))
        scene = ptk.MaTextScene(nodes.scene)
        ((_shape, told),) = scene.clusters(nodes.scene.find("mid")[0])
        self.assertEqual([one.name for one in told["clusters"]], ["start", "mid", "late", "last"])

    def test_one_taken_in_part_is_a_hook_where_its_handle_stands_turned_as_it_was(self):
        """A share of a cluster takes a point along the arc of its handle's turn, one of a hook
        straight: they are one where it does not turn. Bug, fixed 2026-12-25: neither was read."""
        held, uid = self.read(envelope=0.5)
        self.assertFalse(held.bent(uid))
        held, uid = self.read(envelope=0.5, turned=0.0)
        self.assertTrue(held.bent(uid))
        np.testing.assert_allclose(self.stands(held, uid), [(0, 0, 0), (2, 0, 0), (4, 2, 0), (6, 2, 0)], atol=1e-6)
        (step,) = [step for step in held.mesh(uid).deforms if step.type == "cluster"]
        *_rest, shares, _stood = ptk.MaDeforms(held.values, held.nodes[uid].curves[0], held.mesh(uid)).holds(step)
        self.assertEqual(shares.tolist(), [0.5, 0.5])
        for most, hooked in ((1.0, True), (1.2, False)):  # a hook's strength ends at the whole
            held, uid = self.read(turned=0.0)
            step = held.scene.nodes[held.scene.find("holds")[0].id]
            ptk.MaParts(held.scene).play(step, "en", [1.0, 11.0], [0.0, most])
            held.values.forget()
            self.assertEqual(held.bent(uid), hooked, most)

    def test_a_share_is_taken_of_each_part_of_its_handles_frame(self):
        """Of its size, its turn and its move from what it was counted from, about its pivots, and
        of its rotate axis as a turn before that (Maya 2025's own points). Bug, fixed 2026-12-25:
        none was known of a handle with a pivot, or an axis, whose share was counted from anywhere."""
        ma = ptk.MaText.new()
        owner, handle = ma.make("transform", "s"), ma.make("transform", "h")
        shape, held = ma.make("nurbsCurve", "sShape", owner), ma.make("nurbsCurve", "sShapeOrig", owner, 'setAttr ".io" yes')
        ma.put(held, "cc", *Curve.even(3, [(0, 0, 0), (1, 2, 0), (3, 1, 1), (5, 0, 2)]).words(), kind="nurbsCurve")
        for plug, value in {"t": (5, 1, -2), "r": (40, -20, 80), "s": (2, 1, 3), "rp": (3, 1, 0), "sp": (1, -2, 1), "ra": (20, 50, -70)}.items():
            ma.put(handle, plug, *value, kind="double3")
        rests = ptk.MaMatrix.product(ptk.MaMatrix.scaling((1.5, 1, 0.7)), ptk.MaMatrix.rotation(np.radians((10, 0, 35)).tolist()), ptk.MaMatrix.translation((2, 1, 0)))
        cluster = ptk.MaCluster.make(ma, "holds", handle, False)
        ptk.MaCluster.count(ma, cluster, owner, ptk.MaMatrix.inverse(rests), ptk.MaMatrix.IDENTITY)
        ma.put(cluster, "wcm", *rests, kind="matrix")
        ma.put(cluster, "en", 0.4)
        ma.wire(held, "ws", cluster, "ip[0].ig")
        ma.wire(held, "l", cluster, "orggeom[0]")
        ma.wire(cluster, "og[0]", shape, "cr")
        with tempfile.TemporaryDirectory() as home:
            nodes = ptk.MaReading(ma.write(os.path.join(home, "s.ma"))).nodes
        drawn = Curve.of(nodes.values, nodes.scene.find("sShape")[0])
        want = [(1.244507, -1.636521, 0.529162), (2.394423, 0.529169, 0.043218), (5.615226, -1.248696, 0.713973), (8.836029, -3.026562, 1.384727)]
        np.testing.assert_allclose(drawn.points, want, atol=2e-6)

    def test_points_moved_by_hand_over_shapes_alone_are_a_part_of_its_rest(self):
        """The two add, as on a mesh. Bug, fixed 2026-12-29: it arrived without its blend shape."""
        for form, points in ((0, 7), (2, 6), (2, 2)):  # an open one, and two that come round, one of a point that stays
            with self.subTest(form=form, points=points):
                ma = ptk.MaText.new()
                owner = ma.make("transform", "s")
                shape, held = ma.make("nurbsCurve", "sShape", owner), ma.make("nurbsCurve", "sShapeOrig", owner, 'setAttr ".io" yes')
                rest = Curve.even(3, [(float(at), 0.0, float(at % 2)) for at in range(points)], closed=form == 2)
                ma.put(held, "cc", *rest.words(), kind="nurbsCurve")
                last = ptk.MaParts(ma).targets(held, (held, "l"), "keys", [("lift", [0], np.array([[0, 1, 0]], "f8"), 0.5, None)])
                ma.wire(*last, shape, "cr")
                ma.put(shape, "tw", True)
                ma.put(shape, "cp[1]", 0, 2, 0, kind="double3")
                with tempfile.TemporaryDirectory() as home:
                    nodes = ptk.MaReading(ma.write(os.path.join(home, "s.ma"))).nodes
                uid = next(uid for uid, node in nodes.nodes.items() if node.name == "s")
                self.assertTrue(nodes.bent(uid))
                ((given, _more),) = nodes.given_curves(uid)
                goes = np.arange(points) if form == 0 else rest.goes
                want = np.array(rest.points) + np.where(goes == 1, 2.0, 0.0)[:, None] * (0, 1, 0)
                np.testing.assert_allclose(given.points, want, atol=1e-9)
                np.testing.assert_allclose(self.stands(nodes, uid), want + np.where(goes == 0, 0.5, 0.0)[:, None] * (0, 1, 0), atol=1e-6)
                self.assertEqual(len(nodes.shapes(uid)), 1)

    def test_a_handle_that_goes_with_the_points_beside_it_may_be_keyed(self):
        """A handle of a kind that is told by the points beside it stands by them, as none of
        Maya's does: they are keyed over what moves the curve, and are its own to stand again."""
        kinds = {"handle_left_type": [0, 1], "handle_right_type": [2, 0]}  # points 2 and 1
        held, uid = self.read(kinds=kinds, put=(1, 2))
        np.testing.assert_allclose(self.stands(held, uid, 11.0) - self.stands(held, uid), [(0, 0, 0), (0, 2, 0), (0, 2, 0), (0, 0, 0)], atol=1e-6)
        self.assertTrue(held.bent(uid))
        held.scene.put(held.nodes[uid].node, "ty", 7)
        held.values.forget()
        np.testing.assert_allclose(np.array(Curve.of(held.values, held.nodes[uid].curves[0], "worldSpace[0]").points)[0], (0, 7, 0))
        ((_curve, given),) = held.given_curves(uid)
        self.assertEqual(given, kinds)
        for how in ({"kinds": kinds, "put": (3,)}, {"put": (1,)}):  # any other, over a cluster, stands still, told of, and what moves the curve stays live
            held, uid = self.read(**how)
            self.assertTrue(held.bent(uid))
            np.testing.assert_allclose(self.stands(held, uid, 11.0), self.stands(held, uid), atol=1e-6)


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""``MaParts``: values keyed into a ``.ma``'s text, by the keys that were set where they play them."""

import math
import unittest

import numpy as np

import pythontk as ptk


class TestPlayed(unittest.TestCase):
    """What plays a plug, read back by the file's own reader."""

    def setUp(self):
        self.scene = ptk.MaText.new()
        self.parts = ptk.MaParts(self.scene)
        self.lamp = self.scene.make("spotLight", "lampShape", self.scene.make("transform", "lamp"))
        self.frames = list(range(1, 21))

    @staticmethod
    def eased(first, last, start=1.0, end=20.0):
        """Two keys eased flat into each other."""
        third = (end - start) / 3.0
        return ptk.KeyCurve(
            [
                ptk.CurveKey(start, first, (-third, 0.0), (third, 0.0), "bezier"),
                ptk.CurveKey(end, last, (-third, 0.0), (third, 0.0), "bezier"),
            ]
        )

    def keyed(self, node, plug):
        """``(how many keys play *plug*, its value at each of the frames in the file's units)``."""
        values = ptk.MaEval(self.scene)
        source = values.source(node, plug)
        self.assertIsNotNone(source, plug)
        played = []
        for frame in self.frames:
            values.go(frame)
            played.append(values.number(node, plug) / values.unit(node, plug))
        return len(values.curve(source[0]).xs), np.array(played)

    def test_the_keys_that_were_set_land_in_the_values_place(self):
        curve = self.eased(0.25, 2.0)
        for what, by, plug in (("as they are", 1.0, "intensity"), ("in another unit", 100.0, "dropoff")):
            with self.subTest(what):
                values = curve.values_at(self.frames) * by
                self.assertTrue(self.parts.play(self.lamp, plug, self.frames, values, keys=[curve]))
                count, played = self.keyed(self.lamp, plug)
                self.assertEqual(count, 2)
                np.testing.assert_allclose(played, values, atol=2e-4 * by)

    def test_a_small_number_is_keyed_as_it_is(self):
        """Bug, fixed 2026-12-30: each time and each value of a key nearer 0 than what a size of 0 lands as was made 0. Of a size
        alone that is one: a plain number, and no other as small."""
        cube = self.scene.make("transform", "cube")
        small = [2.0**-27, 1e-8, -1e-12, 3e-9, 0.0, 1.0]
        for plug, want in (("translateX", small), ("rotateX", small), ("scaleX", [0.0, 1e-8, 0.0, 3e-9, 0.0, 1.0])):
            with self.subTest(plug):
                keys = [ptk.CurveKey(at, value, (-0.1, 0.0), (0.1, 0.0), "linear") for at, value in zip((-1e-9, 1.0, 2.0, 3.0, 4.0, 5.0), np.float32(small).tolist())]
                curve = self.scene.make(self.parts.curves_as(cube, plug), f"cube_{plug}")
                self.scene.wire(curve, "o", cube, plug)
                self.assertTrue(self.parts.key(curve, ptk.KeyCurve(keys)))
                told = ptk.MaEval(self.scene).run(curve, "keyTimeValue", 2)
                np.testing.assert_allclose([told[at][1] for at in sorted(told)], want, rtol=1e-6, atol=0.0)
                self.assertEqual(told[0][0], -1e-9)

    def test_a_handle_past_its_span_is_keyed_as_it_plays(self):
        """Bug, fixed 2026-12-30: a handle longer than its span, which its app shortens as it plays, was written as it is
        held, and Maya, which has a law of its own for such a one, played the curve another way."""
        keys = [
            ptk.CurveKey(1.0, 0.0, (-3.0, 0.0), (9.0, 2.0), "bezier"),
            ptk.CurveKey(7.0, 2.0, (-2.0, -0.5), (3.0, 0.75), "bezier"),
            ptk.CurveKey(9.0, 2.1, (-2.0, -0.5), (3.0, 0.75), "bezier"),
            ptk.CurveKey(20.0, -1.0, (-14.0, 0.4), (40.0, 0.7), "bezier"),
        ]
        for end in ("constant", "linear"):
            with self.subTest(end):
                curve = ptk.KeyCurve(keys, pre_infinity=end, post_infinity=end)
                node = self.scene.make("animCurveTU", f"long_{end}")
                self.assertTrue(self.parts.key(node, curve))
                values, at = ptk.MaEval(self.scene), np.arange(-4.0, 26.0, 0.25)
                held = values.curve(node)
                np.testing.assert_allclose(held.at_each(at / values.fps), curve.values_at(at), atol=1e-6)
                self.assertEqual(len(values.key_curve(node, values.fps).keys), 4)

    def test_keys_that_hold_are_kept(self):
        self.assertTrue(self.parts.play(self.lamp, "in", self.frames, [3.0] * 20, keys=[self.eased(3.0, 3.0)]))
        count, played = self.keyed(self.lamp, "intensity")
        self.assertEqual((count, set(played)), (2, {3.0}))

    def test_straight_keys_go_straight_on(self):
        """Maya goes on past an end by that key's own tangent, and a straight one there that says
        nothing is level (measured). Bug, fixed 2026-12-24: keys that go on along their span
        stood still past them, and Maya's that stand still went on."""
        straight = ptk.KeyCurve([ptk.CurveKey(5, 0.0, interpolation="linear"), ptk.CurveKey(9, 2.0, interpolation="linear")], pre_infinity="linear", post_infinity="linear")
        node = self.scene.make("animCurveTU", "goes")
        self.assertTrue(self.parts.key(node, straight))
        lamp = self.scene.find("lamp")[0]
        self.scene.wire(node, "o", lamp, "sx")
        values = ptk.MaEval(self.scene)
        back = values.key_curve(node, 24.0)
        self.assertEqual([key.interpolation for key in back.keys], ["linear", "linear"])
        for at, value in ((1.0, -2.0), (7.0, 1.0), (13.0, 4.0)):
            values.go(at)
            self.assertAlmostEqual(values.number(lamp, "scaleX"), value)
            self.assertAlmostEqual(back.evaluate(at), value)
        level = self.scene.make("animCurveTU", "level", None, 'setAttr ".tan" 2', 'setAttr ".wgt" no')
        self.scene.run(level, "ktv[]", ["5", "0", "9", "2"], 2)
        for plug in ("pre", "pst"):
            self.scene.put(level, plug, 1)
        held = ptk.MaEval(self.scene).key_curve(level, 24.0)
        self.assertEqual([round(held.evaluate(at), 9) for at in (1.0, 6.0, 7.0, 13.0)], [0.0, 0.5, 1.0, 2.0])

    def test_values_no_curve_plays_are_keyed_as_sampled(self):
        values = np.sin(np.arange(20.0))
        self.assertTrue(self.parts.play(self.lamp, "in", self.frames, values))
        np.testing.assert_allclose(self.keyed(self.lamp, "intensity")[1], values, atol=1e-9)
        self.assertFalse(self.parts.play(self.lamp, "de", self.frames, [1.0] * 20))

    def test_a_statement_that_plays_is_keyed_whatever_it_sets(self):
        """One rule says a light at a frame, and what it says otherwise at another is keyed:
        a color by each part, a value worked out of two by the keys of both."""
        level, turn = self.eased(1.0, 5.0), self.eased(20.0, 60.0)
        self.scene.put(self.lamp, "in", 7.0)

        def says(frame):
            at, angle = level.evaluate(frame), turn.evaluate(frame)

            def say():
                self.scene.put(self.lamp, "cl", 1.0, at / 5.0, 0.5, kind="float3")
                self.scene.put(self.lamp, "in", at * angle)
                self.scene.put(self.lamp, "ca", 2.0 * angle)
                self.scene.put(self.lamp, "de", 2)

            return say

        made = self.parts.replay(self.frames, [says(frame) for frame in self.frames], [level, turn])
        self.assertEqual(made, 3)
        self.assertEqual(self.lamp.values["intensity"], 7.0, "a trial sets nothing")
        self.assertEqual(self.keyed(self.lamp, "colorG")[0], 2)
        count, played = self.keyed(self.lamp, "coneAngle")
        self.assertEqual(count, 2)
        np.testing.assert_allclose(played, turn.values_at(self.frames) * 2.0, atol=0.02)
        count, played = self.keyed(self.lamp, "intensity")
        self.assertLess(count, 10)
        np.testing.assert_allclose(played, level.values_at(self.frames) * turn.values_at(self.frames), atol=0.05)
        self.assertNotIn("decayRate", self.lamp.sources)

    def test_an_angle_and_a_length_are_keyed_as_such(self):
        self.parts.play(self.lamp, "ca", self.frames, np.linspace(10, 50, 20))
        curve = ptk.MaEval(self.scene).source(self.lamp, "coneAngle")[0]
        self.assertEqual(curve.type, "animCurveTA")
        self.assertTrue(math.isclose(self.keyed(self.lamp, "coneAngle")[1][-1], 50.0, rel_tol=1e-6))


class TestUvs(unittest.TestCase):
    """A UV set, stated and read back."""

    def test_a_face_a_set_leaves_out_is_left_out_again(self):
        """Bugs, fixed 2026-12-30: another app has a place for every corner, 0, 0 at each of a face the map
        leaves out, and the file came home with that face mapped to a point; then any face at 0, 0 came home
        left out, one a person laid there too: who states a set says which it is."""
        scene = ptk.MaText.new()
        shape, parts = scene.make("mesh", "mShape", scene.make("transform", "m")), ptk.MaParts(scene)
        ends, soft, sides = parts.edges(np.array([0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6]), np.array([4, 4, 4]))
        points = np.array([(x, 0, z) for z in range(4) for x in range(2)], "f8")
        places = np.array([(0, 0), (1, 0), (1, 1), (0, 1)] + [(0, 0)] * 4 + [(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)], "f4")
        blank = np.zeros((12, 2), "f4")
        sets = [np.unique(held, axis=0, return_inverse=True) for held in (places, blank)]
        sets.append(parts.without(*sets[0], np.repeat([False, True, False], 4)))
        parts.mesh(shape, points, ends, soft, sides, [4, 4, 4], sets)
        parts.sets(shape, ["map1", "corner", "part"], [])
        mesh = ptk.MaMesh.of(ptk.MaEval(scene), shape)
        whole, corner, part = ([ids and [held[at] for at in ids] for ids in loops] for _name, held, loops in mesh.uv_sets)
        np.testing.assert_allclose(whole, places.reshape(3, 4, 2))
        self.assertEqual(corner, [[(0.0, 0.0)] * 4] * 3)
        self.assertIsNone(part[1])
        np.testing.assert_allclose([part[0], part[2]], places.reshape(3, 4, 2)[[0, 2]])


class TestBindPoses(unittest.TestCase):
    """A bind pose Maya's *Go to Bind Pose* can put back: of plain matrices it makes nothing."""

    def rig(self, size=(2, 1, 1), aside=True):
        """``(the scene, a group about a pivot, three joints under it)``, each with an orient, the last under one of *size*,
        which it sets *aside* or not."""
        scene = ptk.MaText.new()
        group = scene.make("transform", "rig", None, 'setAttr ".t" -type "double3" 1 2 3', 'setAttr ".r" -type "double3" 10 20 30', 'setAttr ".rp" -type "double3" 1 0 2', 'setAttr ".ro" 3')
        joints, over = [], group
        for name, said in (("hip", ('".jo" -type "double3" 40 0 0',)), ("knee", ('".jo" -type "double3" 0 50 10', '".ra" -type "double3" 12 -7 3', f'".s" -type "double3" {size[0]} {size[1]} {size[2]}', '".ro" 2')), ("foot", ('".jo" -type "double3" 0 20 10', f'".ssc" {"yes" if aside else "no"}'))):
            over = scene.make("joint", name, over, 'setAttr ".t" -type "double3" 3 0 0', *(f"setAttr {word}" for word in said))
            if joints:
                scene.wire(joints[-1], "s", over, "is")
            joints.append(over)
        return scene, group, joints

    def test_each_member_is_stated_by_its_parts(self):
        """Bug, fixed 2026-12-30: *Pose not achieved*, on every rig that came home."""
        for bent in (False, True):  # posed since: its own channels are not where it rests
            with self.subTest(bent=bent):
                scene, group, joints = self.rig()
                values = ptk.MaEval(scene)
                stood = {node.id: np.reshape(values.world(node), (4, 4)) for node in (group, *joints)}
                if bent:
                    for joint in joints:
                        scene.put(joint, "r", 15.0, -40.0, 75.0, kind="double3")
                parts = ptk.MaParts(scene)
                pose = parts.pose({joint.id: stood[joint.id] for joint in joints}, lambda node: stood[node.id])
                parts.restorable(ptk.MaEval(scene))
                values, over = ptk.MaEval(scene), np.eye(4)
                for index, node in enumerate((group, *joints)):
                    kind, words = pose.values[f"xformMatrix[{index}]"]
                    self.assertEqual(kind, "xform")
                    np.testing.assert_allclose(np.reshape(values._xform(words), (4, 4)), stood[node.id] @ np.linalg.inv(over), atol=1e-9)
                    np.testing.assert_allclose([float(v) for v in words[3:6]], np.radians((10.0, 20.0, 30.0)) if node is group else (0.0, 0.0, 0.0), atol=1e-9)
                    over = stood[node.id]
                np.testing.assert_allclose([float(v) for v in words[-4:-1]], (0.5, 1.0, 1.0), atol=1e-9)  # the size over the last, as Maya states it

    def test_a_joint_is_put_back_by_the_signs_of_its_own_size(self):
        """Bug, fixed 2026-12-30: one sized -1, -1, 1 was put back at 1, 1, 1 and half a turn: the same place, and torn as soon as
        its keys turned it again. Where they stand is not where it rests, so its rest is taken apart."""
        for size in ((-1, -1, 1), (-1, 1, 1), (1.2, -1, -0.8), (1, -1.3, 1), (-2, -2, -2)):
            with self.subTest(size=size):
                scene, group, joints = self.rig(size)
                values = ptk.MaEval(scene)
                stood = {node.id: np.reshape(values.world(node), (4, 4)) for node in (group, *joints)}
                for joint in joints:
                    scene.put(joint, "r", 15.0, -40.0, 75.0, kind="double3")
                parts = ptk.MaParts(scene)
                pose = parts.pose({joint.id: stood[joint.id] for joint in joints}, lambda node: stood[node.id])
                parts.restorable(ptk.MaEval(scene))
                _kind, words = pose.values["xformMatrix[2]"]
                np.testing.assert_allclose([float(v) for v in words[:6]], (*size, 0.0, 0.0, 0.0), atol=1e-9)
                np.testing.assert_allclose(np.reshape(values._xform(words), (4, 4)), stood[joints[1].id] @ np.linalg.inv(stood[joints[0].id]), atol=1e-9)

    def test_a_joint_that_takes_the_size_over_it_says_so(self):
        """Bug, fixed 2026-12-30: *Pose not achieved*, of a chain whose joints do not set aside the size of the joint over them."""
        for aside in (True, False):
            scene, group, joints = self.rig(aside=aside)
            values = ptk.MaEval(scene)
            stood = {node.id: np.reshape(values.world(node), (4, 4)) for node in (group, *joints)}
            parts = ptk.MaParts(scene)
            pose = parts.pose({joint.id: stood[joint.id] for joint in joints}, lambda node: stood[node.id])
            parts.restorable(ptk.MaEval(scene))
            said = [pose.values[f"xformMatrix[{index}]"][1] for index in range(4)]
            self.assertEqual([words[-1] in ptk.MaText.TRUE for words in said], [True, True, True, aside])
            np.testing.assert_allclose([float(v) for v in said[3][-4:-1]], (0.5, 1.0, 1.0) if aside else (1.0, 1.0, 1.0), atol=1e-9)


class TestSkins(unittest.TestCase):
    def test_a_skin_may_mix_its_two_methods_point_by_point(self):
        """Bug, fixed 2026-12-30: a curve Maya binds by *Weight Blended* went home bound by one method."""
        for blends, held in (((), (0, {})), ((0.25, 1.0, 0.0), (2, {0: 0.25, 1: 1.0, 2: 0.0}))):
            scene = ptk.MaText.new()
            parts, wire, bone = ptk.MaParts(scene), scene.make("transform", "wire"), scene.make("joint", "bone")
            shape = scene.make("nurbsCurve", "wireShapeOrig", wire)
            scene.say(shape, 'setAttr ".cc" -type "nurbsCurve" 1 2 0 no 3 3 0 1 2 3 0 0 0 0 1 0 0 2 0')
            pose = parts.pose({bone.id: np.eye(4)}, lambda node: np.eye(4), {})
            skin, _plug = parts.skin(shape, (shape, "ws"), "skin", [(bone, np.eye(4))], [["0", "1"]] * 3, pose, blends=blends)
            read = ptk.MaTextScene(scene).skin(skin)
            self.assertEqual((read["method"], read["mixed"]), held)


class TestPastTheEnds(unittest.TestCase):
    """How a curve that goes on along a line leaves its first key and its last, as Maya 2025 plays
    it for each kind of tangent there (measured: ``getAttr -time`` and the scene as it plays), the
    same from the file's own reader and from the curve another app is given. Added: 2026-12-24"""

    KINDS = {"fixed": 1, "linear": 2, "flat": 3, "step": 5, "spline": 9, "clamped": 10, "plateau": 16, "stepnext": 17, "auto": 18}
    #: What a clamped or a plateau tangent past an end is level beside, on the key's other side.
    LEVEL = {"flat", "step", "stepnext", "auto", "plateau"}
    KEYS = ((0.0, 0.0), (24.0, 2.0), (48.0, 3.0))  # 2 a second into the first span, 1 through the last

    def curve(self, first=("spline", "spline"), last=("spline", "spline"), keys=KEYS, stated=(), weighted=False):
        """``(the scene, the animCurve)`` of *keys* that go on along a line past both ends, the
        tangents into and out of the first and the last of those kinds, *stated* as the file says them."""
        scene = ptk.MaText.new()
        node = scene.make("animCurveTU", "goes", None, 'setAttr ".tan" 9', f'setAttr ".wgt" {"yes" if weighted else "no"}')
        scene.run(node, "ktv[]", [repr(v) for key in keys for v in key], 2)
        kinds = [first, *[("spline", "spline")] * (len(keys) - 2), last][: len(keys)]
        for side, plug in enumerate(("kit", "kot")):
            scene.run(node, f"{plug}[]", [str(self.KINDS[kind[side]]) for kind in kinds])
        for plug in ("pre", "pst"):
            scene.put(node, plug, 1)
        scene.say(node, *stated)
        return scene, node

    def slopes(self, scene, node):
        """``(before the first key, after the last)`` a second, which both readings give alike."""
        values = ptk.MaEval(scene)
        held, given = values.curve(node), values.key_curve(node, 24.0)
        first, last = held.xs[0], held.xs[-1]
        out = []
        for end, way in ((first, -1.0), (last, 1.0)):
            for far in (0.25, 3.0):
                told = [(play(end + way * far) - play(end)) / (way * far) for play in (held.at, lambda x: given.evaluate(24.0 * x))]
                self.assertAlmostEqual(*told, 6)
            out.append(round(told[0], 6))
        for x in np.linspace(first, last, 29)[:-1] + 1e-3:
            self.assertAlmostEqual(held.at(min(x, last)), given.evaluate(24.0 * min(x, last)), 6)
        return tuple(out)

    def test_each_kind_of_tangent(self):
        for weighted in (False, True):
            for into in set(self.KINDS) - {"step", "stepnext", "fixed"}:
                for out in set(self.KINDS) - {"fixed"}:
                    with self.subTest(into=into, out=out, weighted=weighted):

                        def goes(past, inner):
                            return past == "spline" or past in ("clamped", "plateau") and inner not in self.LEVEL

                        before = self.slopes(*self.curve(first=(into, out), weighted=weighted))
                        after = self.slopes(*self.curve(last=(into, out), weighted=weighted))
                        self.assertEqual((before[0], after[1]), (2.0 if goes(into, out) else 0.0, 1.0 if goes(out, into) else 0.0))

    def test_a_tangent_the_file_states(self):
        """A step at the first key stops nothing before it, nor one at the last what a file
        states past it; one key alone holds."""
        into = 'setAttr ".kix[0]" 0.6', 'setAttr ".kiy[0]" -0.9'
        out = 'setAttr ".kox[2]" 0.6', 'setAttr ".koy[2]" -0.9'
        for kind in self.KINDS:
            with self.subTest(kind):
                self.assertEqual(self.slopes(*self.curve(first=("fixed", kind), stated=into))[0], -1.5)
                self.assertEqual(self.slopes(*self.curve(last=("spline", kind), stated=out))[1], -1.5)
        alone = self.curve(keys=self.KEYS[:1], first=("fixed", "fixed"), stated=[*into, 'setAttr ".kox[0]" 0.6', 'setAttr ".koy[0]" -0.9'])
        self.assertEqual(self.slopes(*alone), (0.0, 0.0))

    def test_a_straight_tangent_that_states_another_way(self):
        """A span is straight where both its ends say so; beside another kind, a straight one
        leaves its key as the file states it (as Maya opens the file, before it writes its own)."""
        said = 'setAttr ".kix[1]" 0.5', 'setAttr ".kiy[1]" 0.7', 'setAttr ".kit[1]" 2'
        for more, kind, plays in (((), "spline", 1.3379), (('setAttr ".kot[0]" 2',), "linear", 1.25)):
            scene, node = self.curve(stated=(*said, *more))
            values = ptk.MaEval(scene)
            self.assertAlmostEqual(values.curve(node).at(15.0 / 24.0), plays, 4, kind)
            self.assertAlmostEqual(values.key_curve(node, 24.0).evaluate(15.0), plays, 4, kind)

    def test_a_step_to_the_next_value_comes_home(self):
        """What an app without one was given comes home the step it was, after a line too."""
        scene, node = self.curve(first=("spline", "stepnext"))
        given = ptk.MaEval(scene).key_curve(node, 24.0)._with_jumps()
        self.assertEqual([key.generated for key in given.keys], [False, True, True, False, False])
        back = scene.make("animCurveTU", "back")
        self.assertTrue(ptk.MaParts(scene).key(back, given))
        held = ptk.MaEval(scene).curve(back)
        self.assertEqual((held.xs, held.kinds_out[0]), ([0.0, 1.0, 2.0], held.STEP_NEXT))
        self.assertEqual(self.slopes(scene, back), (2.0, 1.0))

    def test_a_line_before_a_step_goes_there_and_back(self):
        """An app that reads the end key's own kind holds before a stepped one, so its first key
        draws the line and one a tool adds a hair after it steps, which is no key of the file's again."""
        scene, node = self.curve(first=("spline", "step"))
        given = ptk.MaEval(scene).key_curve(node, 24.0)
        self.assertEqual([(key.time, round(key.value, 9), key.interpolation, key.generated) for key in given.keys[:2]], [(0.0, 0.0, "bezier", False), (0.02, 0.0, "step", True)])
        back = scene.make("animCurveTU", "back")
        self.assertTrue(ptk.MaParts(scene).key(back, given))
        self.assertEqual(self.slopes(scene, back), self.slopes(scene, node))
        self.assertEqual(ptk.MaEval(scene).curve(back).xs, [0.0, 1.0, 2.0])
        level = self.curve(first=("auto", "step"))
        self.assertEqual(len(ptk.MaEval(level[0]).key_curve(level[1], 24.0).keys), 3)


if __name__ == "__main__":
    unittest.main()

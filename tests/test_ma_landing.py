# !/usr/bin/python
# coding=utf-8
"""What a sender states beside a ``.ma``'s places, landed in it (``MaLanding``). What a host
makes of such a file is held by the host's own tests and ``m3trik/tests/rig_transfer``."""

import unittest

from pythontk import KeyCurve, MaEval, MaLanding, MaNodes, MaParts, MaText
from pythontk.math_utils.key_curve import CurveKey


class TestShown(unittest.TestCase):
    def test_a_node_is_hidden_by_the_path_the_file_holds_it_by(self):
        """Bug/Fixed 2026-12-20: what shows named a node only by the sender's name for it, and
        two bones of two armatures share one (``spine``): a bone the sender hid by the path
        the file holds it by met no node, and returned shown."""
        scene = MaText.new()
        spines = [scene.make("joint", "spine", scene.make("transform", rig)) for rig in ("rig_a", "rig_b")]
        landing = MaLanding(scene, {"spine": spines})
        landing.land(shown={"rig_a|spine": 0})
        self.assertEqual([spine.values.get("visibility") for spine in spines], [False, None])
        self.assertEqual(landing.notices, [])

    def test_a_skeleton_as_deep_as_any_is_hidden_with_what_it_draws(self):
        """Bug, fixed 2026-12-31: whether anything under a node shows was asked down it bone by bone, and a
        chain of 350 ended the step: nothing of the scene was hidden."""
        scene = MaText.new()
        rig, cube, drawn = (scene.make("transform", name) for name in ("rig", "cube", "drawn"))
        ends = []
        for above in (rig, drawn):
            for at in range(1200):
                above = scene.make("joint", f"{above.name[0]}{at}", above)
            ends.append(above)
        prop = scene.make("transform", "prop", ends[1])
        scene.make("mesh", "propShape", prop)
        branch = scene.make("joint", "branch", drawn)
        landing = MaLanding(scene, {node.name: [node] for node in (rig, cube, drawn)})
        landing.land(shown={"rig": 0, "cube": 0, "drawn": 0})
        hidden = [node.name for node in scene.nodes.values() if node.values.get("visibility") is False]
        self.assertEqual(hidden, ["rig", "cube", branch.name])  # what shows under one that is hidden stays
        self.assertEqual(landing.notices, [])


class TestKeys(unittest.TestCase):
    def test_an_eased_key_leaves_the_axes_that_hold_where_they_stood(self):
        """Bug/Fixed 2026-12-21: a key eased a way Maya has no tangent for (its span through
        samples) was refused after its channel had been wired to a curve with no key, which
        plays zero: every axis that held fell there."""
        frames, bounce = [1.0, 5.0, 9.0], [(1.0, 0.0), (5.0, 7.0), (9.0, 4.0)]

        def eased(*points):
            curve = KeyCurve.fit([t for t, _v in points], [v for _t, v in points], [points[0][0], points[-1][0]], max_error=1e3)
            curve.keys[0].samples = list(points[1:-1])
            return curve.to_dict()

        scene = MaText.new()
        node = scene.make("transform", "ball", None, 'setAttr ".t" -type "double3" 0 2 3')
        played = scene.make("animCurveTL", "ball_translateX")
        scene.run(played, "ktv[]", [str(v) for point in bounce for v in point], 2)
        scene.wire(played, "o", node, "translateX")
        keys = {"translateX": eased(*bounce), "translateZ": eased(*((t, 2.0) for t in frames))}  # the sender stands up on Z
        MaLanding(scene, {"ball": [node]}).land(keys={"ball": keys})
        values = MaEval(scene)
        for frame, x in bounce:
            values.go(frame)
            for a, b in zip(values.world(node)[12:15], (x, 2.0, 3.0)):
                self.assertAlmostEqual(a, b, places=2)
        # An axis keyed at one value keeps its keys, one with none has none.
        self.assertIn("translateY", node.sources)
        self.assertNotIn("translateZ", node.sources)

    def test_a_key_under_a_constraint_lands_on_the_node_s_side_of_the_mix(self):
        """Bug/Fixed 2026-12-22: a node with keys of its own under a constraint is set by a
        ``pairBlend``, which was taken for a driver: its keys stayed a sample a frame."""
        scene = MaText.new()
        node, lead = scene.make("transform", "ball"), scene.make("transform", "lead")
        held = scene.make("pointConstraint", "ball_pointConstraint1", node)
        mix, played = scene.make("pairBlend", "pairBlend1"), scene.make("animCurveTL", "ball_translateX")
        curve = KeyCurve.fit([1.0, 5.0, 9.0], [0.0, 7.0, 4.0], [1.0, 9.0], max_error=1e3)
        frames = [float(frame) for frame in range(1, 10)]
        scene.run(played, "ktv[]", [str(v) for pair in zip(frames, curve.values_at(frames)) for v in pair], 2)
        for source, out, into, plug in (
            (lead, "t", held, "tg[0].tt"), (played, "o", mix, "itx1"), (held, "ctx", mix, "itx2"), (mix, "otx", node, "tx"),
        ):  # fmt: skip
            scene.wire(source, out, into, plug)
        MaLanding(scene, {"ball": [node]}).land(keys={"ball": {"translateX": curve.to_dict()}})
        self.assertEqual(scene.nodes[node.sources["translateX"][0]], mix)
        self.assertEqual(len(MaEval(scene).key_curve(scene.nodes[mix.sources["inTranslateX1"][0]], 24.0).keys), len(curve.keys))

    def test_a_driven_key_beside_a_keyed_angle_stays_as_it_is(self):
        """Bug/Fixed 2026-12-27: a driven key is a key curve too, over another number than time: it
        was taken for samples of the angle it drives, and keyed anew at the frames of the angle
        beside it."""
        scene = MaText.new()
        node, lead = scene.make("transform", "ball"), scene.make("transform", "lead")
        driven = scene.make("animCurveUA", "ball_rotateZ")
        points = ["-3", "-40", "0", "10", "4", "80"]
        scene.run(driven, "ktv[]", points, 2)
        scene.wire(lead, "tx", driven, "i")
        scene.wire(driven, "o", node, "rz")
        said = KeyCurve([CurveKey(1.0, 0.0), CurveKey(9.0, 30.0), CurveKey(24.0, -10.0)])
        played = scene.make("animCurveTA", "ball_rotateX")
        scene.run(played, "ktv[]", [str(v) for frame, value in enumerate(said.values_at(range(1, 25)), 1) for v in (frame, value)], 2)
        scene.wire(played, "o", node, "rx")
        MaLanding(scene, {"ball": [node]}).land(keys={"ball": {"rotateX": said.to_dict()}})
        self.assertEqual(scene.nodes[node.sources["rotateZ"][0]], driven)
        values = MaEval(scene)
        self.assertEqual([v for _at, pair in sorted(values.run(driven, "keyTimeValue", 2).items()) for v in pair], [float(v) for v in points])
        self.assertEqual(values.key_curve(played, 24.0).times(), said.times())

    def test_a_channel_that_holds_a_while_takes_its_own_curve(self):
        """Bug/Fixed 2026-12-24: a sampled channel is keyed from where it moves to where it stops,
        and was held against the sender's curves there alone. Where it moves as another axis does
        (a leap forward and up, a crouch before it), it took that one's keys, crouch and all: a
        bone, whose axes are not its joint's, stood 35 cm off at the first frame."""

        def eased(*points):
            return KeyCurve([CurveKey(t, v, (-2.0, 0.0), (2.0, 0.0)) for t, v in points])

        for up, along in (((0.0, -3.0, 10.0), (0.0, 0.0, 15.0)), ((0.0, 10.0, 7.0), (0.0, 15.0, 15.0))):  # held first, held last
            with self.subTest(along=along):
                scene = MaText.new()
                node = scene.make("joint", "hips")
                said = {axis: eased(*zip((1.0, 12.0, 24.0), values)) for axis, values in (("X", up), ("Y", along))}
                for axis, played in (("X", said["Y"]), ("Y", said["X"])):  # the joint's axes, exchanged
                    curve = scene.make("animCurveTL", f"hips_translate{axis}")
                    values = played.values_at(range(1, 25))
                    kept = MaParts.steps(values) + 1
                    scene.run(curve, "ktv[]", [str(v) for frame in kept for v in (frame, values[frame - 1])], 2)
                    scene.wire(curve, "o", node, f"translate{axis}")
                MaLanding(scene, {"hips": [node]}).land(keys={"hips": {f"translate{axis}": curve.to_dict() for axis, curve in said.items()}})
                values = MaEval(scene)
                for frame, x, y in zip((1, 12, 24), along, up):
                    values.go(frame)
                    for got, want in zip(values.world(node)[12:14], (x, y)):
                        self.assertAlmostEqual(got, want, places=4, msg=frame)
                for axis in "XY":
                    self.assertEqual(len(values.key_curve(scene.nodes[node.sources[f"translate{axis}"][0]], 24.0).keys), 3)

    def test_an_attribute_keyed_once_keeps_its_value(self):
        """Bug/Fixed 2026-12-22: one key gave an attribute a curve with no key, which plays
        zero: an opacity keyed once hid its object, and nothing said so."""
        scene = MaText.new()
        node = scene.make("transform", "ball")
        scene.give(node, "glow", 0.75)
        MaLanding(scene, {"ball": [node]}).land(keys={"ball": {"glow": KeyCurve([CurveKey(5.0, 0.75)]).to_dict()}})
        self.assertEqual(MaEval(scene).number(node, "glow"), 0.75)
        curve = MaEval(scene).key_curve(scene.nodes[node.sources["glow"][0]], 24.0)
        self.assertEqual([(key.time, key.value) for key in curve.keys], [(5.0, 0.75)])

    def test_a_part_of_a_row_of_numbers_is_keyed(self):
        """Bug/Fixed 2026-12-22: keys on one of two numbers, or of four (a color with an alpha),
        stopped the whole file from being written, then stayed behind: Maya keys no part of an
        array. The row is one whose parts it keys, in the file as read again too."""
        scene = MaText.new()
        node = scene.make("transform", "ball")
        scene.give(node, "tint", [0.25, 0.0, 0.5, 1.0])
        scene.give(node, "seats", [3, 4])
        scene.give(node, "still", [1.0, 2.0])
        curve = KeyCurve.fit([1.0, 5.0], [0.0, 1.0], [1.0, 5.0]).to_dict()
        landing = MaLanding(scene, {"ball": [node]})
        landing.land(keys={"ball": {"tint[1]": curve, "seats[0]": curve}})
        self.assertEqual([note for note in landing.notices if "stay behind" in note], [])
        self.assertEqual(sorted(node.sources), ["seats0", "tint1"])
        for held in (scene, MaText.parse("".join(scene.stated()).encode())):
            (ball,) = held.find("ball")
            notes = MaNodes(MaEval(held), [ball]).noted(ball, ball.added)
            self.assertEqual({name: notes[name] for name in ("still", "seats")}, {"still": [1.0, 2.0], "seats": [0, 4]})
            self.assertEqual((notes["tint"][0], notes["tint"][2:]), (0.25, [0.5, 1.0]))
            self.assertEqual(set(notes), {"still", "seats", "tint"})

    def test_a_row_whose_part_has_the_name_of_another_attribute_stays(self):
        scene = MaText.new()
        node = scene.make("transform", "ball")
        scene.give(node, "tint", [0.25, 0.0])
        scene.give(node, "tint1", 7.0)
        curve = KeyCurve.fit([1.0, 5.0], [0.0, 1.0], [1.0, 5.0]).to_dict()
        landing = MaLanding(scene, {"ball": [node]})
        landing.land(keys={"ball": {f"tint[{at}]": curve for at in range(2)}})
        (said,) = [note for note in landing.notices if "tint" in note]
        self.assertIn("ball", said)
        self.assertEqual(MaText.array_of(node, "tint"), [0.25, 0.0])

    def test_an_attribute_of_the_node_s_type_is_keyed_as_one_it_was_given(self):
        """Bug/Fixed 2026-12-22: keys of an attribute a node has of its own type (a HumanIK
        effector's reach, where its pivot stands) were left out, so a character whose reach is
        keyed was held to one that stands still, and came home as its parts."""
        scene = MaText.new()
        node = scene.make("hikIKEffector", "wrist")
        reach, pivot = (KeyCurve.fit([1.0, 5.0, 9.0], values, [1.0, 9.0], max_error=1e3) for values in ([0.0, 1.0, 0.25], [0.0, 3.0, 5.0]))
        MaLanding(scene, {"wrist": [node]}).land(keys={"wrist": {"reachTranslation": reach.to_dict(), "pivotOffset[1]": pivot.to_dict()}})
        self.assertEqual({plug: scene.nodes[source[0]].type for plug, source in node.sources.items()}, {"reachTranslation": "animCurveTU", "pivotOffsetY": "animCurveTL"})
        values, frames = MaEval(scene), [float(frame) for frame in range(1, 10)]
        for frame, reached, high in zip(frames, reach.values_at(frames), pivot.values_at(frames)):
            values.go(frame)
            self.assertAlmostEqual(values.number(node, "reachTranslation"), reached, places=5)
            self.assertAlmostEqual(values.number(node, "pivotOffsetY"), high, places=5)


if __name__ == "__main__":
    unittest.main()

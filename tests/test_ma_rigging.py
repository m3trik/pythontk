# !/usr/bin/python
# coding=utf-8
"""A rig built in the text of a ``.ma`` (``MaRigBuilder``): each kind of record leaves what
it drives where that stood, moves it as its source moves, and is taken back whole. That
Maya moves the same file the same way is held by ``m3trik/tests/rig_transfer``."""

import math
import os
import tempfile
import unittest

import pythontk as ptk
from pythontk import MaEval, MaMatrix, MaRigBuilder, MaText


class _Case(unittest.TestCase):
    #: What the graphs here were read in.
    SOURCE = {"host": "blender", "up_axis": "y", "angular_unit": "rad", "linear_unit": "m", "fps": 24}

    def setUp(self):
        self.scene = MaText.new()

    def node(self, name, parent=None, kind="transform", t=(0, 0, 0), r=(0, 0, 0)):
        made = self.scene.make(kind, name, parent)
        self.scene.put(made, "t", *t, kind="double3")
        self.scene.put(made, "r", *r, kind="double3")
        return made

    def key(self, node, channel, *pairs):
        """Keys of *channel* (``"tx"``), as ``(frame, value)``."""
        curve = self.scene.make("animCurveTA" if channel[0] == "r" else "animCurveTL", f"{node.name}_{channel}")
        self.scene.run(curve, "ktv[]", [repr(v) for pair in pairs for v in pair], 2)
        self.scene.wire(curve, "o", node, channel)
        return curve

    def record(self, kind, target, sources, name="rec", **params):
        shape, op = kind.split("/")
        return {"id": name, "shape": shape, "op": op, "target": target, "sources": sources, "params": params}

    def build(self, *records, **source):
        names = [node.name for node in self.scene.nodes.values()]
        graph = {"version": 1, "source": {**self.SOURCE, **source}, "nodes": [{"id": self.path(n)} for n in names], "records": list(records)}
        self.builder = MaRigBuilder(self.scene)
        self.nodes = [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")]
        return self.builder.build(graph, self.nodes)

    def built(self, *records, **source):
        said = self.build(*records, **source)
        self.assertEqual(said["built"], [record["id"] for record in records], said["report"])
        return said

    def path(self, name):
        node = self.scene.find(name)[0]
        return "/" + "/".join(self.scene.nodes[uid].name for uid in self.scene.chains(node.id)[0])

    def again(self):
        """The scene as its file says it."""
        with tempfile.TemporaryDirectory() as folder:
            return MaText.load(self.scene.write(os.path.join(folder, "again.ma")))

    def world(self, name, frame=1.0, **turned):
        """Where *name* stands at *frame* in the file, with channels set as *turned* says:
        ``{"goal.tx": 3}`` by ``goal__tx=3``."""
        back = self.again()
        for plug, value in turned.items():
            node, channel = plug.split("__")
            back.put(back.find(node)[0], channel, value)
        values = MaEval(back)
        values.saved_frame = math.nan
        values.go(frame)
        return values.world(back.find(name)[0])

    def at(self, name, frame=1.0, **turned):
        return self.world(name, frame, **turned)[12:15]

    def near(self, got, want, places=3):
        self.assertEqual(len(got), len(want))
        for one, two in zip(got, want):
            self.assertAlmostEqual(one, two, places, f"{[round(v, 4) for v in got]} != {list(want)}")


class TestSpaces(_Case):
    def setUp(self):
        super().setUp()
        self.hand = self.node("hand", t=(5, 0, 0), r=(0, 0, 90))
        self.rod = self.node("rod", self.node("above", t=(0, 1, 0), r=(0, 30, 0)), t=(1, 2, 3), r=(10, 20, 30))
        self.stood = MaEval(self.scene).world(self.rod)

    def blend(self, *channels, **params):
        target = {"id": self.path("rod"), **({"channels": list(channels)} if channels else {})}
        self.built(self.record("transform/blend", target, [{"role": "space", "id": self.path("hand")}], **params))
        return next(node.type for node in self.scene.nodes.values() if self.scene.is_a(node, "constraint"))

    def test_each_holds_what_it_drives_where_that_stood(self):
        for channels, kind in (
            ((), "parentConstraint"),
            (("translate",), "pointConstraint"),
            (("rotate",), "orientConstraint"),
            (("scale",), "scaleConstraint"),
        ):
            with self.subTest(kind):
                self.setUp()
                self.assertEqual(self.blend(*channels), kind)
                self.assertLess(MaRigBuilder.apart(self.stood, self.world("rod")), 0.01)

    def test_a_node_is_found_by_what_its_sender_calls_it(self):
        # Two the file names alike, under two parents: the sender has a name for each.
        left, right = self.node("left"), self.node("right")
        one, two = self.node("twin", left, t=(1, 0, 0)), self.node("twin", right, t=(2, 0, 0))
        self.assertEqual((one.name, two.name), ("twin", "twin"))
        target = {"id": "/right/twin_001", "channels": ["translate"]}
        graph = {
            "version": 1,
            "source": dict(self.SOURCE),
            "nodes": [{"id": "/hand"}, {"id": "/right/twin_001"}],
            "records": [self.record("transform/blend", target, [{"role": "space", "id": "/hand"}])],
        }
        builder = MaRigBuilder(self.scene, known={two.id: "twin_001"})
        said = builder.build(graph, [self.hand, left, right, one, two])
        self.assertEqual(said["built"], ["rec"], said["report"])
        held = [node for node in self.scene.nodes.values() if self.scene.is_a(node, "constraint")]
        self.assertEqual([self.scene.nodes[node.parents[0]] for node in held], [two])

    def test_a_space_carries_it_round(self):
        self.blend()
        # A quarter turn of the hand on its own z turns where the rod stands about the hand.
        x, y, z = (a - b for a, b in zip(self.stood[12:15], (5, 0, 0)))
        self.near(self.at("rod", hand__rz=180), (5 - y, x, z))

    def test_a_place_alone_turns_round_its_source_only_where_the_source_said_so(self):
        self.assertEqual(self.blend("translate", compose="matrix"), "parentConstraint")
        x, y, z = (a - b for a, b in zip(self.stood[12:15], (5, 0, 0)))
        turned = self.world("rod", hand__rz=180)
        self.near(turned[12:15], (5 - y, x, z))
        self.near(turned[:3], self.stood[:3])  # its own turn is its own

    def test_with_no_offset_it_goes_to_its_source(self):
        target = {"id": self.path("rod"), "channels": ["translate"]}
        said = self.build(
            self.record("transform/blend", target, [{"role": "space", "id": self.path("hand")}], maintain_offset=False)
        )
        self.assertEqual(said["built"], [])  # it would leave where its source has it
        self.assertIn("from where it stood", said["report"][-1]["detail"]["error"])

    def test_two_spaces_by_their_weights(self):
        self.node("foot", t=(0, 0, 4))
        sources = [{"role": "space", "id": self.path(name), "weight": w} for name, w in (("hand", 1.0), ("foot", 3.0))]
        self.built(self.record("transform/blend", {"id": self.path("rod"), "channels": ["translate"]}, sources))
        self.near(self.at("rod"), self.stood[12:15])
        moved = self.at("rod", hand__tx=9)  # four of it, a quarter of the pull
        self.near(moved, [a + b for a, b in zip(self.stood[12:15], (1, 0, 0))])


class TestAim(_Case):
    def setUp(self):
        super().setUp()
        self.node("goal", t=(0, 0, 10))
        self.node("eye", t=(0, 0, 0), r=(0, -90, 0))  # its x looks down z at the goal

    def aim(self, **params):
        sources = [{"role": "target", "id": "/goal"}, *params.pop("more", ())]
        self.built(self.record("transform/aim", {"id": "/eye"}, sources, aim_axis=[1, 0, 0], up_axis=[0, 1, 0], **params))

    def test_it_looks_at_its_target(self):
        self.aim(up_ref={"kind": "axis", "vector": [0, 1, 0]})
        seen = self.world("eye", goal__tx=10)
        self.near(seen[:3], (math.sqrt(0.5), 0, math.sqrt(0.5)))
        self.near(seen[4:7], (0, 1, 0))

    def test_a_world_direction_is_turned_into_this_world(self):
        self.aim(up_ref={"kind": "axis", "vector": [0, 0, 1]})
        self.setUp()
        sources = [{"role": "target", "id": "/goal"}]
        self.built(
            self.record("transform/aim", {"id": "/eye"}, sources, aim_axis=[1, 0, 0], up_axis=[0, 1, 0], up_ref={"kind": "axis", "vector": [0, 0, 1]}),
            up_axis="z",
        )
        made = next(node for node in self.scene.nodes.values() if node.type == "aimConstraint")
        self.near([made.values[f"worldUpVector{axis}"] for axis in "XYZ"], (0, 1, 0))

    def test_an_object_above_says_which_way_is_up(self):
        self.node("flag", t=(0, 5, 0))
        self.aim(more=[{"role": "up", "id": "/flag"}], up_ref={"kind": "object", "role": "up"})
        self.near(self.world("eye", flag__tx=5, flag__ty=0)[4:7], (1, 0, 0))

    def test_with_no_up_it_turns_the_short_way(self):
        """Blender's Damped Track: the least turn that points it, in its parent's space."""
        self.aim()
        seen = self.world("eye", goal__tx=10)
        self.near(seen[:3], (math.sqrt(0.5), 0, math.sqrt(0.5)))


class TestChains(_Case):
    def setUp(self):
        super().setUp()
        self.hip = self.node("hip", kind="joint", t=(0, 10, 0))
        self.knee = self.node("knee", self.hip, kind="joint", t=(0, -5, 1))
        self.foot = self.node("foot", self.knee, kind="joint", t=(0, -5, -1))
        self.chain = [self.path(name) for name in ("hip", "knee", "foot")]
        self.node("goal")
        self.node("pole", t=(0, 5, 8))

    def ik(self, chain, *roles, **params):
        sources = [{"role": role, "id": f"/{role}"} for role in roles]
        self.built(self.record("transform/ik", {"chain": chain}, sources, **params))

    def test_its_end_follows_the_goal_and_its_bend_the_pole(self):
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        self.near(self.at("foot"), (0, 0, 0))
        self.near(self.at("foot", goal__ty=3), (0, 3, 0), 2)
        bent = self.at("knee", goal__ty=3, pole__tx=8, pole__tz=0)
        self.assertGreater(bent[0], 1.0)
        self.assertAlmostEqual(bent[2], 0.0, 2)

    def test_with_no_pole_it_keeps_the_way_it_bends(self):
        self.ik(self.chain, "goal")
        self.near(self.at("knee"), (0, 5, 1))
        bent = self.at("knee", goal__ty=3)
        self.assertGreater(bent[2], 1.0)
        self.assertAlmostEqual(bent[0], 0.0, 2)

    def test_an_end_no_joint_stands_at_is_the_last_ones_tip(self):
        tip = [0.0, -5.0, -1.0]  # where the foot is, in the knee's axes
        self.ik(self.chain[:2], "goal", tip=tip)
        self.near(self.at("knee"), (0, 5, 1))
        knee = self.world("knee", goal__ty=3)
        self.near(MaMatrix.point(tip, knee), (0, 3, 0), 2)

    def test_one_solver_serves_them_all(self):
        self.node("goal2", t=(20, 0, 0))
        hip = self.node("hip2", kind="joint", t=(20, 10, 0))
        knee = self.node("knee2", hip, kind="joint", t=(0, -5, 1))
        self.node("foot2", knee, kind="joint", t=(0, -5, -1))
        records = [
            self.record("transform/ik", {"chain": chain}, [{"role": "goal", "id": goal}], name=goal)
            for chain, goal in ((self.chain, "/goal"), ([self.path(f"{n}2") for n in ("hip", "knee", "foot")], "/goal2"))
        ]
        self.built(*records)
        self.assertEqual(sum(node.type == "ikRPsolver" for node in self.scene.nodes.values()), 1)
        self.assertEqual(sum(node.type == "ikHandle" for node in self.scene.nodes.values()), 2)

    def test_joints_no_one_chain_holds_are_refused(self):
        self.node("lone", kind="joint")
        said = self.build(self.record("transform/ik", {"chain": [self.chain[0], "/lone"]}, [{"role": "goal", "id": "/goal"}]))
        self.assertEqual(said["built"], [])
        self.assertIn("by no chain of joints", said["report"][-1]["detail"]["error"])


class TestCurves(_Case):
    def setUp(self):
        super().setUp()
        self.way = self.node("way")
        self.shape = self.scene.make("nurbsCurve", "wayShape", self.way)
        # A straight run of three spans, ten long.
        self.points = [(0, 0, 0), (10 / 9, 0, 0), (30 / 9, 0, 0), (60 / 9, 0, 0), (80 / 9, 0, 0), (10, 0, 0)]
        rows = "\n".join("\t" * 2 + " ".join(f"{v:.17g}" for v in point) for point in self.points)
        self.scene.say(
            self.shape, f'setAttr ".cc" -type "nurbsCurve" \n\t\t3 3 0 no 3\n\t\t8 0 0 0 1 2 3 3 3\n\t\t{len(self.points)}\n{rows}\n\t\t'
        )

    def test_a_path_stands_at_its_share_of_the_length(self):
        self.node("car", t=(5, 0, 0))
        sources = [{"role": "curve", "id": "/way"}]
        self.built(self.record("transform/path", {"id": "/car"}, sources, u=0.5, follow=False))
        self.near(self.at("car"), (5, 0, 0))
        self.near(self.at("car", way__ty=4), (5, 4, 0))
        made = next(node for node in self.scene.nodes.values() if node.type == "motionPath")
        self.assertTrue(made.values["fractionMode"])

    def test_a_path_turns_what_follows_it(self):
        self.node("car", t=(5, 0, 0))
        self.built(self.record("transform/path", {"id": "/car"}, [{"role": "curve", "id": "/way"}], u=0.5, follow=True))
        self.near(self.world("car", way__rz=90)[:3], (0, 1, 0))

    def test_a_chain_lies_along_its_curve(self):
        joints, above = [], None
        for at in range(5):
            above = self.node(f"bone{at}", above, kind="joint", t=(2 if at else 0, 0, 0))
            joints.append(self.path(above.name))
        self.built(self.record("transform/spline_ik", {"chain": joints}, [{"role": "curve", "id": "/way"}]))
        self.near(self.at("bone4"), (8, 0, 0), 2)
        self.near(self.at("bone4", way__rz=90), (0, 8, 0), 2)

    def test_what_carries_no_curve_is_refused(self):
        self.node("car")
        self.node("bare")
        said = self.build(self.record("transform/path", {"id": "/car"}, [{"role": "curve", "id": "/bare"}]))
        self.assertIn("carries no NURBS curve", said["report"][-1]["detail"]["error"])


class TestDrivers(_Case):
    def setUp(self):
        super().setUp()
        self.ctl = self.node("ctl")
        self.arm = self.node("arm")

    def channel(self, op, target, source, **params):
        self.built(self.record(f"channel/{op}", target, [{"role": "driver", "plug": source}], **params))

    def test_a_share_of_a_channel(self):
        self.channel("linear", "/arm.translate.x", "/ctl.translate.y", scale=2.0, offset=0.0)
        self.near(self.at("arm", ctl__ty=3), (6, 0, 0))

    def test_a_turn_is_counted_in_what_the_source_counts_it_in(self):
        """The graph's angles are radians: a turn drives a place by them, and a place a turn."""
        self.channel("linear", "/arm.translate.x", "/ctl.rotate.y", scale=2.0, offset=0.0)
        self.near(self.at("arm", ctl__ry=90), (math.pi, 0, 0))
        self.setUp()
        self.channel("linear", "/arm.rotate.z", "/ctl.translate.y", scale=0.5, offset=0.0)
        self.near(self.world("arm", ctl__ty=math.pi)[:3], (0, 1, 0))

    def test_keys_between_two_values(self):
        self.channel("curve", "/arm.translate.x", "/ctl.translate.y", points=[[0, 0], [10, 5]], interp="linear")
        for given, want in ((0, 0), (4, 2), (10, 5), (12, 5)):
            with self.subTest(given):
                self.near(self.at("arm", ctl__ty=given), (want, 0, 0))

    def test_an_own_attribute_is_made_where_there_is_none(self):
        self.channel("linear", "/arm.grip", "/ctl.translate.y", scale=1.0, offset=0.0)
        back = self.again()
        self.assertTrue(back.long(back.find("arm")[0], "grip"))


class TestKeptOrTakenBack(_Case):
    def setUp(self):
        super().setUp()
        self.hand, self.rod = self.node("hand"), self.node("rod")
        for channel in ("tx", "ty", "tz", "rx", "ry", "rz"):
            self.key(self.rod, channel, (1, 0), (10, 5))
        self.own = self.node("own")
        self.before = "\n".join(self.scene.stated())
        self.follow = self.record("transform/blend", {"id": "/rod"}, [{"role": "space", "id": "/hand"}])

    def test_one_taken_back_leaves_the_file_as_it_was(self):
        self.built(self.follow)
        self.assertNotEqual("\n".join(self.scene.stated()), self.before)
        self.builder.remove("rec")
        self.assertEqual(sorted("\n".join(self.scene.stated()).splitlines()), sorted(self.before.splitlines()))
        self.near(self.at("rod", 10), (5, 5, 5))

    def test_one_that_holds_takes_the_keys_place(self):
        self.built(self.follow)
        self.assertEqual(self.builder.commit("rec"), 6)
        self.assertEqual(self.builder.settle({}), 6)
        self.assertFalse([node.name for node in self.scene.nodes.values() if node.type.startswith("animCurve")])

    def test_one_that_cannot_be_built_is_said_and_leaves_nothing(self):
        wrong = self.record("transform/blend", {"id": "/rod"}, [{"role": "space", "id": "/gone"}])
        said = self.build(wrong)
        self.assertEqual((said["built"], said["baked"]), ([], ["/rod"]))
        self.assertEqual("\n".join(self.scene.stated()), self.before)

    def test_a_skin_the_mesh_has_not_fails_its_rig(self):
        said = self.build(self.record("points/skin", {"id": "/rod"}, [{"role": "influence", "id": "/hand"}], geometry="mesh"))
        self.assertIn("no skinCluster over 1 joint(s)", said["report"][-1]["detail"]["error"])

    def test_the_frame_asked_at_is_the_frame_after(self):
        self.built(self.follow)
        self.builder.values.go(4)
        with self.builder.scope():
            self.assertIsNone(self.builder.sample_world("/nobody", 9))
            self.assertEqual(len(self.builder.sample_axes("/rod", 9)), 3)
        self.assertEqual(self.builder.values.frame, 4)

    def test_ids_of_an_armature_find_the_joint_under_the_most_of_them(self):
        """A bone's id has its armature alone before it; the file's joint every bone above."""
        rig = self.node("rig")
        spine = self.node("spine", rig, kind="joint")
        hand = self.node("hand", spine, kind="joint")
        self.build()
        self.assertIs(self.builder._node("/rig/hand"), hand)
        self.assertIs(self.builder._node("/hand"), self.hand)

    def test_an_id_finds_a_node_in_a_namespace(self):
        """An id spells each step with no ``:`` (``UsdLayers.spelled``); the file keeps the namespace."""
        rig = self.node("charA:rig")
        hand = self.node("charA:hand", rig, kind="joint")
        self.build()
        self.assertIs(self.builder._node("/charA_rig/charA_hand"), hand)
        self.assertIs(self.builder._node("/charA_hand"), hand)


class TestCurveLength(_Case):
    def test_a_share_of_the_length_is_no_share_of_the_parameter(self):
        # Bunched points: half the parameter is far from half the way.
        curve = ptk.MaCurveShape(3, 0, [0, 0, 0, 1, 2, 2, 2], [(0, 0, 0), (0.5, 0, 0), (1, 0, 0), (2, 0, 0), (10, 0, 0)])
        self.assertAlmostEqual(curve.length(), 10.0, 5)
        for share in (0.0, 0.1, 0.5, 0.9, 1.0):
            with self.subTest(share):
                self.assertAlmostEqual(curve.at(curve.along(share))[0], 10.0 * share, 4)


if __name__ == "__main__":
    unittest.main()

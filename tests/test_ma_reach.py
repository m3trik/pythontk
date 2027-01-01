# !/usr/bin/python
# coding=utf-8
"""An IK chain as another app's own solver bends it (``MaReach``, schema 15.64): built in a
``.ma`` as an aim and driven keys over its goal's distance, played by the file's own nodes, and
read back as the one record it was. That Maya plays the same is measured by hand (see the
schema); that the other app does is its own toolkit's test."""

import math
import unittest

import pythontk as ptk
from pythontk import MaEval, MaNodes
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from test_ma_rigging import _Case

#: A limb of two bones, 5 cm each: how far its goal may be, and the angle that puts its end
#: there. Each app's solver aside, this one the test can work out.
REACH = [float(step) for step in range(1, 11)]
FOLD = [math.degrees(math.acos(at / 10.0)) for at in REACH]


class TestReach(_Case):
    SOURCE = {**_Case.SOURCE, "angular_unit": "deg", "linear_unit": "cm"}
    #: The other app's words for its IK, as its reader states them.
    WORDS = [{"type": "IK", "name": "IK", "settings": {"iterations": 200}, "target": "goal", "pole": "pole"}]

    #: The hip's turn as the scene is read, its goal 7 cm off: a build is held to that.
    STANDS = FOLD[6]

    def setUp(self):
        super().setUp()
        self.hip = self.node("hip", kind="joint", t=(2, 1, 0), r=(0, 0, self.STANDS))
        self.knee = self.node("knee", self.hip, "joint", t=(5, 0, 0), r=(0, 0, -2 * self.STANDS))
        self.foot = self.node("foot", self.knee, "joint", t=(5, 0, 0))
        self.goal, self.pole = self.node("goal", t=(9, 1, 0)), self.node("pole", t=(4, 9, 0))

    def limb(self, **params):
        """The limb's record: its knee toward the pole, the hip past its aim by one angle and
        the knee back by twice that."""
        bend = {"aim": [1, 0, 0], "up": [[0, 1, 0]], "reach": REACH, "turns": [[[0, 0, a] for a in FOLD], [[0, 0, -2 * a] for a in FOLD]], **params.pop("bend", {})}
        target = {"chain": [self.path("hip"), self.path("knee")], "channels": ["rotate", *(["scale"] if "sizes" in bend else [])]}
        sources = [{"role": role, "id": self.path(role)} for role in ("goal", "pole")]
        return self.record("transform/ik", target, sources, solver="rotate_plane", bend=bend, constraints=self.WORDS, **params)

    def read(self, **told):
        graph = MaRigReading(MaTextScene(self.again()), **told).graph()
        return [r for r in graph["records"] if r["target"].get("chain") or r["op"] in ("opaque", "aim")]

    def kinds(self):
        return sorted(node.type for node in self.scene.nodes.values() if self.scene.is_a(node, "dependNode") and not self.scene.is_a(node, "transform"))

    def test_its_end_follows_the_goal_and_its_knee_the_pole(self):
        self.built(self.limb())
        for goal in ((9, 1, 0), (2, 4, 0), (2, 1, -7), (5, 3, 4)):
            with self.subTest(goal=goal):
                told = {f"goal__t{axis}": v for axis, v in zip("xyz", goal)}
                off = math.dist(self.at("foot", **told), goal)
                self.assertLess(off, 0.12, "between two keys the turn is a straight line's")
                hip, knee = self.at("hip"), self.at("knee", **told)
                def unit(way):
                    return [v / math.hypot(*way) for v in way]
                line = unit([b - a for a, b in zip(hip, goal)])
                def beside(at):
                    return unit([p - q - sum((a - b) * u for a, b, u in zip(at, hip, line)) * u for p, q, u in zip(at, hip, line)])
                self.near(beside(knee), beside((4, 9, 0)), 3)

    def test_no_joint_holds_a_key(self):
        """2026-12-23: a chain only another app bends so was keyed in Maya, and no goal led it."""
        self.built(self.limb())
        self.assertFalse([node.name for node in self.scene.nodes.values() if node.type.startswith("animCurveT")])
        self.assertEqual(len([node for node in self.scene.nodes.values() if node.type == "distanceBetween"]), 1)

    def test_it_reads_back_as_the_record_it_was(self):
        for name, more in {
            "whole": {},
            "in part": {"blend": 0.25},
            "sized": {"bend": {"sizes": [[1.0 + 0.01 * (at - 7) for at in REACH], [1.0] * 10]}},
            "its pole angle moves": {"bend": {"up": [[0, 1, 0], [0, 0, 1]]}, "pole_angle": {"keys": {"times": [1.0, 10.0], "values": [0.0, 40.0], "in": [[-3.0, 0.0]] * 2, "out": [[3.0, 0.0]] * 2}}},
            "on another bone": {"on": "foot"},
        }.items():
            with self.subTest(name):
                self.setUp()
                more = {key: self.path(value) if key == "on" else value for key, value in more.items()}
                made = self.limb(**more)
                self.built(made)
                (read,) = self.read()
                self.assertEqual((read["op"], read["target"], read["params"]["constraints"]), ("ik", made["target"], self.WORDS))
                self.assertEqual([(s["role"], s["id"]) for s in read["sources"]], [(s["role"], s["id"]) for s in made["sources"]])
                bend, want = read["params"]["bend"], made["params"]["bend"]
                self.near(bend["reach"], want["reach"], 6)
                for joint, held in zip(bend["turns"], want["turns"]):
                    for turn, told in zip(joint, held):
                        self.near(turn, told, 4)
                for way, told in zip([bend["aim"], *bend["up"], *bend.get("sizes", ())], [want["aim"], *want["up"], *want.get("sizes", ())]):
                    self.near(way, told, 5)
                self.assertEqual(len(bend["up"]), len(want["up"]))
                self.assertEqual({k for k in read["params"] if k not in ("solver", "bend", "constraints")}, set(more) - {"bend"})
                self.assertEqual(read["params"].get("on"), more.get("on"))

    def test_where_its_joints_start_from_is_no_note(self):
        """The pose beneath the bend is kept as each joint's preferred angle, which the record
        says. A chain that had been to Maya came home with it as a property on each bone.
        Fixed: 2026-12-23"""

        class Own(ptk.PureMaChannels):
            def own_place(self, node):
                return (0, 0, 0), (0, 0, 20.0), (1, 1, 1)

        self.channels = Own(self.SOURCE)
        self.built(self.limb())
        self.scene.put(self.foot, "pa", 0, 0, 20.0, kind="double3")
        back = self.again()
        nodes = MaNodes(MaEval(back), [n for n in back.nodes.values() if back.is_a(n, "transform") and not n.parents])
        told = {held.node.name: nodes.notes(uid).get("preferredAngle") for uid, held in nodes.nodes.items() if held.is_joint}
        self.assertEqual(math.degrees(MaEval(back).three(back.find("knee")[0], "preferredAngle")[2]), 20.0)
        self.assertEqual((told["hip"], told["knee"]), (None, None))
        self.assertIsNotNone(told["foot"])  # no chain's: a setting of Maya's own, and a person's

    def test_a_part_of_it_turns_each_joint_that_far(self):
        """The rest of the way from the turn its own channels hold."""
        self.built(self.limb(blend=0.25))
        back = self.again()
        back.put(back.find("goal")[0], "tx", 6.0)  # 4 cm off now
        values = MaEval(back)
        values.go(1.0)
        for name, times in (("hip", 1), ("knee", -2)):
            turn = math.degrees(values.number(back.find(name)[0], "rotateZ"))
            self.assertAlmostEqual(turn, times * (self.STANDS + 0.25 * (FOLD[3] - self.STANDS)), 3)

    def test_a_pole_with_a_pivot_leads_it_from_the_pivot(self):
        """Maya's *World Up Object* reads a node's matrix, whose origin is not where a node with
        a pivot stands; a constraint's target is read at its pivot. 2026-12-23"""
        self.scene.put(self.pole, "t", 0, -20, 0, kind="double3")
        self.scene.put(self.pole, "rp", 4, 29, 0, kind="double3")
        def pivot(node):
            return (4.0, 29.0, 0.0) if node.name == "pole" else (0.0, 0.0, 0.0)

        class Held(ptk.PureMaChannels):
            def origin(self, node):
                return pivot(node)

        self.channels = Held(self.SOURCE)
        self.built(self.limb())
        self.assertGreater(self.at("knee")[1], 1.5)
        self.near(self.at("foot"), (9, 1, 0), 3)
        (read,) = self.read(origin=pivot)
        self.assertEqual([s["id"] for s in read["sources"]], [self.path("goal"), self.path("pole")])

    def test_one_a_person_rewired_is_no_such_chain(self):
        """A driven key taken off one axis: what is left is read for what it is, and the goal's
        distance never said to be all that bends it."""
        self.built(self.limb())
        self.scene.unwire([(self.knee, "rotateZ")])
        self.assertNotIn("ik", [r["op"] for r in self.read()])

    def test_one_that_turns_about_a_pivot_is_refused(self):
        self.scene.put(self.hip, "rp", 1, 0, 0, kind="double3")
        said = self.build(self.limb())
        self.assertEqual(said["built"], [])

    def test_taken_back_it_leaves_nothing(self):
        before, stood = self.kinds(), self.at("foot")
        self.built(self.limb(blend=0.5))
        self.builder.remove("rec")
        self.assertEqual(self.kinds(), before)
        self.near(self.at("foot"), stood)


if __name__ == "__main__":
    unittest.main()

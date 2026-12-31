# !/usr/bin/python
# coding=utf-8
"""A HumanIK character's solve worked out from the file alone (``MaHumanIk``, through
``MaEval``), held against Maya's own: the joints' worlds Maya solved at five frames of the
transfer matrix's walking character (``fixtures/humanik_walk.*``: its hips and both ankles
reach, its knees roll with the feet, its legs give near full extension)."""

import gzip
import json
import math
import os
import tempfile
import unittest

import pythontk as ptk

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class TestHumanIk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._folder = tempfile.TemporaryDirectory()
        path = os.path.join(cls._folder.name, "humanik_walk.ma")
        with gzip.open(os.path.join(FIXTURES, "humanik_walk.ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        with open(os.path.join(FIXTURES, "humanik_walk.json"), encoding="utf-8") as held:
            cls.truth = json.load(held)["frames"]
        cls.path = path

    @classmethod
    def tearDownClass(cls):
        cls._folder.cleanup()

    def reading(self, path=None):
        return ptk.MaReading(path or self.path)

    def fixture(self, name):
        """The path of fixture *name* (``<name>.ma.gz``), unpacked into the class's folder."""
        path = os.path.join(self._folder.name, name + ".ma")
        if not os.path.exists(path):
            with gzip.open(os.path.join(FIXTURES, name + ".ma.gz"), "rb") as packed, open(path, "wb") as plain:
                plain.write(packed.read())
        return path

    @staticmethod
    def apart(m, n):
        """``(centimeters, degrees)`` between two world matrices."""
        # The turn apart from the rotations' difference (|R1 - R2| = 2 sqrt(2) sin(angle / 2)): the
        # trace's acos is blind near zero, where a fixture's rounding alone reads as a tenth of a degree.
        gap = math.sqrt(sum((m[i] - n[i]) ** 2 for i in (0, 1, 2, 4, 5, 6, 8, 9, 10)))
        return math.dist(m[12:15], n[12:15]), math.degrees(2.0 * math.asin(min(1.0, gap / (2.0 * math.sqrt(2.0)))))

    def test_the_skeleton_stands_where_maya_solves_it(self):
        values = self.reading().nodes.values
        for frame, joints in self.truth.items():
            values.go(float(frame))
            for name, said in joints.items():
                with self.subTest(frame=frame, joint=name):
                    cm, deg = self.apart(values.world(values.scene.find(name)[0]), said)
                    self.assertLess(cm, 0.05)
                    self.assertLess(deg, 0.1)

    def test_the_skeleton_stands_where_maya_solves_it_whatever_was_read_first(self):
        """2026-12-20: reading the rig first (its programs' solve reads the joints the solve
        moves, a loop the evaluator answers with the saved values) left the hips' world made
        from those values held at frame 1: the hips at the origin, and a builder's import held
        its build against that and demoted the character. Nothing made while a loop is open
        outlives the compute that closes it."""
        reading = self.reading()
        reading.graph()
        values = reading.nodes.values
        for frame in ("1", "24"):
            values.go(float(frame))
            for name, said in self.truth[frame].items():
                with self.subTest(frame=frame, joint=name):
                    cm, deg = self.apart(values.world(values.scene.find(name)[0]), said)
                    self.assertLess(cm, 0.05)
                    self.assertLess(deg, 0.1)

    def test_a_character_is_solved_by_the_size_its_control_rig_stands_at(self):
        """Bug, fixed 2026-12-24: a character's effectors were held in the world to limbs as long
        as its bones are written, so one a person sized (its rig under a group, its control rig's
        reference) bent every limb otherwise. Maya's solve is its control rig's, whatever its size:
        every turn the same, the hips' place by that size over the skeleton's own (measured in Maya
        2025 at frame 12: 5 92 0 as written; 10 184 0, 2.5 46 0 and 5 92 0 with the control rig, the
        skeleton and both at twice it)."""
        with open(self.path, encoding="utf-8") as plain:
            text = plain.read()
        said = {}
        for sized in ((), ("c_Ctrl_Reference",), ("c_Reference",), ("c_Ctrl_Reference", "c_Reference")):
            now = text
            for name in sized:
                made = next(line for line in text.splitlines() if line.startswith("createNode") and line.endswith(f'-n "{name}";'))
                now = now.replace(made + "\n", made + '\n\tsetAttr ".s" -type "double3" 2 2 2 ;\n')
            path = os.path.join(self._folder.name, f"sized{len(sized)}{sized[:1]}.ma")
            with open(path, "w", encoding="utf-8") as plain:
                plain.write(now)
            values = self.reading(path).nodes.values
            values.go(12.0)
            self.assertEqual([values.number(values.scene.find(name)[0], "scaleX") for name in sized], [2.0] * len(sized))
            said[sized] = ptk.MaHumanIk.of(values, next(n for n in values.scene.nodes.values() if n.type == "HIKState2SK"))
            by = (2.0 if "c_Ctrl_Reference" in sized else 1.0) / (2.0 if "c_Reference" in sized else 1.0)
            with self.subTest(sized=sized):
                off = max(abs(a - b * by) for a, b in zip(said[sized]["HipsTranslationT"], (5.0, 92.0, 0.0)))
                self.assertLess(off, 1e-3)
                turned = {key: math.degrees(max(abs(a - b) for a, b in zip(three, said[()][key]))) for key, three in said[sized].items() if key.endswith("R")}
                self.assertEqual({key: v for key, v in turned.items() if v > 1e-4}, {})
                # Bug, fixed 2026-12-26: each joint was said to keep its own size, and a sized character
                # was refused on its way home. Each has its control's, its parent's set aside.
                self.assertEqual({round(three[0], 6) for key, three in said[sized].items() if key.endswith("S")}, {by})

    def test_the_hips_control_sizes_what_stands_where_they_do(self):
        """The one control of a character but its reference that Maya lets a person size (every other's
        is locked): the hips and the joint that takes their place stand at its size, and what sits on it
        as far off, the hips on their effector and each leg on the hips. Maya 2025, twice, at frame 10."""
        with open(self.path, encoding="utf-8") as plain:
            text = plain.read()
        made = next(line for line in text.splitlines() if line.startswith("createNode") and '-n "c_Ctrl_Hips" ' in line)
        path = os.path.join(self._folder.name, "hips_sized.ma")
        with open(path, "w", encoding="utf-8") as plain:
            plain.write(text.replace(made + "\n", made + '\n\tsetAttr ".s" -type "double3" 2 2 2 ;\n'))
        values = self.reading(path).nodes.values
        values.go(10.0)
        worlds = ptk.MaHumanIk(values, next(n for n in values.scene.nodes.values() if n.type == "HIKState2SK")).pose()
        for role, at, size in (
            ("HipsTranslation", (4.564, 98.967, 0.0), 2.0), ("Hips", (4.564, 98.967, 0.0), 2.0), ("Spine", (4.564, 112.967, 0.0), 1.0),
            ("Head", (4.564, 170.967, 0.0), 1.0), ("LeftUpLeg", (22.384, 86.427, 0.0), 1.0), ("LeftLeg", (15.245, 44.954, 15.591), 1.0),
            ("RightLeg", (-11.183, 62.099, 37.655), 1.0), ("LeftFoot", (8.867, 7.902, 0.0), 1.0), ("RightFoot", (-8.909, 26.387, 18.264), 1.0),
        ):  # fmt: skip
            with self.subTest(role=role):
                self.assertLess(math.dist(worlds[role][12:15], at), 0.05)
                self.assertAlmostEqual(math.hypot(*worlds[role][:3]), size, 6)

    def test_a_skeleton_no_skin_binds_stood_at_its_stance(self):
        """2026-12-20: where a character's skeleton was characterized is where it stood then,
        as a skin's bind pose states where one stood when it was bound: a skeleton no skin
        binds (the walk's) rests at its stance, its fingers' turn included (each of the
        walk's finger joints turns 2 degrees there), not at its orients alone."""
        reading = self.reading()
        nodes, values = reading.nodes, reading.nodes.values
        definition = values.scene.find("c")[0]
        for name in ("c_Hips", "c_LeftForeArm", "c_LeftHand", "c_LeftHandIndex1", "c_LeftHandIndex3", "c_RightHandMiddle2", "c_RightUpLeg", "c_Head"):
            with self.subTest(joint=name):
                joint, role = values.scene.find(name)[0], name[2:]
                stance = [values.number(definition, f"{role}{word}{axis}") for word in "TR" for axis in "xyz"]
                stood = ptk.MaMatrix.rotation(stance[3:])[:12] + stance[:3] + [1.0]
                cm, deg = self.apart(list(nodes.bound(nodes.of_node[joint.id]).T.reshape(16)), stood)
                self.assertLess(cm, 0.01)
                self.assertLess(deg, 0.01)

    def test_a_solve_not_measured_is_not_worked_out(self):
        """An effector pulling has no measured rule: the file's saved values stand."""
        values = self.reading().nodes.values
        values.scene.find("c_Ctrl_LeftAnkleEffector")[0].values["pull"] = 0.5
        values.go(12.0)
        skeleton = next(node for node in values.scene.nodes.values() if node.type == "HIKState2SK")
        self.assertEqual(ptk.MaHumanIk.of(values, skeleton), {})
        knee = values.scene.find("c_LeftLeg")[0]
        self.assertEqual(values.get(knee, "rotateZ"), values.stored(knee, "rotateZ"))

    def test_a_hinge_whose_role_moves_no_joint_is_none(self):
        """Bug, fixed 2026-12-31: a role the solve is wired to no joint for was looked for among them, and
        the read ended there, of a middle joint as of any a digit's hinge is told by."""
        path = self.fixture("humanik_fingers")
        for missing in ("LeftHandIndex2", "LeftHandIndex1", "LeftHandIndex3", "LeftForeArm", "LeftArm"):
            with self.subTest(missing=missing):
                values = ptk.MaEval(ptk.MaText.load(path))
                skeleton = next(node for node in values.scene.nodes.values() if node.type == "HIKState2SK")
                skeleton.sources.pop(f"{missing}PGX")
                hik = ptk.MaHumanIk(values, skeleton)
                hik.solves()
                parts = hik.hinged(list(hik.joints), list(hik.controls))
                told = {role for part in parts.values() for role in part}
                self.assertEqual(told & {"LeftHandIndex2", "LeftForeArm"}, {"LeftHandIndex2", "LeftForeArm"} - ({"LeftHandIndex2"} if "Hand" in missing else {"LeftForeArm"}))
                values.world(values.scene.find("c_LeftHand")[0])

    def test_a_setting_no_part_reads_leaves_the_solve_to_maya(self):
        """Bug: floor contact (and 27 other settings of the solver no part reads:
        ``MaHumanIk.UNREAD``) was passed over, the solve said to be worked out: with it on, a foot
        asked below the floor stood 32 cm from where Maya holds it. Set otherwise than HumanIK
        makes it, each leaves every joint to the solve; stated as HumanIK makes it, or not at
        all, none does. Fixed: 2026-12-22"""
        text = self.reading().text
        skeleton = next(node for node in text.nodes.values() if node.type == "HIKState2SK")
        for plug in ptk.MaHumanIk.UNREAD:
            made = ptk.MaHumanIk.property_default(plug)
            for value, worked in ((0.0 if made else 1.0, False), (made, True)):
                with self.subTest(setting=plug, value=value):
                    hik = ptk.MaHumanIk(ptk.MaEval(text), skeleton)
                    hik.properties.values[plug] = value
                    self.assertEqual(hik.solves(), worked)
                    how = hik.driven_by(list(hik.joints), list(hik.controls), {}, {plug: value, "leftKneeRoll": 0.25})
                    self.assertEqual(set(how.values()) == {"solve"}, not worked)

    def test_a_solve_worked_out_on_every_frame_is_no_motion_only_maya_works_out(self):
        """2026-12-20: a character whose solve is worked out here on every frame of the file
        is read, not left to Maya (``MaUnread``): a send keeps its wires whole, the rig to
        build, where it used to key the joints in their place and cut them from the rig.
        Where its solve is not worked out (an effector pulling), every joint it moves is."""
        reading = self.reading()
        self.assertEqual(ptk.MaUnread(reading.text, reading.values).motion(), {})
        reading = self.reading()
        reading.text.find("c_Ctrl_LeftAnkleEffector")[0].values["pull"] = 0.5
        moved = ptk.MaUnread(reading.text, reading.values).motion()
        self.assertEqual(len(moved), 63)
        self.assertEqual({kind for kind, _channels in moved.values()}, {"HIKState2SK"})

    def test_a_character_whose_solve_moves_no_joint_is_a_network_moving_nothing(self):
        """2026-12-20: a file whose joints the solve does not move (keyed in its place, as a
        send that settled it wrote) holds no character record: the network moves nothing."""
        with open(self.path, encoding="utf-8") as plain:
            text = plain.read()
        cut = os.path.join(self._folder.name, "humanik_cut.ma")
        with open(cut, "w", encoding="utf-8") as plain:
            plain.write("\n".join(line for line in text.split("\n") if not line.startswith('connectAttr "HIKState2SK1.')))
        graph = ptk.MaReading(cut).graph()
        self.assertEqual([r["op"] for r in graph["records"] if r["op"] == "character"], [])
        self.assertIn("HIKState2SK", graph["source"]["inert"])

    def test_a_middle_joint_lands_as_maya_gives_near_full_extension(self):
        """2026-12-20: HumanIK's give is one law for every limb. A knee or elbow bent *fk*
        by its FK, whose reach alone would bend it *ik*, lands at ``ik + (fk - ik) W``, W
        by its resist times its stiffness and by ``fk + ik`` alone; past full reach
        (``ik`` 0) it keeps a share of its FK bend. The old table (stiffness, bend, reach)
        held the arm's lengths, read the property at its default, and gave none past full
        reach: a second character's knees landed 0.12 cm off Maya."""
        landed = ptk.MaHumanIk.landed
        self.assertEqual(landed(30.0, 20.0, 0.0), 20.0)  # no resist, no stiffness: no give
        # Maya 2025, the stock quick rig: (limb, FK bend, reach's bend (0: past full reach),
        # resist x stiffness) -> the bend it landed at; points off the table's included.
        for limb, fk, ik, product, maya in (
            ("leg", 0.0, 45.0, 0.5, 43.1327), ("leg", 0.0, 12.5, 0.5, 7.1073), ("leg", 20.0, 0.0, 0.5, 5.1235),
            ("leg", 90.0, 20.0, 0.1, 20.0003), ("arm", 10.0, 60.0, 0.35, 59.8648), ("arm", 0.0, 30.0, 1.0, 21.8641),
        ):  # fmt: skip
            with self.subTest(limb=limb, fk=fk, ik=ik, product=product):
                self.assertAlmostEqual(landed(fk, ik, product), maya, delta=0.04)
        self.assertEqual(ptk.MaHumanIk.resist_plug("RightElbowEffector"), "CtrlResistMaximumExtensionRightElbow")

    def test_a_character_held_out_stands_where_maya_solves_it(self):
        """A second character, made for this and measured on nothing (``humanik_tall``: other
        proportions, 30 random frames, each end reaching, at and past full reach, let go,
        the knees' stiffness keyed): every joint where Maya solves it."""
        with gzip.open(os.path.join(FIXTURES, "humanik_tall.json.gz"), "rt", encoding="utf-8") as held:
            truth = json.load(held)["frames"]
        path = os.path.join(self._folder.name, "humanik_tall.ma")
        with gzip.open(os.path.join(FIXTURES, "humanik_tall.ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        values = ptk.MaReading(path).nodes.values
        # Maya leaves a leg past full reach, its FK straight, up to 0.11 degrees short of
        # straight: its solver's float residual (0.2 with no give at all), its knee 0.053 cm
        # off the straight leg the solve gives.
        knee_place = 0.06
        # Maya leaves a thigh up to 0.15 degrees off the line to its knee, every joint's place
        # kept: HumanIK's solver stopping short, no rule of the parts. Measured in Maya: an
        # ankle effector moved 1e-5 cm took it from 0.057 to 0.028 degrees, and 1e-3 cm to
        # 0.008 (humanik_design.md 2 d'').
        thigh_turn = 0.15
        for frame, joints in truth.items():
            values.go(float(frame))
            for name, said in joints.items():
                with self.subTest(frame=frame, joint=name):
                    cm, deg = self.apart(values.world(values.scene.find(name)[0]), said)
                    self.assertLess(cm, knee_place if name.endswith("Leg") and "Up" not in name else 0.05)
                    self.assertLess(deg, thigh_turn if name.endswith("UpLeg") else 0.1)


    def test_a_limb_reaching_part_way_stands_where_maya_solves_it(self):
        """A third character, its limbs bent by their FK controls (on the hinge and off it)
        and each end reaching part way, by place and by turn apart (``humanik_reach``, held
        out of the partial reach's measurements): every joint where Maya solves it."""
        with gzip.open(os.path.join(FIXTURES, "humanik_reach.json.gz"), "rt", encoding="utf-8") as held:
            truth = json.load(held)["frames"]
        path = os.path.join(self._folder.name, "humanik_reach.ma")
        with gzip.open(os.path.join(FIXTURES, "humanik_reach.ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        values = ptk.MaReading(path).nodes.values
        for frame, joints in truth.items():
            values.go(float(frame))
            for name, said in joints.items():
                with self.subTest(frame=frame, joint=name):
                    cm, deg = self.apart(values.world(values.scene.find(name)[0]), said)
                    self.assertLess(cm, 0.05)
                    self.assertLess(deg, 0.15 if name.endswith("UpLeg") else 0.1)


    def test_the_hips_reaching_part_way_stand_where_maya_solves_them(self):
        """2026-12-20 (humanik_design.md 2 d): a fourth character, no joint taking the hips'
        place, 4 spine joints, other proportions (``humanik_hips``, held out of the hips'
        measurements): its hips reach part way by place and by turn apart (whole and none
        among them), their stiffness keyed, 7 pull iterations, a hips offset and a pivot
        set, the FK hips and spine keyed. The hips and all they carry stand where Maya
        solves them; the legs reaching on them too, within the thigh's tilt Maya gives a
        leg reaching on them (up to 0.10 degrees, its knee 0.07 cm: HumanIK's solver
        stopping short, humanik_design.md 2 d'')."""
        with gzip.open(os.path.join(FIXTURES, "humanik_hips.json.gz"), "rt", encoding="utf-8") as held:
            truth = json.load(held)["frames"]
        path = os.path.join(self._folder.name, "humanik_hips.ma")
        with gzip.open(os.path.join(FIXTURES, "humanik_hips.ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        values = ptk.MaReading(path).nodes.values
        legs = ("UpLeg", "Leg", "Foot", "ToeBase")
        for frame, joints in truth.items():
            values.go(float(frame))
            for name, said in joints.items():
                leg = any(name.endswith(part) for part in legs)
                with self.subTest(frame=frame, joint=name):
                    cm, deg = self.apart(values.world(values.scene.find(name)[0]), said)
                    self.assertLess(cm, 0.07 if leg else 0.005)
                    self.assertLess(deg, 0.11 if leg else 0.005)

    def test_a_finger_or_toe_bent_back_stops_where_maya_stops_it(self):
        """2026-12-20 (humanik_design.md 2, the finger hinge): a fifth character with every
        finger and toe, its finger joints re-oriented and its thumbs bent at its stance, held
        out of the hinge's measurement (``humanik_fingers``): every finger and toe control
        turned up to 85 degrees each way, the hands and feet turned on their FK. A middle
        joint bent back past its parent's line stops there, turned about its hinge; the
        right big toe, past it at its stance, rests stopped. Every joint where Maya solves
        it, within HumanIK's own float noise on a finger (0.08 degrees on a pose no limit
        touches)."""
        # A limb's joint, turned on its FK, within HumanIK's own noise there, no rule's:
        # Maya solves this file up to 0.135 degrees otherwise in another session, and leaves
        # isolated spikes (an arm at (x, 42.3, 14.6) 0.155 degrees off its control's turn for
        # every x, at (0, 45, 15) 0.002); a knee's place 0.069 cm (humanik_design.md, the
        # finger hinge).
        limb = {f"c_{side}{part}" for side in ("Left", "Right") for part in ("UpLeg", "Leg", "Foot", "ToeBase", "Arm", "ForeArm", "Hand")}
        with gzip.open(os.path.join(FIXTURES, "humanik_fingers.json.gz"), "rt", encoding="utf-8") as held:
            truth = json.load(held)["frames"]
        path = os.path.join(self._folder.name, "humanik_fingers.ma")
        with gzip.open(os.path.join(FIXTURES, "humanik_fingers.ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        values = ptk.MaReading(path).nodes.values
        for frame, joints in truth.items():
            values.go(float(frame))
            for name, said in joints.items():
                with self.subTest(frame=frame, joint=name):
                    cm, deg = self.apart(values.world(values.scene.find(name)[0]), said)
                    self.assertLess(cm, 0.07 if name in limb else 0.05)
                    self.assertLess(deg, 0.2 if name in limb else 0.1)

    def test_a_chains_end_reaching_part_way_stands_where_maya_solves_it(self):
        """2026-12-20 (humanik_design.md 2 g, g''): characters held out of the measurements
        of a chain's end turning toward its effector (``MaHumanIk.ENDS``), the neck, head,
        feet and toes of other lengths. One has one neck joint and its head effector
        reaches part way by place and by turn apart (whole and none among them), a pivot
        offset set (``humanik_head``); one has three neck joints and its head reaches by
        turn (``humanik_necks``); one's toes reach by turn on legs whose ankles reach whole,
        part way and not at all (``humanik_toes``); the stiffness and the FK controls keyed
        on each. Every joint stands where Maya solves it; a leg and all it carries within the thigh's
        tilt HumanIK's solver gives it (up to 0.06 degrees, its knee 0.04 cm:
        humanik_design.md 2 d'')."""
        for name in ("humanik_head", "humanik_necks", "humanik_toes"):
            with gzip.open(os.path.join(FIXTURES, name + ".json.gz"), "rt", encoding="utf-8") as held:
                truth = json.load(held)["frames"]
            path = os.path.join(self._folder.name, name + ".ma")
            with gzip.open(os.path.join(FIXTURES, name + ".ma.gz"), "rb") as packed, open(path, "wb") as plain:
                plain.write(packed.read())
            values = ptk.MaReading(path).nodes.values
            for frame, joints in truth.items():
                values.go(float(frame))
                for joint, said in joints.items():
                    leg = joint.endswith(("UpLeg", "Leg", "Foot", "ToeBase"))
                    with self.subTest(file=name, frame=frame, joint=joint):
                        cm, deg = self.apart(values.world(values.scene.find(joint)[0]), said)
                        self.assertLess(cm, 0.07 if leg else 0.005)
                        self.assertLess(deg, 0.11 if leg else 0.005)

    def test_a_shoulder_hip_knee_or_elbow_reaching_stands_where_maya_solves_it(self):
        """2026-12-20 (humanik_design.md 2 h): characters held out of the measurements (three
        spine joints, one neck joint) whose shoulder, hip, knee or elbow effectors reach part
        way, whole and not at all, their stiffness and pivots keyed, every other effector at
        rest: the shoulders by place and by turn (``humanik_shoulders``); by place while the
        wrists reach, the arms then reaching from where the clavicles put them, at their
        effectors' pivots (``humanik_shoulders_wrists``; the limb left the pivot out, its arm
        up to 8 degrees off); the hips by turn, the left by place too
        (``humanik_hips_sides``); the knees and elbows by place (``humanik_knees_elbows``).
        Every joint stands where Maya solves it within HumanIK's own residual where several
        effectors reach (0.08 cm, 0.5 degrees, on a few frames: a thigh whose leg nothing
        reaches among them), and at most one joint-frame in eight past 0.01 degrees: a
        rule that misses moves most frames (the limb's pivot left out: 24 of 30)."""
        for name in ("humanik_shoulders", "humanik_shoulders_wrists", "humanik_hips_sides", "humanik_knees_elbows"):
            with gzip.open(os.path.join(FIXTURES, name + ".json.gz"), "rt", encoding="utf-8") as held:
                truth = json.load(held)["frames"]
            values = ptk.MaReading(self.fixture(name)).nodes.values
            past = count = 0
            for frame, joints in truth.items():
                values.go(float(frame))
                for joint, said in joints.items():
                    cm, deg = self.apart(values.world(values.scene.find(joint)[0]), said)
                    count, past = count + 1, past + (deg > 0.01)
                    with self.subTest(file=name, frame=frame, joint=joint):
                        self.assertLess(cm, 0.08)
                        self.assertLess(deg, 0.5)
            with self.subTest(file=name):
                self.assertLessEqual(past * 8, count)

    def test_a_limbs_effectors_reaching_together_stand_it_where_maya_solves_it(self):
        """A character held out of the measurements (``humanik_limbs``: legs 1.3 times as long,
        arms 0.8, both knees' and elbows' controls in rotate orders of their own) whose every
        limb's effectors reach together, each whole, part way or not at all: ankles, knees,
        wrists and elbows by place and by turn, hips and shoulders by turn, a shoulder and the toes by
        place too (the left leg's toe part way, the right's, whose knee reaches by place, whole or
        not at all), their stiffness and pivots keyed, their FK bent back on some frames.
        Every joint stands where Maya solves it, within HumanIK's own residual on a few frames
        (0.08 cm, 0.4 degrees: its solver stopping short), at most one joint-frame in eight past 0.02
        degrees. Two effectors on one joint left the whole character to its solve's keys, and a knee
        whose control has another rotate order stood up to 15 degrees off once bent back.
        Added: 2026-12-22"""
        with gzip.open(os.path.join(FIXTURES, "humanik_limbs.json.gz"), "rt", encoding="utf-8") as held:
            truth = json.load(held)["frames"]
        values = ptk.MaReading(self.fixture("humanik_limbs")).nodes.values
        past = count = 0
        for frame, joints in truth.items():
            values.go(float(frame))
            for joint, said in joints.items():
                cm, deg = self.apart(values.world(values.scene.find(joint)[0]), said)
                count, past = count + 1, past + (deg > 0.02)
                with self.subTest(frame=frame, joint=joint):
                    self.assertLess(cm, 0.09)
                    self.assertLess(deg, 0.5)
        self.assertLessEqual(past * 8, count)

    def test_a_chests_effectors_turn_its_spine_where_maya_solves_it(self):
        """A character held out of the measurements (``humanik_chest``: four spine joints 1.1 times
        as long, each bent by its control) whose chest reaches while its hips hold: by its
        origin, by place and by turn, whole, part way or not at all, and by its end's turn, whole or
        not at all, their stiffness and pivots keyed, its ankles, a wrist, a shoulder and
        its head reaching their own ways. Where the origin reaches alone every spine joint stands where
        Maya solves it; where the end does, within HumanIK's own residual (it nears the turn asked step by
        step, 0.16 % short of it, which leaves the spine 0.05 cm and 0.11 degrees off and the
        limbs that reach part way up to 0.21 cm). A chest that reached left the whole
        character to its solve's keys. Added: 2026-12-22"""
        with gzip.open(os.path.join(FIXTURES, "humanik_chest.json.gz"), "rt", encoding="utf-8") as held:
            truth = json.load(held)["frames"]
        values = ptk.MaReading(self.fixture("humanik_chest")).nodes.values
        skeleton = next(node for node in values.scene.nodes.values() if node.type == "HIKState2SK")
        ends = 0
        for frame, joints in truth.items():
            values.go(float(frame))
            hik = ptk.MaHumanIk(values, skeleton)
            self.assertTrue(hik.solves())
            end = hik._reach("ChestEndEffector")[1]
            ends += end > 0.0
            for joint, said in joints.items():
                cm, deg = self.apart(values.world(values.scene.find(joint)[0]), said)
                spine = "Spine" in joint
                with self.subTest(frame=frame, joint=joint, end=end):
                    self.assertLess(cm, (0.06 if end else 2e-3) if spine else 0.25)
                    self.assertLess(deg, (0.15 if end else 2e-2) if spine else 0.5)
        self.assertEqual((ends, len(truth)), (18, 30))

    def test_a_characters_joints_rest_where_its_stance_holds_them(self):
        """2026-12-20: a joint's rest is where it was bound (schema 12.4), and a character's
        skeleton was bound at its stance: a builder's skeleton rests there, and counts a bone's
        move from there. The hips' fixture is saved with its hips reached 14 cm up and
        turned; their rest read there left a builder's hips 14 cm low, and its import demoted
        the character. Each joint's rest is its stance on what it hangs under."""
        path = os.path.join(self._folder.name, "humanik_hips.ma")
        with gzip.open(os.path.join(FIXTURES, "humanik_hips.ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        reading = ptk.MaReading(path)
        values, graph = reading.nodes.values, reading.graph()
        from pythontk.file_utils.ma_file.ma_math import MaMatrix

        definition = values.scene.find("c")[0] if values.scene.find("c") else next(n for n in values.scene.nodes.values() if n.type == "HIKCharacterNode")
        stances = {values.scene.nodes[uid].name: m for uid, m in ptk.MaHumanIk.stances(values, definition).items()}
        for node in graph["nodes"]:
            name = node["path"].rpartition("|")[2]
            if node["kind"] != "joint" or name not in stances:
                continue
            joint = values.scene.find(name)[0]
            parent = values.scene.nodes[joint.parents[0]]
            over = stances.get(parent.name) or values.world(parent)
            local = MaMatrix.mul(stances[name], MaMatrix.inverse(over))
            with self.subTest(joint=name):
                for got, want in zip(node["rest"]["translate"], local[12:15]):
                    self.assertAlmostEqual(got, want, places=4)
                turn = MaMatrix.euler(MaMatrix.product(MaMatrix.inverse(MaMatrix.rotation(values.three(joint, "rotateAxis"))), [*local[0:3], 0.0, *local[4:7], 0.0, *local[8:11], 0.0, 0.0, 0.0, 0.0, 1.0], MaMatrix.inverse(MaMatrix.rotation(values.three(joint, "jointOrient")))), int(values.number(joint, "rotateOrder")))
                for got, want in zip(node["rest"]["rotate"], turn):
                    self.assertAlmostEqual(got, math.degrees(want), places=3)

    def test_an_effectors_keyed_reach_lands_keyed(self):
        """2026-12-20: what lands of a node's own (``MaNodes.notes``: a HumanIK effector's
        reach, a number its type holds) lands with its keys, as a number a person added
        does: the hips' fixture keys its hips' reach by Maya's short names (``.rt``,
        ``.rr``), and only their value at the saved frame landed, so a builder's hips solve
        read no reach and stood the hips on their FK control."""
        path = os.path.join(self._folder.name, "humanik_hips.ma")
        with gzip.open(os.path.join(FIXTURES, "humanik_hips.ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        reading = ptk.MaReading(path)
        nodes = reading.nodes
        uid = next(uid for uid, held in nodes.nodes.items() if held.node.name == "c_Ctrl_HipsEffector")
        keyed = nodes.curves().get(uid) or {}
        values = nodes.values
        effector = values.scene.find("c_Ctrl_HipsEffector")[0]
        for name, plug in (("reachTranslation", "reachTranslation"), ("reachRotation", "reachRotation"), ("stiffness", "stiffness")):
            with self.subTest(name=name):
                self.assertIn(name, keyed)
                curve = keyed[name][0].curve
                for frame in (1.0, 12.0, 24.0):
                    values.go(frame)
                    self.assertAlmostEqual(curve.evaluate(frame), values.number(effector, plug), places=5)
        # The bridge keys them from the hand-off's shot channels, read by the same rule.
        shots = reading.manifest().get(ptk.HandoffManifest.SHOTS) or {}
        channels = (shots.get(ptk.ShotTransfer.CHANNELS_KEY) or {}).get("c_Ctrl_HipsEffector") or {}
        self.assertEqual(sorted(channels), ["reachRotation", "reachTranslation", "stiffness"])

    def test_an_effectors_reach_a_control_sets_stays_live(self):
        """An IK/FK switch of a person's own, a control's attribute wired into an effector's
        reach, is a record that says both by name: it landed as keys on every frame, and
        nothing said so. Added: 2026-12-22"""
        reading = self.reading()
        scene = reading.nodes.values.scene
        dial, effector = scene.make("transform", "dial"), scene.find("c_Ctrl_LeftAnkleEffector")[0]
        scene.give(dial, "ikfk", 0.25)
        scene.wire(dial, "ikfk", effector, "rt")
        path = os.path.join(self._folder.name, "reach_by_a_control.ma")
        scene.write(path)
        reading = self.reading(path)
        graph = reading.graph()
        (wire,) = [record for record in graph["records"] if record["shape"] == "channel"]
        self.assertTrue(wire["target"].endswith("/c_Ctrl_LeftAnkleEffector.reachTranslation"), wire)
        self.assertEqual((wire["op"], [source["plug"] for source in wire["sources"]]), ("linear", ["/dial.ikfk"]))
        nodes = reading.nodes
        uid = next(uid for uid, held in nodes.nodes.items() if held.node.name == "c_Ctrl_LeftAnkleEffector")
        self.assertEqual(nodes.notes(uid)["reachTranslation"], 0.25)

    # ------------------------------------------------------------------ the record
    def character(self, path=None):
        """The rig graph of the fixture (the walk, or the file at *path*), its one character
        record, and ``{id: path}``."""
        graph = self.reading(path).graph()
        found = [record for record in graph["records"] if record["op"] == "character"]
        self.assertEqual(len(found), 1, [r["op"] for r in graph["records"]])
        return graph, found[0], {node["id"]: node.get("path", "") for node in graph["nodes"]}

    def test_a_character_is_read_as_one_record_of_its_roles(self):
        """A HumanIK character crosses as one ``transform/character`` record: the joints it
        moves (its target, each with the word HumanIK names its role with), each role's
        control and effector (its sources), and the character's name; what the scene holds
        of it (its frames, each effector's reach) is read of the scene each way, never
        restated (humanik_design.md 10). Added: 2026-12-20"""
        graph, record, paths = self.character()
        self.assertEqual((record["shape"], record["params"]["name"]), ("transform", "c"))
        target = record["target"]
        parts = {"joint": {part: paths[i].rpartition("|")[2] for part, i in zip(target["parts"], target["chain"])}}
        self.assertEqual(target["channels"], ["translate", "rotate", "scale"])
        for source in record["sources"]:
            parts.setdefault(source["role"], {})[source["part"]] = paths[source["id"]].rpartition("|")[2]
        self.assertEqual(parts["joint"]["Hips"], "c_Hips")
        self.assertEqual(parts["joint"]["HipsTranslation"], "c_HipsTranslation")
        self.assertEqual(parts["control"]["LeftForeArm"], "c_Ctrl_LeftForeArm")
        self.assertEqual(parts["effector"]["LeftAnkleEffector"], "c_Ctrl_LeftAnkleEffector")
        self.assertEqual(parts["joint"]["Reference"], "c_Reference")  # named, never moved: a source
        self.assertNotIn("Reference", target["parts"])
        self.assertEqual({role: len(held) for role, held in parts.items()}, {"joint": 64, "control": 63, "effector": 28})
        self.assertIs(record["params"]["keying"], False)

    def test_a_character_reads_every_node_of_its_network(self):
        """Every node of HumanIK's network is in the record's provenance, and none is
        read as a driver the graph has no word for. Added: 2026-12-20"""
        graph, record, _paths = self.character()
        self.assertFalse([r for r in graph["records"] if r["shape"] == "opaque"], "a HumanIK node read as opaque")
        told = {entry.partition(":")[0] for entry in record["provenance"]}
        self.assertLessEqual({"HIKCharacterNode", "HIKSolverNode", "HIKState2SK", "HIKFK2State", "HIKEffector2State", "HIKProperty2State"}, told)
        self.assertEqual(ptk.RigGraph.from_dict(graph).coverage()["unaccounted"], 0)
        self.assertEqual(ptk.RigGraph.from_dict(graph).problems(), [])

    def test_a_character_is_wired_as_humanik_wires_its_roles(self):
        """The fixture's network is the shipped one (harvested from Maya's own commands)
        restricted to the fixture's roles: its nodes, what each holds, what HumanIK sets on
        each member and every wire, so a file that states a character can be written from
        the record's roles alone. Added: 2026-12-20"""
        held = ptk.MaHumanIk.network_of(ptk.MaText.load(self.path))
        made = ptk.MaHumanIk.network(held["members"], keying=False)
        self.assertEqual(len(held["members"]), 64 + 63 + 28)
        self.assertEqual(sorted((n["type"], n["said"]) for n in held["nodes"]), sorted((n["type"], n["said"]) for n in made["nodes"]))
        self.assertEqual(held["members"], made["members"])
        self.assertEqual(sorted(map(tuple, held["wires"])), sorted(map(tuple, made["wires"])))

    @staticmethod
    def unmade(reading):
        """``(the scene of *reading* with its character's network taken out, its evaluation)``:
        the joints hold the pose the solve gives them, as a file the other app wrote does
        (Maya saves no value for a plug something drives)."""
        solved = reading.nodes.values  # a turn in radians, the file's in degrees
        scene = solved.scene
        posed = {
            joint: {plug: math.degrees(solved.get(joint, plug)) if plug.startswith("rotate") else solved.get(joint, plug) for plug in (f"{what}{axis}" for what in ("translate", "rotate", "scale") for axis in "XYZ")}
            for joint in {scene.nodes[end]: None for ends in next(n for n in scene.nodes.values() if n.type == "HIKState2SK").outs.values() for end, _plug in ends}
        }
        scene.drop(*[node.id for node in scene.nodes.values() if node.type.startswith("HIK") or node.type == "keyingGroup"])
        for joint, plugs in posed.items():
            for plug, value in plugs.items():
                scene.put(joint, plug, value)
        values = ptk.MaEval(scene)
        values.go(1.0)
        return scene, values

    def test_a_character_is_built_again_from_its_record(self):
        """With its network taken out, the record makes it again as HumanIK's commands make
        one: the same nodes, what HumanIK says of each member, every wire; and it solves
        the walk where Maya solves it. Added: 2026-12-20"""
        graph, record, _paths = self.character()
        reading = self.reading()
        before = ptk.MaHumanIk.network_of(reading.nodes.values.scene)
        scene, values = self.unmade(reading)
        builder = ptk.MaRigBuilder(scene, values)
        said = builder.build({**graph, "records": [record]}, [node for node in scene.nodes.values() if scene.is_a(node, "transform")])
        self.assertEqual(said["built"], [record["id"]], said["report"])
        after = ptk.MaHumanIk.network_of(scene)
        self.assertEqual(sorted((n["type"], n["said"]) for n in after["nodes"]), sorted((n["type"], n["said"]) for n in before["nodes"]))
        self.assertEqual(after["members"], before["members"])
        self.assertEqual(sorted(map(tuple, after["wires"])), sorted(map(tuple, before["wires"])))
        for frame, joints in self.truth.items():
            values.go(float(frame))
            for name, held in joints.items():
                with self.subTest(frame=frame, joint=name):
                    cm, deg = self.apart(values.world(scene.find(name)[0]), held)
                    self.assertLess(cm, 0.05)
                    self.assertLess(deg, 0.1)

    def test_a_characters_keying_groups_list_their_controls_by_number(self):
        """The places of a keying group's controls count, so Maya refuses a wire into its next
        one unnamed (``-na``): a character written back held empty groups. Added: 2026-12-22"""
        graph, record, _paths = self.character()
        scene, values = self.unmade(self.reading())
        keyed = {**record, "params": {**record["params"], "keying": True}}
        said = ptk.MaRigBuilder(scene, values).build({**graph, "records": [keyed]}, [node for node in scene.nodes.values() if scene.is_a(node, "transform")])
        self.assertEqual(said["built"], [record["id"]], said["report"])
        groups = [node for node in scene.nodes.values() if node.type == "keyingGroup"]
        self.assertTrue(groups)
        listed = 0
        for group in groups:
            wires = [wire for wire in scene.wires if wire.target[-1] == group.id and wire.into.startswith("act")]
            self.assertEqual([(wire.into, wire.words) for wire in wires], [(f"act[{n}]", "") for n in range(len(wires))], group.name)
            listed += len(wires)
        self.assertGreater(listed, len(groups))

    def test_what_a_character_wires_into_its_controls_is_no_setting_of_theirs(self):
        """HumanIK turns each control's aligned pose on by a wire of its own. Read as a setting
        a rig works out, it was written back as off, and Maya left every control where it
        was saved until something moved it. Added: 2026-12-22"""
        nodes = self.reading().nodes
        held = [uid for uid, placed in nodes.nodes.items() if placed.node.type in ptk.MaHumanIk.ALIGNED]
        self.assertGreater(len(held), 80)
        self.assertEqual({name for uid in held for name in nodes.notes(uid) if "GX" in name}, set())

    def test_a_character_that_does_not_hold_leaves_the_file_as_it_was(self):
        """A character built and taken back (one whose solve stands off) leaves no node, no
        attribute or flag on a member, no ``requires`` and no wire of its own; the keys it
        took the place of play again. Added: 2026-12-20"""
        reading = self.reading()
        graph, record, _paths = self.character()
        scene = reading.nodes.values.scene
        scene.drop(*[node.id for node in scene.nodes.values() if node.type.startswith("HIK") or node.type == "keyingGroup"])
        scene.head[:] = [line for line in scene.head if '"mayaHIK"' not in line]
        hips = scene.find("c_Ctrl_Hips")[0]
        hips.added.pop("ControlSet", None)
        hips.text[:] = [line for line in hips.text if '"ControlSet"' not in line]
        was = {node.id: (list(node.text), dict(node.added), {k: dict(v) for k, v in node.flags.items()}) for node in scene.nodes.values()}
        wires, head = list(scene.wires), list(scene.head)
        builder = ptk.MaRigBuilder(scene)
        rig = ptk.RigGraph.from_dict({**graph, "records": [record]})
        builder._reset(rig.source)
        builder._index([node for node in scene.nodes.values() if scene.is_a(node, "transform")])
        builder._of(record["id"])
        builder._build_character(rig.record(record["id"]), dict(record["params"]))
        self.assertIn("ControlSet", hips.added)
        self.assertIn('"mayaHIK"', "".join(scene.stated()))
        builder.remove(record["id"])
        self.assertEqual({uid: (list(n.text), dict(n.added), {k: dict(v) for k, v in n.flags.items()}) for uid, n in scene.nodes.items()}, was)
        self.assertEqual((scene.wires, scene.head), (wires, head))
        self.assertNotIn('"mayaHIK"', "".join(scene.stated()))

    def test_a_character_carries_the_solver_settings_its_file_sets(self):
        """What the file sets on the character's properties rides the record: the knee
        roll, the feet's and hands' sizes. Added: 2026-12-20"""
        _graph, record, _paths = self.character()
        settings = record["params"]["settings"]
        self.assertAlmostEqual(settings["leftKneeRoll"], 0.6, places=6)
        self.assertAlmostEqual(settings["FootBottomToAnkle"], 8.1503963469999974, places=9)
        self.assertNotIn("OutputPropertySetState", settings)

    def test_a_character_carries_its_definition_as_humanik_states_it(self):
        """The stance HumanIK took the character in is its own fact, apart from the
        skeleton's rest (a knee 0.0115 cm off it in this file): it rides the record as the
        character node states it, its limits and its lock too. Added: 2026-12-20"""
        _graph, record, _paths = self.character()
        definition = record["params"]["definition"]
        self.assertEqual(definition["HipsTy"], 100.0)
        self.assertAlmostEqual(definition["LeftLegTy"], 48.8513546, places=7)
        self.assertEqual((definition["ReferenceMinRLimitx"], definition["InputCharacterizationLock"]), (-45.0, True))
        self.assertEqual(len(definition), 1017)

    def test_a_reaching_part_crosses_as_its_solves_program(self):
        """2026-12-20 (humanik_design.md 11, 2 d): the hips and each limb whose effector
        reaches, whole or part way, cross with their character as the program of its solve
        (``MaHumanIkHips``, ``MaHumanIkLimb``), so an app with no HumanIK moves them live:
        their inputs, read off the file at a frame, give their joints' channels as HumanIK
        solves them. So do the hinges (``MaHumanIkHinges``): each elbow no effector moves,
        and each hand's fingers; and each chain's end that turns toward its effector, with
        its carriers (``MaHumanIkEnd``, named for its effector: the head on three neck joints,
        the toes, a shoulder its clavicle aims): each writes the joints its reaches turn alone. A limb
        is one program whichever of its effectors reach (a shoulder's or a hip's turn, a knee's or an
        elbow's, every one at once)."""
        _graph, record, paths = self.character()
        solves = {solve["part"]: solve for solve in record["params"]["solves"]}
        # the hips first, then the limbs that reach (the walk's arms reach nothing), then the hinges
        self.assertEqual(list(solves), ["Hips", "LeftUpLeg", "RightUpLeg", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"])
        def joint_of(plug):
            return paths[plug.rpartition(".")[0].rpartition(".")[0]].rpartition("|")[2]
        self.assertEqual([joint_of(plug) for plug in solves["LeftUpLeg"]["writes"]], ["c_LeftUpLeg"] * 3 + ["c_LeftLeg"] * 3 + ["c_LeftFoot"] * 3)
        self.assertEqual([joint_of(plug) for plug in solves["Hips"]["writes"]], ["c_HipsTranslation"] * 3 + ["c_Hips"] * 3 + ["c_Spine"] * 3)
        self.crosses(None, solves, paths)
        for name, part, joints in (
            ("humanik_necks", "HeadEffector", ["c_Neck", "c_Neck1", "c_Neck2", "c_Head"]),
            ("humanik_toes", "LeftFootEffector", ["c_LeftToeBase"]),
            ("humanik_shoulders", "LeftShoulderEffector", ["c_LeftShoulder"]),
            ("humanik_shoulders", "LeftArm", ["c_LeftArm", "c_LeftForeArm", "c_LeftHand"]),
            ("humanik_shoulders_wrists", "RightShoulderEffector", ["c_RightShoulder"]),
            ("humanik_hips_sides", "LeftUpLeg", ["c_LeftUpLeg", "c_LeftLeg", "c_LeftFoot"]),
            ("humanik_knees_elbows", "RightUpLeg", ["c_RightUpLeg", "c_RightLeg", "c_RightFoot"]),
            ("humanik_knees_elbows", "LeftArm", ["c_LeftArm", "c_LeftForeArm", "c_LeftHand"]),
            ("humanik_limbs", "LeftUpLeg", ["c_LeftUpLeg", "c_LeftLeg", "c_LeftFoot"]),
            ("humanik_limbs", "RightUpLeg", ["c_RightUpLeg", "c_RightLeg", "c_RightFoot"]),
            ("humanik_limbs", "LeftArm", ["c_LeftArm", "c_LeftForeArm", "c_LeftHand"]),
            ("humanik_limbs", "RightArm", ["c_RightArm", "c_RightForeArm", "c_RightHand"]),
            ("humanik_limbs", "RightFootEffector", ["c_RightToeBase"]),
            ("humanik_chest", "Spine", ["c_Spine", "c_Spine1", "c_Spine2", "c_Spine3"]),
        ):
            path = self.fixture(name)
            _graph, record, paths = self.character(path)
            solves = {solve["part"]: solve for solve in record["params"]["solves"]}
            with self.subTest(file=name):
                written = [plug for solve in record["params"]["solves"] for plug in solve["writes"]]
                self.assertEqual(len(written), len(set(written)))  # one program per channel
                self.assertIn(part, solves)
                self.assertEqual([joint_of(plug) for plug in solves[part]["writes"]][::3], joints)
            self.crosses(path, {part: solves[part]}, paths, frames=(6.0, 13.0) if part == "Spine" else (6.0, 12.0))

    def test_a_slot_of_a_vector_a_program_reads_says_which(self):
        """An effector's ``pivotOffsetX`` is slot 0 of its ``pivotOffset``, which lands
        whole (one vector): the graph states each plug a program reads, and of a slot, the
        vector and its place (``of``, ``at``), so a host reads the slot where it landed
        (measured: a host that read the slot's own name read 0 for a keyed pivot). Added: 2026-12-20"""
        graph, record, _paths = self.character(self.fixture("humanik_shoulders"))
        nodes = {node["id"]: node for node in graph["nodes"]}
        solve = next(s for s in record["params"]["solves"] if s["part"] == "LeftShoulderEffector")
        pivots = [s["plug"] for s in solve["sources"] if s.get("plug", "").rpartition(".")[2].startswith("pivotOffset")]
        self.assertEqual([plug.rpartition(".")[2] for plug in pivots], ["pivotOffsetX", "pivotOffsetY", "pivotOffsetZ"])
        for at, plug in enumerate(pivots):
            node_id, _dot, attr = plug.rpartition(".")
            entry = nodes[node_id].get("attrs", {}).get(attr, {})
            self.assertEqual((entry.get("of"), entry.get("at")), ("pivotOffset", at), plug)
        reach = nodes[pivots[0].rpartition(".")[0]]["attrs"].get("reachTranslation", {})
        self.assertNotIn("of", reach)  # a number of its own is no slot

    def crosses(self, path, solves, paths, frames=(6.0, 12.0)):
        """Each of *solves*, its inputs read off the file at *path* (the walk where None) at
        *frames*, gives its joints' channels as HumanIK solves them."""
        def joint_of(plug):
            return paths[plug.rpartition(".")[0].rpartition(".")[0]].rpartition("|")[2]
        values = self.reading(path).nodes.values
        def node(node_id):
            return values.scene.find(paths[node_id].rpartition("|")[2])[0]
        skeleton = next(n for n in values.scene.nodes.values() if n.type == "HIKState2SK")
        for (part, solve), frame in ((pair, frame) for pair in solves.items() for frame in frames):
            self.assertEqual(ptk.RigProgram.validate(solve["program"], solve["tables"]), [])
            values.go(frame)
            feed = {}
            for source in solve["sources"]:
                k = int(source["role"][1:])
                if source.get("measure") != "place":
                    node_id, _dot, plug = source["plug"].partition(".")
                    feed[k] = values.number(node(node_id), plug)
                    continue
                m = values.world(node(source["id"]))
                if "space" in source:
                    m = ptk.MaMatrix.mul(m, ptk.MaMatrix.inverse(values.world(node(source["space"]))))
                part = source["part"]
                q = ptk.MaMatrix.quaternion(ptk.MaHumanIk._whole(m))
                feed[k] = q["xyzw".index(part[1])] if part[0] == "q" else math.hypot(*m[:3]) if part == "sx" else m[12 + "xyz".index(part[1])]
            got = ptk.RigProgram.run(solve["program"], feed, tables=solve["tables"])
            solved = ptk.MaHumanIk.of(values, skeleton)
            for k, plug in enumerate(solve["writes"]):
                role, turn = joint_of(plug)[2:], ".rotate." in plug
                said = solved[f"{role}{'R' if turn else 'T'}{plug[-1]}"]
                with self.subTest(part=part, frame=frame, plug=plug):
                    # the feed's joints stand at their bones, the reference's at their
                    # controls, which the file holds up to 1e-6 cm apart
                    self.assertAlmostEqual(got[k], math.degrees(said) if turn else said, delta=2e-4)

    def test_each_joint_is_driven_as_far_as_its_solve_is_measured(self):
        """2026-12-20 (humanik_design.md 10): a joint copies its control where no effector it
        reaches with moves it, the hips ride their effector where it reaches whole on every
        frame, a limb is
        solved by its program where any effector that turns it reaches, whole or in part (its end's
        or its middle's, by place or by turn, its upper's by turn, a hip's place moving nothing, a toe's
        by place: humanik_design.md 2 b', c, h), a chain's
        end and its carriers by theirs where its effector reaches (the head, by place over one
        neck joint; a toe by turn; a clavicle aiming the shoulder below it), a knee or an elbow
        whose limb does not reach and each digit's hinged joint by its hinge's
        (``MaHumanIkHinges``), the spine by its program where the chest reaches by turn while the
        hips hold (``MaHumanIkSpine``: humanik_design.md 2 g''''), its origin's place moving nothing,
        and anything else plays the solve: a leg whose toe reaches part way by
        place while its knee reaches by place, a spine whose chest's end reaches by place or
        part way, every joint where the chest reaches while the hips give way, an
        effector pulls or one with no measured rule reaches."""
        _graph, record, _paths = self.character()
        roles = record["target"]["parts"]
        controlled = [s["part"] for s in record["sources"] if s["role"] == "control"]
        still, whole = [(0.0, 0.0, 0.0)], [(1.0, 1.0, 0.0)]
        walk = {"HipsEffector": whole, "LeftAnkleEffector": whole, "RightAnkleEffector": whole, "LeftWristEffector": still}
        how = ptk.MaHumanIk.driven_by(roles, controlled, walk)
        self.assertEqual(set(how), set(roles))
        self.assertEqual({how[r] for r in ("Hips", "HipsTranslation", "Spine")}, {"program"})
        self.assertEqual({how[r] for r in ("LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot")}, {"program"})
        on_off = ptk.MaHumanIk.driven_by(roles, controlled, {"LeftWristEffector": [(0.0, 0.0, 0.0), (1.0, 0.4, 0.0)]})
        self.assertEqual({on_off[r] for r in ("LeftArm", "LeftForeArm", "LeftHand")}, {"program"})
        for steps in ([(0.5, 1.0, 0.0)], [(0.0, 1.0, 0.0)], [(0.3, 0.6, 0.0)]):  # in part; a turn alone; both
            with self.subTest(steps=steps):
                held = ptk.MaHumanIk.driven_by(roles, controlled, {"LeftWristEffector": steps})
                self.assertEqual({held[r] for r in ("LeftArm", "LeftForeArm", "LeftHand")}, {"program"})
                self.assertEqual(held["LeftHandIndex1"], "control")
        self.assertEqual({how[r] for r in ("Spine1", "Head", "LeftArm", "LeftHand", "LeftToeBase", "LeftHandIndex1", "LeftHandIndex3")}, {"control"})
        self.assertEqual({how[r] for r in ("LeftForeArm", "RightForeArm", "LeftHandIndex2")}, {"program"})
        free = ptk.MaHumanIk.driven_by(roles, controlled, {})
        self.assertEqual((free["Hips"], free["HipsTranslation"], free["LeftUpLeg"], free["LeftLeg"]), ("control", "control", "control", "program"))
        part = ptk.MaHumanIk.driven_by(roles, controlled, {"HipsEffector": [(1.0, 1.0, 0.0), (0.5, 0.2, 0.0)]})
        self.assertEqual((part["Hips"], part["HipsTranslation"], part["Spine"], part["Spine1"]), ("program", "program", "program", "control"))
        # A pull drags the body where its effector reaches by place, the hips' never alone.
        for name, step in (("HipsEffector", (1.0, 1.0)), ("LeftWristEffector", (0.0, 1.0)), ("LeftWristEffector", (0.0, 0.0)), ("ChestEndEffector", (0.0, 0.0))):
            with self.subTest(pulls=name, step=step):
                self.assertEqual(*(ptk.MaHumanIk.driven_by(roles, controlled, {name: [(*step, pull)]}) for pull in (0.5, 0.0)))
        for reaching in ({"LeftWristEffector": [(1.0, 1.0, 0.25)]}, {"ChestEndEffector": [(0.0, 1.0, 0.0)]}):
            with self.subTest(reaching=reaching):
                self.assertEqual(set(ptk.MaHumanIk.driven_by(roles, controlled, reaching).values()), {"solve"})
        head = ptk.MaHumanIk.driven_by(roles, controlled, {"HeadEffector": [(0.0, 0.0, 0.0), (0.4, 0.7, 0.0)]})
        self.assertEqual((head["Neck"], head["Head"], head["Spine2"], head["LeftArm"]), ("program", "program", "control", "control"))
        necks = [*roles, "Neck1", "Neck2"]
        for steps, word in (([(0.0, 0.7, 0.0)], "program"), ([(0.3, 0.7, 0.0)], "solve")):  # by place over three: not measured
            with self.subTest(steps=steps):
                three = ptk.MaHumanIk.driven_by(necks, [*controlled, "Neck1", "Neck2"], {"HeadEffector": steps})
                self.assertEqual({three[r] for r in ("Neck", "Neck1", "Neck2", "Head")}, {word})
                self.assertEqual((three["Spine2"], three["LeftArm"]), ("control", "control"))
        toe = ptk.MaHumanIk.driven_by(roles, controlled, {"LeftFootEffector": [(0.0, 0.6, 0.0)]})
        self.assertEqual((toe["LeftToeBase"], toe["LeftFoot"], toe["LeftUpLeg"]), ("program", "control", "control"))
        placed = ptk.MaHumanIk.driven_by(roles, controlled, {"LeftFootEffector": [(0.5, 0.6, 0.0)]})  # by place: the leg reaches too
        self.assertEqual({placed[r] for r in ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase")}, {"program"})
        self.assertEqual((placed["RightToeBase"], placed["Hips"]), ("control", "control"))
        arm, leg = ("LeftArm", "LeftForeArm", "LeftHand"), ("LeftUpLeg", "LeftLeg", "LeftFoot")
        for reaching, expect in (  # humanik_design.md 2 h: each alone, and together
            ({"LeftShoulderEffector": [(0.6, 0.0, 0.0)]}, {"LeftShoulder": "program", "LeftArm": "control", "RightShoulder": "control"}),
            ({"LeftShoulderEffector": [(0.0, 0.6, 0.0)]}, {"LeftShoulder": "control", "LeftArm": "program", "LeftForeArm": "program"}),
            ({"LeftShoulderEffector": [(0.6, 0.0, 0.0)], "LeftWristEffector": whole}, {"LeftShoulder": "program", **dict.fromkeys(arm, "program")}),
            ({"LeftShoulderEffector": [(0.0, 0.6, 0.0)], "LeftWristEffector": whole}, {"LeftShoulder": "control", **dict.fromkeys(arm, "program")}),
            ({"LeftElbowEffector": [(0.7, 0.0, 0.0)]}, {**dict.fromkeys(arm, "program"), "LeftShoulder": "control"}),
            ({"LeftElbowEffector": [(0.0, 0.5, 0.0)]}, dict.fromkeys(arm, "program")),
            ({"LeftElbowEffector": [(0.7, 0.0, 0.0)], "LeftWristEffector": whole}, dict.fromkeys(arm, "program")),
            ({"LeftKneeEffector": [(0.7, 0.0, 0.0)]}, {**dict.fromkeys(leg, "program"), "LeftToeBase": "control", "Hips": "control"}),
            ({"LeftKneeEffector": [(0.0, 0.5, 0.0)]}, dict.fromkeys(leg, "program")),
            ({"LeftKneeEffector": [(0.7, 0.0, 0.0)], "LeftAnkleEffector": whole}, dict.fromkeys(leg, "program")),
            ({"LeftHipEffector": [(0.8, 0.0, 0.0)]}, {"LeftUpLeg": "control", "LeftLeg": "program", "Hips": "control"}),
            ({"LeftHipEffector": [(0.0, 0.8, 0.0)]}, dict.fromkeys(leg, "program")),
            ({"LeftHipEffector": [(0.0, 0.8, 0.0)], "LeftAnkleEffector": whole}, dict.fromkeys(leg, "program")),
            ({"LeftFootEffector": [(0.0, 0.6, 0.0)], "LeftAnkleEffector": whole}, {**dict.fromkeys(leg, "program"), "LeftToeBase": "program"}),
            ({"LeftFootEffector": [(1.0, 0.0, 0.0), (0.0, 0.0, 0.0)], "LeftKneeEffector": whole}, {**dict.fromkeys(leg, "program"), "LeftToeBase": "control"}),
            ({"LeftFootEffector": [(0.5, 0.6, 0.0)], "LeftKneeEffector": whole}, {**dict.fromkeys(leg, "solve"), "LeftToeBase": "program", "RightLeg": "program"}),
        ):
            with self.subTest(reaching=reaching):
                got = ptk.MaHumanIk.driven_by(roles, controlled, reaching)
                self.assertEqual({role: got[role] for role in expect}, expect)
        spine = ("Spine", "Spine1", "Spine2")
        rides, live = {"Spine": "program", "Spine1": "control", "Spine2": "control"}, {"LeftArm": "control", "LeftUpLeg": "program", "Head": "control"}
        for reaching, expect in (  # humanik_design.md 2 g'''': the hips holding, or giving way
            ({"ChestOriginEffector": [(0.0, 0.4, 0.0), (0.0, 1.0, 0.0)]}, {**rides, **live, "Hips": "program"}),
            ({"ChestOriginEffector": [(0.7, 0.0, 0.0)]}, {**rides, **live}),  # by place: nothing, the hips' own body
            ({"ChestOriginEffector": [(0.7, 0.0, 0.0)], "HipsEffector": still}, {**dict.fromkeys(spine, "control"), "Hips": "control"}),
            ({"ChestOriginEffector": [(0.0, 0.4, 0.0)], "HipsEffector": [(0.3, 1.0, 0.0)]}, {**rides, **live}),
            ({"ChestOriginEffector": [(0.0, 0.4, 0.0)], "HipsEffector": [(1.0, 0.9, 0.0)]}, {role: "solve" for role in roles}),
            ({"ChestEndEffector": [(0.0, 1.0, 0.0), (0.0, 0.0, 0.0)]}, {**dict.fromkeys(spine, "program"), **live}),
            ({"ChestEndEffector": [(0.0, 1.0, 0.0)], "ChestOriginEffector": [(0.2, 0.6, 0.0)]}, {**dict.fromkeys(spine, "program"), **live}),
            ({"ChestEndEffector": [(0.0, 0.6, 0.0)]}, {**dict.fromkeys(spine, "solve"), **live, "Hips": "program"}),
            ({"ChestEndEffector": [(1.0, 1.0, 0.0)]}, {**dict.fromkeys(spine, "solve"), **live, "Hips": "program"}),
            ({"ChestEndEffector": [(1.0, 1.0, 0.0)], "HipsEffector": [(0.5, 1.0, 0.0)]}, {role: "solve" for role in roles}),
        ):
            with self.subTest(reaching=reaching):
                got = ptk.MaHumanIk.driven_by(roles, controlled, {**walk, **reaching})
                self.assertEqual({role: got[role] for role in expect}, expect)
        uncontrolled = ptk.MaHumanIk.driven_by(roles, [r for r in controlled if r != "Neck"], {})
        self.assertEqual((uncontrolled["Neck"], uncontrolled["Head"]), ("solve", "control"))

if __name__ == "__main__":
    unittest.main()

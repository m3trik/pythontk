# !/usr/bin/python
# coding=utf-8
"""A transform's limits (``MaEval.limits``) hold its channels, and what reads them, as Maya
holds them: keyed, wired, constrained and solved, over scenes Maya wrote with where it stands
each node (``fixtures/ma_limits``, and ``ma_limits_ik``: IK chains whose joints are limited)."""

import gzip
import json
import math
import os
import tempfile
import unittest

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_nodes import MaNodes
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_unread import MaUnread

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def opened(name):
    """``(the scene, {frame: {node: its world matrix}})`` of the fixture *name*."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, f"{name}.ma")
        with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        scene = ptk.MaText.load(path)
    with gzip.open(os.path.join(FIXTURES, f"{name}.json.gz"), "rt", encoding="utf-8") as held:
        return scene, {int(frame): nodes for frame, nodes in json.load(held).items() if frame.isdigit()}


class TestLimits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene, cls.truth = opened("ma_limits")
        cls.values = ptk.MaEval(cls.scene)

    def node(self, name):
        return self.scene.find(name)[0]

    def off(self, values, scene, truth, by=1e-2):
        """The nodes that stand off Maya's by over *by*: any number of a world matrix."""
        out = {}
        for frame, nodes in truth.items():
            values.go(float(frame))
            for name, said in nodes.items():
                apart = ptk.RigVerify.worst(abs(a - b) for a, b in zip(values.world(scene.find(name)[0]), said))
                if apart > by:
                    out[name] = max(out.get(name, 0.0), round(apart, 4))
        return out

    def test_each_channel_is_held_as_maya_holds_it(self):
        self.assertEqual(self.off(self.values, self.scene, self.truth), {})

    def test_a_property_named_nearly_as_a_channel_is_held_by_no_limit(self):
        """Bug, fixed 2026-12-30: ``scale_``, what another app's property *scale* is called here, was
        taken for a channel of the scale, and nothing that read it could be written."""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "near.ma")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write('''//Maya ASCII 2025 scene
requires maya "2025";
createNode transform -n "near";
	addAttr -ci true -k true -sn "scale_" -ln "scale_" -at "double";
	addAttr -ci true -k true -sn "rotate_" -ln "rotate_" -at "double";
	setAttr -k on ".scale_" 3;
	setAttr -k on ".rotate_" 7;
	setAttr ".msxl" 2;
	setAttr ".msxe" yes;
createNode transform -n "reads";
connectAttr "near.scale_" "reads.tx";
connectAttr "near.rotate_" "reads.ty";
''')
            scene = ptk.MaText.load(path)
        values, node = ptk.MaEval(scene), scene.find("reads")[0]
        self.assertEqual([values.number(node, f"translate{axis}") for axis in "XY"], [3.0, 7.0])

    def test_an_ik_folds_within_its_joints_limits(self):
        """The joints a limit does not stop go on until the chain reaches. Bugs, fixed 2026-12-24:
        ``skew2``, limited on axes off its bend, stood up to 90 degrees off."""
        scene, truth = opened("ma_limits_ik")
        self.assertEqual(self.off(ptk.MaEval(scene), scene, truth), {})

    def test_a_chain_past_its_rest_bends_as_maya_s_search_bends_it(self):
        """Bug, fixed 2026-12-24: a chain of joints turned any way, folded past the first of its
        bends, opened past its rest, or held by limits, stood up to 6 cm off. ``knee``, ``bound``,
        ``long``, ``heldopen`` and ``shared`` fold on past where Maya's search, which stops a
        little short of each bend, has added up a tenth."""
        scene, truth = opened("ma_deep_folds")
        self.assertEqual(self.off(ptk.MaEval(scene), scene, truth, by=0.11), {})
        near = {name for name in truth[1] if name.split("_")[0] in ("open", "wide", "single", "held")}
        exact = {frame: {name: said for name, said in nodes.items() if name in near} for frame, nodes in truth.items()}
        self.assertEqual(self.off(ptk.MaEval(scene), scene, exact), {})

    def test_a_first_joint_held_by_its_limits_leaves_the_others_bent(self):
        """Measured in Maya 2025: the first joint turns in the search as the others do, so one that is limited
        or keeps an axis stops short, and the others settle more bent than the reach asks. Bug, fixed
        2026-12-25: they opened as if it were free, up to 2.8 cm off."""
        scene, truth = opened("ma_first_limits")
        self.assertEqual(self.off(ptk.MaEval(scene), scene, truth), {})

    def test_a_chain_s_solver_goes_by_the_one_wired_before_it(self):
        """Measured in Maya 2025 with the handles of ``ma_deep_folds`` wired in another order, up to
        0.3 cm elsewhere: the chain before is the one whose last wire is made before this one's,
        whichever handle is made first. Bug, fixed 2026-12-24: it was the one made before."""
        scene, _truth = opened("ma_deep_folds")

        def scales():
            values = ptk.MaEval(scene)
            chains = {solve.handle.name[:-3]: solve for solve in ptk.MaIk.chains(values).values()}
            return {name: solve.scale * solve._longest() for name, solve in chains.items()}, {name: solve._longest() for name, solve in chains.items()}

        said, longest = scales()
        self.assertAlmostEqual(said["open"], longest["knee"])
        for name in ("bound", "held", "heldopen", "knee", "long", "open", "shared", "wide"):
            solver, handle = scene.find("ikRPsolver")[0], scene.find(f"{name}_ik")[0]
            self.assertTrue(scene.part((solver, "msg"), (handle, "hsv")))
            scene.wire(solver, "msg", handle, "hsv")
        said, _longest = scales()
        for name, before in (("open", "long"), ("shared", "open"), ("heldopen", "held")):
            self.assertAlmostEqual(said[name], longest[before], msg=name)
        # Bug, fixed 2026-12-25: one whose bones a size stretches was told by whichever frame was asked first.
        keys = scene.make("animCurveTU", "grows")
        scene.wire(keys, "o", next(node for node in scene.nodes.values() if node.name.startswith("open") and node.type == "joint" and scene.nodes[node.parents[0]].type == "joint"), "sx")
        self.assertEqual({name: solve.scale for name, solve in ((s.handle.name[:-3], s) for s in ptk.MaIk.chains(ptk.MaEval(scene)).values()) if name == "open"}, {"open": 1.0})

    def test_a_chain_bent_another_way_than_maya_left_it_is_told_of(self):
        """2026-12-24: Maya's search strides past a bend of ``past`` where this one stops, and
        nothing said so. A pose older than its handle's place, or of a chain solved before
        another was set up, is none of it."""
        for name, told in (("ma_fold_past", ["past_ik"]), ("ma_deep_folds", []), ("ma_limits_ik", []), ("ma_ik_axes_held", []), ("ma_driven_pole", [])):
            with self.subTest(name):
                scene, _truth = opened(name)
                unread = MaUnread(scene, ptk.MaEval(scene))
                self.assertEqual(list(unread.bent()), told)
                unread.values.stand(1.0)  # a scene that plays is measured at a frame of its own: its turns are still those of the frame it was saved at
                self.assertEqual(list(unread.bent()), told)
                self.assertEqual(unread.values.frame, 1.0)
                self.assertEqual(sum("another way than Maya left it (up to 31%" in said for said in unread.sentences()), len(told))

    def test_a_fold_its_limits_stopped_ends(self):
        """A joint prefers angles a hair off its limited one (what a trip leaves): the fold went
        on about those, by nothing at all, without end."""
        scene, _truth = opened("ma_limits")
        joint = scene.find("solved_j1")[0]
        scene.put(joint, "preferredAngle", -2e-6, 5e-6, -1.5e-5, kind="double3")
        values = ptk.MaEval(scene)
        values.go(12.0)
        self.assertAlmostEqual(abs(values.three(joint, "rotate")[2]), math.radians(20.0), places=5)

    def test_a_joint_at_its_limit_turns_no_other_way(self):
        """A joint that prefers no turn but for a hair, and a limit a hair off its own, as
        single precision leaves them, bends to that limit and stands there: it went on about
        an axis of that hair's own, half way round, where the goal was still nearer."""
        scene, _truth = opened("ma_folds")
        joint = scene.find("one2_j1")[0]
        scene.put(joint, "preferredAngle", -3e-6, 6.6e-6, -4e-5, kind="double3")
        scene.put(joint, "minRotLimit", -360, -360, -24.99997, kind="double3")
        values = ptk.MaEval(scene)
        values.go(24.0)
        for turned, least in zip(values.three(joint, "rotate"), (0.0, 0.0, -24.99997)):
            self.assertAlmostEqual(math.degrees(turned), least, places=3)

    def test_an_axis_a_joint_keeps_from_its_ik_stays_its_own(self):
        """2026-12-23: a joint's axis that is switched off (``jointTypeX``) was turned by its IK
        as any other, up to 30 degrees off: the others go on until the chain reaches, and the
        first joint takes its own after."""
        for name in ("ma_ik_axes", "ma_ik_axes_held"):
            scene, truth = opened(name)
            self.assertEqual(self.off(ptk.MaEval(scene), scene, truth), {}, name)
        self.assertEqual(ptk.MaEval(scene).kept(scene.find("stiff_b")[0]), ("rotateX", "rotateY", "rotateZ"))
        self.assertEqual(ptk.MaEval(scene).kept(scene.find("stiff_a")[0]), ())

    def test_a_kept_axis_is_a_limit_of_one_value_in_a_record(self):
        scene, _truth = opened("ma_ik_axes_held")
        nodes = {node["id"].rsplit("/", 1)[-1]: node for node in MaRigReading(MaTextScene(scene)).graph()["nodes"]}
        limits = nodes["tilt_b"]["rest"]["limits"]
        self.assertEqual([limits[0], limits[2]], [None, None])
        self.assertTrue(all(abs(side - 10.0) < 1e-6 for side in limits[1]), limits)

    def test_of_two_joints_as_far_off_its_line_a_chain_bends_by_the_first(self):
        """Measured in Maya 2025: the first, and another by a billionth farther. Who holds the
        chain less finely says how near counts as as far."""
        ways, near = [(4.0, 1.0, 0.0), (4.0, -1.0, 0.0), (4.0, 1.0, 0.0)], [(4.0, 1.0, 0.0), (4.0, -1.0 - 1e-7, 0.0), (4.0, 1.0 + 1e-7, 0.0)]
        self.assertEqual([round(v, 6) for v in ptk.MaIk.hinge(ways)], [0.0, 0.0, -1.0])
        self.assertEqual([round(v, 6) for v in ptk.MaIk.hinge(near)], [0.0, 0.0, 1.0])
        self.assertEqual([round(v, 6) for v in ptk.MaIk.hinge(near, 1e-5)], [0.0, 0.0, -1.0])

    def test_a_side_that_is_off_is_none(self):
        limits = self.values.limits(self.node("root_t"))
        self.assertEqual(limits, {"translateX": (-2.0, 4.0), "translateY": (None, 5.0), "translateZ": (-1.0, None)})
        turn = self.values.limits(self.node("root_r"))["rotateX"]
        self.assertAlmostEqual(math.degrees(turn[0]), -45.0)

    def test_a_limits_switch_is_said_before_its_ends(self):
        """Maya puts no limit in force whose ends cross as it is told to, and keeps one whose ends cross after (measured in
        Maya 2025). Bug, fixed 2026-12-30: one written while keys had them cross was off in Maya."""
        text = ptk.MaText.new()
        node = text.make("transform", "held")
        for plug, value in (("minTransXLimit", 3.0), ("minTransXLimitEnable", True), ("maxTransXLimit", 1.0), ("maxTransXLimitEnable", True), ("translateX", 2.0), ("maxTransXLimit", 0.5)):
            text.put(node, plug, value)
        said = [statement.split('"')[1] for statement in node.text if "Limit" in statement]
        self.assertEqual(said, [".minTransXLimitEnable", ".maxTransXLimitEnable", ".minTransXLimit", ".maxTransXLimit"])
        self.assertEqual([ptk.MaEval(text).get(node, plug) for plug in ("minTransXLimit", "maxTransXLimit", "maxTransXLimitEnable")], [3.0, 0.5, True])

    def test_a_limit_in_force_is_said_and_its_switch_is_no_note(self):
        """The switch of one axis was a note of its own beside the limit it is part of."""
        said = self.values.settings(self.node("root_t"))
        self.assertIn("minTransLimit", said)
        self.assertNotIn("minScaleLimit", said)
        for name in ("minTransLimit", "minTransXLimit", "maxRotZLimitEnable", "minScaleLimitEnable"):
            self.assertTrue(self.values.LIMIT.match(name), name)


class TestPlayed(unittest.TestCase):
    """What a transform is held within, keyed, wired and read (``fixtures/ma_limits_played``): a
    bound, and what puts it in force, is a plug of its node like any other. Bug, fixed 2026-12-29:
    the graph named none, so each stood still as sent, and what read one came baked."""

    @classmethod
    def setUpClass(cls):
        cls.scene, cls.truth = opened("ma_limits_played")
        cls.graph = ptk.RigGraph.from_dict(MaRigReading(MaTextScene(cls.scene, ptk.MaEval(cls.scene))).graph())
        cls.set_by = {record.target: record for record in cls.graph.records if isinstance(record.target, str)}

    def test_each_plays_as_maya_plays_it(self):
        self.assertEqual(TestLimits.off(self, ptk.MaEval(self.scene), self.scene, self.truth), {})

    def test_a_bound_a_rig_sets_is_a_plug_of_its_node(self):
        for target, op, source in (
            ("/wired.limit.translate.x.most", "linear", "/ctl.translate.x"),
            ("/turn.limit.rotate.y.most", "linear", "/ctl.rotate.y"),
            ("/deep.limit.translate.z.most", "linear", "/ctl.translate.x"),
            ("/hip/knee.limit.rotate.y.most", "linear", "/ctl.bend"),
            ("/slow.limit.translate.x.most", "curve", "/ctl.open"),
            ("/wiredOn.limit.translate.x.most.on", "linear", "/ctl.on"),
        ):
            with self.subTest(target):
                record = self.set_by[target]
                self.assertEqual((record.shape, record.op, record.sources), ("channel", op, [{"plug": source, "role": "a"}]))
        self.assertEqual(self.graph.problems(), [])

    def test_what_reads_a_bound_reads_the_plug(self):
        for target, source in (
            ("/rStill.translate.y", "/still.limit.translate.x.most"),
            ("/rKeyed.translate.y", "/keyed.limit.translate.x.most"),
            ("/rOn.translate.y", "/keyedOn.limit.translate.x.most.on"),
        ):
            self.assertEqual(self.set_by[target].sources, [{"plug": source, "role": "a"}], target)

    def test_one_that_keys_play_is_its_node_s_keys_and_a_still_one_is_said_nowhere(self):
        """No record sets them: the keys are the node's own, as its channels' are."""
        for node in ("keyed", "turnKeyed", "keyedOn", "still"):
            self.assertEqual([target for target in self.set_by if target.startswith(f"/{node}.limit.")], [], node)
        nodes = MaNodes(ptk.MaEval(self.scene), [node for node in self.scene.nodes.values() if not node.parents and self.scene.is_a(node, "transform")])
        uid = {held.node.name: uid for uid, held in nodes.nodes.items()}
        self.assertEqual(list(nodes.limits_play(uid["keyed"])), ["limit.translate.x.most"])
        self.assertEqual(nodes.limits_play(uid["still"]), {})
        self.assertEqual(sorted(nodes.limits_play(uid["crossing"])), ["limit.translate.y.least", "limit.translate.y.most"])
        self.assertEqual(ptk.MaEval(self.scene).limits_ever(self.scene.find("keyedOn")[0]), {"translateX": (None, 2.0)})


    def test_two_switches_set_alike_are_told_by_one_thing(self):
        """By two curves of the same keys, or two nodes of the same math: what one switch of another app is."""
        said = """//Maya ASCII 2025 scene
requires maya "2025";
createNode transform -n "led";
createNode transform -n "held";
	setAttr ".minRotXLimitEnable" yes;
createNode animCurveTU -n "one";
	setAttr -s 2 ".ktv[0:1]"  1 0 12 1;
createNode animCurveTU -n "two";
	setAttr -s 2 ".ktv[0:1]"  1 0 12 1;
createNode multDoubleLinear -n "half";
	setAttr ".i2" 0.5;
createNode multDoubleLinear -n "third";
	setAttr ".i2" 0.3;
connectAttr "one.o" "held.minRotXLimitEnable";
connectAttr "two.o" "held.maxRotXLimitEnable";
connectAttr "led.tx" "half.i1";
connectAttr "led.tx" "third.i1";
connectAttr "half.o" "held.minRotYLimitEnable";
connectAttr "third.o" "held.maxRotYLimitEnable";
"""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "held.ma")
            with open(path, "w", encoding="utf-8") as file:
                file.write(said)
            scene = ptk.MaText.load(path)
        plays = ptk.MaEval(scene).limits_play(scene.find("held")[0])
        self.assertEqual(plays["minRotXLimitEnable"], plays["maxRotXLimitEnable"])
        self.assertNotEqual(plays["minRotYLimitEnable"], plays["maxRotYLimitEnable"])


class TestLoose(unittest.TestCase):
    """What an app whose own limits would hold a node otherwise asks of its limits (``fixtures/ma_limits_loose``)."""

    @classmethod
    def setUpClass(cls):
        cls.scene, cls.truth = opened("ma_limits_loose")
        cls.values = ptk.MaEval(cls.scene)
        reading = MaRigReading(MaTextScene(cls.scene, cls.values))
        cls.nodes = MaNodes(cls.values, [node for node in cls.scene.nodes.values() if not node.parents and cls.scene.is_a(node, "transform")], span=(1, 24))
        cls.nodes.rigged = reading.plays(reading.graph())
        cls.uid = {held.node.name: uid for uid, held in cls.nodes.nodes.items()}

    def test_each_plays_as_maya_plays_it(self):
        self.assertEqual(TestLimits.off(self, ptk.MaEval(self.scene), self.scene, self.truth), {})

    def test_an_end_a_rig_sets_is_told_frame_by_frame(self):
        """Its curve is the record's to play, so none is told; what it comes to is, in the main take alone."""
        word = "limit.rotate.x.most"
        self.assertNotIn(word, self.nodes.curves().get(self.uid["wired"], {}))
        frames, values = self.nodes.limits_led(self.uid["wired"])[word]
        self.assertEqual((frames[0], frames[-1], len(values)), (1, 24, len(frames)))
        self.values.go(12.0)
        self.assertAlmostEqual(values[frames.index(12)], math.degrees(self.values.number(self.scene.find("wired")[0], "maxRotXLimit")), 6)
        self.assertEqual(self.nodes.limits_led(self.uid["wired"], "another"), {})
        self.assertEqual(self.nodes.limits_led(self.uid["gate"]), {}, "keys play it, which are told")
        self.assertIn(word, self.nodes.curves()[self.uid["gate"]])
        self.assertNotIn("maxRotLimit", self.nodes.curves()[self.uid["gate"]], "by its word alone, not by its own name too")
        self.assertNotIn("maxRotXLimitEnable", self.nodes.curves()[self.uid["later"]])

    def test_its_settings_are_told_by_name_though_keys_or_a_rig_set_them(self):
        """A bound by the three it is one of; one that is off as the file was saved too, where something puts it in force."""
        self.values.go(1.0)
        for name, want in (
            ("gate", {"maxRotLimit": [270.0, 45.0, 45.0], "maxRotXLimitEnable": True, "minRotLimit": [-10.0, -45.0, -45.0], "minRotXLimitEnable": True}),
            ("later", {"maxRotLimit": [25.0, 45.0, 45.0], "maxRotXLimitEnable": False, "minRotLimit": [-10.0, -45.0, -45.0], "minRotXLimitEnable": True}),
            ("wired", {"maxRotLimit": [0.0, 45.0, 45.0], "maxRotXLimitEnable": True, "minRotLimit": [-10.0, -45.0, -45.0], "minRotXLimitEnable": True}),
        ):
            with self.subTest(name):
                self.assertEqual({at: [round(v, 6) for v in value] if isinstance(value, list) else value for at, value in self.nodes.limit_notes(self.uid[name], "rotate").items()}, want)


class TestOverTurns(unittest.TestCase):
    """Limits of a turn that a constraint gives (``fixtures/ma_limits_over_turns``)."""

    @classmethod
    def setUpClass(cls):
        cls.scene, cls.truth = opened("ma_limits_over_turns")
        cls.values = ptk.MaEval(cls.scene)

    def test_each_plays_as_maya_plays_it(self):
        self.assertEqual(TestLimits.off(self, self.values, self.scene, self.truth), {})

    def test_a_build_is_held_against_where_they_hold_it_back_the_most(self):
        """Its angles are not those nearest none from frame 20 on, where Maya holds it at 63 degrees and an app that reads the turn at -60."""
        scene = MaTextScene(self.scene, self.values)
        self.assertEqual(scene.held_back([self.scene.find(name)[0] for name in ("w1j2", "w2j2")], 1.0, 24.0), [[], [20.0]])
        samples = MaRigReading(scene).section([1.0, 12.0, 24.0])["verify_samples"]
        self.assertEqual({name: len(samples[name]) for name in ("/w1j1/w1j2", "/w2j1/w2j2")}, {"/w1j1/w1j2": 3, "/w2j1/w2j2": 4})


class TestInward(unittest.TestCase):
    """A bound that goes by a channel of the very node it limits (``fixtures/ma_limits_inward``: a
    slider whose rise its own run holds; by math, a turn, a joint). Bug, fixed 2026-12-29: it stood
    where the file was saved, or by its own limit, up to 5 cm off, and its connection went as a loop."""

    @classmethod
    def setUpClass(cls):
        cls.scene, cls.truth = opened("ma_limits_inward")

    def test_it_reads_the_channel_as_it_is_set_past_any_limit_of_that(self):
        self.assertEqual(TestLimits.off(self, ptk.MaEval(self.scene), self.scene, self.truth), {})
        values, node = ptk.MaEval(self.scene), self.scene.find("within")[0]
        values.go(12.0)
        self.assertEqual((values.number(node, "translateX"), values.number(node, "maxTransYLimit")), (4.0, 6.0))

    def test_it_is_no_loop_whatever_is_asked_first(self):
        for first in ("translateX", "translateY", "maxTransYLimit"):
            for name in ("slide", "mathed", "within", "withinPlays", "bone"):
                values, node = ptk.MaEval(self.scene), self.scene.find(name)[0]
                said = []
                for frame in (24.0, 9.0, 14.0):
                    values.go(frame)
                    values.number(node, first)
                    said.append(max(abs(a - b) for a, b in zip(values.world(node), self.truth[int(frame)][name])))
                self.assertLess(max(said), 1e-6, (name, first))
                self.assertFalse(values.loop(node), (name, first))

    def test_one_through_another_node_reads_it_so_too_whatever_is_asked_first(self):
        """Bug, fixed 2026-12-29: held as its limits leave it by a reader that asked for it before."""
        said = """//Maya ASCII 2025 scene
requires maya "2025";
createNode transform -n "held";
	setAttr ".t" -type "double3" 6 9 0;
	setAttr ".maxTransXLimit" 4;
	setAttr ".maxTransXLimitEnable" yes;
	setAttr ".maxTransYLimitEnable" yes;
createNode multDoubleLinear -n "half";
	setAttr ".i2" 0.5;
createNode transform -n "reads";
connectAttr "held.tx" "half.i1";
connectAttr "half.o" "held.maxTransYLimit";
connectAttr "half.o" "reads.tx";
"""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "held.ma")
            with open(path, "w", encoding="utf-8") as file:
                file.write(said)
            scene = ptk.MaText.load(path)
        for first in ("reads", "held"):
            values = ptk.MaEval(scene)
            values.world(scene.find(first)[0])
            self.assertEqual(values.world(scene.find("held")[0])[12:14], [4.0, 3.0], first)
            self.assertEqual(values.loops, set(), first)


class TestSpelledAsHeld(unittest.TestCase):
    def test_a_play_is_spelled_as_its_channels_hold_it(self):
        """A play whose turn jumps between two rows was spelled on from the first: the same
        turns, in angles a limit holds elsewhere."""
        import numpy as np

        held = np.radians([[80.0, 70.0, -60.0], [-80.0, 0.0, 30.0], [370.0, 95.0, 10.0]])
        for order in range(6):
            turns = np.array([np.reshape(ptk.MaMatrix.rotation(row.tolist(), order), (4, 4))[:3, :3] for row in held])
            with self.subTest(order=order):
                np.testing.assert_allclose(ptk.MaMatrix.euler_each(turns, order, held), held, atol=1e-12)
                other = ptk.MaMatrix.euler_each(turns, order, held + 0.5)  # none of them its turn
                made = np.array([np.reshape(ptk.MaMatrix.rotation(row.tolist(), order), (4, 4))[:3, :3] for row in other])
                np.testing.assert_allclose(made, turns, atol=1e-9)


if __name__ == "__main__":
    unittest.main()

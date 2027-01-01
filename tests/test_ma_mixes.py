# coding=utf-8
"""A constraint taken in part, or let go: read, played and made as Maya does.

The fixture's truth (``ma_mixes.json``) is where Maya put each node of a scene it wrote
(``ma_mixes.ma``, Maya 2025): two weights keyed one over the other on each kind of constraint,
one weight a key or a dial takes to nothing, and nodes with keys of their own under a
constraint, which Maya mixes by a ``pairBlend``. ``ma_shares`` is another: several spaces
taken in part, some of which let go, and weights and strengths that math works out;
``ma_turns`` turns shared by *Average* between targets turned any way at all, ``ma_many_turns``
turns of two to four targets by each way Maya has, under parents turned and turning.
``ma_constraint_frames`` holds each kind of constraint under parents of every kind: sized
unevenly, mirrored, joints with and without their parent's size.
"""

import gzip
import itertools
import json
import math
import os
import tempfile
import unittest

from pythontk import MaEval, MaMatrix, MaNodes, MaRigBuilder, MaText, PureMaChannels, RigExpr, RigGraph, RigLanding
from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord
from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.math_utils.key_curve import CurveKey, KeyCurve

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def records(text):
    return {record["target"]["id"].lstrip("/"): record for record in MaRigReading(MaTextScene(text)).graph()["records"] if record["shape"] == "transform"}


class TestMayasOwn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = MaText.load(os.path.join(HERE, "ma_mixes.ma"))
        with open(os.path.join(HERE, "ma_mixes.json"), encoding="utf-8") as held:
            cls.truth = json.load(held)
        cls.records = records(cls.text)

    def test_every_node_plays_where_maya_puts_it(self):
        values = MaEval(self.text)
        for frame, nodes in self.truth.items():
            values.go(float(frame))
            for name, want in nodes.items():
                with self.subTest(frame=frame, node=name):
                    got = values.world(self.text.find(name)[0])
                    self.assertLess(RigVerify.worst(abs(a - b) for a, b in zip(got, want)), 1e-3)

    def test_a_keyed_weight_is_its_keys_and_a_dialed_one_its_dial(self):
        for kind in ("point", "orient", "parent", "aim"):
            with self.subTest(kind):
                pair = [source["weight"] for source in self.records[f"sw_{kind}"]["sources"] if source["role"] != "up"]
                self.assertTrue(all(map(RigGraph.is_keyed, pair)))
                self.assertTrue(RigGraph.shares([KeyCurve.from_dict(weight["keys"]) for weight in pair]))
                self.assertTrue(RigGraph.is_keyed(self.records[f"off_{kind}_key"]["sources"][0]["weight"]))
                self.assertEqual(self.records[f"off_{kind}_plug"]["sources"][0]["weight"], {"plug": "/dial.follow"})

    def test_a_node_with_keys_of_its_own_says_how_much_it_takes(self):
        point, orient = (self.records[name]["params"] for name in ("mix_point", "mix_orient"))
        self.assertEqual(KeyCurve.from_dict(point["blend"]["keys"]).to_dict()["values"], [0.0, 1.0, 0.5])
        self.assertEqual(point["blend_whole"], {"translate": ["y", "z"]})  # nothing of its own is keyed there
        self.assertNotIn("blend_interp", point)
        self.assertEqual(orient["blend_interp"], "euler")

    def test_a_turn_mixed_angle_by_angle_is_no_news(self):
        """Its record says it, and it plays so in every app that builds one."""
        reading = MaRigReading(MaTextScene(self.text))
        reading.graph()
        self.assertEqual(reading.notices, [])

    def test_what_sets_a_share_is_said_however_it_is_set(self):
        """Keyed by the attribute Maya gives the node, keyed on the mix itself, or slid by a
        control. The second was read as the number it stood at. Fixed: 2026-12-21"""
        shares = {name: self.records[name]["params"]["blend"] for name in ("mix_up", "mix_direct", "mix_slide")}
        for name in ("mix_up", "mix_direct"):
            self.assertEqual(KeyCurve.from_dict(shares[name]["keys"]).to_dict()["values"], [0.0, 1.0, 0.0], name)
        self.assertEqual(shares["mix_slide"], {"plug": "/mix_slide.blendPoint1"})  # which the slide sets

    def test_a_strength_is_looked_at_where_it_is_keyed(self):
        """One alike at both ends of the range says nothing there: whatever was built of it
        passed. What it moves is sampled at its keys too, and where the file stood (9), which
        what lands is measured at. Fixed: 2026-12-21"""
        samples = MaRigReading(MaTextScene(self.text)).section([1.0, 24.0])["verify_samples"]
        self.assertEqual(sorted(map(float, samples["/mix_up"])), [1.0, 9.0, 12.0, 24.0])
        self.assertEqual(sorted(map(float, samples["/mix_slide"])), [1.0, 9.0, 24.0])

    def test_a_weight_no_share_says_keeps_its_constraints_name(self):
        """An app keeps such a weight on the node, by the name of what it weighs; one two
        weights share needs none, and Maya's own name for it is no person's."""
        self.assertEqual(self.records["sw_orient"].get("name"), "sw_orient_orientConstraint1")
        self.assertEqual(self.records["off_point_key"].get("name"), "off_point_key_pointConstraint1")
        self.assertFalse(self.records["sw_point"].get("name"))


class TestShares(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(os.path.join(HERE, "ma_shares.ma.gz"), "rb") as held:
            cls.text = MaText.parse(held.read())
        with gzip.open(os.path.join(HERE, "ma_shares.json.gz"), "rt", encoding="utf-8") as held:
            cls.truth = json.load(held)
        cls.graph = MaRigReading(MaTextScene(cls.text)).graph()
        cls.records = {record["target"]["id"].rsplit("/", 1)[-1]: record for record in cls.graph["records"] if record["shape"] == "transform"}

    def test_every_node_plays_where_maya_puts_it(self):
        values, off = MaEval(self.text), {}
        for frame, nodes in self.truth.items():
            values.go(float(frame))
            for name, want in nodes.items():
                off[name] = RigVerify.worst((off.get(name, 0.0), *(abs(a - b) for a, b in zip(values.world(self.text.find(name)[0]), want))))
        self.assertEqual({name: worst for name, worst in off.items() if worst > 1e-4}, {})

    def test_where_a_constraint_leaves_its_node_is_said_with_the_mix(self):
        """Its own channels hold what the mix keeps, not where it goes once the weights all
        reach nothing: that was said nowhere, and no app could hold the mix. Fixed: 2026-12-22"""
        rest = self.records["switch_go"]["params"]["rest"]
        for what, want in (("translate", (2, 1, 3)), ("rotate", (15, -20, 30))):
            for got, one in zip(rest[what], want):
                self.assertAlmostEqual(got, one, 6)
        own = (5, -1, 4)  # which its keys hold at frame 12, both weights at nothing: Maya stands it six tenths of the way
        for axis in range(3):
            self.assertAlmostEqual(self.truth["12"]["switch_go"][12 + axis], 0.4 * own[axis] + 0.6 * rest["translate"][axis], 5)
        for name in ("aim_object", "by_reverse", "point_apart"):  # held by one, or by the whole of it
            self.assertNotIn("rest", self.records[name]["params"], name)

    def test_what_sets_a_share_on_the_mix_itself_is_a_record(self):
        """A person's expression, or a file that comes home, sets the ``pairBlend``'s own weight:
        a record that named it was none anybody could build. Fixed: 2026-12-22"""
        share = self.records["by_share"]["params"]["blend"]
        self.assertTrue(share["plug"].endswith(".weight"), share)
        (sets,) = [record for record in self.graph["records"] if record["target"] == share["plug"]]
        self.assertEqual((sets["op"], sets["provenance"]), ("expr", ["expression:share_EXP"]))

    def test_what_a_rest_is_told_from_is_measured_too(self):
        """What the node hangs in is named by no record that tells a place in its frame: a bone
        turned from its joint there took the rest with it. Fixed: 2026-12-22"""
        section = MaRigReading(MaTextScene(self.text)).section([1.0, 24.0])
        self.assertIn("/rig/base", section["verify_axes"])


def _stands(*landed):
    """A landing that says which nodes' own keys stand them apart from where they play."""
    return RigLanding(None, landed={name: {} for name in landed})


class TestMade(unittest.TestCase):
    #: What a node is keyed by, and how much of its constraint it takes.
    OWN = KeyCurve([CurveKey(1.0, 0.0, interpolation="linear"), CurveKey(11.0, 10.0, interpolation="linear")])
    SHARE = KeyCurve([CurveKey(1.0, 0.0, interpolation="linear"), CurveKey(11.0, 1.0, interpolation="linear")])

    def setUp(self):
        self.text, self.channels, self.unit = MaText.new(), None, "cm"
        for name, at, turn in (("lead", (4, 6, 8), (0, 0, 60)), ("held", (0, 1, 2), (0, 0, 0))):
            made = self.text.make("transform", name)
            self.text.put(made, "t", *at, kind="double3")
            self.text.put(made, "r", *turn, kind="double3")

    def build(self, channels=("translate",), weight=1.0, own=(), aim=False, record=None, **params):
        """What the writer says of the one constraint asked for, or of *record*."""
        held = self.text.find("held")[0]
        for plug in own:
            curve = self.text.make({"r": "animCurveTA", "t": "animCurveTL", "s": "animCurveTU"}[plug[0]], f"held_{plug}")
            self.text.run(curve, "ktv[]", ["1", "0", "11", "10"], 2)
            self.text.say(curve, 'setAttr ".tan" 2')
            self.text.wire(curve, "o", held, plug)
        if record is None:
            record = {"id": "rec", "shape": "transform", "op": "aim" if aim else "blend", "target": {"id": "/held", "channels": list(channels)}}
            record.update(sources=[{"id": "/lead", "role": "target" if aim else "space", "weight": weight}], params=params if aim else {"maintain_offset": False, **params})
        graph = {"version": 1, "source": {"up_axis": "y", "linear_unit": self.unit, "angular_unit": "deg"}, "nodes": [{"id": "/lead"}, {"id": "/held"}], "records": [record]}
        transforms = [node for node in self.text.nodes.values() if node.type == "transform"]
        return MaRigBuilder(self.text, channels=self.channels).build(graph, transforms, _stands("/held"))

    def made(self, *args, **params):
        said = self.build(*args, **params)
        self.assertEqual(said["built"], ["rec"], said["report"])
        return self.back()

    def back(self):
        """What is made, read again from its file."""
        with tempfile.TemporaryDirectory() as folder:
            back = MaText.load(self.text.write(os.path.join(folder, "made.ma")))
        return back, MaEval(back)

    def test_a_share_is_a_pair_blend_over_its_own_keys(self):
        back, values = self.made(own=("tx",), blend={"keys": self.SHARE.to_dict()}, blend_whole={"translate": ["y", "z"]})
        self.assertEqual([node.type for node in back.nodes.values() if node.type == "pairBlend"], ["pairBlend"])
        held = back.find("held")[0]
        for frame, x in ((1, 0.0), (6, 4.5), (11, 4.0)):  # its own 0, 5, 10; the lead's 4
            values.go(frame)
            for got, want in zip(values.world(held)[12:15], (x, 6, 8)):
                self.assertAlmostEqual(got, want, 4)
        read = records(back)["held"]["params"]
        self.assertEqual(KeyCurve.from_dict(read["blend"]["keys"]).to_dict()["values"], [0.0, 1.0])
        self.assertEqual(read["blend_whole"], {"translate": ["y", "z"]})

    def test_keys_beneath_an_axis_taken_whole_are_kept(self):
        """They play nothing, and are a person's all the same: the mix holds them at its other
        input. They were taken off their node and lost, unsaid. Fixed: 2026-12-22"""
        back, values = self.made(own=("tx", "ty"), blend=0.5, blend_whole={"translate": ["y"]})
        (mix,) = [node for node in back.nodes.values() if node.type == "pairBlend"]
        self.assertEqual(values.source(mix, "inTranslateY1")[0].name, "held_ty")
        values.go(11)
        self.assertEqual([round(v, 6) for v in values.world(back.find("held")[0])[12:15]], [7.0, 6.0, 5.0])
        self.assertEqual(records(back)["held"]["params"]["blend_whole"], {"translate": ["y"]})

    def test_a_whole_place_copied_in_part_or_over_its_own_is_refused_by_name(self):
        """No constraint of Maya's gives a place, a turn and a size so: it is said, never built near."""
        whole = ("translate", "rotate", "scale")
        self.assertEqual(self.build(whole)["built"], ["rec"])
        for said in ({"blend": 0.5}, {"blend_adds": {"translate": [0.0] * 3, "rotate": [0.0] * 3}}, {"maintain_offset": True}):
            with self.subTest(said=said):
                self.setUp()
                got = self.build(whole, **said)
                self.assertEqual(got["built"], [])
                self.assertIn("copied in part, added to its own, or held apart", str(got["report"]))

    def test_a_size_its_layers_play_over_multiplies_its_own(self):
        """Bug, fixed 2026-12-24: one was refused, and came home baked."""
        adds = {"own": ("sx",), "blend": 1.0, "blend_adds": {}}
        for weight, rest, want in ((1.0, {}, (20.0, 3.0, 4.0)), (0.0, {"rest": {"scale": [1.0, 0.5, 3.0]}}, (10.0, 0.5, 3.0))):
            with self.subTest(weight=weight):
                self.setUp()
                self.text.put(self.text.find("lead")[0], "s", 2, 3, 4, kind="double3")
                back, values = self.made(("scale",), weight, **adds, **rest)
                values.go(11)
                for got, one in zip(MaMatrix.parts(values.world(back.find("held")[0]))[0], want):
                    self.assertAlmostEqual(got, one, 5)

    def test_a_channel_something_drives_has_its_own_put_over_it(self):
        """Added 2026-12-27: a driver beneath an animation layer was no record's word, and its rig
        came home as keys. *blend* of it is left, and what the node holds is added, or multiplied."""
        sent = {"linear": {"scale": 2.0, "offset": 1.0}, "curve": {"points": [[0.0, 1.0], [8.0, 17.0]], "interp": "linear"}, "expr": {"expr": "a * 2.0 + 1.0"}}
        for op, said in sent.items():  # each 2 a + 1, of the lead's translate z: 8
            for plug, none in (("tx", 0.0), ("ry", 0.0), ("sz", 1.0)):
                for blend in (1.0,) if none else (1.0, 0.25, {"keys": self.SHARE.to_dict()}):
                    with self.subTest(op=op, plug=plug, blend=blend):
                        self.setUp()
                        family = {"t": "translate", "r": "rotate", "s": "scale"}[plug[0]]
                        record = {"id": "rec", "shape": "channel", "op": op, "target": f"/held.{family}.{plug[1]}", "sources": [{"role": "a", "plug": "/lead.translate.z"}]}
                        self.build(record={**record, "params": {**said, "blend": blend, "blend_adds": none}}, own=(plug,))
                        back, values = self.back()
                        for frame, own, share in ((1, 0.0, 0.0), (6, 5.0, 0.5), (11, 10.0, 1.0)):
                            values.go(frame)
                            share = share if isinstance(blend, dict) else blend
                            held = back.find("held")[0]
                            attr = f"{family}{plug[1].upper()}"
                            self.assertAlmostEqual(values.number(held, attr) / values.unit(held, attr), 17.0 * own if none else 17.0 * share + own, 4)

    def test_what_reads_a_channel_with_a_layer_over_it_is_made_once_that_channel_is(self):
        """Bug, fixed 2026-12-31: till its own driver is made such a channel says its layer's part alone, so where the layer
        adds something at the frame the file is measured at, what read it was refused as standing off, and all of them baked."""
        held, read = self.text.find("held")[0], self.text.make("transform", "read")
        curve = self.text.make("animCurveTL", "held_tx")
        self.text.run(curve, "ktv[]", ["1", "5", "11", "10"], 2)
        self.text.say(curve, 'setAttr ".tan" 2')
        self.text.wire(curve, "o", held, "tx")
        self.text.put(read, "t", 22, 0, 0, kind="double3")  # where it plays there: 2 * 8 + 1, and 5 over it
        channel = {"shape": "channel", "op": "linear"}
        reads = {**channel, "id": "reads", "target": "/read.translate.x", "sources": [{"role": "a", "plug": "/held.translate.x"}], "params": {"scale": 1.0, "offset": 0.0}}
        drives = {**channel, "id": "drives", "target": "/held.translate.x", "sources": [{"role": "a", "plug": "/lead.translate.z"}], "params": {"scale": 2.0, "offset": 1.0, "blend": 1.0, "blend_adds": 0.0}}
        graph = {"version": 1, "source": {"up_axis": "y", "linear_unit": "cm", "angular_unit": "deg"}, "nodes": [{"id": "/lead"}, {"id": "/held"}, {"id": "/read"}], "records": [reads, drives]}
        said = MaRigBuilder(self.text).build(graph, [node for node in self.text.nodes.values() if node.type == "transform"], _stands("/held"))
        self.assertEqual((sorted(said["built"]), said["baked"]), (["drives", "reads"], []), said["report"])
        back, values = self.back()
        for frame, x in ((1, 22.0), (11, 27.0)):
            values.go(frame)
            self.assertAlmostEqual(values.world(back.find("read")[0])[12], x, 4)

    def test_a_size_a_joint_sets_aside_is_none_its_constraint_divides_by(self):
        """Bug, fixed 2026-12-24: its constraint was never told so, and gave it a part of its size.
        Maya tells one of a joint that has a size wired to be set aside, and of no other."""
        for wired in (True, False):
            with self.subTest(wired=wired):
                text = MaText.new()
                over = text.make("joint", "over")
                lead, held = text.make("transform", "lead"), text.make("joint", "held", over)
                text.put(over, "s", 2, 2, 2, kind="double3")
                text.put(lead, "s", 3, 4, 5, kind="double3")
                if wired:
                    text.wire(over, "s", held, "is")
                made = MaRigBuilder(text)._constraint("scaleConstraint", held, [(lead, 1.0)])
                values = MaEval(text)
                self.assertEqual(values.source(made, "constraintScaleCompensate") is not None, wired)
                for got, want in zip(MaMatrix.parts(values.world(held))[0], (3, 4, 5)):
                    self.assertAlmostEqual(got, want, 6)

    def test_a_turn_mixed_as_one_is_taken_by_one_share(self):
        """Maya slerps the three together: one axis of them apart was mixed with none there. Fixed: 2026-12-22"""
        with self.assertRaisesRegex(AssertionError, "the shortest way"):
            self.made(("rotate",), own=("rx",), blend=0.5, blend_whole={"rotate": ["z"]})

    def test_each_axis_is_taken_by_its_own_share(self):
        """By a pairBlend for each share, a turn's angles too: more than one was refused. Added: 2026-12-29"""
        own = ("tx", "ty", "tz", "rx", "ry", "rz")
        said = {"blend": 0.5, "blend_interp": "euler", "blend_whole": {"rotate": ["z"]}, "blend_axes": {"translate": {"x": 0.25, "z": 0.0}, "rotate": {"y": 0.25}}}
        back, values = self.made(("translate", "rotate"), own=own, **said)
        values.go(11)  # its own 10 on each; the lead at 4, 6, 8, turned 60 about z
        held = back.find("held")[0]
        self.assertEqual([round(values.get(held, f"{what}{axis}"), 5) for what in ("translate",) for axis in "XYZ"], [8.5, 8.0, 10.0])
        self.assertEqual([round(math.degrees(values.get(held, f"rotate{axis}")), 5) for axis in "XYZ"], [5.0, 7.5, 60.0])
        read = records(back)["held"]["params"]
        self.assertEqual({word: read[word] for word in said}, said)

    @staticmethod
    def apart():
        """What ``ma_shares_apart`` says of each node."""
        with gzip.open(os.path.join(HERE, "ma_shares_apart.ma.gz"), "rb") as held:
            return {name.rpartition("/")[2]: record["params"] for name, record in records(MaText.parse(held.read())).items()}

    def test_two_shares_that_hold_one_number_stay_two(self):
        """Maya gives what rides a path one attribute for its place and one for its turn: alike as the file
        stood, they were read as one, and the second was gone at home. Fixed: 2026-12-29"""
        read = self.apart()
        self.assertEqual(read["rides"]["blend"], 0.7)
        self.assertEqual(read["rides"]["blend_axes"], {"translate": dict.fromkeys("xyz", {"plug": "/rides.blendAddDoubleLinear1"})})

    def test_a_layer_on_one_axis_leaves_the_others_whole(self):
        """The rest was no layer's, so none of its constraint was told. Fixed: 2026-12-29"""
        read = self.apart()
        self.assertEqual((read["nudge"]["blend"], "blend_adds" in read["nudge"]), (1.0, True))
        self.assertEqual((read["lets"]["blend"], read["lets"]["blend_whole"]), (0.7, {"translate": ["x", "z"], "rotate": ["y", "z"]}))

    def test_an_axis_left_to_the_node_is_not_one_taken_whole(self):
        """A constraint in part over keys that leaves an axis to its node returned with that
        axis said twice, left and taken whole, and no builder took it. Fixed: 2026-12-21"""
        back, _values = self.made(own=("tx", "ty", "tz"), blend=0.5, skip={"translate": ["y"]})
        read = records(back)["held"]["params"]
        self.assertEqual((read["skip"], read["blend"]), ({"translate": ["y"]}, 0.5))
        self.assertNotIn("blend_whole", read)

    def test_its_rest_is_where_the_constraint_alone_stands_it(self):
        """As Maya makes one: what the node holds of its own is the mix's to keep."""
        back, values = self.made(blend=0.25)
        (made,) = [node for node in back.nodes.values() if node.type == "pointConstraint"]
        self.assertEqual([round(v, 6) for v in values.three(made, "restTranslate")], [4, 6, 8])
        self.assertEqual([round(v, 6) for v in values.world(back.find("held")[0])[12:15]], [1.0, 2.25, 3.5])

    def test_a_node_taken_in_part_lands_at_its_own(self):
        """What the node holds, not where the mix stands it as the file was saved: landed
        there, it was off wherever the share is another. Fixed: 2026-12-21"""
        back, values = self.made(blend=0.25)
        held = back.find("held")[0]
        self.assertEqual([round(v, 6) for v in MaNodes(values, [held]).setting(1, "translate")], [0, 1, 2])

    def test_axes_taken_whole_are_the_file_s(self):
        """A record names them by its own app's letters. Fixed: 2026-12-21"""

        class Turned(PureMaChannels):
            SWAPPED = {"y": "Z", "z": "Y"}

            def held(self, node, channel):
                what, _dot, axis = channel.partition(".")
                return (what + self.SWAPPED[axis], 1.0, 0.0) if axis in self.SWAPPED else super().held(node, channel)

        self.channels = Turned({"up_axis": "y", "linear_unit": "cm", "angular_unit": "deg"})
        back, values = self.made(own=("ty",), blend=0.5, blend_whole={"translate": ["x", "y"]})
        self.assertEqual([round(v, 6) for v in values.world(back.find("held")[0])[12:15]], [4.0, 3.0, 8.0])

    def test_a_share_a_length_sets_is_that_number(self):
        """A control's slide, in meters, sets it: the file's centimeters are a hundred times
        that, and were taken for the share itself. Fixed: 2026-12-21"""
        self.text.put(self.text.find("lead")[0], "tx", 50.0)
        self.unit = "m"
        back, values = self.made(blend={"plug": "/lead.translate.x"})
        (mix,) = [node for node in back.nodes.values() if node.type == "pairBlend"]
        self.assertAlmostEqual(values.number(mix, "weight"), 0.5)

    def hung(self, kind="transform"):
        """``held`` anew, a *kind* under a group that is moved and turned."""
        self.text = MaText.new()
        lead, over = (self.text.make("transform", name) for name in ("lead", "over"))
        held = self.text.make(kind, "held", over)
        for node, at, turn in ((lead, (4, 6, 8), (0, 0, 60)), (over, (1, 2, 3), (0, 0, 90)), (held, (0, 1, 2), (0, 0, 0))):
            self.text.put(node, "t", *at, kind="double3")
            self.text.put(node, "r", *turn, kind="double3")
        return held, over

    def laid(self, channels, offset=None, weight=1.0, **params):
        """What *held* is by a constraint to ``lead`` that is told where it holds it, or leaves it."""
        source = {"id": "/lead", "role": "space", "weight": weight, **({"offset": offset} if offset else {})}
        record = {"id": "rec", "shape": "transform", "op": "blend", "target": {"id": "/over/held", "channels": list(channels)}, "sources": [source]}
        record["params"] = {"compose": "independent", "maintain_offset": bool(offset), **params}
        graph = {"version": 1, "source": {"up_axis": "y", "linear_unit": "cm", "angular_unit": "deg"}, "nodes": [{"id": "/lead"}, {"id": "/over/held"}], "records": [record]}
        said = MaRigBuilder(self.text).build(graph, [node for node in self.text.nodes.values() if self.text.is_a(node, "transform")], _stands("/over/held"))
        self.assertEqual(said["built"], ["rec"], said["report"])
        return MaEval(self.text)

    def test_it_lets_go_at_the_rest_it_is_told(self):
        """A place and a turn from what it hangs in, whatever it holds of its own: a node with a
        pivot, one with its turns another way round, a joint with an orient. Fixed: 2026-12-22"""
        rest = {"translate": [3.0, -1.0, 0.5], "rotate": [10.0, 20.0, 30.0]}
        for kind, plug, said in (("transform", "rp", (1, 2, 0.5)), ("transform", "ro", (4,)), ("joint", "jo", (35, -15, 60))):
            with self.subTest(kind=kind, plug=plug):
                held, over = self.hung(kind)
                self.text.put(held, plug, *said, **({"kind": "double3"} if len(said) == 3 else {}))
                values = self.laid(("translate", "rotate"), weight=0.0, blend=1.0, rest=rest)
                turned = MaMatrix.rotation([math.radians(v) for v in rest["rotate"]])
                pivot = said if plug == "rp" else (0.0, 0.0, 0.0)  # what a constraint places
                want = MaMatrix.mul(MaMatrix.mul(MaMatrix.translation([-v for v in pivot]), turned), MaMatrix.translation(rest["translate"]))
                for got, one in zip(values.world(held), MaMatrix.mul(want, values.world(over))):
                    self.assertAlmostEqual(got, one, 5)

    def test_one_added_to_its_own_lets_go_there_too(self):
        """Bug, fixed 2026-12-24: a constraint the node's own keys are added to let go where it
        stood as the file was made, whatever its record said."""
        rest, stands = {"rotate": [10.0, 20.0, 30.0]}, []
        for adds in ({}, {"blend_adds": {"translate": [0.0] * 3, "rotate": [0.0] * 3}}):
            held, over = self.hung()
            values = self.laid(("rotate",), weight=0.0, blend=1.0, rest=rest, **adds)
            stands.append(values.world(held))
        for got, one in zip(*stands):
            self.assertAlmostEqual(got, one, 5)

    def test_a_place_apart_is_where_its_record_holds_it(self):
        """Along the axes the node hangs in. It was measured where the node stood, which one
        taken in part stands at none of. Fixed: 2026-12-22"""
        held, over = self.hung()
        values = self.laid(("translate",), offset={"translate": [1.0, 0.0, 0.0]}, blend=0.5)
        (made,) = [node for node in self.text.nodes.values() if node.type == "pointConstraint"]
        self.assertEqual([round(v, 6) for v in values.three(made, "offset")], [1.0, 0.0, 0.0])
        own, whole = MaMatrix.point((0.0, 1.0, 2.0), values.world(over)), (4.0, 7.0, 8.0)  # the group's X is the world's Y
        for got, one, all_of_it in zip(values.world(held)[12:15], own, whole):
            self.assertAlmostEqual(got, (one + all_of_it) / 2, 5)

    def test_a_turn_says_how_it_is_mixed_and_a_place_says_nothing(self):
        for channels, interp, said in ((("rotate",), None, 1), (("rotate",), "euler", 0), (("translate",), None, 0)):
            with self.subTest(channels=channels, interp=interp):
                self.setUp()
                back, _values = self.made(channels, blend=0.5, **({"blend_interp": interp} if interp else {}))
                (mix,) = [node for node in back.nodes.values() if node.type == "pairBlend"]
                self.assertEqual(int(back.long(mix, "ri") and MaEval(back).get(mix, "rotInterpolation")), said)

    def test_offsets_apart_by_single_precision_are_one(self):
        """One came back a parent constraint: a turn measured off two targets differs so."""
        other = self.text.make("transform", "other")
        self.text.put(other, "r", 0, 0, 20, kind="double3")
        sources = [{"id": f"/{name}", "role": "space", "weight": 0.5, "offset": {"rotate": [0, 0, turn]}} for name, turn in (("lead", -30.0), ("other", -30.000008))]
        record = {"id": "rec", "shape": "transform", "op": "blend", "target": {"id": "/held", "channels": ["rotate"]}, "sources": sources, "params": {"maintain_offset": True}}
        graph = {"version": 1, "source": {"up_axis": "y", "linear_unit": "cm", "angular_unit": "deg"}, "nodes": [{"id": f"/{n}"} for n in ("lead", "other", "held")], "records": [record]}
        # Where the two hold it, or the build would refuse what it was told.
        self.text.put(self.text.find("held")[0], "r", 0, 0, 10, kind="double3")
        said = MaRigBuilder(self.text).build(graph, [node for node in self.text.nodes.values() if node.type == "transform"])
        self.assertEqual(said["built"], ["rec"], said["report"])
        self.assertEqual([node.type for node in self.text.nodes.values() if self.text.is_a(node, "constraint")], ["orientConstraint"])


class TestHalfTurns(unittest.TestCase):
    """Bug, fixed 2026-12-29: a turn exactly half round was told by its rotate order alone, so
    mixed with keys it stood 180 degrees off Maya in four orders of six, with no word of it: what
    the build is held to told it by the same rule. ``ma_half_turns`` is half turns about each
    axis, forward (``fwd_x3``: in order 3) and back, one lead told both ways (``turns``), and an angle
    near a quarter turn whose others are less than none (``quarter``)."""

    @classmethod
    def setUpClass(cls):
        held = []
        for kind in ("ma", "json"):
            with gzip.open(os.path.join(HERE, f"ma_half_turns.{kind}.gz"), "rb") as fh:
                held.append(fh.read())
        cls.text, cls.truth = MaText.parse(held[0]), json.loads(held[1])
        reading = MaRigReading(MaTextScene(cls.text))
        cls.graph = reading.graph()
        cls.section = reading.section([1.0, 24.0], cls.graph)

    def test_every_node_plays_where_maya_puts_it(self):
        values = MaEval(self.text)
        for frame, nodes in self.truth.items():
            values.go(float(frame))
            for name, want in nodes.items():
                with self.subTest(frame=frame, node=name):
                    self.assertLess(RigVerify.worst(abs(a - b) for a, b in zip(values.world(self.text.find(name)[0]), want)), 1e-3)

    def test_its_record_says_which_way_it_is_told(self):
        """As the lead turns, whatever the order; nothing where that is what an order unsaid has, nor
        in the lead's own order, where it is the one nearest the lead's angles."""
        params = {record["target"]["id"].lstrip("/"): record["params"] for record in self.graph["records"]}
        for (way, sign), axis, order in itertools.product((("fwd", 1), ("back", -1)), "xyz", range(6)):
            with self.subTest(way=way, axis=axis, order=order):
                axes, said = MaMatrix.ORDERS[order], params[f"{way}_{axis}{order}"].get("half_turns")
                if axis == axes[1] or not order:  # a middle angle is told as it comes
                    self.assertIsNone(said)
                    continue
                self.assertEqual(RigExpr.half_turn(axes, said, axis), sign)
                self.assertEqual(said is None, RigExpr.half_turn(axes) == sign)

    def test_the_build_is_held_to_it_where_it_stands_there(self):
        """The two frames where one lead's is told one way and then the other: no one way is
        both, and the frames asked for are neither."""
        for frame in (20.0, 24.0):
            self.assertIn(str(frame), self.section["verify_samples"]["/turns3"])


class TestToldHalves(unittest.TestCase):
    """What drivers read of a place by the angles of a ``decomposeMatrix``, in each order, or by the
    quaternion those make, as it comes to stand half round and stays, or goes on. Bug, fixed
    2026-12-29: which way a half turn is told there was for constraints alone to say."""

    @classmethod
    def setUpClass(cls):
        held = []
        for kind in ("ma", "json"):
            with gzip.open(os.path.join(HERE, f"ma_told_halves.{kind}.gz"), "rb") as fh:
                held.append(fh.read())
        cls.text, cls.truth = MaText.parse(held[0]), json.loads(held[1])
        reading = MaRigReading(MaTextScene(cls.text))
        cls.graph = reading.graph()
        cls.section = reading.section([1.0, 24.0], cls.graph)

    def test_every_node_plays_where_maya_puts_it(self):
        values = MaEval(self.text)
        for frame, nodes in self.truth.items():
            values.go(float(frame))
            for name, want in nodes.items():
                with self.subTest(frame=frame, node=name):
                    self.assertLess(RigVerify.worst(abs(a - b) for a, b in zip(values.world(self.text.find(name)[0]), want)), 1e-3)

    def test_each_source_says_which_way_its_half_turns_are_told(self):
        """And nothing where that is what an order unsaid has; the build is held to it there."""
        told = 0
        for record in self.graph["records"]:
            (source,), (node, _channel, axis) = record["sources"], record["target"].lstrip("/").split(".")
            if source["part"][0] != "r":
                continue
            found = {frame: nodes[node][12 + "xyz".index(axis)] for frame, nodes in self.truth.items()}
            ways = {frame: 1 if at > 0 else -1 for frame, at in found.items() if abs(abs(at) - 1.8) < 1e-6}
            if not ways or source["part"][1] == source["order"][1]:
                continue
            with self.subTest(record["target"]):
                self.assertEqual({RigExpr.half_turn(source["order"], source.get("half_turns"), source["part"][1])}, set(ways.values()))
                self.assertIn(min(ways, key=int) + ".0", self.section["verify_samples"][f"/{node}"])
                told += "half_turns" in source
        self.assertGreater(told, 8)
        self.assertNotIn({}, [source.get("half_turns") for record in self.graph["records"] for source in record["sources"]])


class TestReadThrough(unittest.TestCase):
    """What is told by the angles another constraint gives, and two turns a pairBlend mixes the
    shortest way (``interp``), on nodes that turn in xyz and in xzy."""

    @classmethod
    def setUpClass(cls):
        with gzip.open(os.path.join(HERE, "ma_read_through.ma.gz"), "rb") as fh:
            cls.text = MaText.parse(fh.read())
        with gzip.open(os.path.join(HERE, "ma_read_through.json.gz"), "rt", encoding="utf-8") as fh:
            cls.truth = json.load(fh)

    def test_every_node_plays_where_maya_puts_it(self):
        """Bug, fixed 2026-12-29: the shortest way was told by the other set of angles than Maya's."""
        values = MaEval(self.text)
        for frame, nodes in self.truth.items():
            values.go(float(frame))
            for name, want in nodes.items():
                with self.subTest(frame=frame, node=name):
                    self.assertLess(RigVerify.worst(abs(a - b) for a, b in zip(values.world(self.text.find(name)[0]), want)), 1e-3)

    def test_a_mix_in_another_order_than_its_node_s_is_no_record(self):
        """Maya wires a pairBlend's order where the node was keyed before it was constrained; one keyed
        after mixes in xyz, whatever the node turns in, and what it gives is no turn of the node's."""
        graph = MaRigReading(MaTextScene(self.text)).graph()
        kinds = {node: record["shape"] for record in graph["records"] for node in RigRecord.from_dict(record).target_ids()}
        self.assertEqual({name: kinds[f"/{name}"] for name in ("short0", "short3", "loose3")}, {"short0": "transform", "short3": "transform", "loose3": "opaque"})


class TestTurns(unittest.TestCase):
    """Three turned targets, mixed each way an ``interpType`` names."""

    TURNS = ((10, 20, 0), (40, 130, 20), (-60, 30, 80))
    #: The first two axes of what they hold in Maya 2025, by the weights of the three.
    MAYA = {
        ("no_flip", (0.2, 0.3, 0.5)): (0.71829, 0.4894, -0.49452, -0.68334, 0.62988, -0.36918),
        ("average", (0.2, 0.3, 0.5)): (0.59118, 0.35115, -0.72609, -0.75351, 0.56152, -0.34194),
        ("shortest", (0.2, 0.3, 0.5)): (0.71829, 0.4894, -0.49452, -0.68334, 0.62988, -0.36918),
        ("shortest", (0.0, 0.3, 0.5)): (-0.55278, 0.77832, -0.29775, 0.2138, -0.21288, -0.9534),
        ("longest", (0.2, 0.3, 0.5)): (0.21322, -0.84142, -0.49654, -0.09281, -0.52337, 0.84704),
        ("longest", (0.0, 0.3, 0.5)): (0.40602, 0.25527, -0.87749, -0.89574, 0.30143, -0.32678),
    }

    def test_each_way_plays_as_maya_mixes_it(self):
        """A mean whatever the way: two spaces turned far apart played 2.5 degrees off, a rig
        held to that was baked, and so was the bake. Fixed: 2026-12-22"""
        for (interp, weights), want in self.MAYA.items():
            with self.subTest(interp=interp, weights=weights):
                text = MaText.new()
                for index, turn in enumerate(self.TURNS):
                    text.put(text.make("transform", f"s{index}"), "r", *turn, kind="double3")
                held = text.make("transform", "held")
                record = {"id": "rec", "shape": "transform", "op": "blend", "target": {"id": "/held", "channels": ["rotate"]}, "params": {"maintain_offset": False, "interp": interp}}
                record["sources"] = [{"id": f"/s{index}", "role": "space", "weight": weight} for index, weight in enumerate(weights)]
                graph = {"version": 1, "source": {"up_axis": "y", "linear_unit": "cm", "angular_unit": "deg"}, "nodes": [{"id": f"/{name}"} for name in ("s0", "s1", "s2", "held")], "records": [record]}
                said = MaRigBuilder(text).build(graph, [node for node in text.nodes.values() if node.type == "transform"], _stands("/held"))
                self.assertEqual(said["built"], ["rec"], said["report"])
                world = MaEval(text).world(held)
                for got, one in zip((*world[0:3], *world[4:7]), want):
                    self.assertAlmostEqual(got, one, 4)

    def test_an_average_goes_the_way_its_targets_angles_say(self):
        """Two targets turned more than half a turn apart mix the long way around: Maya adds the
        quaternions as the angles of the offset, of the target, of its orient and of what it
        hangs under give them. Each was taken on the near side, half a turn off in the middle,
        and a rig held to that passed. Twelve constraints Maya made (``ma_turns``), their
        targets turned at random under turned parents, some of them joints or in another
        rotate order, some keeping an offset. Fixed: 2026-12-22"""
        with gzip.open(os.path.join(HERE, "ma_turns.ma.gz"), "rb") as held:
            text = MaText.parse(held.read())
        with gzip.open(os.path.join(HERE, "ma_turns.json.gz"), "rt", encoding="utf-8") as held:
            truth = json.load(held)
        values, off = MaEval(text), {}
        for frame, nodes in truth.items():
            values.go(float(frame))
            for name, want in nodes.items():
                off[name] = RigVerify.worst((off.get(name, 0.0), *(abs(a - b) for a, b in zip(values.world(text.find(name)[0]), want))))
        self.assertEqual((len(off), {name: worst for name, worst in off.items() if worst > 1e-5}), (12, {}))


class TestManyTurns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def held(ending):
            with gzip.open(os.path.join(HERE, f"ma_many_turns.{ending}.gz"), "rt", encoding="utf-8") as read:
                return read.read()

        cls.text, cls.truth = MaText.parse(held("ma").encode()), json.loads(held("json"))
        cls.records = records(cls.text)

    def test_every_node_plays_where_maya_puts_it(self):
        """Bug, fixed 2026-12-23: the side an *average* takes each turn on was told with no
        regard to what its node hangs under, up to 7 cm off; *cache* was taken for an average."""
        values, off = MaEval(self.text), {}
        for frame, nodes in self.truth.items():
            values.go(float(frame))
            for name, want in nodes.items():
                got = values.world(self.text.find(name)[0])
                off[name] = max(off.get(name, 0.0), RigVerify.worst(abs(a - b) for a, b in zip(got, want)))
        self.assertEqual({name: apart for name, apart in off.items() if apart > 1e-3}, {})

    def test_turns_that_come_to_stand_apart_say_their_side(self):
        """Which space of an *average* stands on the far side of the first now is said where two
        ever come to, and nowhere else: those are any two near turns."""
        far = {name: [source.get("far") for source in record["sources"]] for name, record in self.records.items()}
        self.assertEqual(far["under/mean_far_under"], [False, True])
        self.assertEqual(far["mean_held"], [False, True, True, False])
        self.assertEqual(far["mean_spin"], [False, False])  # they part later
        for name in ("mean_near", "mean_far", "mean_next", "mean_part", "long_three", "short_three"):
            self.assertEqual(set(far[name]), {None}, name)

    def test_the_side_a_record_says_is_the_one_made(self):
        """A constraint made of a record is spelled for each turn to stand on the side it says."""
        for far in (False, True):
            with self.subTest(far=far):
                text = MaText.new()
                for name, turn in (("s0", 0), ("s1", 100), ("held", 0)):
                    text.put(text.make("transform", name), "r", 0, turn, 0, kind="double3")
                record = {"id": "rec", "shape": "transform", "op": "blend", "target": {"id": "/held", "channels": ["translate", "rotate"]}, "params": {"compose": "matrix", "maintain_offset": True, "interp": "average"}}
                record["sources"] = [{"id": f"/s{index}", "role": "space", "weight": 1.0, "offset": {}, "far": bool(index and far)} for index in (0, 1)]
                graph = {"version": 1, "source": {"up_axis": "y", "linear_unit": "cm", "angular_unit": "deg"}, "nodes": [{"id": f"/{name}"} for name in ("s0", "s1", "held")], "records": [record]}
                said = MaRigBuilder(text).build(graph, [node for node in text.nodes.values() if node.type == "transform"], _stands("/held"))
                self.assertEqual(said["built"], ["rec"], said["report"])
                world = MaEval(text).world(text.find("held")[0])
                self.assertAlmostEqual(math.degrees(math.atan2(-world[2], world[0])), -130.0 if far else 50.0, 3)


class TestFrames(unittest.TestCase):
    """The frame a constraint works its turn out in is what its node hangs in, never the world."""

    def test_every_node_plays_where_maya_puts_it(self):
        """Bug, fixed 2026-12-23: turns were worked out in the world, which is the same only
        under parents of one even size; every one of these stood up to 5 units off."""

        def held(ending):
            with gzip.open(os.path.join(HERE, f"ma_constraint_frames.{ending}.gz"), "rb") as read:
                return read.read()

        text, truth = MaText.parse(held("ma")), json.loads(held("json"))
        values, off = MaEval(text), {}
        values.go(1.0)
        for name, want in truth["1"].items():
            apart = max(abs(a - b) for a, b in zip(values.world(text.find(name)[0]), want))
            if apart > 1e-4:
                off[name] = round(apart, 4)
        self.assertEqual(off, {})
        self.assertEqual(len(truth["1"]), 88)


class TestNumbersRead(unittest.TestCase):
    """A constraint's own number that something beside it reads (``fixtures/ma_numbers_read``): a plug
    of its node, by which each of them says it. Bug, fixed 2026-12-29: what read one came baked, and
    a node held by two weights, one of them told from the other, was."""

    @classmethod
    def setUpClass(cls):
        with gzip.open(os.path.join(HERE, "ma_numbers_read.ma.gz"), "rb") as packed:
            cls.said = packed.read()
        cls.graph = cls.read(cls.said)
        cls.by = {record.target if isinstance(record.target, str) else record.target.get("id"): record for record in cls.graph.records}

    @staticmethod
    def read(said):
        text = MaText.parse(said)
        return RigGraph.from_dict(MaRigReading(MaTextScene(text, MaEval(text))).graph())

    def weights(self, node):
        return [source["weight"] for source in self.by[node].sources]

    def test_what_sets_it_and_what_reads_it_say_one_plug(self):
        self.assertEqual((self.graph.problems(), [record.shape for record in self.graph.records if record.shape == "opaque"]), ([], []))
        for node, plug, reader in (("/still", "/still/still_pc.goAW0", "/rStill"), ("/handed", "/handed/handed_pc.goAW0", "/rHanded"), ("/arm", "/arm/arm_pc.goAW0", "/arm/arm_pc.goBW1")):
            with self.subTest(node):
                self.assertEqual(self.weights(node)[0], {"plug": plug})
                (source,) = self.by.get(reader, self.by.get(f"{reader}.translate.x")).sources
                self.assertEqual(source["plug"], plug)
        self.assertEqual(self.by["/mixed"].params["blend"], {"plug": "/mixed.blendPoint1"})
        self.assertEqual(self.by["/held.limit.translate.x.most"].sources[0]["plug"], "/held/held_pc.goAW0")

    def test_what_no_rig_sets_is_said_of_its_node(self):
        """Its keys, or what it stands at; one a rig sets, that rig says."""
        self.assertEqual(self.graph.held("/still/still_pc.goAW0"), 0.4)
        keyed = self.graph.held("/two/two_pc.goAW0")
        self.assertEqual([(key.time, key.value) for key in KeyCurve.from_dict(keyed["keys"]).keys], [(1.0, 1.0), (10.0, 0.9), (24.0, 0.2)])
        self.assertIsNone(self.graph.held("/handed/handed_pc.goAW0"))

    def test_a_weight_that_is_another_s_plug_is_that_one(self):
        self.assertEqual((self.weights("/wired")[0], self.by["/rWired.translate.x"].sources[0]["plug"]), ({"plug": "/ctl.sw"}, "/ctl.sw"))
        self.assertEqual((self.weights("/three")[0], self.weights("/arm/hand1")[1]), ({"plug": "/two/two_pc.goAW0"}, {"plug": "/arm/arm_pc.goAW0"}))

    def test_one_nothing_else_reads_is_said_as_ever(self):
        wire = b'connectAttr "still_pc.w0" "rStill_md.i1";'
        self.assertIn(wire, self.said)
        graph = self.read(self.said.replace(wire, b""))
        (still,) = [record for record in graph.records if isinstance(record.target, dict) and record.target.get("id") == "/still"]
        self.assertEqual([source["weight"] for source in still.sources], [0.4])
        self.assertNotIn("/still/still_pc", graph.nodes)


class TestDialsRead(unittest.TestCase):
    """The numbers of a node outside the tree that something else reads (``fixtures/ma_dials_read``): how
    far along its path one runs, how it rolls there, what an IK twists by, where on a curve a point
    is. Bug, fixed 2026-12-29: a car that runs a way behind another, by its number, came baked."""

    @classmethod
    def setUpClass(cls):
        with gzip.open(os.path.join(HERE, "ma_dials_read.ma.gz"), "rb") as packed:
            cls.said = packed.read()
        cls.graph = TestNumbersRead.read(cls.said)
        cls.by = {record.target if isinstance(record.target, str) else record.target.get("id"): record for record in cls.graph.records}

    def test_what_sets_it_and_what_reads_it_say_one_plug(self):
        self.assertEqual((self.graph.problems(), [record.shape for record in self.graph.records if record.shape == "opaque"]), ([], []))
        lead, point = self.by["/lead"].params, self.by["/point"].params
        told = {
            "/lead_mp.uValue": (lead["u"], "/rLead.translate.x"),
            "/lead_mp.frontTwist": (lead["twist"]["front"], "/rRoll.rotate.x"),
            "/still_mp.uValue": (self.by["/still"].params["u"], "/rStill.translate.x"),
            "/at_way.parameter": (point["u"], "/rPoint.translate.x"),
        }
        for plug, (said, reader) in told.items():
            with self.subTest(plug):
                self.assertEqual((said, self.by[reader].sources[0]["plug"]), ({"plug": plug}, plug))
        self.assertEqual((self.graph.held("/still_mp.uValue"), len(self.graph.held("/lead_mp.uValue")["keys"]["times"])), (0.45, 3))

    def test_what_runs_behind_another_reads_how_far_that_is(self):
        """And is no part of the path of the one ahead."""
        for car in ("car", "van"):
            with self.subTest(car):
                self.assertEqual(self.by[f"/{car}"].params["u"], {"plug": f"/{car}_mp.uValue"})
                self.assertEqual([source["plug"] for source in self.by[f"/{car}_mp.uValue"].sources], ["/lead_mp.uValue"])

    def test_one_a_plug_of_the_tree_is_wired_into_is_that_one(self):
        self.assertEqual((self.by["/led"].params["u"], self.by["/rLed.translate.x"].sources[0]["plug"]), ({"plug": "/ctl.go"}, "/ctl.go"))

    def test_what_is_wired_straight_to_another_s_is_so_again(self):
        """Whichever is read first (``beside`` is): the keys stay the one's they are named for. Bug, fixed
        2026-12-29: each got a copy of them, and none moved another any more."""
        text = MaText.parse(self.said)
        values, cars = MaEval(text), ("beside", "at_rest", "lead", "still")
        stood = {name: [values.three(text.find(name)[0], what) for what in ("translate", "rotate")] for name in cars}
        ways = {node.id for node in text.nodes.values() if node.type == "motionPath"}
        text.drop(*ways, *(node.id for node in text.nodes.values() if node.type == "addDoubleLinear" and any(uid in ways for uid, _plug in node.sources.values())))
        for name, (place, turn) in stood.items():
            text.put(text.find(name)[0], "translate", *place, kind="double3")
            text.put(text.find(name)[0], "rotate", *map(math.degrees, turn), kind="double3")
        records = [record.to_dict() for record in self.graph.records if record.op == "path" and record.target["id"][1:] in cars]
        said = MaRigBuilder(text).build({**self.graph.to_dict(), "records": records}, [node for node in text.nodes.values() if text.is_a(node, "transform")], _stands(*(f"/{name}" for name in cars)))
        self.assertEqual(([entry["detail"] for entry in said["report"] if entry["severity"] == "error"], said["baked"]), ([], []))
        fed = {(node.name, attr): text.nodes[node.sources[attr][0]] for node in text.nodes.values() if node.type == "motionPath" for attr in ("uValue", "frontTwist") if attr in node.sources}
        self.assertEqual({at: held.name if held.type == "motionPath" else "keys" for at, held in fed.items()}, {("lead_mp", "uValue"): "keys", ("lead_mp", "frontTwist"): "keys", ("beside_mp", "uValue"): "lead_mp", ("beside_mp", "frontTwist"): "lead_mp", ("at_rest_mp", "uValue"): "still_mp"})

    def test_a_straight_wire_reads_an_ik_s_twist(self):
        wire = b'connectAttr "unitConversion4.o" "rTwist.ry";'
        self.assertEqual(self.said.count(wire), 1)
        graph = TestNumbersRead.read(self.said.replace(wire, b'connectAttr "leg_ik.twi" "rTwist.ry";'))
        (turns,) = [record for record in graph.records if record.target == "/rTwist.rotate.y"]
        self.assertEqual(turns.sources[0]["plug"], self.by["/rTwist.rotate.y"].sources[0]["plug"])


class TestOwnReads(unittest.TestCase):
    """A number that another of the very node that has it reads by a straight wire (``fixtures/ma_own_reads``).
    Bug, fixed 2026-12-29: it was taken for no reader, so each was said to hold keys of its own, or none."""

    @classmethod
    def setUpClass(cls):
        with gzip.open(os.path.join(HERE, "ma_own_reads.ma.gz"), "rb") as packed:
            cls.graph = TestNumbersRead.read(packed.read())
        cls.by = {(record.target if isinstance(record.target, str) else record.target["id"], record.op): record for record in cls.graph.records}
        cls.named = {record.name: record for record in cls.graph.records}

    def test_each_reads_one_plug(self):
        self.assertEqual((self.graph.problems(), [record.shape for record in self.graph.records if record.shape == "opaque"]), ([], []))
        for kind in ("cube", "joint"):
            with self.subTest(kind):
                weight, share = {"plug": f"/{kind}Two/{kind}Two_pc.ctlW0"}, f"/{kind}One.blendPoint1"
                self.assertEqual([source["weight"] for source in self.named[f"{kind}Two_pc"].sources], [weight, weight])
                self.assertEqual(self.named[f"{kind}One_pc"].params["blend"], {"plug": share})
                self.assertEqual(self.by[f"/{kind}One.blendOrient1", "linear"].sources[0]["plug"], share)
                self.assertEqual(self.by[f"/{kind}Own.shown", "linear"].sources[0]["plug"], f"/{kind}Own.blendPoint1")
                self.assertEqual(len(self.graph.held(share)["keys"]["times"]), 2)
        path = self.named["rolls_mp"].params
        self.assertEqual((path["u"], path["twist"]["front"]), ({"plug": "/rolls_mp.uValue"},) * 2)

    def test_a_share_of_its_own_an_axis_is_a_plug_where_it_is_read(self):
        """Each of three, still or keyed, by the one plug its reader names. Fixed: 2026-12-29"""
        with gzip.open(os.path.join(HERE, "ma_axes_read.ma.gz"), "rb") as packed:
            graph = TestNumbersRead.read(packed.read())
        self.assertEqual(graph.problems(), [])
        read = {record.target: record.sources[0]["plug"] for record in graph.records if record.op == "linear"}
        params = next(record.params for record in graph.records if record.op == "blend")
        place, turn, wide = (f"/mixed.{name}" for name in ("blendParent1", "turnShare", "wideShare"))
        self.assertEqual([read[f"/reads{at}.translate.x"] for at in range(3)], [place, turn, wide])
        shares = {what: {axis: said["plug"] for axis, said in axes.items()} for what, axes in params["blend_axes"].items()}
        self.assertEqual((params["blend"], shares), ({"plug": turn}, {"translate": {"x": wide, "y": place}}))


class TestSaid(unittest.TestCase):
    def test_a_number_of_a_constraint_is_called_in_letters_every_code_page_has(self):
        for name, said in (("3rd", "c3rd"), ("\u00c9clairage", "c_clairage"), ("Copy Location", "Copy_Location")):
            with self.subTest(said):
                held = {"type": "LIMIT_DISTANCE", "name": name, "influence": "I0", "settings": {"distance": {"role": "I7"}}}
                self.assertEqual({role: word for role, (word, _own) in MaEval.numbers_kept([held]).items()}, {"I0": f"{said}W0", "I7": f"{said}_distance_7"})

    def test_weights_that_all_reach_nothing(self):
        off = KeyCurve([CurveKey(1.0, 1.0, interpolation="linear"), CurveKey(11.0, 0.0, interpolation="linear")])
        on = off.with_values_mapped(-1.0, 1.0)
        self.assertTrue(RigGraph.reach_none([off]))
        self.assertTrue(RigGraph.reach_none([off, off]))
        self.assertFalse(RigGraph.reach_none([off, on]))
        self.assertFalse(RigGraph.reach_none([off.with_values_mapped(1.0, 0.5)]))

    def test_a_mix_two_apps_make_two_ways_is_held_to_neither(self):
        """Alike at none and at all of it: between, a check would take back what is right."""

        def free(op, target, **params):
            return RigRecord.from_dict({"id": "r", "shape": "transform", "op": op, "target": target, "sources": [], "params": params}).free_ids()

        for op in ("aim", "blend"):  # which both make one way
            self.assertEqual(free(op, {"id": "/a"}, blend=0.5, blend_interp="euler"), {})
        chain = {"chain": ["/a", "/a/b"]}
        self.assertEqual(free("ik", chain, solver="rotate_plane", blend=0.5, blend_by="goal"), {"/a": False, "/a/b": False})
        self.assertEqual(free("ik", chain, solver="rotate_plane", blend=0.5), {})


if __name__ == "__main__":
    unittest.main()

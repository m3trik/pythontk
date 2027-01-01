# !/usr/bin/python
# coding=utf-8
"""A rig built in the text of a ``.ma`` (``MaRigBuilder``): each kind of record leaves what
it drives where that stood, moves it as its source moves, and is taken back whole. That
Maya moves the same file the same way is held by ``m3trik/tests/rig_transfer``."""

import ast
import itertools
import json
import math
import os
import re
import tempfile
import unittest
from collections import Counter
from unittest import mock

import numpy as np
import pythontk as ptk
from pythontk import CurveKey, KeyCurve, MaEval, MaIk, MaMatrix, MaNodes, MaParts, MaRigBuilder, MaText, RigExpr, RigGraph
from pythontk.core_utils.engines.rig_graph.rig_transfer import RigTransfer
from pythontk.file_utils.ma_file.ma_functions import MaFunctions
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_still import MaStill
from pythontk.file_utils.ma_file.ma_text import MaNodeTypes
from pythontk.file_utils.ma_file.ma_unread import MaUnread


class _Case(unittest.TestCase):
    #: What the graphs here were read in.
    SOURCE = {"host": "blender", "up_axis": "y", "angular_unit": "rad", "linear_unit": "m", "fps": 24}

    def setUp(self):
        self.scene = MaText.new()
        self.channels = None  # how the file holds the graph's channels: the graph's units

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

    def record(self, kind, target, sources, /, name="rec", **params):
        shape, op = kind.split("/")
        return {"id": name, "shape": shape, "op": op, "target": target, "sources": sources, "params": params}

    def file_lines(self):
        """What the file says, but of the one solver of a kind a build leaves there, as Maya does."""
        return [said for said in self.scene.stated() if "ikSystem" not in said and not re.match(r"createNode ik\w*olver ", said)]

    def build(self, *records, **source):
        """What a new builder says of *records*, built, taken back and built again: whatever
        a rig is, its undo leaves the file as it was, line for line. Added: 2026-12-23"""
        before = self.file_lines()
        result = self.building(*records, **source)
        for name in reversed(result["built"]):
            self.builder.remove(name)
        self.assertEqual(self.file_lines(), before, "not as it was, taken back")
        return self.building(*records, **source)

    def building(self, *records, nodes=(), **source):
        """What a new builder says of *records*, over the nodes of the scene and *nodes*, any more the graph states."""
        names = [node.name for node in self.scene.nodes.values()]
        graph = {"version": 1, "source": {**self.SOURCE, **source}, "nodes": [*({"id": self.path(n)} for n in names), *nodes], "records": list(records)}
        self.builder = MaRigBuilder(self.scene, channels=self.channels)
        self.nodes = [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")]
        return self.builder.build(graph, self.nodes)

    def built(self, *records, **source):
        said = self.build(*records, **source)
        self.assertEqual(said["built"], [record["id"] for record in records], said["report"])
        self.assertEqual(MaIk.loops(self.scene), [], "an IK that reads a joint it turns: Maya plays it otherwise in parallel")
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
        values.go(frame)
        return values.world(back.find(name)[0])

    def at(self, name, frame=1.0, **turned):
        return self.world(name, frame, **turned)[12:15]

    def stated(self, name):
        """Where *name* stands at the frame the file was saved at, by what the file says there."""
        values = MaEval(self.again())
        return values.world(values.scene.find(name)[0])[12:15]

    def near(self, got, want, places=3):
        self.assertEqual(len(got), len(want))
        for one, two in zip(got, want):
            self.assertAlmostEqual(one, two, places, f"{[round(v, 4) for v in got]} != {list(want)}")


class TestSpaces(_Case):
    def test_a_turn_is_worked_out_less_the_size_its_constraint_sets_aside(self):
        """Bug, fixed 2026-12-26: an orient or an aim constraint takes the size of the joint over its
        node off by its own wire, whatever *Segment Scale Compensate* says. One wired otherwise than
        its joint does (the switch turned off after the constraint was made) was read, and written
        again, as going by the joint: up to 167 degrees off under an uneven size."""
        up = {"aim_axis": [1, 0, 0], "up_axis": [0, 1, 0], "up_ref": {"kind": "axis", "vector": [0, 1, 0]}}
        kinds = (("blend", "space", {"maintain_offset": False}), ("aim", "target", up))
        for (kind, role, more), counts, aside in itertools.product(kinds, (True, False), (None, True, False)):
            with self.subTest(kind=kind, sets_aside=counts, said=aside):
                self.scene = MaText.new()
                self.node("lead", t=(3, 4, 5), r=(50, 20, 80))
                over = self.node("over", kind="joint", r=(10, 40, 30))
                self.scene.put(over, "s", 1, 2.5, 0.5, kind="double3")
                own = self.node("own", over, kind="joint")
                self.scene.wire(over, "s", own, "is")
                self.scene.put(own, "ssc", counts)
                said = {} if aside is None else {"aside": aside}
                record = self.record(f"transform/{kind}", {"id": "/over/own", "channels": ["rotate"]}, [{"role": role, "id": "/lead"}], **more, **said)
                with mock.patch.object(MaRigBuilder, "AWAY", math.inf):  # it stands wherever that turns it
                    self.built(record)
                back = self.again()
                (made,) = [node for node in back.nodes.values() if node.type in ("orientConstraint", "aimConstraint")]
                self.assertEqual(MaEval(back).source(made, "inverseScale") is not None, counts if aside is None else aside)
                (read,) = [r for r in MaRigReading(MaTextScene(back)).graph()["records"] if r["op"] == kind]
                self.assertEqual(read["params"].get("aside"), None if aside in (None, counts) else aside)
                # A size alike along every axis turns nothing, whoever sets it aside: nothing to say.
                back.put(back.find("over")[0], "s", 2, 2, 2, kind="double3")
                (even,) = [r for r in MaRigReading(MaTextScene(back)).graph()["records"] if r["op"] == kind]
                self.assertNotIn("aside", even["params"])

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

    def test_turn_and_size_of_the_same_spaces_are_two_constraints_of_one_weight(self):
        """A joint that keeps its place in its chain (Blender's connected bone) is turned and
        sized by the limb it follows, and moved by none: Maya's orient and scale constraints,
        the one's weight on the other, and one record again. Added: 2026-12-23"""
        for name, place in (("limb", (0, 4, 0)), ("other", (0, 0, 9)), ("tip", (7, 0, 0))):
            self.node(name, t=place, r=(0, 0, 90))
        spaces = [{"role": "space", "id": f"/{name}", "weight": weight} for name, weight in (("other", 0.25), ("limb", 0.75))]
        target = {"id": "/tip", "channels": ["rotate", "scale"]}
        self.built(self.record("transform/blend", target, spaces, maintain_offset=False, interp="shortest"))
        self.assertEqual(sorted(node.type for node in self.scene.nodes.values() if self.scene.is_a(node, "constraint")), ["orientConstraint", "scaleConstraint"])
        followed = self.world("tip", limb__rz=130, limb__sx=5, limb__tx=50)
        turn, size = math.radians(90 + 0.75 * 40), 5**0.75  # Maya's own mean of sizes
        self.near(followed[:3], (size * math.cos(turn), size * math.sin(turn), 0))
        self.near(followed[12:15], (7, 0, 0))  # and stays in its place
        (record,) = MaRigReading(MaTextScene(self.again())).graph()["records"]
        self.assertEqual(record["target"]["channels"], ["rotate", "scale"])
        self.assertEqual([(source["id"], source["weight"]) for source in record["sources"]], [(space["id"], space["weight"]) for space in spaces])

    def test_an_offset_is_between_the_two_nodes_whole_axes(self):
        """The graph states a node by its whole axes, its ``rotateAxis`` in them, and Maya's
        constraint works in what comes before that turn: an offset read as the constraint
        holds it stood its node off by both. Fixed: 2026-12-21"""
        def turn(angles):
            return MaMatrix.rotation([math.radians(v) for v in angles])
        for name, axis in (("hand", (20, 0, 35)), ("rod", (0, 15, -40))):
            self.scene.put(self.scene.find(name)[0], "ra", *axis, kind="double3")
        for channels in ((), ("rotate",)):
            with self.subTest(channels=channels):
                self.stood = MaEval(self.scene).world(self.rod)
                self.blend(*channels)
                back = self.again()
                (record,) = MaRigReading(MaTextScene(back)).graph()["records"]
                held = turn(record["sources"][0]["offset"]["rotate"])
                rod, hand = (MaMatrix.parts(self.world(name))[2] for name in ("rod", "hand"))
                self.near(MaMatrix.mul(held, hand), rod, 4)
                self.builder.remove("rec")

    def test_a_node_its_rotate_axis_turns_is_held_where_it_stood(self):
        """Maya's constraints turn a node's ``rotate``; its ``rotateAxis`` turns it after
        (a root made in a Z-up app stands so), and the offset is taken before that turn."""
        for channels, kind in (((), "parentConstraint"), (("translate",), "pointConstraint"), (("rotate",), "orientConstraint")):
            with self.subTest(kind):
                self.setUp()
                self.scene.put(self.rod, "ra", -90.0, 0.0, 0.0, kind="double3")
                self.scene.put(self.rod, "ro", 3)
                stood = MaEval(self.scene).world(self.rod)
                self.assertEqual(self.blend(*channels), kind)
                self.assertLess(MaRigBuilder.apart(stood, self.world("rod")), 0.01)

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

    def test_two_rigs_of_the_same_bones_stay_two(self):
        # Neither armature is a node of the file, so nothing in it tells the second rig's bones by
        # what is over them: every record of that rig was built on the first one's. Added: 2026-12-25
        tops = [self.node("root"), self.node("root1")]
        hands = [self.node("hand", top) for top in tops]
        ids = {node.id: f"/{rig}/root{leaf}" for rig, top, hand in zip(("rig_a", "rig_b"), tops, hands) for node, leaf in ((top, ""), (hand, "/hand"))}
        records = [
            self.record("transform/blend", {"id": f"/{rig}/root/hand", "channels": ["translate"]}, [{"role": "space", "id": "/hand"}], rig)
            for rig in ("rig_a", "rig_b")
        ]
        graph = {"version": 1, "source": dict(self.SOURCE), "nodes": [{"id": "/hand"}, *({"id": said} for said in ids.values())], "records": records}
        said = MaRigBuilder(self.scene, ids=ids).build(graph, [self.hand, *tops, *hands])
        self.assertEqual(said["built"], ["rig_a", "rig_b"], said["report"])
        held = [self.scene.nodes[node.parents[0]] for node in self.scene.nodes.values() if self.scene.is_a(node, "constraint")]
        self.assertEqual(held, hands)

    def test_a_constraint_is_named_as_its_source_called_it(self):
        target = {"id": self.path("rod"), "channels": ["translate"]}
        record = self.record("transform/blend", target, [{"role": "space", "id": self.path("hand")}])
        self.built({**record, "name": "hold"})
        made = [node.name for node in self.scene.nodes.values() if self.scene.is_a(node, "constraint")]
        self.assertEqual(made, ["hold"])
        self.setUp()
        self.built(record)  # with no name of its own, Maya's
        made = [node.name for node in self.scene.nodes.values() if self.scene.is_a(node, "constraint")]
        self.assertEqual(made, ["rod_pointConstraint1"])

    def test_what_a_record_is_here_is_told_its_own_node_first(self):
        """The nodes a record is here are the builder's to tell (``nodes_of``): the one that
        is the record first, then the rest as they were made, so a link to what the record
        took in is wired to them in that order (RIG_GRAPH_SCHEMA 15.32). Nothing of a
        record that was not built. Added: 2026-12-20"""
        target = {"id": self.path("rod"), "channels": ["translate"]}
        record = self.record("transform/blend", target, [{"role": "space", "id": self.path("hand")}], maintain_offset=True)
        self.built({**record, "name": "hold"})
        made = self.builder.nodes_of("rec")
        self.assertEqual((made[0].name, made[0].type), ("hold", "pointConstraint"))
        self.assertEqual(len({node.id for node in made}), len(made))
        self.assertTrue(all(self.scene.nodes.get(node.id) is node for node in made))
        self.assertEqual(self.builder.nodes_of("no such record"), [])

    def test_a_reading_names_a_node_as_the_record_that_took_it_in_does(self):
        """A link to a constraint is followed by the record that took the constraint in: the
        reading tells any node by the name (``name_of``) that record's words name it with
        (``taken_in``), two constraints of one name under two nodes apart
        (RIG_GRAPH_SCHEMA 15.32). Added: 2026-12-20"""
        other = self.node("rod", self.node("far"), t=(4, 0, 0))
        for at, driven in enumerate((self.rod, other)):
            made = self.scene.make("pointConstraint", "hold", driven)
            self.scene.wire(self.hand, "t", made, "tg[0].tt")
            self.scene.wire(self.hand, "pm", made, "tg[0].tpm")
            self.scene.wire(driven, "pim", made, "cpim")
            for axis in "xyz":
                self.scene.wire(made, f"ct{axis}", driven, f"t{axis}")
        with tempfile.TemporaryDirectory() as folder:
            reading = ptk.MaReading(self.scene.write(os.path.join(folder, "held.ma")))
            records = reading.apparatus("rig")[0]["graph"]["records"]
            took = [ptk.MaReading.taken_in(record) for record in records]
            holds = [reading.name_of(node) for node in reading.text.find("hold")]
        self.assertEqual(sorted(holds), ["above|rod|hold", "far|rod|hold"])
        self.assertEqual(sorted(name for names in took for name in names), sorted(holds))

    def test_a_network_is_told_from_another_of_its_name_by_what_it_says(self):
        """Two constraints of one name stand each on its own bone in Blender, two matrix nodes
        of one file need two names: the second is called after its node too and says what it
        was called, which one a person called so says nothing of. ``hand_space`` made by hand
        beside a node called ``space`` arrived as ``space``. Fixed: 2026-12-24"""
        def named(scene):
            return sorted((record["target"]["id"].rpartition("/")[2], record.get("name")) for record in MaRigReading(MaTextScene(scene)).graph()["records"])

        self.node("bar", t=(4, 0, 0))
        held = [
            {**self.record("transform/matrix", {"id": self.path(name), "channels": ["offset_parent"]}, [{"role": "a", "id": self.path("hand")}], expr="k0 * a", constants=[[1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, at, 0, 0, 1]]), "id": name, "name": "space"}
            for at, name in enumerate(("rod", "bar"), 1)
        ]
        self.built(*held)
        self.assertEqual(sorted(node.name for node in self.scene.nodes.values() if node.type == "multMatrix"), ["bar_space", "space"])
        back = self.again()
        self.assertEqual(named(back), [("bar", "space"), ("rod", "space")])
        (made,) = back.find("bar_space")
        back.rename(made, "mine")
        self.assertEqual(named(back), [("bar", "mine"), ("rod", "space")])

        self.setUp()
        other = self.node("bar", t=(4, 0, 0))
        for name, node in (("space", self.rod), ("bar_space", other)):
            made = self.scene.make("multMatrix", name)
            self.scene.put(made, "i[0]", 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1, kind="matrix")
            self.scene.wire(self.hand, "wm", made, "i[1]")
            self.scene.wire(made, "o", node, "opm")
        self.assertEqual(named(self.scene), [("bar", "bar_space"), ("rod", "space")])

    def test_a_name_with_no_number_is_a_person_s(self):
        """Maya counts every default name (``rod_pointConstraint1``), so one that ends in
        no number is a name a person gave and crosses as it is. ``_parentConstraint`` on a
        tube's anchors was read as Maya's own, and came back numbered. Fixed: 2026-12-19"""
        target = {"id": self.path("rod"), "channels": ["translate"]}
        record = self.record("transform/blend", target, [{"role": "space", "id": self.path("hand")}])
        for said, read_as in (("rod_pointConstraint", "rod_pointConstraint"), ("rod_pointConstraint7", None), ("rod_pointConstraint_b", "rod_pointConstraint_b")):
            with self.subTest(name=said):
                self.setUp()
                self.built({**record, "name": said})
                (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "blend"]
                self.assertEqual(read.get("name"), read_as)

    def test_an_axis_it_skips_stays_the_driven_s_own(self):
        # The rod's height plays its own keys; its x and z follow the hand.
        self.key(self.rod, "ty", (1, 2), (10, 6))
        self.blend("translate", skip={"translate": ["y"]})
        x, _y, z = self.at("rod", 10.0)
        self.near(self.at("rod", 10.0, hand__tx=15, hand__ty=50), (x + 10, 1 + 6, z))
        back = self.again()
        rod = back.find("rod")[0]
        self.assertEqual(back.nodes[rod.sources[back.long(rod, "ty")][0]].type, "animCurveTL")

    def test_an_axis_it_skips_is_the_one_the_file_holds_that_channel_in(self):
        """A graph from another app names the driven's channels its way: the axis left
        is the attribute the writer says holds the channel it skips."""

        class Held(ptk.PureMaChannels):
            def held(self, node, channel):
                return ("translateY", 1.0, 0.0) if channel == "translate.z" else super().held(node, channel)

        self.channels = Held(self.SOURCE)
        self.key(self.rod, "ty", (1, 2), (10, 6))
        self.blend("translate", skip={"translate": ["z"]})
        x, _y, z = self.at("rod", 10.0)
        self.near(self.at("rod", 10.0, hand__tx=15, hand__tz=50), (x + 10, 1 + 6, z + 50))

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

    def test_an_offset_is_the_two_as_the_sender_showed_them(self):
        """Bug/Fixed 2026-12-19: a record built before moves what it drives a little (a solver's
        fit is this model's, not the sender's; here, a snap onto a space), and the offset of
        the next was measured from there: down a tube's chain each tweak group returned with
        the solver's difference in its offset, up to 0.012 cm. An offset is how the two stood
        before anything was built, where the sender showed them."""
        self.node("lead", t=(5.5, 0, 0))  # half a unit off the hand
        self.node("rider", t=(15.5, 2, 0))
        snap = self.record("transform/blend", {"id": "/lead", "channels": ["translate"]}, [{"role": "space", "id": "/hand"}], name="snap", maintain_offset=False)
        for channels, kind, plug, want in (
            ((), "parentConstraint", "target[0].targetOffsetTranslate", (10, 2, 0)),
            (("translate",), "pointConstraint", "offset", (10, 2, 0)),
        ):
            with self.subTest(kind):
                self.setUp()
                self.node("lead", t=(5.5, 0, 0))
                self.node("rider", t=(15.5, 2, 0))
                ride = self.record("transform/blend", {"id": "/rider", "channels": list(channels) or ["translate", "rotate"]}, [{"role": "space", "id": "/lead"}], name="ride")
                self.built(snap, ride)
                (made,) = [n for n in self.scene.nodes.values() if n.type == kind and "rider" in n.name]
                self.near(MaEval(self.scene).three(made, plug), want, 9)

    def test_a_constraint_rests_at_what_its_node_holds_beneath_it(self):
        """Bug/Fixed 2026-12-21: what a node holds of its own under a constraint (Maya's
        constraint rest, where the node stands with its weights off) was written as where
        the constraint put it: a Child Of's object, made at its own place, came back where
        its target had taken it. The rest is the node's own place
        (``MaChannels.own_place``), the offset still measured from where it stood.
        2026-12-23: and its own size, which a scale constraint said nothing of.
        2026-12-27: nor did the one that sizes what a parent constraint places, a whole Copy
        Transforms: its object came home with a Scale of 0.01, seen once that is switched off."""

        class Own(ptk.PureMaChannels):
            def own_place(self, node):
                return ((0.0, 2.0, 0.0), (0.0, 0.0, 30.0), (2.0, 3.0, 4.0)) if node.name == "rider" else None

        self.channels = Own(self.SOURCE)
        self.node("rider", t=(15.5, 2, 0))
        whole = ["translate", "rotate", "scale"]
        for channels, kind in ((whole[:2], "parentConstraint"), (whole[:1], "pointConstraint"), (whole[1:2], "orientConstraint"), (whole[2:], "scaleConstraint"), (whole, "scaleConstraint")):
            with self.subTest(kind, channels=channels):
                self.setUp()
                self.channels = Own(self.SOURCE)
                if channels == whole:  # with no offset: it stands where the hand does
                    self.node("rider", t=(5, 0, 0), r=(0, 0, 90))
                else:
                    self.node("rider", t=(15.5, 2, 0))
                said = {"maintain_offset": False} if channels == whole else {}
                self.built(self.record("transform/blend", {"id": "/rider", "channels": channels}, [{"role": "space", "id": "/hand"}], name="ride", **said))
                (made,) = [n for n in self.scene.nodes.values() if n.type == kind]
                values = MaEval(self.scene)
                if kind == "scaleConstraint":
                    self.near(values.three(made, "restScale"), (2.0, 3.0, 4.0), 9)
                    continue
                if kind != "orientConstraint":
                    self.near(values.three(made, "restTranslate"), (0.0, 2.0, 0.0), 9)
                if kind != "pointConstraint":
                    self.near(values.three(made, "restRotate"), (0.0, 0.0, math.radians(30.0)), 9)  # read back in radians

    def test_an_offset_the_graph_states_is_written_as_stated(self):
        """Bug/Fixed 2026-12-19: an offset was measured from where the two stood, so one a
        sender holds exactly came back with the pose's noise in it (a tweak group on its
        joint, none set: 6e-5 cm), and a floor under that noise took a dock's real 0.003 cm
        for none. What a source states (``offset``: the driven's frame in its own, a part
        left out none) is what is written, wherever the two stand."""
        for kind, channels, plugs in (
            ("parentConstraint", (), ("target[0].targetOffsetTranslate", "target[0].targetOffsetRotate")),
            ("orientConstraint", ("rotate",), ("offset", "offset")),
        ):
            for held, want in (
                ({}, ((0, 0, 0), (0, 0, 0))),
                ({"translate": [1.874e-05, 2.926e-05, 1.468e-05], "rotate": list(map(math.radians, (10.0, 20.0, 30.0)))}, ((0.001874, 0.002926, 0.001468), (10, 20, 30))),
                ({"rotate": [0.0, 0.0, math.radians(90.0)]}, ((0, 0, 0), (0, 0, 90))),
            ):
                with self.subTest(kind=kind, held=held):
                    self.setUp()
                    self.node("lead", t=(480.6, 100, 56.5))
                    # where the offset has it, a pose's noise off
                    self.node("rider", t=[a + b + 3e-5 for a, b in zip((480.6, 100, 56.5), want[0])], r=[v + 1e-4 for v in want[1]])
                    target = {"id": "/rider", "channels": list(channels) or ["translate", "rotate"]}
                    self.built(self.record("transform/blend", target, [{"role": "space", "id": "/lead", "offset": held}]))
                    (made,) = [n for n in self.scene.nodes.values() if n.type == kind]
                    values = MaEval(self.scene)
                    if kind == "parentConstraint":
                        self.near(values.three(made, plugs[0]), want[0], 12)
                        self.assertTrue(any(want[0]) or not any(values.three(made, plugs[0])))
                    self.near(list(map(math.degrees, values.three(made, plugs[1]))), want[1], 9)
                    if not held:
                        self.assertEqual(tuple(values.three(made, plugs[1])), (0.0, 0.0, 0.0))

    def test_an_average_goes_the_short_way_however_an_offset_is_spelled(self):
        """Bug, fixed 2026-12-23: Maya's *Average* sums turns each on the side its angles give
        it, so an offset the file's axes spelled a full turn on took a mix the long way round
        (a root written into a file up another way). It is the short way the graph means."""
        for name in ("one", "two"):
            self.node(name)
        self.node("rider", r=(0, 0, 175))
        offsets = ((0, 0, 90), (0, 0, -100))
        sources = [{"role": "space", "id": f"/{name}", "offset": {"rotate": list(map(math.radians, turn))}} for name, turn in zip(("one", "two"), offsets)]
        self.built(self.record("transform/blend", {"id": "/rider"}, sources, interp="average"))
        self.near(self.world("rider")[:3], MaMatrix.rotation([0, 0, math.radians(175.0)])[:3])
        self.near(self.world("rider", one__ry=30, two__ry=30)[:3], MaMatrix.mul(MaMatrix.rotation([0, 0, math.radians(175.0)]), MaMatrix.rotation([0, math.radians(30.0), 0]))[:3])

    def test_a_stated_offset_is_in_the_axes_the_graph_states_each_by(self):
        """A joint whose bone's axes are not Maya's (``MaChannels.axes``): an offset the
        graph states between the two bones is the joints' own once each is held in its."""
        turned = [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]  # _Turned's, its own inverse
        self.channels = _Turned(self.SOURCE)
        # the graph's x is the joints' y: a move along it, and a turn about it
        held = {"translate": [0.02, 0.0, 0.0], "rotate": [math.radians(30.0), 0.0, 0.0]}
        move = MaMatrix.vector((2.0, 0.0, 0.0), turned)
        turn = MaMatrix.euler(MaMatrix.product(MaMatrix.inverse(turned), MaMatrix.rotation([math.radians(30.0), 0.0, 0.0]), turned), 0)
        self.node("lead", kind="joint", t=(5, 0, 0))
        self.node("rider", kind="joint", t=[a + b for a, b in zip((5, 0, 0), move)], r=map(math.degrees, turn))
        self.built(self.record("transform/blend", {"id": "/rider", "channels": ["translate", "rotate"]}, [{"role": "space", "id": "/lead", "offset": held}]))
        (made,) = [n for n in self.scene.nodes.values() if n.type == "parentConstraint"]
        values = MaEval(self.scene)
        self.near(values.three(made, "target[0].targetOffsetTranslate"), move, 9)
        self.near(values.three(made, "target[0].targetOffsetRotate"), turn, 9)
        self.assertTrue(any(abs(v) > 1.0 for v in move[1:]) and abs(move[0]) < 1e-9, move)  # along the joints' y

    def test_an_offset_turns_in_the_order_of_what_it_turns(self):
        """Maya reads a constraint's rotate offset in the driven node's own rotate order
        (measured in Maya 2025: orient, parent and aim constraints, all six orders, a
        transform and a joint), and every other order was read as xyz. Fixed: 2026-12-22"""
        held = [math.radians(v) for v in (35.0, -50.0, 70.0)]
        for kind, channels in (("orientConstraint", ["rotate"]), ("parentConstraint", ["translate", "rotate"])):
            for order in range(6):
                for stated in (True, False):  # as a source says it, and measured from where the two stand
                    with self.subTest(kind=kind, order=order, stated=stated):
                        self.setUp()
                        stands = MaMatrix.mul(MaMatrix.rotation(held), MaMatrix.parts(MaEval(self.scene).world(self.hand))[2])
                        rider = self.node("rider", t=(5, 0, 0), r=map(math.degrees, MaMatrix.euler(stands, order)))
                        self.scene.put(rider, "ro", order)
                        source = {"role": "space", "id": "/hand", **({"offset": {"rotate": held}} if stated else {})}
                        self.built(self.record("transform/blend", {"id": "/rider", "channels": channels}, [source]))
                        (made,) = [n for n in self.scene.nodes.values() if n.type == kind]
                        plug = "offset" if kind == "orientConstraint" else "target[0].targetOffsetRotate"
                        self.near(MaMatrix.rotation(MaEval(self.scene).three(made, plug), order), MaMatrix.rotation(held), 6)
                        self.near(self.world("rider")[:3], stands[:3], 6)
                        (record,) = MaRigReading(MaTextScene(self.again())).graph()["records"]
                        self.near([math.radians(v) for v in record["sources"][0]["offset"]["rotate"]], held, 6)

    def test_an_offset_no_source_states_is_measured_whole(self):
        """One measured is what the two show, however small: nothing under it is taken
        for none (the dock's 0.003 cm at 480 cm)."""
        self.node("lead", t=(480.6, 100, 56.5))
        self.node("rider", t=(480.601874, 100.002926, 56.501468))
        self.built(self.record("transform/blend", {"id": "/rider", "channels": ["translate", "rotate"]}, [{"role": "space", "id": "/lead"}]))
        (made,) = [n for n in self.scene.nodes.values() if n.type == "parentConstraint"]
        self.near(MaEval(self.scene).three(made, "target[0].targetOffsetTranslate"), (0.001874, 0.002926, 0.001468), 9)

    def test_with_no_offset_it_goes_to_its_source(self):
        target = {"id": self.path("rod"), "channels": ["translate"]}
        said = self.build(
            self.record("transform/blend", target, [{"role": "space", "id": self.path("hand")}], maintain_offset=False)
        )
        self.assertEqual(said["built"], [])  # it would leave where its source has it
        self.assertIn("from where it stood", said["report"][-1]["detail"]["error"])

    def test_with_no_offset_a_turn_is_its_source_s_in_the_axes_the_graph_states_each_by(self):
        """A joint's axes where its bone's are not Maya's (``MaChannels.axes``), and a
        node's ``rotateAxis``, which a constraint never sees: the offset holds both, so the
        node stands as the graph has it on its source."""
        turned = [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]  # _Turned's, its own inverse
        axis = MaMatrix.rotation([math.radians(-90.0), 0.0, 0.0])
        for kind, between in (("joint", turned), ("transform", axis)):
            for channels in (("rotate",), ("translate", "rotate")):
                with self.subTest(kind=kind, channels=channels):
                    self.setUp()
                    self.channels = _Turned(self.SOURCE)
                    stands = MaMatrix.mul(MaMatrix.inverse(between), MaEval(self.scene).world(self.hand))  # its source's, as its own axes hold it
                    head = self.node("head", kind=kind, t=(5, 0, 0), r=map(math.degrees, MaMatrix.euler(stands, 0)))
                    if kind == "transform":
                        self.scene.put(head, "ra", -90.0, 0.0, 0.0, kind="double3")
                    target = {"id": "/head", "channels": list(channels)}
                    self.built(self.record("transform/blend", target, [{"role": "space", "id": "/hand"}], maintain_offset=False))
                    back = MaMatrix.mul(between, self.world("head", hand__rz=30, hand__tx=9)) if kind == "joint" else self.world("head", hand__rz=30, hand__tx=9)
                    self.near(back[:3], (math.cos(math.radians(30)), math.sin(math.radians(30)), 0))
                    self.near(back[4:7], (-math.sin(math.radians(30)), math.cos(math.radians(30)), 0))
                    self.near(back[12:15], (9, 0, 0) if "translate" in channels else (5, 0, 0))

    def test_two_spaces_by_their_weights(self):
        self.node("foot", t=(0, 0, 4))
        sources = [{"role": "space", "id": self.path(name), "weight": w} for name, w in (("hand", 1.0), ("foot", 3.0))]
        self.built(self.record("transform/blend", {"id": self.path("rod"), "channels": ["translate"]}, sources))
        self.near(self.at("rod"), self.stood[12:15])
        moved = self.at("rod", hand__tx=9)  # four of it, a quarter of the pull
        self.near(moved, [a + b for a, b in zip(self.stood[12:15], (1, 0, 0))])


    def test_two_spaces_a_dial_weighs(self):
        """A space switch: one weight wired from a dial, the other one less it, a record
        driving the constraint's own weight; each as Maya wires one, live."""
        self.node("foot", t=(0, 0, 4))
        dial = self.node("dial")
        self.scene.say(dial, 'addAttr -ci true -k true -sn "follow" -ln "follow" -at "double"')
        own = f"{self.path('rod')}/rod_parentConstraint1"  # an offset for each space
        sources = [
            {"role": "space", "id": self.path("hand"), "weight": {"plug": f"{own}.w0"}},
            {"role": "space", "id": self.path("foot"), "weight": {"plug": "/dial.follow"}},
        ]
        records = [  # the weight first, as a reader may list it
            self.record("channel/linear", f"{own}.w0", [{"role": "a", "plug": "/dial.follow"}], name="weight", scale=-1.0, offset=1.0),
            self.record("transform/blend", {"id": self.path("rod")}, sources, name="blend"),
        ]
        names = [node.name for node in self.scene.nodes.values()]
        graph = {"version": 1, "source": dict(self.SOURCE), "nodes": [{"id": self.path(n)} for n in names] + [{"id": own}], "records": records}
        said = MaRigBuilder(self.scene).build(graph, [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")])
        self.assertCountEqual(said["built"], ["weight", "blend"], said["report"])
        back = self.again()
        made = next(node for node in back.nodes.values() if back.is_a(node, "constraint"))
        self.assertEqual(made.name, "rod_parentConstraint1")
        wired = {at: back.nodes[made.sources[back.long(made, at)][0]] for at in ("w0", "w1")}
        self.assertEqual((wired["w0"].type, wired["w1"].name), ("reverse", "dial"))
        self.near(self.at("rod"), self.stood[12:15])
        for follow, share in ((0.0, 1.0), (0.5, 0.5), (1.0, 0.0)):  # the hand's pull, a share
            with self.subTest(follow=follow):
                moved = self.at("rod", hand__tx=9, dial__follow=follow)
                self.near(moved, [a + b for a, b in zip(self.stood[12:15], (4 * share, 0, 0))])

    def test_a_weight_of_the_same_node_s_other_constraint_stays_that_one_s(self):
        """Of two constraints of one node, one's weight that is the other's, by math or by a wire. Bug, fixed
        2026-12-29: the one built first took the number for its own, or waited on the other as on
        what moves its node, so neither was made, or the keys changed hands."""
        keys = KeyCurve([CurveKey(1.0, 0.0, interpolation="linear"), CurveKey(11.0, 1.0, interpolation="linear")]).to_dict()
        for how, first, other in (("reverse", "placed", "turned"), ("reverse", "turned", "placed"), ("wire", "placed", "turned"), ("wire", "turned", "placed")):
            with self.subTest(how=how, first=first):
                self.setUp()
                plug, own = f"{self.path('rod')}/{first}.w0", f"{self.path('rod')}/{other}.w0"
                weights = {first: plug, other: own if how == "reverse" else plug}
                records = [
                    self.record("transform/blend", {"id": self.path("rod"), "channels": [family]}, [{"role": "space", "id": self.path("hand"), "weight": {"plug": weights[name]}}], name=name, maintain_offset=True) | {"name": name}
                    for name, family in (("placed", "translate"), ("turned", "rotate"))
                ]
                records += [self.record("channel/linear", own, [{"role": "a", "plug": plug}], name="back", scale=-1.0, offset=1.0)] if how == "reverse" else []
                nodes = [{"id": self.path(node.name)} for node in self.scene.nodes.values()]
                nodes += [{"id": plug.rpartition(".")[0], "attrs": {"w0": {"type": "double", "value": 0.0, "keys": keys}}}, *([{"id": own.rpartition(".")[0]}] if how == "reverse" else [])]
                said = MaRigBuilder(self.scene).build({"version": 1, "source": dict(self.SOURCE), "nodes": nodes, "records": records}, [node for node in self.scene.nodes.values() if self.scene.is_a(node, "transform")])
                self.assertCountEqual(said["built"], [record["id"] for record in records], said["report"])
                back = self.again()
                fed = {name: back.nodes[back.find(name)[0].sources[back.long(back.find(name)[0], "w0")][0]] for name in ("placed", "turned")}
                self.assertEqual((fed[first].type, fed[other].type if how == "reverse" else fed[other].name), ("animCurveTU", "reverse" if how == "reverse" else first))

    def test_a_turn_whose_weight_stands_at_none_as_it_is_built(self):
        """Bug, fixed 2026-12-29: an orient constraint none of whose weights holds at the frame of the save was a
        fault, for its offset was measured off what mixes the turns of those that do."""
        rises = KeyCurve([CurveKey(1.0, 0.0, interpolation="linear"), CurveKey(11.0, 1.0, interpolation="linear")]).to_dict()
        source = {"role": "space", "id": self.path("hand"), "weight": {"keys": rises}, "offset": {"rotate": [0.0, 0.0, 0.5]}}
        said = self.build(self.record("transform/blend", {"id": self.path("rod"), "channels": ["rotate"]}, [source], compose="independent", maintain_offset=True))
        self.assertEqual(said["baked"], [], said["report"])
        self.assertEqual([node.type for node in self.again().nodes.values() if node.type == "orientConstraint"], ["orientConstraint"])

    def test_a_weight_keyed_in_time_holds_its_keys(self):
        """A space switch keyed on its constraint's weights: each weight is its keys, both
        ways, and the constraint plays them. A key read as the weight it stood at baked the
        whole rig. Fixed: 2026-12-21"""
        first = KeyCurve([CurveKey(1.0, 1.0, interpolation="linear"), CurveKey(11.0, 0.0, interpolation="linear")])
        second = first.with_values_mapped(-1.0, 1.0)
        for kind, channels in (("pointConstraint", ["translate"]), ("orientConstraint", ["rotate"]), ("aimConstraint", [])):
            with self.subTest(kind):
                self.setUp()
                self.node("hold", t=(0, 9, 0), r=(0, 40, 0))
                driven = "rod" if kind != "aimConstraint" else self.node("eye").name  # it looks down its X at the hand
                role = "target" if kind == "aimConstraint" else "space"
                sources = [{"role": role, "id": self.path(name), "weight": {"keys": curve.to_dict()}} for name, curve in (("hand", first), ("hold", second))]
                if kind == "aimConstraint":
                    record = self.record("transform/aim", {"id": "/eye"}, sources, aim_axis=[1, 0, 0])
                else:
                    record = self.record("transform/blend", {"id": self.path("rod"), "channels": channels}, sources, maintain_offset=True)
                self.built(record)
                back = self.again()
                (made,) = [node for node in back.nodes.values() if node.type == kind]
                wired = [back.nodes[made.sources[back.long(made, at)][0]] for at in ("w0", "w1")]
                self.assertEqual([(curve.type, curve.name) for curve in wired], [("animCurveTU", f"{driven}_{kind}1_{weight}") for weight in ("handW0", "holdW1")])
                (read,) = [r for r in MaRigReading(MaTextScene(back)).graph()["records"] if r["op"] in ("blend", "aim")]
                held = [KeyCurve.from_dict(source["weight"]["keys"]) for source in read["sources"]]
                self.assertTrue(RigGraph.shares(held))
                self.near([held[0].evaluate(t) for t in (1, 6, 11)], [1, 0.5, 0])
                if kind == "pointConstraint":
                    self.near([b - a for a, b in zip(self.at("rod"), self.at("rod", 6.0))], (-2.5, 4.5, 0))

    def test_math_reads_a_number_keyed_in_time_by_its_curve(self):
        """How strong a constraint is and whether it works are one number in Maya, their product:
        a curve wired into a math node, which lost its keys both ways. Added: 2026-12-24"""
        strength = KeyCurve([CurveKey(1.0, 0.2, interpolation="linear"), CurveKey(11.0, 1.0, interpolation="linear")])
        off = {"plug": "/dial.off", "role": "off"}
        self.node("dial")
        self.scene.give(self.scene.find("dial")[0], "off", 0.25)
        source = {"role": "influence0", "weight": {"keys": strength.to_dict()}}
        self.built(self.record("channel/expr", f"{self.path('rod')}.follow", [source, off], expr="influence0 * (1.0 - off)"))
        back = self.again()
        curves = [node for node in back.nodes.values() if node.type == "animCurveTU"]
        self.assertEqual(len(curves), 1)
        values = MaEval(back)
        for frame, want in ((1.0, 0.15), (6.0, 0.45), (11.0, 0.75)):
            values.go(frame)
            self.assertAlmostEqual(values.number(back.find("rod")[0], "follow"), want)
        (read,) = MaRigReading(MaTextScene(back)).graph()["records"]
        self.assertEqual(read["op"], "expr")
        (keyed,) = [given["weight"]["keys"] for given in read["sources"] if "weight" in given]
        self.near([KeyCurve.from_dict(keyed).evaluate(t) for t in (1, 6, 11)], [0.2, 0.6, 1.0])

    def test_two_weights_that_always_add_up_to_one_are_one_share(self):
        first = KeyCurve([CurveKey(1.0, 1.0), CurveKey(11.0, 0.0)])
        self.assertTrue(RigGraph.shares([first, first.with_values_mapped(-1.0, 1.0)]))
        self.assertFalse(RigGraph.shares([first, first]))
        self.assertFalse(RigGraph.shares([first]))
        self.assertFalse(RigGraph.shares([first, KeyCurve([CurveKey(1.0, 0.0), CurveKey(9.0, 1.0)])]))

    def test_a_weight_that_cannot_be_driven_takes_its_constraint_back(self):
        own = f"{self.path('rod')}/rod_parentConstraint1"
        sources = [{"role": "space", "id": self.path("hand"), "weight": {"plug": f"{own}.w0"}}]
        records = [
            self.record("transform/blend", {"id": self.path("rod")}, sources, name="blend"),
            self.record("channel/linear", f"{own}.w0", [{"role": "a", "plug": "/nobody.follow"}], name="weight", scale=-1.0, offset=1.0),
        ]
        names = [node.name for node in self.scene.nodes.values()]
        before = sorted(names)
        graph = {"version": 1, "source": dict(self.SOURCE), "nodes": [{"id": self.path(n)} for n in names] + [{"id": own}], "records": records}
        said = MaRigBuilder(self.scene).build(graph, [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")])
        self.assertEqual(said["built"], [])
        self.assertEqual(sorted(node.name for node in self.scene.nodes.values()), before)

class TestUnits(unittest.TestCase):
    def test_a_length_is_in_every_unit_the_length_table_holds(self):
        for unit, centimeters in ptk.MathUtils.LENGTH_UNIT_FACTORS.items():
            with self.subTest(unit=unit):
                self.assertEqual(ptk.PureMaChannels({"linear_unit": unit}).length(), centimeters)

    def test_or_any_length_told_in_meters(self):
        for meters, centimeters in ((0.01, 1.0), (0.0254, 2.54), (1.0, 100.0)):
            with self.subTest(meters=meters):
                self.assertAlmostEqual(ptk.PureMaChannels({"linear_unit": meters}).length(), centimeters)

    def test_a_length_unit_no_table_holds_is_refused_by_its_name(self):
        with self.assertRaisesRegex(ValueError, "furlong"):
            ptk.PureMaChannels({"linear_unit": "furlong"})


class _Turned(ptk.PureMaChannels):
    """A writer whose joints stand turned from its bones: a joint's X runs down its chain
    where its bone's Y does, its Y is the bone's X, its Z the bone's minus Z."""

    def axes(self, node):
        return ((0, 1, 0), (1, 0, 0), (0, 0, -1)) if node.type == "joint" else None


class _Metered(_Turned):
    """A turned writer whose graph counts in meters: a length is a hundred of the file's."""

    def length(self, space=None):
        return 100.0


class TestAim(_Case):
    def setUp(self):
        super().setUp()
        self.node("goal", t=(0, 0, 10))
        self.node("eye", t=(0, 0, 0), r=(0, -90, 0))  # its x looks down z at the goal

    def aim(self, **params):
        sources = [{"role": "target", "id": "/goal"}, *params.pop("more", ())]
        self.built(self.record("transform/aim", {"id": "/eye"}, sources, **{"aim_axis": [1, 0, 0], "up_axis": [0, 1, 0], **params}))

    def test_it_looks_at_its_target(self):
        self.aim(up_ref={"kind": "axis", "vector": [0, 1, 0]})
        seen = self.world("eye", goal__tx=10)
        self.near(seen[:3], (math.sqrt(0.5), 0, math.sqrt(0.5)))
        self.near(seen[4:7], (0, 1, 0))

    def test_a_direction_in_a_bone_s_axes_is_held_in_its_joint_s(self):
        """Its aim and its up, stated in the bone's axes, are its joint's as the file holds
        them (``MaChannels.axes``)."""
        self.setUp()
        self.scene.drop(self.scene.find("eye")[0].id)
        self.node("eye", kind="joint", t=(0, 0, 0), r=(0, -90, 0))
        self.channels = _Turned(self.SOURCE)
        sources = [{"role": "target", "id": "/goal"}]
        self.built(self.record("transform/aim", {"id": "/eye"}, sources, aim_axis=[0, 1, 0], up_axis=[1, 0, 0], up_ref={"kind": "axis", "vector": [0, 1, 0]}))
        seen = self.world("eye", goal__tx=10)
        self.near(seen[:3], (math.sqrt(0.5), 0, math.sqrt(0.5)))
        self.near(seen[4:7], (0, 1, 0))

    def test_a_direction_is_one_its_rotate_axis_has_yet_to_turn(self):
        """An aim turns ``rotate``: the axis it points is the node's own with its
        ``rotateAxis`` still to come, so the node's own axis is the one that looks."""
        eye, looking = self.scene.find("eye")[0], [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1]  # its y at the goal, its x up
        before = MaMatrix.mul(MaMatrix.inverse(MaMatrix.rotation([math.radians(-90.0), 0.0, 0.0])), looking)
        self.scene.put(eye, "ra", -90.0, 0.0, 0.0, kind="double3")
        self.scene.put(eye, "r", *map(math.degrees, MaMatrix.euler(before, 0)), kind="double3")
        sources = [{"role": "target", "id": "/goal"}]
        self.built(self.record("transform/aim", {"id": "/eye"}, sources, aim_axis=[0, 1, 0], up_axis=[1, 0, 0], up_ref={"kind": "axis", "vector": [0, 1, 0]}))
        seen = self.world("eye", goal__tx=10)
        self.near(seen[4:7], (math.sqrt(0.5), 0, math.sqrt(0.5)))
        self.near(seen[:3], (0, 1, 0))

    def test_what_it_builds_is_read_back_in_the_node_s_own_axes(self):
        """The file holds an aim's axes with the node's ``rotateAxis`` still to come; a reader
        states them in the node's own, as the graph does. With no up reference Maya uses no
        up axis, so none is read (the file's is whatever was left there)."""
        eye, looking = self.scene.find("eye")[0], [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1]
        before = MaMatrix.mul(MaMatrix.inverse(MaMatrix.rotation([math.radians(-90.0), 0.0, 0.0])), looking)
        self.scene.put(eye, "ra", -90.0, 0.0, 0.0, kind="double3")
        self.scene.put(eye, "r", *map(math.degrees, MaMatrix.euler(before, 0)), kind="double3")
        sources = [{"role": "target", "id": "/goal"}]
        self.built(self.record("transform/aim", {"id": "/eye"}, sources, aim_axis=[0, 1, 0], up_axis=[1, 0, 0], up_ref={"kind": "axis", "vector": [0, 1, 0]}))
        (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "aim"]
        self.near(read["params"]["aim_axis"], (0, 1, 0))
        self.near(read["params"]["up_axis"], (1, 0, 0))
        self.setUp()
        self.aim()
        (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "aim"]
        self.assertEqual(read["params"], {"aim_axis": [1.0, 0.0, 0.0]})

    def test_an_aim_another_app_says_by_its_own_axes_is_said_by_the_node_s(self):
        """Another app aims by two of its own six axes and a turn after. Where that turn takes
        them onto two of this node's six, the aim is by those, with no offset: said by the
        nearest two and an offset, it stood a quarter turn off in the one pose nothing but
        the axes themselves tells, along its up. Added: 2026-12-29"""
        turn = (20.0, -35.0, 50.0)
        rows = MaMatrix.rotation([math.radians(v) for v in turn])
        up = {"kind": "axis", "vector": [0, 1, 0]}
        self.aim(aim_axis=rows[0:3], up_axis=rows[4:7], offset={"rotate": [math.radians(v) for v in turn]}, up_ref=up)
        made = next(node for node in self.scene.nodes.values() if node.type == "aimConstraint")
        values = MaEval(self.scene)
        self.assertEqual([list(values.three(made, name)) for name in ("aimVector", "upVector", "offset")], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        across = MaMatrix.rotation([0.0, math.radians(90.0), 0.0])  # one a person set, by two of its six, stays as it is
        aim, above, after = MaRigBuilder._squared([1, 0, 0], [0, 1, 0], across)
        self.assertEqual((aim, above), ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
        self.near(after, across)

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

    def test_several_targets_are_one_aim_at_their_weighted_mean(self):
        """Maya aims at the weighted mean of its targets: an aim at several is one constraint
        of each, read back as the record it was built from."""
        self.node("other", t=(0, 0, 20))  # their mean stands where the eye looks
        sources = [{"role": "target", "id": "/goal", "weight": 0.75}, {"role": "target", "id": "/other", "weight": 0.25}]
        self.built(self.record("transform/aim", {"id": "/eye"}, sources, aim_axis=[1, 0, 0], up_axis=[0, 1, 0], up_ref={"kind": "axis", "vector": [0, 1, 0]}))
        (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "aim"]
        self.assertEqual([(s["id"], s["role"], s["weight"]) for s in read["sources"]], [("/goal", "target", 0.75), ("/other", "target", 0.25)])
        mean = (7.5, 0.0, 12.5)  # the goal moved to (10, 0, 10)
        self.near(self.world("eye", goal__tx=10)[:3], [v / math.sqrt(MaMatrix.dot(mean, mean)) for v in mean])

    def test_with_no_up_it_turns_the_short_way(self):
        """Blender's Damped Track: the least turn that points it, in its parent's space."""
        self.aim()
        seen = self.world("eye", goal__tx=10)
        self.near(seen[:3], (math.sqrt(0.5), 0, math.sqrt(0.5)))


    def test_an_offset_turns_it_after_the_aim(self):
        """Maya's *maintain offset*: the constraint aims, then turns the node by its offset,
        about the axes the aim gave it and in the node's own rotate order (measured in Maya
        2025). It was read as none of ours, and what it turned arrived baked. The record
        says it in the node's whole axes, its ``rotateAxis`` in them. Fixed: 2026-12-22"""
        held, axis = [math.radians(v) for v in (20.0, 35.0, -15.0)], [0.0, 25.0, 40.0]
        for ref in ({"kind": "axis", "vector": [0, 1, 0]}, None):
            for order, axes in ((0, None), (3, None), (4, axis)):
                with self.subTest(ref=ref, order=order, axes=axes):
                    self.setUp()
                    eye = self.scene.find("eye")[0]
                    self.scene.put(eye, "ro", order)
                    whole = MaMatrix.rotation([math.radians(v) for v in axes or (0, 0, 0)])
                    # with no offset, its x at the goal: with no up, by the least turn of what turns its ``rotate``
                    looks = MaEval(self.scene).world(eye) if ref else MaMatrix.mul(whole, MaMatrix.between(MaMatrix.vector((1, 0, 0), whole), (0, 0, 1)))
                    self.scene.put(eye, "ra", *(axes or (0, 0, 0)), kind="double3")
                    stands = MaMatrix.mul(MaMatrix.rotation(held), looks)
                    self.scene.put(eye, "r", *map(math.degrees, MaMatrix.euler(MaMatrix.mul(MaMatrix.inverse(whole), stands), order)), kind="double3")
                    self.aim(offset={"rotate": held}, **({"up_ref": ref} if ref else {}))
                    self.near(self.world("eye")[:3], stands[:3], 5)
                    if ref:
                        turned = MaMatrix.mul(MaMatrix.rotation(held), [math.sqrt(0.5), 0, math.sqrt(0.5), 0, 0, 1, 0, 0, -math.sqrt(0.5), 0, math.sqrt(0.5), 0, 0, 0, 0, 1])
                        self.near(self.world("eye", goal__tx=10)[:3], turned[:3], 5)
                    (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "aim"]
                    if axes and ref:  # said as Maya's own does: by two of the node's own axes, and what is left a turn
                        made = next(node for node in self.scene.nodes.values() if node.type == "aimConstraint")
                        self.assertEqual([sorted(map(abs, MaEval(self.scene).three(made, name))) for name in ("aimVector", "upVector")], [[0.0, 0.0, 1.0]] * 2)
                    else:
                        self.near([math.radians(v) for v in read["params"]["offset"]["rotate"]], held, 6)

    def test_where_it_lies_along_its_up_is_said(self):
        """Another app's aim may say which way its up turns where it lies along the up it is
        turned by: Maya has no word for it, so the constraint is marked and read back so."""
        along = {"kind": "axis", "vector": [0.0, 1.0, 0.0], "along": [0.0, 0.0, 1.0]}
        self.aim(up_ref=along)
        (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "aim"]
        self.assertEqual(read["params"]["up_ref"], along)


class TestStack(_Case):
    """Constraints of another app that Maya has none of: one expression of what they compute."""

    def setUp(self):
        super().setUp()
        self.node("lead", t=(4, 2, 6))
        self.node("held", t=(1, 1, 1))
        self.key(self.scene.find("held")[0], "tx", (1.0, 1.0), (10.0, 5.0))
        program = "\n".join(f"O[{k}] = {'1.0' if k in (0, 4, 8) else '0.0'}" for k in range(9))
        program += "".join(f"\nO[{9 + k}] = I[{1 + k}] * I[0]" for k in range(3))
        places = [{"role": f"I{1 + k}", "id": "/lead", "measure": "place", "part": f"t{axis}"} for k, axis in enumerate("xyz")]
        held = [{"type": "TRANSFORM", "name": "2 of it", "influence": "I0", "settings": {"to_min_x": 0.5}, "target": "I1"}]
        self.stack = self.record("transform/stack", {"id": "/held", "channels": ["offset_parent"]}, [{"role": "I0", "weight": 0.5}, *places], program=program, constraints=held)

    def wrong(self, record):
        """What the schema says against a graph of *record*."""
        return RigGraph.from_dict({"version": 1, "source": self.SOURCE, "nodes": [{"id": "/lead"}, {"id": "/held"}], "records": [record]}).problems()

    def test_it_stands_where_they_put_it_its_own_keys_beneath(self):
        self.built(self.stack, linear_unit="cm")
        for frame in (1.0, 10.0):
            self.near(self.world("held", frame)[12:15], (2, 1, 3))
        self.near(self.world("held", 10.0, lead__tx=8)[12:15], (4, 1, 3))
        held = self.scene.find("held")[0]
        self.assertEqual(self.scene.nodes[held.sources["translateX"][0]].type, "animCurveTL")
        self.assertEqual(self.near(MaEval(self.scene).three(held, "translate"), (1, 1, 1)), None)

    def test_it_is_read_back_by_the_other_app_s_words(self):
        """Each constraint, its strength the expression's own number, whatever moved since."""
        self.built(self.stack, linear_unit="cm")
        back = self.again()
        made = next(node for node in back.nodes.values() if MaEval.STACK in node.added)
        back.put(made, "w0", 0.25)
        (read,) = MaRigReading(MaTextScene(back)).graph()["records"]  # its nodes are its own, no record of theirs
        self.assertEqual(read["op"], "stack")
        self.assertEqual(read["target"], {"id": "/held", "channels": ["offset_parent"]})
        (held,) = read["params"]["constraints"]
        self.assertEqual((held["type"], held["name"], held["settings"]), ("TRANSFORM", "2 of it", {"to_min_x": 0.5}))
        by = {source["role"]: source for source in read["sources"]}
        self.assertEqual((by[held["influence"]]["weight"], by[held["target"]]["id"]), (0.25, "/lead"))
        self.assertEqual(self.wrong(read), [])

    def test_a_setting_that_plays_or_is_read_is_a_number_of_what_plays_it(self):
        """Bug, fixed 2026-12-29: a constraint of another app's with a setting keys or a rig play had
        no word, and what read one of its settings read nothing."""
        keys = {"keys": KeyCurve([CurveKey(1.0, 0.0), CurveKey(10.0, 3.0)]).to_dict()}
        plug = "/held/2_of_it.far_5"
        settings = {"to_min_x": 0.5, "shift": [0.0, {"role": "I4"}, 0.0], "far": {"role": "I5"}}
        (held,), params = self.stack["params"]["constraints"], self.stack["params"]
        program = params["program"].replace("O[10] = ", "O[10] = I[4] + ").replace("O[11] = ", "O[11] = I[5] + ")
        stack = {**self.stack, "sources": [*self.stack["sources"], {"role": "I4", "weight": keys}, {"role": "I5", "weight": {"plug": plug}}], "params": {"program": program, "constraints": [{**held, "settings": settings}]}}
        self.assertIn("rec: it reads I5, no source of its", self.wrong({**stack, "sources": stack["sources"][:-1]}))
        self.node("reads")
        reads = {**self.record("channel/linear", "/reads.translate.x", [{"plug": plug, "role": "a"}], scale=2.0, offset=0.0), "id": "reads"}
        nodes = [{"id": "/held/2_of_it", "path": "2 of it", "kind": "transform", "attrs": {"far_5": {"type": "double", "value": 0.25}}}]
        self.built(stack, reads, nodes=nodes, linear_unit="cm")
        for frame, y in ((1.0, 1), (10.0, 4)):
            self.near((*self.world("held", frame)[12:15], self.at("reads", frame)[0]), (2, y, 3.25, 0.5))
        back = self.again()
        graph = RigGraph.from_dict(MaRigReading(MaTextScene(back)).graph())
        self.assertEqual((graph.problems(), MaUnread(back, MaEval(back)).motion()), ([], {}))
        (read,) = [record for record in graph.records if record.op == "stack"]
        by, told = {source["role"]: source.get("weight") for source in read.sources}, read.params["constraints"][0]["settings"]
        self.assertEqual({**told, "shift": told["shift"][::2], "far": None}, {"to_min_x": 0.5, "shift": [0.0, 0.0], "far": None})
        curve = KeyCurve.from_dict(by[told["shift"][1]["role"]]["keys"])
        self.assertEqual([(key.time, key.value) for key in curve.keys], [(1.0, 0.0), (10.0, 3.0)])
        (other,) = [record for record in graph.records if record.shape == "channel"]
        self.assertEqual((by[told["far"]["role"]], graph.held(other.sources[0]["plug"])), ({"plug": other.sources[0]["plug"]}, 0.25))

    def sized(self, name, by, **how):
        """The node *name* left where it stands, its size along x the place of *by* on x."""
        program = "\n".join(f"O[{k}] = {'1.0' if k in (4, 8) else '0.0'}" for k in range(1, 9))
        program += "\nO[0] = I[0] * I[1]" + "".join(f"\nO[{9 + k}] = I[{2 + k}]" for k in range(3))
        places = [{"role": "I1", "id": f"/{by}", "measure": "place", "part": "tx", **how}]
        places += [{"role": f"I{2 + k}", "id": f"/{name}", "measure": "place", "part": f"t{axis}", "own": True} for k, axis in enumerate("xyz")]
        held = [{"type": "TRANSFORM", "name": "size", "influence": "I0", "settings": {}, "target": "I1", "stays": True}]
        target = {"id": f"/{name}", "channels": ["offset_parent"]}
        return self.record("transform/stack", target, [{"role": "I0", "weight": 1.0}, *places], program=program, constraints=held)

    def test_two_that_read_where_each_other_s_own_channels_stand_them_are_no_loop(self):
        """Bug: that place was read off the node's matrix, which its turn is a part of: two that
        aim at each other were a loop, which Maya works out a step late. It is the node's
        translate in what the node hangs under, as an aim constraint reads its target.
        Fixed: 2026-12-24"""
        said = self.build(self.sized("held", "lead", own=True), {**self.sized("lead", "held", own=True), "id": "other"}, linear_unit="cm")
        self.assertEqual(len(said["built"]), 2, said["report"])
        self.assertEqual({node.type for node in self.scene.nodes.values()} & {"pointMatrixMult", "decomposeMatrix"}, {"pointMatrixMult"})
        for frame, x in ((1.0, 1), (10.0, 5)):
            held, lead = self.world("held", frame), self.world("lead", frame)
            self.near((*held[12:15], *lead[12:15], held[0], lead[0]), (x, 1, 1, 4, 2, 6, 4, x))
        back = self.again()
        self.assertFalse(any(MaEval(back).loop(back.find(name)[0]) for name in ("held", "lead")))
        read = {record["target"]["id"]: record["sources"][1:] for record in MaRigReading(MaTextScene(back)).graph()["records"]}
        self.assertEqual(read["/held"], self.sized("held", "lead", own=True)["sources"][1:])

    def test_what_it_reads_is_read_back_in_a_file_of_another_unit(self):
        """Bug: a place goes through Maya's unit conversion in a scene of inches, and was not read
        past it: the record named a source it did not have. Fixed: 2026-12-24"""
        self.scene.shown = {"linear": "in"}
        self.built(self.sized("held", "lead", own=True), linear_unit="cm")
        self.assertIn("unitConversion", {node.type for node in self.scene.nodes.values()})
        (read,) = MaRigReading(MaTextScene(self.again())).graph()["records"]
        self.assertEqual(read["sources"][1:], self.sized("held", "lead", own=True)["sources"][1:])

    def test_one_that_would_follow_from_itself_is_refused(self):
        """Two that read where the other stands, whatever stands it there: the one that would
        close the loop is not built, the other plays. Fixed: 2026-12-24"""
        said = self.build(self.sized("held", "lead"), {**self.sized("lead", "held"), "id": "other"}, linear_unit="cm")
        (failed,) = [entry for entry in said["report"] if entry["kind"] == "failed"]
        self.assertEqual(sorted((*said["built"], failed["record"])), ["other", "rec"])
        self.assertIn("follows from itself", failed["detail"]["error"])
        held, lead = self.world("held", 10.0)[0], self.world("lead", 10.0)[0]
        self.near((held, lead), (4, 1) if failed["record"] == "other" else (1, 5))

    def test_one_that_reads_nothing_it_names_is_refused(self):
        self.assertEqual(self.wrong(self.stack), [])
        for params in ({"constraints": []}, {"constraints": [{"type": "TRANSFORM", "influence": "I9"}]}, {"program": "O[0] = I[0]"}):
            with self.subTest(params=params):
                self.assertTrue(self.wrong({**self.stack, "params": {**self.stack["params"], **params}}))

    def test_a_node_its_offset_parent_moves_already_is_left(self):
        self.scene.wire(self.scene.find("lead")[0], "wm", self.scene.find("held")[0], "opm")
        said = self.build(self.stack, linear_unit="cm")
        self.assertEqual(said["built"], [])
        self.assertEqual([node.name for node in self.scene.nodes.values() if node.type == "expression"], [])

    def test_a_still_frame_beneath_it_is_what_its_channels_count_from(self):
        """Bug, fixed 2026-12-27: a node with a still offset parent matrix (what an object hangs in
        under a turned parent) was refused, or had that counted into its channels, which its
        constraints in Local Space count without."""
        turned = [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 5, 0, 0, 1]
        self.scene.put(self.scene.find("held")[0], "opm", *turned, kind="matrix")
        for spot in (True, False):  # off its point alone, and off its whole place
            with self.subTest(spot=spot):
                own = [{**source, "id": "/held", "own": True} if "id" in source else source for source in self.stack["sources"]]
                own += [] if spot else [{**own[-1], "role": "I4", "part": "rz"}]
                program = self.stack["params"]["program"].replace(" * I[0]", "") + ("" if spot else "\nO[11] = I[3] + I[4]")
                self.built({**self.stack, "sources": own, "params": {**self.stack["params"], "program": program}}, linear_unit="cm")
                self.near(self.world("held", 10.0)[12:15], (4, 5, 1 if spot else 1 + math.pi / 2))
                back = self.again()
                self.assertEqual(MaStill(MaTextScene(self.again())).fold(), [])  # none of it is a number by way of nodes
                values, held = MaEval(back), back.find("held")[0]
                self.near(values.counts_from(held), turned)
                with values.unsolved():
                    self.near(values.world(held)[12:15], (4, 1, 1))
                self.builder.remove("rec")


class TestIdle(_Case):
    """Constraints of another app that move nothing: kept on a node that moves nothing."""

    def setUp(self):
        super().setUp()
        self.node("lead", t=(4, 2, 6))
        self.node("pole")
        self.key(self.node("held", t=(1, 1, 1)), "tx", (1.0, 1.0), (10.0, 5.0))
        keys = KeyCurve([CurveKey(1.0, 0.0), CurveKey(10.0, 1.0)]).to_dict()
        kept = [
            {"type": "IK", "name": "IK", "influence": "I0", "settings": {"chain_count": 2}, "at": 1, "mute": True, "target": "T0", "pole": "T1"},
            {"type": "ARMATURE", "name": "2 of it", "influence": "I1", "settings": {}, "at": 3, "mute": False, "targets": [["T0", 0.25], ["T1", 0.5]]},
        ]
        sources = [{"role": "I0", "weight": {"keys": keys}}, {"role": "I1", "weight": 1.0}, {"role": "T0", "id": "/lead"}, {"role": "T1", "id": "/pole"}]
        self.idle = self.record("idle/stack", {"id": "/held"}, sources, constraints=kept)

    def read(self, scene):
        """The one idle record of *scene*, and what the schema and the census say of all."""
        data = MaRigReading(MaTextScene(scene)).graph()
        graph = RigGraph.from_dict(data)
        self.assertEqual((graph.problems(), graph.coverage()["unaccounted"], graph.coverage()["uncensused"]), ([], 0, {}))
        (read,) = [r for r in data["records"] if r["shape"] == "idle"]
        return read

    def test_it_moves_nothing_and_is_read_back_as_it_was(self):
        self.built(self.idle, linear_unit="cm")
        for frame, x in ((1.0, 1), (10.0, 5)):
            self.near(self.at("held", frame), (x, 1, 1))
        read = self.read(self.again())
        self.assertEqual((read["target"], read["params"], read["sources"][1:]), ({"id": "/held"}, self.idle["params"], self.idle["sources"][1:]))
        curve = KeyCurve.from_dict(read["sources"][0]["weight"]["keys"])
        self.assertEqual([(key.time, key.value) for key in curve.keys], [(1.0, 0.0), (10.0, 1.0)])

    def test_how_strongly_one_would_act_is_read_as_any_number(self):
        """Bug, fixed 2026-12-29: what read it came baked, for a ``network`` node was one only Maya works out."""
        self.node("reads", t=(0, 1.5, 0))
        plugs = {name: f"/held/Held.{name}" for name in ("w0", "w1")}
        keys = self.idle["sources"][0]["weight"]
        idle = {**self.idle, "sources": [{"role": "I0", "weight": {"plug": plugs["w0"]}}, {"role": "I1", "weight": {"plug": plugs["w1"]}}, *self.idle["sources"][2:]]}
        nodes = [{"id": "/held/Held", "path": "Held", "kind": "transform", "attrs": {"w0": {"type": "double", "value": 0.0, **keys}, "w1": {"type": "double", "value": 0.75}}}]
        reads = [{**self.record("channel/linear", f"/reads.translate.{axis}", [{"plug": plug, "role": "a"}], scale=2.0, offset=0.0), "id": axis} for axis, plug in zip("xy", plugs.values())]
        self.built(idle, *reads, nodes=nodes, linear_unit="cm")
        for frame, x in ((1.0, 0), (10.0, 2)):
            self.near(self.at("reads", frame), (x, 1.5, 0))
        back = self.again()
        graph = RigGraph.from_dict(MaRigReading(MaTextScene(back)).graph())
        self.assertEqual((graph.problems(), MaUnread(back, MaEval(back)).motion()), ([], {}))
        (kept,) = [record for record in graph.records if record.shape == "idle"]
        said = [source["weight"]["plug"] for source in kept.sources[:2]]
        self.assertEqual([record.sources[0]["plug"] for record in graph.records if record.shape == "channel"], said)
        self.assertEqual((sorted(graph.held(said[0])), graph.held(said[1])), (["keys"], 0.75))

    def test_a_setting_that_plays_stays_with_it(self):
        """Bug, fixed 2026-12-29: one switched off lost the keys of its settings."""
        keys = {"keys": KeyCurve([CurveKey(1.0, 0.5), CurveKey(10.0, 1.5)]).to_dict()}
        first, second = self.idle["params"]["constraints"]
        idle = {**self.idle, "sources": [*self.idle["sources"], {"role": "I2", "weight": keys}], "params": {"constraints": [{**first, "settings": {"chain_count": 2, "far": {"role": "I2"}}}, second]}}
        self.built(idle, linear_unit="cm")
        read = self.read(self.again())
        self.assertEqual(read["params"], idle["params"])
        (weight,) = [source["weight"] for source in read["sources"] if source["role"] == "I2"]
        self.assertEqual([(key.time, key.value) for key in KeyCurve.from_dict(weight["keys"]).keys], [(1.0, 0.5), (10.0, 1.5)])

    def test_a_number_maya_leaves_unsaid_at_its_default_is_that(self):
        self.built(self.idle, linear_unit="cm")
        back = self.again()
        kept = next(node for node in back.nodes.values() if node.type == "network")
        for name in [name for name in kept.values if name.endswith("W1")]:
            del kept.values[name]
        self.assertEqual(self.read(back)["sources"][1]["weight"], 1.0)

    def test_what_it_read_and_is_gone_it_reads_no_more(self):
        """A node deleted in Maya takes its link along: the constraint stays, given one thing less. Of
        those one rides together its row stays, empty, as Blender leaves that of an object deleted
        there, which turns the whole of it off (measured in 5.1): with no such row it would move the
        node by the rest."""
        self.built(self.idle, linear_unit="cm")
        back = self.again()
        kept = next(node for node in back.nodes.values() if node.type == "network")
        back.unwire([(kept, f"{MaEval.KEPT_READS}[1]")])
        read = self.read(back)
        self.assertEqual([source["role"] for source in read["sources"]], ["I0", "I1", "T0"])
        first, second = read["params"]["constraints"]
        self.assertEqual((first["target"], first.get("pole"), second["targets"]), ("T0", None, [["T0", 0.25], ["", 0.5]]))

    def test_one_switched_off_in_the_file_holds_its_node_at_nothing(self):
        """Maya 2025 opens a constraint whose node state is not *Normal* with its outputs at
        their defaults: what it is on stands there, its own keys unplayed. It is no driver the
        graph has a word for, and what it does is known. Fixed: 2026-12-22"""
        self.key(self.scene.find("lead")[0], "tx", (1.0, 4.0), (10.0, 14.0))
        lead = self.scene.find("lead")[0]
        for kind, reads, op, stands in (("point", "t", "translate", (0, 0, 0)), ("scale", "s", "scale", (1, 1, 1)), ("aim", "t", "rotate", (0, 0, 0))):
            with self.subTest(kind):
                on = self.node(f"on_{kind}", t=(1, 2, 3), r=(10, 20, 30))
                self.scene.put(on, "s", 2.0, 2.0, 2.0, kind="double3")
                held = self.scene.make(f"{kind}Constraint", f"{on.name}_{kind}Constraint1", on)
                self.scene.wire(lead, reads, held, f"tg[0].t{reads}")
                self.scene.wire(lead, "pm", held, "tg[0].tpm")
                for axis in "xyz":
                    self.scene.wire(held, f"c{op[0]}{axis}", on, f"{op[0]}{axis}")
                self.scene.put(held, "nodeState", 1)
                back = self.again()
                values = MaEval(back)
                for frame in (1.0, 10.0):
                    values.go(frame)
                    self.near(values.three(back.find(on.name)[0], op), stands)
                data = MaRigReading(MaTextScene(back)).graph()
                self.assertEqual([(r["shape"], r["target"]["ids"]) for r in data["records"]], [("opaque", [f"/{on.name}"])])
                self.scene.drop(held.id)
                self.scene.drop(on.id)

    def test_it_drives_nothing_a_planner_counts(self):
        """No node it names is one its graph moves, reads or bakes."""
        record = RigGraph.from_dict({"version": 1, "records": [self.idle]}).records[0]
        self.assertEqual((record.target_ids(), record.source_ids(), record.placed_ids()), ([], [], []))
        said = self.build({**self.idle, "op": "none"}, linear_unit="cm")
        self.assertEqual((said["built"], said["baked"]), ([], []))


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

    def test_an_ik_is_its_handle_of_all_it_makes(self):
        """An IK makes its effector before its handle, and what bends it after: of them
        the handle is the IK (``nodes_of``), what a link to the IK is wired to first.
        Added: 2026-12-20"""
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        kinds = [node.type for node in self.builder.nodes_of("rec")]
        self.assertEqual(kinds[0], "ikHandle")
        self.assertIn("ikEffector", kinds[1:])

    def test_an_effector_keeps_the_name_a_person_gave_it(self):
        """A record that says what its effector is called makes one of that name, and the file
        written is read as saying so again.
        Added: 2026-12-21"""
        self.ik(self.chain, "goal", "pole", solver="rotate_plane", effector="wrist_end")
        made = next(node for node in self.builder.nodes_of("rec") if node.type == "ikEffector")
        self.assertEqual(made.name, "wrist_end")
        (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "ik"]
        self.assertEqual(read["params"]["effector"], "wrist_end")

    def test_what_moves_the_end_of_its_chain_by_a_network_is_no_part_of_the_solve(self):
        """Bug: a foot another app's constraint turns by its offset parent matrix, read where the
        chain stands, was wired whole into the effector: Maya solved the constraint with the
        chain, and its parallel evaluation bent the leg up to 144 degrees off. The effector
        takes the foot's own place alone. Fixed: 2026-12-24"""
        words = {"type": "COPY_ROTATION", "influence": "I0", "settings": {}, "target": "I1"}
        sources = [{"role": "I0", "weight": 1.0}, {"role": "I1", "id": self.path("knee"), "measure": "place", "part": "tx"}]
        program = "\n".join(f"O[{k}] = {'1.0 + 0.0 * I[1]' if k in (0, 4, 8) else '0.0'}" for k in range(12))
        chain = self.record("transform/ik", {"chain": self.chain}, [{"role": role, "id": f"/{role}"} for role in ("goal", "pole")], solver="rotate_plane")
        self.built(chain, self.record("transform/stack", {"id": self.path("foot"), "channels": ["offset_parent"]}, sources, "foot", program=program, constraints=[words]))
        (effector,), (foot,) = ([node for node in self.scene.nodes.values() if node.type == "ikEffector"], self.scene.find("foot"))
        self.assertIn("offsetParentMatrix", foot.sources)
        self.assertEqual(set(effector.sources), {"translateX", "translateY", "translateZ"})

    def test_an_ik_is_built_once_what_its_chain_hangs_under_stands(self):
        """Bug, fixed 2026-12-30: of two IKs the one whose goal stands first in the file is built
        first, and what carries its chain (hips a constraint holds to a seat) was no reason to wait:
        the twist it bends by was worked out from hips that stood elsewhere, 146 degrees off."""
        self.node("seat", t=(1, 2, 0), r=(0, 40, 0))
        pelvis = self.node("pelvis", t=(1, 2, 0), r=(0, 40, 0))
        hip = self.node("thigh", pelvis, kind="joint", t=(0, 10, 0))
        self.node("ankle", self.node("shin", hip, kind="joint", t=(0, -5, 1)), kind="joint", t=(0, -5, -1))
        chain = [self.path(name) for name in ("thigh", "shin", "ankle")]
        solve = self.record("transform/ik", {"chain": chain}, [{"role": "goal", "id": "/goal"}], "solve", solver="rotate_plane")
        rides = self.record("transform/blend", {"id": "/pelvis", "channels": ["translate", "rotate"]}, [{"role": "space", "id": "/seat"}], "rides", maintain_offset=False)
        with mock.patch.object(MaRigBuilder, "AWAY", math.inf):  # the goal stands wherever that bends it
            self.assertEqual(self.build(solve, rides)["built"], ["rides", "solve"])

    def test_a_handle_made_for_its_ik_is_hidden_as_its_effector(self):
        """Where its record comes from, an IK is a constraint, which draws nothing: the
        handle made for it is hidden, as its effector is (a spline rig's hidden handle came
        back shown). Added: 2026-12-20"""
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        made = {node.type: node for node in self.builder.nodes_of("rec")}
        for kind in ("ikHandle", "ikEffector"):
            self.assertIs(made[kind].values.get("visibility"), False, kind)

    def test_its_end_follows_the_goal_and_its_bend_the_pole(self):
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        self.near(self.at("foot"), (0, 0, 0))
        self.near(self.at("foot", goal__ty=3), (0, 3, 0), 2)
        bent = self.at("knee", goal__ty=3, pole__tx=8, pole__tz=0)
        self.assertGreater(bent[0], 1.0)
        self.assertAlmostEqual(bent[2], 0.0, 2)

    def test_a_twist_stands_the_bend_off_the_pole_s_plane(self):
        """The handle's twist turns the chain's bend off the plane through its pole, about
        the line from its root to its goal; read back, it is the record's. A twist the
        other app measured was written as none, and Maya's solver stood the chain in the
        pole's plane. Fixed: 2026-12-20"""
        self.node("turned", t=(4.0, 5.0, 8.0 * math.cos(math.radians(30.0))))  # the bend stands 30 degrees off it
        sources = [{"role": "goal", "id": "/goal"}, {"role": "pole", "id": "/turned"}]
        self.built(self.record("transform/ik", {"chain": self.chain}, sources, solver="rotate_plane", twist=30.0))
        hip, knee, foot, pole = (self.at(name, goal__ty=3) for name in ("hip", "knee", "foot", "turned"))
        line = [b - a for a, b in zip(hip, foot)]
        size = math.sqrt(sum(v * v for v in line))
        line = [v / size for v in line]

        def off(point):
            way = [b - a for a, b in zip(hip, point)]
            along = sum(a * b for a, b in zip(way, line))
            return [w - along * v for w, v in zip(way, line)]

        toward, bend = off(pole), off(knee)
        across = [toward[1] * bend[2] - toward[2] * bend[1], toward[2] * bend[0] - toward[0] * bend[2], toward[0] * bend[1] - toward[1] * bend[0]]
        twist = math.degrees(math.atan2(sum(a * b for a, b in zip(across, line)), sum(a * b for a, b in zip(toward, bend))))
        self.assertAlmostEqual(twist, 30.0, 3)
        (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "ik"]
        self.assertAlmostEqual(read["params"]["twist"], 30.0)

    def test_a_handle_the_other_app_landed_is_its_ik_s_out_of_reach_too(self):
        """The other app lands a handle as a plain node of its name, its IK's goal: it is the
        handle again wherever it stands. One out of the chain's reach stands off where the
        chain ends, as Maya's does, and was taken for another node: a new handle came back
        held to it. Fixed: 2026-12-21"""
        for joint in (self.knee, self.foot):  # stood straight at it, as its solver stands it
            self.scene.put(joint, "t", 0, -5, 0, kind="double3")
        self.node("leg_IK", t=(0, -20, 0))  # the chain reaches 10 down from the hip, at 10
        record = self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/leg_IK"}], solver="single_chain")
        self.built({**record, "name": "leg_IK"})
        self.assertEqual(sorted(node.name for node in self.scene.nodes.values() if node.type == "ikHandle"), ["leg_IK"])

    def test_a_handle_the_other_app_landed_holds_what_it_was_given_as_its_own(self):
        """The other app's plain node of a handle's name holds the handle's own attributes as
        given ones (its share, keyed): made the handle again, each is the type's own, its
        value and keys kept. Declared again, Maya refused the file's line. Fixed: 2026-12-21"""
        for joint in (self.knee, self.foot):  # stood straight at it, as its solver stands it
            self.scene.put(joint, "t", 0, -5, 0, kind="double3")
        goal = self.node("leg_IK", t=(0, -10, 0))
        self.scene.give(goal, "ikBlend", 0.5)
        self.scene.give(goal, "poleVector", (0.0, 0.0, 2.0))
        curve = self.scene.make("animCurveTU", "leg_IK_ikBlend")
        self.scene.run(curve, "ktv[]", ["1", "1", "10", "0"], 2)
        self.scene.wire(curve, "o", goal, "ikBlend")
        record = self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/leg_IK"}], solver="single_chain", blend={"plug": "/leg_IK.ikBlend"})
        self.built({**record, "name": "leg_IK"})
        self.assertEqual(goal.type, "ikHandle")
        self.assertEqual(goal.added, {})
        self.assertFalse([line for line in goal.text if line.startswith("addAttr")])
        self.assertEqual(goal.sources.get("ikBlend"), (curve.id, "output"))

    def test_a_solve_taken_in_part_says_its_share(self):
        """A handle's ``ikBlend`` is its IK's ``blend``: a number, or the plug that sets it.
        Read as a whole solve, the switch went unsaid; then opaque, its chain baked.
        Fixed: 2026-12-21"""
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        (handle,) = [node for node in self.scene.nodes.values() if node.type == "ikHandle"]

        def read():
            (record,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] in ("ik", "opaque")]
            return record["op"], record["params"].get("blend")

        self.assertEqual(read(), ("ik", None))
        self.scene.put(handle, "ikb", 0.5)
        self.assertEqual(read(), ("ik", 0.5))
        self.scene.put(handle, "ikb", 1.0)
        self.scene.wire(self.node("switch"), "ty", handle, "ikb")
        self.assertEqual(read(), ("ik", {"plug": "/switch.translate.y"}))

    def test_a_handle_s_own_keys_of_its_share_ride_it(self):
        """Keys of a handle's ``ikBlend`` say how its chain takes the solve, no more of the
        handle: one that is its goal stays so, its share the keys. A handle that is a node of
        its own (here, something hangs on it) holds them itself: the share is that plug.
        Read as such a node always, before: a limb made in Blender came home with an Empty
        of its handle's, and baked where its keys let go. Fixed: 2026-12-21, 2026-12-23"""
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        (handle,) = [node for node in self.scene.nodes.values() if node.type == "ikHandle"]
        curve = self.scene.make("animCurveTU", "handle_ikBlend")
        self.scene.run(curve, "ktv[]", ["1", "1", "10", "0"], 2)
        self.scene.wire(curve, "o", handle, "ikb")

        def read():
            records = MaRigReading(MaTextScene(self.again())).graph()["records"]
            return [(r["op"], r["params"].get("blend")) for r in records if r["op"] in ("ik", "opaque")]

        ((op, share),) = read()
        self.assertEqual((op, share["keys"]["times"], share["keys"]["values"]), ("ik", [1.0, 10.0], [1.0, 0.0]))
        self.scene.make("transform", "rider", handle)
        self.assertEqual(read(), [("ik", {"plug": self.path(handle.name) + ".ikBlend"})])

    def test_keys_of_a_share_key_the_handle_made(self):
        """A share given as its keys (an app whose solve holds them itself) keys the handle's
        ``ikBlend``. Refused, its chain was baked. Added: 2026-12-21"""
        share = KeyCurve([CurveKey(1.0, 0.0, interpolation="linear"), CurveKey(11.0, 1.0, interpolation="linear")])
        self.ik(self.chain, "goal", "pole", solver="rotate_plane", blend={"keys": share.to_dict()}, blend_by="goal")
        back = self.again()
        (handle,) = [node for node in back.nodes.values() if node.type == "ikHandle"]
        values = MaEval(back)
        for frame, want in ((1, 0.0), (6, 0.5), (11, 1.0)):
            values.go(frame)
            self.assertAlmostEqual(values.number(handle, "ikBlend"), want)

    def test_a_zigzag_bends_by_its_first_joint_whatever_single_precision_left_of_its_place(self):
        """Bug, fixed 2026-12-29: the joints of a zigzag stand as far off its line on either side, and
        Maya bends one by the first of them only while they do to the last digit. They were told by
        the digits of their own size, not by those of where the chain stands, all the other app was
        sure of: at some frames a save of one far from the origin had it bend half a turn over."""
        for far, size in ((0.0, 1.0), (80.0, 1.0), (1000.0, 1.0), (9999.0, 1.0), (80.0, 0.1)):  # *size*: of the group it hangs in
            grain = 2.0 ** (math.floor(math.log2(max(far, 4.0))) - 23) / size  # one step of single precision there
            for (one, two, end), axis in itertools.product(((1, 1, 0), (1, -1, 1), (0, 1, -1), (-1, 0, 1)), (1, 2)):
                with self.subTest(far=far, size=size, noise=(one, two, end), axis="xyz"[axis]):
                    self.scene = MaText.new()
                    over = self.node("over")
                    self.scene.put(over, "s", size, size, size, kind="double3")
                    for name, bone, noise in (("a", (0, 0, far / size), 0), ("b", (4, 1, 0), one), ("c", (4, -1, 0), two), ("d", (4, 1, 0), end)):
                        over = self.node(name, over, kind="joint", t=[v + noise * grain * (at == axis) for at, v in enumerate(bone)])
                    self.node("goal", t=(12 * size, size, far))
                    self.node("pole", t=(0, 10 * size, far))
                    said = self.building(self.record("transform/ik", {"chain": ["/over/a", "/over/a/b", "/over/a/b/c", "/over/a/b/c/d"]}, [{"role": role, "id": f"/{role}"} for role in ("goal", "pole")], solver="rotate_plane"), linear_unit="cm")
                    self.assertEqual(said["built"], ["rec"], said["report"])
                    values = MaEval(self.scene)
                    ways = [values.three(values.scene.find(name)[0], "translate") for name in "bcd"]
                    self.near(MaIk.hinge(ways), (0, 0, -1), 2)
                    for way, bone in zip(ways, ((4, 1, 0), (4, -1, 0), (4, 1, 0))):
                        self.assertLess(max(abs(a - b) for a, b in zip(way, bone)), 5 * grain, "moved by more than that app's own steps")

    def test_two_joints_a_person_set_apart_keep_their_places(self):
        """What is sure of a chain whose joints stand on either side, one farther, stays as it is."""
        for name, over, bone in (("a", None, (0, 0, 80)), ("b", "a", (4, 1, 0)), ("c", "b", (4, -1.0004321, 0)), ("d", "c", (4, 1.00087654321, 0))):
            self.node(name, self.scene.find(over)[0] if over else None, kind="joint", t=bone)
        self.scene.put(self.scene.find("goal")[0], "t", 12, 1.00044444321, 80, kind="double3")
        self.scene.put(self.scene.find("pole")[0], "t", 0, -10, 80, kind="double3")
        self.ik(["/a", "/a/b", "/a/b/c", "/a/b/c/d"], "goal", "pole", solver="rotate_plane")
        self.assertEqual(MaEval(self.scene).three(self.scene.find("d")[0], "translate"), [4.0, 1.00087654321, 0.0])

    def test_a_solve_taken_in_part_turns_each_joint_part_of_the_way(self):
        """Maya mixes a part of a solve joint by joint: each keyed joint's own turn slerped
        toward the solve's by ``ikBlend`` (measured exact at a quarter, a half and three
        quarters; of a joint nothing else turns, ``test_ma_ik``). The file's evaluator took
        the whole solve past a half and none under it. Fixed: 2026-12-21"""
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        for name in ("hip", "knee"):
            for axis in "xyz":
                curve = self.scene.make("animCurveTA", f"{name}_r{axis}")
                self.scene.run(curve, "ktv[]", ["1", "0"], 2)
                self.scene.wire(curve, "o", self.scene.find(name)[0], f"r{axis}")
        (handle,) = [node for node in self.scene.nodes.values() if node.type == "ikHandle"]

        def turns(share):
            hip, knee = (MaMatrix.parts(self.world(name, goal__ty=3, **{f"{handle.name}__ikb": share}))[2] for name in ("hip", "knee"))
            return hip, MaMatrix.mul(knee, MaMatrix.inverse(hip))  # the knee's in the hip's axes

        solved = turns(1.0)
        for share in (0.25, 0.75):
            for got, whole in zip(turns(share), solved):
                self.near(got, MaMatrix.from_quaternion(MaMatrix.slerp(MaMatrix.STILL, MaMatrix.spun_of(whole), share)), 6)
        for got in turns(0.0):
            self.near(got, MaMatrix.IDENTITY, 6)

    def test_a_whole_solve_over_keys_says_so(self):
        """A joint keyed under a whole solve holds what a switch turned down would play: the
        record says the share (all of it), and of each joint the turns nothing sets, which
        hold the solve however little of it is taken. A chain with no key under it says
        neither. Added: 2026-12-21"""
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")

        def said():
            (record,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "ik"]
            return record["params"].get("blend"), record["params"].get("whole")

        self.assertEqual(said(), (None, None))
        curve = self.scene.make("animCurveTA", "hip_rx")
        self.scene.run(curve, "ktv[]", ["1", "0", "10", "20"], 2)
        self.scene.wire(curve, "o", self.hip, "rx")
        self.assertEqual(said(), (1.0, ["yz", "xyz"]))

    def test_a_joint_beneath_a_whole_solve_states_the_turn_the_solve_leaves_it(self):
        """At the frame a file was saved at, the turn it states of a joint nothing keys is how
        the solver left it. A chain solved whole over its joints' own turns stated those, and
        stood by them there and nowhere else."""
        self.scene.put(self.scene.find("goal")[0], "t", 0, 3, 0, kind="double3")
        self.ik(self.chain, "goal", "pole", solver="rotate_plane", blend=1.0, whole=["xyz", "xyz"])
        self.builder.commit("rec")
        self.near(self.stated("foot"), (0, 3, 0), 2)
        self.near(self.stated("knee"), self.at("knee"))

    def test_a_pole_holds_from_where_its_chain_starts(self):
        """Maya notes on a pole vector constraint where its pole stood from the chain's start,
        in the axes of what the handle hangs under. Added: 2026-12-21"""
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        (made,) = [node for node in self.scene.nodes.values() if node.type == "poleVectorConstraint"]
        self.near([MaEval(self.scene).number(made, f"restTranslate{axis}") for axis in "XYZ"], (0, -5, 8))

    def _switched(self):
        """The chain under an IK taking half its solve, its joints keyed, its goal moved."""
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        back = self.again()
        (handle,) = [node for node in back.nodes.values() if node.type == "ikHandle"]
        back.put(handle, "ikb", 0.5)
        back.put(back.find("goal")[0], "ty", 3)
        hip = back.find("hip")[0]
        for name, turn in (("hip", "20"), ("knee", "-15")):
            curve = back.make("animCurveTA", f"{name}_rz")
            back.run(curve, "ktv[]", ["1", turn, "10", turn], 2)
            back.wire(curve, "o", back.find(name)[0], "rz")
            back.put(back.find(name)[0], "pa", 0, 0, 0, kind="double3")  # where its solve starts, said
        return back, hip

    def test_a_keyed_joint_under_a_solve_plays_at_its_saved_frame(self):
        """At its saved frame a file states what a keyed joint under a solve was left as
        (Maya, of some joints and not others; the other app, its keys): Maya plays it
        whatever that says. Read as stated, a chain the other app wrote stood off by its
        solve's share. Fixed: 2026-12-21"""
        back, hip = self._switched()

        played = MaEval(back).world(hip)
        back.put(hip, "r", 0, 0, -40, kind="double3")
        self.near(MaEval(back).world(hip), played, 4)

    def test_where_a_key_a_solve_takes_part_of_lands_is_said(self):
        """A landing keys each channel as set; a keyed joint a solve takes part of then stands
        at its keys there, and plays mixed: the section says where it lands (``verify_landed``),
        and that is what a landing is held to. Held to where it plays, the landing refused
        every switched chain. Fixed: 2026-12-21"""
        back, _hip = self._switched()
        landed = MaRigReading(MaTextScene(back)).section([1.0])["verify_landed"]
        values = MaEval(back)
        values.go(1.0)
        with values.unsolved():
            own = values.world(back.find("hip")[0])
        self.assertIn("/hip", landed)
        self.near(landed["/hip"]["point"], own[12:15], 4)

    def _skewed(self):
        """The chain under an IK, its knee's axes standing off its bend, one it has of its own."""
        self.scene.put(self.knee, "jo", 25, 40, -10, kind="double3")
        self.scene.put(self.knee, "ra", 10, -5, 15, kind="double3")
        rest = MaMatrix.mul(MaMatrix.rotation([math.radians(v) for v in (10, -5, 15)]), MaMatrix.rotation([math.radians(v) for v in (25, 40, -10)]))
        foot = MaMatrix.vector((0, -5, -1), MaMatrix.inverse(rest))
        self.scene.put(self.foot, "t", *foot, kind="double3")
        self.near(self.at("foot"), (0, 0, 0))

    def test_a_joint_whose_axes_stand_off_its_bend_is_restated_to_bend_as_a_hinge(self):
        """Maya bends a chain along a line in its joints' angles, so one whose axes stand off
        the bend leaves its pole's plane, where another app's bends in it: built the other way
        (``again``), the joint rests as it did and turns about its hinge, and reads as the one
        rest it has (``MaEval.WHOLE``). Added: 2026-12-21"""
        self._skewed()
        stood = MaEval(self.scene).world(self.knee)
        before = MaTextScene(self.scene).rest(self.knee)
        orient = MaMatrix.mul(*(MaMatrix.rotation([math.radians(v) for v in before[name]]) for name in ("rotateAxis", "jointOrient")))
        said = sorted(self.knee.text)
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        self.assertGreater(abs(self.at("knee", goal__ty=3)[0]), 0.01)
        self.assertEqual(self.builder.again(["rec"]), {"rec": None})
        self.near(self.at("knee", goal__ty=3)[:1], (0.0,))
        self.near(self.at("foot", goal__ty=3), (0, 3, 0), 2)
        self.near(self.world("knee"), stood)
        back = self.again()
        rest = MaTextScene(back).rest(back.find("knee")[0])
        self.near(MaMatrix.rotation([math.radians(v) for v in rest["jointOrient"]]), orient, 5)
        self.near(rest["rotateAxis"], (0, 0, 0))
        self.assertEqual(self.builder.again(["rec"]), {})  # it has no third way
        self.builder.remove("rec")
        self.assertEqual(sorted(self.knee.text), said)
        self.assertNotIn(MaEval.WHOLE, self.knee.added)
        self.near(self.world("knee"), stood)

    def test_a_chain_stands_alike_whatever_of_it_is_read_first(self):
        """A pole's constraint reads where its chain starts, which no solve sets: asked for
        first, it had the chain solved while it was itself being worked out, with no pole,
        and every read after it found the chain so. Fixed: 2026-12-21"""
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        back = self.again()
        back.put(back.find("goal")[0], "ty", 3)
        back.put(back.find("pole")[0], "tx", 8)
        (handle,) = [node for node in back.nodes.values() if node.type == "ikHandle"]
        (pole,) = [node for node in back.nodes.values() if node.type == "poleVectorConstraint"]

        def knee(*first):
            values = MaEval(back)
            values.go(1.0)
            if first:
                values.get(*first)
            return values.world(back.find("knee")[0])

        for first in ((pole, "constraintTranslate"), (pole, "constraintTranslateX"), (handle, "poleVector"), (handle, "poleVectorX"), (handle, "translate")):
            with self.subTest(first=(first[0].type, first[1])):
                self.near(knee(*first), knee(), 6)

    def test_a_chain_its_source_bends_about_a_hinge_is_split_as_it_is_built(self):
        """The check looks at the frames a scene plays, to a centimeter: a leg folded by hand
        left the plane it bends in by 2.5 cm at 7 degrees of roll, and nothing said so. What
        the source says of its solver (``hinged``) is asked of the joints instead. Added: 2026-12-30"""
        self._skewed()
        stood = MaEval(self.scene).world(self.knee)
        self.ik(self.chain, "goal", "pole", solver="rotate_plane", hinged=True)
        for ty in (1, 3, 6):
            with self.subTest(ty=ty):
                self.near(self.at("knee", goal__ty=ty)[:1], (0.0,), 4)
        self.near(self.world("knee"), stood)
        self.assertTrue(MaEval(self.scene).ik_of(self.knee).hinged)
        (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "ik"]
        self.assertTrue(read["params"]["hinged"])

    def test_a_chain_whose_first_joint_stands_turned_opens_about_its_hinge_too(self):
        """Maya folds a limb by its second joint alone, and turns the first along where it opens it
        past where it starts: one that starts posed took the second off its hinge, and with it the
        plane of its pole. Its rest is split as the second's is, or, where its keys tell how it
        stands, the solve starts from the limb all but straight. Added: 2026-12-30"""
        for skewed, blend in itertools.product((False, True), (None, 1.0, 0.5)):
            with self.subTest(skewed=skewed, blend=blend):
                self.setUp()
                if skewed:
                    self._skewed()
                hip = self.scene.find("hip")[0]
                self.scene.put(hip, "r", 20, 40, -20, kind="double3")
                self.scene.put(hip, "jo", *map(math.degrees, MaMatrix.euler(MaMatrix.inverse(MaMatrix.rotation([math.radians(v) for v in (20, 40, -20)])))), kind="double3")
                if blend:
                    for axis, value in zip("xyz", (20, 40, -20)):
                        self.key(hip, f"r{axis}", (1, value), (10, -value))
                keys = [list(curve.keys) for curve in MaEval(self.scene).whole_curves(hip)]
                self.ik(self.chain, "goal", "pole", solver="rotate_plane", hinged=True, **({"blend": blend} if blend else {}))
                self.assertTrue(MaEval(self.scene).ik_of(hip).hinged)
                self.assertEqual([MaEval.WHOLE in joint.added for joint in (hip, self.knee)], [blend is None, skewed])
                self.assertEqual([list(curve.keys) for curve in MaEval(self.scene).whole_curves(hip)], keys)
                if blend != 0.5:
                    for ty in (-0.15, -0.05, 3):
                        self.near(self.at("knee", goal__ty=ty)[:1], (0.0,), 3)

    def test_a_chain_that_bends_about_an_axis_of_its_own_is_left_as_it_is(self):
        said = sorted(self.knee.text)
        self.ik(self.chain, "goal", "pole", solver="rotate_plane", hinged=True)
        self.assertNotIn(MaEval.WHOLE, self.knee.added)
        self.assertEqual([line for line in said if line not in self.knee.text], [])

    def _own_turns(self, values, frames=range(1, 11)):
        """How the knee's own channels turn it in the frame it hangs in, at each of *frames*."""
        out = []
        for frame in frames:
            values.go(float(frame))
            angles = [float(values.own(self.knee, f"rotate{axis}") or 0.0) for axis in "XYZ"]
            around = [MaMatrix.rotation(values.three(self.knee, name)) for name in ("rotateAxis", "jointOrient")]
            out.append(MaMatrix.product(around[0], MaMatrix.rotation(angles, int(values.number(self.knee, "rotateOrder"))), around[1]))
        return out

    def test_the_keys_of_a_joint_split_to_bend_turn_it_as_they_did(self):
        """A joint its own keys turn was left as it was, off the plane its chain bends in, for a
        key turns a joint about the axes it has: said of the ones it has now, each turns it as
        it did, and a reader has them of its bone's. Added: 2026-12-30"""
        for blend in (1.0, 0.5):
            with self.subTest(blend=blend):
                self.setUp()
                self._skewed()
                for axis, value in zip("xyz", (5, 20, -12)):
                    self.key(self.knee, f"r{axis}", (1, 0), (10, value))
                stood = self._own_turns(MaEval(self.scene))
                self.ik(self.chain, "goal", "pole", solver="rotate_plane", hinged=True, blend=blend)
                self.assertIn(MaEval.WHOLE, self.knee.added)
                values = MaEval(self.scene)
                for was, now in zip(stood, self._own_turns(values)):
                    self.near(now, was, 3)
                values.go(1.0)
                self.assertIsNotNone(values.whole(self.knee))
                axis = MaMatrix.rotation([math.radians(v) for v in (10, -5, 15)])
                for frame, was in zip(range(1, 11), stood):  # the bone rests at the two as one
                    turn = MaMatrix.rotation([math.radians(curve.evaluate(frame)) for curve in values.whole_curves(self.knee)])
                    rest = MaMatrix.mul(axis, MaMatrix.rotation([math.radians(v) for v in (25, 40, -10)]))
                    self.near(MaMatrix.mul(turn, rest), was, 3)
                self.assertEqual([len([key for key in curve.keys if not key.generated]) for curve in values.whole_curves(self.knee)], [2, 2, 2])

    def test_a_joint_more_than_its_keys_turns_off_its_axes_is_refused_by_name(self):
        """What a wire says is of the axes it was made for, which no split keeps: left live, the
        chain stood 8 cm off where its source has it, and nothing said so. Added: 2026-12-30"""
        self._skewed()
        self.scene.wire(self.scene.find("pole")[0], "ry", self.knee, "rx")
        sources = [{"role": role, "id": f"/{role}"} for role in ("goal", "pole")]
        said = self.build(self.record("transform/ik", {"chain": self.chain}, sources, solver="rotate_plane", hinged=True, blend=0.5))
        self.assertEqual(said["built"], [])
        self.assertIn("knee bends off its own axes", str(said["report"]))

    def test_a_joint_keyed_since_it_was_split_still_rests_as_one(self):
        """The mark says how a rest was split, whoever keys the joint since: a leg keyed in Maya
        came home with other bones, and baked. Only what is no turn of its own has it rest
        between the two halves. Changed: 2026-12-30"""
        self._skewed()
        self.ik(self.chain, "goal", "pole", solver="rotate_plane")
        self.builder.again(["rec"])
        self.assertIsNotNone(MaEval(self.scene).whole(self.knee))
        self.assertEqual(MaEval(self.scene).whole_curves(self.knee), [])
        self.key(self.knee, "rx", (1, 0), (10, 5))
        values = MaEval(self.scene)
        self.assertIsNotNone(values.whole(self.knee))
        self.assertEqual([len(curve.keys) for curve in values.whole_curves(self.knee)], [2, 2, 2])
        self.scene.wire(self.scene.find("pole")[0], "ry", self.knee, "rx")
        self.assertIsNone(MaEval(self.scene).whole(self.knee))

    def test_a_twist_that_brings_a_chain_no_nearer_is_not_stated(self):
        """A chain in its pole's plane needs none: one stated for a rounding, or for what
        Maya's own solve makes, came back as a twist nobody set. Fixed: 2026-12-21"""
        for blend, stated in ((None, False), (0.5, True)):  # a part of a solve shows no miss: said
            with self.subTest(blend=blend):
                self.setUp()
                self.ik(self.chain, "goal", "pole", solver="rotate_plane", twist=0.01, **({"blend": blend} if blend else {}))
                (handle,) = [node for node in self.scene.nodes.values() if node.type == "ikHandle"]
                self.assertEqual("twist" in handle.values, stated)

    def test_with_no_pole_it_keeps_the_way_it_bends(self):
        self.ik(self.chain, "goal")
        self.near(self.at("knee"), (0, 5, 1))
        bent = self.at("knee", goal__ty=3)
        self.assertGreater(bent[2], 1.0)
        self.assertAlmostEqual(bent[0], 0.0, 2)

    def test_an_end_no_joint_stands_at_is_the_last_ones_tip(self):
        tip = [0.0, -0.05, -0.01]  # where the foot is, in the knee's axes and the graph's meters
        self.ik(self.chain[:2], "goal", tip=tip)
        self.near(self.at("knee"), (0, 5, 1))
        knee = self.world("knee", goal__ty=3)
        self.near(MaMatrix.point([100.0 * v for v in tip], knee), (0, 3, 0), 2)

    def test_an_end_the_file_states_off_its_last_joint_is_read_as_that_joint_s_tip(self):
        """An effector no joint places ends its chain where it stands in the joint it hangs
        under: the chain runs to that joint and says the end as its tip, in the file's own
        axes and unit. Read as a part nobody knows, a chain made in the other app (whose
        solver reaches with a bone's tail) came back baked. Fixed: 2026-12-19"""
        self.ik(self.chain[:2], "goal", tip=[0.0, -0.05, -0.01])
        graph = MaRigReading(MaTextScene(self.again())).graph()
        (read,) = [r for r in graph["records"] if r["op"] == "ik"]
        self.assertEqual([node_id.rsplit("/", 1)[-1] for node_id in read["target"]["chain"]], ["hip", "knee"])
        self.near(read["params"]["tip"], (0, -5, -1))
        self.assertEqual([r["op"] for r in graph["records"] if r["op"] == "opaque"], [])

    def test_an_end_stated_at_its_last_joint_is_that_joint(self):
        """An effector standing at the joint it hangs under reaches with that joint: the
        chain ends there, and no tip is said (a tip of no length is no bone)."""
        self.ik(self.chain[:2], "goal", tip=[0.0, -0.05, -0.01])
        effector = next(node for node in self.scene.nodes.values() if node.type == "ikEffector")
        self.scene.put(effector, "t", 0.0, 0.0, 0.0, kind="double3")
        (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "ik"]
        self.assertEqual([node_id.rsplit("/", 1)[-1] for node_id in read["target"]["chain"]], ["hip", "knee"])
        self.assertNotIn("tip", read["params"])

    def test_a_joint_states_the_pose_its_solver_starts_from(self):
        """A joint under a handle holds two poses: the one its solver gives it (``rotate``) and
        the one the solve starts from (``preferredAngle``). The graph says both, as the
        file holds them: the other app's IK starts from a bone's own channels, so it takes
        the second. Stated with the first alone, a chain made in Blender came back bent
        from another start (its knee 2 to 3 cm off at each frame). Fixed: 2026-12-19"""
        self.ik(self.chain[:2], "goal", tip=[0.0, -0.05, -0.01])
        self.scene.put(self.knee, "pa", 0.0, 0.0, 25.0, kind="double3")
        self.scene.put(self.knee, "r", 3.0, 0.0, 40.0, kind="double3")
        nodes = {node["id"].rsplit("/", 1)[-1]: node for node in MaRigReading(MaTextScene(self.again())).graph()["nodes"]}
        self.near(nodes["knee"]["rest"]["preferred_angle"], (0, 0, 25))
        self.assertGreater(math.dist(nodes["knee"]["rest"]["rotate"], (3, 0, 40)), 1)  # solved as the file opens, whatever it was left at
        self.assertNotIn("preferred_angle", nodes["goal"]["rest"])  # a joint's alone

    def test_a_node_states_the_axis_it_turns_about_where_it_has_one(self):
        """A root made in Blender is stated turned back by its rotate axis, so its channels
        are its own through the up axis change. The graph says the axis, where a node has
        one: read without it, a driver on such a root was built as a Maya root's is (its
        up axis moved into a delta, the driven channel another one). Fixed: 2026-12-19"""
        self.ik(self.chain[:2], "goal", tip=[0.0, -0.05, -0.01])
        self.scene.put(self.scene.find("goal")[0], "ra", -90.0, 0.0, 0.0, kind="double3")
        nodes = {node["id"].rsplit("/", 1)[-1]: node for node in MaRigReading(MaTextScene(self.again())).graph()["nodes"]}
        self.near(nodes["goal"]["rest"]["rotate_axis"], (-90, 0, 0))
        self.assertNotIn("rotate_axis", nodes["knee"]["rest"])  # none stated: none said

    def test_a_node_states_the_still_frame_its_channels_count_from(self):
        """A still offset parent matrix stands between a node's channels and its parent. The graph
        says it, where a node has one: read without it, a rig on a control in a turned frame was
        counted from the parent, and came over as keys. One something plays is that thing's
        record to say, never the rest's. Fixed: 2026-12-27"""
        self.ik(self.chain[:2], "goal", tip=[0.0, -0.05, -0.01])
        goal, frame = self.scene.find("goal")[0], [0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0]
        self.scene.put(goal, "opm", *frame, kind="matrix")
        rests = lambda: {node["id"].rsplit("/", 1)[-1]: node["rest"] for node in MaRigReading(MaTextScene(self.again())).graph()["nodes"]}  # noqa: E731
        said = rests()
        self.near(said["goal"]["offset_parent"], frame)
        self.assertNotIn("offset_parent", said["knee"])  # none stated: none said
        self.scene.wire(self.scene.make("composeMatrix", "plays"), "omat", goal, "opm")
        self.assertNotIn("offset_parent", rests()["goal"])

    def test_a_goal_named_as_its_ik_is_the_handle(self):
        # Maya's handle lands as an object the IK reaches for, the IK named as it: that
        # object is the handle again, under its own name, keys and all.
        self.key(self.scene.find("goal")[0], "ty", (1, 0), (10, 3))
        record = self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/goal"}, {"role": "pole", "id": "/pole"}], solver="rotate_plane")
        self.built({**record, "name": "goal"})
        kinds = {node.name: node.type for node in self.scene.nodes.values() if node.type in ("ikHandle", "parentConstraint", "poleVectorConstraint", "transform")}
        self.assertEqual(kinds.get("goal"), "ikHandle")
        self.assertNotIn("parentConstraint", kinds.values())
        self.assertIn("goal_poleVectorConstraint1", kinds)
        self.near(self.at("foot", 10.0), (0, 3, 0), 2)
        goal = self.scene.find("goal")[0]
        self.builder.remove("rec")  # taken back, it is the node it was
        self.assertEqual((goal.type, [s for s in goal.text if "roc" in s], sorted(goal.sources)), ("transform", [], ["translateY"]))

    def test_a_tip_is_stated_in_the_file_s_axes_and_unit(self):
        """A chain that ends at its last bone's tail says the end in that bone's axes, in the
        graph's unit. The file's joint stands turned from its bone and counts in centimeters:
        used as it came, a chain made in the other app ended 1 cm to the side of its last
        joint, moved off where it stood, and was refused to the bake. Fixed: 2026-12-19"""
        self.channels = _Metered(self.SOURCE)
        self.scene.put(self.scene.find("goal")[0], "t", 0.0, 3.5, 0.0, kind="double3")
        root = self.node("root", kind="joint", r=(0, 0, 90))  # its X runs up
        self.node("mid", root, kind="joint", t=(2, 0, 0))
        self.ik([self.path("root"), self.path("mid")], "goal", tip=[0.0, 0.015, 0.0])  # 1.5 cm down the bone
        effector = next(node for node in self.scene.nodes.values() if node.type == "ikEffector")
        self.near(self.builder.values.three(effector, "translate"), (1.5, 0, 0))
        self.near(self.at("mid", goal__tx=3.5, goal__ty=0), (2, 0, 0), 2)

    def held(self, **more):
        """The IK record the file reads as, and its handle's ``poleVector``."""
        again = self.again()
        (read,) = [r for r in MaRigReading(MaTextScene(again)).graph()["records"] if r["op"] in ("ik", "opaque")]
        (handle,) = [node for node in again.nodes.values() if node.type == "ikHandle"]
        return read, MaEval(again).three(handle, "poleVector")

    def test_a_pole_that_is_a_vector_alone_holds_the_plane(self):
        """Maya's own handle, a rotate plane one no pole constraint holds: its plane is held
        by a direction, in the axes of what the handle hangs under. The graph said nothing of
        it, so the chain was bent some other way and came back a single chain's. Fixed: 2026-12-21"""
        for goal, ref, said in (
            ("free_goal", {"kind": "axis", "vector": [0.0, 0.0, 3.0]}, (0, 0, 3)),
            ("held_goal", {"kind": "object_axis", "role": "pole", "axis": [-3.0, 0.0, 0.0]}, (-3, 0, 0)),
        ):
            with self.subTest(goal=goal):
                self.setUp()
                turned = self.node("turned", r=(0, 90, 0))
                self.node("free_goal")
                self.node("held_goal", turned)
                sources = [{"role": "goal", "id": self.path(goal)}, *([{"role": "pole", "id": "/turned"}] if "role" in ref else [])]
                record = {**self.record("transform/ik", {"chain": self.chain}, sources, solver="rotate_plane", pole_ref=ref), "name": goal}
                self.built(record)
                read, vector = self.held()
                self.assertEqual((read["op"], read["params"]["solver"], read["params"]["pole_ref"]), ("ik", "rotate_plane", ref))
                self.assertEqual([s["role"] for s in read["sources"]], [s["role"] for s in sources])
                self.near(vector, said)
                knee = self.at("knee", **{f"{goal}__ty": 3})
                self.assertGreater(knee[2], 1.0)
                self.assertAlmostEqual(knee[0], 0.0, 2)

    def test_a_handle_made_for_a_goal_keeps_the_vector_its_plane_is_held_by(self):
        turned = self.node("turned", r=(0, 90, 0))
        self.scene.drop(self.hip.id)
        self.hip = self.node("hip", turned, kind="joint", t=(0, 10, 0))
        self.knee = self.node("knee", self.hip, kind="joint", t=(0, -5, 1))
        self.foot = self.node("foot", self.knee, kind="joint", t=(0, -5, -1))
        self.node("near_goal", turned)
        chain = [self.path(name) for name in ("hip", "knee", "foot")]
        sources = [{"role": "goal", "id": self.path("near_goal")}, {"role": "pole", "id": "/turned"}]
        self.built(self.record("transform/ik", {"chain": chain}, sources, solver="rotate_plane", pole_ref={"kind": "object_axis", "role": "pole", "axis": [0.0, 0.0, 2.0]}))
        read, vector = self.held()
        self.near(vector, (0, 0, 2))
        self.assertEqual({s["role"]: s["id"] for s in read["sources"]}, {"goal": self.path("near_goal"), "pole": "/turned"})

    def test_each_number_of_a_pole_vector_is_read_as_it_is_held(self):
        """A pole vector with a key or a wire of its own was no IK the graph said, so every
        joint of its chain was baked."""
        self.ik(self.chain, "goal", solver="rotate_plane", pole_ref={"kind": "axis", "vector": [0.0, 0.0, 1.0]})
        (handle,) = [node for node in self.scene.nodes.values() if node.type == "ikHandle"]
        self.key(handle, "pvx", (1, 0), (10, 3)).type = "animCurveTU"
        self.scene.wire(self.node("mover"), "sy", handle, "pvy")
        read, _vector = self.held()
        self.assertEqual(read["op"], "ik")
        across, up, along = read["params"]["pole_ref"]["vector"]
        self.assertEqual((up, along), ({"plug": "/mover.scale.y"}, 1.0))
        self.assertEqual([(key.time, key.value) for key in KeyCurve.from_dict(across["keys"]).keys], [(1.0, 0.0), (10.0, 3.0)])

    def test_a_pole_vector_that_moves_is_stated_number_by_number(self):
        """Each number goes to the attribute its axis runs along in the file, its keys or what
        drives it with it, the other way round where that axis is; one that stands is stated."""
        self.scene.put(self.node("mover"), "s", 1.0, 0.0, 1.0, kind="double3")
        keys = KeyCurve([CurveKey(1.0, -1.0, out_handle=(3.0, 2.0)), CurveKey(10.0, -3.0, in_handle=(-3.0, 1.0))])
        ref = {"kind": "axis", "vector": [{"plug": "/mover.scale.y"}, {"keys": keys.to_dict()}, 2.0]}
        self.built(self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/goal"}], solver="rotate_plane", pole_ref=ref), up_axis="z")
        across, up, along = self.held()[0]["params"]["pole_ref"]["vector"]
        self.assertEqual((across, up), ({"plug": "/mover.scale.y"}, 2.0))
        held = KeyCurve.from_dict(along["keys"])
        self.near([held.evaluate(frame) for frame in (1, 4, 7, 10)], [-keys.evaluate(frame) for frame in (1, 4, 7, 10)], 6)

    def test_a_number_of_a_pole_vector_worked_out_on_the_handle_itself_is_wired_once(self):
        """Math that drives the handle's own number is that number: read by the direction, it
        was wired back into the attribute it stands on, a loop."""
        self.node("mover")
        doubled = {**self.record("channel/linear", "/goal.poleVectorX", [{"role": "a", "plug": "/mover.scale.y"}], scale=2.0, offset=0.0), "id": "math"}
        solved = self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/goal"}], solver="rotate_plane", pole_ref={"kind": "axis", "vector": [{"plug": "/goal.poleVectorX"}, 0.0, 1.0]})
        self.built({**solved, "name": "goal"}, doubled)
        (handle,) = [node for node in self.scene.nodes.values() if node.type == "ikHandle"]
        self.assertNotIn(handle.id, [uid for uid, _plug in handle.sources.values()])
        self.near(self.held()[1], (2, 0, 1))

    def test_the_handle_s_own_numbers_of_a_pole_vector_go_where_their_axes_do(self):
        """Bug, fixed 2026-12-23: a pole vector its own handle holds, keyed or worked out by
        math, kept each number on the axis it had in a scene up another way: the chain bent off
        its plane, and was keyed instead."""
        self.node("mover", t=(0, 2, 0))
        goal = self.scene.find("goal")[0]
        for axis in "XYZ":
            self.scene.say(goal, f'addAttr -ci true -k true -sn "poleVector{axis}" -ln "poleVector{axis}" -at "double"')
        keys = KeyCurve([CurveKey(1.0, -1.0, out_handle=(3.0, 2.0)), CurveKey(10.0, -3.0, in_handle=(-3.0, 1.0))])
        curve = self.scene.make("animCurveTU", "goal_poleVectorY")
        MaParts(self.scene).key(curve, keys)
        self.scene.wire(curve, "o", goal, "poleVectorY")
        doubled = {**self.record("channel/linear", "/goal.poleVectorZ", [{"role": "a", "plug": "/mover.translate.y"}], scale=2.0, offset=0.0), "id": "math"}
        ref = {"kind": "axis", "vector": [{"plug": f"/goal.poleVector{axis}"} for axis in "XYZ"]}
        solved = self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/goal"}], solver="rotate_plane", pole_ref=ref)
        self.built({**solved, "name": "goal"}, doubled, up_axis="z", linear_unit="cm")
        values = MaEval(self.again())
        (handle,) = [node for node in values.scene.nodes.values() if node.type == "ikHandle"]
        for frame in (1, 4, 7, 10):
            values.go(frame)
            self.near(values.three(handle, "poleVector"), (0.0, 4.0, -keys.evaluate(frame)), 6)

    def test_a_twist_s_keys_keep_their_slope_as_the_handle_s_angle(self):
        """The object a handle lands as holds its twist as a plain number. On the handle the same
        keys are an angle's, whose tangents the file states in radians: left as they were, they
        overshot between the keys."""
        goal, frames = self.scene.find("goal")[0], (1, 3, 6, 9, 11)
        keys = KeyCurve([CurveKey(1.0, 0.0, out_handle=(3.0, 30.0)), CurveKey(11.0, 40.0, in_handle=(-3.0, 10.0))])
        self.scene.say(goal, 'addAttr -ci true -k true -sn "twist" -ln "twist" -at "double"')
        curve = self.scene.make("animCurveTU", "goal_twist")
        MaParts(self.scene).key(curve, keys)
        self.scene.wire(curve, "o", goal, "twist")
        sources = [{"role": role, "id": f"/{role}"} for role in ("goal", "pole")]
        self.built({**self.record("transform/ik", {"chain": self.chain}, sources, solver="rotate_plane", twist={"plug": "/goal.twist"}), "name": "goal"})
        values = MaEval(self.again())
        (handle,) = [node for node in values.scene.nodes.values() if node.type == "ikHandle"]
        said = []
        for frame in frames:
            values.go(frame)
            said.append(math.degrees(values.number(handle, "twist")))
        self.near(said, [keys.evaluate(frame) for frame in frames], 3)

    def test_the_angle_a_joint_under_an_ik_prefers_is_the_ik_s_to_say(self):
        """Where a solve starts is the bone's own pose, which the rig's record gives it: ridden
        as a setting too, every bone of a leg made in the other app came back with an attribute
        it never had. A joint no solver turns keeps it as one. Fixed: 2026-12-21"""
        loose = self.node("loose", kind="joint")
        self.ik(self.chain, "goal", solver="single_chain")
        for joint in (self.knee, loose):
            self.scene.put(joint, "pa", 0.0, 0.0, 25.0, kind="double3")
        again = self.again()
        nodes = MaNodes(MaEval(again), [n for n in again.nodes.values() if again.is_a(n, "transform") and not n.parents])
        said = {nodes.nodes[uid].name: "preferredAngle" in nodes.notes(uid) for uid in nodes.nodes}
        self.assertEqual((said["knee"], said["loose"]), (False, True))

    def test_a_joint_prefers_the_pose_its_bone_holds_of_its_own(self):
        """The other app's solver starts from a bone's own channels and Maya's from the angle
        its joint prefers. The file said how the solver had left the joint, so an angle a person
        set came back as nearly none. A chain its own channels leave straight prefers the way it
        bends now, or Maya's solver would not bend it. Fixed: 2026-12-21"""

        class Own(ptk.PureMaChannels):
            turns = {}

            def own_place(self, node):
                return ((0.0, 0.0, 0.0), self.turns[node.name], (1.0, 1.0, 1.0)) if node.name in self.turns else None

        straight = -math.degrees(math.atan2(2.0 * 5.0, 5.0**2 - 1.0))  # the knee's bend at rest, undone
        for own, prefers in ((40.0, 40.0), (straight, 0.0)):
            with self.subTest(own=own):
                self.setUp()
                self.channels = Own(self.SOURCE)
                self.channels.turns = {"hip": (0.0, 0.0, 0.0), "knee": (own, 0.0, 0.0)}
                self.ik(self.chain, "goal", solver="single_chain")
                self.near([math.degrees(v) for v in self.builder.values.three(self.knee, "preferredAngle")], (prefers, 0, 0))

    def test_a_goal_drawn_as_a_locator_is_the_handle_too(self):
        # The other app writes its handle object as a transform with a locator: the handle
        # draws itself, so the locator goes, and comes back with the node taken back.
        goal = self.scene.find("goal")[0]
        self.scene.make("locator", "goalShape", goal, 'setAttr ".los" -type "double3" 2 2 2 ;')
        record = self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/goal"}], solver="rotate_plane")
        self.built({**record, "name": "goal"})
        self.assertEqual(goal.type, "ikHandle")
        self.assertEqual([self.scene.nodes[uid].type for uid in goal.children], [])
        self.builder.remove("rec")
        shapes = [self.scene.nodes[uid] for uid in goal.children]
        self.assertEqual([(s.type, s.name) for s in shapes], [("locator", "goalShape")])
        self.assertTrue(any("los" in line for line in shapes[0].text))

    def test_an_ik_named_otherwise_makes_its_handle_so(self):
        record = self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/goal"}], solver="rotate_plane")
        self.built({**record, "name": "leg_IK"})
        kinds = {node.name: node.type for node in self.scene.nodes.values()}
        self.assertEqual((kinds.get("leg_IK"), kinds.get("goal")), ("ikHandle", "transform"))
        self.assertIn("leg_IK_pointConstraint1", kinds)

    def test_with_no_pole_a_single_chain_is_maya_s_single_chain_handle(self):
        """A chain no pole holds is the one each app's own solver bends."""
        self.ik(self.chain, "goal", solver="single_chain")
        self.assertEqual(sorted(n.type for n in self.scene.nodes.values() if n.type.endswith("solver")), ["ikSCsolver"])

    def test_a_chain_no_pole_holds_is_built_alike_at_whatever_frame_the_file_stands(self):
        """Bug/Fixed 2026-12-22: each app's own solver bends such a chain (``RigRecord.free_ids``),
        yet it was held to where its joints stood, so one saved while its goal was away from
        its rest was refused and baked; and its handle, whose turn is the plane Maya bends it
        in, took the turn its last joint had at that frame."""

        class Own(ptk.PureMaChannels):
            def own_place(self, node):
                return ((0.0, 0.0, 0.0),) * 2 + ((1.0, 1.0, 1.0),) if node.name in ("hip", "knee") else None

        said = []
        for posed, tip in ((False, None), (True, None), (False, [0.0, -0.05, -0.01]), (True, [0.0, -0.05, -0.01])):
            with self.subTest(posed=posed, tip=tip):
                self.setUp()
                self.channels = Own(self.SOURCE)
                self.scene.put(self.foot, "jo", 0, 30, 0, kind="double3")  # its own axes are none of the plane's
                if posed:  # as the other app's solver left it, its goal away
                    self.scene.put(self.hip, "r", 25, 10, 5, kind="double3")
                    self.scene.put(self.knee, "r", 30, -5, 0, kind="double3")
                    stood = MaEval(self.scene).world(self.foot)[12:15]
                    self.scene.put(self.scene.find("goal")[0], "t", *stood, kind="double3")
                chain = self.chain[:2] if tip else self.chain
                self.ik(chain, "goal", solver="single_chain", **({"tip": tip} if tip else {}))
                handle = next(node for node in self.scene.nodes.values() if node.type == "ikHandle")
                said.append(MaEval(self.scene).three(handle, "rotate"))
        for turn in said[1:]:
            self.near(turn, said[0], 6)

    def test_what_follows_a_chain_no_pole_holds_is_held_no_tighter_than_the_chain(self):
        """Bug: a node that copies a joint of a chain each app's solver bends its own way was held to
        where it stood, so in a file saved while the goal was away it was refused and baked, and
        built where the goal was at rest. Fixed: 2026-12-31"""

        class Own(ptk.PureMaChannels):
            def own_place(self, node):
                return ((0.0, 0.0, 0.0),) * 2 + ((1.0, 1.0, 1.0),) if node.name in ("hip", "knee") else None

        for posed in (False, True):
            with self.subTest(posed=posed):
                self.setUp()
                self.channels = Own(self.SOURCE)
                tag = self.node("tag")
                if posed:  # as the other app's solver left it, its goal away and its plane turned
                    self.scene.put(self.hip, "r", 25, 60, 5, kind="double3")
                    self.scene.put(self.knee, "r", 30, -5, 0, kind="double3")
                    stood = MaEval(self.scene).world(self.foot)[12:15]
                    self.scene.put(self.scene.find("goal")[0], "t", *stood, kind="double3")
                self.scene.put(tag, "t", *MaEval(self.scene).world(self.knee)[12:15], kind="double3")
                target = {"id": self.path("tag"), "channels": ["translate"]}
                self.built(
                    self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/goal"}], name="leg", solver="single_chain"),
                    self.record("transform/blend", target, [{"role": "space", "id": self.path("knee")}], name="copy", maintain_offset=False),
                )
                for place in ((0, 0, 0), (1, 2, 1)):
                    moved = dict(zip(("goal__tx", "goal__ty", "goal__tz"), place))
                    self.near(self.at("tag", **moved), self.at("knee", **moved), 3)

    def test_a_handle_made_stands_at_its_goal_held_by_its_place_alone(self):
        """The other app's IK reaches for where its target stands, whatever way the target
        turns: the handle made for it stands at the goal with no offset, held there by a
        point constraint. Held by a parent constraint with an offset, turning the goal
        twisted a single chain. Fixed: 2026-12-19"""
        record = self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/goal"}], solver="single_chain")
        self.built({**record, "name": "leg_IK"})
        kinds = {node.name: node.type for node in self.scene.nodes.values()}
        self.assertEqual(kinds.get("leg_IK_pointConstraint1"), "pointConstraint")
        self.assertNotIn("parentConstraint", kinds.values())
        self.near(self.at("leg_IK", goal__ty=3), (0, 3, 0), 3)
        self.near(self.at("foot", goal__ty=3), (0, 3, 0), 2)
        self.near(self.at("knee", goal__rz=40), self.at("knee"), 3)

    def test_a_goal_that_turns_the_end_of_its_chain_is_one_ik_both_ways(self):
        """Bug, fixed 2026-12-24: an IK whose goal turns the last bone of its chain too was left
        to Maya's own solver, which gives that joint no turn of the goal's: up to 79 cm off."""
        for keyed in (False, True):
            with self.subTest(keyed=keyed):
                self.setUp()
                if keyed:  # what the joint holds of its own, beneath the solve
                    curve = self.scene.make("animCurveTA", "foot_rotateX")
                    MaParts(self.scene).key(curve, KeyCurve([CurveKey(1.0, 0.0), CurveKey(11.0, 40.0)]))
                    self.scene.wire(curve, "o", self.foot, "rx")
                goal, tip = self.scene.find("goal")[0], [0.0, 0.0, 2.0]  # in centimeters, as the file has it
                self.scene.put(goal, "t", *MaMatrix.point(tip, MaEval(self.scene).world(self.foot)), kind="double3")

                def stands():
                    values = MaEval(self.again())
                    return [values.world(values.scene.find(name)[0]) for name in ("foot", "goal")]

                foot, led = stands()
                off = MaMatrix.mul(foot, MaMatrix.inverse(led))
                self.ik(self.chain, "goal", solver="single_chain", tip=[v / 100 for v in tip], turns_end=True, constraints=[{"type": "IK", "use_rotation": True}])
                for turn in ((0, 0, 0), (20, -10, 35)):
                    self.scene.put(goal, "r", *turn, kind="double3")
                    foot, led = stands()
                    self.near(foot, MaMatrix.mul(off, led), 3)
                _graph, read, named = self._read_back()
                self.assertEqual((named, read["params"]["turns_end"], len(read["target"]["chain"])), (["goal"], True, 3))
                self.near(read["params"]["tip"], tip, 4)

    def _read_back(self):
        graph = MaRigReading(MaTextScene(self.again())).graph()
        (read,) = [r for r in graph["records"] if r["op"] == "ik"]
        goal = [s["id"].rsplit("/", 1)[-1] for s in read["sources"] if s["role"] == "goal"]
        return graph, read, goal

    def test_a_handle_that_says_nothing_but_its_goal_is_read_as_the_goal(self):
        """Maya needs a handle node where the other app's IK reaches for an object itself.
        One made for that (under the node that holds all its record ties, held at its goal
        with no offset, nothing else keying or reading it) says nothing its goal does not:
        the IK is read as reaching for the goal, named as Maya would name it, and the
        handle and what holds it there are the rig's apparatus. Read as a node, a rig made
        in the other app came back with an extra object for every IK. Fixed: 2026-12-19"""
        self.ik(self.chain, "goal", solver="single_chain")
        graph, read, goal = self._read_back()
        self.assertEqual(goal, ["goal"])
        self.assertNotIn("name", read)
        self.assertEqual([r["op"] for r in graph["records"]], ["ik"])  # what holds it there is its own part
        self.assertEqual(len(read["provenance"]), 2)
        # Each word names a node of the file as the file names it (``named_in``): what a
        # link to one of them is followed by (RIG_GRAPH_SCHEMA 15.32). Added: 2026-12-20
        back = self.again()
        took = {MaRigReading.named_in(word): word.split(":", 1)[0] for word in read["provenance"]}
        self.assertEqual({name: [node.type for node in back.find(name)] for name in took}, {name: [kind] for name, kind in took.items()})

    def test_a_handle_named_is_still_the_goal_and_the_ik_is_named_so(self):
        record = self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/goal"}], solver="single_chain")
        self.built({**record, "name": "leg_IK"})
        _graph, read, goal = self._read_back()
        self.assertEqual((goal, read.get("name")), (["goal"], "leg_IK"))

    def test_a_handle_that_says_more_than_its_goal_stays_a_node(self):
        def keyed(handle):
            self.key(handle, "rz", (1, 0), (10, 30))

        def offset(handle):
            held = next(node for node in self.scene.nodes.values() if node.type == "pointConstraint")
            self.scene.put(held, "o", 0.0, 1.0, 0.0, kind="double3")

        def elsewhere(handle):
            self.scene.hang(handle, self.node("ik_GRP"), self.scene.chains(handle.id)[0])

        def read_by_another(handle):
            self.scene.wire(handle, "tx", self.node("watcher"), "tx")

        def turned(handle):  # its chain is turned from another plane than the one it rests in
            self.scene.put(handle, "r", 20.0, 0.0, 0.0, kind="double3")

        for more in (keyed, offset, elsewhere, read_by_another, turned):
            with self.subTest(more.__name__):
                self.setUp()
                self.ik(self.chain, "goal", solver="single_chain")
                more(next(node for node in self.scene.nodes.values() if node.type == "ikHandle"))
                _graph, _read, goal = self._read_back()
                self.assertEqual(goal, ["ikHandle1"])

    def test_a_single_chain_handle_s_own_turn_is_said_to_hold_its_plane(self):
        """Bug, fixed 2026-12-23: it was said of none of them, so the other app solved a foot's ball
        with no plane, 29 degrees off. A twist and a pole its solver reads nothing of; one whose
        chain rests in a line folds toward its pole, which no turn says."""
        goal = {"kind": "goal"}
        for name, chain, line, held in (("two", self.chain, False, goal), ("one", self.chain[:2], False, goal), ("straight", self.chain, True, None)):
            with self.subTest(name):
                self.setUp()
                self.scene.put(self.foot, "t", *((0, -5, 1) if line else (0, -5, -1)), kind="double3")
                self.scene.put(self.scene.find("goal")[0], "t", *MaEval(self.scene).world(self.scene.find(chain[-1].rpartition("/")[2])[0])[12:15], kind="double3")
                self.ik(chain, "goal", solver="single_chain")
                handle = next(node for node in self.scene.nodes.values() if node.type == "ikHandle")
                self.scene.put(handle, "r", 20.0, 0.0, 0.0, kind="double3")
                self.scene.put(handle, "twi", 30.0)
                _graph, read, _goal = self._read_back()
                self.assertEqual((read["params"]["solver"], read["params"].get("pole_ref"), read["params"]["twist"]), ("single_chain", held, 0.0))

    def test_a_single_chain_s_handle_holds_its_plane_whatever_size_stands_between(self):
        """Maya reads that size, or that mirror, into the turn: a law like any other, which a builder
        follows, so its joints are held to where they stand."""
        for above in ((1, 1, 1), (-1, 1, 1), (1.3, 1.3, 1.3)):
            with self.subTest(above=above):
                self.setUp()
                control = self.node("control")
                self.scene.put(control, "s", *above, kind="double3")
                grip = self.node("grip", control, t=[at / by for at, by in zip(MaEval(self.scene).world(self.knee)[12:15], above)])
                self.built(self.record("transform/ik", {"chain": self.chain[:2]}, [{"role": "goal", "id": self.path("grip")}], solver="single_chain", pole_ref={"kind": "goal"}))
                self.assertEqual(grip.type, "ikHandle")
                _graph, read, _goal = self._read_back()
                self.assertEqual(read["params"]["pole_ref"], {"kind": "goal"})
                self.assertEqual(ptk.RigRecord.from_dict(read).free_ids(), {})

    def test_a_lone_joint_s_twist_is_said_from_one_axis_whatever_its_file_rounds(self):
        """Bug, fixed 2026-12-23: a joint alone under Maya's default solver came home an aim, and
        stood up to 167 degrees off by a twist, unsaid. The axis its plane is held by is the one its
        bone runs least along, down to the last digit of its file, by which a trip turned it over."""
        for across in (0.0, 1e-15):
            with self.subTest(across=across):
                self.setUp()
                self.scene.put(self.knee, "t", 5.0, 0.0, across, kind="double3")
                self.scene.put(self.scene.find("goal")[0], "t", *MaEval(self.scene).world(self.knee)[12:15], kind="double3")
                self.scene.put(self.scene.find("pole")[0], "t", 0.0, 10.0 - 5.0 * math.cos(math.radians(25.0)), 5.0 * math.sin(math.radians(25.0)), kind="double3")
                self.ik(self.chain[:2], "goal", "pole", solver="rotate_plane", twist=25.0)
                handle = next(node for node in self.scene.nodes.values() if node.type == "ikHandle")
                self.assertAlmostEqual(MaEval(self.scene).number(handle, "twist"), math.radians(25.0 if not across else -65.0), 6)
                _graph, read, _goal = self._read_back()
                self.assertEqual(read["params"]["solver"], "rotate_plane")
                self.assertAlmostEqual(read["params"]["twist"], 25.0, 6)

    def test_what_a_single_chain_turns_by_is_its_handle_whatever_the_ik_is_named(self):
        """The turn of what it reaches for holds its plane, so that is the handle, its own turn
        kept; one drawn as something a handle is not has a handle that turns with it."""
        for drawn in (False, True):
            with self.subTest(drawn=drawn):
                self.setUp()
                goal = self.scene.find("goal")[0]
                self.scene.put(goal, "t", *MaEval(self.scene).world(self.knee)[12:15], kind="double3")
                turn = [math.degrees(v) for v in MaMatrix.euler(MaMatrix.about([0.0, -5.0 / math.sqrt(26.0), 1.0 / math.sqrt(26.0)], 0.7))]
                for node in (goal, self.hip):  # about its bone, so that its end stands where it did
                    self.scene.put(node, "r", *turn, kind="double3")
                if drawn:
                    self.scene.make("mesh", "goalShape", goal)
                record = self.record("transform/ik", {"chain": self.chain[:2]}, [{"role": "goal", "id": "/goal"}], solver="single_chain", pole_ref={"kind": "goal"})
                self.built({**record, "name": "ball_IK"})
                kinds = Counter(node.type for node in self.scene.nodes.values())
                self.assertEqual((goal.type, kinds["ikHandle"], kinds["orientConstraint"]), ("transform", 1, 1) if drawn else ("ikHandle", 1, 0))
                stood, spun = self.world("hip"), self.world("hip", goal__ry=50.0)
                name = "ball_IK" if drawn else "goal"
                self.near(self.world(name)[:12], MaEval(self.scene).world(goal)[:12])
                self.assertGreater(max(abs(a - b) for a, b in zip(stood, spun)), 0.1)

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

    def test_a_group_between_two_joints_of_a_chain_is_no_part_of_it(self):
        """Read and built again it is the one chain, its end under the group that carries it. Bug, fixed
        2026-12-30: the reader took such a chain for the joints past the group, and the builder refused it."""
        group = self.node("group", self.knee, t=(0.5, 0.3, 0.2))
        self.node("toe", group, kind="joint", t=(-0.5, -5.3, -1.2))
        chain = [*self.chain[:2], self.path("toe")]
        self.ik(chain, "goal", "pole", solver="rotate_plane")
        self.near(self.at("toe", goal__ty=3), (0, 3, 0), 2)
        (effector,) = (node for node in self.scene.nodes.values() if node.type == "ikEffector")
        self.assertEqual("group", self.scene.nodes[effector.parents[0]].name)
        (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "ik"]
        self.assertEqual(chain, read["target"]["chain"])

    def test_the_chains_of_each_namespace_have_a_solver_of_their_own(self):
        """As the files Maya references do. Bug, fixed 2026-12-30: one solver served them all, and Maya bends a
        chain of several angles by the chain set up before it on its solver (``MaIk.scale``; measured in Maya
        2025: 1.4 cm and 17 degrees off beside another file's), so it was refused, and its joints were keyed."""
        self.node("a:goal2", t=(20, 0, 0))
        hip = self.node("a:hip2", kind="joint", t=(20, 10, 0))
        knee = self.node("a:knee2", hip, kind="joint", t=(0, -5, 1))
        self.node("a:foot2", knee, kind="joint", t=(0, -5, -1))
        there = [self.path(name).replace(":", "_") for name in ("a:hip2", "a:knee2", "a:foot2", "a:goal2")]
        records = [
            self.record("transform/ik", {"chain": chain}, [{"role": "goal", "id": goal}], name=goal)
            for chain, goal in ((self.chain, "/goal"), (there[:3], there[3]))
        ]
        self.built(*records)
        solvers = [node for node in self.scene.nodes.values() if node.type == "ikRPsolver"]
        self.assertEqual(sorted(node.name for node in solvers), ["a:ikRPsolver", "ikRPsolver"])
        self.assertEqual([solve._before for solve in ptk.MaIk.chains(MaEval(self.scene)).values()], [None] * 4)

    def test_joints_no_one_chain_holds_are_refused(self):
        self.node("lone", kind="joint")
        said = self.build(self.record("transform/ik", {"chain": [self.chain[0], "/lone"]}, [{"role": "goal", "id": "/goal"}]))
        self.assertEqual(said["built"], [])
        self.assertIn("by no chain of joints", said["report"][-1]["detail"]["error"])

    def test_a_handle_no_spline_leads_says_nothing_of_a_curve(self):
        """Root on curve is a spline handle's alone: a rotate plane or single chain handle
        states none, as Maya writes one."""
        for solver in ("rotate_plane", "single_chain"):
            with self.subTest(solver=solver):
                self.setUp()
                self.ik(self.chain, "goal", solver=solver)
                (handle,) = [node for node in self.scene.nodes.values() if node.type == "ikHandle"]
                self.assertEqual([line for line in handle.text if ".roc" in line], [])

    def test_a_solved_joint_turns_with_its_goal_at_the_saved_frame_too(self):
        """Maya solves a chain as it opens the file, so what the file says a joint was left at
        is never its turn. Read as its turn at the saved frame, a chain stood up to 3.9 cm off
        there, in one frame alone. The rule is gone: 2026-12-24"""
        values = MaEval(self.scene)
        saved, stated = values.saved_frame, values.three(self.knee, "rotate")
        names = [node.name for node in self.scene.nodes.values()]
        record = self.record("transform/ik", {"chain": self.chain}, [{"role": "goal", "id": "/goal"}], solver="rotate_plane")
        graph = {"version": 1, "source": self.SOURCE, "nodes": [{"id": self.path(n)} for n in names], "records": [record]}
        transforms = [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")]
        said = MaRigBuilder(self.scene, values).build(graph, transforms)
        self.assertEqual(said["built"], ["rec"], said["report"])
        self.assertEqual(values.saved_frame, saved)
        self.scene.put(self.scene.find("goal")[0], "ty", 3.0)
        values.forget()
        self.assertGreater(math.dist(values.three(self.knee, "rotate"), stated), 0.1)

    def test_a_builder_takes_back_nothing_before_it_builds(self):
        """A builder holds what a build leaves from the start: taking back a record it never
        built takes back nothing."""
        self.assertEqual(MaRigBuilder(self.scene).remove("rec"), 0)


class TestCurves(_Case):
    def setUp(self):
        super().setUp()
        # A straight run of three spans, ten long.
        self.points = [(0, 0, 0), (10 / 9, 0, 0), (30 / 9, 0, 0), (60 / 9, 0, 0), (80 / 9, 0, 0), (10, 0, 0)]
        self.way, self.shape = self.line("way")

    def line(self, name, parent=None):
        """A curve called *name* through :attr:`points`: its node and its shape."""
        node = self.node(name, parent)
        shape = self.scene.make("nurbsCurve", f"{name}Shape", node)
        rows = "\n".join("\t" * 2 + " ".join(f"{v:.17g}" for v in point) for point in self.points)
        self.scene.say(shape, f'setAttr ".cc" -type "nurbsCurve" \n\t\t3 3 0 no 3\n\t\t8 0 0 0 1 2 3 3 3\n\t\t{len(self.points)}\n{rows}\n\t\t')
        return node, shape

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

    def test_a_path_is_made_as_mayas_command_makes_one(self):
        """Its place keyed on the path itself, its axes either way round, and what the node's
        own pivot takes away added back."""
        self.node("car", r=(180, 90, 0))
        self.node("above", t=(0, 0, 50))
        u = {"keys": KeyCurve([CurveKey(1.0, 0.0), CurveKey(24.0, 1.0)]).to_dict()}
        sources = [{"role": "curve", "id": "/way"}, {"role": "up", "id": "/above"}]
        params = {"front_axis": [0, 0, -1], "up_axis": [-1, 0, 0], "up_ref": {"kind": "object", "role": "up"}}
        self.built(self.record("transform/path", {"id": "/car"}, sources, u=u, follow=True, **params))
        made = next(node for node in self.scene.nodes.values() if node.type == "motionPath")
        self.assertEqual([made.values.get(name) for name in ("frontAxis", "inverseFront", "upAxis", "inverseUp", "worldUpType")], [2, True, 0, True, 1])
        self.assertEqual(self.scene.nodes[made.sources["uValue"][0]].type, "animCurveTL")
        self.assertEqual(Counter(node.type for node in self.scene.nodes.values())["addDoubleLinear"], 3)
        self.near(self.world("car")[8:11], (-1, 0, 0))

    def follow(self, name, kind="transform", parent=None, **params):
        """*name*, which stands as the path at 0.5 turns it, run along the way in the world: the
        record a reader takes of the file."""
        params = {"front_axis": [1, 0, 0], "up_axis": [0, 1, 0], "up_ref": {"kind": "axis", "vector": [0, 0, 1]}, "u": 0.5, "follow": True, **params}
        self.built(self.record("transform/path", {"id": self.path(name)}, [{"role": "curve", "id": "/way"}], **params))
        (told,) = [record for record in MaRigReading(MaTextScene(self.again())).graph()["records"] if record["op"] == "path"]
        return told

    def test_a_path_runs_in_the_world_whatever_its_node_hangs_under(self):
        """Bug, fixed 2026-12-23: Maya gives a node its place on a path by its own channels, so
        one under a turned node stood where that took it, and was keyed instead."""
        above = self.node("above", t=(0, 7, 0), r=(90, 0, 0))
        stood = [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 5, 0, 0, 1]  # its up along the world's Z
        self.node("car", above, t=(5, 0, 7))
        told = self.follow("car")
        self.near(self.world("car"), stood)
        self.near(self.world("car", above__ty=30, above__rx=20), stood)
        self.near(self.at("car", way__ty=4), (5, 4, 0))
        self.assertEqual(told["sources"], [{"id": "/way", "role": "curve"}])
        self.assertEqual((told["params"]["front_axis"], told["params"]["up_axis"], told["params"]["up_ref"]), ([1, 0, 0], [0, 1, 0], {"kind": "axis", "vector": [0, 0, 1]}))
        self.assertNotIn("transformGeometry", {record["op"] for record in MaRigReading(MaTextScene(self.again())).graph()["records"]})

    def test_a_path_banks_alike_whatever_its_node_hangs_under(self):
        """Bug, fixed 2026-12-26: a bank is told by the bend of the curve as its node's parent
        sees it, and under a sized one that is another bend: 42 cm off in its turn."""
        params = {"front_axis": [1, 0, 0], "up_axis": [0, 1, 0], "up_ref": {"kind": "axis", "vector": [0, 1, 0]}, "u": 0.5, "follow": True}
        turned = {}
        for size in (0.0, 1.0, 1.7):  # none: no bank
            self.setUp()
            self.points = [(0, 0, 0), (2, 0, 0), (5, 0, 1), (7, 0, 4), (7, 0, 7), (6, 0, 9)]
            self.line("bent")
            above = self.node("above", t=(0, 7, 0), r=(20, 40, 0))
            self.scene.put(above, "s", *(size or 1.0,) * 3, kind="double3")
            self.node("car", above)
            graph = {"version": 1, "source": dict(self.SOURCE), "nodes": [{"id": i} for i in ("/bent", "/above", "/above/car")]}
            graph["records"] = [self.record("transform/path", {"id": "/above/car"}, [{"role": "curve", "id": "/bent"}], **params, **({"bank": {"scale": 1.0, "limit": 90.0}} if size else {}))]
            self.builder = MaRigBuilder(self.scene, channels=self.channels)
            landing = ptk.RigLanding(None, landed={"/above/car": {}})  # it stands where its path has it
            self.assertEqual(self.builder.build(graph, [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")], landing=landing)["built"], ["rec"])
            world = self.world("car")
            turned[size] = [v / (size or 1.0) for at in (0, 4, 8) for v in world[at : at + 3]]
        self.near(turned[1.7], turned[1.0])
        self.assertGreater(max(abs(a - b) for a, b in zip(turned[1.0], turned[0.0])), 0.05)

    def test_a_path_minds_a_parent_a_matrix_moves(self):
        """One that stands as the world does where the file is saved, and moves by its offset
        parent matrix."""
        lead, above = self.node("lead"), self.node("above")
        self.scene.wire(lead, "wm", above, "opm")
        self.node("car", above, t=(5, 0, 0), r=(90, 0, 0))
        self.follow("car")
        self.near(self.at("car", lead__ty=30, lead__rx=20), (5, 0, 0))

    def test_and_so_does_what_says_its_up(self):
        for up_ref in ({"kind": "point", "at": [0.05, 0.0, 0.5]}, {"kind": "object", "role": "up"}, {"kind": "object_axis", "role": "up", "axis": [0, 1, 0]}):
            with self.subTest(up_ref=up_ref):
                self.setUp()
                above = self.node("above", t=(0, 7, 0), r=(90, 0, 0))
                self.node("lead", t=(5, 0, 50), r=(90, 0, 0))
                self.node("car", above, t=(5, 0, 7))
                sources = [{"role": "curve", "id": "/way"}, *([{"role": "up", "id": "/lead"}] if "role" in up_ref else [])]
                params = {"front_axis": [1, 0, 0], "up_axis": [0, 1, 0], "up_ref": up_ref, "u": 0.5, "follow": True}
                self.built(self.record("transform/path", {"id": "/above/car"}, sources, **params))
                self.near(self.world("car", above__rx=20)[4:7], (0, 0, 1))
                back = MaTextScene(self.again())
                (told,) = [record for record in MaRigReading(back).graph()["records"] if record["op"] == "path"]
                held = {**up_ref, **({"at": [v * 100.0 for v in up_ref["at"]]} if "at" in up_ref else {})}
                self.assertEqual((told["params"]["up_ref"], len(told["sources"])), (held, len(sources)))

    def over(self, owner, expr="a", *more, **params):
        """The records of *owner* on the way above channels of its own: where the path is, and
        the matrix that reads it."""
        held = {"front_axis": [1, 0, 0], "up_axis": [0, 1, 0], "up_ref": {"kind": "axis", "vector": [0, 0, 1]}, "follow": True, **params}
        path = self.record("transform/path", {"id": "#car_path", "channels": ["world"]}, [{"role": "curve", "id": "/way"}], "p", **held)
        return path, self.record("transform/matrix", {"id": owner, "channels": ["offset_parent"]}, [{"role": "a", "id": "#car_path"}, *more], "m", expr=expr)

    def test_a_node_keeps_its_own_place_and_its_keys_on_a_path(self):
        """Added: 2026-12-23. The path stands over them, so each is where a person looks for it: the
        keys on the node, the way along on a ``motionPath``; no node more in the outliner."""
        self.key(self.node("car", t=(0, 1, 0), r=(0, 0, 0)), "ty", (1.0, 1.0), (10.0, 3.0))
        u = {"keys": KeyCurve([CurveKey(1.0, 0.0), CurveKey(10.0, 1.0)]).to_dict()}
        transforms = [node.name for node in self.scene.nodes.values() if self.scene.is_a(node, "transform")]
        self.built(*self.over("/car", u=u))
        self.assertEqual([node.name for node in self.scene.nodes.values() if self.scene.is_a(node, "transform")], transforms)
        # Its own Y, up the path, is the world's Z.
        self.near(self.world("car", 1.0), [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 1, 1])
        self.near(self.at("car", 10.0), (10, 0, 3))
        self.near(self.at("car", 10.0, way__rz=90), (0, 10, 3))
        car = self.scene.find("car")[0]
        self.assertEqual(self.scene.nodes[car.sources["translateY"][0]].type, "animCurveTL")
        kinds = Counter(node.type for node in self.scene.nodes.values())
        self.assertEqual((kinds["motionPath"], kinds["composeMatrix"], kinds["multMatrix"], kinds["addDoubleLinear"]), (1, 1, 0, 0))
        path, matrix = MaRigReading(MaTextScene(self.again())).graph()["records"]
        self.assertEqual((path["target"], matrix["target"]), ({"id": "#car_path", "channels": ["world"]}, {"id": "/car", "channels": ["offset_parent"]}))
        self.assertEqual((path["params"]["front_axis"], path["params"]["up_axis"], path["params"]["up_ref"]), ([1, 0, 0], [0, 1, 0], {"kind": "axis", "vector": [0, 0, 1]}))
        self.assertEqual((path["params"]["u"]["keys"]["times"], matrix["params"]["expr"]), ([1.0, 10.0], "a"))

    def test_and_so_does_one_under_a_node_that_moves(self):
        """The other app adds the path's place in the owner's parent's own frame."""
        above = self.node("above", t=(0, 7, 0), r=(90, 0, 0))
        self.node("car", above, t=(0, 1, 0))
        self.built(*self.over("/above/car", "b * a * inverse(b)", {"role": "b", "id": "/above"}, u=0.5))
        for turned in ({}, {"above__ty": 30, "above__rx": 20}):
            stood = MaMatrix.mul(MaMatrix.mul([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1], self.world("above", **turned)), [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 5, 0, 0, 1])
            self.near(self.world("car", **turned), stood)

    def test_a_path_that_only_places_leaves_the_turn(self):
        self.node("car", t=(0, 1, 0), r=(0, 0, 30))
        path, matrix = self.over("/car", u=0.5)
        path["params"] = {"u": 0.5, "follow": False}
        self.built(path, matrix)
        self.near(self.world("car", way__rz=90), [math.cos(math.pi / 6), 0.5, 0, 0, -0.5, math.cos(math.pi / 6), 0, 0, 0, 0, 1, 0, 0, 6, 0, 1])
        self.assertEqual(MaRigReading(MaTextScene(self.again())).graph()["records"][0]["params"], {"u": 0.5, "follow": False})

    def test_the_clock_the_other_app_runs_a_path_by_is_kept(self):
        """Which of the curve's clock and the constraint's offset moves, and over how many frames:
        nothing Maya has a word for, and nothing its own motion path plays by."""
        self.node("car", t=(0, 1, 0))
        words = [{"type": "FOLLOW_PATH", "clock": {"duration": 48, "moves": "offset", "at": 12.0}}]
        self.built(*self.over("/car", u=0.5, constraints=words))
        self.assertEqual(MaRigReading(MaTextScene(self.again())).graph()["records"][0]["params"]["constraints"], words)

    def test_a_stack_reads_where_a_path_is(self):
        """A path among other constraints, one expression of what they compute: it reads the
        path's place off the same ``composeMatrix``, and says it so."""
        self.node("held", t=(1, 1, 1))
        program = "\n".join(f"O[{k}] = {'1.0' if k in (0, 4, 8) else '0.0'}" for k in range(9)) + "".join(f"\nO[{9 + k}] = I[{1 + k}] * I[0]" for k in range(3))
        places = [{"role": f"I{1 + k}", "id": "#car_path", "measure": "place", "part": f"t{axis}"} for k, axis in enumerate("xyz")]
        words = [{"type": "FOLLOW_PATH", "name": "ride", "influence": "I0", "settings": {}, "path": "I1"}]
        stack = self.record("transform/stack", {"id": "/held", "channels": ["offset_parent"]}, [{"role": "I0", "weight": 0.5}, *places], "m", program=program, constraints=words)
        self.built(self.over("/held", u=0.8)[0], stack)
        self.near(self.at("held"), (4, 0, 0))
        self.near(self.at("held", way__ty=4), (4, 2, 0))
        graph = MaRigReading(MaTextScene(self.again())).graph()
        path, read = graph["records"]
        by = {source["role"]: source for source in read["sources"]}
        self.assertEqual((read["op"], by[read["params"]["constraints"][0]["path"]]["id"]), ("stack", path["target"]["id"]))
        self.assertEqual(RigGraph.from_dict(graph).problems(), [])

    def test_a_path_twists_what_is_on_it_by_where_that_is(self):
        """Added: 2026-12-23. The roll the other app's curves give what follows them (its curve's
        twist mode, a point's tilt) is a driven key over the path's own place, the same one way
        along the curve whichever way the node faces, over channels of its own or in their place."""
        along = [[0.0, 0.0], [0.5, 60.0], [1.0, -30.0]]
        u = {"keys": KeyCurve([CurveKey(1.0, 0.0, interpolation="linear"), CurveKey(9.0, 1.0)]).to_dict()}
        for front, faces in (([1, 0, 0], 0), ([-1, 0, 0], 180)):
            for over in (False, True):
                with self.subTest(front=front, over=over):
                    self.setUp()
                    self.node("car", r=(0, 0, 0) if over else (90, 0, faces))
                    path, matrix = self.over("/car", front_axis=front, u=u, twist={"along": along})
                    if over:
                        self.built(path, matrix)
                    else:
                        self.built({**path, "target": {"id": "/car", "channels": ["translate", "rotate"]}})
                    for frame, turn in ((1.0, 0.0), (3.0, 30.0), (5.0, 60.0), (7.0, 15.0), (9.0, -30.0)):  # its own Y, up the path at no twist
                        turn = math.radians(turn)
                        self.near(self.world("car", frame)[4:7], (0, -math.sin(turn), math.cos(turn)), 4)
                    self.assertEqual(sorted(node.type for node in self.scene.nodes.values() if node.type.startswith("animCurve")), ["animCurveTL", "animCurveUA"])
                    read = MaRigReading(MaTextScene(self.again())).graph()["records"][0]
                    self.assertEqual((read["params"]["front_axis"], read["params"]["twist"]), (front, {"along": along}))
                    self.assertTrue(any(word.startswith("animCurveUA:") for word in read["provenance"]), read["provenance"])

    def test_a_path_rolls_what_is_on_it_as_its_way_bends(self):
        """Added: 2026-12-24. How the other app's curve turns what follows it, while its points
        move, is no one turn by place: keys of the path's own front twist, the same way about
        the curve whichever way the node faces, and read as they were said."""
        roll = {"keys": KeyCurve([CurveKey(1.0, 0.0, interpolation="linear"), CurveKey(5.0, 60.0, interpolation="linear"), CurveKey(9.0, -30.0, interpolation="linear")]).to_dict()}
        u = {"keys": KeyCurve([CurveKey(1.0, 0.0, interpolation="linear"), CurveKey(9.0, 1.0)]).to_dict()}
        for front in ([1, 0, 0], [-1, 0, 0]):
            for words in ([{"type": "FOLLOW_PATH", "twist_mode": "MINIMUM", "rolls": True}], None):
                with self.subTest(front=front, words=words):
                    self.setUp()
                    self.node("car")
                    self.built(*self.over("/car", front_axis=front, u=u, twist={"roll": roll}, **({"constraints": words} if words else {})))
                    for frame, turn in ((1.0, 0.0), (3.0, 30.0), (5.0, 60.0), (7.0, 15.0), (9.0, -30.0)):
                        turn = math.radians(turn)
                        self.near(self.world("car", frame)[4:7], (0, -math.sin(turn), math.cos(turn)), 4)
                    ((what, read),) = MaRigReading(MaTextScene(self.again())).graph()["records"][0]["params"]["twist"].items()
                    way = 1.0 if words or front[0] > 0 else -1.0  # with none of its words, what Maya's own dial says
                    self.assertEqual(what, "roll" if words else "front")
                    self.near(read["keys"]["values"], [way * turn for turn in (0.0, 60.0, -30.0)])

    def test_a_path_goes_round_a_closed_way_again(self):
        """Added: 2026-12-24. Maya's stands at the end of its way, the other app's goes round: an
        attribute of the path's own counts its laps, over channels of the node's own or in their
        place."""
        shape = next(node for node in self.scene.nodes.values() if node.name == "wayShape")
        self.scene.say(shape, 'setAttr ".cc" -type "nurbsCurve" \n\t\t1 4 1 no 3\n\t\t5 0 1 2 3 4\n\t\t5\n\t\t0 0 0\n\t\t10 0 0\n\t\t10 10 0\n\t\t0 10 0\n\t\t0 0 0\n\t\t')
        u = {"keys": KeyCurve([CurveKey(1.0, -1.0, interpolation="linear"), CurveKey(9.0, 3.0)]).to_dict()}
        self.node("car")
        self.built(*self.over("/car", u=u, laps=True))
        for frame, stood in ((1.0, (0, 0, 0)), (1.5, (10, 0, 0)), (4.0, (10, 10, 0)), (6.0, (10, 10, 0)), (8.5, (0, 10, 0)), (9.0, (0, 0, 0))):
            self.near(self.at("car", frame), stood)
        path = MaRigReading(MaTextScene(self.again())).graph()["records"]
        self.assertEqual([record["op"] for record in path], ["path", "matrix"])
        self.assertEqual((path[0]["params"]["laps"], path[0]["params"]["u"]["keys"]["values"]), (True, [-1.0, 3.0]))

    def test_a_path_goes_on_past_an_open_way(self):
        """Added: 2026-12-24. Straight on, as the other app's does, in the axes it is turned to
        there; one that turns nothing, in the world's."""
        u = {"keys": KeyCurve([CurveKey(1.0, -1.0, interpolation="linear"), CurveKey(9.0, 3.0)]).to_dict()}
        beyond = [[-0.1, 0.0, 0.02], [0.1, 0.03, 0.0]]
        turned, by = ((-10, -2, 0), (30, 0, 6)), {"up_ref": {"kind": "object_axis", "role": "up", "axis": [0, 0, 1]}}
        for follow, up, (before, after) in ((True, {}, turned), (True, by, turned), (False, {}, ((-10, 0, 2), (30, 6, 0)))):  # its own Y is the world's Z
            with self.subTest(follow=follow, up=up):
                self.setUp()
                self.node("car")
                path, matrix = self.over("/car", u=u, follow=follow, beyond=beyond, **up)
                path["sources"] += [{"role": "up", "id": "/way"}] if up else []
                if not follow:
                    path["params"] = {name: path["params"][name] for name in ("u", "follow", "beyond")}
                self.built(path, matrix)
                for frame, stood in ((1.0, before), (3.0, (0, 0, 0)), (4.0, (5, 0, 0)), (5.0, (10, 0, 0)), (9.0, after)):
                    self.near(self.at("car", frame), stood)
                graph = MaRigReading(MaTextScene(self.again())).graph()
                self.assertEqual(([record["op"] for record in graph["records"]], graph["records"][1]["params"]["expr"]), (["path", "matrix"], "a"))
                self.near(sum(graph["records"][0]["params"]["beyond"], []), [v * 100.0 for v in sum(beyond, [])])

    def test_a_path_gives_a_turn_in_the_order_its_node_has(self):
        """Bug, fixed 2026-12-24: the node was given the path's own order, xyz, and came home
        turned by another than its own."""
        car = self.node("car", t=(5, 0, 0), r=(90, 0, 0))
        self.scene.put(car, "ro", 3)
        self.follow("car")
        self.assertEqual(MaEval(self.scene).get(car, "rotateOrder"), 3)

    def test_a_twist_by_place_goes_with_no_other_about_its_front(self):
        for more in ({"twist": {"along": [[0, 0], [1, 90]], "front": 20}}, {"twist": {"along": [[0, 0], [1, 90]], "roll": 20}}, {"twist": {"roll": 20, "front": 20}}, {"twist": {"along": [[0, 0], [1, 90]]}, "parametric": [0, 1]}):
            with self.subTest(more):
                self.setUp()
                self.node("car")
                said = self.build(*self.over("/car", u=0.5, **more))
                self.assertEqual(said["built"], [])
                self.assertIn("twisted", str(said["report"]))

    def test_a_path_gives_a_joint_its_whole_turn(self):
        """Bug, fixed 2026-12-23: a joint's orient turns it on past what a path gives it, so one
        a root holds its up axis change in was refused, and keyed."""
        joint = self.node("bone", kind="joint", t=(5, 0, 0))
        self.scene.put(joint, "jo", 90.0, 0.0, 0.0, kind="double3")
        told = self.follow("bone")
        self.near(self.world("bone"), [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 5, 0, 0, 1])
        self.assertEqual((told["params"]["front_axis"], told["params"]["up_axis"]), ([1, 0, 0], [0, 1, 0]))

    def test_a_path_twists_a_node_the_way_the_graph_says(self):
        """Bug, fixed 2026-12-23: Maya twists about the axes a path turns, so a rotate axis that
        turned one of them round twisted its node the other way."""
        for way in ("front", "up", "side"):
            with self.subTest(way=way):
                self.setUp()
                car = self.node("car", t=(5, 0, 0))
                plain = MaMatrix.rotation([math.radians(30.0 * (name == way)) for name in ("front", "up", "side")])
                want = MaMatrix.mul(plain, [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 5, 0, 0, 1])
                self.scene.put(car, "ra", 90.0, 0.0, 0.0, kind="double3")
                self.scene.put(car, "r", *map(math.degrees, MaMatrix.euler(MaMatrix.mul(MaMatrix.rotation([-math.pi / 2, 0, 0]), want))), kind="double3")
                told = self.follow("car", twist={way: 30.0})
                self.near(self.world("car"), want)
                self.near([told["params"]["twist"][way]], [30.0])
                self.assertEqual(any(MaEval(self.scene).three(car, "rotateAxis")), way != "side")  # kept, where it can be

    def test_a_chain_lies_along_its_curve(self):
        joints, above = [], None
        for at in range(5):
            above = self.node(f"bone{at}", above, kind="joint", t=(2 if at else 0, 0, 0))
            joints.append(self.path(above.name))
        self.built(self.record("transform/spline_ik", {"chain": joints}, [{"role": "curve", "id": "/way"}]))
        self.near(self.at("bone4"), (8, 0, 0), 2)
        self.near(self.at("bone4", way__rz=90), (0, 8, 0), 2)

    def spline_chain(self, under=None, curve="way", sized=None, flag=False, aside=None, channels=(), **params):
        """A chain of five joints (hung *under* a node) the curve called *curve* leads, its
        first keyed where it stands; the first joint, and the handle made. *sized*, it
        arrives as the other app's solver left a chain it fits to its curve: its first joint
        that many times as long, each below it taking the size above (no scale set aside,
        stated as *flag*). *aside*, its first joint's ``inverseScale`` states that size and
        nothing gives it. *channels*: what of each joint the other app's solver gave."""
        joints, above = [], under
        for at in range(5):
            over, above = above, self.node(f"bone{at}", above, kind="joint", t=(2 if at else 0, 0, 0))
            if not at and aside:
                self.scene.put(above, "is", *aside, kind="double3")
            elif not at and over is not None and over.type == "joint":
                self.scene.wire(over, "s", above, "is")  # as Maya wires a joint made under a joint
            if sized and not at:
                self.scene.put(above, "s", *(sized if isinstance(sized, tuple) else (sized, 1, 1)), kind="double3")
            elif sized:
                self.scene.put(above, "ssc", flag)
                if flag is not False:  # as a file states a chain whose joints were wired, the flag a number
                    self.scene.wire(over, "s", above, "is")
            joints.append(self.path(above.name))
        first = self.scene.find("bone0")[0]
        for channel in ("tx", "ty", "tz"):
            self.key(first, channel, (1, 0.0), (10, 0.0))
        self.built(self.record("transform/spline_ik", {"chain": joints, **({"channels": channels} if channels else {})}, [{"role": "curve", "id": self.path(curve)}], **params))
        return first, next(node for node in self.scene.nodes.values() if node.type == "ikHandle")

    def test_a_joint_beneath_a_whole_spline_solve_states_the_turn_the_solve_leaves_it(self):
        self.scene.put(self.scene.find("way")[0], "r", 0, 0, 90, kind="double3")
        self.spline_chain(blend=1.0, whole=["xyz"] * 4)
        self.builder.commit("rec")
        self.near(self.stated("bone4"), (0, 8, 0), 2)

    FITTED = {"enabled": True, "mode": "arc_length"}

    def test_a_chain_that_fits_its_curve_stands_each_joint_at_its_share_of_it(self):
        """``stretch`` (Blender's Y scale mode Fit Curve, its default): each joint stands at
        its share of the curve's length and its bone is as long as the way to the next. Maya's
        form is a network on the chain its own solver then strides: a point on the curve per
        joint at that share, the distance between neighbors over the bone's rest length into
        the joint's size down its bone. It crossed as a plain handle, live only while the
        curve kept the chain's length, and came back as Bone Original. Added: 2026-12-20"""
        self.spline_chain(sized=1.25, stretch=self.FITTED)
        # The curve is ten long and the chain eight: fitted, the chain is the curve's length.
        self.near(self.at("bone4"), (10, 0, 0), 2)
        self.near(self.at("bone2"), (5, 0, 0), 2)
        self.near(self.at("bone4", way__sx=2), (20, 0, 0), 2)
        self.near(self.at("bone1", way__sx=2), (5, 0, 0), 2)
        self.near(self.at("bone4", way__rz=90), (0, 10, 0), 2)
        kinds = Counter(node.type for node in self.scene.nodes.values())
        self.assertEqual((kinds["motionPath"], kinds["distanceBetween"]), (5, 4))
        shares = sorted(node.values["uValue"] for node in self.scene.nodes.values() if node.type == "motionPath")
        self.near(shares, (0, 0.25, 0.5, 0.75, 1.0))
        for at in range(4):
            self.assertEqual([plug for plug in self.scene.find(f"bone{at}")[0].sources if plug.startswith("scale")], ["scaleX"])
        for at in (1, 2, 3):  # a bone's size is its own: the one above passes none down
            self.assertNotEqual(self.scene.find(f"bone{at}")[0].values.get("segmentScaleCompensate"), False)
            self.assertIn("inverseScale", self.scene.find(f"bone{at}")[0].sources)
        # The joint the chain ends at is no bone of it: what it takes of the size above is its own to say.
        self.assertEqual(self.scene.find("bone4")[0].values.get("segmentScaleCompensate"), False)
        self.builder.remove("rec")  # taken back, each joint is as it arrived
        self.assertEqual(self.scene.find("bone2")[0].values.get("segmentScaleCompensate"), False)
        self.assertNotIn("inverseScale", self.scene.find("bone2")[0].sources)
        self.assertEqual(Counter(node.type for node in self.scene.nodes.values())["motionPath"], 0)

    def test_a_fitted_chain_reads_back_as_one_record(self):
        """The network is the solver's: read back, it is the ``spline_ik``'s ``stretch`` and no
        record of its own, so the other app builds its one constraint again."""
        self.spline_chain(sized=1.25, stretch=self.FITTED)
        records = MaRigReading(MaTextScene(self.again())).graph()["records"]
        self.assertEqual([(r["op"], r["params"].get("stretch")) for r in records], [("spline_ik", self.FITTED)])
        self.setUp()
        self.spline_chain()
        (plain,) = MaRigReading(MaTextScene(self.again())).graph()["records"]
        self.assertNotIn("stretch", plain["params"])

    def fitted_again(self):
        """The one record a fitted chain reads back as."""
        scene = MaTextScene(self.again())
        MaStill(scene).fold()  # as a reading of the file begins
        (read,) = MaRigReading(scene).graph()["records"]
        self.assertEqual(read["op"], "spline_ik")
        return read

    def test_a_fitted_chain_s_bones_take_their_size_across_too(self):
        """``side``: the power of a bone's size down its length that its other two axes take
        (the other app's Inverse Scale is -1, its Volume Preservation minus half its bulge):
        a ``multiplyDivide`` that raises the one into the other two, read back as said."""
        self.spline_chain(sized=(1.25, 1.25**-0.5, 1.25**-0.5), stretch={**self.FITTED, "side": -0.5})
        bone = self.scene.find("bone2")[0]
        self.assertEqual(sorted(plug for plug in bone.sources if plug.startswith("scale")), ["scaleX", "scaleY", "scaleZ"])
        self.near(self.builder.values.three(bone, "scale"), (1.25, 1.25**-0.5, 1.25**-0.5), 6)
        self.near(self.at("bone4", way__sx=2), (20, 0, 0), 2)
        self.assertEqual(self.fitted_again()["params"]["stretch"], {**self.FITTED, "side": -0.5})

    def test_a_fitted_chain_stands_where_its_shares_say(self):
        """``shares``: where each joint stands along the curve, said where it is not its
        bones' own lengths (the other app's even divisions); read back only where so."""
        joints, above = [], None
        for at, long in enumerate((0, 1, 3, 2, 2)):  # bones of unlike lengths, eight in all
            above = self.node(f"bone{at}", above, kind="joint", t=(long, 0, 0))
            joints.append(self.path(above.name))
        even = [0.0, 0.25, 0.5, 0.75, 1.0]
        for at, (rest, name) in enumerate(zip((1, 3, 2, 2), ("bone0", "bone1", "bone2", "bone3"))):  # as the other solver left it
            node = self.scene.find(name)[0]
            self.scene.put(node, "s", 2.5 / rest / (1 if not at else 2.5 / (1, 3, 2, 2)[at - 1]), 1, 1, kind="double3")
            if at:
                self.scene.put(node, "ssc", False)
        self.built(self.record("transform/spline_ik", {"chain": joints}, [{"role": "curve", "id": "/way"}], stretch={**self.FITTED, "shares": even}))
        self.near(self.at("bone1"), (2.5, 0, 0), 2)
        self.near(self.at("bone3"), (7.5, 0, 0), 2)
        self.near(self.fitted_again()["params"]["stretch"]["shares"], even, 9)

    def test_a_fitted_chain_under_a_sized_node_is_measured_in_its_frame(self):
        """The distance between two joints is measured where the chain hangs: under a node
        twice the size, a bone the curve gives ten is five long of its own."""
        rig = self.node("rig")
        self.scene.put(rig, "s", 2, 2, 2, kind="double3")
        self.spline_chain(under=rig, sized=0.625, stretch=self.FITTED)
        self.near(self.at("bone4"), (10, 0, 0), 2)
        self.near(self.builder.values.three(self.scene.find("bone1")[0], "scale"), (0.625, 1, 1), 6)
        self.assertEqual(Counter(node.type for node in self.scene.nodes.values())["multMatrix"], 1)
        self.assertEqual(self.fitted_again()["params"]["stretch"], self.FITTED)

    def test_a_chain_something_else_sizes_is_no_fitted_chain(self):
        """The fold takes the whole network or none of it: a joint sized by anything else
        (here its neighbor's rest length) is read as the nodes it is, never as ``stretch``."""
        self.spline_chain(sized=1.25, stretch=self.FITTED)
        size = self.builder.values.source(self.scene.find("bone2")[0], "scaleX")[0]
        self.scene.put(size, "i2x", 3.0)
        records = MaRigReading(MaTextScene(self.again())).graph()["records"]
        self.assertNotIn("stretch", next(r for r in records if r["op"] == "spline_ik")["params"])
        self.assertGreater(len(records), 1)

    def test_a_fitted_chain_that_ends_at_no_joint_sizes_its_last_bone_too(self):
        """A chain whose last bone ends at no joint (``tip``: the other app's bone has a tail)
        is sized bone for bone, its end a point on the curve as each joint is; read back it
        is the record it was."""
        self.spline_chain(stretch=self.FITTED, tip=[0.02, 0, 0])  # the graph counts in meters
        kinds = Counter(node.type for node in self.scene.nodes.values())
        self.assertEqual((kinds["motionPath"], kinds["distanceBetween"]), (6, 5))
        self.near(self.at("bone4"), (8, 0, 0), 2)
        self.near(self.at("bone4", way__sx=2), (16, 0, 0), 2)
        read = self.fitted_again()
        self.assertEqual(read["params"]["stretch"], self.FITTED)
        self.near(read["params"]["tip"], (2, 0, 0))

    def test_a_bone_runs_down_one_axis_of_its_joint_or_none(self):
        """``MaRigReading.bone_axis``: the axis and the length, whichever way it runs down
        it; none for a bone off every axis, or of no length. ``RigGraph.fit_shares``: where
        each joint of such bones stands along the curve they fit."""
        self.assertEqual(MaRigReading.bone_axis((2, 0, 0)), (0, 2.0))
        self.assertEqual(MaRigReading.bone_axis((0, -3, 1e-6)), (1, 3.0))
        self.assertIsNone(MaRigReading.bone_axis((2, 1, 0)))
        self.assertIsNone(MaRigReading.bone_axis((0, 0, 0)))
        self.near(ptk.RigGraph.fit_shares([1, 3, 2, 2]), (0, 0.125, 0.5, 0.75, 1.0))
        self.near(ptk.RigGraph.fit_shares([]), (0.0,))

    def test_a_fitted_chain_in_a_file_of_another_unit_is_refused(self):
        """A bone's rest length is a plain number of the network, in Maya's own unit: a file
        that states its lengths in another is said, never fitted to a hundredth."""
        self.scene = MaText.new(linear="meter")
        self.way, self.shape = self.line("way")
        joints, above = [], None
        for at in range(4):
            above = self.node(f"bone{at}", above, kind="joint", t=(2 if at else 0, 0, 0))
            joints.append(self.path(above.name))
        said = self.build(self.record("transform/spline_ik", {"chain": joints}, [{"role": "curve", "id": "/way"}], stretch=self.FITTED))
        self.assertEqual(said["built"], [], said["report"])
        self.assertEqual(Counter(node.type for node in self.scene.nodes.values())["motionPath"], 0)

    def test_a_chain_under_a_joint_whose_size_its_first_joint_sets_aside_is_strode_so(self):
        """Measured in Maya 2025: under a joint twice the size, a chain whose first joint sets
        that size aside (its ``inverseScale`` wired, as Maya wires a joint under a joint)
        strides bones of their own lengths: four of 2 x 0.625 end 5 along the curve. The
        evaluator counted the parent's size into every bone and ended them at 10.
        Fixed: 2026-12-20"""
        top = self.node("top", kind="joint")
        self.scene.put(top, "s", 2, 2, 2, kind="double3")
        joints, above = [], top
        for at in range(5):
            over, above = above, self.node(f"bone{at}", above, kind="joint", t=(2 if at else 0, 0, 0))
            self.scene.wire(over, "s", above, "is")
            if at < 4:
                self.scene.put(above, "s", 0.625, 1, 1, kind="double3")
            joints.append(self.path(above.name))
        self.built(self.record("transform/spline_ik", {"chain": joints}, [{"role": "curve", "id": "/way"}]))
        self.near(self.at("bone4"), (5, 0, 0), 2)
        self.near(self.at("bone2"), (2.5, 0, 0), 2)
        # The solver turns a joint and never moves it: as posed, each is as far as it was.
        back = self.again()
        values = MaEval(back)
        values.go(1.0)
        self.near(values.three(back.find("bone1")[0], "translate"), (2, 0, 0))
        self.near(values.three(back.find("bone3")[0], "translate"), (2, 0, 0))

    def test_a_fitted_chain_whose_first_joint_sets_its_parent_s_size_aside_is_measured_without_it(self):
        """Measured in Maya 2025: a fitted chain under a joint twice the size, its first joint
        setting that size aside, came out half its curve's length: the distances were taken
        in the parent's frame, size and all, and the joint's own size leaves that size out.
        The frame is the parent's with that size put back (a ``composeMatrix`` of what is
        wired to the joint's ``inverseScale``). Fixed: 2026-12-20"""
        top = self.node("top", kind="joint")
        self.scene.put(top, "s", 2, 2, 2, kind="double3")
        self.spline_chain(under=top, sized=1.25, stretch=self.FITTED)
        kinds = Counter(node.type for node in self.scene.nodes.values())
        self.assertEqual((kinds["multMatrix"], kinds["composeMatrix"]), (1, 1))
        self.near(self.at("bone4"), (10, 0, 0), 2)
        self.near(self.at("bone4", way__sx=2), (20, 0, 0), 2)
        self.assertEqual(self.fitted_again()["params"]["stretch"], self.FITTED)
        # One that takes its parent's size with its own needs no such step.
        self.setUp()
        self.spline_chain(under=self.node("lift", t=(0, 0, 0)), sized=1.25, stretch=self.FITTED)
        self.assertEqual(Counter(node.type for node in self.scene.nodes.values())["composeMatrix"], 0)

    def test_a_fitted_chain_whose_first_joint_sets_a_stated_size_aside_has_that_size_put_back(self):
        """A joint keeps the number its ``inverseScale`` held when what gave it is gone (one
        moved out from under a sized joint), and sets it aside all the same: the frame takes
        that number as it is stated, and the fold reads it back. Added: 2026-12-20

        Bug, fixed 2026-12-29: that number was a ``composeMatrix`` nothing drives, which a
        reading takes for its number (``MaStill``), and the chain was fitted no more."""
        lift = self.node("lift")
        self.scene.put(lift, "s", 2, 2, 2, kind="double3")
        self.spline_chain(under=lift, sized=1.25, aside=(2, 2, 2), stretch=self.FITTED)
        (back,) = [node for node in self.scene.nodes.values() if node.type == "multMatrix"]
        self.near(MaEval(self.scene).matrix(back, "matrixIn[2]"), MaMatrix.scaling((2, 2, 2)))
        self.near(self.at("bone4"), (10, 0, 0), 2)
        self.near(self.at("bone4", way__sx=2), (20, 0, 0), 2)
        self.assertEqual(self.fitted_again()["params"]["stretch"], self.FITTED)
        # A step that is more than that size is no part of the fold.
        self.scene.put(back, "matrixIn[2]", 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 1, 0, 0, 1, kind="matrix")
        records = MaRigReading(MaTextScene(self.again())).graph()["records"]
        self.assertFalse([record["id"] for record in records if (record.get("params") or {}).get("stretch")])

    def test_a_fitted_network_something_else_reads_is_no_fitted_chain(self):
        """Bug: the fold asked only who else read each point on the curve, so a network
        whose size, or whose distance, a node outside it read too was still ``stretch``,
        and what that node read was told in no record. Fixed: 2026-12-20"""
        for kind, out in (("multiplyDivide", "ox"), ("distanceBetween", "d")):
            with self.subTest(kind):
                self.setUp()
                self.spline_chain(sized=1.25, stretch=self.FITTED)
                read = next(node for node in self.scene.nodes.values() if node.type == kind)
                self.scene.wire(read, out, self.node("watcher"), "tx")
                graph = MaRigReading(MaTextScene(self.again())).graph()
                self.assertNotIn("stretch", next(r for r in graph["records"] if r["op"] == "spline_ik")["params"])
                self.assertIn("watcher", json.dumps(graph["records"]))

    def test_a_fitted_chain_whose_flag_is_a_number_is_built_the_same(self):
        """Bug: a joint that sets no size aside was told by ``is False``, and a file may
        state the flag as ``0``: the chain was then left taking the size above twice, and
        refused as standing far from where it stood. Fixed: 2026-12-20"""
        self.spline_chain(sized=1.25, stretch=self.FITTED, flag=0)
        self.near(self.at("bone4"), (10, 0, 0), 2)
        self.assertEqual(self.fitted_again()["params"]["stretch"], self.FITTED)

    def test_a_fitted_chain_that_is_refused_leaves_its_joints_as_they_stood(self):
        """Bug: what the build states of each joint (its own place, the angle it prefers) was
        written before the fit could refuse the chain, and stayed when it did.
        Fixed: 2026-12-20"""

        class Own(ptk.PureMaChannels):
            def own_place(self, node):
                at = int(node.name[-1]) if node.name.startswith("bent") else None
                return None if at is None else ((2.0 if at else 0.0, 1.0 if at else 0.0, 0.0), (0.0, 0.0, 10.0), (1.0, 1.0, 1.0))

        self.channels = Own(self.SOURCE)
        joints, above = [], None
        for at in range(4):
            above = self.node(f"bent{at}", above, kind="joint", t=(2 if at else 0, 1 if at else 0, 0))
            joints.append(self.path(above.name))
        before = {name: list(self.scene.find(name)[0].text) for name in ("bent0", "bent1", "bent3")}
        target = {"chain": joints, "channels": ["translate", "rotate", "scale"]}
        said = self.build(self.record("transform/spline_ik", target, [{"role": "curve", "id": "/way"}], stretch=self.FITTED))
        self.assertEqual(said["built"], [], said["report"])
        self.assertEqual({name: list(self.scene.find(name)[0].text) for name in before}, before)

    def test_a_fitted_chain_whose_bones_run_down_no_one_axis_is_refused(self):
        """A bone's size down its length is one of its joint's three: a chain whose next
        joint stands off every axis has no such size, and is said, never fitted wrong."""
        joints, above = [], None
        for at in range(4):
            above = self.node(f"bent{at}", above, kind="joint", t=(2 if at else 0, 1 if at else 0, 0))
            joints.append(self.path(above.name))
        record = self.record("transform/spline_ik", {"chain": joints}, [{"role": "curve", "id": "/way"}], stretch=self.FITTED)
        said = self.build(record)
        self.assertEqual(said["built"], [], said["report"])
        self.assertEqual(Counter(node.type for node in self.scene.nodes.values())["motionPath"], 0)

    def test_a_chain_s_first_joint_is_stood_on_its_curve_by_the_solver(self):
        """Maya's spline solver stands a chain's first joint on its curve (Root on curve):
        the keys that joint's place came with say nothing more, as its turn's do. They came
        back from the other app as three key curves the sent scene never had. Fixed: 2026-12-19"""
        first, handle = self.spline_chain()
        self.assertTrue(self.builder.values.get(handle, "rootOnCurve"))
        self.assertEqual(sorted(first.sources), [])
        self.near(self.at("bone0", way__ty=4), (0, 4, 0), 2)
        self.builder.remove("rec")  # taken back, its keys are its own again
        self.assertEqual(sorted(first.sources), ["translateX", "translateY", "translateZ"])

    def test_a_chain_held_off_its_curve_keeps_its_first_joint_s_place(self):
        """``root_on_curve`` off (Blender's Chain Offset): the first joint stands where its
        own channels put it, and the chain runs from there as the curve does."""
        first, handle = self.spline_chain(root_on_curve=False)
        self.assertFalse(self.builder.values.get(handle, "rootOnCurve"))
        self.assertEqual(sorted(first.sources), ["translateX", "translateY", "translateZ"])
        self.near(self.at("bone0", way__ty=4), (0, 0, 0), 2)

    def test_a_handle_says_whether_its_chain_starts_on_the_curve(self):
        for held in (True, False):
            with self.subTest(root_on_curve=held):
                self.setUp()
                _first, handle = self.spline_chain(root_on_curve=held)
                (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "spline_ik"]
                self.assertEqual(read["params"].get("root_on_curve", True), held)
                self.assertEqual("root_on_curve" in read["params"], not held)  # said only where it is not the usual

    def test_a_chain_takes_its_whole_curve_to_where_it_stands(self):
        """``carried`` (Blender's Chain Offset): the chain lies as its curve's own points do, from
        where its first joint stands by its own place and keys, wherever the curve stands or
        turns. It was told as Root on curve off, which strides toward the curve instead, and so
        was keyed. The network that carries it is the solver's own. Fixed: 2026-12-24
        Maya's solver keeps the first curve that any node but a curve shape gives it: the chain
        stood while its curve bent, up to 72 cm off in Maya alone. Fixed: 2026-12-24"""
        self.scene.put(self.scene.find("way")[0], "t", 3, 4, 0, kind="double3")
        before = Counter(node.type for node in self.scene.nodes.values())
        words = [{"type": "SPLINE_IK", "settings": {"y_scale_mode": "NONE"}}]
        first, handle = self.spline_chain(under=self.node("hips", t=(0, 1, 0)), carried=True, constraints=words)
        self.assertFalse(self.builder.values.get(handle, "rootOnCurve"))
        laid = self.scene.nodes[handle.sources["inCurve"][0]]
        self.assertEqual((laid.type, handle.sources["inCurve"][1], self.builder.values.get(laid, "intermediateObject")), ("nurbsCurve", "local", True))
        self.assertEqual(sorted(first.sources), ["translateX", "translateY", "translateZ"])
        self.near(self.at("bone0"), (0, 1, 0))
        self.near(self.at("bone4"), (8, 1, 0))
        self.near(self.at("bone4", hips__tx=5, way__ty=30), (13, 1, 0))
        self.near(self.at("bone4", way__rz=90), (8, 1, 0))
        self.near(self.at("bone4", hips__rz=90), (8, 1, 0))
        MaParts(self.scene).key(self.scene.nodes[first.sources["translateX"][0]], KeyCurve([CurveKey(1, 0.0), CurveKey(10, 6.0)]))
        self.near(self.at("bone4", frame=10), (14, 1, 0))
        records = MaRigReading(MaTextScene(self.again())).graph()["records"]
        (read,) = [r for r in records if r["op"] == "spline_ik"]
        self.assertEqual((read["params"].get("carried"), read["params"].get("constraints"), "root_on_curve" in read["params"]), (True, words, False))
        self.assertEqual([source["id"] for source in read["sources"]], [self.path("way")])
        self.assertEqual([r["op"] for r in records if r["shape"] == "channel"], [])
        self.builder.remove("rec")
        after = Counter(node.type for node in self.scene.nodes.values())
        self.assertEqual({kind: after[kind] for kind in ("transformGeometry", "composeMatrix", "motionPath", "pointMatrixMult")}, dict.fromkeys(("transformGeometry", "composeMatrix", "motionPath", "pointMatrixMult"), 0))
        self.assertEqual(after["nurbsCurve"], before["nurbsCurve"])

    def test_a_fitted_chain_keeps_no_shear_its_source_s_sizes_gave_it(self):
        """A joint turned under one longer than it is wide stands sheared in the file, where it takes
        that size; by the solver it sets it aside. The shear stayed, so a chain fitted to a bent
        curve stood up to 45 cm off and was keyed. Fixed: 2026-12-24"""

        class Own(ptk.PureMaChannels):
            def own_place(self, node):
                return ((2.0 if node.name != "bone0" else 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)) if node.name.startswith("bone") else None

        self.channels = Own(self.SOURCE)
        half, make = math.sqrt(0.5), self.node
        self.scene.say(self.shape, f'setAttr ".cc" -type "nurbsCurve" \n\t\t1 2 0 no 3\n\t\t3 0 6 12\n\t\t3\n\t\t0 0 0\n\t\t6 0 0\n\t\t{6 + 6 * half} {6 * half} 0\n\t\t')
        # What stands turned by 45 degrees at its own size, told under one half as long again.
        sizes, shear, turn, _move = MaMatrix.parts([half, 1.5 * half, 0, 0, -half / 1.5, half, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])

        def node(name, *args, **sets):
            made = make(name, *args, **sets)
            if name == "bone2":
                for plug, held in (("s", sizes), ("sh", shear), ("r", map(math.degrees, MaMatrix.euler(turn)))):
                    self.scene.put(made, plug, *held, kind="double3")
                self.key(made, "shxy", (1, shear[0]), (10, 0.0))
            return made

        self.node = node
        self.spline_chain(sized=1.5, stretch=self.FITTED, channels=["translate", "rotate", "scale"])
        self.near(self.at("bone4"), (6 + 6 * half, 6 * half, 0))
        bone = self.scene.find("bone2")[0]
        self.near(self.builder.values.three(bone, "shear"), (0, 0, 0))
        self.assertNotIn("shearXY", bone.sources)

    def test_a_spline_handle_that_says_more_than_its_chain_is_a_node(self):
        """A spline handle a person shows, hangs a node under or drives is a node of the
        scene: its record names it, and a build makes the plain node of its name the handle
        again. One that says nothing is made from the record alone. Added: 2026-12-21"""

        def handles(scene):
            (read,) = [r for r in MaRigReading(MaTextScene(scene)).graph()["records"] if r["op"] == "spline_ik"]
            return [s["id"] for s in read["sources"] if s["role"] == "handle"]

        _first, handle = self.spline_chain()
        self.assertEqual(handles(self.again()), [])
        path = self.path(handle.name)
        for says in ("shown", "holds"):
            with self.subTest(says=says):
                back = self.again()
                (held,) = [node for node in back.nodes.values() if node.type == "ikHandle"]
                if says == "shown":
                    back.put(held, "v", True)
                else:
                    back.make("transform", "under", held)
                self.assertEqual(handles(back), [path])
        self.setUp()
        self.node("spine_IK")
        joints, above = [], None
        for at in range(5):
            above = self.node(f"bone{at}", above, kind="joint", t=(2 if at else 0, 0, 0))
            joints.append(self.path(above.name))
        record = self.record("transform/spline_ik", {"chain": joints}, [{"role": "curve", "id": "/way"}, {"role": "handle", "id": "/spine_IK"}])
        self.built({**record, "name": "spine_IK"})
        self.assertEqual([node.name for node in self.scene.nodes.values() if node.type == "ikHandle"], ["spine_IK"])

    def test_a_spline_handle_of_maya_s_own_name_says_none(self):
        """A spline handle is no node of the other app's scene: its name is its constraint's
        there, so Maya's own name for one says nothing, and the other app gives its own. A
        Spline IK made in Blender came back called ``ikHandle1``. Fixed: 2026-12-19"""
        for said, read_as in (("", None), ("spine_IK", "spine_IK")):
            with self.subTest(name=said):
                self.setUp()
                joints, above = [], None
                for at in range(5):
                    above = self.node(f"bone{at}", above, kind="joint", t=(2 if at else 0, 0, 0))
                    joints.append(self.path(above.name))
                self.built({**self.record("transform/spline_ik", {"chain": joints}, [{"role": "curve", "id": "/way"}]), **({"name": said} if said else {})})
                (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "spline_ik"]
                self.assertEqual(read.get("name"), read_as)

    def test_a_chain_its_solver_places_whole_gives_up_every_key_it_names(self):
        """A record names the channels its solver gives (Blender's Spline IK places every
        bone of its chain, sized too): the keys those came with say nothing more, and are
        the joints' own again once the record is taken back. Keys of a millionth of a unit,
        what the other solver left of a still chain, came back on every bone."""
        joints, above = [], None
        for at in range(5):
            above = self.node(f"bone{at}", above, kind="joint", t=(2 if at else 0, 0, 0))
            joints.append(self.path(above.name))
        third = self.scene.find("bone3")[0]
        for channel in ("ty", "tz"):
            self.key(third, channel, (1, 0.0), (10, 1e-6))
        target = {"chain": joints, "channels": ["translate", "rotate", "scale"]}
        self.built(self.record("transform/spline_ik", target, [{"role": "curve", "id": "/way"}]))
        self.assertEqual(sorted(third.sources), [])
        self.builder.remove("rec")
        self.assertEqual(sorted(third.sources), ["translateY", "translateZ"])

    def test_a_joint_a_solver_places_is_stated_by_its_own_channels(self):
        """What a solver gives a joint is the solver's to give again: the file states the
        joint's place where its own channels alone put it (``MaChannels.own_place``), so the rest
        it is read back with is the one it had, and its own turn as the angle it prefers,
        which Maya's spline solver never reads and the other app's starts from. A chain's
        first joint was stated where its curve stood it as the file was written, and the
        armature came back resting there. Fixed: 2026-12-19"""

        class Own(ptk.PureMaChannels):
            def own_place(self, node):
                return ((0.5, 0.25, 0.0), (0.0, 0.0, 10.0), (1.0, 1.0, 1.0)) if node.name == "bone0" else None

        self.channels = Own(self.SOURCE)
        first, _handle = self.spline_chain()
        values = MaEval(self.scene)
        self.near([values.stored(first, f"translate{axis}") for axis in "XYZ"], (0.5, 0.25, 0))
        self.near(values.three(first, "translate"), (0, 0, 0))  # it stands on its curve at the frame it is saved at too
        self.near([math.degrees(v) for v in values.three(first, "preferredAngle")], (0, 0, 10))
        self.near(self.at("bone0", way__ty=4), (0, 4, 0), 2)  # where the solver stands it, all the same
        second = self.scene.find("bone1")[0]
        self.near(values.three(second, "preferredAngle"), (0, 0, 0))  # one the file states so already

    def test_every_joint_of_a_solved_chain_is_stated_by_its_own_channels(self):
        """Blender's Spline IK places and sizes every bone of its chain, so what the scene
        shows of one as the file is written is the solver's: each joint's translate and
        scale are its own channels' (``MaChannels.own_place``), the first's and the rest's
        alike. A hose's joints came back sized 0.99984 and a few millionths off their
        places, the solver's fit of that frame. Fixed: 2026-12-19"""

        class Own(ptk.PureMaChannels):
            def own_place(self, node):
                at = int(node.name[-1]) if node.name.startswith("bone") else None
                return None if at is None else ((2.0 if at else 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

        self.channels = Own(self.SOURCE)
        joints, above = [], None
        for at in range(5):  # as a solver left them as the file was written: off their places, and sized
            above = self.node(f"bone{at}", above, kind="joint", t=(2.00004 if at else 0, 3e-5, 0))
            self.scene.put(above, "s", 0.9998, 1.0001, 1.0001, kind="double3")
            joints.append(self.path(above.name))
        self.built(self.record("transform/spline_ik", {"chain": joints, "channels": ["translate", "rotate", "scale"]}, [{"role": "curve", "id": self.path("way")}]))
        values = MaEval(self.scene)
        for name in ("bone1", "bone3"):
            node = self.scene.find(name)[0]
            self.near([values.number(node, f"translate{axis}", 1.0) for axis in "XYZ"], (2, 0, 0), 9)
            self.near([values.number(node, f"scale{axis}", 1.0) for axis in "XYZ"], (1, 1, 1), 9)

    def test_a_handle_made_hangs_under_the_node_that_holds_all_its_record_ties(self):
        """A handle no node of the source stood for is its mechanism's own part: it hangs
        under the lowest node that holds the chain and the curve its record ties, standing
        where the chain ends; where the world alone holds them, in the world, as Maya makes
        one. Hung under the node that stood for its whole skeleton, a hose's handle came
        back one group above where its rig kept it. Fixed: 2026-12-19"""
        rig = self.node("rig", t=(1, 2, 3), r=(0, 0, 90))
        self.line("lead", self.node("guides", rig))
        _first, handle = self.spline_chain(under=self.node("skeleton", rig), curve="lead")
        self.assertEqual(handle.parents, [rig.id])
        self.near(self.at(handle.name), self.at("bone4"), 3)
        self.setUp()
        _first, handle = self.spline_chain(under=self.node("skeleton", self.node("rig")))
        self.assertEqual(handle.parents, [])  # its curve is the world's

    def test_a_chain_is_as_long_as_its_bones_stretch_along_themselves(self):
        """A chain written in Blender's bone axes runs down each joint's Y: a joint scaled
        along Y is a longer bone, and the chain takes the curve's bend where its bones end.
        Counted along X, the bend came 1 cm early and turned the chain off it. Fixed: 2026-12-18"""
        bent = self.scene.make("nurbsCurve", "bentShape", self.node("bent"))  # 5 along X, then 5 up
        self.scene.say(bent, 'setAttr ".cc" -type "nurbsCurve" \n\t\t1 2 0 no 3\n\t\t3 0 5 10\n\t\t3\n\t\t0 0 0\n\t\t5 0 0\n\t\t5 5 0\n\t\t')
        joints, above = [], None
        for at in range(5):
            turn = {0: -90, 2: 90}.get(at, 0)  # down X, then up Y from the bend
            over, above = above, self.node(f"bone{at}", above, kind="joint", t=(0, 2 if at else 0, 0), r=(0, 0, turn))
            if over is not None:  # the stretch lengthens the bone, never the next joint's frame
                self.scene.wire(over, "s", above, "is")
            if at < 4:
                self.scene.put(above, "s", 1.0, 1.25, 1.0, kind="double3")
            joints.append(self.path(above.name))
        aim = {"aim_axis": [0.0, 1.0, 0.0], "up_axis": [1.0, 0.0, 0.0]}
        self.built(self.record("transform/spline_ik", {"chain": joints}, [{"role": "curve", "id": "/bent"}], **aim))
        self.near(self.at("bone2"), (5, 0, 0), 2)
        self.near(self.at("bone4"), (5, 5, 0), 2)

    def test_a_chain_s_axes_are_its_joints_as_the_file_holds_them(self):
        self.channels = _Turned(self.SOURCE)
        joints, above = [], None
        for at in range(5):
            above = self.node(f"bone{at}", above, kind="joint", t=(2 if at else 0, 0, 0))
            joints.append(self.path(above.name))
        aim = {"aim_axis": [0, 1, 0], "up_axis": [1, 0, 0], "up_ref": {"kind": "axis", "vector": [0, 1, 0]}}
        self.built(self.record("transform/spline_ik", {"chain": joints}, [{"role": "curve", "id": "/way"}], **aim))
        handle = next(node for node in self.scene.nodes.values() if node.type == "ikHandle")
        said = (self.builder.values.number(handle, "dForwardAxis"), self.builder.values.number(handle, "dWorldUpAxis"))
        self.assertEqual(said, (MaIk.FRONTS.index((1, 0, 0)), MaIk.TOPS.index(((0, 1, 0), False))))

    def test_a_chain_rolls_as_a_control_says(self):
        joints, above = [], None
        for at in range(5):
            above = self.node(f"bone{at}", above, kind="joint", t=(2 if at else 0, 0, 0))
            joints.append(self.path(above.name))
        dial = self.node("dial")
        self.scene.say(dial, 'addAttr -ci true -k true -sn "roll" -ln "roll" -at "double"')
        twist = {"distribution": "linear", "roll": {"plug": "/dial.roll"}, "start": 0.0, "end": {"plug": "/dial.roll"}}
        self.built(self.record("transform/spline_ik", {"chain": joints}, [{"role": "curve", "id": "/way"}], twist=twist))
        handle = next(node for node in self.scene.nodes.values() if node.type == "ikHandle")
        for attr in ("roll", "twist"):  # a number turns an angle through Maya's conversion, as Maya wires it
            fed = self.scene.nodes[handle.sources[attr][0]]
            self.assertEqual((fed.type, self.scene.nodes[fed.sources["input"][0]].name), ("unitConversion", "dial"))

    def test_a_length_is_the_curve_s_as_it_is_measured(self):
        self.node("arm", t=(10, 10, 0))  # where a ten long curve puts it
        length = {"role": "a", "measure": "arc_length", "id": "/way"}
        self.built(
            self.record("channel/expr", "/arm.translate.x", [length], expr="a"),
            # in the curve's own space, its stretch is no length
            self.record("channel/expr", "/arm.translate.y", [dict(length, space="/way")], name="own", expr="a"),
        )
        self.near(self.at("arm"), (10, 10, 0))
        self.near(self.at("arm", way__sx=2), (20, 10, 0))

    def test_a_length_in_a_frame_is_held_as_that_frame_holds_one(self):
        """A writer that put the unit into a frame's size (a root at 0.01 in meters, at 1
        in the file's centimeters) holds a length measured in that frame as its own number,
        as it holds the translate of a node under it."""

        class Folded(ptk.PureMaChannels):
            def held(self, node, channel):
                attr, scale, offset = super().held(node, channel)
                return attr, (1.0 if channel.startswith("translate") else scale), offset

            def length(self, space=None):
                return 1.0 if space is not None else super().length()

        self.channels = Folded(self.SOURCE)
        self.node("arm", t=(10, 0, 0))  # where the ten long curve puts it
        length = {"role": "a", "measure": "arc_length", "id": "/way", "space": "/way"}
        self.built(self.record("channel/expr", "/arm.translate.x", [length], expr="a"))
        self.near(self.at("arm"), (10, 0, 0))

    def test_a_measure_two_records_read_is_measured_once(self):
        """Bug/Fixed 2026-12-19: a tube's stretch reads one curve's length in one frame for
        each of its 46 joints, and came back as 92 ``curveInfo`` and 92 ``transformGeometry``
        where the scene sent had one of each, the math under them 46 times over. A measure is
        the output of the nodes that make it, read as often as it is wired; taken back, it
        stays for the record still reading it."""
        frame = self.node("frame")
        for name in ("one", "two", "three"):
            self.scene.say(self.node(name), 'addAttr -ci true -k true -sn "grip" -ln "grip" -at "double"')
        length = {"role": "a", "measure": "arc_length", "id": "/way", "space": "/frame"}
        far = {"role": "b", "measure": "distance", "id": "/way", "to": "/frame"}
        stood = {"role": "c", "measure": "place", "id": "/way", "space": "/frame", "part": "tx"}
        records = [self.record("channel/expr", f"/{name}.grip", [length, far, stood], name=name, expr="a / 10.0 + b + c") for name in ("one", "two")]
        records.append(self.record("channel/expr", "/three.grip", [dict(length, space="/way")], name="three", expr="a / 10.0"))
        self.built(*records)
        count = lambda kinds: {kind: sum(node.type == kind for node in self.scene.nodes.values()) for kind in kinds}  # noqa: E731
        measures, math_nodes = ("curveInfo", "transformGeometry", "distanceBetween", "decomposeMatrix", "multMatrix"), ("multiplyDivide", "plusMinusAverage")
        # in another frame it is another measure: its own curveInfo
        measured, computed = count(measures), count(math_nodes)
        self.assertEqual(measured, {"curveInfo": 2, "transformGeometry": 1, "distanceBetween": 1, "decomposeMatrix": 1, "multMatrix": 1})
        self.assertIs(frame, self.scene.find("frame")[0])
        self.builder.remove("one")
        self.assertEqual((count(measures), count(math_nodes)), (measured, computed))  # the second reads every one of them
        self.builder.remove("two")
        self.assertEqual(count(measures), {**dict.fromkeys(measures, 0), "curveInfo": 1})
        self.assertEqual(count(("plusMinusAverage",)), {"plusMinusAverage": 0})

    def test_what_carries_no_curve_is_refused(self):
        self.node("car")
        self.node("bare")
        said = self.build(self.record("transform/path", {"id": "/car"}, [{"role": "curve", "id": "/bare"}], u=0.5))
        self.assertIn("carries no NURBS curve", said["report"][-1]["detail"]["error"])


class TestWords(_Case):
    """Every word of the grammar is built in Maya's terms (the node that computes it, else
    one expression), computes there what the word means (``RigExpr.value``), and is read
    back as an expression a second trip leaves as it is."""

    WORDS = (
        "abs(a)", "min(a, b)", "max(a, b)", "clamp(a, -4.0, c)", "floor(a)", "ceil(a)", "sqrt(c)", "sin(a)", "cos(a)", "tan(a)",
        "atan2(a, b)", "lerp(a, b, c)", "remap(a, 1.0, 5.0, b, 20.0)", "remap(a, b, c, 0.0, 1.0)", "remap(a, 0.0, 1.0, b, c)",
        "lerp(a, b, clamp(c, 0.0, 1.0))", "select(a > b, a, 2.0)", "a + b * c", "a - b * c", "a * b", "a / b", "a % b", "c ** b",
        "floor(a / b)", "select(sin(a) > 0.0, a % b, c ** 2.0)", "sin(a) % b + lerp(a, b, c) ** 2.0",
        "trunc(a)", "round(a)", "asin(a / 8.0)", "acos(a / 8.0)", "atan(a)", "exp(a)", "log(c)", "smoothstep(-8.0, 8.0, a)",
        "a > b and b < c", "a > b or c > b", "not a > b", "select(a > b and b < c, a, b)", "remap(a, b, c, 10.0, 20.0) + 4.0 / a",
    )  # fmt: skip
    #: What returns in other words that compute it alike: MEL, which says what no node does,
    #: has no word of a lerp, nor of a range.
    RETURNS = {
        "sin(a) % b + lerp(a, b, c) ** 2.0": "sin(a) % b + (a + (b - a) * c) ** 2.0",
        "remap(a, b, c, 10.0, 20.0) + 4.0 / a": "select(b == c, 10.0, clamp((a - b) / (c - b), 0.0, 1.0) * 10.0 + 10.0) + 4.0 / a",
    }
    AT = ({"a": -7.0, "b": 3.0, "c": 0.25}, {"a": 7.0, "b": -3.0, "c": 2.0}, {"a": 0.4, "b": 1.5, "c": 0.5}, {"a": 6.0, "b": 2.0, "c": 4.0}, {"a": -2.5, "b": 0.5, "c": 1.0}, {"a": 2.0, "b": 1.0, "c": 1.0})
    PLUGS = {"a": "dial", "b": "lift", "c": "span"}

    def setUp(self):
        super().setUp()
        self.ctl, self.arm = self.node("ctl"), self.node("arm")
        for name in (*self.PLUGS.values(), "held"):
            self.scene.say(self.ctl if name != "held" else self.arm, f'addAttr -ci true -k true -sn "{name}" -ln "{name}" -at "double"')

    def said(self, expr):
        """*expr* built on ``arm.held``: the file, and what it holds there at each of :attr:`AT`."""
        roles = [role for role in self.PLUGS if role in RigExpr.names(expr)]
        self.built(self.record("channel/expr", "/arm.held", [{"role": role, "plug": f"/ctl.{self.PLUGS[role]}"} for role in roles], expr=expr))
        back, held = self.again(), []
        for values in self.AT:
            for role, value in values.items():
                back.put(back.find("ctl")[0], self.PLUGS[role], value)
            held.append(MaEval(back).number(back.find("arm")[0], "held"))
        return back, held

    def read(self, back):
        """The one expression the file's ``arm.held`` reads back as, in the roles it was sent by."""
        records = [r for r in MaRigReading(MaTextScene(back)).graph()["records"] if r["target"] == "/arm.held"]
        self.assertEqual([(r["shape"], r["op"] in ("expr", "linear")) for r in records], [("channel", True)], records)
        by_plug, params = {f"/ctl.{plug}": role for role, plug in self.PLUGS.items()}, records[0]["params"]
        expr = params.get("expr") or RigExpr.reduce(f"{records[0]['sources'][0]['role']} * {params['scale']!r} + {params['offset']!r}")
        return RigExpr.inlined(expr, {source["role"]: by_plug[source["plug"]] for source in records[0]["sources"]})

    def test_the_words_are_the_grammar_s(self):
        import ast

        called = {node.func.id for word in self.WORDS for node in ast.walk(ast.parse(word)) if isinstance(node, ast.Call)}
        self.assertEqual(called | {"keyed"}, set(RigExpr.MEANS))  # that one reads a curve (``test_ma_driven_keys``)

    def test_each_is_built_computes_what_it_means_and_reads_back(self):
        for word in self.WORDS:
            with self.subTest(word):
                self.setUp()
                back, held = self.said(word)
                for values, got in zip(self.AT, held):
                    self.assertAlmostEqual(got, RigExpr.value(word, values), 6, f"{word} at {values}")
                returned = RigExpr.reduce(self.read(back))
                self.assertEqual(returned, self.RETURNS.get(word, RigExpr.reduce(word)))
                self.setUp()  # the second trip: what returned, sent again, returns as it is
                again, held = self.said(returned)
                for values, got in zip(self.AT, held):
                    self.assertAlmostEqual(got, RigExpr.value(word, values), 6, f"{returned} at {values}")
                self.assertEqual(RigExpr.reduce(self.read(again)), returned)

    def test_each_node_s_rule_is_built_as_that_node(self):
        """Bug: a sine, a round, a least... a rig's own node computed came home as an
        ``expression``, or as a condition. Fixed: 2026-12-23"""
        for kind, settings in MaFunctions.WRITTEN:
            with self.subTest(kind=kind, settings=settings):
                self.setUp()
                out = MaFunctions.outputs(kind)[0]
                said, reads = MaFunctions.given(kind, out, settings, (0, 1) if MaFunctions.places(kind, out) else ())
                for plug in list(self.PLUGS.values())[len(reads) :]:
                    reads = {**reads, plug: plug}
                names = dict(zip(reads, "abcdef"))
                self.scene.say(self.ctl, *(f'addAttr -ci true -k true -sn "{name}" -ln "{name}" -at "double"' for name in "def"))
                self.PLUGS = {**type(self).PLUGS, "d": "d", "e": "e", "f": "f"}
                expr = RigExpr.inlined(said, names)
                back, held = self.said(expr)
                made = [node for node in back.nodes.values() if node.type == kind]
                self.assertEqual(len(made), 1, sorted({node.type for node in back.nodes.values()}))
                self.assertEqual([MaEval(back).get(made[0], name) for name in MaFunctions.SETTINGS.get(kind, ())], list(settings))
                self.assertEqual(self.read(back), RigExpr.reduce(expr))

    def test_a_sum_and_a_most_of_many_are_one_node(self):
        for expr, kind in (("a + b + c + 2.0", "plusMinusAverage"), ("max(a, max(b, c))", "max")):
            with self.subTest(expr):
                self.setUp()
                back, held = self.said(expr)
                self.assertEqual([node.type for node in back.nodes.values()].count(kind), 1)
                for values, got in zip(self.AT, held):
                    self.assertAlmostEqual(got, RigExpr.value(expr, values), 6)

    def test_a_range_states_the_straight_ramp_it_is(self):
        """Maya gives a ``remapValue`` a file states no ramp for its low end alone (measured
        in 2025: 10 at every input), so the ramp it is made with is written."""
        back, _held = self.said("remap(a, 1.0, 5.0, 10.0, 20.0)")
        node = next(n for n in back.nodes.values() if n.type == "remapValue")
        values = MaEval(back)
        self.assertEqual(values.indices(node, "value"), [0, 1])
        self.assertEqual(
            [[values.number(node, f"value[{i}].value_{part}") for part in ("Position", "FloatValue", "Interp")] for i in (0, 1)],
            [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
        )

    def test_a_range_no_ramp_is_stated_for_holds_its_low_end(self):
        node = self.scene.make("remapValue", "bare")
        for plug, value in (("i", 3.0), ("imn", 1.0), ("imx", 5.0), ("omn", 10.0), ("omx", 20.0)):
            self.scene.put(node, plug, value)
        back = self.again()
        self.assertEqual(MaEval(back).number(back.find("bare")[0], "outValue"), 10.0)

    def ranged(self, kind, plugs, out, more=()):
        made = self.scene.make(kind, "range")
        self.scene.wire(self.ctl, "dial", made, plugs[0])
        for plug, value in zip(plugs[1:], (1.0, 5.0, 10.0, 20.0)):
            self.scene.put(made, plug, value)
        for line in more:
            self.scene.say(made, line)
        self.scene.wire(made, out, self.arm, "held")
        records = MaRigReading(MaTextScene(self.again())).graph()["records"]
        return [(r["shape"], r["op"], RigExpr.reduce(r["params"]["expr"]) if "expr" in r["params"] else None) for r in records]

    def test_maya_s_two_range_nodes_read_as_a_range(self):
        """A ``setRange`` and a ``remapValue`` on the ramp it is made with compute one thing, the
        first told as held within its range beforehand, so that it returns as itself."""
        straight = ['setAttr -s 2 ".vl[0:1]"  0 0 1 1 1 1']
        self.assertEqual(self.ranged("remapValue", ("i", "imn", "imx", "omn", "omx"), "ov", straight), [("channel", "expr", "remap(a, 1.0, 5.0, 10.0, 20.0)")])
        self.setUp()
        self.assertEqual(self.ranged("setRange", ("vx", "onx", "omx", "nx", "mx"), "ox"), [("channel", "expr", "remap(clamp(a, 1.0, 5.0), 1.0, 5.0, 10.0, 20.0)")])

    def test_a_ramp_bent_is_a_curve(self):
        """Bug, fixed 2026-12-24: one with a third stop came baked. A stop eased by a cosine, or a
        ramp of none, is a curve the grammar has no word for still."""
        for bent, said in (('setAttr -s 3 ".vl[0:2]"  0 0 1 0.5 0.9 1 1 1 1', "channel"), ('setAttr -s 2 ".vl[0:1]"  0 0 2 1 1 1', "opaque"), ("", "opaque")):
            with self.subTest(bent):
                self.setUp()
                read = self.ranged("remapValue", ("i", "imn", "imx", "omn", "omx"), "ov", [bent] if bent else [])
                self.assertEqual([shape for shape, _op, _expr in read], [said])
                self.assertEqual("keyed(" in str(read), said == "channel", read)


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
        """The graph's angles are radians and its places meters: a turn drives a place by
        them, and a place a turn."""
        self.channel("linear", "/arm.translate.x", "/ctl.rotate.y", scale=2.0, offset=0.0)
        self.near(self.at("arm", ctl__ry=90), (100 * math.pi, 0, 0))
        self.setUp()
        self.channel("linear", "/arm.rotate.z", "/ctl.translate.y", scale=0.5, offset=0.0)
        self.near(self.world("arm", ctl__ty=100 * math.pi)[:3], (0, 1, 0))

    def test_keys_between_two_values(self):
        self.channel("curve", "/arm.translate.x", "/ctl.translate.y", points=[[0, 0], [0.1, 0.05]], interp="linear")
        for given, want in ((0, 0), (4, 2), (10, 5), (12, 5)):
            with self.subTest(given):
                self.near(self.at("arm", ctl__ty=given), (want, 0, 0))

    def test_a_curve_goes_on_past_its_keys_as_it_says(self):
        """``post: linear`` goes on along the last key's tangent; an end that says nothing
        holds its key."""
        slope = math.degrees(math.atan(0.5 / 24))  # half a meter a meter, its x counted as seconds
        points = [[0, 0, slope, slope], [0.1, 0.05, slope, slope]]
        self.channel("curve", "/arm.translate.x", "/ctl.translate.y", points=points, interp="bezier", post="linear")
        for given, want in ((-4, 0), (4, 2), (12, 6)):
            with self.subTest(given):
                self.near(self.at("arm", ctl__ty=given), (want, 0, 0))

    def test_a_straight_curve_goes_on_along_its_ends(self):
        """With no tangent stated, a straight curve's end goes on along its last span."""
        self.channel("curve", "/arm.translate.x", "/ctl.translate.y", points=[[0, 0], [0.1, 0.05]], interp="linear", pre="linear", post="linear")
        for given, want in ((-4, -2), (4, 2), (12, 6)):
            with self.subTest(given):
                self.near(self.at("arm", ctl__ty=given), (want, 0, 0))
        back = self.again()
        held = MaEval(back).curve(next(node for node in back.nodes.values() if node.type.startswith("animCurveU")))
        self.assertEqual(held.kinds_out[0], held.LINEAR)  # straight within, as it was

    def test_an_own_attribute_is_made_where_there_is_none(self):
        self.channel("linear", "/arm.grip", "/ctl.translate.y", scale=1.0, offset=0.0)
        back = self.again()
        self.assertTrue(back.long(back.find("arm")[0], "grip"))

    def expr(self, target, expr, stands=(0, 0, 0), **plugs):
        """Build *expr* on *target*, the node standing where it gives (*stands*, cm)."""
        self.scene.put(self.arm, "t", *stands, kind="double3")
        self.built(self.record("channel/expr", target, [{"role": r, "plug": p} for r, p in plugs.items()], expr=expr))
        return {node.type for node in self.again().nodes.values()}

    def test_math_is_made_of_the_nodes_it_reads_as(self):
        """A choice is a condition, a share a multiplyDivide, one less a value a reverse."""
        made = self.expr("/arm.translate.x", "select(a > 0.0, a * 2.0, 1.0 - a)", (100, 0, 0), a="/ctl.translate.y")
        self.assertLessEqual({"condition", "multiplyDivide", "reverse"}, made)
        self.near(self.at("arm", ctl__ty=300), (600, 0, 0))  # 3 m: 6 m
        self.near(self.at("arm", ctl__ty=-200), (300, 0, 0))  # -2 m: 3 m

    def test_a_slider_at_its_end_switches_all_off(self):
        """A node holds its numbers in single precision, where a slide of 0.24 times one over 0.24
        is a step short of 1: at the end of its slider a switch let its IK go by all but 6e-08,
        and Maya, still solving, turned back every joint a hand did. Divided by the number a
        person typed it is 1, whatever the number. Bug, fixed 2026-12-30."""
        self.expr("/arm.grip", "1.0 - a / 0.24", a="/ctl.translate.y")
        (made,) = [node for node in self.again().nodes.values() if node.type == "multiplyDivide"]
        self.assertEqual((made.values.get("operation"), made.values.get("input2X")), (2, 24.0))  # centimeters
        for expr, said in (("a * 2.5", (1, 2.5)), ("a * 0.01", (1, 0.01)), ("a / -0.3", (2, -0.3)), ("a / 180.0", (2, 180.0)), ("a / 57.29577951308232", (1, 1.0 / 57.29577951308232)), ("a * 0.7654321", (1, 0.7654321))):
            with self.subTest(expr=expr):
                kind, settings, _out, reads = MaFunctions.written(ast.parse(RigExpr.reduce(expr), mode="eval").body)
                self.assertEqual((kind, settings[0], ast.literal_eval(reads["input2X"])), ("multiplyDivide", *said))
        for tenths in (*range(1, 100), *range(101, 200)):  # each as Maya's own nodes hold it
            most = tenths / 100.0
            _kind, _way, _out, reads = MaFunctions.written(ast.parse(RigExpr.reduce(f"a / {most!r}"), mode="eval").body)
            by, way = np.float32(ast.literal_eval(reads["input2X"])), _way[0]
            self.assertEqual(np.float32(most) / by if way == 2 else np.float32(most) * by, np.float32(1.0), most)

    def test_a_distance_is_one_node(self):
        """Bug/Fixed 2026-12-25: no node was written for a distance, so a stretch (how far a
        limb reaches over its length, never less than whole, by a dial) came home one
        expression where a rigger's four nodes had been."""
        self.node("tip")
        ends = {**{f"a{x}": f"/ctl.translate.{x}" for x in "xyz"}, **{f"b{x}": f"/tip.translate.{x}" for x in "xyz"}, "dial": "/ctl.dial"}
        reach = "sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)"
        over = f"{reach} * 0.5"
        made = self.expr("/arm.grip", f"lerp(1.0, select({over} > 1.0, {over}, 1.0), dial)", **ends)
        self.assertLessEqual({"distanceBetween", "multiplyDivide", "condition", "blendTwoAttr"}, made)
        self.assertTrue({"expression", "plusMinusAverage"}.isdisjoint(made), made)
        self.assertEqual([node.type for node in self.again().nodes.values()].count("distanceBetween"), 1)

    def test_a_distance_to_a_still_point_is_one_node(self):
        """A coordinate of the point that is below zero is one added, and one of nothing is
        no part of the words at all."""
        made = self.expr("/arm.grip", "sqrt((a - 0.03) ** 2 + (b + 0.04) ** 2 + c ** 2)", a="/ctl.translate.x", b="/ctl.translate.y", c="/ctl.translate.z")
        self.assertIn("distanceBetween", made)
        self.assertNotIn("expression", made)
        values = MaEval(self.again())
        (arm,) = values.scene.find("arm")
        self.assertAlmostEqual(values.number(arm, "grip"), 0.05, 6)

    def test_a_reverse_and_a_share_are_one_node_each(self):
        self.assertIn("reverse", self.expr("/arm.grip", "1.0 - a", a="/ctl.dial"))  # one less: of a number
        self.setUp()
        made = self.expr("/arm.translate.x", "a * -2.5", a="/ctl.translate.y")
        self.assertIn("multiplyDivide", made)
        self.assertNotIn("plusMinusAverage", made)
        # a number below zero is a number, never a node of its own
        self.assertEqual([node.type for node in self.again().nodes.values()].count("multiplyDivide"), 1)
        self.near(self.at("arm", ctl__ty=2), (-5, 0, 0))

    def test_math_two_records_compute_alike_is_one_network(self):
        """Bug/Fixed 2026-12-19: what a node computes once, Maya reads as often as it is
        wired: a tube's stretch, one blend of its control's dial, drove six joints and came
        back as six. Taken back, the one network stays for the record still using it."""
        for name in ("one", "two"):
            self.scene.say(self.node(name), 'addAttr -ci true -k true -sn "grip" -ln "grip" -at "double"')
        sources = [{"role": "a", "plug": "/ctl.translate.y"}, {"role": "b", "plug": "/ctl.dial"}]
        records = [self.record("channel/expr", f"/{name}.grip", sources, name=name, expr="lerp(a, 2.0, b)") for name in ("one", "two")]
        self.built(*records)
        kinds = [node.type for node in self.scene.nodes.values()]
        self.assertEqual(kinds.count("blendTwoAttr"), 1, kinds)
        self.builder.remove("one")
        blends = [node for node in self.scene.nodes.values() if node.type == "blendTwoAttr"]
        self.assertEqual(len(blends), 1)
        fed = sorted(self.scene.nodes[uid].name for ends in blends[0].outs.values() for uid, _plug in ends)
        self.assertEqual(fed, ["two"])

    def test_a_network_another_record_reads_outlives_one_given_up(self):
        """Bug, fixed 2026-12-24: a record whose words no node has took back, with the nodes it
        had begun, those of the network it shared, and the other's channel was fed by nothing."""
        for name in ("one", "two"):
            self.scene.say(self.node(name), 'addAttr -ci true -k true -sn "grip" -ln "grip" -at "double"')
        sources = [{"role": "a", "plug": "/ctl.translate.y"}, {"role": "b", "plug": "/ctl.dial"}]
        self.built(*(self.record("channel/expr", f"/{name}.grip", sources, name=name, expr=expr) for name, expr in (("one", "lerp(a, 2.0, b)"), ("two", "exp(lerp(a, 2.0, b))"))))
        values = MaEval(self.again())
        for name in ("one", "two"):
            (held,) = values.scene.find(name)
            self.assertIsNotNone(values.source(held, "grip"), name)

    def test_what_no_node_computes_is_one_expression(self):
        made = self.expr("/arm.translate.x", "exp(a * 100.0) * 2.0 - 2.0", a="/ctl.translate.y")
        self.assertIn("expression", made)
        self.assertNotIn("multiplyDivide", made)
        self.near(self.at("arm", ctl__ty=0.5), (200 * (math.exp(0.5) - 1), 0, 0))

    def test_an_expression_reads_its_roles_in_the_record_s_order(self):
        """Its inputs are the record's sources in order, and a whole number is MEL's."""
        sources = [{"role": "a", "plug": "/ctl.spin"}, {"role": "b", "plug": "/ctl.lift"}]  # numbers: no units
        self.built(self.record("channel/expr", "/arm.grip", sources, expr="exp(a * 0.05) * 3.0 + b"))
        back = self.again()
        made = next(node for node in back.nodes.values() if node.type == "expression")
        self.assertEqual(made.values["internalExpression"], ".O[0] = exp(.I[0] * 0.05) * 3 + .I[1];")
        self.assertEqual([made.sources[f"input[{at}]"][1] for at in (0, 1)], ["spin", "lift"])

    def test_a_channel_held_otherwise_is_read_through_its_holding(self):
        """What a writer says of a channel (here: another axis, the other way, and moved)
        is how the math reads and drives it."""

        class Held(ptk.PureMaChannels):
            def held(self, node, channel):
                if channel == "translate.z":
                    return "translateY", -100.0, 5.0
                return super().held(node, channel)

        self.scene.put(self.arm, "t", 0, -5, 0, kind="double3")  # where it stands at ctl ty 0
        names = [node.name for node in self.scene.nodes.values()]
        graph = {"version": 1, "source": dict(self.SOURCE), "nodes": [{"id": self.path(n)} for n in names]}
        graph["records"] = [self.record("channel/linear", "/arm.translate.z", [{"role": "a", "plug": "/ctl.translate.z"}], scale=2.0, offset=0.0)]
        said = MaRigBuilder(self.scene, channels=Held(self.SOURCE)).build(graph, list(self.scene.nodes.values()))
        self.assertEqual(said["built"], ["rec"], said["report"])
        # ctl ty = 5 - 100 z: z = 0.02 m at ty 3; arm z = 0.04 m: ty = 5 - 4 = 1.
        self.near(self.at("arm", ctl__ty=3), (0, 1, 0))


class TestMatrix(_Case):
    """``transform/matrix`` on a node's offset parent matrix: the network Maya places one
    with (``K * a * inverse(b)``), stated whole: nothing of it is measured from where the node stands."""

    def setUp(self):
        super().setUp()
        self.top = self.node("top", t=(0, 5, 0))
        self.lead = self.node("lead", t=(3, 0, 0), r=(0, 0, 90))
        self.box = self.node("box", self.top, t=(1, 2, 0))
        self.before = "\n".join(self.scene.stated())

    def still(self, own, stood, lead="lead"):
        """The constant that holds a node of the *own* matrix at *stood*, *lead* where it is."""
        return MaMatrix.product(MaMatrix.inverse(own), stood, MaMatrix.inverse(self.world(lead)))

    @staticmethod
    def placed_at(t, rz=0.0):
        turned = MaMatrix.rotation([0.0, 0.0, math.radians(rz)])
        return [*turned[:12], *t, 1.0] if len(turned) == 16 else [*turned[0:3], 0.0, *turned[3:6], 0.0, *turned[6:9], 0.0, *t, 1.0]

    def follow(self):
        held = self.still(self.placed_at((1, 2, 0)), self.world("box"))
        record = self.record(
            "transform/matrix", {"id": "/top/box", "channels": ["offset_parent"]},
            [{"id": "/lead", "role": "a"}, {"id": "/top", "role": "b"}], expr="k0 * a * inverse(b)", constants=[held],
        )
        record["name"] = "box_follow_MMX"
        return self.built(record)

    def test_a_matrix_flat_along_an_axis_has_the_identity_for_its_inverse(self):
        """Added: 2026-12-23. One stated so: a node sized to nothing has none so flat (``MaMatrix.LEAST``)."""
        flat = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 6.0, 7.0, 1.0]
        self.assertEqual(MaMatrix.inverse(flat), MaMatrix.IDENTITY)

    def test_the_node_rides_its_lead_and_not_its_parent(self):
        self.follow()
        self.near(self.at("box"), (1, 7, 0))
        self.near(self.at("box", lead__tx=13), (11, 7, 0))
        self.near(self.at("box", lead__rz=180), (-4, -2, 0))
        self.near(self.at("box", top__ty=50), (1, 7, 0))

    def test_it_is_the_network_maya_makes_under_its_name(self):
        self.follow()
        (made,) = self.scene.find("box_follow_MMX")
        self.assertEqual(made.type, "multMatrix")
        self.assertEqual(self.builder.values.source(self.box, "offsetParentMatrix")[0], made)

    def test_taken_back_it_leaves_the_file_as_it_was(self):
        self.follow()
        self.builder.remove("rec")
        self.assertEqual(sorted("\n".join(self.scene.stated()).splitlines()), sorted(self.before.splitlines()))

    def test_a_link_with_no_constant_is_the_lead_alone(self):
        """Bug/Fixed 2026-12-22: the link was measured from where its node stood, so one that
        did not stand on its rest came back with a constant the sender never had, and its own
        channels set to where the rig held it."""
        self.built(self.record("transform/matrix", {"id": "/top/box", "channels": ["offset_parent"]}, [{"id": "/lead", "role": "a"}, {"id": "/top", "role": "b"}], expr="a * inverse(b)"))
        self.near(self.at("box"), (1, 1, 0))  # its own (1, 2, 0) under the lead's quarter turn at (3, 0, 0)

    def test_the_node_s_own_keys_play_beneath_the_link(self):
        """Bug/Fixed 2026-12-22: the record took the node's own keys off and held its channels
        as they stood. Maya multiplies them by what the network places it with."""
        self.key(self.lead, "tx", (1, 3), (10, 13))
        self.key(self.box, "tx", (1, 1), (10, 11))
        self.follow()
        self.near(self.at("box", 1), (1, 7, 0))
        self.near(self.at("box", 10), (21, 7, 0))

    def joint_on_a_scaled_joint(self, rig=False):
        """``jbox`` under the scaled joint ``jtop``; with *rig*, both under ``rig`` and named by
        the ids an armature gives its bones (the armature alone before each), a joint between."""
        above = self.node("jroot", self.node("rig"), kind="joint") if rig else None
        top = self.node("jtop", above, kind="joint", t=(0, 5, 0))
        self.scene.put(top, "s", 2, 1, 1, kind="double3")
        joint = self.node("jbox", top, kind="joint", t=(1, 2, 0), r=(0, 0, 30))
        self.scene.wire(top, "s", joint, "is")
        held = self.still(self.placed_at((1, 2, 0), 30), self.world("jbox"))
        ids = ("/rig/jbox", "/rig/jtop") if rig else ("/jtop/jbox", "/jtop")
        return self.record(
            "transform/matrix", {"id": ids[0], "channels": ["offset_parent"]},
            [{"id": "/lead", "role": "a"}, {"id": ids[1], "role": "b"}], expr="k0 * a * inverse(b)", constants=[held],
        )

    def test_a_joint_the_network_places_takes_none_of_its_parent_s_scale(self):
        """Bug/Fixed 2026-12-18: a network that sets a joint's parent aside sets its size aside
        too, so a joint that compensated its parent's scale compensates nothing: a return
        wired each joint of a tube's chain so, and a parent's stretch turned the next 9 to 11
        degrees off."""
        record = self.joint_on_a_scaled_joint()
        before = self.world("jbox")
        self.built(record)
        for got in (self.world("jbox"), self.world("jbox", jtop__sx=5)):
            for one, two in zip(got, before):
                self.assertAlmostEqual(one, two, 4, f"{[round(v, 4) for v in got]} != {[round(v, 4) for v in before]}")

    def test_a_joint_named_by_its_bone_id_takes_none_of_its_parent_s_scale(self):
        """Bug/Fixed 2026-12-19: the parent was matched by the file's path, so a graph read from
        an armature (each id the armature, then the bone) left the joint compensating: a return
        of the docked tube turned each tweak joint 8.5 degrees off and baked the whole rig."""
        record = self.joint_on_a_scaled_joint(rig=True)
        before = self.world("jbox")
        self.built(record)
        for got in (self.world("jbox"), self.world("jbox", jtop__sx=5)):
            for one, two in zip(got, before):
                self.assertAlmostEqual(one, two, 4, f"{[round(v, 4) for v in got]} != {[round(v, 4) for v in before]}")

    #: The space switch a tube's control carries: its parent's, the world's, a place off the world.
    SWITCH = "blend(blend(k0, inverse(a), select(b == 1.0, 1.0, 0.0)), k1 * inverse(a), select(b == 2.0, 1.0, 0.0))"

    def switch(self):
        """``box`` placed by its parent, the world or a place off it, as ``dial.space`` says."""
        dial = self.node("dial")
        self.scene.say(dial, 'addAttr -ci true -k true -sn "space" -ln "space" -at "double"')
        self.before = "\n".join(self.scene.stated())
        shift = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 4.0, 1.0]
        record = self.record(
            "transform/matrix", {"id": "/top/box", "channels": ["offset_parent"]},
            [{"id": "/top", "role": "a"}, {"plug": "/dial.space", "role": "b"}],
            expr=self.SWITCH, constants=[list(MaMatrix.IDENTITY), shift],
        )  # fmt: skip
        record["name"] = "box_space_BLND"
        return self.built(record)

    def test_a_space_switch_is_one_blendMatrix_of_its_spaces(self):
        self.switch()
        (made,) = self.scene.find("box_space_BLND")
        self.assertEqual(made.type, "blendMatrix")
        self.near(self.at("box", top__ty=50), (1, 52, 0))  # its parent's
        self.near(self.at("box", dial__space=1, top__ty=50), (1, 2, 0))  # the world's
        self.near(self.at("box", dial__space=2, top__ty=50), (1, 2, 4))  # a place off the world

    def test_a_space_switch_reads_back_as_itself(self):
        self.switch()
        (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "matrix"]
        self.assertEqual((read["params"]["expr"], read.get("name")), (self.SWITCH, "box_space_BLND"))

    def test_a_space_switch_taken_back_leaves_the_file_as_it_was(self):
        self.switch()
        self.builder.remove("rec")
        self.assertEqual(sorted("\n".join(self.scene.stated()).splitlines()), sorted(self.before.splitlines()))

    def test_a_derived_world_is_a_multMatrix_under_its_name_that_a_distance_reads(self):
        """A node's world in another's frame that only a distance reads (a stretch's ends) is
        no node of the scene: Maya's ``multMatrix``, under the name the graph gives it."""
        goal = self.node("goal")
        far = math.sqrt(3**2 + 10**2)  # the lead's place in top's frame, (3, -5, 0), to top's, (0, 5, 0)
        self.scene.put(goal, "s", far / 100.0, 1, 1, kind="double3")  # in the graph's meters
        records = [
            self.record("transform/matrix", {"id": "#lead_MM", "channels": ["world"]}, [{"id": "/lead", "role": "a"}, {"id": "/top", "role": "b"}], name="rec_mm", expr="a * inverse(b)"),
            self.record("channel/expr", "/goal.sx", [{"measure": "distance", "id": "#lead_MM", "to": "/top", "role": "a"}], name="rec_far", expr="a"),
        ]  # fmt: skip
        nodes = [{"id": self.path(n.name)} for n in list(self.scene.nodes.values())] + [{"id": "#lead_MM", "kind": "derived"}]
        self.builder = MaRigBuilder(self.scene)
        said = self.builder.build({"version": 1, "source": self.SOURCE, "nodes": nodes, "records": records}, [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")])
        self.assertEqual(said["built"], ["rec_mm", "rec_far"], said["report"])
        (made,) = self.scene.find("lead_MM")
        self.assertEqual(made.type, "multMatrix")
        (between,) = [n for n in self.scene.nodes.values() if n.type == "distanceBetween"]
        self.assertEqual(self.builder.values.source(between, "inMatrix1")[0], made)
        back = self.again()
        self.assertAlmostEqual(MaEval(back).number(back.find(between.name)[0], "distance"), math.sqrt(3**2 + 10**2), 4)
        (read,) = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "matrix"]
        self.assertEqual((read["target"]["id"], read["params"]["expr"]), ("#lead_MM", "a * inverse(b)"))

    #: The roles as a reader names them: in the order the network is read.
    AIM = "aim(a, weight=b, axis=(0.0, 0.0, 1.0), vector=(0.0, 2.0, 0.0), to=c, up_mode='align', up_vector=(0.0, 1.0, 0.0), post=inverse(a))"

    def aimed(self, *names):
        """The dial turns each of *names* toward the lead, from where the top stands."""
        self.dial = self.scene.make("transform", "dial")
        self.scene.say(self.dial, 'addAttr -ci true -k true -sn "share" -ln "share" -at "double"')
        self.scene.put(self.dial, "share", 1.0)
        records = []
        for at, name in enumerate(names):
            sources = [{"id": "/top", "role": "a"}, {"plug": "/dial.share", "role": "b"}, {"id": "/lead", "role": "c"}]
            records.append({**self.record("transform/matrix", {"id": f"/top/{name}", "channels": ["offset_parent"]}, sources, name=f"rec{at}", expr=self.AIM), "name": "sight"})
        return records

    def test_an_aim_is_one_aimMatrix_that_two_nodes_read(self):
        """Bug: an ``aimMatrix`` was no word of a matrix expression, so whatever one aimed came
        baked. It is one, field for field; and two nodes one network places have one network.
        Fixed: 2026-12-22"""
        self.node("twin", self.top, t=(1, 2, 0))
        records = self.aimed("box", "twin")
        # both stand where the aim puts them: the graph's place of each is the network's
        nodes = [{"id": self.path(n.name)} for n in list(self.scene.nodes.values()) if self.scene.is_a(n, "transform")]
        self.builder = MaRigBuilder(self.scene)
        said = self.builder.build({"version": 1, "source": self.SOURCE, "nodes": nodes, "records": records}, [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")])
        self.assertEqual(said["built"] + [entry.get("record") for entry in said["report"] if entry["kind"] == "failed"], ["rec0", "rec1"], said["report"])
        read = [r for r in MaRigReading(MaTextScene(self.again())).graph()["records"] if r["op"] == "matrix"]
        self.assertEqual([r["params"]["expr"] for r in read], [self.AIM] * 2)
        self.assertEqual([n.name for n in self.scene.nodes.values() if n.type == "aimMatrix"], ["sight"])

    def test_a_node_s_own_offset_matrix_is_in_what_its_children_and_it_count_from(self):
        """Bug: Maya's ``parentMatrix`` holds a node's own offset parent matrix, and what read
        one through it was off by that. Fixed: 2026-12-22"""
        shift = list(self.placed_at((0, 0, 4), 90))
        self.scene.put(self.box, "opm", *shift, kind="matrix")
        values = MaEval(self.scene)
        self.near(values.get(self.box, "parentMatrix")[12:15], (0, 5, 4))
        self.near(values.world(self.box)[12:15], (-2, 6, 4))
        back = MaMatrix.product(values.world(self.box), values.get(self.box, "parentInverseMatrix"))
        self.near(back[12:15], (1, 2, 0))

    def test_a_joint_taken_back_compensates_again(self):
        record = self.joint_on_a_scaled_joint()
        before = "\n".join(self.scene.stated())
        self.built(record)
        self.builder.remove("rec")
        self.assertEqual(sorted("\n".join(self.scene.stated()).splitlines()), sorted(before.splitlines()))

    def test_keyed_and_taken_back_its_keys_and_channels_are_as_they_were(self):
        self.key(self.box, "tx", (1, 1), (10, 11))
        before = "\n".join(self.scene.stated())
        self.follow()
        self.builder.remove("rec")
        self.assertEqual(sorted("\n".join(self.scene.stated()).splitlines()), sorted(before.splitlines()))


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

    def test_two_on_one_node_taken_back_leave_it_as_it_was(self):
        """Bug/Fixed 2026-12-23: a path and a matrix on one node, both off by what the other
        app measured: taken back in the order they were built, the node kept the rotate axis
        the path had cleared, and its keys played 40 degrees off."""
        way = self.node("way")
        self.scene.say(self.scene.make("nurbsCurve", "wayShape", way), 'setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 10 0 0')
        held = self.node("held", t=(5, 0, 0))
        self.scene.put(held, "ra", 0, 0, 40, kind="double3")
        before = Counter("\n".join(self.scene.stated()).splitlines())
        path = self.record(
            "transform/path", {"id": "/held", "channels": ["translate", "rotate"]}, [{"role": "curve", "id": "/way"}], "one",
            u=0.5, follow=True, front_axis=[1, 0, 0], up_axis=[0, 1, 0], up_ref={"kind": "axis", "vector": [0, 1, 0]}, twist={"front": 20.0},
        )  # fmt: skip
        over = self.record("transform/matrix", {"id": "/held", "channels": ["offset_parent"]}, [{"role": "a", "id": "/hand"}], "two", expr="a")
        section = {
            "graph": {"version": 1, "source": self.SOURCE, "nodes": [{"id": f"/{n}"} for n in ("held", "hand", "way")], "records": [path, over]},
            "verify_samples": {"/held": {"1": [5, 0, 0], "24": [900, 0, 0]}},
        }
        said = RigTransfer.apply(section, MaRigBuilder(self.scene), [n for n in self.scene.nodes.values() if n.type == "transform"])
        self.assertEqual((said["built"], {e["kind"] for e in said["report"]} & {"failed"}), ([], set()))
        after = Counter("\n".join(self.scene.stated()).splitlines())
        self.assertEqual((after - before, before - after), (Counter(), Counter()))

    def test_what_adds_to_a_nodes_own_is_held_to_how_it_stood_without(self):
        """Bug/Fixed 2026-12-27: a node under an animation layer is stated by its own keys, so a
        size its constraint gives too large at every frame alike was no miss: nothing said how
        the node stood before it, and measured from the first frame such an error cancels."""
        for size, passes in ((1.5, True), (2.0, False)):
            with self.subTest(size=size):
                self.setUp()
                held = self.node("held")
                for channel in ("sx", "sy", "sz"):
                    self.key(held, channel, (1, 2), (24, 2))
                near = {"role": "space", "id": "/hand", "offset": {"scale": [size] * 3}}
                record = self.record("transform/blend", {"id": "/held", "channels": ["scale"]}, [near], compose="independent", maintain_offset=True, blend=1.0, blend_adds={})

                def axes(large):  # as a scene told in meters shows a node of the file's
                    return [[0.01 * large * (row == at) for at in range(3)] for row in range(3)]

                section = {
                    "graph": {"version": 1, "source": self.SOURCE, "nodes": [{"id": "/held"}, {"id": "/hand"}], "records": [record]},
                    "verify_samples": {"/held": {"1": [0, 0, 0], "24": [0, 0, 0]}},
                    "verify_axes": {"/held": {"1": axes(3.0), "24": axes(3.0)}},
                    "verify_landed": {"/held": {"point": [0, 0, 0], "axes": axes(2.0)}},
                }
                said = RigTransfer.apply(section, MaRigBuilder(self.scene), [n for n in self.scene.nodes.values() if n.type == "transform"])
                self.assertEqual(said["built"], ["rec"] if passes else [], said["report"])

    def test_a_wire_alone_taken_back_leaves_the_file_as_it_was(self):
        """A channel another drives as it is (a wire, no node made) has its keys back alone."""
        self.built(self.record("channel/linear", "/rod.translate.x", [{"role": "a", "plug": "/hand.translate.x"}], scale=1.0, offset=0.0))
        self.builder.remove("rec")
        self.assertEqual(sorted("\n".join(self.scene.stated()).splitlines()), sorted(self.before.splitlines()))

    def test_one_that_holds_takes_the_keys_place(self):
        self.built(self.follow)
        self.assertEqual(self.builder.commit("rec"), 6)
        self.assertEqual(self.builder.settle({}), 6)
        self.assertFalse([node.name for node in self.scene.nodes.values() if node.type.startswith("animCurve")])

    def test_a_curve_made_in_place_of_keys_takes_their_name(self):
        """A driven key's curve is named as the keys it replaces were, once they go."""
        keys = self.scene.find("rod_tx")[0]
        self.scene.rename(keys, "rod_translateX")  # as a writer names a channel's keys
        driver = self.record("channel/curve", "/rod.translate.x", [{"role": "a", "plug": "/hand.translate.y"}], points=[[0, 0], [0.1, 0.05]], interp="linear")
        self.built(driver)
        self.builder.commit("rec")
        self.builder.settle({})
        names = {node.name: node.type for node in self.scene.nodes.values() if node.type.startswith("animCurve")}
        self.assertEqual(names.get("rod_translateX"), "animCurveUL")

    def test_one_that_cannot_be_built_is_said_and_leaves_nothing(self):
        wrong = self.record("transform/blend", {"id": "/rod"}, [{"role": "space", "id": "/gone"}])
        said = self.build(wrong)
        self.assertEqual((said["built"], said["baked"]), ([], ["/rod"]))
        self.assertEqual("\n".join(self.scene.stated()), self.before)

    def test_a_skin_the_mesh_has_not_fails_its_rig(self):
        said = self.build(self.record("points/skin", {"id": "/rod"}, [{"role": "influence", "id": "/hand"}], geometry="mesh"))
        self.assertIn("no skinCluster over 1 joint(s)", said["report"][-1]["detail"]["error"])

    def test_a_skin_is_found_past_the_groups_of_its_faces(self):
        """Bug, fixed 2026-12-24: a mesh of several materials is given its groups on the way
        from its skin, which was then said to be none. Added: 2026-12-24"""
        scene, parts = self.scene, MaParts(self.scene)
        rod, hand = scene.find("rod")[0], scene.make("joint", "bone")
        shape = scene.make("mesh", "rodShape", rod)
        skin = scene.make("skinCluster", "skinCluster1")
        scene.wire(hand, "wm[0]", skin, "ma[0]")
        scene.wire(skin, "og[0]", shape, "i")
        for at in range(2):
            parts.faces(shape, scene.make("groupId", "groupId1"), f"iog[0].og[{at}]", [at])
        self.assertEqual(scene.nodes[shape.sources["inMesh"][0]].type, "groupParts")
        said = self.build(self.record("points/skin", {"id": "/rod"}, [{"role": "influence", "id": "/bone"}], geometry="mesh"))
        self.assertEqual((said["built"], said["baked"]), (["rec"], []), said["report"])

    def test_a_skin_is_found_past_a_deformer_that_bends_another_mesh_too(self):
        """2026-12-29: from a lattice that bends two meshes the way on was the first one's for both,
        and the skin of the second was said to be none."""
        scene, hand = self.scene, self.scene.make("joint", "bone")
        cage = scene.make("ffd", "ffd1")
        for at in range(2):
            place = scene.make("transform", f"mesh{at}")
            shape, skin = scene.make("mesh", f"mesh{at}Shape", place), scene.make("skinCluster", f"skinCluster{at + 1}")
            scene.wire(hand, "wm[0]", skin, "ma[0]") if at else None  # of the second alone
            scene.wire(skin, "og[0]", cage, f"ip[{at}].ig")
            scene.wire(cage, f"og[{at}]", shape, "i")
        for at, built in enumerate(([], ["rec"])):
            with self.subTest(at):
                said = self.build(self.record("points/skin", {"id": f"/mesh{at}"}, [{"role": "influence", "id": "/bone"}], geometry="mesh"))
                self.assertEqual(said["built"], built, said["report"])

    def test_the_clusters_of_a_curve_are_found_whatever_it_is_drawn_by(self):
        """Bug, fixed 2026-12-24: those of a Bezier curve were said to be none, and what ran down it
        was baked. Added: 2026-12-24"""
        for kind in ("nurbsCurve", "bezierCurve"):
            with self.subTest(kind):
                scene, parts = self.scene, MaParts(self.scene)
                way = scene.make("transform", f"way_{kind}")
                shape, held = scene.make(kind, f"{way.name}Shape", way), scene.make(kind, f"{way.name}ShapeOrig", way)
                last = parts.cluster(held, (held, "l"), f"holds_{kind}", scene.find("hand")[0], [0, 1], way, MaMatrix.IDENTITY, MaMatrix.IDENTITY)
                scene.wire(*last, shape, "cr")
                clusters = [{"name": last[0].name, "locator": False}]
                said = self.build(self.record("points/skin", {"id": f"/{way.name}"}, [{"role": "influence", "id": "/hand"}], geometry="curve", clusters=clusters))
                self.assertEqual((said["built"], said["baked"]), (["rec"], []), said["report"])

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


class TestPrograms(_Case):
    """A ``program`` (``RigProgram``) is one ``expression`` node of its node's name, and a
    record reading one of its outputs reads that node's ``out``."""

    PROGRAM = "s: float = 0.0\ni: int = 0\nwhile i < 3:\n    s = s + I[0]\n    i = i + 1\nO[0] = s\nO[1] = I[1] * 2"

    def setUp(self):
        super().setUp()
        self.base = self.node("base", t=(0, 500, 0))
        self.ctl = self.node("ctl", self.base)
        self.frame = self.node("frame", t=(0, 200, 0))
        self.arm = self.node("arm", t=(0, 0, 600))  # where its rig stands it: twice 300 cm above the frame

    def build_program(self, **source):
        records = [
            self.record("channel/program", "/solver.O", [
                {"role": "I0", "plug": "/base/ctl.translate.x"},
                {"role": "I1", "measure": "place", "id": "/base/ctl", "space": "/frame", "part": "ty"},
            ], name="r1", program=self.PROGRAM),
            self.record("channel/linear", "/arm.translate.x", [{"role": "a", "plug": "/solver.O[0]"}], name="r2", scale=1.0, offset=0.0),
            self.record("channel/expr", "/arm.translate.z", [{"role": "a", "plug": "/solver.O[1]"}, {"role": "b", "plug": "/base/ctl.translate.z"}], name="r3", expr="a + b"),
        ]  # fmt: skip
        nodes = [{"id": self.path(node.name)} for node in list(self.scene.nodes.values())] + [{"id": "/solver", "kind": "program"}]
        graph = {"version": 1, "source": {**self.SOURCE, **source}, "nodes": nodes, "records": records}
        transforms = [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")]
        said = MaRigBuilder(self.scene).build(graph, transforms)
        self.assertEqual(said["built"], ["r1", "r2", "r3"], said["report"])

    def test_a_program_is_one_expression_node_its_outputs_read_from(self):
        """Its loop runs, its input of a node's place in another's frame is read as one, and
        a channel it drives and a sum that reads it both move (the graph's meters and the
        file's centimeters apart)."""
        self.build_program()
        (made,) = [node for node in self.again().nodes.values() if node.type == "expression"]
        self.assertEqual(made.name, "solver")
        self.near(self.at("arm", ctl__tx=150, ctl__ty=100, ctl__tz=25), (450, 0, 825))

    def test_a_program_that_reads_a_measured_table_is_the_expression_that_states_it(self):
        """MEL has no word for a table: it is written out, as a turn is (2026-12-23; until then
        such a program was left to the bake)."""
        table = {"axes": [[0.0, 1.0, 3.0]], "values": [0.0, 2.0, -2.0]}
        program = "r: Rot = about(Vec(0.0, 0.0, 1.0), lookup(0, I[0]))\nv: Vec = Vec(1.0, 0.0, 0.0) * r\nO[0] = v.x - 1.0"
        record = self.record("channel/program", "/solver.O", [{"role": "I0", "plug": "/base/ctl.translate.x"}], name="r1", program=program, tables=[table])
        self.assertEqual(ptk.RigCapability.from_dict(MaRigBuilder.capability()).rejects(RigGraph.from_dict({"version": 1, "nodes": [{"id": "/solver", "kind": "program"}, {"id": "/base/ctl"}], "records": [record]}).records[0]), [])
        nodes = [{"id": self.path(node.name)} for node in list(self.scene.nodes.values())] + [{"id": "/solver", "kind": "program"}]
        drive = self.record("channel/linear", "/arm.translate.x", [{"role": "a", "plug": "/solver.O[0]"}], name="r2", scale=1.0, offset=0.0)
        said = MaRigBuilder(self.scene).build({"version": 1, "source": dict(self.SOURCE), "nodes": nodes, "records": [record, drive]}, [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")])
        self.assertEqual(said["built"], ["r1", "r2"], said["report"])
        for at in (-1.0, 0.5, 1.0, 2.5, 9.0):  # meters in the graph, centimeters in the file
            self.assertAlmostEqual(self.at("arm", ctl__tx=100 * at)[0], 100 * math.cos(ptk.RigProgram.lookup(table, at)) - 100, places=6)

    def test_a_place_s_parts_read_off_one_network(self):
        """A node's place in one frame is one ``multMatrix`` and one ``decomposeMatrix``,
        whichever of its parts a program reads; only a turn in another order takes its own."""
        program = "O[0] = I[0] + I[1] + I[2] + I[3] + I[4]"
        place = lambda role, part, **more: {"role": role, "measure": "place", "id": "/base/ctl", "space": "/frame", "part": part, **more}  # noqa: E731
        records = [self.record("channel/program", "/solver.O", [
            place("I0", "tx"), place("I1", "ty"), place("I2", "qw"), place("I3", "rx"), place("I4", "rz", order="zyx"),
        ], name="r1", program=program)]  # fmt: skip
        nodes = [{"id": self.path(node.name)} for node in list(self.scene.nodes.values())] + [{"id": "/solver", "kind": "program"}]
        graph = {"version": 1, "source": dict(self.SOURCE), "nodes": nodes, "records": records}
        transforms = [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")]
        said = MaRigBuilder(self.scene).build(graph, transforms)
        self.assertEqual(said["built"], ["r1"], said["report"])
        made = [node.type for node in self.again().nodes.values()]
        self.assertEqual((made.count("multMatrix"), made.count("decomposeMatrix")), (1, 2))

    #: The file's world of a graph that stands Z up in meters, as rows: x 100, its z the
    #: file's y, its y the file's minus z (what a Z-up host's writer states Y up by).
    UPRIGHT = [100.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    def placed(self, rod, scale=1.0, **frame):
        """Build a program that gives ``/base/ctl``'s place in the world to *rod*'s
        translate, each number times *scale*; return the kinds of node it made."""
        place = lambda role, part: {"role": role, "measure": "place", "id": "/base/ctl", "part": part, **frame}  # noqa: E731
        records = [self.record("channel/program", "/solver.O", [place("I0", "tx"), place("I1", "ty"), place("I2", "tz")], name="r1", program="O[0] = I[0]\nO[1] = I[1]\nO[2] = I[2]")]
        records += [
            self.record("channel/linear", f"/{rod}.translate.{axis}", [{"role": "a", "plug": f"/solver.O[{k}]"}], name=f"r{k + 2}", scale=scale, offset=0.0)
            for k, axis in enumerate("xyz")
        ]
        nodes = [{"id": self.path(node.name)} for node in list(self.scene.nodes.values())] + [{"id": "/solver", "kind": "program"}]
        graph = {"version": 1, "source": dict(self.SOURCE), "nodes": nodes, "records": records}
        transforms = [n for n in self.scene.nodes.values() if self.scene.is_a(n, "transform")]
        said = MaRigBuilder(self.scene, channels=self.channels).build(graph, transforms)
        self.assertEqual(said["built"], ["r1", "r2", "r3", "r4"], said["report"])
        return [node.type for node in self.again().nodes.values()]

    def test_a_place_in_the_world_is_in_the_graph_s_world(self):
        """Bug: a place with no space was read off the file's ``worldMatrix`` as it stands,
        so a writer whose file stands another way up (a Z-up host's, stating Y up) gave a
        program the file's y for the graph's z: a shadow rig's solver, reading where its
        caster and its light stand, returned 278 cm off and was baked. The writer says how
        its world stands (``MaChannels.world``), and the place is read through it: an axis
        that is one of the file's own off that one, its way a sign, the unit said to the
        reading; a turn through one constant ``multMatrix`` before the
        ``decomposeMatrix``. Fixed: 2026-12-19"""

        class Upright(ptk.PureMaChannels):
            def world(inner):
                return list(self.UPRIGHT)

        self.channels = Upright(self.SOURCE)
        self.node("rod", t=(0, 0, 500))  # ctl rests 500 cm up the file's y: 5 m up the graph's z
        made = self.placed("rod")
        self.assertEqual((made.count("multMatrix"), made.count("decomposeMatrix")), (0, 1))
        self.near(self.at("rod", ctl__tx=150, ctl__ty=100, ctl__tz=25), (150, -25, 600))
        read = [source for record in MaRigReading(MaTextScene(self.again())).graph()["records"] for source in record["sources"]]
        self.assertEqual([s["measure"] for s in read], ["place"] * 3)  # it computes nothing: each a driver of the place
        self.assertEqual({(s["id"], s.get("space"), s["part"], "frame" in s) for s in read}, {("/base/ctl", None, part, False) for part in ("tx", "ty", "tz")})
        # a turn is no one axis: the writer's constant stands before it, and is read as the frame
        self.setUp()
        self.channels = Upright(self.SOURCE)
        self.node("rod", r=(90, 0, 0))
        turn = {"role": "a", "measure": "place", "id": "/base/ctl", "part": "rx", "order": "xyz"}
        self.built(self.record("channel/linear", "/rod.rotate.x", [turn], scale=1.0, offset=0.0))
        made = [node.type for node in self.again().nodes.values()]
        self.assertEqual((made.count("multMatrix"), made.count("decomposeMatrix")), (1, 1))
        (read,) = [source for record in MaRigReading(MaTextScene(self.again())).graph()["records"] for source in record["sources"]]
        self.assertEqual(tuple(round(v, 6) + 0.0 for v in read["frame"]), (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))

    def test_a_frame_its_source_states_is_taken_with_the_writer_s(self):
        """A place its source measured in a frame of its own (a tree built on import reads
        the host's world back in the source's axes and unit) is that frame times the
        node's world; where it undoes the writer's own, nothing stands between and the
        number is the file's as it is."""

        class Upright(ptk.PureMaChannels):
            def world(inner):
                return list(self.UPRIGHT)

        self.channels = Upright(self.SOURCE)
        self.node("rod", t=(0, 500, 0))
        made = self.placed("rod", scale=0.01, frame=list(self.UPRIGHT))  # a file centimeter a graph number: 0.01 m
        self.assertEqual((made.count("multMatrix"), made.count("decomposeMatrix")), (0, 1))
        self.near(self.at("rod", ctl__tx=150, ctl__ty=100, ctl__tz=25), (150, 600, 25))
        self.assertNotIn("/", self.again().find("solver")[0].values["internalExpression"])  # read as it stands, no unit taken out

    def test_a_writer_of_the_graph_s_own_axes_reads_a_world_place_as_it_stands(self):
        """A writer that says no more than its unit puts nothing between: the unit is the
        reading's, as a place in a space is read."""
        self.node("rod", t=(0, 500, 0))
        made = self.placed("rod")
        self.assertEqual((made.count("multMatrix"), made.count("decomposeMatrix")), (0, 1))
        self.near(self.at("rod", ctl__tx=150, ctl__ty=100, ctl__tz=25), (150, 600, 25))

    def test_a_driver_of_a_place_in_the_world_reads_back_as_that_place(self):
        """Bug/Fixed 2026-12-20: a ``decomposeMatrix`` of a node's world that a driver reads
        was read only as a program's input, and opaque anywhere else, so a driver of where a
        node stands, made here, came back baked. It is the ``place`` it measures: wired
        alone a ``linear`` of it, under math an operand, each axis read off the file's own."""

        class Upright(ptk.PureMaChannels):
            def world(inner):
                return list(self.UPRIGHT)

        self.channels = Upright(self.SOURCE)
        self.node("rod")  # where its records stand it: ctl rests 5 m up the graph's z
        place = lambda part: {"role": "a", "measure": "place", "id": "/base/ctl", "part": part}  # noqa: E731
        self.built(
            self.record("channel/linear", "/rod.translate.x", [place("tx")], name="r1", scale=1.0, offset=0.0),
            self.record("channel/linear", "/rod.translate.y", [place("tz")], name="r2", scale=2.0, offset=-10.0),
        )
        self.near(self.at("rod", ctl__tx=150, ctl__ty=100), (150, 200, 0))
        graph = MaRigReading(MaTextScene(self.again())).graph()
        read = {str(r["target"]): (r["op"], [{k: s[k] for k in s if k != "role"} for s in r["sources"]], r["params"]) for r in graph["records"]}
        stated = {"measure": "place", "id": "/base/ctl"}
        self.assertEqual(read.get("/rod.translate.x"), ("linear", [{**stated, "part": "tx"}], {"scale": 1.0, "offset": 0.0}))
        self.assertEqual(read.get("/rod.translate.y"), ("linear", [{**stated, "part": "ty"}], {"scale": 2.0, "offset": -1000.0}))
        self.assertEqual(len(graph["records"]), 2, graph["records"])

    def test_a_number_of_a_place_s_matrix_is_read_off_its_row(self):
        """A place's own axis along one of the world's (``mxz``) is one number of its matrix: a
        ``rowFromMatrix``, one for the numbers of one row, an axis the file's world names
        otherwise read by that name and way. Added: 2026-12-23"""

        class Upright(ptk.PureMaChannels):
            def world(inner):
                return list(self.UPRIGHT)

        self.channels = Upright(self.SOURCE)
        self.node("rod", t=(0, 0, 0))
        place = lambda part: {"role": "a", "measure": "place", "id": "/base/ctl", "part": part}  # noqa: E731
        self.built(
            self.record("channel/linear", "/rod.translate.x", [place("mxy")], name="r1", scale=1.0, offset=0.0),
            self.record("channel/linear", "/rod.translate.y", [place("mxz")], name="r2", scale=1.0, offset=0.0),
        )
        back = self.again()
        self.assertEqual([node.type for node in back.nodes.values()].count("rowFromMatrix"), 1)
        turned = MaEval(back)
        ctl, rod = back.find("ctl")[0], back.find("rod")[0]
        back.put(ctl, "rotate", 0, 30, 40)
        turned = MaEval(back)
        row = turned.world(ctl)[:3]
        self.near([turned.number(rod, f"translate{axis}") for axis in "XY"], (-row[2], row[1]))  # the graph's y is the file's -z, its z the file's y
        read = {str(r["target"]): (r["sources"][0]["part"], r["params"]["scale"]) for r in MaRigReading(MaTextScene(back)).graph()["records"]}
        self.assertEqual(read, {"/rod.translate.x": ("mxz", -1.0), "/rod.translate.y": ("mxy", 1.0)})

    def test_a_channel_a_formula_of_nothing_holds_is_held_still(self):
        """Bug: a driver that reads nothing (``0.5``) was driven by nothing, and baked.
        Fixed: 2026-12-23"""
        self.node("rod", t=(50, 0, 0))
        self.built(self.record("channel/expr", "/rod.translate.x", [], expr="0.5"))
        (record,) = MaRigReading(MaTextScene(self.again())).graph()["records"]
        self.assertEqual((record["op"], record["sources"], float(record["params"]["expr"])), ("expr", [], 50.0))

    def test_it_reads_back_as_the_program_it_was(self):
        self.build_program(linear_unit="cm", angular_unit="deg")
        self.near(self.at("arm", ctl__tx=1.5, ctl__ty=1, ctl__tz=0.25), (4.5, 0, 602.25))
        graph = MaRigReading(MaTextScene(self.again())).graph()
        (program,) = [record for record in graph["records"] if record["op"] == "program"]
        self.assertEqual(program["params"]["program"], self.PROGRAM)
        self.assertEqual(
            {s["role"]: s.get("plug") or s["part"] for s in program["sources"]},
            {"I0": "/base/ctl.translate.x", "I1": "ty"},
        )
        reads = {r["target"]: sorted(s["plug"] for s in r["sources"]) for r in graph["records"] if r["op"] != "program"}
        self.assertEqual(reads, {"/arm.translate.x": ["/solver.O[0]"], "/arm.translate.z": ["/base/ctl.translate.z", "/solver.O[1]"]})


class TestWhatAConstraintsOwnNumberIs(_Case):
    """Bugs: 2026-12-23."""

    def test_a_formula_of_any_records_own_number_is_built_with_it(self):
        """A spline IK's own blend, set by a formula: the formula was built first, and failed."""
        for order in (1, -1):
            with self.subTest(order=order):
                self.setUp()
                first = self.node("j1", kind="joint")
                self.node("j2", first, "joint", (5, 0, 0))
                curve = self.scene.make("nurbsCurve", "wayShape", self.node("way"))
                self.scene.say(curve, 'setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 10 0 0')
                dial = self.node("dial")
                self.scene.say(dial, 'addAttr -ci true -sn "share" -ln "share" -at "double"')
                own = "/j1/Solve.ikBlend"
                records = [
                    self.record("channel/expr", own, [{"plug": "/dial.share", "role": "a"}], "feed", expr="1 - a"),
                    self.record(
                        "transform/spline_ik", {"chain": ["/j1", self.path("j2")], "channels": ["rotate"]}, [{"id": "/way", "role": "curve"}], "solve",
                        blend={"plug": own},
                    ),
                ]  # fmt: skip
                self.assertEqual(sorted(self.build(*records[::order], up_axis="y", linear_unit="cm")["built"]), ["feed", "solve"])
                handle = next(node for node in self.scene.nodes.values() if node.type == "ikHandle")
                self.assertIn("ikBlend", handle.sources)

    def test_an_offset_is_measured_the_way_the_weights_are_mixed(self):
        """An orient constraint of two targets kept its offset by another mix than its own."""
        for interp in ("no_flip", "average", "shortest", "longest", "cache"):
            with self.subTest(interp=interp):
                self.setUp()
                self.node("held", r=(10, 20, 30)), self.node("one", r=(80, 0, 40)), self.node("two", r=(0, -70, 10))
                sources = [{"id": "/one", "role": "space", "weight": 0.7}, {"id": "/two", "role": "space", "weight": 0.3}]
                was = self.world("held")
                self.built(self.record("transform/blend", {"id": "/held", "channels": ["rotate"]}, sources, maintain_offset=True, interp=interp))
                for a, b in zip(self.world("held"), was):
                    self.assertAlmostEqual(a, b, 5)

    def test_a_constraint_says_the_turn_it_last_gave(self):
        """Bug, fixed 2026-12-25: one with no offset, or one its sources state, said none, and
        Maya's *no flip* and *cache* go on from there: its node opened the long way around."""
        for name in ("held", "one", "two"):
            self.node(name, r=(80, 0, 40))
        sources = [{"id": "/one", "role": "space", "weight": 1.0}, {"id": "/two", "role": "space", "weight": 0.5}]
        self.built(self.record("transform/blend", {"id": "/held", "channels": ["rotate"]}, sources, maintain_offset=False, interp="cache"))
        made = next(node for node in self.scene.nodes.values() if node.type == "orientConstraint")
        for said, meant in zip(MaEval(self.scene).three(made, "lastTargetRotate"), (80, 0, 40)):
            self.assertAlmostEqual(math.degrees(said), meant, 4)


class TestCurveLength(_Case):
    def test_a_share_of_the_length_is_no_share_of_the_parameter(self):
        # Bunched points: half the parameter is far from half the way.
        curve = ptk.MaCurveShape(3, 0, [0, 0, 0, 1, 2, 2, 2], [(0, 0, 0), (0.5, 0, 0), (1, 0, 0), (2, 0, 0), (10, 0, 0)])
        self.assertAlmostEqual(curve.length(), 10.0, 5)
        for share in (0.0, 0.1, 0.5, 0.9, 1.0):
            with self.subTest(share):
                self.assertAlmostEqual(curve.at(curve.along(share))[0], 10.0 * share, 4)


class TestALightsAndACamerasOwnNumbers(_Case):
    """A number of a light's or a camera's own that a rig drives is the plug
    ``stated.<USD's word>`` of the transform that draws it, in USD's unit, read and built
    back. It arrived keyed frame by frame. Fixed: 2026-12-22"""

    def stage(self):
        """A dial, a spot light and a camera."""
        self.scene = MaText.new()
        dial, lamp, cam = (self.node(name) for name in ("dial", "lamp", "cam"))
        return dial, self.scene.make("spotLight", "lampShape", lamp, 'setAttr ".in" 2', 'setAttr ".ca" 40'), self.scene.make("camera", "camShape", cam)

    def graph(self):
        with tempfile.TemporaryDirectory() as folder:
            graph = ptk.MaReading(self.scene.write(os.path.join(folder, "lit.ma"))).graph()
        self.assertEqual(RigGraph.from_dict(graph).problems(), [])
        return graph

    @staticmethod
    def told(graph):
        """``{the plug: (what drives it, its scale)}`` of each such number."""
        return {r["target"]: (r["sources"][0]["plug"], round(r["params"]["scale"], 9)) for r in graph["records"] if ".stated." in str(r["target"])}

    def test_each_is_told_by_usds_word_and_built_back_where_it_was(self):
        dial, lamp, cam = self.stage()
        wires = [("tx", lamp, "in"), ("rx", lamp, "ca"), ("ty", cam, "fl"), ("tz", cam, "ncp"), ("sx", cam, "hfa")]
        for channel, shape, into in wires:
            self.scene.wire(dial, channel, shape, into)
        graph = self.graph()
        told = self.told(graph)
        self.assertEqual(sorted(told), ["/cam.stated.clippingRange.x", "/cam.stated.focalLength", "/cam.stated.horizontalAperture", "/lamp.stated.intensity", "/lamp.stated.shaping:cone:angle"])
        self.assertEqual(told["/cam.stated.clippingRange.x"], ("/dial.translate.z", 0.01))
        self.assertEqual(told["/cam.stated.horizontalAperture"], ("/dial.scale.x", 25.4))
        self.assertEqual(told["/lamp.stated.shaping:cone:angle"], ("/dial.rotate.x", 0.5))
        self.stage()
        self.built(*(record for record in graph["records"] if ".stated." in str(record["target"])), **graph["source"])
        self.assertEqual(self.told(self.graph()), told)

    def test_a_color_is_no_one_number_of_its_own(self):
        """Each part of it, in the scene's rendering space, is some of all three."""
        dial, lamp, _cam = self.stage()
        self.scene.wire(dial, "tx", lamp, "cr")
        self.assertEqual(self.told(self.graph()), {})

    def test_one_the_lights_type_leaves_to_its_renderer_is_added_to_it(self):
        self.stage()
        self.built(self.record("channel/linear", "/lamp.stated.exposure", [{"plug": "/dial.translate.x", "role": "a"}], scale=1.0, offset=0.0))
        (told,) = self.told(self.graph()).items()
        self.assertEqual(told[0], "/lamp.stated.exposure")

    def test_a_node_that_draws_no_light_fails_its_record_alone(self):
        self.stage()
        said = self.build(self.record("channel/linear", "/dial.stated.intensity", [{"plug": "/dial.translate.x", "role": "a"}], scale=1.0, offset=0.0))
        self.assertEqual(said["built"], [])
        self.assertIn("draws no", next(entry for entry in said["report"] if entry["kind"] == "failed")["detail"]["error"])


class TestReadAsMayaWorksItOut(_Case):
    """What a file's own nodes compute is read as Maya computes it, or said to be no rig the
    graph has a word for: nothing that moves a channel goes without a word."""

    HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'

    def reading(self, body):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, "scene.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as file:
            file.write(self.HEAD + body)
        return ptk.MaReading(path)

    def graph(self, body):
        graph = self.reading(body).graph()
        self.assertEqual(RigGraph.from_dict(graph).problems(), [])
        self.assertEqual(RigGraph.from_dict(graph).coverage()["unaccounted"], 0)
        return graph

    @staticmethod
    def said(graph):
        return [(record["op"], record["target"]) for record in graph["records"]]

    DRIVEN = 'createNode transform -n "ctrl";\n\tsetAttr ".t" -type "double3" 1 2 3 ;\ncreateNode transform -n "b";\n'

    def test_a_matrix_wired_straight_in_is_a_record(self):
        """Maya's offset parent constraint with no node between: the node rides its lead."""
        reading = self.reading(self.DRIVEN + 'connectAttr "ctrl.wm" "b.opm";\n')
        (record,) = reading.graph()["records"]
        self.assertEqual((record["op"], record["target"], record["params"]["expr"]), ("matrix", {"id": "/b", "channels": ["offset_parent"]}, "a"))
        self.assertEqual([source["id"] for source in record["sources"]], ["/ctrl"])
        self.scene = MaText.new()
        self.node("ctrl", t=(1, 2, 3))
        self.node("b")
        self.built(record, up_axis="y", linear_unit="cm", angular_unit="deg")
        (node, plug) = self.scene.nodes[self.scene.find("b")[0].sources["offsetParentMatrix"][0]], self.scene.find("b")[0].sources["offsetParentMatrix"][1]
        self.assertEqual((node.name, plug.split("[")[0]), ("ctrl", "worldMatrix"))

    #: What places "b", each: Maya's nodes, the matrix they are, and the kinds of node its record is written as.
    TWO = 'createNode transform -n "ctrl";\n\tsetAttr ".t" -type "double3" 1 2 3 ;\n\tsetAttr ".r" -type "double3" 10 20 30 ;\ncreateNode transform -n "two";\n\tsetAttr ".t" -type "double3" 4 0 1 ;\n\tsetAttr ".r" -type "double3" 0 70 0 ;\ncreateNode transform -n "b";\n'
    MATRICES = {
        "some parts of one": (
            'createNode pickMatrix -n "m";\n\tsetAttr ".tra" no;\n\tsetAttr ".sca" no;\nconnectAttr "ctrl.wm" "m.imat";\nconnectAttr "m.tmat" "b.opm";\n',
            "blend(k0, a, 1.0, translate=0.0, scale=0.0, shear=1.0)", {"pickMatrix": 1},
        ),
        "numbers": (
            'createNode composeMatrix -n "m";\n\tsetAttr ".isy" 2;\nconnectAttr "ctrl.tx" "m.itz";\nconnectAttr "ctrl.ry" "m.irx";\nconnectAttr "m.omat" "b.opm";\n',
            "compose(translate=(0, 0, a), rotate=(b, 0, 0), scale=(1, 2, 1))", {"composeMatrix": 1},
        ),
        "numbers turned in another order": (
            'createNode composeMatrix -n "m";\n\tsetAttr ".ro" 5;\nconnectAttr "ctrl.rx" "m.irx";\nconnectAttr "ctrl.ry" "m.iry";\nconnectAttr "m.omat" "b.opm";\n',
            "compose(rotate=(0.0, b, 0.0)) * compose(rotate=(a, 0.0, 0.0))", {"composeMatrix": 2, "multMatrix": 1},
        ),
        "numbers turned in another order, sized and moved by some that stand": (
            'createNode composeMatrix -n "m";\n\tsetAttr ".ro" 5;\n\tsetAttr ".it" -type "double3" 1 2 3 ;\n\tsetAttr ".is" -type "double3" 1 2 1 ;\nconnectAttr "ctrl.rx" "m.irx";\nconnectAttr "m.omat" "b.opm";\n',
            "k0 * compose(rotate=(a, 0.0, 0.0)) * k1", {"composeMatrix": 1, "multMatrix": 1},
        ),
        "its rows": (
            'createNode fourByFourMatrix -n "m";\nconnectAttr "ctrl.tx" "m.i30";\nconnectAttr "ctrl.sx" "m.i11";\nconnectAttr "m.o" "b.opm";\n',
            "rows((1, 0, 0), (0, a, 0), (0, 0, 1), (b, 0, 0))", {"fourByFourMatrix": 1},
        ),
        "two parents": (
            'createNode parentMatrix -n "m";\n\tsetAttr -s 2 ".tgt";\n\tsetAttr ".tgt[1].ofm" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 0 5 0 1;\n\tsetAttr ".tgt[1].wgt" 3;\n'
            'connectAttr "ctrl.wm" "m.tgt[0].tmat";\nconnectAttr "two.wm" "m.tgt[1].tmat";\nconnectAttr "m.omat" "b.opm";\n',
            "blend(a, k0 * b, 0.75)", {"blendMatrix": 1, "multMatrix": 1},
        ),
        "the one a number picks": (
            'createNode choice -n "m";\n\tsetAttr -s 2 ".i";\nconnectAttr "ctrl.wm" "m.i[0]";\nconnectAttr "two.wm" "m.i[1]";\nconnectAttr "ctrl.sx" "m.s";\nconnectAttr "m.o" "b.opm";\n',
            "blend(b, c, select(round(a) == 1, 1.0, 0.0))", {"blendMatrix": 1, "condition": 1},
        ),
        "one passed on": (
            'createNode holdMatrix -n "h";\ncreateNode passMatrix -n "m";\n\tsetAttr ".s" 1;\nconnectAttr "ctrl.wm" "h.i";\nconnectAttr "h.o" "m.i";\nconnectAttr "m.o" "b.opm";\n',
            "a", {},
        ),
        "two by their weights": (
            'createNode wtAddMatrix -n "m";\n\tsetAttr -s 3 ".i";\n\tsetAttr ".i[1].w" 0.25;\nconnectAttr "ctrl.wm" "m.i[0].m";\nconnectAttr "ctrl.sx" "m.i[0].w";\nconnectAttr "two.wm" "m.i[1].m";\nconnectAttr "two.wm" "m.i[2].m";\nconnectAttr "m.o" "b.opm";\n',
            "sum(a, b, c, 0.25, c, 0.0)", {"wtAddMatrix": 1},  # one of no weight is a slot of it still
        ),
        "two added": (
            'createNode addMatrix -n "m";\n\tsetAttr -s 2 ".i";\nconnectAttr "ctrl.wm" "m.i[0]";\nconnectAttr "two.wm" "m.i[1]";\nconnectAttr "m.o" "b.opm";\n',
            "sum(a, 1.0, b, 1.0)", {"addMatrix": 1},
        ),
        "one sized as Maya makes the node": (
            'createNode passMatrix -n "m";\nconnectAttr "ctrl.wm" "m.i";\nconnectAttr "m.o" "b.opm";\n', "sum(a, 2)", {"passMatrix": 1},
        ),
        "each part by a share of its own": (
            'createNode blendMatrix -n "m";\n\tsetAttr ".tgt[0].tra" 0;\nconnectAttr "ctrl.wm" "m.imat";\nconnectAttr "two.wm" "m.tgt[0].tmat";\nconnectAttr "ctrl.sx" "m.tgt[0].rot";\nconnectAttr "m.omat" "b.opm";\n',
            "blend(a, b, 1.0, translate=0, rotate=c)", {"blendMatrix": 1},
        ),
    }  # fmt: skip

    def test_each_matrix_node_is_the_matrix_it_gives(self):
        """Bug: a matrix of numbers, of some parts of another, of several parents or a driven
        choice was no word of the graph, so whatever one placed came baked. Fixed: 2026-12-23"""
        for name, (nodes, says, kinds) in self.MATRICES.items():
            with self.subTest(name):
                reading = self.reading(self.TWO + nodes)
                (record,) = reading.graph()["records"]
                self.assertEqual(record["params"]["expr"], says)
                sent, self.scene = MaText.parse((self.HEAD + self.TWO + nodes).encode()), MaText.parse((self.HEAD + self.TWO).encode())
                self.built(record, up_axis="y", linear_unit="cm", angular_unit="deg")
                back = self.again()
                made = Counter(node.type for node in back.nodes.values() if node.type != "transform")
                self.assertEqual({kind: made[kind] for kind in kinds}, kinds)
                (once,) = MaRigReading(MaTextScene(back)).graph()["records"]
                self.assertEqual((once["op"], sorted(once["params"].get("constants") or [])), ("matrix", sorted(record["params"].get("constants") or [])))
                for size in (0.4, 1.0):  # what picks, weighs or sizes it
                    for text in (sent, back):
                        text.put(text.find("ctrl")[0], "s", size, 1, 1, kind="double3")
                        text.put(text.find("ctrl")[0], "r", 10, 40 * size, 30, kind="double3")
                    self.near(MaEval(back).world(back.find("b")[0]), MaEval(sent).world(sent.find("b")[0]))

    def test_a_nodes_own_matrix_is_its_world_less_all_it_hangs_under(self):
        """Bug: a network fed by a node's *Matrix*, as Maya's own Proximity Pin command wires
        one, was no word of the graph, and what it placed came baked. Fixed: 2026-12-23"""
        low = 'createNode transform -n "low" -p "two";\n\tsetAttr ".t" -type "double3" 0 3 0 ;\n'
        moved = 'connectAttr "ctrl.wm" "low.opm";\n'
        for plug, node in (("ctrl.m", ""), ("low.m", low), ("low.m", low + moved), ("low.im", low)):
            with self.subTest(plug + moved * (moved in node)):
                text = self.HEAD + self.TWO + node + f'connectAttr "{plug}" "b.opm";\n'
                (record,) = (record for record in self.reading(text[len(self.HEAD) :]).graph()["records"] if record["target"].get("id") == "/b")
                sent, self.scene = MaText.parse(text.encode()), MaText.parse((self.HEAD + self.TWO + node).encode())
                self.built(record, up_axis="y", linear_unit="cm", angular_unit="deg")
                back = self.again()
                for turn in (10, 70):
                    for held in (sent, back):
                        held.put(held.find("ctrl")[0], "r", turn, 40, 30, kind="double3")
                        held.put(held.find("two")[0], "t", turn, 1, 2, kind="double3")
                    self.near(MaEval(back).world(back.find("b")[0]), MaEval(sent).world(sent.find("b")[0]))

    #: A ``decomposeMatrix`` of where a node stands, all of it wired into another's channels.
    WHOLLY = (
        'createNode decomposeMatrix -n "parts";\nconnectAttr "ctrl.wm" "parts.imat";\n'
        'connectAttr "parts.ot" "b.t";\nconnectAttr "parts.or" "b.r";\nconnectAttr "parts.os" "b.s";\nconnectAttr "parts.osh" "b.sh";\n'
    )

    def stood(self, sent, name):
        """Stand *name* by its own channels where the file *sent* has it, as a writer's scene does."""
        values = MaEval(sent)
        for plug, size in (("translate", 1.0), ("rotate", 180.0 / math.pi), ("scale", 1.0), ("shear", 1.0)):
            self.scene.put(self.scene.find(name)[0], plug, *(v * size for v in values.three(sent.find(name)[0], plug)), kind="double3")

    def test_a_node_a_matrix_is_wired_into_whole_is_placed_by_it(self):
        """Bug: a matrix taken apart into every channel of a node was read a number at a time,
        and its shear, which the other app has no channel for, baked the rig. Fixed: 2026-12-23"""
        head = 'createNode transform -n "over";\n\tsetAttr ".s" -type "double3" 1 3 1 ;\ncreateNode transform -n "ctrl" -p "over";\n\tsetAttr ".r" -type "double3" 0 0 30 ;\ncreateNode transform -n "b";\n{}'
        own = ["translate", "rotate", "scale", "shear"]
        (record,) = self.reading(head.format("") + self.WHOLLY).graph()["records"]
        self.assertEqual((record["op"], record["target"], record["params"]["expr"], record["name"]), ("matrix", {"id": "/b", "channels": own}, "a", "parts"))
        sent, self.scene = MaText.parse((self.HEAD + head.format("") + self.WHOLLY).encode()), MaText.parse((self.HEAD + head.format("")).encode())
        self.stood(sent, "b")
        self.built(record, up_axis="y", linear_unit="cm", angular_unit="deg")
        back = self.again()
        self.assertEqual([node.name for node in back.nodes.values() if node.type == "decomposeMatrix"], ["parts"])
        self.near(MaEval(back).world(back.find("b")[0]), MaEval(sent).world(sent.find("ctrl")[0]))
        self.assertEqual(MaRigReading(MaTextScene(back)).graph()["records"][0]["target"]["channels"], own)

        # What else stands it, or reads a channel of it as a number, has it told by each number.
        without = self.WHOLLY.replace('connectAttr "parts.osh" "b.sh";\n', "")
        for name, said, wires in (
            ("no shear", "", without), ("a pivot", '\tsetAttr ".rp" -type "double3" 0 1 0 ;\n', self.WHOLLY), ("another turn order", '\tsetAttr ".ro" 5;\n', self.WHOLLY),
            ("an axis of its own", '\tsetAttr ".ra" -type "double3" 0 90 0 ;\n', self.WHOLLY), ("read as a number", "", self.WHOLLY + 'connectAttr "b.tx" "over.ty";\n'),
        ):  # fmt: skip
            with self.subTest(name):
                records = self.reading(head.format(said) + wires).graph()["records"]
                self.assertEqual({record["op"] for record in records}, {"linear"})

    def test_a_place_that_stands_mirrored_is_told_like_any_other(self):
        """Maya tells a mirrored matrix by its z alone; a part of a place is Maya's own whatever way
        it stands, and an app whose parts of it are others works Maya's out (``ptk.RigExpr.SPLIT``).
        Bug: the turn had no word where the place stood mirrored, and its rig arrived as keys.
        Fixed: 2026-12-27"""
        scene = 'createNode transform -n "half";\n\tsetAttr ".s" -type "double3" {} 1 1 ;\ncreateNode transform -n "ctrl" -p "half";\n\tsetAttr ".r" -type "double3" 0 0 30 ;\ncreateNode transform -n "b";\n'
        parts = 'createNode decomposeMatrix -n "parts";\nconnectAttr "ctrl.wm" "parts.imat";\n'
        for size in (1, -1):
            for out, part in (("otx", "tx"), ("osx", "sx"), ("osz", "sz"), ("orx", "rx"), ("oqx", "qx"), ("oshx", "hx")):
                with self.subTest(size=size, out=out):
                    (record,) = self.reading(scene.format(size) + parts + f'connectAttr "parts.{out}" "b.tx";\n').graph()["records"]
                    self.assertNotEqual(record["op"], "opaque", record)
                    self.assertEqual([(source["measure"], source["part"]) for source in record["sources"]], [("place", part)], record)

    def test_a_network_two_records_ask_for_is_made_once_under_the_name_one_gives(self):
        """Bug: a network one record names and another does not was made twice where the
        nameless one came first. Fixed: 2026-12-23"""
        summed = 'createNode addMatrix -n "both";\nconnectAttr "ctrl.wm" "both.i[0]";\nconnectAttr "two.wm" "both.i[1]";\n'
        wires = summed + 'connectAttr "both.o" "c.opm";\n' + self.WHOLLY.replace('"ctrl.wm"', '"both.o"')
        nodes = self.TWO + 'createNode transform -n "c";\n'
        records = self.reading(nodes + wires).graph()["records"]
        self.assertEqual(len(records), 2)
        for order in (records, records[::-1]):
            self.scene = MaText.parse((self.HEAD + nodes).encode())
            self.stood(MaText.parse((self.HEAD + nodes + wires).encode()), "b")
            self.built(*order, up_axis="y", linear_unit="cm", angular_unit="deg")
            self.assertEqual([node.name for node in self.again().nodes.values() if node.type == "addMatrix"], ["both"])

    def test_a_network_keeps_the_name_of_the_node_it_ends_in(self):
        """Bug: one that ends in a blend, or an inverse, of what is itself worked out gave its
        name to the first node made, and was read by a longer one each trip. Fixed: 2026-12-23"""
        first = 'createNode multMatrix -n "one";\nconnectAttr "ctrl.wm" "one.i[0]";\nconnectAttr "two.wm" "one.i[1]";\n'
        for kind, wires in (
            ("blendMatrix", 'connectAttr "one.o" "mix.imat";\nconnectAttr "two.wm" "mix.tgt[0].tmat";\nconnectAttr "ctrl.sx" "mix.tgt[0].wgt";\n'),
            ("inverseMatrix", 'connectAttr "one.o" "mix.imat";\n'),
        ):
            with self.subTest(kind):
                (record,) = self.reading(self.TWO + first + f'createNode {kind} -n "mix";\n' + wires + 'connectAttr "mix.omat" "b.opm";\n').graph()["records"]
                self.scene = MaText.parse((self.HEAD + self.TWO).encode())
                self.built(record, up_axis="y", linear_unit="cm", angular_unit="deg")
                back = self.again()
                self.assertEqual([node.type for node in back.find("mix")], [kind])
                self.assertEqual((record["name"], MaRigReading(MaTextScene(back)).graph()["records"][0]["name"]), ("mix", "mix"))

    def test_a_node_its_offset_parent_matrix_moves_lands_where_it_stands(self):
        """By its own channels only where the rig that moves it from there is built."""
        straight = 'connectAttr "ctrl.wm" "b.opm";\n'
        composed = 'createNode composeMatrix -n "made";\n\tsetAttr ".it" -type "double3" 1 2 3 ;\nconnectAttr "ctrl.tx" "made.uer";\nconnectAttr "made.omat" "b.opm";\n'
        for name, wires, mode, want in (
            ("built", straight, "rig", (0, 0, 0)), ("baked", straight, "bake", (1, 2, 3)),
            ("no word for it", composed, "rig", (1, 2, 3)), ("baked too", composed, "bake", (1, 2, 3)),
        ):  # fmt: skip
            with self.subTest(name):
                reading = self.reading(self.DRIVEN + wires)
                reading.apparatus(mode)
                uid = next(uid for uid, held in reading.nodes.nodes.items() if held.path.endswith("b"))
                self.near(list(reading.nodes.setting(uid, "translate")), want)

    def test_a_turn_wired_to_a_plain_number_is_its_degrees(self):
        turned = 'createNode transform -n "ctrl";\n\tsetAttr ".r" -type "double3" 0 30 0 ;\ncreateNode transform -n "b";\ncreateNode unitConversion -n "c";\n\tsetAttr ".cf" {};\n'
        wired = 'connectAttr "ctrl.ry" "c.i";\nconnectAttr "c.o" "b.{}";\n'
        for factor, into, want in ((57.295779513082323, "tx", 1.0), (2.0, "rx", 2.0), (1.0, "sx", math.pi / 180.0)):
            with self.subTest(into):
                (record,) = self.graph(turned.format(factor) + wired.format(into))["records"]
                self.assertAlmostEqual(record["params"]["scale"], want, 9)
        parts = 'createNode decomposeMatrix -n "d";\nconnectAttr "ctrl.wm" "d.imat";\nconnectAttr "d.ory" "c.i";\nconnectAttr "c.o" "b.tx";\n'
        (record,) = self.graph(turned.format(57.295779513082323) + parts)["records"]
        self.assertAlmostEqual(record["params"]["scale"], 1.0, 9)

    def test_a_driven_key_sets_every_channel_it_is_wired_to(self):
        """Each in its own unit: a conversion between multiplies its values and slopes."""
        keys = 'createNode animCurveUU -n "k";\n\tsetAttr ".tan" 2;\n\tsetAttr ".wgt" no;\n\tsetAttr -s 2 ".ktv[0:1]"  0 1 10 3;\nconnectAttr "ctrl.tx" "k.i";\n'
        wires = "".join(f'connectAttr "k.o" "b.s{axis}";\n' for axis in "xyz")
        half = 'createNode unitConversion -n "c";\n\tsetAttr ".cf" 0.5;\nconnectAttr "k.o" "c.i";\nconnectAttr "c.o" "b.ty";\n'
        graph = self.graph(self.DRIVEN + keys + wires + half)
        held = {record["target"]: [point[1] for point in record["params"]["points"]] for record in graph["records"]}
        self.assertEqual(held, {"/b.scale.x": [1, 3], "/b.scale.y": [1, 3], "/b.scale.z": [1, 3], "/b.translate.y": [0.5, 1.5]})

    def test_math_a_conversion_follows_is_multiplied_by_it(self):
        math_node = 'createNode multDoubleLinear -n "m";\n\tsetAttr ".i2" 3;\ncreateNode unitConversion -n "c";\n\tsetAttr ".cf" 0.5;\n'
        (record,) = self.graph(self.DRIVEN + math_node + 'connectAttr "ctrl.tx" "m.i1";\nconnectAttr "m.o" "c.i";\nconnectAttr "c.o" "b.ty";\n')["records"]
        self.assertEqual((record["op"], record["params"]["scale"]), ("linear", 1.5))

    def test_a_node_the_graph_has_no_word_for_is_said(self):
        """Whatever its type: what sets a channel is found from the channel, not from a list."""
        for kind, into, out, plug in (
            ("gammaCorrect", "vx", "ox", "ty"), ("frameCache", "vt", "v", "ty"), ("pointOnCurveInfo", "pr", "p", "t"), ("composeMatrix", "uer", "omat", "opm"),
        ):  # fmt: skip
            with self.subTest(kind):
                graph = self.graph(self.DRIVEN + f'createNode {kind} -n "n";\nconnectAttr "ctrl.tx" "n.{into}";\nconnectAttr "n.{out}" "b.{plug}";\n')
                self.assertEqual(self.said(graph), [("opaque", {"ids": ["/b"]})])
                self.assertEqual(graph["source"]["census"], {kind: 1})
        shaded = 'createNode transform -n "ball";\ncreateNode mesh -n "ballShape" -p "ball";\n\tsetAttr -s 3 ".vt[0:2]"  0 0 0  1 0 0  0 1 0;\n\tsetAttr -s 3 ".ed[0:2]"  0 1 0  1 2 0  2 0 0;\n\tsetAttr -s 1 -ch 3 ".fc[0]" -type "polyFaces" f 3 0 1 2 ;\n'
        shaded += 'createNode standardSurface -n "skin";\ncreateNode shadingEngine -n "skinSG";\nconnectAttr "skin.oc" "skinSG.ss";\nconnectAttr "ballShape.iog" "skinSG.dsm" -na;\ncreateNode frameCache -n "n";\nconnectAttr "ctrl.tx" "n.vt";\nconnectAttr "n.v" "skin.sr";\n'
        self.assertEqual(self.said(self.graph(self.DRIVEN + shaded)), [("opaque", {"ids": ["/skin"]})])
        keyed = 'createNode animCurveTL -n "k";\n\tsetAttr -s 2 ".ktv[0:1]"  1 0 10 3;\nconnectAttr "k.o" "b.ty";\n'
        self.assertEqual(self.graph(self.DRIVEN + keyed)["records"], [])

    def test_a_link_that_only_names_a_node_moves_nothing(self):
        """A bone names the shape it is drawn by, hair the skin it grows from: no rig drives those."""
        named = 'addAttr -s false -ci true -sn "drawnBy" -ln "drawnBy" -at "message";\n\taddAttr -s false -ci true -m -sn "kin" -ln "kin" -at "message";\n'
        named += '\taddAttr -ci true -sn "both" -ln "both" -at "compound" -nc 2;\n\taddAttr -ci true -sn "who" -ln "who" -at "message" -p "both";\n\taddAttr -ci true -k true -sn "much" -ln "much" -at "double" -p "both";\n'
        named += 'createNode mesh -n "ring";\ncreateNode network -n "net";\n'
        for source, into in (("ring.msg", "b.drawnBy"), ("ctrl.msg", "b.kin[0]"), ("net.msg", "b.kin[1]"), ("net.msg", "b.both.who")):
            named += f'connectAttr "{source}" "{into}";\n'
        self.assertEqual(self.graph(self.DRIVEN + "\t" + named)["records"], [])

    def test_how_much_of_a_constraint_a_node_takes_is_the_constraints_to_say(self):
        """Maya keeps it on the node itself, which so reads a number of its own through the mix."""
        mixed = 'addAttr -s false -ci true -k true -sn "blendPoint1" -ln "blendPoint1" -dv 1 -min 0 -max 1 -at "double";\n\tsetAttr -k on ".blendPoint1" 0.25;\n'
        mixed += 'createNode pointConstraint -n "con" -p "b";\n\taddAttr -ci true -k true -sn "w0" -ln "ctrlW0" -dv 1 -min 0 -at "double";\n\tsetAttr -k on ".w0";\n'
        mixed += 'createNode animCurveTL -n "k";\n\tsetAttr -s 2 ".ktv[0:1]"  1 0 10 3;\ncreateNode pairBlend -n "mix";\n'
        for source, into in (
            ("ctrl.t", "con.tg[0].tt"), ("ctrl.pm", "con.tg[0].tpm"), ("con.w0", "con.tg[0].tw"), ("b.pim", "con.cpim"), ("k.o", "mix.itx1"),
            ("con.ctx", "mix.itx2"), ("con.cty", "mix.ity2"), ("con.ctz", "mix.itz2"), ("b.blendPoint1", "mix.w"), ("b.ro", "mix.ro"), ("mix.otx", "b.tx"), ("mix.oty", "b.ty"), ("mix.otz", "b.tz"),
        ):  # fmt: skip
            mixed += f'connectAttr "{source}" "{into}";\n'
        (record,) = self.graph(self.DRIVEN + "\t" + mixed)["records"]
        self.assertEqual((record["op"], record["params"]["blend"]), ("blend", 0.25))

    def test_points_off_one_node_are_each_their_own(self):
        far = 'createNode transform -n "far";\n\tsetAttr ".t" -type "double3" 10 0 0 ;\n'
        for at, plug in ((4, "tx"), (-20, "ty")):
            name = f"d{plug}"
            far += f'createNode distanceBetween -n "{name}";\n\tsetAttr ".p1" -type "double3" {at} 0 0 ;\nconnectAttr "ctrl.wm" "{name}.im1";\nconnectAttr "far.wm" "{name}.im2";\nconnectAttr "{name}.d" "b.{plug}";\n'
        graph = self.graph(self.DRIVEN + far)
        place = {record["target"]["id"]: record["params"]["constants"][0][12] for record in graph["records"] if record["op"] == "matrix"}
        read = {record["target"]: place[record["sources"][0]["id"]] for record in graph["records"] if record["op"] == "linear"}
        self.assertEqual(read, {"/b.translate.x": 4, "/b.translate.y": -20})

    #: What a setting of a math node may be, and the matrix each reads that reads one.
    SET = {"operation": 7, "axis": 6, "rotateOrder": 6}
    MATRIX = {**MaFunctions.MOVED, **MaFunctions.TAKEN, "determinant": "input", "vectorProduct": "matrix"}

    def math_node(self, kind, settings, attr):
        """A scene whose ``b`` *attr* of a node of type *kind* drives, each of its inputs driven
        by a number of ``ctrl``'s."""
        rows, array = MaNodeTypes.get().rows(kind), MaFunctions.places(kind, attr)
        rule = MaFunctions.given(kind, attr, settings, (0, 1, 3) if array else ())
        if rule is None:
            return None
        plugs = [read for read in rule[1].values() if isinstance(read, str)]
        body = 'createNode transform -n "ctrl";\n\tsetAttr ".t" -type "double3" 1 2 3 ;\n\tsetAttr ".r" -type "double3" 20 -35 50 ;\n'
        body += "".join(f'\taddAttr -k true -sn "v{k}" -ln "v{k}" -at "double";\n\tsetAttr ".v{k}" {0.4 + 0.37 * k * (-1) ** k:g};\n' for k in range(len(plugs)))
        body += f'createNode transform -n "b";\ncreateNode {kind} -n "n";\n'
        body += "".join(f'\tsetAttr ".{name}" {value};\n' for name, value in zip(MaFunctions.SETTINGS.get(kind, ()), settings))
        for k, plug in enumerate(plugs):
            body += f'connectAttr "ctrl.{"r" + "xyz"[k % 3] if rows.get(plug, ("", ""))[1] == "angle" else f"v{k}"}" "n.{plug}";\n'
        if kind in self.MATRIX and len(plugs) < len(rule[1]):
            body += f'connectAttr "ctrl.wm" "n.{self.MATRIX[kind]}";\n'
        return body + f'connectAttr "n.{attr}" "b.{"rx" if rows[attr][1] == "angle" else "ty"}";\n'

    def test_every_math_node_is_said_as_it_plays(self):
        """Bug: Maya's newer math nodes and its products of vectors had no reader, so a rig
        with one arrived baked. Fixed: 2026-12-23"""
        for kind in MaFunctions.KINDS:
            for settings in itertools.product(*(range(self.SET.get(name, 2)) for name in MaFunctions.SETTINGS.get(kind, ()))):
                for attr in MaFunctions.outputs(kind):
                    body = self.math_node(kind, settings, attr)
                    if body is None:
                        continue
                    with self.subTest(kind=kind, settings=settings, attr=attr):
                        reading = self.reading(body)
                        said = [record for record in reading.graph()["records"] if record["op"] != "matrix"]
                        ev = reading.scene.values
                        if not said:  # a number nothing moves, which the channel holds, wherever the control goes
                            self.assertNotRegex(body, r'connectAttr "ctrl\.[rv]')
                            moved = self.reading(body.replace(" 1 2 3 ;", " 4 -5 7 ;").replace(" 20 -35 50 ;", " -70 15 10 ;")).scene
                            self.assertEqual((reading.graph()["source"]["inert"], moved.values.number(moved.named("b")[0], "translateY")), ({kind: ["n"]}, ev.number(reading.scene.named("b")[0], "translateY")))
                            continue
                        self.assertEqual([record["op"] in ("linear", "expr") for record in said], [True], said)
                        node, b = reading.scene.named("ctrl")[0], reading.scene.named("b")[0]
                        whole = ev.matrix(node, "worldMatrix")
                        size, shear, turn, move = MaMatrix.parts(whole)
                        parts = {"t": move, "s": size, "h": shear, "q": MaMatrix.quaternion(turn), "r": [math.degrees(v) for v in MaMatrix.euler(turn)]}
                        held = {}
                        for source in said[0]["sources"]:
                            if "plug" in source:
                                name = source["plug"].partition(".")[2].replace("rotate.", "r")
                                value = ev.number(node, {"rx": "rotateX", "ry": "rotateY", "rz": "rotateZ"}.get(name, name))
                                held[source["role"]] = math.degrees(value) if name[0] == "r" else value
                            elif source["part"][0] == "m":
                                held[source["role"]] = whole[4 * "xyz".index(source["part"][1]) + "xyz".index(source["part"][2])]
                            else:
                                held[source["role"]] = parts[source["part"][0]]["xyzw".index(source["part"][1])]
                        params = said[0]["params"]
                        got = RigExpr.value(params["expr"], held) if "expr" in params else held["a"] * params["scale"] + params["offset"]
                        plug = said[0]["target"].partition(".")[2]
                        want = math.degrees(ev.number(b, "rotateX")) if plug == "rotate.x" else ev.number(b, "translateY")
                        self.assertAlmostEqual(got, want, 6)

    def test_a_number_turns_a_sine_as_maya_converts_it(self):
        """Bug: a plain number wired into an angle was turned into radians twice, so a custom
        attribute that drives a sine gave next to nothing. Fixed: 2026-12-23"""
        number = 'createNode transform -n "ctrl";\n\taddAttr -k true -sn "v" -ln "v" -at "double";\n\tsetAttr ".v" 30;\ncreateNode transform -n "b";\n'
        for kind, wires, factor, said in (
            ("sin", ("ctrl.v u.i", "u.o n.input", "n.output b.ty"), math.pi / 180.0, "sin(a * 0.017453292519943295)"),
            ("sin", ("ctrl.v u.i", "u.o n.input", "n.output b.ty"), 1.0, "sin(a)"),
            ("atan", ("ctrl.v n.input", "n.output u.i", "u.o b.ty"), 180.0 / math.pi, "atan(a) * 57.29577951308232"),
            ("atan", ("ctrl.v n.input", "n.output u.i", "u.o b.ty"), 1.0, "atan(a)"),
            ("atan", ("ctrl.v n.input", "n.output b.rx"), 1.0, "atan(a) * 57.29577951308232"),
        ):
            with self.subTest(kind=kind, wires=wires, factor=factor):
                body = f'{number}createNode {kind} -n "n";\ncreateNode unitConversion -n "u";\n\tsetAttr ".cf" {factor!r};\n'
                reading = self.reading(body + "".join('connectAttr "{}" "{}";\n'.format(*wire.split()) for wire in wires))
                (record,) = reading.graph()["records"]
                self.assertEqual(record["params"], {"expr": said})
                driven = reading.scene.named("b")[0]
                plays = math.degrees(reading.scene.values.number(driven, "rotateX")) if wires[-1].endswith("rx") else reading.scene.values.number(driven, "translateY")
                self.assertAlmostEqual(RigExpr.value(said, {"a": 30.0}), plays, 9)

    def test_a_network_that_comes_round_to_itself_costs_no_other(self):
        ring = "".join(f'createNode plusMinusAverage -n "{name}";\n' for name in ("p", "q"))
        ring += 'connectAttr "p.o1" "q.i1[0]";\nconnectAttr "q.o1" "p.i1[0]";\nconnectAttr "p.o1" "b.tx";\ncreateNode transform -n "good";\nconnectAttr "ctrl.ty" "good.ty";\n'
        said = self.said(self.graph(self.DRIVEN + ring))
        self.assertIn(("linear", "/good.translate.y"), said)
        self.assertIn(("opaque", {"ids": ["/b"]}), said)

    def test_slopes_of_a_turn_are_told_in_its_own_unit(self):
        for channel in ("translate.x", "rotate.x"):
            with self.subTest(channel):
                self.setUp()
                self.node("ctrl")
                self.node("b")
                record = self.record(
                    "channel/curve", f"/b.{channel}", [{"plug": "/ctrl.translate.x", "role": "a"}],
                    points=[[0.0, 0.0, 45.0, 45.0], [10.0, 90.0, 0.0, 0.0]], interp="bezier",
                )  # fmt: skip
                self.built(record, linear_unit="cm", angular_unit="deg")
                back = MaRigReading(MaTextScene(self.again())).graph()["records"][0]
                self.near([v for point in back["params"]["points"] for v in point], [0, 0, 45, 45, 10, 90, 0, 0])

    def test_a_driven_key_stands_where_a_person_typed_it(self):
        """An app of single precision holds 0.04 m as 0.0399999991: 4 cm, as a key over time comes."""
        self.node("ctrl")
        self.node("b", r=(10, 0, 0))
        points = [[-0.029999999329447746, -0.6981316804885864], [0.0, 0.1745329201221466], [0.03999999910593033, 1.3962633609771729]]
        self.built(self.record("channel/curve", "/b.rotate.x", [{"plug": "/ctrl.translate.x", "role": "a"}], points=points, interp="linear"))
        curve = next(node for node in self.scene.nodes.values() if node.type == "animCurveUA")
        held = MaEval(self.scene).run(curve, "keyTimeValue", 2)
        self.assertEqual([v for _at, pair in sorted(held.items()) for v in pair], [-3.0, -40.0, 0.0, 10.0, 4.0, 80.0])

    def test_an_ik_with_no_pole_bends_as_it_did_under_a_turned_parent(self):
        for turn in ((90, 0, 0), (0, 0, 90), (-90, 30, 0)):
            with self.subTest(turn):
                self.setUp()
                rig = self.node("rig", r=turn)
                first = self.node("j0", rig, "joint")
                middle = self.node("j1", first, "joint", t=(5, 2, 0))
                self.node("j2", middle, "joint", t=(5, -2, 0))
                self.node("goal", rig, t=(10, 0, 0))
                chain = {"chain": ["/rig/j0", "/rig/j0/j1", "/rig/j0/j1/j2"], "channels": ["rotate"]}
                self.built(self.record("transform/ik", chain, [{"role": "goal", "id": "/rig/goal"}], solver="rotate_plane"), linear_unit="cm", angular_unit="deg")


if __name__ == "__main__":
    unittest.main()

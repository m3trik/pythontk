# coding=utf-8
"""A setting of a constraint that plays: said as it plays, moot there, or the constraint is refused by its name.

``fixtures/ma_constraint_settings`` (Maya 2025) plays the offset of each kind of constraint, by keys, by
a wire and by a driven key: objects and joints, one space and two, beneath what turns and is sized, off
a joint and off what is mirrored, with a rotate axis. ``ma_constraint_settings_left`` plays each setting
no other app holds so, each small or between the frames a check looks at. ``ma_constraint_ways`` plays
what an aim goes by: its axis, its up, the way up itself. Bug, fixed 2026-12-30: a record said an offset
or a way as it stood at the save, and what played was lost, unsaid where it was little.
"""

import gzip
import json
import math
import os
import unittest

from pythontk import MaEval, MaRigBuilder, MaText, RigGraph, RigLanding
from pythontk.core_utils.engines.rig_graph.rig_ops import RigOp
from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def held(name):
    with gzip.open(os.path.join(HERE, f"{name}.ma.gz"), "rb") as packed:
        return packed.read()


def graph(said):
    text = MaText.parse(said) if isinstance(said, bytes) else said
    return RigGraph.from_dict(MaRigReading(MaTextScene(text, MaEval(text))).graph())


def by_name(told):
    """``{the constraint a record was read from: the record}``."""
    return {name.rpartition("|")[2]: record for record in told.records for name in (item.partition(":")[2] for item in record.provenance)}


def settings(record):
    """Each number the offsets of *record*, and the ways it aims by, hold."""
    said, up = record.params, record.params.get("up_ref") or {}
    offsets = [value for each in (said.get("offset"), *(source.get("offset") for source in record.sources)) for word in ("translate", "rotate", "scale") for value in (each or {}).get(word, ())]
    return [*offsets, *(value for way in (said.get("aim_axis"), said.get("up_axis"), up.get("vector"), up.get("axis")) for value in way or ())]


class _Played:
    """What holds of a scene whose every constraint plays a setting that has a live form."""

    #: The scene, how many constraints it has, and the nodes whose own keys go with what mixes them.
    NAME, COUNT, MIXED = "", 0, ()

    @classmethod
    def setUpClass(cls):
        cls.said = held(cls.NAME)
        cls.graph = graph(cls.said)
        cls.by = by_name(cls.graph)
        with gzip.open(os.path.join(HERE, f"{cls.NAME}.json.gz"), "rt", encoding="utf-8") as packed:
            cls.truth = json.load(packed)

    def test_every_node_plays_where_maya_puts_it(self):
        text = MaText.parse(self.said)
        values = MaEval(text)
        for frame, nodes in self.truth.items():
            if frame == "moved":
                continue
            values.go(float(frame))
            for name, want in nodes.items():
                with self.subTest(frame=frame, node=name):
                    got = values.world(text.find(name)[0])
                    self.assertLess(RigVerify.worst(abs(a - b) for a, b in zip(got, want)), 1e-3)

    def test_each_is_said_as_it_plays(self):
        self.assertEqual((self.graph.problems(), [record.label for record in self.graph.records if record.shape == "opaque"]), ([], []))
        constraints = [name for name, record in self.by.items() if record.op in ("blend", "aim")]
        self.assertEqual((len(constraints), [name for name in constraints if not any(map(RigOp.moving, settings(self.by[name])))]), (self.COUNT, []))

    def test_made_again_it_plays_the_same_by_the_same_keys(self):
        text = MaText.parse(self.said)
        text.drop(*(node.id for node in text.nodes.values() if text.is_a(node, "constraint")))
        stands = RigLanding(None, landed={record.target["id"]: {} for record in self.graph.records if record.op in ("blend", "aim")})  # they stand anywhere by now
        made = MaRigBuilder(text).build(self.graph.to_dict(), [node for node in text.nodes.values() if text.is_a(node, "transform")], stands)
        self.assertEqual((made["baked"], [entry["detail"] for entry in made["report"] if entry["severity"] == "error"]), ([], []))
        values = MaEval(text)
        for frame in ("1", "9", "24"):
            values.go(float(frame))
            for name, want in self.truth[frame].items():
                if name in self.MIXED:
                    continue  # its own keys went with what mixed them
                with self.subTest(frame=frame, node=name):
                    self.assertLess(RigVerify.worst(abs(a - b) for a, b in zip(values.world(text.find(name)[0]), want)), 1e-3)
        again = by_name(graph(text))
        self.assertEqual({name for name in self.by if self.by[name].op in ("blend", "aim")} - {name for name, record in again.items() if record.op in ("blend", "aim") and any(map(RigOp.moving, settings(record)))}, set())


class TestOffsets(_Played, unittest.TestCase):
    NAME, COUNT, MIXED = "ma_constraint_settings", 31, ("pointMixed",)

    def test_keys_are_its_own_and_a_wire_the_plug_it_comes_from(self):
        """One that something else reads, or that two targets share, is a plug of the constraint."""
        (keyed,) = [value for value in settings(self.by["rk"]) if RigOp.is_keyed(value) and value["keys"]["values"][1] == 40.0]
        self.assertEqual(keyed["keys"]["times"], [1.0, 9.0, 24.0])
        self.assertIn({"plug": "/ctl.translate.x"}, settings(self.by["pw"]))
        self.assertIn({"plug": "/pointKeyed/pk.offsetY"}, settings(self.by["pk"]))
        shared = [source["offset"]["translate"][1] for source in self.by["p2"].sources]
        self.assertEqual(shared, [{"plug": "/pointTwo/p2.offsetY"}] * 2)

    def test_a_rotate_axis_is_said_beside_what_plays(self):
        """A turn past it that stands still, or that of the axes it plays along: never folded into the keys."""
        (space,) = self.by["xt"].sources
        self.assertEqual([round(v, 6) for v in space["offset"]["past"]], [20.0, 0.0, 0.0])
        self.assertEqual([round(v, 6) for v in self.by["xa"].params["offset"]["past"]], [0.0, 0.0, 30.0])


class TestWays(_Played, unittest.TestCase):
    NAME, COUNT, MIXED = "ma_constraint_ways", 22, ("inParts", "jp1", "jp2", "jp3")

    def test_a_way_is_told_before_the_rotate_axis_that_the_offset_says(self):
        told = self.by["axesAimsC"].params
        self.assertTrue(RigOp.is_keyed(told["aim_axis"][1]))
        self.assertEqual([round(v, 6) for v in told["offset"]["past"]], [20.0, 0.0, 35.0])

    def test_each_way_is_its_own(self):
        told = self.by["wiredUpsC"].params
        self.assertEqual(told["up_ref"]["vector"][2], {"plug": "/ctl.lean"})
        self.assertTrue(RigOp.is_plug(told["up_axis"][0]))
        self.assertIn({"plug": "/wholes/wholesC.worldUpVectorZ"}, settings(self.by["wholesC"]))  # something else reads it


class TestLeft(unittest.TestCase):
    WHY = {"upKindsC": "worldUpType", "mixesC": "interpType", "restsC": "restTranslate"}

    @classmethod
    def setUpClass(cls):
        cls.said = held("ma_constraint_settings_left")
        cls.by = by_name(graph(cls.said))

    def test_one_no_record_says_refuses_its_constraint_by_name(self):
        for name, setting in self.WHY.items():
            with self.subTest(name):
                self.assertEqual((self.by[name].shape, self.by[name].params.get("why")), ("opaque", f"a key or a wire plays its {setting}"))
                self.assertIn(setting, self.by[name].label)
        self.assertIn("plays its offset, of legPole", self.by["legIk"].params.get("why", ""))

    def test_one_that_plays_a_little_is_said(self):
        for name in ("aimsC", "upsC", "worldUpsC", "inPartsC", "unevensC"):
            with self.subTest(name):
                self.assertTrue(any(map(RigOp.moving, settings(self.by[name]))), self.by[name].params)

    def test_one_that_moves_nothing_there_costs_nothing(self):
        for name in ("restsIdleC", "upsIdleC"):
            with self.subTest(name):
                self.assertNotEqual(self.by[name].shape, "opaque")


class TestEverySetting(unittest.TestCase):
    """Each number of each kind of constraint, a wire put into it: the record says that wire, or the
    constraint is refused and the setting named. None is passed over."""

    #: One of each kind in the scene, which takes its one target whole.
    KINDS = {"pw": "pointConstraint", "ow": "orientConstraint", "rk": "parentConstraint", "sk": "scaleConstraint", "ak": "aimConstraint"}
    #: What moves its node nowhere: where it leaves one that it never lets go of.
    MOOT = MaRigReading.LEFT

    def test_each_is_said_or_named(self):
        said, seen = held("ma_constraint_settings"), 0
        plain = MaText.parse(said)
        scene = MaTextScene(plain, MaEval(plain))
        for name, kind in self.KINDS.items():
            node = plain.find(name)[0]
            self.assertEqual(scene.type(node), kind)
            for setting in MaRigReading.SETTINGS:
                at = f"target[0].{setting}" if setting.startswith("target") else setting
                if not scene.declared(node, at):
                    continue
                numbered = isinstance(scene.get(node, at), (list, tuple))
                plug = f"{at}X" if numbered else at
                with self.subTest(kind=kind, setting=setting):
                    text = MaText.parse(said)
                    text.connect((text.find("ctl")[0].id, "visibility"), (text.find(name)[0].id, plug))
                    told = graph(text)
                    record, seen = by_name(told)[name], seen + 1
                    if record.shape == "opaque":
                        self.assertIn(setting, record.params["why"])
                    elif setting not in self.MOOT:
                        read = {source["plug"] for each in told.records if {"plug": each.target} in settings(record) for source in each.sources}  # past a unit
                        self.assertTrue({"plug": "/ctl.visibility"} in settings(record) or read == {"/ctl.visibility"}, settings(record))
        self.assertGreater(seen, 20)

    def test_a_straight_wire_of_another_unit_is_its_own_record(self):
        """Into a weight as into an offset. Bug, fixed 2026-12-30: the setting said its own plug, which nothing set."""
        said = held("ma_constraint_settings")
        for plug, source, scale in (("pw.g1W0", "rotateX", math.pi / 180.0), ("pw.offsetX", "rotateX", math.pi / 180.0), ("ow.offsetX", "translateZ", 180.0 / math.pi)):
            with self.subTest(plug):
                text, (name, attr) = MaText.parse(said), plug.split(".")
                text.connect((text.find("ctl")[0].id, source), (text.find(name)[0].id, attr))
                (record,) = [record for record in graph(text).records if str(record.target).endswith(plug)]
                self.assertEqual((record.op, record.sources[0]["plug"]), ("linear", f"/ctl.{source[:-1]}.{source[-1].lower()}"))
                self.assertAlmostEqual(record.params["scale"], scale)

    def test_what_no_reader_knows_is_said_to_set_it(self):
        text = MaText.parse(held("ma_constraint_settings"))
        by = text.make("noise", "odd")
        text.connect((text.find("ctl")[0].id, "translateX"), (by.id, "threshold"))
        for plug in ("pw.g1W0", "aw.offsetX"):
            text.connect((by.id, "outAlpha"), (text.find(plug.split(".")[0])[0].id, plug.split(".")[1]))
        odd = [record for record in graph(text).records if record.shape == "opaque"]
        self.assertEqual({record.target for record in odd}, {"/pointWired/pw.g1W0", "/aimWired/aw.offsetX"})


if __name__ == "__main__":
    unittest.main()

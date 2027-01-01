# !/usr/bin/python
# coding=utf-8
"""What a builder's records change of a ``.ma``, taken back one at a time (``MaHistory``): the
rest of the file, and what other records made, stay as they are."""

import unittest
from collections import Counter
from unittest import mock

from test_ma_rigging import _Case

from pythontk import Containment, MaRigBuilder, MaText
from pythontk.core_utils.engines.rig_graph.rig_transfer import RigTransfer
from pythontk.file_utils.ma_file.ma_history import MaHistory


class _Told(_Case):
    def lines(self):
        return Counter("\n".join(self.scene.stated()).splitlines())

    def same(self, before):
        after = self.lines()
        self.assertEqual((after - before, before - after), (Counter(), Counter()))


class TestHistory(_Told):
    """The record of changes alone, with no rig."""

    def setUp(self):
        super().setUp()
        self.arm, self.hand = self.node("arm"), self.node("hand", t=(1, 2, 3))
        self.key(self.arm, "tx", (1, 0), (10, 5))
        self.history = self.scene.history

    def test_each_change_is_taken_back(self):
        """Whatever a method of the text changes, its undo leaves the file line for line, and
        in its order, as it was."""
        shape = self.scene.make("locator", "handShape", self.hand, 'rename -uid "1234"')
        keys = self.scene.find("arm_tx")[0]
        self.scene.wire(self.hand, "tx", shape, "lpx")
        self.scene.give(self.hand, "worn", 1.0)
        changes = {
            "a number": lambda: self.scene.put(self.arm, "ty", 5.0),
            "a number again": lambda: self.scene.put(self.hand, "t", 7, 8, 9, kind="double3"),
            "an attribute": lambda: self.scene.give(self.arm, "grip", 2.0),
            "an attribute taken off": lambda: (self.scene.give(self.arm, "grip", 2.0), self.scene.forget(self.arm, "grip")),
            "an attribute it had, taken off": lambda: self.scene.forget(self.hand, "worn"),
            "a flag": lambda: self.scene.say(self.arm, 'setAttr -k off ".tx"'),
            "a run": lambda: self.scene.run(keys, "ktv[]", ["1", "0", "2", "9"], 2),
            "a node": lambda: self.scene.wire(self.scene.make("multiplyDivide", "twice"), "ox", self.arm, "ty"),
            "a wire": lambda: self.scene.wire(self.hand, "tx", self.arm, "tz"),
            "a wire cut": lambda: self.scene.unwire([(self.arm, "translateX")]),
            "a node dropped": lambda: self.scene.drop(shape.id),
            "keys dropped": lambda: self.scene.drop(keys.id),
            "all beneath one dropped": lambda: self.scene.drop(self.hand.id),
            "a type": lambda: self.scene.retype(self.hand, "ikHandle"),
            "a name": lambda: self.scene.rename(self.arm, "leg"),
            "one more parent": lambda: self.scene.hang(shape, self.arm),
        }
        before = list(self.scene.stated())
        for what, change in changes.items():
            with self.subTest(what):
                with self.history.of("one"):
                    change()
                self.assertTrue(self.history._of, "nothing was told")
                self.assertEqual(self.history.take_back("one"), [])
                self.assertEqual(list(self.scene.stated()), before)
                self.assertEqual([uid for uid in self.arm.sources.values()], [(keys.id, "output")])

    def test_one_that_restates_what_another_did_is_taken_back_in_either_order(self):
        """Two records state one node: whichever goes first, the other's stays, and with both
        gone it is the node it was."""
        before = self.lines()
        for first, then in (("one", "two"), ("two", "one")):
            with self.subTest(first=first):
                with self.history.of("one"):
                    self.scene.put(self.hand, "t", 5, 5, 5, kind="double3")
                    self.scene.give(self.hand, "grip", 1.0)
                    self.scene.unwire([(self.arm, "translateX")])
                with self.history.of("two"):
                    self.scene.put(self.hand, "ro", 2)
                    self.scene.wire(self.hand, "ty", self.arm, "tx")
                self.history.take_back(first)
                self.assertEqual((self.hand.values["translateX"], "rotateOrder" in self.hand.values, "grip" in self.hand.added), (1.0, True, False) if first == "one" else (5.0, False, True))
                fed = {plug: self.scene.nodes[uid].name for plug, (uid, _out) in self.arm.sources.items()}
                self.assertEqual(fed, {"translateX": "hand"} if first == "one" else {})
                self.history.take_back(then)
                self.same(before)

    def test_what_one_set_that_another_set_after_stays_as_set_after(self):
        with self.history.of("one"):
            self.scene.put(self.hand, "ro", 1)
        with self.history.of("two"):
            self.scene.put(self.hand, "ro", 2)
        self.history.take_back("one")
        self.assertEqual([line.strip() for line in self.hand.text if ".ro" in line], ['setAttr ".ro" 2;'])
        self.history.take_back("two")
        self.assertEqual([line for line in self.hand.text if ".ro" in line], [])

    def test_a_part_two_read_stays_while_one_does(self):
        def made():
            with self.history.of("part"):
                half = self.scene.make("multiplyDivide", "half")
            return half

        before = self.lines()
        with self.history.of("one"):
            half = made()
            self.history.hold("part")
            self.scene.wire(half, "ox", self.arm, "ty")
        with self.history.of("two"):
            self.history.hold("part")
            self.scene.wire(half, "oy", self.arm, "tz")
        self.history.take_back("one")
        self.assertEqual((self.scene.find("half"), sorted(self.arm.sources)), ([half], ["translateX", "translateZ"]))
        self.history.take_back("two")
        self.same(before)

    def test_what_was_begun_goes_alone(self):
        with self.history.of("one"):
            self.scene.put(self.arm, "ty", 1.0)
            before = self.history.mark()
            self.scene.put(self.arm, "ty", 2.0)
            self.scene.make("multiplyDivide", "half")
            self.history.back(before)
            self.assertEqual((self.arm.values["translateY"], self.scene.find("half")), (1.0, []))
            self.scene.put(self.arm, "ty", 3.0)
        self.history.take_back("one")
        self.assertEqual(self.arm.values.get("translateY"), 0.0)

    def test_what_cannot_be_put_back_is_named(self):
        """Each way a node is put back made to fail: it is told by the node's name, and what
        can be put back is."""
        fails = {
            "drop": (lambda: self.scene.make("multiplyDivide", "half"), "half"),
            "restore": (lambda: self.scene.drop(self.scene.find("arm_tx")[0].id), "arm_tx"),
            "rename": (lambda: self.scene.rename(self.arm, "leg"), "leg"),
            "cut": (lambda: self.scene.wire(self.hand, "tx", self.arm, "ty"), "arm"),
        }
        for method, (change, named) in fails.items():
            with self.subTest(method):
                self.setUp()
                with self.history.of("one"):
                    self.scene.put(self.hand, "ro", 3)
                    change()
                real = getattr(MaText, method)

                def fail(scene, first, *more, real=real, named=named, method=method):
                    if method == "cut" and first or method != "cut" and (scene.nodes.get(first) if isinstance(first, int) else first) not in (None, self.hand, self.arm if named == "arm_tx" else None):
                        raise RuntimeError("no")
                    return real(scene, first, *more)

                with mock.patch.object(MaText, method, fail):
                    told = self.history.take_back("one")
                self.assertIn(f"{named}: RuntimeError: no", told)
                self.assertNotIn("rotateOrder", self.hand.values)

    def test_a_wire_whose_source_is_gone_is_named(self):
        keys = self.scene.find("arm_tx")[0]
        with self.history.of("one"):
            self.scene.unwire([(self.arm, "translateX")])
        with self.history.of(None):  # by a hand nothing hears
            self.scene.drop(keys.id)
        self.assertEqual(self.history.take_back("one"), ["arm.tx: what fed it is gone"])


class TestRecords(_Told):
    """What the builder's records take back, where each was wrong."""

    def test_a_record_that_restates_no_joint_asks_nothing_of_the_others(self):
        """Bug, fixed 2026-12-30: each record built asked of all built before it what they had changed, to build again
        those that read a joint it had restated, where it had restated none: a fifth of the write of a scene of 99 rigs."""
        self.scene.give(self.node("ctl"), "dial", 0.5)
        names = [f"n{i}" for i in range(6)]
        for name in names:
            self.scene.give(self.node(name), "grip", 0.0)
        with mock.patch.object(MaHistory, "changed", autospec=True, side_effect=MaHistory.changed) as changed:
            said = self.building(*(self.record("channel/expr", f"/{name}.grip", [{"role": "a", "plug": "/ctl.dial"}], name=name, expr=f"a + {i}") for i, name in enumerate(names)))
        self.assertEqual((said["built"], changed.call_count), (names, 0))

    def test_an_expression_begun_as_nodes_leaves_the_nodes_another_reads(self):
        """Bug, fixed 2026-12-23: math no node ends in is begun as nodes, given up and said by
        one expression; given up with it were the nodes another record had made of the same
        math, and what those drove stood still."""
        self.scene.give(self.node("ctl"), "dial", 0.5)
        for name in ("one", "two"):
            self.scene.give(self.node(name), "grip", 0.0)
        sources = [{"role": "a", "plug": "/ctl.translate.y"}, {"role": "b", "plug": "/ctl.dial"}]
        said = self.building(
            self.record("channel/expr", "/one.grip", sources, name="one", expr="lerp(a, 2.0, b)"),
            self.record("channel/expr", "/two.grip", sources, name="two", expr="lerp(a, 2.0, b) + exp(a)"),
        )
        self.assertEqual(said["built"], ["one", "two"], said["report"])
        fed = {name: self.scene.nodes[self.scene.find(name)[0].sources.get("grip", (0, ""))[0]].type if "grip" in self.scene.find(name)[0].sources else None for name in ("one", "two")}
        self.assertEqual(fed, {"one": "blendTwoAttr", "two": "expression"})

    def test_a_node_two_rigs_change_keeps_what_the_other_did(self):
        """Bug, fixed 2026-12-23: a record put a node it had restated back as it had found it,
        whole, so an attribute another rig had given the node since was gone from the file
        with its wire still there, which Maya refuses."""
        self.node("hand", t=(0, 0, 0))
        held = self.node("held", t=(5, 0, 0))
        over = self.record("transform/matrix", {"id": "/held", "channels": ["offset_parent"]}, [{"role": "a", "id": "/hand"}], "one", expr="a")
        dial = self.record("channel/linear", "/held.dial", [{"role": "a", "plug": "/hand.translate.x"}], "two", scale=2.0, offset=0.0)
        before = self.lines()
        self.assertEqual(self.building(over, dial)["built"], ["one", "two"])
        self.builder.remove("one")
        self.assertEqual(("dial" in held.added, "dial" in held.sources, held.sources.get("offsetParentMatrix")), (True, True, None))
        self.builder.remove("two")
        self.same(before)

    def test_an_attribute_two_read_stays_while_one_does(self):
        self.node("ctl")
        for name in ("one", "two"):
            self.scene.give(self.node(name), "grip", 0.0)
        before = self.lines()
        records = [self.record("channel/linear", f"/{name}.grip", [{"role": "a", "plug": "/ctl.dial"}], name, scale=1.0, offset=0.0) for name in ("one", "two")]
        self.assertEqual(self.building(*records)["built"], ["one", "two"])
        self.builder.remove("one")
        ctl = self.scene.find("ctl")[0]
        self.assertEqual(("dial" in ctl.added, self.scene.find("two")[0].sources), (True, {"grip": (ctl.id, "dial")}))
        self.builder.remove("two")
        self.same(before)

    def test_a_network_two_read_keeps_what_feeds_it_while_one_does(self):
        """Bug, fixed 2026-12-24: of a sum two rigs read, the wires into it were the one's that
        came first: with that one taken back the other's read nothing."""
        for name in ("one", "two", "parted", "switched"):
            self.node(name)
        self.scene.give(self.node("ctrl"), "mix", 0.5)
        before = self.lines()
        sources = [{"id": "/one", "role": "a"}, {"id": "/two", "role": "c"}, {"plug": "/ctrl.mix", "role": "b"}]
        records = [
            self.record("transform/matrix", {"id": f"/{name}", "channels": [channel]}, sources, name, expr="sum(a, 1.0 - b, c, b)")
            for name, channel in (("parted", "offset_parent"), ("switched", "offset_parent"))
        ]
        self.assertEqual(self.building(*records)["built"], ["parted", "switched"])
        (mixed,) = [node for node in self.scene.nodes.values() if node.type == "wtAddMatrix"]
        fed = dict(mixed.sources)
        self.assertEqual(len(fed), 4)
        self.builder.remove("parted")
        self.assertEqual(mixed.sources, fed)
        self.builder.remove("switched")
        self.same(before)

    def test_a_place_two_read_the_turn_of_tells_it_so_while_one_does(self):
        """A decomposed place read for its translate alone is told the order of the first turn
        read of it: that stays with the next that reads its turn."""
        self.node("lead", t=(1, 2, 3))
        self.node("space")
        for name in ("one", "two", "three"):
            self.scene.give(self.node(name), "grip", 0.0)
        reads = {"one": {"part": "tx"}, "two": {"part": "rz", "order": "zxy"}, "three": {"part": "ry", "order": "zxy"}}
        records = [self.record("channel/linear", f"/{name}.grip", [{"measure": "place", "id": "/lead", "space": "/space", "role": "a", **read}], name, scale=1.0, offset=0.0) for name, read in reads.items()]
        said = self.building(*records)
        self.assertEqual(said["built"], list(reads), said["report"])
        (parts,) = [node for node in self.scene.nodes.values() if node.type == "decomposeMatrix"]
        self.builder.remove("two")
        self.assertEqual(parts.values["inputRotateOrder"], 2)

    def test_a_part_that_fails_as_it_is_made_leaves_nothing(self):
        self.scene.give(self.node("ctl"), "dial", 0.5)
        self.scene.give(self.node("one"), "grip", 0.0)
        before, real = self.lines(), MaRigBuilder._once

        def once(builder, key, make):
            def halfway():
                make()
                raise ValueError("no such plug")

            return real(builder, key, halfway)

        with mock.patch.object(MaRigBuilder, "_once", once), mock.patch.object(Containment, "strict", False):
            said = self.building(self.record("channel/expr", "/one.grip", [{"role": "a", "plug": "/ctl.dial"}], expr="a * a * a"))
        self.assertEqual(said["built"], [])
        self.same(before)

    def test_a_build_that_fails_as_it_states_a_node_leaves_none(self):
        """Bug, fixed 2026-12-23: a node was a record's once all was said of it, so one whose
        saying failed stayed in the file with no record to take it."""
        self.node("rod")
        self.node("hand")
        before = self.lines()
        real = MaText.say

        def say(scene, node, *said):
            if node.type == "parentConstraint" and said:
                raise ValueError("no such plug")
            real(scene, node, *said)

        with mock.patch.object(MaText, "say", say), mock.patch.object(Containment, "strict", False):
            said = self.building(self.record("transform/blend", {"id": "/rod"}, [{"role": "space", "id": "/hand"}]))
        self.assertEqual(said["built"], [])
        self.same(before)

    def test_a_chain_s_end_stands_where_it_did(self):
        """Bug, fixed 2026-12-23: where two joints stand alike far off a chain's line, an IK
        states them by the digits that are sure, its end joint too, which was no joint the
        solver turns: that one kept the rounded place."""
        above, chain = None, []
        for at, place in enumerate([(0, 0, 0), (1, 1, 0), (1, -2.0000001, 0), (1, 1.0000002, 0)]):
            above = self.node(f"j{at}", above, kind="joint", t=place)
            chain.append(self.path(above.name))
        self.node("goal", t=(3, 1e-7, 0))
        self.node("pole", t=(1, 5, 0))
        before = self.lines()
        sources = [{"role": "goal", "id": "/goal"}, {"role": "pole", "id": "/pole"}]
        said = self.building(self.record("transform/ik", {"chain": chain}, sources, solver="rotate_plane"))
        self.assertEqual(said["built"], ["rec"], said["report"])
        self.assertEqual(above.values["translateY"], 1.0)
        self.builder.remove("rec")
        self.assertEqual(above.values["translateY"], 1.0000002)
        self.assertEqual(before - self.lines(), Counter())

    def test_a_node_made_its_handle_draws_the_locator_it_had(self):
        """Bug, fixed 2026-12-23: the locator a goal drew itself by came back as a new one,
        without the id the file had given it."""
        joints = [self.node("hip", kind="joint")]
        joints.append(self.node("knee", joints[0], kind="joint", t=(0, -5, 0)))
        joints.append(self.node("foot", joints[1], kind="joint", t=(0, -5, 0)))
        drawn = self.scene.make("locator", "leg_IKShape", self.node("leg_IK", t=(0, -20, 0)))
        drawn.uuid = "8C3F0A10-0000-0000-0000-000000000001"
        self.node("last")
        before = list(self.scene.stated())
        record = self.record("transform/ik", {"chain": [self.path(j.name) for j in joints]}, [{"role": "goal", "id": "/leg_IK"}], solver="single_chain")
        self.assertEqual(self.building({**record, "name": "leg_IK"})["built"], ["rec"])
        self.assertEqual(self.scene.find("leg_IKShape"), [])
        self.builder.remove("rec")
        self.assertIs(self.scene.find("leg_IKShape")[0], drawn)
        self.assertEqual([line for line in self.scene.stated() if "ikS" not in line and "ikSystem" not in line], before)

    def test_an_undo_that_fails_is_in_the_report_by_name(self):
        self.key(self.node("rod"), "tx", (1, 0), (10, 5))
        self.node("hand")
        section = {
            "graph": {
                "version": 1, "source": self.SOURCE, "nodes": [{"id": "/rod"}, {"id": "/hand"}],
                "records": [self.record("transform/blend", {"id": "/rod"}, [{"role": "space", "id": "/hand"}])],
            },
            "verify_samples": {"/rod": {"1": [900, 0, 0], "24": [0, 900, 0]}},
        }  # fmt: skip
        with mock.patch.object(MaText, "cut", side_effect=RuntimeError("no")):
            said = RigTransfer.apply(section, MaRigBuilder(self.scene), [n for n in self.scene.nodes.values() if n.type == "transform"])
        (entry,) = [entry for entry in said["report"] if entry.get("reason") == "not_undone"]
        self.assertEqual((entry["record"], [each.split(":")[0] for each in entry["detail"]["left"]]), ("rec", ["rod"]))


if __name__ == "__main__":
    unittest.main()

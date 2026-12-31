# !/usr/bin/python
# coding=utf-8
"""What is asked of one thing in a scene costs what that thing does, however much stands beside it.

Bug, fixed 2026-12-30: a scene of many rigs took far longer than its rigs one at a time (46 cases
joined: 919 seconds against 390; all 182 did not end), as each question asked of one node went over
the whole scene. Steps are counted here, never seconds: a machine that is busy counts the same."""

import os
import sys
import tempfile
import unittest
from unittest import mock

from pythontk import MaEval, MaReading, MaText, RigGraph, RigRecord

HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'
#: A node laid on a curve that moves, over keys of its own, and one that nothing plays.
LAID = """createNode transform -n "{0}way";
createNode nurbsCurve -n "{0}wayShape" -p "{0}way";
	setAttr ".cc" -type "nurbsCurve"
		1 2 0 no 3
		3 0 1 2
		3
		0 0 0
		10 0 0
		10 10 0
		;
createNode transform -n "{0}rides";
createNode geometryConstraint -n "{0}laid" -p "{0}rides";
	addAttr -ci true -k true -sn "w0" -ln "wayW0" -dv 1 -min 0 -at "double";
createNode transform -n "{0}still";
createNode animCurveTL -n "{0}way_tx";
	setAttr -s 2 ".ktv[0:1]"  1 0 24 10;
createNode animCurveTL -n "{0}rides_tx";
	setAttr -s 2 ".ktv[0:1]"  1 0 24 5;
connectAttr "{0}way_tx.o" "{0}way.tx";
connectAttr "{0}rides_tx.o" "{0}rides.tx";
connectAttr "{0}laid.cgx" "{0}rides.tx" -na;
connectAttr "{0}wayShape.ws" "{0}laid.tg[0].tgm";
connectAttr "{0}laid.w0" "{0}laid.tg[0].tw";
connectAttr "{0}rides.pim" "{0}laid.cpim";
"""


class _Steps:
    """How many steps Python takes while the block runs."""

    def __enter__(self) -> "_Steps":
        self.count, self._was = 0, sys.gettrace()
        sys.settrace(self._step)
        return self

    def _step(self, frame, event, _arg):
        frame.f_trace_opcodes = True
        self.count += event == "opcode"
        return self._step

    def __exit__(self, *_exc) -> None:
        sys.settrace(self._was)


def steps(call) -> int:
    with _Steps() as taken:
        call()
    return taken.count


class TestOneOfMany(unittest.TestCase):
    #: So many beside the one that is asked for, once and once more.
    FEW, MANY = 2, 40

    def scene(self, count: int) -> MaText:
        return MaText.parse((HEAD + "".join(LAID.format(f"n{i}_") for i in range(count))).encode())

    def test_only_the_curves_behind_a_node_are_read_for_it(self):
        """What plays into a node, when, and past what lays it: each asked back from the node. It was asked
        forward from each curve of the scene, all of them read again each time the scene had changed."""
        read = {}
        for count in (self.FEW, self.MANY):
            ev = MaEval(self.scene(count))
            rides, still = (ev.scene.nodes[ev.scene.find(f"n0_{name}")[0].id] for name in ("rides", "still"))
            for ask, wanted in {
                "plays": lambda: (ev.plays(rides), ev.plays(still)),
                "stirs": lambda: (ev.stirs(rides, 1, 3), ev.stirs(still, 1, 3)),
                "ahead": lambda: [ev.scene.nodes[uid].name for uid in ev.ahead(rides)],
                "by_axis": lambda: ev.by_axis(rides),
            }.items():
                ev.forget(wires=True)
                with mock.patch.object(MaEval, "moves", autospec=True, side_effect=MaEval.moves) as moves:
                    said = wanted()
                read.setdefault(ask, []).append((moves.call_count, said))
        for ask, (few, many) in read.items():
            with self.subTest(ask):
                self.assertEqual(few, many)
        self.assertEqual(read["plays"][0][1], (True, False))
        self.assertEqual(read["ahead"][0][1], ["n0_rides_tx"])

    def test_what_one_record_took_out_is_told_by_its_own_nodes(self):
        """The keys a record took out of a channel (``MaHistory.freed``), and taking it back, go over what
        that record changed: they went over all that any had."""
        taken = []
        for count in (self.FEW, self.MANY):
            scene = self.scene(count)
            for i in range(count):
                with scene.history.of(f"rec_{i}"):
                    scene.unwire([(scene.find(f"n{i}_way")[0], "translateX")])
                    scene.put(scene.find(f"n{i}_still")[0], "tx", 5.0)
            keys = scene.find("n0_way_tx")[0].id
            self.assertEqual(scene.history.freed("rec_0"), {keys})
            taken.append((steps(lambda: scene.history.freed("rec_0")), steps(lambda: scene.history.take_back("rec_0"))))
        for few, many in zip(*taken):
            self.assertLess(many, few * 1.2)

    def test_the_parts_a_record_holds_are_its_own(self):
        """What a record holds that is made once for all that read it (``MaHistory.hold``), and who holds a part, each
        asked of that one alone. It was looked for among what all hold, for each record built."""
        taken = []
        for count in (self.FEW, self.MANY):
            scene = self.scene(count)
            history = scene.history
            for i in range(count):
                still = scene.find(f"n{i}_still")[0]
                with history.of(f"rec_{i}"):
                    for part in (f"part {i}", "whole"):
                        history.hold(part)
                        with history.of(part):
                            scene.put(still, "tx" if part == "whole" else "ty", 5.0)
            own = scene.find("n0_still")[0].id
            self.assertIn(own, history.changed("part 0"))
            asked = [steps(lambda: history.is_held("part 0")), steps(lambda: history._held("rec_0"))]
            self.assertEqual(history._held("rec_0"), ["part 0", "whole"])
            history.take_back("rec_0")
            self.assertEqual((history.is_held("part 0"), history.is_held("whole"), history._held("rec_0")), (False, True, []))
            taken.append(asked)
        self.assertEqual(*taken)

    def test_a_record_and_a_node_of_a_graph_are_found_by_their_ids(self):
        """However many there are (``RigGraph.record``, ``node``), and the lists may change between."""
        taken = []
        for count in (self.FEW, self.MANY):
            graph = RigGraph()
            graph.records = [RigRecord(id=f"rec_{i}", shape="expr") for i in range(count)]
            last = f"rec_{count - 1}"
            self.assertEqual(graph.record(last).id, last)
            taken.append(steps(lambda: graph.record(last)))
            graph.records.insert(0, RigRecord(id="new", shape="expr"))
            self.assertIs(graph.record(last), graph.records[-1])
            self.assertIs(graph.record("new"), graph.records[0])
            graph.records.pop()
            self.assertIsNone(graph.record(last))
        self.assertEqual(*taken)

    def test_what_falls_with_a_record_is_found_by_what_it_drives_and_reads(self):
        """What does not stand without one record (``RigGraph.sharing_each``, asked for each that failed), and
        what a rig carries of what hangs under it (``carried_reads``, on the way in): a step a record of its
        own rig. Each went over every record for each, the second once more for each that moved another."""

        def rig(i: int) -> list:
            told = lambda of, shape, op, on, by: {"id": f"{of}{i}", "shape": shape, "op": op, "target": on, "sources": [{"id": f"/n{i}/{by}", "role": "space"}]}  # noqa: E731
            return [
                told("holds", "transform", "blend", {"id": f"/n{i}/up", "channels": ["translate"]}, "by"),
                told("lays", "transform", "blend", {"id": f"/n{i}/by", "channels": ["translate"]}, "up/tip"),
                {"id": f"a{i}", "shape": "channel", "op": "linear", "target": f"/n{i}/by.rotate.x", "sources": [{"plug": f"/n{i}/up/tip.translate.x", "role": "v"}]},
                {"id": f"b{i}", "shape": "channel", "op": "linear", "target": f"/n{i}/by.rotate.x", "sources": [{"plug": f"/n{i}/by.translate.x", "role": "v"}]},
            ]

        taken = []
        for count in (self.FEW, self.MANY):
            graph = RigGraph.from_dict({"nodes": [{"id": f"/n{i}{name}", "rest": {"translate": [0.0, 0.0, 0.0]}} for i in range(count) for name in ("", "/up", "/up/tip", "/by")], "records": [row for i in range(count) for row in rig(i)]})
            self.assertEqual(list(graph.sharing_each([[f"a{i}"] for i in range(count)])), [[f"lays{i}", f"a{i}", f"b{i}"] for i in range(count)])
            self.assertEqual(graph.carried_reads(), {f"/n{i}/up/tip" for i in range(count)})
            taken.append([steps(ask) / count for ask in (lambda: list(graph.sharing_each([[f"a{i}"] for i in range(count)])), graph.carried_reads)])
        for few, many in zip(*taken):
            self.assertLess(many, few * 1.5)

    def test_what_a_take_beside_does_is_told_once(self):
        """However many nodes ask what it does of them (``MaNodes.curves``), while those are its rows: it was
        worked out of all its curves again for each that asked."""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "takes.ma")
            with open(path, "w", encoding="utf-8") as said:
                said.write(HEAD + LAID.format("n0_") + LAID.format("n1_"))
            nodes = MaReading(path).nodes
        scene = nodes.scene
        rows = lambda *names: [{"node": scene.find(name)[0], "plug": "translateX", "curve": scene.find(f"{name}_tx")[0]} for name in names]  # noqa: E731
        nodes.muted = rows("n0_way", "n1_way")
        with mock.patch.object(nodes, "_parked", side_effect=nodes._parked) as told:
            self.assertEqual({len(nodes.curves(nodes.MUTED)) for _ in range(self.MANY)}, {2})
            self.assertEqual(told.call_count, 1)
            nodes.muted = rows("n0_way")
            self.assertEqual(len(nodes.curves(nodes.MUTED)), 1)
            # Of the nodes there are: one that is taken after all has what it does too, one that is left has no more.
            nodes.muted, way = rows("n0_way", "n1_way"), scene.find("n1_way")[0]
            self.assertEqual(len(nodes.curves(nodes.MUTED)), 2)
            nodes.leave(way)
            self.assertEqual(len(nodes.curves(nodes.MUTED)), 1)
            nodes.take(way)
            self.assertIn(nodes.of_node[way.id], nodes.curves(nodes.MUTED))


if __name__ == "__main__":
    unittest.main()

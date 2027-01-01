# !/usr/bin/python
# coding=utf-8
"""A fault nobody foresaw costs the one owner it was met at (``ptk.Containment``), a record of a rig
as it is built among them; and every run of tests fails on one. What it costs of a scene file:
``test_ma_containment.py``."""

import logging
import unittest
from unittest import mock

import pythontk as ptk


class Slip(AttributeError):
    """A slip of the code's own."""


class _Contained(unittest.TestCase):
    def setUp(self):
        held = mock.patch.object(ptk.Containment, "strict", False)
        held.start()
        self.addCleanup(held.stop)
        logging.getLogger("pythontk").setLevel(logging.ERROR)
        self.addCleanup(logging.getLogger("pythontk").setLevel, logging.NOTSET)


class ThePass(_Contained):
    def passes(self, faulty, instead=None):
        """``(what a pass over a, b and c gives, how often it was made, who was left out)``."""
        held, made = ptk.Containment(), []

        def run():
            made.append([])
            for name in "abc":

                def step(name=name):
                    made[-1].append(name)  # done before the fault is met
                    if name in faulty:
                        raise Slip(name)

                held.step(name, f"{name} is left out", step, instead=instead and (lambda name=name: instead(made[-1], name)))
            return made[-1]

        return held.whole(run), len(made), held.left

    def test_a_run_of_tests_is_asked_for_as_one_is_made(self):
        """Bug, fixed 2026-12-27: it was asked once, at import, so a session that ran a suite
        raised every fault from then on, and one imported before its suite contained them all."""
        with mock.patch.object(ptk.Containment, "strict", None):
            for running in (True, False, True):
                with mock.patch.object(ptk.TestSandbox, "running", return_value=running):
                    self.assertIs(ptk.Containment().strict, running)

    def test_what_a_step_half_did_is_in_nothing_kept(self):
        self.assertEqual(self.passes("b"), (["a", "c"], 2, {"b": "Slip: b"}))

    def test_faults_of_one_pass_cost_one_more(self):
        self.assertEqual(self.passes("ac")[:2], (["b"], 2))

    def test_a_pass_without_a_fault_is_made_once(self):
        self.assertEqual(self.passes("")[:2], (["a", "b", "c"], 1))

    def test_an_owner_left_out_arrives_another_way(self):
        self.assertEqual(self.passes("b", lambda made, name: made.append(name.upper()))[0], ["a", "B", "c"])

        def fails(_made, _name):
            raise Slip("too")

        self.assertEqual(self.passes("b", fails)[:2], (["a", "c"], 2))

    def test_the_log_names_the_owner_and_why(self):
        held = ptk.Containment()
        with self.assertLogs(held.logger, "DEBUG") as said:
            held.step("arm", "The arm could not be read: it is keyed", mock.Mock(side_effect=Slip("no bone")))
        self.assertEqual([(line.levelname, bool(line.exc_info)) for line in said.records], [("WARNING", False), ("DEBUG", True)])
        self.assertEqual(said.records[0].getMessage(), "The arm could not be read: it is keyed (Slip: no bone).")

    def test_an_error_of_no_owner_is_raised_with_the_pass_undone(self):
        undo = mock.Mock()
        with self.assertRaises(Slip):
            ptk.Containment().whole(mock.Mock(side_effect=Slip()), undo)
        undo.assert_called_once()

    def test_a_stop_is_raised_with_the_pass_undone(self):
        """Bug, fixed 2026-12-28: a pass that was stopped, by a cancel or by Ctrl+C, left what
        it had half made."""
        for stop in (ptk.OperationCancelled, KeyboardInterrupt):
            held, undo = ptk.Containment(), mock.Mock()

            def run():
                held.step("a", "a is left out", mock.Mock(side_effect=Slip()))
                raise stop()

            with self.subTest(stop.__name__), self.assertRaises(stop):
                held.whole(run, undo)
            undo.assert_called_once()  # though a step of it had met a fault: it is not made again


class InATestRun(unittest.TestCase):
    def test_a_fault_is_raised_where_it_is_met(self):
        self.assertTrue(ptk.Containment().strict)
        with self.assertRaises(Slip):
            ptk.Containment().step("a", "a", mock.Mock(side_effect=Slip()))
        with self.assertRaises(Slip):
            ptk.RigVerify.unbuilt(ptk.RigRecord.from_dict({"id": "r", "shape": "transform", "op": "blend", "target": {"id": "/a"}}), Slip())


class ARecordBuilt(_Contained):
    """A chain of three, each held by the one before it, beside one more record on the last."""

    GRAPH = {
        "version": 1,
        "nodes": [{"id": f"/{name}", "path": name, "kind": "transform", "rest": {"origin": [0, 0, 0]}} for name in "abcd"],
        "records": [
            {"id": f"r_{into}", "shape": "transform", "op": "blend", "target": {"id": f"/{into}", "channels": ["translate"]}, "sources": [{"id": f"/{of}"}], "params": {}}
            for of, into in ("ab", "bc", "cd")
        ]
        + [{"id": "more", "shape": "channel", "op": "linear", "target": "/c.rotate.x", "sources": [{"role": "a", "plug": "/a.rotate.x"}], "params": {"scale": 1.0, "offset": 0.0}}],
    }

    def left(self, error):
        rig = ptk.RigGraph.from_dict(self.GRAPH)
        report = [{"kind": "native", "record": "r_b", "nodes": ["/b"]}, ptk.RigVerify.unbuilt(rig.record("r_c"), error)]
        result = {"built": ["r_b", "r_d", "more"], "baked": ["/c"], "verify": ["r_b"], "report": report}
        removed = []
        ptk.RigVerify.verify_plan(result, {"/b": {"1": [0, 0, 0]}}, lambda *_at: (0, 0, 0), remove=removed.append, graph=self.GRAPH)
        self.assertEqual(sorted(removed + result["built"]), ["more", "r_b", "r_d"])
        return sorted(result["built"])

    def test_a_fault_costs_what_drives_the_same(self):
        self.assertEqual(self.left(Slip("no bone")), ["r_b", "r_d"])
        self.assertEqual(self.left(KeyError("no bone")), ["r_b", "r_d"])
        self.assertEqual(self.left(ValueError("no such plug")), ["r_b", "r_d"])

    def test_a_refusal_costs_its_rig(self):
        self.assertEqual(self.left(ptk.RigRefusal("nothing builds it")), [])


class WhatGoesTogether(unittest.TestCase):
    def test_a_weight_goes_with_its_constraint_and_the_constraint_with_it(self):
        nodes = [{"id": "/a", "kind": "transform", "rest": {"origin": [0, 0, 0]}}, {"id": "/c", "kind": "transform", "rest": {"origin": [0, 0, 0]}}, {"id": "/a/held", "kind": "transform"}]
        records = [
            {"id": "weight", "shape": "channel", "op": "linear", "target": "/a/held.w0", "sources": [{"role": "a", "plug": "/c.fk"}], "params": {}},
            {"id": "hold", "shape": "transform", "op": "blend", "target": {"id": "/a"}, "sources": [{"id": "/c", "weight": {"plug": "/a/held.w0"}}], "params": {}},
            {"id": "own", "shape": "channel", "op": "linear", "target": "/c.fk", "sources": [{"role": "a", "plug": "/c.dial"}], "params": {}},
        ]
        rig = ptk.RigGraph.from_dict({"version": 1, "nodes": nodes, "records": records})
        self.assertEqual(rig.sharing(["hold"]), ["weight", "hold"])
        self.assertEqual(rig.sharing(["weight"]), ["weight", "hold"])
        self.assertEqual(rig.sharing(["own"]), ["own"])  # what the scene holds plays keys: its readers read them


if __name__ == "__main__":
    unittest.main()

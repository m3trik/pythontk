#!/usr/bin/python
# coding=utf-8
"""Tests for the rig-graph engine: the document, capability negotiation, the planner.

The planner is a pure function, so everything here runs with no DCC at all —
which is the property the pre-flight depends on.
"""

import math
import struct
import unittest
from contextlib import contextmanager
from math import cos, radians, sin
from unittest import mock

from pythontk import (
    CurveKey,
    KeyCurve,
    RigCapability,
    RigCurve,
    RigExpr,
    RigGraph,
    RigRefusal,
    RigPlanner,
)
from pythontk.core_utils.engines.rig_graph.rig_model import SCHEMA_VERSION


def _graph(records, nodes=None):
    """A minimal well-formed graph around *records*.

    Nodes are synthesised from whatever the records reference, so a test only
    has to state the relationship it is about.
    """
    referenced = []
    for record in records:
        for node_id in list(_ids(record, "target")) + list(_ids(record, "source")):
            if node_id not in referenced:
                referenced.append(node_id)
    return RigGraph.from_dict({
        "version": SCHEMA_VERSION,
        "source": {"app": "test", "linear_unit": "cm"},
        "nodes": [{"id": n} for n in (nodes if nodes is not None else referenced)],
        "records": records,
    })


def _ids(record, which):
    from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

    parsed = RigRecord.from_dict(record)
    return parsed.target_ids() if which == "target" else parsed.source_ids()


def _capability(builds, refuses=None):
    return RigCapability("test", tuple(builds), refuses or {})


BLEND_OK = ("transform/blend",)
#: What an opaque record says of what it was read from.
ORIGIN = {"origin": {"app": "test", "node_type": "dynamicConstraint", "node": "dyn1"}}


def _blend(record_id="r1", target="/a", sources=("/b",), **over):
    record = {
        "id": record_id,
        "shape": "transform",
        "op": "blend",
        "target": {"id": target, "channels": ["translate"]},
        "sources": [{"id": s, "role": "space", "weight": 1.0} for s in sources],
        "params": {"compose": "independent"},
    }
    record.update(over)
    return record


class TestPlugsAndPaths(unittest.TestCase):
    """Identity is a prim path, so the grammar has to survive real paths."""

    def test_channel_splits_at_the_first_dot(self):
        # A sanitized prim name cannot contain '.', so the first one ends the
        # path -- that is WHY ids are paths, and it must hold for nested channels.
        self.assertEqual(
            RigGraph.split_plug("/rig/ctrls/ctrl_L.translate.x"),
            ("/rig/ctrls/ctrl_L", "translate.x"),
        )
        self.assertEqual(
            RigGraph.split_plug("/rig/ctrl_L.stretch"), ("/rig/ctrl_L", "stretch")
        )

    def test_a_bare_node_reference_has_no_channel(self):
        self.assertEqual(RigGraph.split_plug("/rig/ctrl_L"), ("/rig/ctrl_L", ""))

    def test_parent_comes_from_the_path(self):
        self.assertEqual(RigGraph.parent_of("/rig/ctrls/ctrl_L"), "/rig/ctrls")
        self.assertIsNone(RigGraph.parent_of("/rig"))

    def test_a_measure_source_reads_every_node_it_names(self):
        # A distance reads both ends; an arc length reads the curve AND the
        # space it is measured in -- a rig reading only the first would plan
        # a component that moves when an unlisted node does.
        record = {
            "id": "r1",
            "shape": "channel",
            "op": "expr",
            "target": "/rig/grp.translate.y",
            "sources": [
                {"measure": "distance", "id": "/rig/a", "to": "/rig/b", "role": "a"},
                {"measure": "arc_length", "id": "/rig/crv", "space": "/rig", "role": "b"},
            ],
            "params": {"expr": "a + b"},
        }
        self.assertEqual(
            _ids(record, "source"), ["/rig/a", "/rig/b", "/rig/crv", "/rig"]
        )

    def test_an_aim_reads_where_its_target_and_up_object_stand(self):
        # Bug/Fixed 2026-12-14: an aim at an up OBJECT turns toward where it
        # stands (worldUpType object), so it reads its position, not all of it;
        # an object's AXIS (objectrotation) reads its turn.
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        def aim(kind):
            return RigRecord.from_dict(
                {
                    "id": "r_aim",
                    "shape": "transform",
                    "op": "aim",
                    "target": {"id": "/rig/a", "channels": ["rotate"]},
                    "sources": [
                        {"id": "/rig/b", "role": "target"},
                        {"id": "/rig/up", "role": "up"},
                    ],
                    "params": {"up_ref": {"kind": kind, "role": "up"}},
                }
            )

        self.assertEqual(
            aim("object").reads(), {"/rig/b": {"translate"}, "/rig/up": {"translate"}}
        )
        self.assertEqual(aim("object_axis").reads()["/rig/up"], {RigGraph.ALL})


class TestPartedExpression(unittest.TestCase):
    """What a host cannot hold in one expression is held in pieces that say the same."""

    @staticmethod
    def _whole(text, parts):
        for name, piece in reversed(list(parts.items())):
            text = RigExpr.inlined(text, {name: f"({piece})"})
        return text

    def _holds(self, expr, limit=256):
        said = RigExpr.to_python(expr)
        text, parts = RigExpr.parted(said, limit)
        self.assertLessEqual(max(map(len, (text, *parts.values()))), limit)
        self.assertEqual(RigExpr.from_python(self._whole(text, parts), "abcd"), RigExpr.from_python(said, "abcd"))
        return text, parts

    def test_what_fits_stays_whole(self):
        self.assertEqual(RigExpr.parted("a + b", 256), ("a + b", {}))

    def test_a_long_sum_is_held_in_pieces_and_read_back_whole(self):
        _text, parts = self._holds(" + ".join(f"{'abcd'[i % 4]} ** {i + 2} * 0.{i + 1}" for i in range(60)))
        self.assertGreater(len(parts), 1)

    def test_a_number_worked_out_twice_is_one_piece(self):
        text, parts = RigExpr.parted("max(sin(a + b + c), d, sin(a + b + c))", 30)
        self.assertEqual((text, parts), ("max(part1, d, part1)", {"part1": "sin(a + b + c)"}))

    def test_what_a_condition_guards_is_not_worked_out_before_it(self):
        branch = " + ".join(f"{i}.5 / a" for i in range(1, 30))
        with self.assertRaises(RigRefusal):
            RigExpr.parted(RigExpr.to_python(f"select(a > 0, {branch}, 0.0)"), 100)
        self._holds(f"select(a > 0, {branch.replace('/', '*')}, 0.0)", 100)

    def test_a_name_in_use_is_passed_over(self):
        text, parts = RigExpr.parted("part1 * (a + b + c) + d", 16)
        self.assertEqual(self._whole(text, parts), "part1 * (a + b + c) + d")
        self.assertNotIn("part1", parts)


class TestExpressionGrammar(unittest.TestCase):
    """The restricted grammar is the line that stops this becoming a language."""

    def test_arithmetic_comparison_and_whitelisted_calls_pass(self):
        self.assertEqual(
            RigGraph.validate_expression("1.0 + a * clamp(b / 10.0, 0, 1)", ["a", "b"]),
            [],
        )
        self.assertEqual(
            RigGraph.validate_expression("select(a > b, a, b)", ["a", "b"]), []
        )

    def test_an_unknown_variable_is_refused(self):
        self.assertTrue(RigGraph.validate_expression("a + zz", ["a"]))

    def test_attribute_access_and_subscripting_cannot_appear(self):
        # The escape a nulled-__builtins__ evaluator would still allow.
        for hostile in (
            "(1).__class__.__base__.__subclasses__()",
            "a[0]",
            "[x for x in a]",
            "lambda: 1",
        ):
            self.assertTrue(
                RigGraph.validate_expression(hostile, ["a", "x"]),
                f"{hostile} was allowed",
            )

    def test_a_call_outside_the_whitelist_is_refused(self):
        for expr in ("open('f')", "gamma(a)", "a.real", "[a][0]"):  # a file, math neither app's driver has, a value's own
            with self.subTest(expr):
                self.assertTrue(RigGraph.validate_expression(expr, ["a"]))


class TestInARange(unittest.TestCase):
    """What a channel an application holds between two numbers is driven by. Added: 2026-12-24"""

    def test_the_range_an_expression_ends_in(self):
        for expr, held in (("clamp(a * 2.0, 0.0, 1.0)", ("a * 2.0", 0.0, 1.0)), ("clamp(a, -1.0, 0.5)", ("a", -1.0, 0.5)), ("clamp(a, 0.0, b)", None), ("clamp(a, 0.0, 1.0) + b", None), ("a", None)):
            self.assertEqual(RigExpr.clamped(expr), held, expr)

    def test_a_driven_curve_is_held_between_two_values(self):
        """Its own words kept: a straight one has no angles, and one that stops says no slope past it."""
        ramp = {"points": [[0.0, 0.0], [2.0, 1.0]], "interp": "linear", "pre": "linear", "post": "linear"}
        self.assertEqual(RigCurve.reach(ramp), (-float("inf"), float("inf")))
        self.assertEqual(RigCurve.within(ramp, -0.5, 2.0), {"points": [[-1.0, -0.5], [0.0, 0.0], [2.0, 1.0], [4.0, 2.0]], "interp": "linear"})
        self.assertEqual(RigCurve.within(ramp, 0.5, math.inf)["points"], [[0.0, 0.5], [1.0, 0.5], [2.0, 1.0]], "its last span says how it goes on")
        bent = {"points": [[0.0, 0.0, 0.0, 3.0], [1.0, 1.6, 0.0, 0.0], [2.0, 0.0, -3.0, 0.0]], "interp": "bezier"}
        self.assertEqual(RigCurve.within(bent, -1.0, 2.0), bent)
        self.assertEqual(RigCurve.within(ramp, 0.5, math.inf).get("post"), "linear", "nothing bounds the way it goes on")
        held = RigCurve.within(bent, 0.0, 1.0)
        for at in (0.1 * step for step in range(-5, 26)):
            self.assertAlmostEqual(RigCurve.curve(held).evaluate(at), min(max(RigCurve.curve(bent).evaluate(at), 0.0), 1.0), 6, at)

    def test_a_straight_curve_held_goes_on_as_it_said(self):
        """Bug, fixed 2026-12-24: a straight curve that leaves an end along an angle it states
        there, not along its span, left it along the span once it was held."""
        own = [[0.0, -1.0, 11.31, 11.31], [10.0, 1.0, 11.31, 45.0]]
        level = [[0.0, 0.0], [10.0, -2.0], [20.0, 0.0]]
        for points, ends, low, high in (
            (own, {"post": "linear"}, 0.0, math.inf),
            (own, {"post": "linear"}, 0.0, 5.0),
            ([[0.0, 1.0, 45.0, 11.31], [10.0, 3.0, 11.31, 11.31]], {"pre": "linear"}, -math.inf, 2.0),
            (level, {"post": "linear"}, 0.0, math.inf),
            (level, {"pre": "linear", "post": "linear"}, -1.0, math.inf),
        ):
            params = {"points": points, "interp": "linear", **ends}
            held = RigCurve.within(params, low, high, 1.0)
            self.assertEqual(held["interp"], "linear")
            for at in (-20.0, -10.0, 0.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0):
                want = min(max(RigCurve.curve(params, 1.0).evaluate(at), low), high)
                self.assertAlmostEqual(RigCurve.curve(held, 1.0).evaluate(at), want, 6, (points, ends, low, high, at))

    def test_a_number_of_a_shape_s_own_is_a_part_of_its_node(self):
        """One number of what a node draws feeds another without a circle through the node."""
        self.assertEqual(RigGraph.part_of("/face", "stated.blendShapeWeights:smile"), "/face.stated.blendShapeWeights:smile")


class TestTurnedDirection(unittest.TestCase):
    """A direction told on other axes: each number as the one it runs along is held."""

    UPRIGHT = ((1, 0, 0), (0, 0, -1), (0, 1, 0))  # Y up told Z up

    def test_a_number_that_moves_keeps_what_moves_it_and_takes_its_axis_s_sign(self):
        keyed = {"keys": KeyCurve([CurveKey(1.0, 2.0), CurveKey(9.0, -4.0)]).to_dict()}
        driven = {"plug": "/knee.side"}
        self.assertEqual(RigGraph.turned([driven, 2.0, keyed], self.UPRIGHT), [(driven, 1.0), (keyed, -1.0), (2.0, 1.0)])

    def test_a_size_alike_on_every_axis_is_left_out(self):
        rows = [[0.01 * v for v in row] for row in self.UPRIGHT]
        self.assertEqual(RigGraph.turned([3.0, 5.0, {"plug": "/knee.up"}], rows), [(3.0, 1.0), ({"plug": "/knee.up"}, -1.0), (5.0, 1.0)])

    def test_one_that_stands_still_turns_by_any_angle(self):
        told = RigGraph.turned([5.0, 0.0, 2.0], [[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
        self.assertEqual([round(value * by, 9) for value, by in told], [3.0, 4.0, 2.0])

    def test_a_number_that_mixes_one_that_moves_with_another_is_refused(self):
        across = [[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]]
        for vector in ([{"plug": "/knee.side"}, 1.0, 0.0], [{"plug": "/knee.side"}, {"plug": "/knee.up"}, 0.0]):
            with self.subTest(vector=vector), self.assertRaises(LookupError):
                RigGraph.turned(vector, across)


class TestValidation(unittest.TestCase):
    """The schema validates its five shapes, and what each op says by its row."""

    def test_a_well_formed_graph_validates(self):
        self.assertEqual(_graph([_blend()]).problems(), [])

    def test_an_op_with_no_row_is_told_and_a_row_makes_it_one(self):
        """An op no row states is one nobody can read, build or check: a graph that holds one is
        told so, and a planner bakes it (``no_builder``). Changed: 2026-12-23"""
        graph = _graph([_blend(op="studio:rivet")])
        self.assertEqual(graph.problems(), ["r1: unknown op 'transform/studio:rivet'"])
        self.assertEqual(RigPlanner.plan(graph, _capability(BLEND_OK)).report[0].reason, "no_builder")
        with mock.patch.dict(RigGraph.OPS, {"transform/studio:rivet": RigGraph.OPS["transform/blend"]}):
            self.assertEqual(graph.problems(), [])
            self.assertEqual(RigPlanner.plan(graph, _capability(["transform/studio:rivet"])).build, ["r1"])

    def test_an_unknown_shape_is_an_error(self):
        errors = _graph([_blend(shape="wobble")]).problems()
        self.assertTrue(any("unknown shape" in e for e in errors))

    def test_duplicate_record_ids_are_caught(self):
        errors = _graph([_blend("r1"), _blend("r1", target="/c")]).problems()
        self.assertTrue(any("duplicate record id" in e for e in errors))

    def test_one_channel_is_one_record_s(self):
        """Two records on one channel leave each app to choose which wins: a copy and an aim of one
        bone each turned it, and Maya measured the copy before the aim was there. Two that part
        an axis between them, and one that lies the other's place on a surface, share none.
        Added: 2026-12-23"""
        aim = {"id": "r2", "shape": "transform", "op": "aim", "target": {"id": "/a", "channels": ["rotate"]}, "sources": [{"id": "/c", "role": "target"}], "params": {"aim_axis": [1.0, 0.0, 0.0]}}
        turned = {**_blend("r1"), "target": {"id": "/a", "channels": ["translate", "rotate"]}}
        self.assertEqual(_graph([turned, aim]).problems(), ["r2: sets rotate of '/a', as r1 does"])
        self.assertEqual(_graph([_blend("r1"), aim]).problems(), [])
        apart = [_blend(name, params={"compose": "independent", "skip": {"translate": skip}}) for name, skip in (("r1", ["x"]), ("r2", ["y", "z"]))]
        self.assertEqual(_graph(apart).problems(), [])
        self.assertEqual(_graph([_blend("r1"), {**_blend("r2"), "op": "surface", "sources": [{"id": "/c", "role": "surface"}], "params": {}}]).problems(), [])

    def test_constraints_that_move_nothing_drive_and_read_nothing(self):
        """An ``idle`` record names whose constraints they are and what they would read, and no
        planner counts either as moved or waited on; each word of it is held as a stack's is."""

        def idle(**changed):
            held = {"type": "COPY_LOCATION", "name": "Follow", "influence": "I0", "settings": {}, "at": 0, "mute": True, "target": "T0"}
            sources = [{"role": "I0", "weight": 0.5}, {"role": "T0", "id": "/b"}]
            return {"id": "r1", "shape": "idle", "op": "stack", "target": {"id": "/a"}, "sources": sources, "params": {"constraints": [{**held, **changed}]}}

        graph = _graph([idle()], nodes=["/a", "/b"])
        self.assertEqual(graph.problems(), [])
        record = graph.records[0]
        self.assertEqual((record.target_ids(), record.source_ids(), list(graph.iter_channel_edges())), ([], [], []))
        self.assertTrue(_graph([idle()], nodes=["/a"]).problems())  # what it names is a node of the graph all the same
        self.assertEqual(_graph([idle(settings={"far": {"role": "I0"}})], nodes=["/a", "/b"]).problems(), [])
        for changed in ({"target": "T7"}, {"influence": "I3"}, {"settings": {"far": [0.0, {"role": "I3"}]}}):
            with self.subTest(changed=changed):
                self.assertTrue(_graph([idle(**changed)], nodes=["/a", "/b"]).problems())

    def test_a_reference_to_an_unlisted_node_is_caught(self):
        graph = _graph([_blend()], nodes=["/a"])  # '/b' is referenced, not listed
        self.assertTrue(any("unknown node" in e for e in graph.problems()))

    def test_an_expr_record_is_validated_against_its_own_roles(self):
        record = {
            "id": "r1",
            "shape": "channel",
            "op": "expr",
            "target": "/a.scale.y",
            "sources": [{"plug": "/b.stretch", "role": "a"}],
            "params": {"expr": "a * 2 + q"},  # 'q' is not a role
        }
        self.assertTrue(
            any("unknown variable" in e for e in _graph([record]).problems())
        )

    def test_a_program_record_is_validated_against_its_node_and_roles(self):
        """A program (``RigProgram``) sits on a node of the kind ``program``, its target that
        node's ``O``, and each input it reads, ``I[k]``, is a source of the role ``I<k>``."""

        def problems(kind="program", program="O[0] = I[0] + I[1]", target="/p.O"):
            record = {"id": "r1", "shape": "channel", "op": "program", "target": target,
                      "sources": [{"plug": "/b.stretch", "role": "I0"}], "params": {"program": program}}  # fmt: skip
            nodes = [{"id": "/p", "kind": kind}, {"id": "/b"}]
            return RigGraph.from_dict({"version": SCHEMA_VERSION, "nodes": nodes, "records": [record]}).problems()

        self.assertEqual(problems(program="O[0] = I[0] * 2"), [])
        self.assertEqual(problems(), ["r1: its input I[1] has no source of the role I1"])
        self.assertIn("r1: a program's target is the O of a program node", problems(kind="transform", program="O[0] = I[0]"))
        self.assertTrue(problems(program="import os"))

    def test_a_program_record_carries_each_table_it_reads(self):
        """A program that reads ``lookup(k, ...)`` carries table *k* in ``params.tables``,
        of as many axes as it is read at."""

        def problems(**params):
            record = {"id": "r1", "shape": "channel", "op": "program", "target": "/p.O",
                      "sources": [{"plug": "/b.stretch", "role": "I0"}],
                      "params": {"program": "O[0] = lookup(0, I[0])", **params}}  # fmt: skip
            nodes = [{"id": "/p", "kind": "program"}, {"id": "/b"}]
            return RigGraph.from_dict({"version": SCHEMA_VERSION, "nodes": nodes, "records": [record]}).problems()

        line = {"axes": [[0.0, 1.0]], "values": [0.0, 2.0]}
        self.assertEqual(problems(tables=[line]), [])
        self.assertEqual(problems(), ["r1: table 0 is read and 0 are given"])
        self.assertEqual(problems(tables=[{"axes": [[0.0], [1.0]], "values": [[0.0]]}]), ["r1: table 0 has 2 axes and is read at 1"])
        self.assertIn("r1: a program's tables are a list of dicts", problems(tables={"0": line}))

    def test_a_characters_solves_are_programs_of_its_nodes_writing_its_joints(self):
        """2026-12-20: a character carries each part its solve is stated for as a program
        (``params.solves``: ``MaHumanIkHips``, ``MaHumanIkLimb``): checked as a program
        record is, each node it names one of the graph, each plug it writes a joint of the
        character's chain."""

        def problems(**solve):
            solve = {"part": "LeftArm", "program": "O[0] = I[0]", "tables": [],
                     "sources": [{"measure": "place", "id": "/c", "part": "qw", "role": "I0"}],
                     "writes": ["/a.rotate.x"], **solve}  # fmt: skip
            record = {"id": "r1", "shape": "transform", "op": "character",
                      "target": {"chain": ["/a"], "parts": ["LeftArm"], "channels": ["rotate"]},
                      "sources": [{"id": "/c", "role": "control", "part": "LeftArm"}],
                      "params": {"name": "c", "solves": [solve]}}  # fmt: skip
            nodes = [{"id": "/a", "kind": "joint"}, {"id": "/c"}]
            return RigGraph.from_dict({"version": SCHEMA_VERSION, "nodes": nodes, "records": [record]}).problems()

        self.assertEqual(problems(), [])
        self.assertEqual(problems(program="O[0] = I[1]"), ["r1: the LeftArm solve: its input I[1] has no source of the role I1"])
        self.assertEqual(problems(program="O[0] = lookup(0, I[0])"), ["r1: the LeftArm solve: table 0 is read and 0 are given"])
        self.assertEqual(problems(sources=[{"plug": "/x.reachTranslation", "role": "I0"}]), ["r1: references unknown node '/x'"])
        self.assertEqual(problems(writes=["/c.rotate.x"]), ["r1: the LeftArm solve: it writes /c.rotate.x, no joint of the chain"])

    def test_a_character_moves_a_joint(self):
        """2026-12-20: a character whose solve moves no joint is no record: its target names
        none, and a builder has nothing to place (Blender's failed on it, whole)."""
        record = {"id": "r1", "shape": "transform", "op": "character",
                  "target": {"chain": [], "parts": [], "channels": ["rotate"]},
                  "sources": [{"id": "/c", "role": "control", "part": "LeftArm"}], "params": {"name": "c"}}  # fmt: skip
        graph = RigGraph.from_dict({"version": SCHEMA_VERSION, "nodes": [{"id": "/c"}], "records": [record]})
        self.assertEqual(graph.problems(), ["r1: a character moves no joint"])

    def test_an_unknown_schema_version_is_refused_not_guessed(self):
        graph = RigGraph.from_dict({"version": 99, "nodes": [], "records": []})
        self.assertTrue(any("unknown schema version" in e for e in graph.problems()))

    def test_round_trip_through_plain_values_is_stable(self):
        graph = _graph([_blend()])
        self.assertEqual(RigGraph.from_dict(graph.to_dict()).to_dict(), graph.to_dict())

    def test_the_document_is_a_schema_payload_its_shape_unchanged(self):
        """On the schema base (``ptk.SchemaSpec``), as a material's graph is:
        a saved document passes its shape check, leaves out what nobody
        stated, and a payload of the wrong shape is named before it is read."""
        data = _graph([_blend()]).to_dict()
        self.assertEqual(RigGraph.validate(data).errors, [])
        self.assertEqual(sorted(data), ["nodes", "records", "source", "version"])
        errors = RigGraph.validate({"version": 1, "nodes": {"id": "/a"}, "records": [{"id": "r1"}]}).errors
        self.assertTrue(any(e.startswith("nodes:") for e in errors), errors)
        self.assertTrue(any("missing required key 'shape'" in e for e in errors), errors)
        schema = RigGraph.json_schema()
        self.assertIn("records", schema["properties"])


class TestCapability(unittest.TestCase):
    """A target's answer to 'can you build this?', without planning a graph."""

    def test_a_supported_record_is_rejected_for_nothing(self):
        self.assertEqual(_capability(BLEND_OK).rejects(_record(_blend())), [])

    def test_an_op_it_has_no_builder_for_is_no_builder(self):
        self.assertEqual(_capability({}).rejects(_record(_blend())), [("no_builder", "transform/blend")])

    def test_what_is_none_of_the_op_s_is_no_target_s_to_refuse(self):
        """A channel, a role and a parameter the op has none of, a word a parameter is not and a
        plug where nothing moves: each would be dropped or raise in a builder. The graph names
        them, whatever the target, and the plan bakes the record (``malformed``)."""
        record = _record(
            _blend()
            | {
                "target": {"id": "/a", "channels": ["offset_parent"]},
                "sources": [{"id": "/b", "role": "aim"}, {"id": "/c", "role": "space"}],
                "params": {"compose": "matrices", "maintain_ofset": True, "interp": {"plug": "/c.way"}},
            }
        )
        self.assertEqual(_capability(BLEND_OK).rejects(record), [])
        named = ["offset_parent", "aim", "compose", "maintain_ofset", "interp"]
        self.assertEqual([fault.split(":")[0] for fault in RigGraph().faults(record)], named)
        plan = RigPlanner.plan(_graph([record.to_dict()]), _capability(BLEND_OK))
        self.assertEqual((plan.build, plan.bake), ([], ["/a"]))
        (entry,) = plan.report
        self.assertEqual((entry.kind, entry.reason), ("baked", "malformed"))

    def test_a_channel_op_s_roles_are_its_expression_s_own(self):
        expr = {"id": "r1", "shape": "channel", "op": "expr", "target": "/a.blendshape.smile", "params": {"expr": "a * b"}}
        expr["sources"] = [{"plug": "/b.stretch", "role": "a"}, {"plug": "/b.translate.y", "role": "b"}]
        self.assertEqual(_capability(["channel/expr"]).rejects(_record(expr)), [])

    def test_what_a_target_refuses_of_an_op_is_named_with_why(self):
        """Its exceptions to the op's row, each a channel, a parameter or one value of it, and
        nothing else of the op. Added: 2026-12-23"""
        why = {"rotate": "no turn", "sources.weight": "no weight", "interp=cache": "no memory"}
        cap = _capability(BLEND_OK, {"transform/blend": why})
        bare = {"sources": [{"id": "/b", "role": "space"}]}
        self.assertEqual(cap.rejects(_record(_blend() | bare)), [])
        self.assertEqual(cap.rejects(_record(_blend(params={"compose": "matrix", "interp": "average"}) | bare)), [])
        said = cap.rejects(_record(_blend() | {"target": {"id": "/a", "channels": ["translate", "rotate"]}, "params": {"compose": "matrix", "interp": "cache"}}))
        self.assertEqual(said, [("refused", "rotate: no turn"), ("refused", "interp=cache: no memory"), ("refused", "sources.weight: no weight")])

    def test_a_role_a_target_refuses_is_named_too(self):
        cap = _capability(["transform/aim"], {"transform/aim": {"up": "no up"}})
        aim = {"id": "r1", "shape": "transform", "op": "aim", "target": {"id": "/a"}, "sources": [{"id": "/b", "role": "aim"}, {"id": "/c", "role": "up"}]}
        self.assertEqual(cap.rejects(_record(aim)), [("refused", "up: no up")])
        self.assertEqual(cap.rejects(_record({**aim, "sources": aim["sources"][:1]})), [])

    def test_each_end_of_a_limit_is_a_plug_of_its_own(self):
        """A bound, and what puts it in force: driven or read alone, a part of its node apart."""
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        for channel, held in (
            ("limit.translate.x.most", ("translate.x", 1, False)),
            ("limit.rotate.y.least.on", ("rotate.y", 0, True)),
            ("limit.scale.z.least", ("scale.z", 0, False)),
        ):
            self.assertEqual(RigGraph.limit_of(channel), held)
            self.assertEqual(RigGraph.limit_on(*held), channel)
            self.assertEqual(RigGraph.part_of("/a", channel), f"/a.{channel}")
            for target, plug in ((f"/a.{channel}", "/b.fk"), ("/b.fk", f"/a.{channel}")):  # it runs along the node's axes
                self.assertEqual(RigRecord.from_dict({"id": "r", "shape": "channel", "op": "linear", "target": target, "sources": [{"plug": plug}]}).framed_ids(), ["/a"])
        for channel in ("limit", "limit.translate.x", "limit.translate.x.between", "limit.world.x.most", "translate.x"):
            self.assertIsNone(RigGraph.limit_of(channel), channel)

    def test_a_plug_is_one_by_its_path(self):
        """Bug, fixed 2026-12-28: ``{"plug": 3}`` moved a parameter to its row and was no plug to
        the record, so a driver nothing reads passed unsaid."""
        record = _record(_blend(params={"compose": "matrix", "blend": {"plug": 3}}))
        self.assertEqual([fault.split(":")[0] for fault in RigGraph().faults(record)], ["blend"])

    def test_it_round_trips_as_plain_values(self):
        cap = _capability(BLEND_OK, {"transform/blend": {"rotate": "no turn"}})
        self.assertEqual(RigCapability.from_dict(cap.to_dict()), cap)


def _record(data):
    from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

    return RigRecord.from_dict(data)


class TestPlanner(unittest.TestCase):
    """The planner decides; every loss it causes, it reports."""

    def test_a_buildable_record_is_native_and_measured(self):
        """No build is trusted: each that places a node is measured."""
        result = RigPlanner.plan(_graph([_blend()]), _capability(BLEND_OK))
        self.assertEqual(result.build, ["r1"])
        self.assertEqual(result.bake, [])
        self.assertEqual(result.verify, ["r1"])
        self.assertEqual(result.counts(), {"native": 1})
        self.assertEqual([entry.severity for entry in result.report], ["info"])

    def test_an_unbuildable_record_bakes_its_target_and_says_why(self):
        result = RigPlanner.plan(_graph([_blend()]), _capability({}))
        self.assertEqual(result.build, [])
        self.assertEqual(result.bake, ["/a"])
        entry = result.report[0]
        self.assertEqual((entry.kind, entry.reason), ("baked", "no_builder"))
        # Baked warns: the motion survives, and what drove the part does not.
        self.assertEqual(entry.severity, "warn")

    def test_a_record_that_is_not_what_its_op_is_is_never_built(self):
        """A graph another tool wrote (or one of ours, by a slip) is taken for its word by no
        builder: an expression the grammar has no word for raised in the driver it became."""
        wrong = {
            "an unknown call": {"id": "r1", "shape": "channel", "op": "expr", "target": "/a.translate.x", "sources": [{"plug": "/b.k", "role": "a"}], "params": {"expr": "frobnicate(a)"}},
            "no plug": {"id": "r1", "shape": "channel", "op": "linear", "target": {"id": "/a"}, "sources": [{"plug": "/b.k", "role": "a"}]},
            "a word's own count": {"id": "r1", "shape": "channel", "op": "expr", "target": "/a.translate.x", "sources": [{"plug": "/b.k", "role": "a"}], "params": {"expr": "clamp(a)"}},
            "no chain": {"id": "r1", "shape": "transform", "op": "ik", "target": {"id": "/a"}, "sources": [{"id": "/b", "role": "goal"}]},
        }
        for name, record in wrong.items():
            with self.subTest(name):
                graph = _graph([record], nodes=["/a", "/b"])
                key = graph.records[0].key
                plan = RigPlanner.plan(graph, _capability([key]))
                self.assertEqual((plan.build, plan.report[0].reason), ([], "malformed"))

    def test_a_record_of_no_shape_at_all_costs_itself_alone(self):
        """What the checks themselves cannot read is a fault of that record's like any other:
        it raised out of the plan, and the whole rig went with it."""
        held = lambda targets: {"id": "r1", "shape": "idle", "op": "constraint", "target": {"id": "/a"}, "sources": [], "params": {"constraints": [{"type": "X", "targets": targets}]}}  # noqa: E731
        said = lambda expr: {"id": "r1", "shape": "channel", "op": "expr", "target": "/a.translate.x", "sources": [], "params": {"expr": expr}}  # noqa: E731
        solves = lambda **solve: {"id": "r1", "shape": "transform", "op": "character", "target": {"chain": ["/a"]}, "sources": [], "params": {"solves": [solve]}}  # noqa: E731
        good = _blend("good", "/b", ("/c",))
        for record in (held([[]]), held(3), solves(program="O[0] = 1.0", writes=5), solves(program="O[0] = 1.0", sources=[1]), said("1" + " + 1" * 20000), said("1\0")):
            with self.subTest(str(record)[:160]):
                graph = _graph([record, good], nodes=["/a", "/b", "/c"])
                plan = RigPlanner.plan(graph, _capability([one.key for one in graph.records]))
                self.assertEqual((plan.build, plan.bake), (["good"], [] if record["shape"] == "idle" else ["/a"]))
                self.assertEqual(plan.report[0].reason, "malformed")

    def test_a_graph_of_another_schema_version_is_not_planned(self):
        """Read as this one it would lose what it says in words this one has not."""
        graph = _graph([_blend()])
        graph.version = SCHEMA_VERSION + 1
        with self.assertRaises(RigRefusal):
            RigPlanner.plan(graph, _capability(BLEND_OK))

    def test_a_points_record_is_not_held_to_where_its_node_stands(self):
        """What is measured of a node is its place and its turn, and a skin
        sets neither: a skinned mesh that landed under another parent, its
        points exactly right, missed by 3.8 m and took its whole rig with it
        (a production module, 2026-12-15)."""
        skin = {
            "id": "s",
            "shape": "points",
            "op": "skin",
            "target": {"id": "/mesh"},
            "sources": [{"id": "/a", "role": "influence"}],
            "params": {"geometry": "mesh"},
        }
        result = RigPlanner.plan(_graph([_blend(), skin]), _capability([*BLEND_OK, "points/skin"]))
        self.assertEqual(result.build, ["r1", "s"])
        self.assertEqual(set(result.verify), {"r1"})

    def test_a_number_of_a_nodes_own_is_not_held_to_where_its_node_stands(self):
        """A docked hose's mesh turns with its dock in one app and not in the other, its points
        alike: what a rig set of its display was measured by that turn, and the whole rig
        came back baked (2026-12-22)."""

        def linear(record_id, target):
            return {"id": record_id, "shape": "channel", "op": "linear", "target": target, "sources": [{"plug": "/ctrl.dial", "role": "a"}]}

        graph = _graph([linear("own", "/a.drawn.overrideDisplayType"), linear("moves", "/b.translate.x")])
        result = RigPlanner.plan(graph, _capability(["channel/linear"]))
        self.assertEqual(result.build, ["own", "moves"])
        self.assertEqual(set(result.verify), {"moves"})


class TestNodeRule(unittest.TestCase):
    """A half-built node is the one outcome worse than a baked one."""

    def test_one_unbuildable_driver_bakes_the_others_on_that_node(self):
        # Two records drive '/a'; only `blend` has a builder.
        records = [
            _blend("r1", target="/a"),
            {
                "id": "r2",
                "shape": "transform",
                "op": "aim",
                "target": {"id": "/a", "channels": ["translate"]},
                "sources": [{"id": "/c", "role": "target"}],
            },
        ]
        result = RigPlanner.plan(_graph(records), _capability(BLEND_OK))
        self.assertEqual(result.build, [])
        self.assertEqual(result.bake, ["/a"])
        demoted = [e for e in result.report if e.reason == "node_baked"]
        self.assertEqual([e.record for e in demoted], ["r1"])

    def test_demotion_cascades_to_a_records_other_targets(self):
        # r2 is unbuildable and bakes '/b'. r1 drives BOTH '/a' and '/b', so it
        # is demoted -- which must bake '/a' as well, and that takes r3 with it.
        records = [
            {
                "id": "r1",
                "shape": "transform",
                "op": "blend",
                "target": {"chain": ["/a", "/b"], "channels": ["translate"]},
                "sources": [{"id": "/s", "role": "space", "weight": 1.0}],
                "params": {"compose": "independent"},
            },
            {
                "id": "r2",
                "shape": "transform",
                "op": "unbuildable",
                "target": {"id": "/b", "channels": ["translate"]},
                "sources": [],
            },
            _blend("r3", target="/a", sources=("/s",)),
        ]
        result = RigPlanner.plan(_graph(records), _capability(BLEND_OK))
        self.assertEqual(result.build, [])
        self.assertEqual(sorted(result.bake), ["/a", "/b"])
        self.assertEqual(
            sorted(e.record for e in result.report if e.reason == "node_baked"),
            ["r1", "r3"],
        )

    def test_a_demoted_records_verification_is_dropped_with_it(self):
        records = [
            _blend("r1", target="/a"),
            {
                "id": "r2",
                "shape": "transform",
                "op": "nope",
                "target": {"id": "/a"},
                "sources": [],
            },
        ]
        self.assertEqual(RigPlanner.plan(_graph(records), _capability(BLEND_OK)).verify, [])


class TestComponents(unittest.TestCase):
    """A rig component is the unit a consumer can honestly call 'a rig'."""

    def test_records_sharing_a_node_are_one_component_and_strangers_are_not(self):
        graph = _graph(
            [
                _blend("r1", target="/a", sources=("/ctrl",)),
                _blend("r2", target="/b", sources=("/a",)),  # reads r1's target
                _blend("r3", target="/x", sources=("/y",)),  # touches neither
            ]
        )
        self.assertEqual(graph.components(), [["r1", "r2"], ["r3"]])

    def test_records_that_only_read_one_node_are_two_rigs(self):
        """Nothing flows between two arms that follow one lead no record moves: one of them
        baked took the other with it, 118 records left of a generated rig's 432.
        Added: 2026-12-23"""
        records = [_blend("r1", target="/a", sources=("/lead",)), _blend("r2", target="/b", sources=("/lead",))]
        self.assertEqual(_graph(records).components(), [["r1"], ["r2"]])
        moved = _blend("r3", target="/lead", sources=("/root",))
        self.assertEqual(_graph([*records, moved]).components(), [["r1", "r2", "r3"]])  # what moves it feeds both

    def test_a_number_of_a_node_is_apart_from_where_the_node_stands(self):
        """What sets a control's own number moves the control nowhere, so what follows the
        control is another rig than what the number feeds; one refused driver of a number
        of an armature took every record of the armature with it.
        Added: 2026-12-23"""

        def number(record_id, target, source="/dial.x"):
            return {"id": record_id, "shape": "channel", "op": "linear", "target": target, "sources": [{"plug": source, "role": "a"}], "params": {"scale": 1.0, "offset": 0.0}}

        follows = _blend("r2", target="/hand", sources=("/ctrl",))
        weighed = {**_blend("r3", target="/foot"), "sources": [{"id": "/x", "role": "space", "weight": {"plug": "/ctrl.fk"}}]}
        self.assertEqual(_graph([number("r1", "/ctrl.fk"), follows, weighed]).components(), [["r1", "r3"], ["r2"]])
        self.assertEqual(_graph([number("r1", "/ctrl.translate.x"), follows]).components(), [["r1", "r2"]])
        self.assertEqual(_graph([number("r1", "/p.O"), number("r2", "/ctrl.rotate.x", "/p.O[3]")]).components(), [["r1", "r2"]])  # a program's
        self.assertEqual(_graph([number("r1", "/m.baseColor.r"), number("r2", "/l.gain", "/m.baseColor.r")]).components(), [["r1", "r2"]])

    def test_what_sets_a_limit_is_apart_from_what_stands_the_nodes_it_goes_by(self):
        """A limit holds the same by its record as by its keys, so one that could not be built cost its
        node a constraint that could, and what reads it its driver. Bug, fixed 2026-12-30: a limit that
        goes by a channel its own node's constraint sets."""

        def number(record_id, target, source):
            return {"id": record_id, "shape": "channel", "op": "linear", "target": target, "sources": [{"plug": source, "role": "a"}], "params": {"scale": 1.0, "offset": 0.0}}

        graph = _graph([_blend("r1"), number("r2", "/a.limit.translate.y.most", "/a.translate.x"), number("r3", "/c.dial", "/a.translate.x"), number("r4", "/a.limit.translate.z.most", "/p.O"), number("r5", "/p.O", "/b.translate.x"), number("r6", "/d.translate.x", "/a.limit.translate.y.most")])
        for node in graph.nodes:
            node.rest = {"translate": [0.0, 0.0, 0.0]} if node.id != "/p" else None  # a program stands nowhere
        self.assertEqual(graph.components(), [["r1", "r3"], ["r2"], ["r4", "r5"], ["r6"]])

    def test_a_mesh_skin_joins_nothing_and_a_curve_s_does(self):
        """A mesh's skin travels in the file and is only checked: baking its joints brings
        none back. A curve's hands its joints on to the solve that reads the curve.
        Added: 2026-12-23"""

        def skin(geometry):
            sources = [{"id": "/j1", "role": "influence"}, {"id": "/j2", "role": "influence"}]
            return {"id": "s", "shape": "points", "op": "skin", "target": {"id": "/shape"}, "sources": sources, "params": {"geometry": geometry}}

        joints = [_blend("r1", target="/j1", sources=("/x",)), _blend("r2", target="/j2", sources=("/y",))]
        self.assertEqual(_graph([*joints, skin("mesh")]).components(), [["r1"], ["r2"], ["s"]])
        self.assertEqual(_graph([*joints, skin("curve")]).components(), [["r1", "r2", "s"]])

    def test_a_points_record_is_built_on_its_sources_axes_alone(self):
        """A skinned mesh's points follow its binding, whatever frame the node
        that holds them landed in: one that had turned since it was bound
        refused its skin, and the whole rig with it (2026-12-15)."""
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        sources = [{"id": "/j1", "role": "influence"}, {"id": "/j2", "role": "influence"}]
        skin = RigRecord.from_dict(
            {"id": "s", "shape": "points", "op": "skin", "target": {"id": "/mesh"}, "sources": sources}
        )
        blend = RigRecord.from_dict(
            {"id": "b", "shape": "transform", "op": "blend", "target": {"id": "/n"}, "sources": sources[:1]}
        )
        self.assertEqual(skin.framed_ids(), ["/j1", "/j2"])
        # Bug, fixed 2026-12-24: a spline's handle, still as its file was saved, was measured where the
        # scene begins, and stood turned by the difference (37 degrees off).
        chain = {"target": {"chain": ["/a", "/a/b"], "channels": ["rotate"]}, "shape": "transform", "op": "spline_ik", "sources": [{"id": "/line", "role": "curve"}, {"id": "/ik", "role": "handle"}]}
        self.assertEqual(RigRecord.from_dict(chain).framed_ids(), ["/a", "/a/b", "/line"])
        self.assertEqual(RigRecord.from_dict(chain).stood_ids(), ["/ik"])
        self.assertEqual(RigRecord.from_dict({**chain, "op": "ik"}).stood_ids(), [], "another solve reads its handle")
        self.assertEqual(RigRecord.from_dict(chain).baked_ids()[-1], "/ik")  # keyed where the chain is
        self.assertEqual(skin.node_ids(), ["/mesh", "/j1", "/j2"])
        self.assertEqual(blend.framed_ids(), ["/n", "/j1"])

    def test_a_record_says_what_it_moves(self):
        """What stands apart from its parent because a record moves it is told by what the record
        writes: a chain laid along a curve moves its first joint, one that only turns none."""
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        def moved(op, target, **params):
            return RigRecord.from_dict({"id": "m", "shape": "transform", "op": op, "target": target, "sources": [], "params": params}).moved_ids()

        chain = {"chain": ["/a", "/a/b"], "channels": ["rotate"]}
        self.assertEqual(moved("spline_ik", chain), ["/a"])
        self.assertEqual(moved("spline_ik", chain, root_on_curve=False), [])
        self.assertEqual(moved("spline_ik", chain, carried=True), [])
        self.assertEqual(moved("ik", chain), [])
        for channels, held in ((["translate"], ["/n"]), (["rotate"], []), (["scale"], []), (["offset_parent"], ["/n"]), (["translate", "rotate"], ["/n"])):
            self.assertEqual(moved("matrix" if "offset_parent" in channels else "blend", {"id": "/n", "channels": channels}), held, channels)

    def test_a_number_of_a_nodes_own_is_told_on_no_axes(self):
        """A rig that sets what a mesh draws refused the mesh that had landed turned off its
        source's axes, and the whole rig baked with it (2026-12-22): a number that is no
        place, turn or size reads alike however its node stands, set or read."""
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        def channel(target, plug):
            return RigRecord.from_dict({"id": "c", "shape": "channel", "op": "linear", "target": target, "sources": [{"plug": plug, "role": "a"}]})

        drawn = channel("/mesh.drawn.overrideDisplayType", "/ctrl.meshDisplay")
        self.assertEqual(drawn.framed_ids(), [])
        self.assertEqual(drawn.placed_ids(), [])  # so nothing measures it by where its node stands
        self.assertEqual(drawn.node_ids(), ["/mesh", "/ctrl"])
        self.assertEqual(channel("/mesh.scale.y", "/ctrl.dial").placed_ids(), ["/mesh"])
        self.assertEqual(channel("/mesh.visibility", "/ctrl.rotate.y").framed_ids(), ["/ctrl"])
        self.assertEqual(channel("/mesh.translate.x", "/ctrl.dial").framed_ids(), ["/mesh"])
        weighed = {"id": "/j1", "role": "space", "weight": {"plug": "/ctrl.follow"}}
        blend = RigRecord.from_dict({"id": "b", "shape": "transform", "op": "blend", "target": {"id": "/n"}, "sources": [weighed]})
        self.assertEqual(blend.framed_ids(), ["/n", "/j1"])
        self.assertEqual(blend.node_ids(), ["/n", "/j1", "/ctrl"])

    def test_what_a_node_hangs_under_is_framed_where_a_place_is_told_in_it(self):
        """Where a constraint leaves its node, or how far apart it holds it, is told along the
        axes of the node's parent, which nothing else in the record names (2026-12-22)."""
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        def blend(target="/g/n", offset=None, channels=("translate", "rotate"), **params):
            source = {"id": "/j1", "role": "space", **({"offset": offset} if offset else {})}
            return RigRecord.from_dict({"id": "b", "shape": "transform", "op": "blend", "target": {"id": target, "channels": list(channels)}, "sources": [source], "params": params})

        left = blend(blend=0.5, rest={"translate": [1, 0, 0]})
        self.assertEqual((left.hung_ids(), left.framed_ids(), left.node_ids()), (["/g"], ["/g/n", "/g", "/j1"], ["/g/n", "/j1"]))
        apart = {"translate": [1, 0, 0]}
        self.assertEqual(blend(offset=apart, channels=("translate",), compose="independent").hung_ids(), ["/g"])
        self.assertEqual(blend(offset=apart, compose="matrix").hung_ids(), [])  # told in its space's own axes
        self.assertEqual(blend().hung_ids(), [])
        aim = {"id": "a", "shape": "transform", "op": "aim", "target": {"id": "/g/n", "channels": ["rotate"]}, "sources": [{"id": "/j1", "role": "target"}]}
        self.assertEqual([RigRecord.from_dict({**aim, "params": params}).hung_ids() for params in ({"blend_adds": {}}, {"blend_adds": {"rotate": [15, 0, 0]}}, {"rest": {"rotate": [15, 0, 0]}}, {})], [[], ["/g"], ["/g"], []])  # an aim its layers add to (2026-12-24)
        placed = {"id": "m", "shape": "transform", "op": "matrix", "target": {"id": "/g/n", "channels": ["offset_parent"]}, "sources": [{"id": "/j1", "role": "a"}], "params": {"expr": "a"}}
        self.assertEqual(RigRecord.from_dict(placed).framed_ids(), ["/g/n", "/g", "/j1"])  # a matrix of its parent's frame (2026-12-23)
        self.assertEqual(RigRecord.from_dict({**placed, "target": {"id": "#n", "channels": ["world"]}}).hung_ids(), [])
        self.assertEqual(blend("/n", rest={"translate": [1, 0, 0]}).hung_ids(), [])  # the top is no node

    def test_what_a_turn_is_seen_from_is_what_each_node_of_it_hangs_under(self):
        """A constraint sees its target's turn from what the target hangs under as from what its
        own node does, neither of them named in the record: a joint above that pointed another
        way was read on the bone's axes. (2026-12-24) So was the one above a joint an aim with
        no up turns. (2026-12-24)"""
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        def blend(channels, op="blend", **params):
            sources = [{"id": node, "role": "space"} for node in ("/over/lead", "/over/other", "/top")]
            return RigRecord.from_dict({"id": "b", "shape": "transform", "op": op, "target": {"id": "/g/n", "channels": channels}, "sources": sources, "params": params})

        self.assertEqual(blend(["rotate"]).seen_ids(), ["/g", "/over"])
        self.assertEqual(blend(["rotate"]).framed_ids(), ["/g/n", "/over/lead", "/over/other", "/top"])  # none is it built on
        aims = blend(["rotate"], "aim", up_ref={"kind": "vector"}), blend(["rotate"], "aim", up_ref={"kind": None})
        self.assertEqual(blend(["scale"]).seen_ids(), ["/g", "/over"])  # a size too: along the axes of both (2026-12-26)
        self.assertEqual((blend(["translate"]).seen_ids(), *(aim.seen_ids() for aim in aims)), ([], ["/g"], ["/g"]))  # an aim, up or no up: it is told in there

    def test_what_a_solve_stands_from_is_what_its_chain_hangs_in(self):
        """Bug, fixed 2026-12-26: the joint above an IK's first, of no chain of it and moved by no
        record, was named by none, so a chain was built on that joint's bone as on its axes: up to
        27 degrees off, and baked."""
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        def solve(op, *chain):
            return RigRecord.from_dict({"id": "s", "shape": "solver", "op": op, "target": {"chain": list(chain)}, "sources": [], "params": {}})

        self.assertEqual([solve(op, "/g/over/j0", "/g/over/j0/j1").seen_ids() for op in ("ik", "spline_ik")], [["/g/over"]] * 2)
        self.assertEqual(solve("spline_ik", "/j0", "/j0/j1").seen_ids(), [])  # the top is no node

    def test_an_opaque_record_joins_through_its_target_ids(self):
        graph = _graph(
            [
                _blend("r1", target="/a", sources=("/ctrl",)),
                {
                    "id": "r2",
                    "shape": "opaque",
                    "op": "opaque",
                    "target": {"ids": ["/ctrl"]},
                    "sources": [],
                },
            ]
        )
        self.assertEqual(graph.components(), [["r1", "r2"]])

    def test_a_restriction_leaves_the_excluded_record_out_of_every_component(self):
        graph = _graph(
            [
                _blend("r1", target="/a", sources=("/ctrl",)),
                _blend("r2", target="/ctrl", sources=("/root",)),  # moves what both read
                _blend("r3", target="/b", sources=("/ctrl",)),
            ]
        )
        self.assertEqual(graph.components(), [["r1", "r2", "r3"]])
        self.assertEqual(graph.components(["r1", "r3"]), [["r1"], ["r3"]])


class TestInTurn(unittest.TestCase):
    """The order a builder makes its records in."""

    def order(self, reads):
        """*reads*, ``{record: those it is made after}``, in turn."""
        graph = _graph([_blend(name, target=f"/{name}") for name in reads])
        return [one.id for one in RigGraph.in_turn(graph.records, lambda one: [graph.record(name) for name in reads[one.id] if graph.record(name)])]

    def test_each_comes_after_what_it_is_made_after(self):
        self.assertEqual(self.order({"a": ["c"], "b": [], "c": ["d"], "d": []}), ["d", "c", "a", "b"])

    def test_what_is_made_after_nothing_keeps_its_place(self):
        self.assertEqual(self.order({"b": [], "a": ["b"], "c": []}), ["b", "a", "c"])

    def test_a_loop_ends_and_leaves_none_out(self):
        self.assertEqual(self.order({"a": ["b"], "b": ["c"], "c": ["a"], "d": ["d"]}), ["c", "b", "a", "d"])

    def test_one_that_is_not_made_holds_nothing_up(self):
        graph = _graph([_blend("a"), _blend("b", target="/b")])
        self.assertEqual([one.id for one in RigGraph.in_turn(graph.records[:1], lambda one: graph.records)], ["a"])


class TestPlays(unittest.TestCase):
    """Which numbers of a node a graph gives by itself, so that they need no keys once it is built."""

    def said(self, *records):
        return RigGraph.from_dict({"records": list(records)}).plays()

    def test_a_record_plays_what_it_drives_but_what_it_skips(self):
        """Added: 2026-12-27"""
        held = {"id": "r1", "shape": "transform", "op": "blend", "target": {"id": "/a", "channels": ["translate", "rotate"]}, "params": {"skip": {"rotate": ["x", "z"]}}}
        self.assertEqual(self.said(held), {**{f"/a.translate.{axis}": "/a" for axis in "xyz"}, "/a.rotate.y": "/a"})
        self.assertEqual(self.said({"id": "r2", "shape": "channel", "op": "linear", "target": "/a.fk"}), {"/a.fk": "/a.fk"})

    def test_what_plays_over_the_nodes_own_leaves_that_to_play(self):
        """A share of a solve, and what stands a node by its parent, take the node's own channels
        beneath them. Added: 2026-12-27"""
        share = {"id": "r1", "shape": "transform", "op": "ik", "target": {"chain": ["/a", "/b"], "channels": ["rotate"]}, "params": {"blend": {"plug": "/dial.ik"}}}
        self.assertEqual(self.said(share), {})
        self.assertEqual(self.said({"id": "r2", "shape": "transform", "op": "stack", "target": {"id": "/a", "channels": ["offset_parent"]}}), {})

    def test_a_chain_laid_from_its_own_root_leaves_that_its_place(self):
        """What it lies from is where the first joint stands by its own channels, whichever channels
        it writes: they are read, so they play. Added: 2026-12-27"""
        laid = {"id": "r", "shape": "transform", "op": "spline_ik", "target": {"chain": ["/a", "/a/b"], "channels": ["translate", "rotate"]}}
        whole = self.said(laid)
        self.assertIn("/a.translate.x", whole)
        for own in ({"carried": True}, {"root_on_curve": False}):
            self.assertEqual(set(whole) - set(self.said({**laid, "params": own})), {f"/a.translate.{axis}" for axis in "xyz"})

    def test_a_splines_handle_stands_by_its_solve(self):
        """However much of the solve its chain takes: the handle is at the end of the whole of it. It was
        played frame by frame. Added: 2026-12-28"""
        laid = {"id": "r", "shape": "transform", "op": "spline_ik", "target": {"chain": ["/a", "/a/b"], "channels": ["rotate"]}, "sources": [{"id": "/line", "role": "curve"}, {"id": "/ik", "role": "handle"}]}
        stands = {f"/ik.{channel}.{axis}": "/ik" for channel in ("translate", "rotate") for axis in "xyz"}
        self.assertLessEqual(stands.items(), self.said(laid).items())
        self.assertEqual(self.said({**laid, "params": {"blend": {"plug": "/dial.ik"}}}), stands)
        lost = {"id": "lost", "shape": "opaque", "op": "opaque", "target": {"ids": ["/ik"]}, "sources": [], "params": ORIGIN}
        self.assertNotIn("/ik.translate.x", self.said(laid, lost), "but not what no record can say sets")

    def test_what_no_record_can_say_is_played_by_none(self):
        """Added: 2026-12-27"""
        lost = {"id": "lost", "shape": "opaque", "op": "opaque", "target": "/a.fk", "sources": [], "params": ORIGIN}
        self.assertEqual(self.said(lost), {})
        self.assertEqual(self.said({"id": "r", "shape": "channel", "op": "linear", "target": "/a.fk"}, lost), {}, "nor what another says beside it")


class TestRefusedNumber(unittest.TestCase):
    """A driver no app can be given names the number it sets, and freezes that alone."""

    def _planned(self, target, *records):
        from pythontk.core_utils.engines.rig_graph.rig_plan import RigPlanner

        lost = {"id": "lost", "shape": "opaque", "op": "opaque", "target": target, "sources": [], "params": ORIGIN}
        graph = _graph([lost, *records])
        self.assertEqual([error for error in graph.problems() if "lost" in error], [])
        return RigPlanner.plan(graph, _capability(BLEND_OK))

    def test_it_leaves_what_places_the_node_live(self):
        """Added: 2026-12-23"""
        placed = _blend("r1", target="/rig", sources=("/root",))
        plan = self._planned("/rig.easein", placed)
        self.assertEqual((plan.build, plan.bake), (["r1"], []))
        plan = self._planned({"ids": ["/rig"]}, placed)  # what moves the node itself is another matter
        self.assertEqual((plan.build, plan.bake), ([], ["/rig"]))
        plan = self._planned("/rig.rotate.x", placed)
        self.assertEqual((plan.build, plan.bake), ([], ["/rig"]))

    def test_it_takes_what_reads_the_number_with_it(self):
        """Added: 2026-12-23"""
        weighed = {**_blend("r1", target="/foot"), "sources": [{"id": "/x", "role": "space", "weight": {"plug": "/rig.fk"}}]}
        plan = self._planned("/rig.fk", weighed)
        self.assertEqual((plan.build, plan.bake), ([], ["/foot"]))


class TestComponentRule(unittest.TestCase):
    """The planner's component rule: a rig component is all-or-nothing.

    Measured on a production module: 119 records built and verified, none of
    them driving anything usable, because every chain's spline IK and math
    had baked underneath them. A half rig is a bake with clutter.
    """

    @staticmethod
    def _spline_ik(record_id, chain, curve, **over):
        record = {
            "id": record_id,
            "shape": "transform",
            "op": "spline_ik",
            "target": {"chain": list(chain), "channels": ["rotate"]},
            "sources": [{"id": curve, "role": "curve"}],
        }
        record.update(over)
        return record

    def _loom(self, **spline_over):
        # ctrl -> driver joint -> curve (stand-in for the skin) -> spline IK chain
        return [
            _blend("r1", target="/drv_jnt", sources=("/ctrl",)),
            _blend("r0", target="/curve", sources=("/drv_jnt",)),
            self._spline_ik("r2", ["/jnt", "/jnt/tip"], "/curve", **spline_over),
            _blend("r3", target="/other", sources=("/elsewhere",)),  # its own rig
        ]

    def test_one_unbuildable_link_bakes_its_whole_component_and_names_the_blocker(self):
        result = RigPlanner.plan(_graph(self._loom()), _capability(BLEND_OK))
        self.assertEqual(result.build, ["r3"])
        kinds = {
            e.record: (e.kind, e.reason) for e in result.report if e.kind != "native"
        }
        self.assertEqual(kinds["r2"], ("baked", "no_builder"))
        self.assertEqual(kinds["r1"], ("baked", "component"))
        self.assertEqual(kinds["r0"], ("baked", "component"))
        entry = next(e for e in result.report if e.record == "r1")
        self.assertEqual(entry.detail["blocker"], "r2")
        self.assertEqual(entry.detail["blocker_reason"], "no_builder")
        self.assertEqual(entry.detail["component"], 3)
        for node in ("/drv_jnt", "/curve", "/jnt"):
            self.assertIn(node, result.bake)
        # the cascaded records are no longer measured; the complete rig still is
        self.assertEqual(set(result.verify), {"r3"})

    def test_a_component_that_bakes_entirely_by_itself_is_not_reported_twice(self):
        records = [self._spline_ik("r2", ["/jnt"], "/curve")]
        result = RigPlanner.plan(_graph(records), _capability(BLEND_OK))
        self.assertEqual([e.reason for e in result.report], ["no_builder"])


class TestCycles(unittest.TestCase):
    """A cycle the rigger meant still plays once baked — it is only frozen."""

    def test_a_two_node_cycle_bakes_both_and_reports_once_per_record(self):
        records = [
            _blend("r1", target="/a", sources=("/b",)),
            _blend("r2", target="/b", sources=("/a",)),
        ]
        result = RigPlanner.plan(_graph(records), _capability(BLEND_OK))
        self.assertEqual(result.build, [])
        self.assertEqual(sorted(result.bake), ["/a", "/b"])
        self.assertEqual(sorted(result.counts()), ["cyclic"])
        self.assertEqual({entry.severity for entry in result.report}, {"warn"})

    def test_a_self_edge_is_a_cycle(self):
        result = RigPlanner.plan(
            _graph([_blend("r1", target="/a", sources=("/a",))]), _capability(BLEND_OK)
        )
        self.assertEqual(result.report[0].kind, "cyclic")

    # ---- a node read by its own channel while the rig moves what holds it (15.26)
    @staticmethod
    def _reads(record_id, plug, target):
        return {"id": record_id, "shape": "channel", "op": "expr", "target": target, "sources": [{"plug": plug, "role": "a"}], "params": {"expr": "a"}}

    def test_a_node_read_by_its_own_channel_while_the_rig_moves_what_holds_it(self):
        # A solver reads a control's turn and turns the group the control hangs under.
        held = _graph([self._reads("s", "/rig/grp/ctl.rotate.x", "/rig/grp.rotate.x")])
        self.assertEqual(held.carried_reads(), {"/rig/grp/ctl"})
        # ...or drives what another record moves that group by.
        far = _graph([self._reads("s", "/rig/grp/ctl.rotate.x", "/lead.translate.x"), _blend("r", target="/rig", sources=("/lead",))])
        self.assertEqual(far.carried_reads(), {"/rig/grp/ctl"})

    def test_a_joint_read_while_the_joint_over_it_moves_is_none(self):
        """Bug, fixed 2026-12-24: a driver of one bone by the bone under it made one armature of
        every object the rig reads or drives, though an armature's bones are read apart."""
        records = [self._reads("s", "/rig/hip/knee.translate.x", "/rig/hip.scale.x"), self._reads("o", "/rig/hip/knee.translate.x", "/other.translate.x")]
        graph = _graph(records)
        for node in graph.nodes:
            node.kind = "" if node.id == "/other" else "joint"
        self.assertEqual(graph.carried_reads(), set())
        records[0]["target"] = "/rig.scale.x"  # what the skeleton hangs under is an object
        graph = _graph(records)
        graph.node("/rig/hip/knee").kind = "joint"
        self.assertEqual(graph.carried_reads(), {"/rig/hip/knee"})

    def test_a_read_nothing_carries_is_none(self):
        for records in (
            [self._reads("s", "/rig/grp/ctl.rotate.x", "/rig/other.rotate.x")],  # beside it, not over it
            [self._reads("s", "/rig/grp/ctl.follow", "/rig/grp.rotate.x")],  # a property a person made
            [self._reads("s", "/rig/grp.rotate.x", "/rig/grp.rotate.y")],  # its own other channel
            [_blend("r", target="/rig/grp", sources=("/rig/grp/ctl",))],  # where it stands, whole: a loop anywhere
        ):
            with self.subTest(records=records[0]["sources"]):
                self.assertEqual(_graph(records).carried_reads(), set())

    def test_a_curve_whose_length_is_measured_is_read_for_its_shape(self):
        """A record that measures a curve's length reads its geometry, as one that follows
        it does: the curve is no transform a rig reads, and no control. A hose's IK curve,
        which its stretch drivers measure, came back tagged as a controller. Fixed: 2026-12-19"""
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        measured = {"measure": "arc_length", "id": "/rig/way", "space": "/rig", "role": "a"}
        record = RigRecord.from_dict(
            {"id": "s", "shape": "channel", "op": "expr", "target": "/rig/jnt.scale.y", "sources": [measured, {"plug": "/rig/ctl.stretch", "role": "b"}], "params": {"expr": "a * b"}}
        )
        self.assertEqual(record.shape_ids(), ["/rig/way"])
        far = RigRecord.from_dict({"id": "d", "shape": "channel", "op": "expr", "target": "/rig/jnt.scale.y", "sources": [{"measure": "distance", "id": "/rig/a", "to": "/rig/b", "role": "a"}], "params": {"expr": "a"}})
        self.assertEqual(far.shape_ids(), [])  # where two nodes stand is no shape

    AIM_OK = ("transform/aim", "channel/curve")

    @staticmethod
    def _aim(record_id, target, at):
        return {
            "id": record_id,
            "shape": "transform",
            "op": "aim",
            "target": {"id": target, "channels": ["rotate"]},
            "sources": [{"id": at, "role": "target"}],
            "params": {"aim_axis": [1.0, 0.0, 0.0]},
        }

    def test_ends_aiming_at_each_other_are_not_a_cycle(self):
        """Bug: a piston's two ends each aim at the other, so the planner,
        reading nodes, found a cycle and baked the whole Telescope Rig. Each
        reads the other's position and writes its own rotation: no channel
        closes the loop, and a scale driven by their distance adds none.
        Fixed: 2026-12-14"""
        records = [
            self._aim("r1", "/base", "/end"),
            self._aim("r2", "/end", "/base"),
            {
                "id": "r3",
                "shape": "channel",
                "op": "curve",
                "target": "/seg.scale.y",
                "sources": [{"measure": "distance", "id": "/base", "to": "/end", "role": "a"}],
                "params": {"points": [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], "interp": "linear"},
            },
        ]
        result = RigPlanner.plan(_graph(records), _capability(self.AIM_OK))
        self.assertEqual(sorted(result.build), ["r1", "r2", "r3"])
        self.assertNotIn("cyclic", result.counts())

    def test_a_loop_its_channels_close_is_still_a_cycle(self):
        # An aim reading the position its own target's blend writes from it.
        records = [
            self._aim("r1", "/a", "/b"),
            _blend("r2", target="/b", sources=("/a",), params={"compose": "matrix"}),  # reads /a whole
        ]
        result = RigPlanner.plan(
            _graph(records), _capability([*self.AIM_OK, *BLEND_OK])
        )
        self.assertEqual(result.build, [])
        self.assertEqual(sorted(result.counts()), ["cyclic"])

    def test_another_app_s_constraints_close_a_loop_by_what_they_move(self):
        """Bug: two bones that track each other were a loop to the planner, which held another
        app's constraints to read a node whole and to move it whole: both were baked. One reads
        its target's place, and one that says it *stays* moves its node nowhere. Fixed: 2026-12-24"""

        def held(record_id, target, at, stays):
            places = [{"role": f"I{1 + k}", "id": at, "measure": "place", "part": f"t{axis}"} for k, axis in enumerate("xyz")]
            one = {"type": "TRANSFORM", "influence": "I0", "settings": {}, "target": "I1", **({"stays": True} if stays else {})}
            params = {"program": "\n".join(f"O[{k}] = I[0] + I[1] + I[2] + I[3]" for k in range(12)), "constraints": [one]}
            return {"id": record_id, "shape": "transform", "op": "stack", "target": {"id": target, "channels": ["offset_parent"]}, "sources": [{"role": "I0", "weight": 1.0}, *places], "params": params}

        for stays, baked in (((True, True), []), ((False, True), []), ((False, False), ["/a", "/b"])):
            with self.subTest(stays=stays):
                graph = _graph([held("r1", "/a", "/b", stays[0]), held("r2", "/b", "/a", stays[1])])
                self.assertEqual(sorted(RigPlanner.plan(graph, _capability(("transform/stack",))).bake), baked)
        # One that a parent of theirs would carry is read whole, as any other record reads it.
        graph = _graph([held("r1", "/a", "/b", True), _blend("r2", target="/b", sources=("/a",), params={"compose": "matrix"})])
        self.assertEqual(sorted(RigPlanner.plan(graph, _capability(("transform/stack", *BLEND_OK))).counts()), ["cyclic"])

    def test_a_long_chain_is_not_a_cycle_and_does_not_exhaust_the_stack(self):
        # Iterative Tarjan: a deep rig must not hit the recursion limit.
        depth = 3000
        records = [
            _blend(f"r{i}", target=f"/n{i + 1}", sources=(f"/n{i}",))
            for i in range(depth)
        ]
        result = RigPlanner.plan(_graph(records), _capability(BLEND_OK))
        self.assertEqual(len(result.build), depth)
        self.assertEqual(result.bake, [])

    def test_a_diamond_is_not_a_cycle(self):
        records = [
            _blend("r1", target="/b", sources=("/a",)),
            _blend("r2", target="/c", sources=("/a",)),
            _blend("r3", target="/d", sources=("/b",)),
            _blend("r4", target="/d2", sources=("/c",)),
        ]
        result = RigPlanner.plan(_graph(records), _capability(BLEND_OK))
        self.assertEqual(len(result.build), 4)

    def test_an_opaque_record_creates_no_dependency_edge(self):
        # It states that nothing is known, which is no dependency, so it can manufacture no cycle.
        graph = _graph([{"id": "r2", "shape": "opaque", "op": "opaque", "target": {"ids": ["/a"]}, "params": ORIGIN}], nodes=["/a"])
        self.assertEqual(graph.problems(), [])
        result = RigPlanner.plan(graph, _capability(BLEND_OK))
        self.assertNotIn("cyclic", result.counts())


class TestModelExtras(unittest.TestCase):
    """The parts of the document contract nothing else exercises."""

    def test_a_nodes_parent_is_derived_from_its_path(self):
        # The spec has no `parent` field on purpose -- a second spelling of the
        # hierarchy is a second thing to keep consistent.
        graph = RigGraph.from_dict(
            {
                "version": SCHEMA_VERSION,
                "nodes": [{"id": "/rig/ctrls/ctrl_L"}],
                "records": [],
            }
        )
        self.assertEqual(graph.node("/rig/ctrls/ctrl_L").parent, "/rig/ctrls")

    def test_a_record_says_every_time_a_value_of_it_is_keyed_at(self):
        # Where a check has to look: a strength alike at both ends of the scene says
        # nothing there of what it does between. Added: 2026-12-21
        def keyed(*times):
            flat = [[0.0, 0.0] for _ in times]
            return {"keys": {"times": list(times), "values": [0.0] * len(times), "in": flat, "out": flat}}

        record = RigGraph.from_dict(_graph([
            {"id": "r1", "shape": "transform", "op": "blend", "target": {"id": "/a"}, "params": {"blend": keyed(1.0, 9.0)},
             "sources": [{"id": "/b", "role": "space", "weight": keyed(1.0, 12.0)}, {"id": "/c", "role": "space", "weight": 0.5}]},
        ], nodes=["/a", "/b", "/c"]).to_dict()).records[0]  # fmt: skip
        self.assertEqual(record.keyed_times(), [1.0, 9.0, 12.0])

    def test_a_record_carries_what_its_source_calls_it(self):
        # A constraint or IK handle returns under its own name: each converter names
        # what it builds after what the other app called it. Unnamed, none is written.
        records = [
            {"id": "r1", "shape": "transform", "op": "blend", "target": {"id": "/a"},
             "sources": [{"id": "/b", "role": "space"}], "name": "a_pointConstraint1"},
            {"id": "r2", "shape": "transform", "op": "blend", "target": {"id": "/b"},
             "sources": [{"id": "/a", "role": "space"}]},
        ]  # fmt: skip
        again = RigGraph.from_dict(_graph(records, nodes=["/a", "/b"]).to_dict())
        self.assertEqual([r.name for r in again.records], ["a_pointConstraint1", ""])
        self.assertNotIn("name", again.records[1].to_dict())

class TestCoverage(unittest.TestCase):
    """An omitted driver is indistinguishable from "this node is free" — so an
    extractor has to PROVE it accounted for what it saw, not promise it."""

    CENSUS = {"parentConstraint": 217, "multMatrix": 196, "ikHandle": 7}

    def _graph_with(self, provenance):
        return RigGraph.from_dict(
            {
                "version": SCHEMA_VERSION,
                "source": {"census": self.CENSUS},
                "nodes": [{"id": "/a"}],
                "records": [
                    {
                        "id": f"r{i}",
                        "shape": "transform",
                        "op": "blend",
                        "target": {"id": "/a"},
                        "provenance": [entry],
                    }
                    for i, entry in enumerate(provenance)
                ],
            }
        )

    def test_an_extractor_that_saw_more_than_it_emitted_is_caught(self):
        # The measured production shape: every constraint read, the whole
        # matrix graph silently skipped.
        graph = self._graph_with(
            [f"parentConstraint:c{i}" for i in range(217)]
            + [f"ikHandle:h{i}" for i in range(7)]
        )
        coverage = graph.coverage()
        self.assertEqual(coverage["seen"], 420)
        self.assertEqual(coverage["accounted"], 224)
        self.assertEqual(coverage["unaccounted"], 196)
        self.assertEqual(coverage["by_type"], {"multMatrix": 196})

    def test_full_coverage_leaves_nothing_unaccounted(self):
        graph = self._graph_with(
            [f"parentConstraint:c{i}" for i in range(217)]
            + [f"multMatrix:m{i}" for i in range(196)]
            + [f"ikHandle:h{i}" for i in range(7)]
        )
        self.assertEqual(graph.coverage()["unaccounted"], 0)
        self.assertEqual(graph.coverage()["by_type"], {})

    def test_an_opaque_record_counts_as_accounted_for(self):
        # Opaque is the whole point: it says "I saw this and cannot describe
        # it", which is a world away from saying nothing.
        graph = RigGraph.from_dict(
            {
                "version": SCHEMA_VERSION,
                "source": {"census": {"rivet": 2}},
                "nodes": [{"id": "/a"}],
                "records": [
                    {
                        "id": "r1",
                        "shape": "opaque",
                        "op": "opaque",
                        "target": {"ids": ["/a"]},
                        "provenance": ["rivet:rv1", "rivet:rv2"],
                    }
                ],
            }
        )
        self.assertEqual(graph.coverage()["unaccounted"], 0)

    def test_no_census_means_the_graph_cannot_make_the_promise(self):
        graph = _graph([_blend()])
        self.assertEqual(graph.coverage()["seen"], 0)

    def test_two_records_reading_one_node_do_not_cover_a_second(self):
        # Counting occurrences instead of distinct nodes let one constraint
        # stand in for another and reported unaccounted=0 while a real driver
        # was never read -- the exact false negative this function exists for.
        graph = RigGraph.from_dict(
            {
                "version": SCHEMA_VERSION,
                "source": {"census": {"parentConstraint": 2}},
                "nodes": [{"id": "/a"}],
                "records": [
                    {
                        "id": "r1",
                        "shape": "transform",
                        "op": "blend",
                        "target": {"id": "/a"},
                        "provenance": ["parentConstraint:c1"],
                    },
                    {
                        "id": "r2",
                        "shape": "transform",
                        "op": "blend",
                        "target": {"id": "/a"},
                        "provenance": ["parentConstraint:c1"],
                    },
                ],
            }
        )
        coverage = graph.coverage()
        self.assertEqual(coverage["accounted"], 1)
        self.assertEqual(coverage["by_type"], {"parentConstraint": 1})

    def test_provenance_for_a_type_the_census_never_mentioned_is_surfaced(self):
        # An extractor contradicting itself: neither number can be trusted.
        graph = self._graph_with(["rivet:rv1"])
        self.assertEqual(graph.coverage()["uncensused"], {"rivet": 1})

    def test_a_namespaced_node_keeps_its_colons(self):
        # `ns:con1` -- only the FIRST colon separates the type.
        graph = self._graph_with(["parentConstraint:ns:con1"])
        self.assertEqual(graph.coverage()["by_type"]["parentConstraint"], 216)

    def test_provenance_survives_a_round_trip(self):
        graph = self._graph_with(["parentConstraint:c0"])
        again = RigGraph.from_dict(graph.to_dict())
        self.assertEqual(again.records[0].provenance, ["parentConstraint:c0"])


class TestPreFlight(unittest.TestCase):
    """The whole point: an honest summary before anything is written."""

    def test_the_report_summarises_without_a_dcc(self):
        records = [
            _blend("r1", target="/a"),
            {
                "id": "r2",
                "shape": "points",
                "op": "wire",
                "target": {"id": "/m"},
                "sources": [{"id": "/w", "role": "wire"}],
            },
        ]
        result = RigPlanner.plan(_graph(records), _capability(BLEND_OK))
        self.assertEqual(result.counts(), {"native": 1, "baked": 1})
        self.assertIn("no_builder", [entry.reason for entry in result.report if entry.severity == "warn"])

    def test_the_plan_serialises_to_plain_values(self):
        result = RigPlanner.plan(_graph([_blend()]), _capability({}))
        data = result.to_dict()
        self.assertEqual(data["bake"], ["/a"])
        self.assertEqual(data["report"][0]["kind"], "baked")
        self.assertEqual(data["report"][0]["severity"], "warn")


class TestRigVerify(unittest.TestCase):
    """§9.4: verification is a step, not a hope -- and ONE implementation.

    The exporter, the importer and the tests all compare sampled world points
    through this, so the number a ``diverged`` report entry carries is the same
    number everywhere. Pure math over point arrays: the DCC contributes only a
    sampler.
    """

    def setUp(self):
        from pythontk import RigVerify

        self.verify = RigVerify
        self.tri = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]

    def test_identical_points_measure_zero_everywhere(self):
        m = self.verify.compare(self.tri, list(self.tri))
        self.assertEqual(
            (m["worst"], m["rigid"], m["residual"], m["count"]), (0.0, 0.0, 0.0, 3)
        )

    def test_a_range_is_looked_at_between_its_ends(self):
        """Bug, fixed 2026-12-23: a rig was held to its two ends alone, so one that parted from
        its source in between was kept."""
        self.assertEqual(self.verify.frames(1, 24), [1.0, 7.0, 12.0, 18.0, 24.0])
        self.assertEqual(self.verify.frames(10, 11), [10.0, 11.0])
        self.assertEqual(self.verify.frames(5, 5), [5.0])

    def test_a_pure_translation_is_all_placement_and_no_shape(self):
        # Every point moved by the same vector: the rigid part IS the move and
        # the residual (shape) part is nothing -- the split the return leg's
        # 0.0126 / 0.0605 mm reading depends on.
        moved = [(x + 3.0, y, z) for x, y, z in self.tri]
        m = self.verify.compare(self.tri, moved)
        self.assertAlmostEqual(m["worst"], 3.0)
        self.assertAlmostEqual(m["rigid"], 3.0)
        self.assertAlmostEqual(m["residual"], 0.0)

    def test_one_moved_point_shows_up_as_shape_not_placement(self):
        moved = list(self.tri)
        moved[2] = (0.0, 1.0, 3.0)
        m = self.verify.compare(self.tri, moved)
        self.assertAlmostEqual(m["worst"], 3.0)
        self.assertAlmostEqual(m["rigid"], 1.0)  # the mean delta is (0, 0, 1)
        self.assertGreater(m["residual"], 1.9)

    def test_a_point_count_mismatch_is_a_topology_failure_not_a_distance(self):
        with self.assertRaises(ValueError):
            self.verify.compare(self.tri, self.tri[:2])

    def test_a_verdict_carries_both_numbers(self):
        ok = self.verify.verdict(0.05, tolerance=0.1)
        bad = self.verify.verdict(1.24, tolerance=0.1)
        self.assertTrue(ok["passed"])
        self.assertFalse(bad["passed"])
        self.assertEqual((bad["measured"], bad["tolerance"]), (1.24, 0.1))

    def test_what_is_no_number_is_the_worst_of_all(self):
        """Python's `max` passes over a value that is no number, wherever it stands but first.
        Bug, fixed 2026-12-23: a rig that stood at no place at all measured 0 and was kept."""
        nan = math.nan
        self.assertEqual(self.verify.worst([0.5, 2.0, 1.0]), 2.0)
        for gaps in ([nan, 1.0], [1.0, nan], [1.0, nan, 2.0]):
            self.assertEqual(self.verify.worst(gaps), math.inf)
        with self.assertRaises(ValueError):  # nothing measured is no measure of 0
            self.verify.worst([])
        measured = self.verify.compare(self.tri, [self.tri[0], (nan, 0.0, 0.0), self.tri[2]])
        self.assertEqual((measured["worst"], measured["residual"]), (math.inf, math.inf))
        self.assertFalse(self.verify.verdict(measured["worst"], tolerance=0.1)["passed"])
        still, lost = [(1, 0, 0), (0, 1, 0), (0, 0, 1)], [(1, 0, 0), (0, nan, 0), (0, 0, 1)]
        self.assertEqual(self.verify.turn_gap(still, still, still, lost, 1.0), math.inf)


class TestRigVerifyPlan(unittest.TestCase):
    """The verify-and-demote loop is ONE implementation; a DCC contributes only
    a sampler. A record with nothing measurable is reported, never passed."""

    def _result(self):
        return {
            "built": ["r1", "r2", "r3"],
            "baked": [],
            "verify": ["r1", "r2", "r3"],
            "report": [
                {"kind": "native", "record": "r1", "nodes": ["/a"]},
                {"kind": "native", "record": "r2", "nodes": ["/b"]},
                {"kind": "native", "record": "r3", "nodes": ["/skel/bone"]},
            ],
        }

    def test_a_miss_demotes_with_numbers_and_takes_the_build_back(self):
        from pythontk import RigVerify

        removed = []
        # Source is cm, Y-up; the target is m, Z-up: (x, y, z)cm -> (x, -z, y)/100 m.
        samples = {"/a": {"1": [100.0, 0.0, 0.0]}, "/b": {"1": [0.0, 100.0, 0.0]}}
        got = {
            "/a": (1.0, 0.0, 0.0),
            "/b": (0.0, 0.0, 0.0),
        }  # /b is 1 m off (want (0, 0, 1))
        result = self._result()
        demoted = RigVerify.verify_plan(
            result,
            samples,
            lambda node_id, frame: got.get(node_id),
            source_unit="cm",
            source_up_axis="y",
            remove=removed.append,
        )
        self.assertEqual(demoted, ["r2"])
        self.assertEqual(result["built"], ["r1", "r3"])
        self.assertIn("/b", result["baked"])
        self.assertEqual(removed, ["r2"])
        entry = next(e for e in result["report"] if e["kind"] == "diverged")
        self.assertEqual(entry["record"], "r2")
        self.assertAlmostEqual(entry["detail"]["measured"], 1.0)
        self.assertAlmostEqual(entry["detail"]["tolerance"], 0.01)  # a centimeter, in meters

    def test_a_node_that_stands_at_no_place_is_a_miss(self):
        """Bug, fixed 2026-12-23: a place that is no number measured as 0, so its rig was kept."""
        from pythontk import RigVerify

        lost, still = (math.nan,) * 3, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        for spot, axes in ((lost, still), ((0.0, 0.0, 0.0), [lost] * 3)):
            result = self._result()
            demoted = RigVerify.verify_plan(
                result, {"/a": {"1": [0.0, 0.0, 0.0], "2": [0.0, 0.0, 0.0]}}, lambda _node, frame: spot if frame == 2 else (0.0, 0.0, 0.0),
                axes={"/a": {"1": still, "2": still}}, sample_axes=lambda _node, frame: axes if frame == 2 else still, remove=lambda _record: None,
            )  # fmt: skip
            self.assertEqual(demoted, ["r1"])

    def test_what_stands_flat_at_every_frame_is_told_by_its_shape(self):
        """Bugs, fixed 2026-12-30: a node under one sized to nothing has no turn a first frame tells, so nothing was measured
        of it, and a rig that sized it three times over was kept. Its axes may be some length each, all in line but for
        what singles leave: each lay on any other, and one that stood right was off by how much longer the two were."""
        from pythontk import RigVerify

        square = [[100.0 * (row == at) for at in range(3)] for row in range(3)]
        # Read off an object of Blender's held by a Copy Location under one of the size (1, 0, 0), and off its node of Maya's.
        in_line = [[30.90343475341797, 15.378698706626892, -38.94321620464325], [-31.491506099700928, -15.671345591545105, 39.68428075313568], [45.741039514541626, 22.762443125247955, -57.64094591140747]]
        its_node = [[30.903435335228114, 15.37869942551147, -38.94321580817579], [-31.49150987788508, -15.671347201824696, 39.68428273414934], [45.74104196024841, 22.762444630694976, -57.64094667876921]]
        flats = [[[part * size for part, size in zip(axis, flat)] for axis in square] for flat in ((1, 1, 1e-12), (1, 0, 1), (1, 1e-12, 1e-12), (0, 1, 0), (0, 0, 0))]
        for stands, singles in (*zip(flats, flats), (in_line, its_node)):
            for got, right in ((singles, True), ([[3.0 * part for part in axis] for axis in stands], not any(map(any, stands)))):
                with self.subTest(stands=stands, right=right):
                    result, frames = self._result(), {"1": stands, "2": stands}
                    demoted = RigVerify.verify_plan(
                        result, {"/a": {frame: [0.0, 0.0, 0.0] for frame in frames}}, lambda _node, _frame: (0.0, 0.0, 0.0), source_unit="cm", target_unit="cm",
                        source_up_axis="y", target_up_axis="y", axes={"/a": frames}, sample_axes=lambda _node, frame: got if frame == 2 else singles, remove=lambda _record: None,
                    )  # fmt: skip
                    self.assertEqual(demoted, [] if right else ["r1"])

    @staticmethod
    def _spun(*degrees_):
        """The three axes of what is turned by *degrees_* about x, y and z in turn."""
        out = [[float(row == at) for at in range(3)] for row in range(3)]
        for axis, angle in enumerate(degrees_):
            c, s, (i, j) = math.cos(math.radians(angle)), math.sin(math.radians(angle)), ((1, 2), (2, 0), (0, 1))[axis]
            out = [[c * v[at] - s * v[j] if at == i else c * v[at] + s * v[i] if at == j else v[at] for at in range(3)] for v in out]
        return out

    def _judged(self, want, got, sizes, before=None, off=(0, 0, 0)):
        """Whether a record that turns ``/a`` as *got* where its source plays *want*, a turn a frame, under a parent of *sizes*
        (one, or one a frame), is kept: the target names its axes by a turn of its own and holds singles. *before*: its
        frame, and the source's own turn and the target's there, before the build, which turned it by *off* at every frame."""
        from pythontk import RigVerify

        rest, built = self._spun(37, 20, 55), self._spun(*off)
        built = [[sum(row[k] * built[k][at] for k in range(3)) for at in range(3)] for row in rest]
        sizes = dict.fromkeys(want, sizes) if isinstance(sizes, tuple) else sizes

        def stands(turn, size, by=((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            return [[100.0 * sum(by[row][k] * turn[k][at] for k in range(3)) * size[at] for at in range(3)] for row in range(3)]

        single = lambda axes: [[struct.unpack("f", struct.pack("f", v))[0] for v in axis] for axis in axes]  # noqa: E731
        axes = {str(at): stands(self._spun(*want[at]), sizes[at]) for at in want}
        kept, landed = {}, {}
        if before is not None:
            at, own, there = before
            kept, landed = {"/a": (at, single(stands(self._spun(*there), sizes[at], rest)))}, {"/a": {"axes": stands(self._spun(*own), sizes[at])}}
        return not RigVerify.verify_plan(
            self._result(), {"/a": {frame: [0.0, 0.0, 0.0] for frame in axes}}, lambda _node, _frame: (0.0, 0.0, 0.0), source_unit="cm", target_unit="cm",
            source_up_axis="y", target_up_axis="y", axes={"/a": axes}, sample_axes=lambda _node, frame: single(stands(self._spun(*got[frame]), sizes[frame], built)),
            remove=lambda _record: None, before=kept, landed=landed,
        )  # fmt: skip

    def test_a_turn_in_a_flat_frame_is_measured_in_the_plane_that_is_left(self):
        """Bug, fixed 2026-12-30: under one sized to all but nothing along an axis no frame tells how a node is turned, and what its
        axes make of a ball is the same whichever way: one that stood still where Maya turns it 46 degrees was kept."""
        frames = (1, 6, 12, 18, 24)
        plays, still, other = ({at: (30 + (at - 1) * by, 25, 20 + (at - 1) * more) for at in frames} for by, more in ((2, 0), (0, 0), (2, 3)))
        for flat in (1.0, 1e-2, 1e-4, 1e-5, 1e-6, 1e-8, 1e-12, 0.0):
            for got, right in ((plays, True), (still, False), (other, False)):
                with self.subTest(flat=flat, right=right):
                    self.assertEqual(self._judged(plays, got, (1.0, 1.0, flat)), right)

    def test_a_turn_wrong_alike_at_every_frame_is_told_of_what_pops_in(self):
        """Bug, fixed 2026-12-30: of a node with no size at the frame it stood at before the build nothing was kept of how it stood
        there, or was not told by it, so a turn its record makes at every frame alike passed as the way its axes are named."""
        frames = (1, 6, 12, 18, 24)
        plays = {at: (30 + (at - 1) * 2, 25, 20) for at in frames}
        for size, (first, *_rest) in (((1e-12,) * 3, frames), ((2.0**-27,) * 3, frames), ((0.0,) * 3, frames), ((1.0,) * 3, frames)):
            sizes = {at: size if at < 12 else (1.0, 1.0, 1.0) for at in frames}
            own = plays[first]
            for off, right in ((0, True), (15, False)):
                with self.subTest(size=size[0], right=right):
                    self.assertEqual(self._judged(plays, plays, sizes, (first, own, own), (0, off, 0)), right or not any(size))
        self.assertEqual([self._judged(plays, plays, (1.0, 1.0, 1e-8), (1, plays[1], plays[1]), (0, off, 0)) for off in (0, 15)], [True, False])

    def test_what_has_no_size_at_any_frame_is_alike_however_little_each_side_holds(self):
        """Bug, fixed 2026-12-30: one side holds a size of 0 as 0 and the other as a trillionth, and how far they are apart was
        told by how long the node was before the build, itself a trillionth: a rig that stood it right was taken back."""
        from pythontk import RigVerify

        turn = self._spun(37, 20, 55)
        sized = lambda *size: [[100.0 * v * by for v in axis] for axis, by in zip(turn, size)]  # noqa: E731
        for name, was, want, got, alike in (
            ("none", (1e-12,) * 3, (0.0,) * 3, (1e-12,) * 3, True), ("none, held as more", (1e-12,) * 3, (0.0,) * 3, (3 * 2.0**-27,) * 3, True),
            ("along an axis", (1.0, 1e-12, 2.0), (1.0, 0.0, 2.0), (1.0, 1e-12, 2.0), True), ("one has a size", (1e-12,) * 3, (0.0,) * 3, (1.0,) * 3, False),
            ("it has one along that axis", (1.0, 1e-12, 2.0), (1.0, 0.0, 2.0), (1.0, 0.5, 2.0), False),
        ):  # fmt: skip
            for before in ((sized(*was), sized(*was)), None):
                with self.subTest(name=name, before=before is not None):
                    self.assertEqual(max(RigVerify.gaps([(sized(*want), sized(*got))] * 3, 100.0, before)) < 0.1, alike)

    def test_a_size_wrong_alike_at_every_frame_is_told_of_what_pops_in(self):
        """Bug, fixed 2026-12-30: the size of a node with none at the frame it stood at before the build was held to the first one
        its record gave it, so a record that sized it three times over passed, or one that never sized it."""
        from pythontk import RigVerify

        turn, least, landed = self._spun(37, 20, 55), 1e-12, 2.0**-27
        sized = lambda *size: [[100.0 * v * by for v in axis] for axis, by in zip(turn, size)]  # noqa: E731
        for name, there, by, right in (
            ("as it is", (least,) * 3, (1.0,) * 3, True), ("three times over", (least,) * 3, (3.0,) * 3, False), ("never", (least,) * 3, (least,) * 3, False),
            ("held as more", (landed,) * 3, (1.0,) * 3, True), ("held as more, wrong", (landed,) * 3, (1.5,) * 3, False),
            ("half as long, as a bone bound at two", (0.5 * least,) * 3, (0.5,) * 3, True), ("along an axis", (1.0, least, 1.0), (1.0, 3.0, 1.0), False),
        ):  # fmt: skip
            was = [v if v < 1e-6 else 1.0 for v in there]
            own = tuple(least if v < 1e-6 else 1.0 for v in was)
            stands = [(sized(*size), sized(*(a * b if a == 1.0 else c for a, b, c in zip(size, by, there)))) for size in (own, own, (1.0,) * 3, (1.0,) * 3)]
            with self.subTest(name=name):
                self.assertEqual(max(RigVerify.gaps(stands, 100.0, (sized(*own), sized(*there)))) < 0.1, right)

    def test_what_hangs_under_a_miss_is_measured_again_without_it(self):
        """A node stands as far off as what it hangs under, so its own record was taken back
        for the other's miss, 34 of a generated rig's 66.
        Added: 2026-12-23"""
        from pythontk import RigVerify

        for own, gone in ((0.0, ["r1"]), (0.25, ["r1", "r2"])):
            removed = []

            def stands(node_id, _frame):
                over = 0.0 if "r1" in removed else 1.0
                return ({"/a": over, "/a/c/b": over + own}.get(node_id, 0.0), 0.0, 0.0)

            result = self._result()
            result["report"][1]["nodes"] = ["/a/c/b"]
            samples = {name: {"1": [0.0, 0.0, 0.0]} for name in ("/a", "/a/c/b", "/skel/bone")}
            demoted = RigVerify.verify_plan(result, samples, stands, source_unit="cm", source_up_axis="y", remove=removed.append)
            self.assertEqual((demoted, removed), (gone, gone))
            measured = {e["record"]: e["detail"]["measured"] for e in result["report"] if e["kind"] == "diverged"}
            self.assertEqual(measured, dict(zip(gone, (1.0, own))))

    def test_a_miss_is_built_another_way_before_it_is_taken_back(self):
        """A target with a second way of saying a record (``again``) is asked for it of each
        record that missed, and of no other: measured once more, one that then holds stays and
        one that still misses goes. Added: 2026-12-21"""
        from pythontk import RigVerify

        samples = {name: {"1": [0.0, 0.0, 0.0]} for name in ("/a", "/b", "/skel/bone")}
        for second, kept in ((0.0, ["r1", "r2", "r3"]), (2.0, ["r1", "r3"]), (None, ["r1", "r3"])):
            with self.subTest(second=second):
                got, asked, removed, result = {"/b": 1.0}, [], [], self._result()

                def again(record_ids):
                    asked.extend(record_ids)
                    if second is None:
                        return {}
                    got["/b"] = second
                    return dict.fromkeys(record_ids)

                RigVerify.verify_plan(
                    result,
                    samples,
                    lambda node_id, frame: (got.get(node_id, 0.0), 0.0, 0.0),
                    source_unit="cm",
                    source_up_axis="y",
                    remove=removed.append,
                    again=again,
                )
                self.assertEqual((result["built"], asked, removed), (kept, ["r2"], [] if "r2" in kept else ["r2"]))

    def test_a_chain_another_record_stretches_is_built_another_way(self):
        """The solve of a chain whose first joint a stretch moves too was held to hang under the
        stretch, so it was never asked for its second way, and the rig was baked.
        Bug, fixed 2026-12-25: a stretched arm under a control sized unevenly."""
        from pythontk import RigVerify

        got, asked, removed, result = {"/a": 1.0, "/a/b": 1.0}, [], [], self._result()
        result["report"][0]["nodes"], result["report"][1]["nodes"] = ["/a", "/a/b"], ["/a"]  # r1 the solve, r2 the stretch

        def again(record_ids):
            asked.extend(record_ids)
            if "r1" in record_ids:
                got.clear()
            return {"r1": None} if "r1" in record_ids else {}

        samples = {name: {"1": [0.0, 0.0, 0.0]} for name in ("/a", "/a/b", "/skel/bone")}
        stands = lambda node_id, _frame: (got.get(node_id, 0.0), 0.0, 0.0)  # noqa: E731
        RigVerify.verify_plan(result, samples, stands, source_unit="cm", source_up_axis="y", remove=removed.append, again=again)
        self.assertEqual((result["built"], sorted(asked), removed), (["r1", "r2", "r3"], ["r1", "r2"], []))

    def test_what_is_built_anew_beside_a_miss_is_measured_again(self):
        """A record a second way had to build anew, for it reads a part of the node the miss drives,
        stands its first way again: it is measured, and asked for its own other way once more. One
        that could not be built goes with its rig, and says why. Added: 2026-12-28"""
        from pythontk import RigRefusal, RigVerify

        samples = {name: {"1": [0.0, 0.0, 0.0]} for name in ("/a", "/b", "/skel/bone")}
        got, asked, removed, result = {"/a": 1.0}, [], [], self._result()

        def again(record_ids):
            asked.append(list(record_ids))
            if len(asked) == 1:  # r1, whose other way stands r2 anew
                got.update({"/a": 0.0, "/b": 1.0})
                return {"r1": None, "r2": None}
            got.clear()
            return dict.fromkeys(record_ids)

        stands = lambda node_id, _frame: (got.get(node_id, 0.0), 0.0, 0.0)  # noqa: E731
        held = dict(source_unit="cm", source_up_axis="y", remove=removed.append)
        self.assertEqual(RigVerify.verify_plan(result, samples, stands, again=again, **held), [])
        self.assertEqual((result["built"], asked), (["r1", "r2", "r3"], [["r1"], ["r2"]]))
        got, result = {"/a": 1.0}, self._result()
        demoted = RigVerify.verify_plan(result, samples, stands, again=lambda _ids: {"r1": None, "r2": RigRefusal("no such pose")}, **held)
        self.assertEqual((sorted(demoted), result["built"]), (["r1", "r2"], ["r3"]))
        self.assertIn("/b", result["baked"])
        self.assertEqual([e["detail"]["error"] for e in result["report"] if e["kind"] == "failed"], ["RigRefusal: no such pose"])

    def _turned(self, nodes, turns, again, exact, places=None, graph=None, remove=lambda _id: None):
        """The records demoted of a build of *nodes* (``{record: the nodes it drives}``, of *graph*) that stands as
        its source but for *turns*, each node's degrees about one axis, and *places*, its meters along one."""
        from pythontk import RigVerify

        read = []

        def axes(node_id, _frame):
            read.append(node_id)
            self.assertLess(len(read), 200, "the check does not end")
            angle = math.radians(turns.get(node_id, 0.0))
            return [[math.cos(angle), math.sin(angle), 0.0], [-math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]

        report = [{"kind": "native", "record": record_id, "nodes": driven} for record_id, driven in nodes.items()]
        result = {"built": [*nodes], "baked": [], "verify": [*nodes], "exact": exact, "report": report}
        names, still = {name for driven in nodes.values() for name in driven}, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        return RigVerify.verify_plan(
            result, {name: {"1": [0.0, 0.0, 0.0]} for name in names}, lambda node_id, _frame: ((places or {}).get(node_id, 0.0), 0.0, 0.0),
            axes={name: {"1": still} for name in names}, sample_axes=axes, before={name: (1, still) for name in names},
            source_unit="m", source_up_axis="z", target_up_axis="z", remove=remove, again=again, graph=graph,
        )

    def test_what_another_way_says_exactly_is_not_kept_a_little_off(self):
        """The turn a record the build names ``exact`` gives is held to a tenth of the tolerance till it is
        told its other way, and to all of it then; any other keeps the way it was built. Added: 2026-12-29
        Bug, fixed 2026-12-29: so was where its node stands, which no other way of turning it mends."""
        for turn, place, exact, wants, gone in (
            (0.3, 0.0, ["r1"], ["r1"], []), (0.3, 0.0, [], [], []), (0.03, 0.0, ["r1"], [], []), (3.0, 0.0, [], ["r1"], ["r1"]), (3.0, 0.0, ["r1"], ["r1"], ["r1"]),
            (0.0, 0.005, ["r1"], [], []), (0.0, 0.05, ["r1"], [], ["r1"]), (0.0, 0.05, [], ["r1"], ["r1"]),
        ):  # fmt: skip
            with self.subTest(turn=turn, place=place, exact=exact):
                asked = []

                def again(record_ids):
                    asked.extend(record_ids)  # noqa: B023
                    return dict.fromkeys(record_ids)  # no nearer than it was, and no farther

                self.assertEqual((self._turned({"r1": ["/a"], "r2": ["/b"]}, {"/a": turn}, again, exact, {"/a": place}), asked), (gone, wants))

    def test_a_turn_that_is_told_exactly_is_told_before_anything_else_is_asked(self):
        """What a record its other way tells exactly turns wrong, whatever drives that node too or reads it
        seems off by: it is told first, the rest measured anew.
        Bugs, fixed 2026-12-29: an aim of the end joint of an IK's chain was held to hang under the joints
        the solve lays, which was asked alone and mended nothing; and a spline IK that takes its up from an
        aimed node was built another way for the aim's miss. Each rig was baked."""
        for what, nodes in (("the end of a chain", {"r1": ["/a", "/a/b", "/a/b/c"], "r2": ["/a/b/c"]}), ("read by another", {"r1": ["/c", "/c/d"], "r2": ["/a"]})):
            with self.subTest(what):
                turns, asked = {nodes["r2"][0]: 40.0, nodes["r1"][-1]: 40.0}, []

                def again(record_ids):
                    asked.append(list(record_ids))  # noqa: B023
                    if "r2" in record_ids:
                        turns.clear()  # noqa: B023
                    return dict.fromkeys(record_ids)

                self.assertEqual((self._turned(nodes, turns, again, ["r2"]), asked), ([], [["r2"]]))

    def test_a_turn_off_by_what_it_stands_on_waits_for_that(self):
        """What a record its other way tells exactly hangs in, or goes by, is told first where that stands
        wrong itself and may have another way; without one, the turn is told next. Bug, fixed 2026-12-29: an aim
        under a group that is turned the other way was told first, by a node tree it had no need of."""
        nodes, graph = {"r1": ["/g"], "r2": ["/g/a"]}, _graph([_blend("r1", target="/g", sources=("/ctrl",)), _blend("r2", target="/a", sources=("/g/up",))])
        for what, nodes, graph, mends, wants, gone in (
            ("what it hangs in", nodes, None, ("r1",), [["r1"]], []),
            ("what it goes by", {"r1": ["/g"], "r2": ["/a"]}, graph, ("r1",), [["r1"]], []),
            ("it is off by more", nodes, None, ("r2",), [["r1"], ["r2"]], []),
            ("that has no other way", nodes, None, (), [["r1"], ["r2"]], ["r1", "r2"]),
        ):
            with self.subTest(what):
                turns, asked = dict.fromkeys((nodes["r1"][0], nodes["r2"][0]), 40.0), []

                def again(record_ids):
                    asked.append(list(record_ids))  # noqa: B023
                    if {*record_ids} & {*mends}:  # noqa: B023
                        turns.clear()  # noqa: B023
                    return dict.fromkeys(record_ids) if mends else {}  # noqa: B023

                self.assertEqual((sorted(self._turned(nodes, turns, again, ["r2"], graph=graph)), asked), (gone, wants))

    def test_a_miss_with_no_other_way_between_two_others_is_taken_back(self):
        """What a record its other way tells exactly hangs in one that misses, under a third that misses and has no
        other way: the third goes, and the two are measured without it. Bug, fixed 2026-12-29: the check asked
        for nothing more and took nothing back, for ever."""
        for what, own, wants, gone in (("off by it alone", 0.0, [["r1"]], ["r1"]), ("off by more", 40.0, [["r1"], ["r2"], ["r3"]], ["r1", "r2", "r3"])):
            with self.subTest(what):
                turns, asked = dict.fromkeys(("/g", "/g/b", "/g/b/c"), 40.0), []

                def again(record_ids):
                    asked.append(list(record_ids))  # noqa: B023
                    return {}

                def remove(record_id):
                    turns.update({"r1": {"/g": 0.0, "/g/b": own, "/g/b/c": own}, "r2": {"/g/b": 0.0}, "r3": {"/g/b/c": 0.0}}[record_id])  # noqa: B023

                rows = {"r1": ["/g"], "r2": ["/g/b"], "r3": ["/g/b/c"]}
                self.assertEqual((self._turned(rows, turns, again, ["r3"], remove=remove), asked), (gone, wants))

    def test_one_told_another_way_stays_so_when_it_is_built_anew_beside_another(self):
        """A record keeps its way when it is built anew beside another, so it is measured as it was told: not
        asked again, nor held to a tenth. Bug, fixed 2026-12-29: it was held to one, and baked."""
        turns, asked = {"/a": 3.0, "/a/b": 3.0}, []

        def again(record_ids):
            asked.append(list(record_ids))
            turns.update({"r1": {"/a": 0.3}, "r2": {"/a/b": 0.0}}[record_ids[0]])
            return dict.fromkeys(("r1", "r2") if "r2" in record_ids else record_ids)

        self.assertEqual((self._turned({"r1": ["/a"], "r2": ["/a/b"]}, turns, again, ["r1", "r2"]), asked), ([], [["r1"], ["r2"]]))

    def test_nothing_measurable_is_reported_never_passed_silently(self):
        from pythontk import RigVerify

        result = self._result()
        samples = {"/skel/bone": {"1": [0.0, 0.0, 0.0]}}
        RigVerify.verify_plan(
            result,
            samples,
            lambda node_id, frame: None,
            source_unit="cm",
            source_up_axis="y",
            remove=lambda rid: None,
        )
        kinds = {
            e["record"]: e["kind"]
            for e in result["report"]
            if e.get("kind") in ("diverged", "unverified")
        }
        self.assertEqual(kinds.get("r3"), "unverified")
        self.assertIn(
            "r3", result["built"]
        )  # built stays built; it is the CHECK that did not happen

    def test_frame_offset_and_matching_axes(self):
        from pythontk import RigVerify

        seen = []
        result = self._result()
        RigVerify.verify_plan(
            result,
            {"/a": {"10": [1.0, 2.0, 3.0]}},
            lambda node_id, frame: (seen.append(frame), (1.0, 2.0, 3.0))[1],
            source_unit="m",
            source_up_axis="z",
            frame_offset=1.0,
            remove=lambda rid: None,
        )
        self.assertEqual(seen, [11])
        self.assertNotIn("diverged", {e["kind"] for e in result["report"]})

    def _component_graph(self):
        return _graph(
            [
                _blend("r1", target="/a", sources=("/ctrl",)),
                _blend("r2", target="/b", sources=("/a",)),  # one rig with r1
                _blend("r3", target="/skel/bone", sources=("/z",)),  # its own
            ]
        )

    def test_a_diverged_link_takes_its_whole_component_back(self):
        from pythontk import RigVerify

        removed = []
        result = self._result()
        samples = {
            "/a": {"1": [100.0, 0.0, 0.0]},
            "/b": {"1": [0.0, 100.0, 0.0]},
            "/skel/bone": {"1": [0.0, 0.0, 0.0]},
        }
        got = {
            "/a": (1.0, 0.0, 0.0),
            "/b": (0.0, 0.0, 0.0),
            "/skel/bone": (0.0, 0.0, 0.0),
        }
        demoted = RigVerify.verify_plan(
            result,
            samples,
            lambda node_id, frame: got.get(node_id),
            source_unit="cm",
            source_up_axis="y",
            remove=removed.append,
            graph=self._component_graph(),
        )
        self.assertEqual(demoted, ["r2", "r1"])  # the miss, then its sibling
        self.assertEqual(result["built"], ["r3"])
        self.assertEqual(removed, ["r2", "r1"])
        entry = next(e for e in result["report"] if e["kind"] == "cascaded")
        self.assertEqual((entry["record"], entry["reason"]), ("r1", "component"))
        self.assertEqual(entry["detail"], {"blocker": "r2", "component": 2})
        self.assertIn("/a", result["baked"])

    def test_what_sets_a_limit_goes_before_what_it_may_stand_off(self):
        """A limit holds its node last: one that reads otherwise than the source's stood its node off, and
        the constraint beneath went for it. Bug, fixed 2026-12-30."""
        from pythontk import RigVerify

        limit = {"id": "r4", "shape": "channel", "op": "linear", "target": "/a.limit.translate.y.most", "sources": [{"plug": "/dial.x", "role": "a"}], "params": {"scale": 1.0, "offset": 0.0}}
        graph = _graph([_blend("r1", sources=("/ctrl",)), _blend("r2", target="/b", sources=("/ctrl",)), limit])
        for off, stands in ((["r4"], ["r1", "r2"]), (["r4", "r1"], ["r2"])):  # the limit's miss, and the constraint's own
            with self.subTest(off=off):
                removed, result = [], self._result()
                result.update(built=["r1", "r2", "r4"], verify=["r1", "r2"])
                got = lambda node_id, _frame: (1.0, 0.0, 0.0 if node_id == "/b" or set(off) <= set(removed) else 0.5)  # noqa: B023, E731
                samples = {"/a": {"1": [100.0, 0.0, 0.0]}, "/b": {"1": [100.0, 0.0, 0.0]}}
                self.assertEqual(RigVerify.verify_plan(result, samples, got, source_unit="cm", source_up_axis="y", remove=removed.append, graph=graph), off)
                self.assertEqual((result["built"], removed), (stands, off))
                self.assertEqual([entry["detail"]["measured"] for entry in result["report"] if entry["kind"] == "diverged"], [0.5] * len(off))

    # ---- a chain no pole holds: each app's own solver bends it (15.26)
    @staticmethod
    def _free_ik(tip=False, pole=False):
        chain = ["/leg/hip", "/leg/hip/knee"] + ([] if tip else ["/leg/hip/knee/ankle"])
        return {
            "id": "ik",
            "shape": "transform",
            "op": "ik",
            "target": {"chain": chain, "channels": ["rotate"]},
            "sources": [{"id": "/goal", "role": "goal"}] + ([{"id": "/pole", "role": "pole"}] if pole else []),
            "params": {"solver": "rotate_plane" if pole else "single_chain", **({"tip": [10.0, 0.0, 0.0]} if tip else {})},
        }

    def test_a_chain_no_pole_holds_says_which_of_its_nodes_the_solver_lays(self):
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        free = RigRecord.from_dict(self._free_ik()).free_ids()
        # Its end is a node: that one still stands at the goal, by its place alone.
        self.assertEqual(free, {"/leg/hip": False, "/leg/hip/knee": False, "/leg/hip/knee/ankle": True})
        self.assertEqual(set(RigRecord.from_dict(self._free_ik(tip=True)).free_ids().values()), {False})
        self.assertEqual(RigRecord.from_dict(self._free_ik(pole=True)).free_ids(), {})  # a pole holds its plane
        rolled = self._free_ik()  # as the turn of what it reaches for does, where that is said to (since 2026-12-23)
        rolled["params"]["pole_ref"] = {"kind": "goal"}
        self.assertEqual(RigRecord.from_dict(rolled).free_ids(), {})
        self.assertEqual(RigRecord.from_dict(_blend()).free_ids(), {})
        # Taken in part, its end stands by how each joint is bent, which is the solver's too.
        for blend, held in ((1.0, True), (0.5, False), ({"plug": "/ctrl.ik"}, False)):
            ik = self._free_ik()
            ik["params"]["blend"] = blend
            self.assertIs(RigRecord.from_dict(ik).free_ids()["/leg/hip/knee/ankle"], held, blend)

    def _free_run(self, got, tip=False, pole=False):
        from pythontk import RigVerify

        chain = self._free_ik(tip=tip, pole=pole)
        rider = _blend("rides", target="/leg/hip/knee/roll", sources=("/ctrl",))
        nodes = chain["target"]["chain"]
        result = {
            "built": ["ik", "rides"],
            "baked": [],
            "verify": ["ik", "rides"],
            "report": [
                {"kind": "native", "record": "ik", "nodes": list(nodes)},
                {"kind": "native", "record": "rides", "nodes": ["/leg/hip/knee/roll"]},
            ],
        }
        want = {"/leg/hip": [0.0, 100.0, 0.0], "/leg/hip/knee": [0.0, 50.0, 10.0], "/leg/hip/knee/ankle": [0.0, 0.0, 0.0], "/leg/hip/knee/roll": [0.0, 25.0, 5.0]}
        removed = []
        RigVerify.verify_plan(
            result,
            {node_id: {"1": place} for node_id, place in want.items()},
            lambda node_id, frame: got.get(node_id),
            source_unit="cm",
            source_up_axis="y",
            remove=removed.append,
            graph=_graph([chain, rider]),
        )
        return result, removed

    # Source cm, Y-up -> target m, Z-up: (x, y, z) cm is (x, -z, y) / 100 m.
    _STOOD = {"/leg/hip": (0.0, 0.0, 1.0), "/leg/hip/knee": (0.0, -0.1, 0.5), "/leg/hip/knee/ankle": (0.0, 0.0, 0.0), "/leg/hip/knee/roll": (0.0, -0.05, 0.25)}

    def test_a_free_chain_is_held_by_its_reach_and_its_bend_is_named(self):
        # The knee and what rides it sit 9 cm off, as the other app's solver lays them;
        # the ankle stands at the goal.
        got = dict(self._STOOD, **{"/leg/hip/knee": (0.09, -0.1, 0.5), "/leg/hip/knee/roll": (0.09, -0.05, 0.25)})
        result, removed = self._free_run(got)
        self.assertEqual((result["built"], removed, result["baked"]), (["ik", "rides"], [], []))
        named = {e["record"]: e for e in result["report"] if e["kind"] == "degraded"}
        self.assertEqual(set(named), {"ik", "rides"})
        self.assertEqual(named["ik"]["reason"], "solver")
        self.assertAlmostEqual(named["ik"]["detail"]["measured"], 0.09)
        self.assertEqual(named["ik"]["detail"]["unit"], "m")

        # Measured since 2026-12-16 and said by nothing: a chain stood 0.9 m off, unsaid,
        # until 2026-12-23.
        logger = _FakeLogger()
        from pythontk import RigTransfer

        RigTransfer._report(result, 0, logger, {"ik": "leg IK"})
        (line,) = logger.warning_lines
        self.assertIn("leg IK (ik) by up to 0.09 m", line)
        self.assertIn("rides by up to 0.09 m", line)
        for entry in result["report"]:  # measured in a unit told by its length in meters, as a host may
            entry.get("detail", {}).update(unit=0.01) if entry["kind"] == "degraded" else None
        RigTransfer._report(result, 0, logger, {"ik": "leg IK"})
        self.assertIn("leg IK (ik) by up to 0.0009 m", logger.warning_lines[-1])

    def test_what_reads_a_free_chain_stands_as_far_off_as_it_does(self):
        """Bug, fixed 2026-12-27: a bone that copies the knee of such a chain, or what follows that one,
        was held to where the source stood, and the chain taken back with it."""
        copies = [
            {"id": name, "shape": "transform", "op": "blend", "target": {"id": f"/{name}", "channels": channels}, "sources": [{"id": read}], "params": {}}
            for name, read, channels in (("copy", "/leg/hip/knee", ["translate"]), ("after", "/copy", ["translate"]), ("turned", "/copy", ["rotate"]), ("goes", "/leg/hip/knee/ankle", ["translate"]))
        ]
        from pythontk import RigVerify

        graph, built = _graph([self._free_ik(), *copies]), ["ik", *(record["id"] for record in copies)]
        loose = RigVerify.loose(graph, built)
        held = {name: RigVerify._held(f"/{name}", loose, 1.0) for name in built[1:]}
        self.assertEqual(held, {"copy": None, "after": None, "turned": False, "goes": True})  # not at all, by its place, whole
        self.assertEqual(set(RigVerify.loose(graph, built[1:])), set())  # with no such chain built, all whole

    def test_what_is_left_to_the_bake_is_warned_by_name(self):
        """Bug, fixed 2026-12-26: it was named to who reads every line alone, so a rig's part went
        home as keys and no warning said so."""
        from pythontk import RigTransfer

        logger = _FakeLogger()
        report = [{"kind": "baked", "reason": reason, "record": record, "nodes": []} for reason, record in (("opaque", "a"), ("component", "b"), ("component", "c"))]
        RigTransfer._report({"built": [], "baked": [], "report": report}, 0, logger, {"b": "aim on rod"})
        self.assertEqual(logger.warning_lines, ["Rig baked (opaque): a", "Rig baked (component): aim on rod (b), c"])

    def test_how_far_a_free_node_turns_off_is_said_too(self):
        """Bug, fixed 2026-12-23: a node left to the app's own way was measured by its place
        alone, or by none, so one that only turned off (a foot's ball, 29 degrees) went unsaid."""
        from pythontk import RigTransfer, RigVerify

        def turned(angle):
            c, s = cos(radians(angle)), sin(radians(angle))
            return [(c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)]

        lone = self._free_ik(tip=True)
        lone["target"]["chain"] = ["/leg/hip"]
        mixed = {**lone, "target": {**lone["target"], "chain": ["/prop"]}, "params": {**lone.get("params", {}), "blend": 0.5, "blend_by": "goal"}}
        for record, node, reason, says in ((lone, "/leg/hip", "solver", "no pole holds these"), (mixed, "/prop", "mix", "each app mixes its own way")):
            for off, told in ((29.0, True), (0.4, False)):
                with self.subTest(reason=reason, off=off):
                    result = {"built": [record["id"]], "baked": [], "verify": [record["id"]], "report": [{"kind": "native", "record": record["id"], "nodes": [node]}]}
                    demoted = RigVerify.verify_plan(
                        result,
                        {node: {"1": [0.0, 0.0, 0.0], "2": [0.0, 0.0, 0.0]}},
                        lambda _node, _frame: (0.0, 0.0, 0.0),
                        source_up_axis="z",
                        remove=lambda _record: None,
                        graph=_graph([record]),
                        axes={node: {"1": turned(0.0), "2": turned(60.0)}},
                        sample_axes=lambda _node, frame: turned(0.0 if frame == 1 else 60.0 + off),
                    )
                    self.assertEqual(demoted, [])  # said, and never taken back for it
                    named = [entry for entry in result["report"] if entry["kind"] == "degraded"]
                    self.assertEqual([entry["reason"] for entry in named], [reason] * told)
                    if told:
                        self.assertAlmostEqual(named[0]["detail"]["degrees"], off, 6)
                        logger = _FakeLogger()
                        RigTransfer._report(result, 0, logger, {})
                        (line,) = logger.warning_lines
                        self.assertIn(says, line)
                        self.assertIn("29 degrees", line)

    def test_a_mix_is_held_whole_where_none_or_all_of_it_is_taken(self):
        """Bug, fixed 2026-12-23: a turn each app mixes its own way was measured at no frame, so a
        node that stood 33 degrees off with all of its share taken went unsaid."""
        from pythontk import RigVerify
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        share = KeyCurve([CurveKey(at, value, interpolation="linear") for at, value in ((1, 0.0), (5, 0.0), (9, 1.0))]).to_dict()
        lone = self._free_ik(tip=True)
        record = {**lone, "target": {**lone["target"], "chain": ["/prop"]}, "params": {**lone["params"], "blend": {"keys": share}, "blend_by": "goal"}}
        self.assertEqual([RigRecord.from_dict(record).mixes_at(at) for at in (1, 5, 7, 9)], [False, False, True, False])
        still = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        c, s = cos(radians(20.0)), sin(radians(20.0))
        off = [(c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)]
        for frame, said in ((7, "degraded"), (9, "diverged")):
            with self.subTest(frame=frame):
                result = {"built": [record["id"]], "baked": [], "verify": [record["id"]], "report": [{"kind": "native", "record": record["id"], "nodes": ["/prop"]}]}
                removed = []
                RigVerify.verify_plan(
                    result,
                    {"/prop": {str(at): [0.0, 0.0, 0.0] for at in (1, 7, 9)}},
                    lambda _node, _frame: (0.0, 0.0, 0.0),
                    source_up_axis="z",
                    remove=removed.append,
                    graph=_graph([record]),
                    axes={"/prop": {str(at): still for at in (1, 7, 9)}},
                    sample_axes=lambda _node, at: off if at == frame else still,
                )
                self.assertEqual((removed, [entry["kind"] for entry in result["report"] if entry["kind"] != "native"]), ([record["id"]] if said == "diverged" else [], [said]))

    def test_a_free_chain_that_misses_its_goal_still_diverges(self):
        got = dict(self._STOOD, **{"/leg/hip/knee/ankle": (0.0, 0.0, 0.2)})
        result, removed = self._free_run(got)
        self.assertIn("ik", removed)
        self.assertEqual(next(e for e in result["report"] if e["kind"] == "diverged")["record"], "ik")

    def test_a_chain_a_pole_holds_is_held_whole(self):
        got = dict(self._STOOD, **{"/leg/hip/knee": (0.09, -0.1, 0.5)})
        result, removed = self._free_run(got, pole=True)
        self.assertIn("ik", removed)

    def test_a_free_chain_that_lands_as_the_source_stood_names_nothing(self):
        result, _removed = self._free_run(dict(self._STOOD), tip=True)
        self.assertNotIn("degraded", {e["kind"] for e in result["report"]})
        self.assertNotIn("unverified", {e["kind"] for e in result["report"]})

    def test_what_stays_built_and_stands_near_alone_is_named(self):
        """A node laid on a face of four corners that bends stood 0.1 cm off, and nothing said so."""
        from pythontk import RigTransfer

        for off, told in ((0.005, True), (0.0005, False)):
            with self.subTest(off=off):
                got = {node_id: (place[0] + off * (node_id != "/leg/hip/knee/ankle"), *place[1:]) for node_id, place in self._STOOD.items()}
                result, removed = self._free_run(got, pole=True)
                self.assertEqual((result["built"], removed), (["ik", "rides"], []))
                named = {entry["record"]: entry for entry in result["report"] if entry["kind"] == "degraded"}
                self.assertEqual({record: entry["reason"] for record, entry in named.items()}, {"ik": "near"} if told else {})  # what hangs in it goes with it
                if told:
                    self.assertAlmostEqual(named["ik"]["detail"]["measured"], off)
                    logger = _FakeLogger()
                    RigTransfer._report(result, 0, logger, {"ik": "leg IK"})
                    self.assertIn("near to the source's, not the same. The two stand apart: leg IK (ik) by up to 0.005 m", logger.warning_lines[-1])

    def test_a_failed_build_is_a_dead_link_too_and_the_graph_may_be_plain(self):
        from pythontk import RigVerify

        removed = []
        result = {
            "built": ["r1", "r3"],
            "baked": ["/b"],
            "verify": [],
            "report": [
                {"kind": "native", "record": "r1", "nodes": ["/a"]},
                {"kind": "failed", "record": "r2", "nodes": ["/b"]},
                {"kind": "native", "record": "r3", "nodes": ["/skel/bone"]},
            ],
        }
        demoted = RigVerify.verify_plan(
            result,
            {},
            lambda node_id, frame: None,
            remove=removed.append,
            graph=self._component_graph().to_dict(),
        )
        self.assertEqual(demoted, ["r1"])
        self.assertEqual(result["built"], ["r3"])
        self.assertEqual(removed, ["r1"])

    def test_what_goes_back_goes_newest_first(self):
        """Each record's undo puts a node back as that record found it, so of two that restate
        one node the later goes first: in the order they were built, the first one's undo
        was written over by the second's, which holds what the first had made of it.
        Added: 2026-12-23"""
        from pythontk import RigGraph, RigVerify

        blend = {"shape": "transform", "op": "blend"}
        graph = RigGraph.from_dict(
            {
                "nodes": [{"id": n} for n in ("/a", "/b", "/c")],
                "records": [
                    {"id": "r1", **blend, "target": {"id": "/a"}, "sources": [{"id": "/b", "role": "space"}]},
                    {"id": "r2", **blend, "target": {"id": "/b"}, "sources": [{"id": "/c", "role": "space"}]},
                    {"id": "r3", **blend, "target": {"id": "/c"}, "sources": [{"id": "/a", "role": "space"}]},
                ],
            }
        )
        removed = []
        result = {"built": ["r1", "r2", "r3"], "baked": [], "verify": ["r1", "r3"], "report": [{"kind": "native", "record": f"r{i}", "nodes": [f"/{n}"]} for i, n in ((1, "a"), (2, "b"), (3, "c"))]}
        demoted = RigVerify.verify_plan(
            result, {"/a": {"1": [100.0, 0.0, 0.0]}, "/c": {"1": [100.0, 0.0, 0.0]}}, lambda node_id, frame: (0.0, 0.0, 0.0), remove=removed.append, graph=graph
        )
        self.assertEqual(removed, ["r3", "r2", "r1"])
        self.assertEqual((sorted(demoted), result["built"]), (["r1", "r2", "r3"], []))

    def test_without_the_graph_demotion_stays_per_record(self):
        from pythontk import RigVerify

        result = self._result()
        samples = {"/a": {"1": [100.0, 0.0, 0.0]}, "/b": {"1": [0.0, 100.0, 0.0]}}
        got = {"/a": (1.0, 0.0, 0.0), "/b": (0.0, 0.0, 0.0)}
        demoted = RigVerify.verify_plan(
            result,
            samples,
            lambda node_id, frame: got.get(node_id),
            source_unit="cm",
            source_up_axis="y",
            remove=lambda rid: None,
        )
        self.assertEqual(demoted, ["r2"])
        self.assertEqual(result["built"], ["r1", "r3"])

    # A node's axes, Maya-side (Y up, cm): at rest, and turned 90 degrees about X.
    _REST = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    _TURNED = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]

    @staticmethod
    def _blender_axes(axes, local_turn=False):
        """*axes* as a Z-up target holds them; with *local_turn*, as a bone
        whose axes sit a fixed 90 degrees about its own Z from its joint's."""
        z_up = [(x, -z, y) for x, y, z in axes]
        if not local_turn:
            return z_up
        x, y, z = z_up
        return [y, tuple(-v for v in x), z]

    def _wheel(self, got_axes):
        from pythontk import RigVerify

        result = {
            "built": ["r1"],
            "baked": [],
            "verify": ["r1"],
            "report": [{"kind": "native", "record": "r1", "nodes": ["/wheel"]}],
        }
        RigVerify.verify_plan(
            result,
            {"/wheel": {"1": [0.0, 0.0, 0.0], "12": [0.0, 0.0, 0.0]}},
            lambda node_id, frame: (0.0, 0.0, 0.0),
            source_unit="cm",
            source_up_axis="y",
            remove=lambda rid: None,
            axes={"/wheel": {"1": self._REST, "12": self._TURNED}},
            sample_axes=lambda node_id, frame: got_axes[frame],
        )
        return result

    def test_a_node_in_place_that_turns_wrong_diverges(self):
        # Bug: the check compared each node's place only, so a record built
        # wrong whose target only turns (a wheel's spin) passed and replaced a
        # right bake. Fixed: 2026-12-14
        still = self._blender_axes(self._REST)
        result = self._wheel({1: still, 12: still})
        self.assertEqual(result["built"], [])
        entry = next(e for e in result["report"] if e["kind"] == "diverged")
        self.assertAlmostEqual(entry["detail"]["turn"], 2 ** 0.5)  # 1 m out, in meters

    def test_a_fixed_turn_between_the_two_hosts_axes_never_counts(self):
        # A bone's axes sit a fixed turn from its joint's: only the motion counts.
        got = {
            1: self._blender_axes(self._REST, local_turn=True),
            12: self._blender_axes(self._TURNED, local_turn=True),
        }
        result = self._wheel(got)
        self.assertEqual(result["built"], ["r1"])
        self.assertNotIn("diverged", {e["kind"] for e in result["report"]})

    def test_every_record_is_measured_before_any_is_taken_back(self):
        # Bug: a miss was taken back on the spot, so a record measured after
        # it read the rig with that part gone (a hose's spline taken back,
        # its joints' records then read 0.39 m off, as diverged). Fixed: 2026-12-14
        from pythontk import RigVerify

        gone = set()
        result = {
            "built": ["r1", "r2"],
            "baked": [],
            "verify": ["r1", "r2"],
            "report": [
                {"kind": "native", "record": "r1", "nodes": ["/a"]},
                {"kind": "native", "record": "r2", "nodes": ["/b"]},
            ],
        }

        def sample(node_id, frame):  # /a is off; /b holds only while r1 stands
            if node_id == "/a":
                return (1.0, 0.0, 0.0)
            return (0.0, 0.0, 0.0) if "r1" not in gone else (1.0, 0.0, 0.0)

        demoted = RigVerify.verify_plan(
            result,
            {"/a": {"1": [0.0, 0.0, 0.0]}, "/b": {"1": [0.0, 0.0, 0.0]}},
            sample,
            source_unit="m",
            source_up_axis="z",
            remove=gone.add,
        )
        self.assertEqual(demoted, ["r1"])
        self.assertEqual(result["built"], ["r2"])

    def test_each_frame_is_visited_once_and_each_node_read_once_there(self):
        # A host sampler sets the scene's frame when it changes (a whole-scene
        # evaluation): read node by node, a module's check set it once per
        # node and frame (19 s of a 187 s pull). Fixed: 2026-12-14
        from pythontk import RigVerify

        calls, frames_set = [], []

        def sample(node_id, frame):
            if not frames_set or frames_set[-1] != frame:
                frames_set.append(frame)
            calls.append((node_id, frame))
            return (0.0, 0.0, 0.0)

        nodes = ["/a", "/b", "/c"]
        result = {
            "built": ["r1", "r2"],
            "baked": [],
            "verify": ["r1", "r2"],
            "report": [
                {"kind": "native", "record": "r1", "nodes": nodes},
                {"kind": "native", "record": "r2", "nodes": ["/a"]},
            ],
        }
        samples = {n: {"1": [0.0, 0.0, 0.0], "12": [0.0, 0.0, 0.0]} for n in nodes}
        RigVerify.verify_plan(
            result, samples, sample, source_unit="m", source_up_axis="z", remove=lambda r: None
        )
        self.assertEqual(frames_set, [1, 12])
        self.assertEqual(sorted(calls), sorted({(n, f) for n in nodes for f in (1, 12)}))
        self.assertEqual(result["built"], ["r1", "r2"])

    def test_a_node_a_build_turned_where_it_stood_is_a_miss(self):
        """A turn is measured from each side's first frame, so the two apps' axis
        conventions never count. A record that turned its node by the same amount at
        every frame canceled with them: a dial a frozen control drove stood 108
        degrees round, built and verified, its baked keys deleted. Where the builder
        says how the node stood before a record drove it, the turn is measured from
        there. Fixed: 2026-12-19"""
        from pythontk import RigVerify

        still = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        quarter = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # round z, at every frame

        def run(**more):
            result = {
                "built": ["r1"],
                "baked": [],
                "verify": ["r1"],
                "report": [{"kind": "native", "record": "r1", "nodes": ["/dial"]}],
            }
            demoted = RigVerify.verify_plan(
                result,
                {"/dial": {"1": [0.0, 0.0, 0.0], "12": [0.0, 0.0, 0.0]}},
                lambda node_id, frame: (0.0, 0.0, 0.0),
                source_unit="m",
                source_up_axis="z",
                target_unit="m",
                target_up_axis="z",
                remove=lambda record_id: None,
                axes={"/dial": {"1": still, "12": still}},
                sample_axes=lambda node_id, frame: quarter,
                **more,
            )
            return demoted, result

        # Told nothing of how it stood, the same turn at every frame is the hosts' own.
        self.assertEqual(run()[0], [])
        demoted, result = run(before={"/dial": (1, still)})
        self.assertEqual(demoted, ["r1"])
        entry = next(e for e in result["report"] if e["kind"] == "diverged")
        self.assertGreater(entry["detail"]["turn"], 1.0)
        # One kept at another frame than the first compared says nothing of that frame.
        self.assertEqual(run(before={"/dial": (5, still)})[0], [])
        # And a node that stands as it stood passes, whatever its axes are called.
        self.assertEqual(run(before={"/dial": (1, quarter)})[0], [])
        # Its stance before was its own channels': it is held against where the source's own
        # stand it, not against where what moves it does. Bug/Fixed 2026-12-22.
        half = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
        self.assertEqual(run(before={"/dial": (1, half)})[0], ["r1"])
        self.assertEqual(run(before={"/dial": (1, half)}, landed={"/dial": {"axes": quarter}})[0], [])

    def test_the_default_tolerance_is_a_physical_centimetre_whatever_the_unit(self):
        from pythontk import RigVerify

        self.assertAlmostEqual(RigVerify.default_tolerance("cm"), 1.0)
        self.assertAlmostEqual(RigVerify.default_tolerance("m"), 0.01)
        self.assertAlmostEqual(RigVerify.default_tolerance("unknown"), 1.0)
        # A meter-scaled source that states no tolerance: a 5 cm miss demotes.
        result = {
            "built": ["r1"],
            "baked": [],
            "verify": ["r1"],
            "report": [{"kind": "native", "record": "r1", "nodes": ["/a"]}],
        }
        RigVerify.verify_plan(
            result,
            {"/a": {"1": [0.0, 0.0, 0.0]}},
            lambda node_id, frame: (0.05, 0.0, 0.0),
            source_unit="m",
            source_up_axis="z",
            target_unit="m",
            target_up_axis="z",
            remove=lambda rid: None,
        )
        self.assertEqual(result["built"], [])
        entry = next(e for e in result["report"] if e["kind"] == "diverged")
        self.assertAlmostEqual(entry["detail"]["tolerance"], 0.01)

    def test_summary_and_demoted_speak_one_vocabulary_for_every_consumer(self):
        from pythontk import RigVerify

        result = {
            "built": ["r1"],
            "baked": ["/b", "/c"],
            "report": [
                {"kind": "native", "record": "r1"},
                {"kind": "failed", "record": "r2"},
                {"kind": "cascaded", "record": "r3", "reason": "component"},
                {"kind": "baked", "record": "r4", "reason": "component"},
                {"kind": "baked", "record": "r5", "reason": "no_builder"},
                {"kind": "unverified", "record": "r6"},
            ],
        }
        self.assertEqual([e["record"] for e in RigVerify.demoted(result)], ["r2", "r3"])
        line = RigVerify.summary(result)
        self.assertTrue(
            line.startswith("1 record(s) built, 2 node(s) left to the bake, 2 demoted")
        )
        self.assertIn("'component': 1", line)
        self.assertIn("'no_builder': 1", line)
        self.assertEqual(
            RigVerify.summary({"built": [], "baked": [], "report": []}),
            "0 record(s) built, 0 node(s) left to the bake, 0 demoted.",
        )


class _FakeBuilder:
    """The builder protocol, recording the ORDER it was driven in."""

    def __init__(self, result, points=None, axes=None):
        self._result = result
        self._points = points or {}
        self._axes = axes or {}
        self.calls = []

    def build(self, graph, imported, landing=None):
        self.calls.append(("build", len(imported)))
        self.landing = landing
        return self._result

    def commit(self, record_id):
        self.calls.append(("commit", record_id))
        return 2  # two key curves deleted, every time

    def remove(self, record_id):
        self.calls.append(("remove", record_id))
        return 1

    def sample_world(self, node_id, frame):
        self.calls.append(("sample", node_id))
        return self._points.get(node_id)

    def sample_axes(self, node_id, frame):
        return (self._axes.get(node_id) or {}).get(frame)

    @contextmanager
    def scope(self):
        self.calls.append(("scope_in", None))
        try:
            yield
        finally:
            self.calls.append(("scope_out", None))

    @staticmethod
    def linear_unit():
        return "m"

    @staticmethod
    def up_axis():
        return "z"


class _FakeLogger:
    def __init__(self):
        self.info_lines, self.warning_lines = [], []

    def info(self, message):
        self.info_lines.append(str(message))

    def warning(self, message):
        self.warning_lines.append(str(message))


class TestRigLanding(unittest.TestCase):
    """How each node landed, measured against the source's own axes."""

    # Blender's FBX importer points a Maya joint's bone down its chain by
    # swapping axes: the joint's X (down the chain) becomes the bone's Y.
    SOURCE = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    REPOINTED = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # bone x, y, z

    def test_a_node_that_landed_as_described_has_no_correction(self):
        from pythontk import RigLanding

        landing = RigLanding({"/j": {"1": self.SOURCE}}, source_up_axis="z")
        corrections = landing.measure(lambda node, frame: self.SOURCE, ["/j"])
        self.assertTrue(RigLanding.is_identity(corrections["/j"]))
        self.assertEqual(RigLanding.swap(corrections["/j"]), {a: (a, 1.0) for a in "xyz"})

    def test_a_sheared_node_landed_as_described_is_one(self):
        """Bug, fixed 2026-12-23: a node its parents shear holds axes that are not square to
        each other, and was told as turned off its own, so whatever read it was baked."""
        from pythontk import RigLanding

        leaning = [[1.6, 0.0, 0.0], [0.4, 0.7, 0.1], [-0.3, 0.2, 1.1]]
        landing = RigLanding({"/j": {"1": leaning}}, source_up_axis="z")
        self.assertTrue(RigLanding.is_identity(landing.measure(lambda _node, _frame: leaning, ["/j"])["/j"]))
        swapped = [leaning[1], [-v for v in leaning[0]], leaning[2]]  # landed x is its y, landed y its -x
        self.assertEqual(RigLanding.swap(landing.measure(lambda _node, _frame: swapped, ["/j"])["/j"]), {"x": ("y", -1.0), "y": ("x", 1.0), "z": ("z", 1.0)})

    def test_axes_all_in_line_are_told_apart_by_how_long_they_are(self):
        """Bug, fixed 2026-12-30: an object under one with a size on one axis alone stands with its three axes in line, each
        as much of any landed axis as of the next: no swap of them, so what held it was refused and it arrived keyed."""
        from pythontk import RigLanding

        in_line = [[size * part for part in (0.6, 0.0, 0.8)] for size in (1.0, -3.0, 2.0)]
        for landed, want in ((in_line, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]), ([in_line[1], in_line[2], in_line[0]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]])):
            with self.subTest(want=want):
                self.assertEqual(RigLanding.correction(in_line, [[0.01 * part for part in axis] for axis in landed]), want)

    def test_a_chain_squeezed_flat_is_told_by_the_axes_it_landed_on(self):
        """Bug, fixed 2026-12-26: twenty joints sized unevenly, each on top of the last, stand
        with their axes all but in one plane till the rig that takes those sizes back is built.
        How much of each landed axis a source axis is cannot be told there: what a bone's rest is
        held to, a millionth of a turn, came out as a turn of a degree, and the rig was baked."""
        import math

        from pythontk import RigLanding, RigVerify

        def times(a, b):
            return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

        def joint(tilt, roll):
            c, s, d, e = math.cos(tilt), math.sin(tilt), math.cos(roll), math.sin(roll)
            return times([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], [[1.0, 0.0, 0.0], [0.0, d, e], [0.0, -e, d]])

        size, swap = [[1.47, 0.0, 0.0], [0.0, 0.825, 0.0], [0.0, 0.0, 0.825]], [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
        turned = times(swap, times(size, swap))  # the same size, along the axes the bone has
        source = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        landed, found = swap, []
        for at in range(20):
            tilt, roll = 0.004 + 0.0005 * at, 0.001
            source = times(times(size, joint(tilt, roll)), source)
            landed = times(times(turned, times(swap, times(joint(tilt + 2e-6, roll - 2e-6), swap))), landed)
            axes = [list(axis) for axis in landed]
            corrections = RigLanding({"/j": {"1": source}}, source_up_axis="z").measure(lambda _node, _frame: axes, ["/j"])
            found.append(RigLanding.swap(corrections["/j"]))
            # built, the two stand alike again: told by a turn since that stand, it was a miss
            for off, seen in ((0.0, False), (0.001, True)):
                gap = RigVerify.turn_gap(source, joint(0.3, 0.2), axes, times(swap, joint(0.3 + off, 0.2)), 1.0, joint(0.1, 0.0))
                self.assertEqual(gap > 1e-4, seen, (at, off, gap))
        self.assertEqual(found, [{"x": ("y", 1.0), "y": ("x", 1.0), "z": ("z", -1.0)}] * 20)

    def test_a_long_chain_is_told_by_how_long_each_axis_is_where_no_direction_tells(self):
        """Bug, fixed 2026-12-31: the joints of a hose sized unevenly, each bent off the last, stand with all three axes
        in line within what singles hold from about the fifteenth on, wherever it is drawn long as it is measured. Which
        of them is which their lengths tell, but the source's were handed over each as long as 1: one bone in fifteen was
        read on wrong axes, all after it stood up to 34 cm off, and the rig was baked."""
        import numpy as np
        from pythontk import RigLanding

        random, swap, wrong = np.random.default_rng(3), np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]), []

        def turn(by):
            angle = np.linalg.norm(by)
            x, y, z = by / angle
            across = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
            return np.eye(3) + np.sin(angle) * across + (1.0 - np.cos(angle)) * across @ across

        for hose in range(20):
            size = np.diag([random.uniform(1.05, 1.6), random.uniform(0.6, 0.95), random.uniform(0.6, 0.95)])
            source = turn(random.normal(size=3))
            landed = (swap.T @ source).astype("f4")
            for at in range(40):
                bend = turn(random.normal(size=3) * 0.15)
                source = size @ bend @ source
                rest = (swap.T @ size @ turn(random.normal(size=3) * 2.5e-6) @ bend @ swap).astype("f4")  # as near as a bone keeps its rest
                landed = (rest @ landed).astype("f4")
                landing = RigLanding({"/j": {"1": source.tolist()}}, source_up_axis="z")
                told = landing.measure(lambda _node, _frame: landed.astype("f8").tolist(), ["/j"])["/j"]
                if np.abs(np.array(told) - swap).max() > RigLanding.TOLERANCE:
                    wrong.append((hose, at))
        self.assertEqual(wrong, [])

    def test_a_lean_that_is_no_swap_is_still_told_by_its_numbers(self):
        """A turn no swap of the axes gives is what it was: read whole, or refused."""
        from pythontk import RigLanding

        leaning = [[1.0, 0.0, 0.0], [0.9, 0.3, 0.0], [0.0, 0.0, 1.0]]
        c, s = 0.9986295347545738, 0.052335956242943835  # three degrees about z
        landing = RigLanding({"/j": {"1": leaning}}, source_up_axis="z")
        turned = [[c * x - s * y, s * x + c * y, z] for x, y, z in leaning]
        self.assertIsNone(RigLanding.swap(landing.measure(lambda _node, _frame: turned, ["/j"])["/j"]))

    def test_how_a_node_stood_before_the_build_is_kept(self):
        """Added: 2026-12-19"""
        from pythontk import RigLanding

        landing = RigLanding({"/j": {"5": self.SOURCE, "9": self.SOURCE}}, source_up_axis="z", frame_offset=1.0)
        doubled = [[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]]
        asked = []

        def sample(node_id, frame):
            asked.append((node_id, frame))
            return doubled if node_id == "/j" else None

        before = landing.axes_before(sample, ["/j", "/unsampled", "/gone"])
        # its first sampled frame, on the target's clock; its size kept with its axes
        self.assertEqual(before, {"/j": (6, doubled)})
        self.assertIs(landing.before, before)
        self.assertEqual(asked, [("/j", 6)])

    def test_what_landed_is_measured_where_the_file_stood(self):
        """A node its rig plays lands standing: it is where the source has it at that one frame,
        whichever others are sampled. Added: 2026-12-27"""
        from pythontk import RigLanding

        turned = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        axes = {"/j": {"1": turned, "6.25": self.SOURCE, "9": turned}, "/k": {"1": self.SOURCE}}
        landing = RigLanding(axes, samples={"/j": {"1": [5.0, 0.0, 0.0], "6.25": [0.0, 0.0, 0.0]}}, stood=6.25, source_up_axis="z", source_unit="m")
        asked = []
        landed = landing.measure(lambda node_id, frame: (asked.append((node_id, frame)), self.SOURCE)[1], ["/j", "/k"])
        self.assertTrue(all(map(RigLanding.is_identity, landed.values())))
        self.assertEqual(sorted(asked), [("/j", 6.25), ("/k", 1)], "one not sampled there at its first")
        self.assertEqual(landing.axes_before(lambda _node, _frame: self.SOURCE, ["/j"])["/j"][0], 6.25)
        self.assertEqual(landing.stand(lambda _node, frame: (0.0, 0.0, 0.0) if frame == 6.25 else (9.0, 9.0, 9.0)), {})

    def test_a_repointed_bone_is_a_swap_of_its_joints_axes(self):
        from pythontk import RigLanding

        landing = RigLanding({"/j": {"1": self.SOURCE}}, source_up_axis="z")
        c = landing.measure(lambda node, frame: self.REPOINTED, ["/j"])["/j"]
        # the joint's X runs down the bone's Y; its Y is the bone's -X
        self.assertEqual(RigLanding.swap(c), {"x": ("y", 1.0), "y": ("x", -1.0), "z": ("z", 1.0)})
        # the swap itself, the sampling's error left out of what is built from it
        self.assertEqual(RigLanding.exact(c), [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertEqual(RigLanding.exact([[1e-7, 0.9999999, 0], [-1, 2e-7, 0], [0, 0, 1]]), RigLanding.exact(c))
        self.assertIsNone(RigLanding.exact([[0.9, 0.436, 0], [-0.436, 0.9, 0], [0, 0, 1]]))
        self.assertFalse(RigLanding.is_identity(c))
        # the source frame is the landed one turned by the correction's transpose
        frame = RigLanding.frame(c)
        source_x = [sum(self.REPOINTED[k][i] * frame[k][0] for k in range(3)) for i in range(3)]
        self.assertEqual(source_x, [1.0, 0.0, 0.0])

    def test_a_node_turned_off_its_axes_or_mirrored_is_no_swap(self):
        from math import cos, radians, sin

        from pythontk import RigLanding

        a = radians(30.0)
        turned = [[cos(a), sin(a), 0.0], [-sin(a), cos(a), 0.0], [0.0, 0.0, 1.0]]
        self.assertIsNone(RigLanding.swap(turned))
        self.assertFalse(RigLanding.is_identity(turned))
        mirrored = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
        self.assertIsNone(RigLanding.swap(mirrored), "no turn takes a frame onto its mirror")

    def test_the_source_is_turned_onto_the_targets_up_axis_and_read_frame_by_frame(self):
        from pythontk import RigLanding

        # A Y-up source's Y is a Z-up target's Z: a joint whose axes are the
        # source's world axes lands as the target's world axes turned.
        landing = RigLanding(
            {"/a": {"12": self.SOURCE, "3": self.SOURCE}, "/b": {"7": self.SOURCE}, "/c": {}},
            frame_offset=10.0,
        )
        read = []

        def sample(node, frame):
            read.append((node, frame))
            return None if node == "/b" else [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]

        corrections = landing.measure(sample, ["/a", "/b", "/c", "/d"])
        self.assertEqual(read, [("/a", 13), ("/b", 17)])  # each at its first frame, in order
        self.assertEqual(sorted(corrections), ["/a"])  # unsampled nodes stay as described
        self.assertTrue(RigLanding.is_identity(corrections["/a"]))


class TestRigTransfer(unittest.TestCase):
    """The ONE orchestration both bridges run: build, verify, commit, report."""

    def test_the_builder_is_handed_the_landing_to_measure(self):
        from pythontk import RigLanding, RigTransfer

        rest = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        section = self._section({"/a": {"1": [0.0, 0.0, 0.0]}})
        section["verify_axes"] = {"/a": {"1": rest}}
        builder = _FakeBuilder(self._result(), {"/a": (0.0, 0.0, 0.0)})
        RigTransfer.apply(section, builder, [], frame_offset=4.0)
        self.assertIsInstance(builder.landing, RigLanding)
        self.assertEqual(builder.landing.described("/a")[0], 5)
        # a Maya graph is Y up, this builder Z up: the source's Y lands on Z
        self.assertEqual(builder.landing.described("/a")[1][1], [0.0, 0.0, 1.0])

    def test_what_a_node_holds_beneath_the_rig_is_given_before_it_is_measured(self):
        # A constraint that lets go leaves its node there: given after the check, an exact
        # rig missed and was taken back. Added: 2026-12-21
        from pythontk import RigTransfer

        steps = []

        class Told(_FakeBuilder):
            def build(self, *args, **kwargs):
                steps.append("build")
                return super().build(*args, **kwargs)

            def sample_world(self, *args, **kwargs):
                steps.append("measure")
                return super().sample_world(*args, **kwargs)

        builder = Told(self._result(), {"/a": (0.0, 0.0, 0.0)})
        RigTransfer.apply(self._section({"/a": {"1": [0.0, 0.0, 0.0]}}), builder, [], built=lambda: steps.append("built"))
        self.assertEqual(steps[steps.index("build") :][:2], ["build", "built"])
        self.assertIn("measure", steps[steps.index("built") :])

    def test_a_node_measured_from_another_point_is_held_to_where_that_point_stands(self):
        # A carrier may measure a node from another point than its source does: a Maya
        # node turns about its pivot, apart from where its matrix stands, and an app that
        # turns a node about its origin lands the origin there. How far that is, is
        # measured before the build, in the source node's own axes, and the build is held
        # to the source's samples carried there.
        from pythontk import RigTransfer

        upright = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        turned = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # a quarter turn about z
        section = self._section({"/a": {"1": [0.0, 0.0, 0.0], "2": [0.0, 0.0, 0.0]}})
        section["graph"]["source"].update(linear_unit="m", up_axis="z")
        section["verify_axes"] = {"/a": {"1": upright, "2": turned}}

        class Landed(_FakeBuilder):
            """Its node stands two along its own x from where the source's does."""

            def __init__(self, result, later):
                super().__init__(result)
                self.later, self.built = later, False

            def build(self, graph, imported, landing=None):
                landing.stand(self.sample_world)
                self.built = True
                return super().build(graph, imported, landing)

            def sample_world(self, node_id, frame):
                return (2.0, 0.0, 0.0) if frame == 1 else self.later

        carried = Landed(self._result(), (0.0, 2.0, 0.0))  # the point went round with the node
        result = RigTransfer.apply(section, carried, [])
        self.assertEqual(result["built"], ["r1"], result["report"])
        self.assertEqual([round(v, 6) for v in carried.landing.origins["/a"]], [2.0, 0.0, 0.0])
        left = Landed(self._result(), (2.0, 0.0, 0.0))  # the node turned and the point stayed
        result = RigTransfer.apply(section, left, [])
        self.assertEqual(result["built"], [], "a build that leaves the point behind is a miss")

    def test_a_scenes_unit_is_any_length_told_in_meters(self):
        """Bug, fixed 2026-12-24: a scene whose unit is a length of its own (Blender's Unit Scale) had
        no word to say it by, and every record of its rig was held to where it stands in another."""
        from pythontk import RigTransfer

        class Landed(_FakeBuilder):
            @staticmethod
            def linear_unit():
                return 0.05

        section = self._section({"/a": {"1": [1.0, 2.0, 3.0]}})
        section["graph"]["source"].update(linear_unit=0.01, up_axis="z")
        self.assertEqual(RigTransfer.apply(section, Landed(self._result(), {"/a": (0.2, 0.4, 0.6)}), [])["built"], ["r1"])
        self.assertEqual(RigTransfer.apply(section, Landed(self._result(), {"/a": (1.0, 2.0, 3.0)}), [])["built"], [])

    def test_a_node_that_landed_where_it_is_stated_has_no_point_of_its_own(self):
        from pythontk import RigLanding

        landing = RigLanding({"/a": {"1": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}}, samples={"/a": {"1": [1.0, 2.0, 3.0]}}, source_unit="m", source_up_axis="z")
        self.assertEqual(landing.stand(lambda node, frame: (1.0, 2.0, 3.0)), {})
        self.assertEqual(landing.stand(lambda node, frame: None), {}, "one the builder cannot sample is taken as stated")

    def test_a_refusal_names_a_node_of_a_namespace_as_it_is_called(self):
        """Bug, fixed 2026-12-30: it said the id, ``/one_a``, which no node of the scene is called."""
        from pythontk import RigTransfer

        graph = RigGraph.from_dict({"nodes": [{"id": "/one_a", "path": "|one:a"}]})
        refused = {"kind": "failed", "reason": "builder_raised", "record": "r1", "nodes": ["/one_a"], "detail": {"error": "RigRefusal: /one_a: its size plays; /one_ab is none"}}
        logger = _FakeLogger()
        RigTransfer._report({"built": [], "report": [refused]}, 0, logger, {}, said=graph.spoken)
        self.assertIn("RigRefusal: /one:a: its size plays; /one_ab is none", logger.warning_lines[-1])

    def _section(self, samples=None):
        graph = _graph([_blend("r1", target="/a", sources=("/ctrl",))]).to_dict()
        return {"graph": graph, "verify_samples": samples or {}}

    def _result(self, built=("r1",)):
        return {
            "built": list(built),
            "baked": [],
            "verify": ["r1"],
            "report": [{"kind": "native", "record": "r1", "nodes": ["/a"]}],
            "edits": [],
        }

    def test_no_graph_does_nothing_at_all(self):
        from pythontk import RigTransfer

        builder = _FakeBuilder(self._result())
        for section in (None, {}, {"graph": None}):
            self.assertIsNone(RigTransfer.apply(section, builder, []))
        self.assertEqual(builder.calls, [])

    def test_commit_happens_AFTER_the_measurement_and_inside_no_scope(self):
        # Committing first would delete the payload's keys before anything was
        # measured, leaving a record that then FAILS verification with no
        # motion at all -- worse than either outcome on its own.
        from pythontk import RigTransfer

        builder = _FakeBuilder(self._result(), {"/a": (0.0, 0.0, 0.0)})
        RigTransfer.apply(self._section({"/a": {"1": [0.0, 0.0, 0.0]}}), builder, [])
        kinds = [c[0] for c in builder.calls]
        self.assertLess(kinds.index("scope_out"), kinds.index("commit"))
        self.assertLess(kinds.index("build"), kinds.index("scope_in"))
        self.assertEqual(kinds.count("scope_in"), 1)

    def test_a_diverged_record_is_never_committed(self):
        from pythontk import RigTransfer

        # Sampled at the origin, measured a meter away: a miss at 1 cm.
        builder = _FakeBuilder(self._result(), {"/a": (1.0, 0.0, 0.0)})
        result = RigTransfer.apply(
            self._section({"/a": {"1": [0.0, 0.0, 0.0]}}), builder, []
        )
        self.assertEqual(result["built"], [])
        self.assertNotIn("commit", [c[0] for c in builder.calls])
        self.assertIn(("remove", "r1"), builder.calls)

    def test_a_record_whose_target_only_turns_is_measured_by_its_axes(self):
        # The section carries each node's sampled axes and the builder samples
        # its own: a record that leaves its target in place but unturned is
        # taken back, one that turns it as the source did is committed.
        from pythontk import RigTransfer

        rest = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        turned = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
        section = self._section({"/a": {"1": [0.0, 0.0, 0.0], "12": [0.0, 0.0, 0.0]}})
        section["verify_axes"] = {"/a": {"1": rest, "12": turned}}

        def z_up(axes):  # the source is Maya's (Y up), the target Z up
            return [(x, -z, y) for x, y, z in axes]

        for target, committed in ((turned, True), (rest, False)):
            builder = _FakeBuilder(
                self._result(),
                {"/a": (0.0, 0.0, 0.0)},
                axes={"/a": {1: z_up(rest), 12: z_up(target)}},
            )
            result = RigTransfer.apply(section, builder, [])
            self.assertEqual(result["built"], ["r1"] if committed else [])
            self.assertEqual(("commit", "r1") in builder.calls, committed)

    def test_the_destructive_edits_are_reported_not_silent(self):
        from pythontk import RigTransfer

        result = self._result()
        result["edits"] = ["3 connected bone(s) unglued"]
        builder = _FakeBuilder(result, {"/a": (0.0, 0.0, 0.0)})
        logger = _FakeLogger()
        RigTransfer.apply(
            self._section({"/a": {"1": [0.0, 0.0, 0.0]}}), builder, [], logger=logger
        )
        joined = " ".join(logger.info_lines)
        self.assertIn("2 baked key curve(s) deleted", joined)
        self.assertIn("3 connected bone(s) unglued", joined)
        self.assertIn("1 record(s) built", joined)

    def test_a_record_the_plan_left_to_the_bake_is_named(self):
        # What the plan never built was counted by reason alone: a rig that arrived
        # with a part baked named no record, so nothing said which part to look at.
        from pythontk import RigTransfer

        result = self._result()
        result["report"] = [
            {"kind": "baked", "severity": "info", "reason": "no_builder", "record": "wheel_spin"},
            {"kind": "baked", "severity": "info", "reason": "no_builder", "record": "door_open"},
            {"kind": "cyclic", "severity": "warn", "reason": "cyclic", "record": "loop_a", "detail": {"op": "transform/aim"}},
        ]
        builder = _FakeBuilder(result, {"/a": (0.0, 0.0, 0.0)})
        logger = _FakeLogger()
        RigTransfer.apply(self._section({"/a": {"1": [0.0, 0.0, 0.0]}}), builder, [], logger=logger)
        warned = " ".join(logger.warning_lines)
        self.assertIn("wheel_spin", warned)
        self.assertIn("door_open", warned)
        self.assertIn("loop_a", warned)

    def test_a_node_maya_counts_from_where_it_stood_is_named(self):
        """Added: 2026-12-24. What nothing sets of a place laid on a surface follows no law but
        how the scene was played (``params.walks``): the rig is built, and says so."""
        from pythontk import RigTransfer

        for walks in (True, False):
            section = self._section({"/a": {"1": [0.0, 0.0, 0.0]}})
            laid = {"id": "r1", "shape": "transform", "op": "surface", "target": {"id": "/a", "channels": ["translate"]}, "sources": [{"id": "/ground", "role": "surface"}], "params": {"walks": True} if walks else {}}
            section["graph"] = dict(section["graph"], records=[laid])
            logger = _FakeLogger()
            RigTransfer.apply(section, _FakeBuilder(self._result(), {"/a": (0.0, 0.0, 0.0)}), [], logger=logger)
            told = [line for line in logger.warning_lines if "laid on a surface: a." in line]
            self.assertEqual(len(told), int(walks), logger.warning_lines)

    def test_a_record_left_baked_is_named_by_what_it_is(self):
        # The log gave `rec_004`, which nobody can find in a scene.
        from pythontk import RigTransfer

        result = dict(
            self._result(),
            report=[{"kind": "baked", "severity": "info", "reason": "opaque", "record": "rec_004"}],
        )
        lost = {
            "id": "rec_004",
            "shape": "opaque",
            "op": "opaque",
            "targets": [{"id": "/a"}],
            "params": {"origin": {"node_type": "floatMath", "node": "floatMath1"}},
        }
        section = self._section({"/a": {"1": [0.0, 0.0, 0.0]}})
        section["graph"]["records"].append(lost)
        logger = _FakeLogger()
        RigTransfer.apply(section, _FakeBuilder(result, {"/a": (0.0, 0.0, 0.0)}), [], logger=logger)
        self.assertIn("floatMath floatMath1", " ".join(logger.warning_lines))
        self.assertIn("rec_004", " ".join(logger.warning_lines))

    def test_nothing_destroyed_says_nothing_about_destruction(self):
        from pythontk import RigTransfer

        builder = _FakeBuilder(self._result(built=()), {"/a": (0.0, 0.0, 0.0)})
        logger = _FakeLogger()
        RigTransfer.apply(self._section(), builder, [], logger=logger)
        self.assertNotIn("deleted", " ".join(logger.info_lines))

    def test_the_source_fallback_is_the_PRODUCERS_and_differs_by_direction(self):
        # A graph that omits its unit is assumed to be the OTHER app's
        # convention, and the two directions disagree: Maya samples in
        # centimeters Y-up, Blender in meters Z-up. One shared constant here
        # scales every sample by 100 and swaps two axes for one of them --
        # which diverges every record and reads as "the rig would not transfer".
        from pythontk import RigTransfer

        graph = _graph([_blend("r1", target="/a", sources=("/ctrl",))]).to_dict()
        graph["source"] = {"app": "blender"}  # states no unit at all
        section = {"graph": graph, "verify_samples": {"/a": {"1": [0.0, 1.0, 0.0]}}}

        def run(**over):
            # Sampled 1 unit up in the SOURCE's frame; the builder reports the
            # metres/Z-up position of that point. Only the right assumption
            # converts them onto each other.
            builder = _FakeBuilder(self._result(), {"/a": (0.0, 0.0, 1.0)})
            RigTransfer.apply(section, builder, [], **over)
            return builder

        # Blender producer: 1 m up in Y-up source space -> (0, 0, 1) m. Passes.
        kept = run(source_unit="m", source_up_axis="y")
        self.assertIn(("commit", "r1"), kept.calls)
        # Maya's centimeter default on the same graph is 100x off: demoted.
        lost = run(source_unit="cm", source_up_axis="y")
        self.assertNotIn(("commit", "r1"), lost.calls)

    def test_a_graph_that_states_no_unit_is_warned_about_not_absorbed(self):
        from pythontk import RigTransfer

        graph = _graph([_blend("r1", target="/a", sources=("/ctrl",))]).to_dict()
        graph["source"] = {"app": "maya"}
        logger = _FakeLogger()
        RigTransfer.apply(
            {"graph": graph},
            _FakeBuilder(self._result()),
            [],
            logger=logger,
        )
        self.assertTrue(
            any("states no linear unit" in w for w in logger.warning_lines),
            logger.warning_lines,
        )

    def test_a_graph_that_states_its_unit_overrides_the_fallback(self):
        from pythontk import RigTransfer

        graph = _graph([_blend("r1", target="/a", sources=("/ctrl",))]).to_dict()
        graph["source"] = {"app": "maya", "linear_unit": "m", "up_axis": "y"}
        logger = _FakeLogger()
        builder = _FakeBuilder(self._result(), {"/a": (0.0, 0.0, 1.0)})
        RigTransfer.apply(
            {"graph": graph, "verify_samples": {"/a": {"1": [0.0, 1.0, 0.0]}}},
            builder,
            [],
            source_unit="cm",  # the graph's own "m" must win over this
            source_up_axis="y",
            logger=logger,
        )
        self.assertIn(("commit", "r1"), builder.calls)
        self.assertEqual(logger.warning_lines, [])

    def test_a_section_goes_without_the_records_of_nodes_left_out(self):
        """Every node of a record named: the record goes. One that touches
        another node stays, and with nothing left out the section is itself."""
        from pythontk import RigTransfer

        section = self._section()
        self.assertEqual(RigTransfer.without(section, ["/a", "/ctrl"])["graph"]["records"], [])
        self.assertIs(RigTransfer.without(section, ["/a"]), section)
        self.assertIs(RigTransfer.without(section, []), section)
        self.assertIsNone(RigTransfer.without(None, ["/a"]))

    def test_a_program_that_reads_the_clock_alone_is_no_node_s(self):
        """Bug: a program that touches no node was left out with the helper that works it out in
        the scene written, so an expression over the frame alone never came home. Fixed: 2026-12-23"""
        from pythontk import RigTransfer

        section = {
            "graph": {
                "nodes": [{"id": "/helper"}, {"id": "/box"}],
                "records": [
                    {"id": "p", "shape": "channel", "op": "program", "target": "/expression1.O", "sources": [], "params": {"program": "O[0] = frame"}},
                    {"id": "h", "shape": "channel", "op": "expr", "target": "/helper.translate.x", "sources": [{"measure": "clock"}], "params": {"expr": "a"}},
                ],
            }
        }
        kept = RigTransfer.without(section, ["/helper"])["graph"]["records"]
        self.assertEqual([record["id"] for record in kept], ["p"])

    def test_two_nodes_of_one_name_are_told_apart(self):
        """Two characters share their bones' names: what one's records say of a bone is
        nothing of the other's (each was matched by its last name). Added: 2026-12-21"""
        from pythontk import RigTransfer

        def turned(who, **params):
            return {"id": who, "shape": "s", "op": "o", "target": {"id": f"/{who}/hand"}, "sources": [{"id": f"/{who}/ctl"}], "params": params}

        section = {"graph": {"records": [turned("a", blend=0.5), turned("b")]}}
        self.assertEqual(RigTransfer.led(section), {"/a/hand", "/b/hand"})
        self.assertEqual(RigTransfer.mixed(section), {"/a/hand"})
        self.assertEqual([r["id"] for r in RigTransfer.without_led(section, ["/a/hand"])["graph"]["records"]], ["b"])
        self.assertEqual([r["id"] for r in RigTransfer.without(section, ["/a/hand", "/a/ctl"])["graph"]["records"]], ["b"])

    def test_a_node_left_an_angle_is_stated_by_its_own_channels(self):
        """Bug, fixed 2026-12-25: the angle a constraint skips was told from where its node
        stands, past a quarter turn as another set of the three."""
        from pythontk import RigTransfer

        records = [{"id": what, "shape": "s", "op": "o", "target": {"id": f"/{what}"}, "sources": [], "params": {"skip": {what: ["y"]}}} for what in ("rotate", "translate")]
        self.assertEqual(RigTransfer.mixed({"graph": {"records": records}}), {"/rotate"})

    def test_what_works_a_constraint_that_went_goes_with_it(self):
        """A constraint's own weight is a plug only its record makes: worked by a record left
        behind, that one found no node, and took its rig with it. A child the scene holds, which a
        constraint reads its weight off, keeps its own. Added: 2026-12-23"""
        from pythontk import RigTransfer

        def weighed(plug):
            source = {"id": "/lead", "role": "space", "weight": {"plug": plug}}
            return {
                "graph": {
                    "nodes": [{"id": "/arm"}, {"id": "/arm/copy"}, {"id": "/arm/switch", "rest": {"translate": [0, 0, 0]}}, {"id": "/lead"}],
                    "records": [
                        {"id": "held", "shape": "transform", "op": "blend", "target": {"id": "/arm"}, "sources": [source]},
                        {"id": "weight", "shape": "channel", "op": "linear", "target": plug, "sources": [{"plug": "/lead.fk", "role": "a"}]},
                    ],
                }
            }

        kept = lambda plug: [r["id"] for r in RigTransfer.without_led(weighed(plug), ["/arm"])["graph"]["records"]]  # noqa: E731
        self.assertEqual(kept("/arm/copy.w0"), [])
        self.assertEqual(kept("/arm/switch.fk"), ["weight"])

    def test_a_section_is_planned_before_it_is_stated(self):
        """What a target refuses plays on its own channels, so a writer states it so: one stated
        still where its record would have moved it left every reader of it to miss by that motion.
        Added: 2026-12-23"""
        from pythontk import RigTransfer

        records = [_blend("r1", target="/a", sources=("/lead",)), {**_blend("r2", target="/b", sources=("/lead",)), "op": "unheard_of"}]
        section = {"graph": _graph(records).to_dict(), "verify_samples": {"/a": {}}}
        kept = RigTransfer.planned(section, _capability(BLEND_OK).to_dict())
        self.assertEqual(RigTransfer.led(kept), {"/a"})
        self.assertEqual((kept["verify_samples"], len(section["graph"]["records"])), ({"/a": {}}, 2))
        self.assertIsNone(RigTransfer.planned(None, _capability(BLEND_OK).to_dict()))

    def test_a_section_names_the_nodes_its_records_touch(self):
        from pythontk import RigTransfer

        self.assertEqual(RigTransfer.named(self._section()), {"/a", "/ctrl"})
        self.assertEqual(RigTransfer.named(None), set())

    def test_a_constraint_that_moves_nothing_names_its_node_and_what_it_would_read(self):
        """It was none's: one on a writer's own helper stayed, one on the scene's was none of its rig.
        Fixed: 2026-12-29"""
        from pythontk import RigTransfer

        held = {"type": "COPY_LOCATION", "name": "hold", "settings": {}, "targets": [{"id": "/lead"}]}
        section = {"graph": {"nodes": [{"id": "/a"}, {"id": "/lead"}], "records": [{"id": "r", "shape": "idle", "op": "stack", "target": {"id": "/a"}, "sources": [{"id": "/lead"}], "params": {"constraints": [held]}}]}}
        self.assertEqual((RigTransfer.named(section), RigTransfer.led(section)), ({"/a", "/lead"}, set()))
        self.assertIs(RigTransfer.without(section, ["/a"]), section)
        self.assertEqual(RigTransfer.without(section, ["/a", "/lead"])["graph"]["records"], [])

    def test_a_program_names_no_node_of_the_scene(self):
        """A program stands nowhere: what it reads and drives are named, never it."""
        from pythontk import RigTransfer

        section = {
            "graph": {
                "nodes": [{"id": "/solver", "kind": "program"}, {"id": "/ctrl"}, {"id": "/arm"}],
                "records": [
                    {"id": "p", "shape": "channel", "op": "program", "target": "/solver.O", "sources": [{"plug": "/ctrl.tx", "role": "I0"}], "params": {"program": "O[0] = I[0]"}},
                    {"id": "w", "shape": "channel", "op": "linear", "target": "/arm.rx", "sources": [{"plug": "/solver.O[0]", "role": "a"}], "params": {"scale": 1.0, "offset": 0.0}},
                ],
            }
        }
        self.assertEqual(RigTransfer.named(section), {"/ctrl", "/arm"})

    def test_a_material_names_no_node_and_hides_none_of_its_name(self):
        """A material stands nowhere: a node of the scene that shares its name is named
        all the same. Added: 2026-12-19"""
        from pythontk import RigTransfer

        section = {
            "graph": {
                "nodes": [{"id": "/mat", "path": "mat", "kind": "material"}, {"id": "/grp/mat"}, {"id": "/ctrl"}],
                "records": [
                    {"id": "g", "shape": "channel", "op": "linear", "target": "/mat.opacity.gain", "sources": [{"plug": "/ctrl.fade", "role": "a"}], "params": {"scale": 1.0, "offset": 0.0}},
                    {"id": "t", "shape": "channel", "op": "linear", "target": "/grp/mat.tx", "sources": [{"plug": "/ctrl.tx", "role": "a"}], "params": {"scale": 1.0, "offset": 0.0}},
                ],
            }
        }
        self.assertEqual(RigTransfer.named(section), {"/ctrl", "/grp/mat"})
        section["graph"]["records"].pop()
        self.assertEqual(RigTransfer.named(section), {"/ctrl"})


class TestMachineryClassify(unittest.TestCase):
    """What a baked rig leaves behind -- the rule, with no DCC in it."""

    # A rig beside the scene's own furniture: one control under its wrapper
    # group with a constraint of its own, an up-vector locator nothing names, a
    # spline handle and its curve, a driver joint, a deform joint, and content.
    SCENE = {
        "|grp": "group",
        "|grp|cube": "content",
        "|grp|cube|cube_parentConstraint1": "constraint",
        "|rig": "group",
        "|rig|ctrl_GRP": "group",
        "|rig|ctrl_GRP|ctrl": "control",
        "|rig|ctrl_GRP|ctrl|ctrl_pointConstraint1": "constraint",
        "|rig|up_loc": "locator",
        "|rig|ik": "ik",
        "|rig|ik_curve": "control",
        "|skel": "joint",
        "|skel|j1": "joint",
        "|driver_jnt": "joint",
        "|artist_null": "group",
        "|data_export": "locator",
        "|cam": "content",
    }
    SEEDS = (
        "|grp|cube|cube_parentConstraint1",
        "|rig|ctrl_GRP|ctrl",
        "|rig|ctrl_GRP|ctrl|ctrl_pointConstraint1",
        "|rig|ik",
        "|rig|ik_curve",
        "|driver_jnt",
    )
    # |skel|j1 deforms the cube; |driver_jnt only skins the rig's own curve.
    PROTECTED = ("|skel|j1",)

    def named(self, **kwargs):
        from pythontk import RigMachinery

        kwargs.setdefault("seeds", self.SEEDS)
        kwargs.setdefault("protected", self.PROTECTED)
        return RigMachinery.classify(dict(self.SCENE), **kwargs)

    def test_the_rigs_apparatus_by_kind_wrapper_groups_included(self):
        self.assertEqual(
            self.named(),
            {
                "|driver_jnt": "joint",
                "|grp|cube|cube_parentConstraint1": "constraint",
                "|rig": "group",
                "|rig|ctrl_GRP": "group",
                "|rig|ctrl_GRP|ctrl": "control",
                "|rig|ctrl_GRP|ctrl|ctrl_pointConstraint1": "constraint",
                "|rig|ik": "ik",
                "|rig|ik_curve": "control",
                "|rig|up_loc": "locator",
            },
        )

    def test_content_keeps_every_ancestor_that_holds_it(self):
        # |grp holds the cube, so the group survives while the constraint node
        # sitting UNDER the cube does not: protection propagates up, never down.
        named = self.named()
        self.assertNotIn("|grp", named)
        self.assertNotIn("|grp|cube", named)
        self.assertIn("|grp|cube|cube_parentConstraint1", named)

    def test_an_influence_of_content_and_its_ancestors_survive(self):
        named = self.named()
        self.assertNotIn("|skel|j1", named)
        self.assertNotIn("|skel", named)

    def test_a_joint_only_the_rigs_own_curve_needs_is_apparatus(self):
        self.assertEqual(self.named().get("|driver_jnt"), "joint")

    def test_apparatus_means_connected_to_a_rig_not_draws_nothing(self):
        # The half that matters. A scene's own marker and an empty null draw
        # nothing either; taking them would be a loss nobody asked for.
        named = self.named()
        self.assertNotIn("|data_export", named)
        self.assertNotIn("|artist_null", named)

    def test_a_group_holding_only_rig_is_swept_all_the_way_down(self):
        # |rig|up_loc is named by nothing and nothing hangs off it: it is reached
        # only because the group above it turned out to hold rig and nothing else.
        self.assertIn("|rig|up_loc", self.named())

    def test_an_unclassifiable_kind_counts_as_content(self):
        from pythontk import RigMachinery

        scene = dict(self.SCENE)
        scene["|rig|ctrl_GRP|ctrl"] = "nparticle"  # a shape nobody taught it
        named = RigMachinery.classify(scene, seeds=self.SEEDS, protected=self.PROTECTED)
        self.assertNotIn("|rig|ctrl_GRP|ctrl", named)
        self.assertNotIn("|rig|ctrl_GRP", named)  # and it protects its holder

    def test_protected_beats_a_seed(self):
        named = self.named(protected=self.PROTECTED + ("|rig|ctrl_GRP|ctrl",))
        self.assertNotIn("|rig|ctrl_GRP|ctrl", named)
        self.assertNotIn("|rig|ctrl_GRP", named)
        self.assertIn("|rig|ik", named)  # the rest of the rig still goes

    def test_no_seeds_names_nothing(self):
        self.assertEqual(self.named(seeds=()), {})

    def test_an_empty_scene_is_not_an_error(self):
        from pythontk import RigMachinery

        self.assertEqual(RigMachinery.classify({}, seeds=("|a",)), {})

    def test_the_separator_is_the_callers(self):
        from pythontk import RigMachinery

        scene = {"/rig": "group", "/rig/ctrl": "control", "/mesh": "content"}
        self.assertEqual(
            RigMachinery.classify(scene, seeds=["/rig/ctrl"], separator="/"),
            {"/rig": "group", "/rig/ctrl": "control"},
        )


class TestMachineryUnambiguous(unittest.TestCase):
    """A carrier keeps names and loses paths, so a shared leaf is a hazard."""

    def test_a_leaf_shared_with_a_survivor_is_given_up_on(self):
        from pythontk import RigMachinery

        kinds = {"|rig|up_loc": "locator", "|rig|ctrl": "control"}
        kept, dropped = RigMachinery.unambiguous(
            kinds, ["|rig|up_loc", "|rig|ctrl", "|elsewhere|up_loc", "|mesh"]
        )
        self.assertEqual(kept, {"|rig|ctrl": "control"})
        self.assertEqual(dropped, ("|rig|up_loc",))

    def test_a_node_under_named_apparatus_is_not_a_survivor(self):
        # A carrier may land a SHAPE as its own object; it travels with its
        # transform, so it must not make that transform ambiguous.
        from pythontk import RigMachinery

        kinds = {"|rig|ctrl": "control"}
        kept, dropped = RigMachinery.unambiguous(
            kinds, ["|rig|ctrl", "|rig|ctrl|ctrlShape", "|other|ctrlShape"]
        )
        self.assertEqual(kept, kinds)
        self.assertEqual(dropped, ())

    def test_two_apparatus_nodes_may_share_a_leaf(self):
        # Both go: deleting either by name is right.
        from pythontk import RigMachinery

        kinds = {"|a|ctrl": "control", "|b|ctrl": "control"}
        kept, dropped = RigMachinery.unambiguous(kinds, list(kinds) + ["|mesh"])
        self.assertEqual(kept, kinds)
        self.assertEqual(dropped, ())


class TestMachinerySelect(unittest.TestCase):
    """The far side's half: name-matched, subtree-checked, refused out loud."""

    SECTION = {
        "|rig|ctrl": "control",
        "|rig|up_loc": "locator",
        "|skel": "joint",
        "|rig|driven": "control",
    }
    SUBTREES = {
        "body": ["body"],
        "skel": ["skel"],
        "ctrl": ["ctrl", "ctrlShape", "ctrlShape1"],
        "up_loc.001": ["up_loc.001"],
        "driven": ["driven"],
        "data_export": ["data_export"],
    }

    def select(self, **kwargs):
        from pythontk import RigMachinery

        kwargs.setdefault("protected", ("body", "skel", "driven"))
        return RigMachinery.select(self.SECTION, dict(self.SUBTREES), **kwargs)

    def test_the_named_apparatus_goes_with_what_hangs_under_it(self):
        doomed, _ = self.select()
        self.assertEqual(
            doomed,
            {
                "ctrl": "control",
                "ctrlShape": "control",
                "ctrlShape1": "control",
                "up_loc.001": "locator",
            },
        )

    def test_a_carriers_collision_suffix_still_matches(self):
        self.assertIn("up_loc.001", self.select()[0])

    def test_a_protected_subtree_is_refused_by_name(self):
        _, refused = self.select()
        self.assertEqual(refused, ("driven", "skel"))

    def test_nothing_the_section_does_not_name_is_touched(self):
        doomed, _ = self.select()
        self.assertNotIn("data_export", doomed)
        self.assertNotIn("body", doomed)

    def test_an_empty_section_is_a_no_op(self):
        from pythontk import RigMachinery

        self.assertEqual(RigMachinery.select({}, self.SUBTREES), ({}, ()))

    def test_what_landed_by_a_known_name_is_matched_by_no_other(self):
        """A scene's maker says what it made of each node: a node numbered beside one of
        the apparatus is another's. Added: 2026-12-21"""
        from pythontk import RigMachinery

        subtrees = {"ctrl": ["ctrl", "tip"], "ctrl.001": ["ctrl.001"], "skel": ["skel", "body"]}
        self.assertEqual(
            RigMachinery.drop({"ctrl": "control", "skel": "joint"}, subtrees, protected=("body",)),
            ({"ctrl": "control", "tip": "control"}, ("skel",)),
        )

    def test_the_producers_separator_is_the_callers(self):
        # The other direction spells its paths with "/" (Blender's prim paths),
        # and taking the whole path for the leaf would match nothing at all --
        # a strip that silently does nothing is the failure this guards.
        from pythontk import RigMachinery

        doomed, _ = RigMachinery.select(
            {"/rig/ctrl": "control", "/rig/up_loc": "locator"},
            {"ctrl": ["ctrl"], "up_loc": ["up_loc"], "body": ["body"]},
            protected=("body",),
            separator="/",
        )
        self.assertEqual(doomed, {"ctrl": "control", "up_loc": "locator"})

    def test_the_tally_counts_what_went_by_kind(self):
        from pythontk import RigMachinery

        doomed, _ = self.select()
        self.assertEqual(RigMachinery.tally(doomed), {"control": 3, "locator": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)

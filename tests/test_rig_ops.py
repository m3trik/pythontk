# !/usr/bin/python
# coding=utf-8
"""What each op of a rig graph is, stated once for both apps (``RigGraph.OPS``): the rows by
themselves, every record of a file against its row, and Maya's builder watched for what it asks
(Blender's is watched where it lives, by a suite of this name)."""

import copy
import gzip
import math
import os
import tempfile
import unittest

import pythontk as ptk
from pythontk import MaRigBuilder, RigCapability, RigGraph, RigOpWatch, RigPlanner
from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord
from pythontk.core_utils.engines.rig_graph.rig_ops import RigOp, RigParam
from test_ma_rigging import _Case

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
#: Files whose records say, between them, most of what any fixture's do.
FILES = ("ma_stretches", "ma_lost_up", "ma_place_reads", "ma_rivets_bones", "ma_rivets_left", "ma_shares", "ma_turns")
EVERY = {"target": "every", "builds": [key for key in RigGraph.OPS if key != "opaque/opaque"]}


def _record(key, target="/a", sources=(), **params):
    shape, op = key.split("/")
    return {"id": "r1", "shape": shape, "op": op, "target": target, "sources": list(sources), "params": params}


class TestRows(unittest.TestCase):
    def test_each_holds_to_itself(self):
        """A default is a value its own type takes, what a parameter hangs on is one of its op,
        and every line says something."""
        for key, op in RigGraph.OPS.items():
            for path, row in op.params.items():
                with self.subTest(op=key, param=path):
                    self.assertTrue(row.help.strip())
                    if row.default is not None:
                        self.assertEqual(row.fault(list(row.default) if isinstance(row.default, tuple) else row.default), "")
                    on, values = row.when
                    if on:
                        self.assertTrue(any(name == on or name.startswith(f"{on}.") for name in op.params), on)
                        self.assertLessEqual(set(values), {True, False} if op.params.get(on, row).type is bool else set(op.ways(on)) if values else set())

    def test_a_record_that_says_what_its_op_does_not_is_told_and_never_built(self):
        """Bug, fixed 2026-12-24: a misspelled parameter, a plug where nothing moves and a word
        that is none were dropped, or raised, with the graph called sound."""
        path = {"u": 0.5, "up_ref": {"kind": "axis", "vector": [0, 1, 0]}}
        curve = [{"role": "curve", "id": "/way"}]
        for where, params, sources in (
            ("folow", {**path, "folow": False}, curve),
            ("up_ref.kind", {**path, "up_ref": {"kind": "axes", "vector": [0, 1, 0]}}, curve),
            ("up_ref.vector", {**path, "up_ref": {"kind": "axis"}}, curve),
            ("follow", {**path, "follow": {"plug": "/c.follow"}}, curve),
            ("u", {"follow": False}, curve),
            ("curve", path, ()),
            ("rail", path, [*curve, {"role": "rail", "id": "/b"}]),
        ):
            with self.subTest(where=where):
                graph = RigGraph.from_dict({"version": 1, "nodes": [{"id": i} for i in ("/a", "/b", "/c", "/way")], "records": [_record("transform/path", {"id": "/a"}, sources, **params)]})
                self.assertTrue(any(f": {where}: " in told for told in graph.problems()), graph.problems())
                plan = RigPlanner.plan(graph, RigCapability.from_dict(EVERY))
                self.assertEqual((plan.build, plan.report[0].reason), ([], "malformed"))

    def test_a_record_has_one_of_the_sources_that_stand_for_one_another(self):
        """Bug, fixed 2026-12-27: an aim at nothing, and a node laid on nothing, were called sound,
        for each of the roles that could say what for was one a record may leave out."""
        aim = {"aim_axis": [1, 0, 0], "up_ref": {"kind": "none"}}
        for key, params, roles, sound in (
            ("transform/aim", aim, (), False),
            ("transform/aim", aim, ("up",), False),
            ("transform/aim", aim, ("target", "curve"), False),
            ("transform/aim", aim, ("target", "target"), True),
            ("transform/surface", {}, (), False),
            ("transform/surface", {}, ("surface", "curve"), False),
            ("transform/surface", {}, ("curve",), True),
        ):
            with self.subTest(op=key, roles=roles):
                sources = [{"role": role, "id": "/b"} for role in roles]
                graph = RigGraph.from_dict({"version": 1, "nodes": [{"id": "/a"}, {"id": "/b"}], "records": [_record(key, {"id": "/a"}, sources, **params)]})
                self.assertEqual([told for told in graph.problems() if "takes one of them" in told] == [], sound, graph.problems())

    def test_an_op_there_is_no_row_for_is_told(self):
        graph = {"version": 1, "nodes": [{"id": "/a"}], "records": [_record("transform/pathe", {"id": "/a"})]}
        self.assertTrue(any("unknown op 'transform/pathe'" in told for told in RigGraph.from_dict(graph).problems()))


class TestFiles(unittest.TestCase):
    """The records Maya's own files are read as."""

    @classmethod
    def setUpClass(cls):
        cls.graphs = {}
        with tempfile.TemporaryDirectory() as folder:
            for name in FILES:
                path = os.path.join(folder, f"{name}.ma")
                with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as packed, open(path, "wb") as plain:
                    plain.write(packed.read())
                cls.graphs[name] = ptk.MaReading(path).graph()

    def test_every_record_is_what_its_op_is(self):
        for name, graph in self.graphs.items():
            with self.subTest(name):
                self.assertTrue(graph["records"])
                self.assertEqual(RigGraph.from_dict(graph).problems(), [])

    @staticmethod
    def bare(graph):
        """*graph* with nothing said that stands at its row's default."""
        graph = copy.deepcopy(graph)
        for record in graph["records"]:
            rows = RigGraph.OPS[f"{record['shape']}/{record['op']}"].params
            for path, row in rows.items():
                *maps, last = path.split(".")
                for held in record["sources"] if maps[:1] == ["sources"] else [record.get("params", {})]:
                    for name in maps[maps[:1] == ["sources"] :]:
                        held = held.get(name) or {}
                    said = held.get(last)
                    if row.default is not None and (tuple(said) if isinstance(said, list) else said) == row.default:
                        del held[last]
        return graph

    def test_what_is_left_out_is_planned_as_its_default(self):
        """Bug, fixed 2026-12-24: a blend that left out ``compose`` was built as an
        ``independent`` one and planned as a ``matrix`` one, so a limb that reads its own
        place was called a cycle and baked. So a skin that left out ``geometry`` was built as
        a mesh's, and was no carried one in the plan."""
        left_out = 0
        for name, graph in self.graphs.items():
            with self.subTest(name):
                said, bare = (RigGraph.from_dict(one) for one in (graph, self.bare(graph)))
                left_out += graph != bare.to_dict()
                plans = [RigPlanner.plan(one, RigCapability.from_dict(EVERY)) for one in (said, bare)]
                self.assertEqual(*[(sorted(plan.build), sorted(plan.bake)) for plan in plans])
                self.assertEqual(*[[(record.reads(), record.writes(), record.free_ids(), record.hung_ids(), record.carried) for record in one.records] for one in (said, bare)])
        self.assertTrue(left_out)


class _Builder:
    """A builder that asks through each way one is written."""

    TURNS = {"front": 0, "up": 1, "side": 2, "along": 0, "roll": 0}

    def build(self, record):
        params = record.params.copy()
        params.get("u"), params.get("parametric"), params.get("follow", True), params.get("constraints"), params.get("laps"), params.get("beyond"), params.get("own")
        params.get("kind"), params.get("local"), params.get("percent"), params.get("blend"), params.get("blend_interp")
        for name, none in (("front_axis", (1.0, 0.0, 0.0)), ("up_axis", (0.0, 1.0, 0.0))):  # by a loop
            params.get(name) or none
        self.leans(params.get("bank") or {})
        twist = params.get("twist") or {}
        [twist.get(way) for way in self.TURNS]  # by a table
        for word in ("up_ref", "skip", "blend_whole", "blend_adds", "blend_axes", "half_turns"):
            self.whole(params.get(word) or {})
        # open: a name in a comment asks for nothing, nor does one in a string: "open"

    @staticmethod
    def leans(bank):
        return bank["scale"] if "limit" in bank else None

    @classmethod
    def whole(cls, said):
        return {name: cls.whole(one) if isinstance(one, dict) else one for name, one in said.items()}  # by the whole map


class TestWatch(unittest.TestCase):
    """What a builder forgets of an op is told, and nothing it asks for is."""

    RECORD = _record(
        "transform/path", {"id": "/a"}, [{"role": "curve", "id": "/way"}], u=0.5, bank={"scale": 1.0, "limit": 1.0}, twist={"up": 1.0}, up_ref={"kind": "axis", "vector": [0, 1, 0]},
        skip={"translate": ["z"]}, blend=0.5, blend_whole={"translate": ["x"]}, blend_axes={"translate": {"y": 0.1}, "rotate": {"y": 0.1}}, blend_adds={"translate": [0, 0, 0], "rotate": [0, 0, 0]},
        half_turns={"x": 1, "y": -1, "z": 1},
    )  # fmt: skip

    def unasked(self, builder, refuses=None, left=None):
        with RigOpWatch(RigCapability("toy", ("transform/path",), {"transform/path": refuses or {}})) as watch:
            builder.build(RigRecord.from_dict(self.RECORD))
        self.assertIs(type(RigRecord.from_dict(self.RECORD).params), dict)  # and it watches no longer
        return watch.unasked({"transform/path": left or {}})

    def declared(self, **rows):
        """The path op with *rows* more, for a test."""
        op, was = RigGraph.OPS["transform/path"], dict(RigGraph.OPS)
        RigGraph.OPS["transform/path"] = RigOp(op.help, op.roles, {**op.params, **rows}, op.channels)
        self.addCleanup(RigGraph.OPS.update, was)

    def test_a_lookup_by_a_loop_a_table_or_a_whole_map_is_one(self):
        self.assertEqual(self.unasked(_Builder()), [])

    def test_what_a_builder_has_the_graph_read_is_asked_for(self):
        """How much of each axis is taken is said by three words that one reader puts together: a
        builder that asks that was told it never asks for them. Fixed: 2026-12-29"""

        class Reads(_Builder):
            def whole(self, said):
                return None if "translate" in said else super().whole(said)

        forgot = [f"transform/path: {word} is never asked for" for word in ("skip.rotate", "blend_whole.rotate", *(f"blend_axes.{what}.{axis}" for what in ("translate", "rotate") for axis in "xyz"))]
        adds = "transform/path: blend_adds.rotate is never asked for"
        self.assertCountEqual(self.unasked(Reads()), [*forgot, adds])

        class Has(Reads):
            def build(self, record):
                super().build(record)
                [RigGraph.taken(record.params, channel) for channel in ("translate", "rotate")]

        self.assertEqual(self.unasked(Has()), [forgot[2], forgot[4], adds])  # one axis it takes whole, one it leaves: no share of either is looked up

    def test_a_new_parameter_the_builder_forgot_is_told(self):
        """Read of one app and not built in the other, it would be lost with nothing said."""
        self.declared(open=RigParam(bool, "Whether the ends of the way let go.", False))
        self.assertEqual(self.unasked(_Builder()), ["transform/path: open is never asked for"])
        self.assertEqual(self.unasked(_Builder(), refuses={"open=True": "why"}), [])
        self.assertEqual(self.unasked(_Builder(), left={"open": "why"}), [])

    def test_a_default_other_than_the_row_s_is_told(self):
        class Other(_Builder):
            def leans(self, bank):
                return super().leans(bank), bank.get("scale", 1.0)

            def build(self, record):
                super().build(record)
                record.params.get("follow", False)

        self.assertEqual(self.unasked(Other()), ["transform/path: follow left out is False here, and True by its row"])

    def test_an_exception_that_says_nothing_is_told(self):
        said = self.unasked(_Builder(), refuses={"opne": "why"}, left={"u": "why", "opened": "why"})
        self.assertEqual(sorted(said), ["transform/path: opened is named as left, and is none of its", "transform/path: opne is refused, and is none of its", "transform/path: u is asked for, and is named as left"])


class TestMaya(_Case):
    """Maya's builder, watched while it builds."""

    #: The tests that between them build each op with all it may say, but what :meth:`more` does.
    BUILT = (
        "test_ma_humanik.TestHumanIk.test_a_characters_keying_groups_list_their_controls_by_number",
        "test_ma_mixes.TestMade.test_a_turn_mixed_as_one_is_taken_by_one_share",
        "test_ma_mixes.TestMade.test_it_lets_go_at_the_rest_it_is_told",
        "test_ma_reach.TestReach.test_no_joint_holds_a_key",
        "test_ma_rigging.TestAim.test_an_offset_turns_it_after_the_aim",
        "test_ma_rigging.TestChains.test_a_handle_made_for_a_goal_keeps_the_vector_its_plane_is_held_by",
        "test_ma_rigging.TestChains.test_a_handle_the_other_app_landed_holds_what_it_was_given_as_its_own",
        "test_ma_rigging.TestChains.test_a_number_of_a_pole_vector_worked_out_on_the_handle_itself_is_wired_once",
        "test_ma_rigging.TestCurves.test_a_chain_s_axes_are_its_joints_as_the_file_holds_them",
        "test_ma_rigging.TestCurves.test_a_fitted_chain_whose_flag_is_a_number_is_built_the_same",
        "test_ma_rigging.TestCurves.test_and_so_does_what_says_its_up",
        "test_ma_rigging.TestIdle.test_what_it_read_and_is_gone_it_reads_no_more",
        "test_ma_rigging.TestKeptOrTakenBack.test_a_curve_made_in_place_of_keys_takes_their_name",
        "test_ma_rigging.TestKeptOrTakenBack.test_two_on_one_node_taken_back_leave_it_as_it_was",
        "test_ma_rigging.TestPrograms.test_it_reads_back_as_the_program_it_was",
        "test_ma_rigging.TestSpaces.test_an_axis_it_skips_stays_the_driven_s_own",
        "test_ma_rigging.TestStack.test_it_is_read_back_by_the_other_app_s_words",
        "test_ma_rigging.TestWhatAConstraintsOwnNumberIs.test_a_formula_of_any_records_own_number_is_built_with_it",
        "test_ma_rivets.TestRecords.test_a_follicle_holds_an_offset_as_its_nodes_rotate_axis",
        "test_ma_rivets.TestRecords.test_it_is_given_where_it_rests",
        "test_ma_rivets.TestRecords.test_a_share_of_it_goes_beside_the_nodes_own",
        "test_ma_rivets.TestRecords.test_an_axis_it_leaves_its_node_is_that_node_s_alone",
        "test_ma_surfaces.TestBuilt.test_it_is_a_geometry_constraint_and_is_read_as_it_was",
        "test_ma_rigging.TestCurves.test_a_chain_takes_its_whole_curve_to_where_it_stands",
    )
    ADDS = dict.fromkeys(("blend_adds.translate", "blend_adds.rotate"), "whether it adds is all it asks: the file states where its node stands")
    ADDS.update(dict.fromkeys(("half_turns.x", "half_turns.y", "half_turns.z"), "Maya tells a half turn itself"))
    #: What it never asks for, and why that loses nothing.
    LEFT = {
        "transform/blend": ADDS,
        "points/skin": dict.fromkeys(("geometry", "weights", "bind", "rest_points", "geom_matrix", "method", "blends", "clusters"), "the file states its own skins"),
        "transform/rivet": ADDS,
        "transform/aim": {"up_ref.role": "its source is found by its own role", **ADDS},
        "transform/path": {"up_ref.role": "its source is found by its own role", **ADDS},
        "transform/ik": {"pole_ref.role": "its source is found by its own role", "blend_by": "asked by RigRecord.free_ids", "fold_scale": "Maya's solver takes it from the chain set up before, and the handles keep their order"},
        "transform/spline_ik": {"blend_by": "asked by RigRecord.free_ids"},
        "transform/character": {"solves": "Maya has the solver"},
    }

    def more(self):
        """Records that say what no other test here builds."""
        half = math.sqrt(0.5)
        aim = {"aim_axis": [1, 0, 0], "up_axis": [0, 1, 0]}
        goal, way, space = {"role": "target", "id": "/goal"}, {"role": "curve", "id": "/way"}, {"role": "space", "id": "/goal"}
        chain = {"chain": ["/bone0" + "".join(f"/bone{i}" for i in range(1, at + 1)) for at in range(5)]}
        spline = {**aim, "up_ref": {"kind": "object_axis", "role": "up_start", "axis": [0, 1, 0], "end": {"role": "up_end", "axis": [0, 1, 0]}}}
        ups = [{"role": "up_start", "id": "/goal"}, {"role": "up_end", "id": "/eye"}]
        still = {**aim, "up_ref": {"kind": "axis", "vector": [0, 1, 0], "end": {"vector": [0, half, half]}}}
        yield "transform/blend", {"id": "/eye"}, [space], {"compose": "matrix", "blend": 0.5, "blend_adds": {"translate": [0, 0, 0], "rotate": [0, 0, 0]}}
        yield "transform/blend", {"id": "/eye", "channels": ["scale"]}, [space], {"blend": 1.0, "blend_adds": {}, "rest": {"scale": [1, 2, 1]}}
        yield "transform/aim", {"id": "/eye"}, [goal], {**aim, "blend": 0.5, "blend_interp": "euler", "up_ref": {"kind": "point", "at": [0, 5, 0]}}
        yield "transform/aim", {"id": "/eye"}, [goal], {**aim, "blend": 0.5, "blend_whole": {"rotate": ["x", "y", "z"]}, "up_ref": {"kind": "axis", "vector": [0, 1, 0]}}
        yield "transform/aim", {"id": "/eye"}, [goal], {**aim, "blend": 0.5, "blend_adds": {"translate": [0, 0, 0], "rotate": [0, 0, 0]}, "rest": {"translate": [0, 0, 0], "rotate": [0, 0, 0]}}
        yield "transform/aim", {"id": "/eye"}, [goal], {**aim, "skip": {"rotate": ["x"]}}
        yield "transform/spline_ik", chain, [way, *ups], {**spline, "twist": {"distribution": "start_end", "start": 0.1, "end": 0.2}}
        yield "transform/spline_ik", chain, [way], {**still, "twist": {"distribution": "ramp", "turns": [0, 0.2, 0.5, 0.7, 1], "scale": 0.5}}
        yield "transform/path", {"id": "/eye"}, [way], {"u": 0.5, "bank": {"scale": 1.0, "limit": 1.5}, "up_ref": {"kind": "axis", "vector": [0, 1, 0]}}
        apart = {"blend": 0.5, "blend_interp": "euler", "blend_axes": {"translate": dict(zip("xyz", (0.1, 0.2, 0.3))), "rotate": dict(zip("xyz", (0.1, 0.2, 0.3)))}}
        yield "transform/blend", {"id": "/eye"}, [space], {"compose": "matrix", **apart}
        yield "transform/aim", {"id": "/eye"}, [goal], {**aim, **apart, "blend_axes": {"rotate": apart["blend_axes"]["rotate"]}, "up_ref": {"kind": "axis", "vector": [0, 1, 0]}}
        yield "transform/path", {"id": "/eye"}, [way], {"u": 0.5, "up_ref": {"kind": "axis", "vector": [0, 1, 0]}, **apart}
        for mixed in ({"blend_whole": {"translate": ["x"]}, "blend_interp": "euler"}, {"blend_adds": {"translate": [0, 0, 0], "rotate": [0, 0, 0]}}):
            yield "transform/path", {"id": "/eye"}, [way], {"u": 0.5, "up_ref": {"kind": "axis", "vector": [0, 1, 0]}, "blend": 0.5, **mixed}
        yield "transform/path", {"id": "/eye"}, [way], {"u": 0.5, "up_ref": {"kind": "axis", "vector": [0, 1, 0]}, "skip": {"translate": ["x"], "rotate": ["z"]}}
        yield "transform/ik", {"chain": chain["chain"][:3], "channels": ["rotate"]}, [{"role": "goal", "id": "/eye"}, {"role": "pole", "id": "/goal"}], {"solver": "rotate_plane", "pole_name": "knee_leads"}
        spot, spans = {"id": "/eye", "channels": ["translate"]}, {"parametric": [0.0, 8.0], "follow": False}
        yield "transform/path", spot, [way], {"kind": "point", "u": 0.5, "percent": True, "local": True, **spans}
        yield "transform/path", spot, [way, {"role": "near", "id": "/goal"}], {"kind": "nearest", **spans}
        for op, params in (("linear", {"scale": 2.0}), ("curve", {"points": [[0.0, 0.0], [1.0, 2.0]], "interp": "linear"}), ("expr", {"expr": "a * a"})):
            yield f"channel/{op}", "/eye.translate.x", [{"role": "a", "plug": "/goal.translate.z"}], {**params, "blend": 0.5, "blend_adds": 0.0}

    def stage(self):
        """A goal, what looks at it, a way and a chain along it."""
        self.setUp()
        self.node("goal", t=(0, 0, 10))
        self.node("eye")
        shape, above = self.scene.make("nurbsCurve", "wayShape", self.node("way")), None
        self.scene.say(shape, 'setAttr ".cc" -type "nurbsCurve" \n\t\t1 1 0 no 3\n\t\t2 0 8\n\t\t2\n\t\t0 0 0\n\t\t8 0 0\n\t\t')
        for at in range(5):
            above = self.node(f"bone{at}", above, kind="joint", t=(2 if at else 0, 0, 0))

    def test_it_asks_for_all_each_op_says(self):
        """Added: 2026-12-24"""
        with RigOpWatch(RigCapability.from_dict(MaRigBuilder.capability())) as watch:
            ran = unittest.TestResult()
            unittest.defaultTestLoader.loadTestsFromNames(self.BUILT).run(ran)
            self.assertEqual((ran.testsRun, ran.failures + ran.errors), (len(self.BUILT), []))
            for key, target, sources, params in self.more():
                with self.subTest(key, params=params):
                    self.stage()
                    self.building(self.record(key, target, sources, **params))
        self.assertEqual(watch.unasked(self.LEFT), [])


if __name__ == "__main__":
    unittest.main()

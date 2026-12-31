# !/usr/bin/python
# coding=utf-8
"""Tests for ``LodChain``: the one LOD convention every carrier writes.

A LOD group is a node ``<base>`` whose children ``<base>_LOD0..n`` are its
levels, most detailed first (the ``_LOD<n>`` naming engines' model
importer reads; LOD0 the most detailed in every source). Switch points are
screen-relative heights, one per level, the last the cull height.
"""

import unittest

from pythontk.file_utils.lod_chain import LodChain
from pythontk.file_utils.mesh_reduction import MeshReduction


def _node(path, triangles=None):
    parent, _, _ = path.rpartition("|")
    return {"path": path, "parent": parent or None, "triangles": triangles}


class ParseTest(unittest.TestCase):
    def test_a_level_name_splits_into_base_and_index(self):
        self.assertEqual(LodChain.parse("chair_LOD0"), ("chair", 0))
        self.assertEqual(LodChain.parse("chair_LOD12"), ("chair", 12))
        self.assertEqual(LodChain.parse("Big_Chair_LOD2"), ("Big_Chair", 2))

    def test_the_suffix_reads_in_any_case(self):
        """Epic's tools strip ``_lod0`` as well as ``_LOD0``; read both, write ``_LOD``."""
        self.assertEqual(LodChain.parse("chair_lod1"), ("chair", 1))
        self.assertEqual(LodChain.parse("chair_Lod3"), ("chair", 3))

    def test_a_name_without_a_level_number_is_no_level(self):
        for name in ("chair", "chair_LOD", "chair_LODx", "LOD0", "_LOD0", "chairLOD0", "chair_LOD0_geo"):
            self.assertIsNone(LodChain.parse(name), name)

    def test_a_path_parses_by_its_leaf(self):
        self.assertEqual(LodChain.parse("|props|chair|chair_LOD1"), ("chair", 1))
        self.assertEqual(LodChain.parse("ns:chair_LOD1"), ("ns:chair", 1))

    def test_a_container_names_its_level(self):
        """DCCs' LOD generators hold each level in
        a ``LOD_<n>`` node; USD's variants are ``LOD<n>``."""
        self.assertEqual(LodChain.parse_container("LOD_0"), 0)
        self.assertEqual(LodChain.parse_container("LOD_2"), 2)
        self.assertEqual(LodChain.parse_container("LOD3"), 3)
        self.assertEqual(LodChain.parse_container("lod_1"), 1)
        self.assertEqual(LodChain.parse_container("|LOD_Group_1|LOD_1"), 1)
        for name in ("LOD", "LOD_", "chair_LOD0", "LOD_Group_1", "xLOD_1"):
            self.assertIsNone(LodChain.parse_container(name), name)

    def test_a_level_is_named_with_the_upper_case_suffix(self):
        self.assertEqual(LodChain.level_name("chair", 0), "chair_LOD0")
        self.assertEqual(LodChain.level_name("chair", 7), "chair_LOD7")

    def test_a_level_index_past_the_limit_is_refused(self):
        with self.assertRaises(ValueError):
            LodChain.level_name("chair", LodChain.MAX_LEVELS)
        with self.assertRaises(ValueError):
            LodChain.level_name("chair", -1)


class GroupsTest(unittest.TestCase):
    def test_siblings_sharing_a_base_form_one_group(self):
        nodes = [_node(p) for p in ("|chair", "|chair|chair_LOD1", "|chair|chair_LOD0", "|chair|chair_LOD2", "|lamp")]
        groups = LodChain.groups(nodes)
        self.assertEqual(len(groups), 1)
        group = groups[0]
        self.assertEqual(group["base"], "chair")
        self.assertEqual(group["parent"], "|chair")
        self.assertEqual(group["form"], "names")
        self.assertEqual(group["levels"], ["|chair|chair_LOD0", "|chair|chair_LOD1", "|chair|chair_LOD2"])
        self.assertEqual(group["issues"], [])

    def test_groups_are_kept_apart_by_parent_and_base(self):
        """An engine's FBX import merges every ``_LOD`` mesh in one file into one group
        (measured 2026-11-10); the convention keeps each group to its parent."""
        nodes = [
            _node(p)
            for p in (
                "|a|stool_LOD0",
                "|a|stool_LOD1",
                "|b|stool_LOD0",
                "|b|stool_LOD1",
                "|a|table_LOD0",
                "|a|table_LOD1",
            )
        ]
        groups = LodChain.groups(nodes)
        self.assertEqual(
            [(g["parent"], g["base"]) for g in groups],
            [("|a", "stool"), ("|a", "table"), ("|b", "stool")],
        )
        self.assertIn("holds other nodes", " ".join(groups[0]["issues"]), "two groups under one node")
        self.assertEqual(groups[2]["issues"], [])

    def test_a_base_groups_without_regard_to_the_suffix_case(self):
        groups = LodChain.groups([_node("|g|chair_LOD0"), _node("|g|chair_lod1")])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["levels"], ["|g|chair_LOD0", "|g|chair_lod1"])

    def test_a_lone_level_is_no_group(self):
        """One ``_LOD0`` beside nothing is a plain mesh with a suffix: it ships as
        authored and is reported, never grouped."""
        self.assertEqual(LodChain.groups([_node("|prop_LOD0"), _node("|lamp")]), [])
        self.assertEqual(LodChain.lone_levels([_node("|prop_LOD0"), _node("|lamp")]), ["|prop_LOD0"])

    def test_a_missing_lod0_or_a_gap_is_an_issue(self):
        groups = LodChain.groups([_node("|g|chair_LOD1"), _node("|g|chair_LOD2")])
        self.assertEqual(groups[0]["levels"], [None, "|g|chair_LOD1", "|g|chair_LOD2"])
        self.assertIn("no LOD0", " ".join(groups[0]["issues"]))
        groups = LodChain.groups([_node("|g|chair_LOD0"), _node("|g|chair_LOD2")])
        self.assertIn("LOD1 is missing", " ".join(groups[0]["issues"]))

    def test_two_nodes_on_one_level_is_an_issue(self):
        groups = LodChain.groups([_node("|g|chair_LOD0"), _node("|g|chair_lod0"), _node("|g|chair_LOD1")])
        self.assertIn("LOD0 is named twice", " ".join(groups[0]["issues"]))

    def test_more_levels_than_the_limit_is_an_issue(self):
        nodes = [_node(f"|g|chair_LOD{i}") for i in range(LodChain.MAX_LEVELS + 1)]
        self.assertIn(f"{LodChain.MAX_LEVELS}-level limit", " ".join(LodChain.groups(nodes)[0]["issues"]))

    def test_triangles_must_fall_level_by_level(self):
        nodes = [_node("|g|chair_LOD0", 1000), _node("|g|chair_LOD1", 400), _node("|g|chair_LOD2", 400)]
        self.assertIn("LOD2 has no fewer triangles than LOD1", " ".join(LodChain.groups(nodes)[0]["issues"]))
        nodes = [_node("|g|chair_LOD0", 1000), _node("|g|chair_LOD1", 400), _node("|g|chair_LOD2", None)]
        self.assertEqual(LodChain.groups(nodes)[0]["issues"], [], "an unknown count is not judged")

    def test_each_level_is_listed_with_its_triangles(self):
        """What a panel listing the groups shows: a count per level, in the
        levels' order, ``None`` where a level is missing or was not counted."""
        nodes = [_node("|g|chair_LOD0", 1000), _node("|g|chair_LOD2", None), _node("|g|chair_LOD3", 90)]
        group = LodChain.groups(nodes)[0]
        self.assertEqual(group["levels"], ["|g|chair_LOD0", None, "|g|chair_LOD2", "|g|chair_LOD3"])
        self.assertEqual(group["triangles"], [1000, None, None, 90])

    def test_a_group_past_the_limit_lists_its_triangles_by_its_levels(self):
        nodes = [_node(f"|g|chair_LOD{i}", 1000 - i) for i in (0, 300)]
        group = LodChain.groups(nodes)[0]
        self.assertEqual(group["levels"], ["|g|chair_LOD0", "|g|chair_LOD300"])
        self.assertEqual(group["triangles"], [1000, 700])

    def test_level_containers_form_a_group_of_their_parent(self):
        """A DCC's own LOD generator: ``LOD_Group_1|LOD_0|wheel``,
        ``LOD_1|wheel``. Read, and named as the form engines do not read."""
        nodes = [_node(p) for p in ("|LOD_Group_1|LOD_0", "|LOD_Group_1|LOD_1", "|LOD_Group_1|LOD_0|wheel", "|LOD_Group_1|LOD_1|wheel")]
        groups = LodChain.groups(nodes)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["form"], "containers")
        self.assertEqual(groups[0]["base"], "LOD_Group_1")
        self.assertEqual(groups[0]["levels"], ["|LOD_Group_1|LOD_0", "|LOD_Group_1|LOD_1"])
        self.assertEqual(groups[0]["issues"], [], "a valid group in another form")
        self.assertIn("game engines do not read", " ".join(groups[0]["notes"]))

    def test_a_group_needs_a_node_of_its_own(self):
        """FBX's LodGroup sits on the node whose children are the levels, USD's
        variant set on that prim, and an engine's LOD group on that object: levels
        sharing their parent with other nodes, or at the scene root, have none."""
        shared = LodChain.groups([_node("|props|chair_LOD0"), _node("|props|chair_LOD1"), _node("|props|lamp")])
        self.assertIn("holds other nodes", " ".join(shared[0]["issues"]))
        rooted = LodChain.groups([_node("|chair_LOD0"), _node("|chair_LOD1")])
        self.assertIn("scene root", " ".join(rooted[0]["issues"]))

    def test_the_level_paths_of_a_group_are_listed_most_detailed_first(self):
        nodes = [_node(p) for p in ("|g|chair_LOD0", "|g|chair_LOD1", "|g|chair_LOD2")]
        self.assertEqual(LodChain.lower_levels(LodChain.groups(nodes)), ["|g|chair_LOD1", "|g|chair_LOD2"])

    def test_the_result_does_not_depend_on_input_order(self):
        paths = ["|b|x_LOD1", "|a|y_LOD0", "|b|x_LOD0", "|a|y_LOD1"]
        self.assertEqual(LodChain.groups([_node(p) for p in paths]), LodChain.groups([_node(p) for p in reversed(paths)]))


class PlanTest(unittest.TestCase):
    """``plan``: what an export ships of the LOD groups -- the one decision
    both hosts' Scene Exporters apply (each only lists its nodes)."""

    def _nodes(self):
        paths = ("|props", "|props|chair", "|props|chair|chair_LOD0", "|props|chair|chair_LOD1",
                 "|props|chair|chair_LOD2", "|props|lamp", "|bad", "|bad|x_LOD1", "|bad|x_LOD2", "|prop_LOD0")
        return [_node(p) for p in paths]

    def test_as_authored_drops_nothing_and_reports_every_group(self):
        plan = LodChain.plan(self._nodes(), "authored")
        self.assertEqual([g["base"] for g in plan["groups"]], ["chair"])
        self.assertEqual(plan["drop"], [])
        self.assertEqual(plan["listing"], ["chair: 3 levels"])
        self.assertTrue(any("x: no LOD0" in w for w in plan["warnings"]), plan["warnings"])
        self.assertTrue(any("prop_LOD0" in n for n in plan["notes"]), plan["notes"])

    def test_most_detailed_only_drops_every_lower_level_of_a_valid_group(self):
        plan = LodChain.plan(self._nodes(), "lod0")
        self.assertEqual(plan["drop"], ["|props|chair|chair_LOD1", "|props|chair|chair_LOD2"])

    def test_no_level_name_no_plan_work(self):
        plan = LodChain.plan([_node("|a"), _node("|a|b")], "lod0")
        self.assertEqual((plan["groups"], plan["drop"], plan["warnings"], plan["notes"]), ([], [], [], []))

    def test_generate_missing_ships_the_authored_groups_as_authored(self):
        plan = LodChain.plan(self._nodes(), "generate")
        self.assertEqual(([g["base"] for g in plan["groups"]], plan["drop"]), (["chair"], []))

    def test_an_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            LodChain.plan([], "bogus")

    def test_names_nothing_reads_as_no_level(self):
        """The cheap gate a host runs before it counts a triangle."""
        self.assertTrue(LodChain.names_levels(["|a", "|a|chair_LOD0"]))
        self.assertTrue(LodChain.names_levels(["|g|LOD_1"]))
        self.assertFalse(LodChain.names_levels(["|a", "|a|chair", "|LOD_Group_1"]))


class VariantPlanTest(unittest.TestCase):
    def test_each_valid_group_becomes_a_lod_variant_set(self):
        nodes = [_node(p) for p in ("|props|chair", "|props|chair|chair_LOD0", "|props|chair|chair_LOD1",
                                    "|bad", "|bad|x_LOD1", "|bad|x_LOD2")]
        plan = LodChain.variant_plan(LodChain.groups(nodes))
        self.assertEqual(
            plan,
            [{"group": "chair", "levels": ["chair_LOD0", "chair_LOD1"], "variants": ["LOD0", "LOD1"]}],
        )
        self.assertEqual(LodChain.USD_VARIANT_SET, "LOD")


class RefineSelectionTest(unittest.TestCase):
    """``refine_selection``: a writer that carries each selected node's whole
    subtree (a DCC's FBX and USD export) ships everything selected but the
    dropped levels once a selected node above one is replaced by its children.
    Measured 2026-11-10: a DCC's FBX export of a selected leaf writes its
    ancestors (a lodGroup's attribute included) and not its siblings."""

    CHILDREN = {
        "|props": ["|props|chair", "|props|lamp"],
        "|props|chair": ["|props|chair|chair_LOD0", "|props|chair|chair_LOD1", "|props|chair|chair_LOD2"],
        "|props|chair|chair_LOD0": ["|props|chair|chair_LOD0|chair_LOD0Shape"],
    }
    DROP = ["|props|chair|chair_LOD1", "|props|chair|chair_LOD2"]

    def test_a_selected_root_is_replaced_down_to_the_kept_levels(self):
        self.assertEqual(
            LodChain.refine_selection(["|props"], self.DROP, self.CHILDREN),
            ["|props|chair|chair_LOD0", "|props|lamp"],
        )

    def test_a_selected_dropped_level_leaves_and_a_kept_one_stays(self):
        self.assertEqual(
            LodChain.refine_selection(
                ["|props|chair|chair_LOD1", "|props|chair|chair_LOD0", "|other"], self.DROP, self.CHILDREN
            ),
            ["|props|chair|chair_LOD0", "|other"],
        )

    def test_nothing_to_drop_leaves_the_selection_as_it_is(self):
        self.assertEqual(LodChain.refine_selection(["|props", "|props"], [], self.CHILDREN), ["|props"])


class LadderTest(unittest.TestCase):
    """``ladder``: the triangle target of each generated level -- half the last
    (engines' generated mesh LODs' own step), stopping before a level would fall below the
    floor, at most ``levels`` levels in all."""

    def test_each_level_halves_the_last(self):
        self.assertEqual(LodChain.ladder(4000), [2000, 1000])

    def test_the_floor_stops_the_ladder(self):
        self.assertEqual(LodChain.ladder(200, levels=4, floor=64), [100])
        self.assertEqual(LodChain.ladder(100, floor=64), [], "a mesh too light for a level")

    def test_ratio_and_levels_are_parameters(self):
        self.assertEqual(LodChain.ladder(10000, levels=4, ratio=0.25), [2500, 625, 156])
        with self.assertRaises(ValueError):
            LodChain.ladder(1000, ratio=1.0)
        with self.assertRaises(ValueError):
            LodChain.ladder(1000, levels=LodChain.MAX_LEVELS + 1)


class GoalsToAddTest(unittest.TestCase):
    """Levels added below a group's own: the keywords a host's rebuild takes."""

    def test_each_added_level_halves_the_level_above_it(self):
        self.assertEqual(
            LodChain.goals_to_add([8000, 4000], 2),
            {"targets": [2000, 1000], "unit": "triangles", "deviation": None, "part_deviation": None, "keep": 1},
        )

    def test_the_lowest_levels_deviation_holds_the_added_ones(self):
        self.assertEqual(LodChain.goals_to_add([8000, 4000], 1, [1.0, 2.0])["deviation"], 2.0)
        self.assertEqual(LodChain.goals_to_add([8000, 4000], 1, 1.5)["deviation"], 1.5)

    def test_the_lowest_levels_part_deviation_holds_the_added_ones(self):
        self.assertEqual(LodChain.goals_to_add([8000, 4000], 1, part_deviation=[4, 16])["part_deviation"], 16.0)
        self.assertEqual(LodChain.goals_to_add([8000, 4000], 1, part_deviation=8)["part_deviation"], 8.0)

    def test_fewer_levels_than_asked_are_said(self):
        said = []
        last = LodChain.MIN_TRIANGLES * 3  # one halving fits above the floor, a second does not
        goals = LodChain.goals_to_add([8000, last], 2, name="crate", note=said.append)
        self.assertEqual(len(goals["targets"]), 1)
        self.assertEqual(len(said), 1)
        self.assertIn("crate: 1 of 2 levels", said[0])

    def test_as_many_as_asked_says_nothing(self):
        said = []
        LodChain.goals_to_add([8000, 4000], 2, note=said.append)
        self.assertEqual(said, [])

    def test_a_last_level_too_light_for_another_is_refused(self):
        with self.assertRaisesRegex(ValueError, "crate: too few triangles for another level"):
            LodChain.goals_to_add([8000, LodChain.MIN_TRIANGLES], 1, name="crate")

    def test_a_count_below_one_or_past_the_most_levels_is_refused(self):
        with self.assertRaisesRegex(ValueError, "1 or more"):
            LodChain.goals_to_add([8000, 4000], 0)
        with self.assertRaisesRegex(ValueError, f"1..{LodChain.MAX_LEVELS} levels"):
            LodChain.goals_to_add([8000] * LodChain.MAX_LEVELS, 1)


class TargetsTest(unittest.TestCase):
    """``targets``: each generated level's triangle target as it was stated,
    a percent of LOD0 or a triangle count per level; the ladder when none
    is."""

    def test_a_percent_per_level_is_a_share_of_lod0(self):
        self.assertEqual(LodChain.targets(4000, [50, 12.5]), [2000, 500])

    def test_a_triangle_count_per_level_is_taken_as_stated(self):
        self.assertEqual(LodChain.targets(40000, [5000, 1000], unit="triangles"), [5000, 1000])
        self.assertEqual(LodChain.targets(40000, [40], unit="triangles"), [40], "below the ladder's floor: stated")

    def test_a_count_lod0_does_not_exceed_is_left_out(self):
        """A lighter mesh of the same selection gets the levels it is heavier than."""
        self.assertEqual(LodChain.targets(3000, [5000, 1000], unit="triangles"), [1000])
        self.assertEqual(LodChain.targets(5000, [5000, 1000], unit="triangles"), [1000])
        self.assertEqual(LodChain.targets(800, [5000, 1000], unit="triangles"), [])

    def test_a_percent_below_the_floor_ends_the_chain(self):
        self.assertEqual(LodChain.targets(200, [50, 25, 12.5], floor=64), [100])

    def test_none_stated_is_the_ladder(self):
        self.assertEqual(LodChain.targets(4000), LodChain.ladder(4000))
        self.assertEqual(LodChain.targets(10000, levels=4, ratio=0.25), [2500, 625, 156])
        self.assertEqual(LodChain.targets(4000, []), [2000, 1000])

    def test_stated_targets_fall_and_stay_in_range(self):
        self.assertEqual(LodChain.check_targets([50, 25]), [50.0, 25.0])
        self.assertEqual(LodChain.check_targets([5000.0, 1000], unit="triangles"), [5000, 1000])
        bad = (
            ([25, 50], "percent"),
            ([50, 50], "percent"),
            ([100, 50], "percent"),
            ([50, 0], "percent"),
            ([1000, 5000], "triangles"),
            ([5000, 3], "triangles"),
            ([5000.5], "triangles"),
            ([50] * LodChain.MAX_LEVELS, "percent"),
            ([50, "half"], "percent"),
            ([50], "vertices"),
            ([0.5, 1], "deviation"),
            ([float("nan")], "percent"),
            ([float("inf")], "triangles"),
            ([float("nan")], "triangles"),
        )
        for values, unit in bad:
            with self.assertRaises(ValueError, msg=(values, unit)):
                LodChain.check_targets(values, unit)
        with self.assertRaises(ValueError):
            LodChain.targets(4000, [25, 50])

    def test_a_refusal_says_what_the_list_takes(self):
        with self.assertRaises(ValueError) as caught:
            LodChain.check_targets([25, 50])
        self.assertIn("lower than the last", str(caught.exception))


class LandedTest(unittest.TestCase):
    """``landed``: what becomes of a level a reducer just made. A mesh loses
    no more than its pieces allow, so a count below that is not reached: the
    level lands over its target, and every level under it would land where it
    did. A sentence is said exactly when the chain ends."""

    def test_a_level_on_target_is_kept_and_the_chain_goes_on(self):
        self.assertEqual(LodChain.landed("chair", 1, 5000, 4999, 20000), (True, None))
        self.assertEqual(LodChain.landed("chair", 2, 1000, 1090, 4999), (True, None), "within the tolerance")

    def test_a_level_over_its_target_is_kept_and_ends_the_chain(self):
        """The lower counts asked are out of reach too: a second level made
        there would be a twin of this one."""
        keep, sentence = LodChain.landed("wire", 3, 200, 635, 999)
        self.assertTrue(keep)
        self.assertEqual(
            sentence, "wire: ends at LOD3 with 635 triangles, not the 200 asked: the mesh reduces no further."
        )

    def test_a_level_no_lighter_than_the_one_above_is_not_kept(self):
        """It is no level: the chain ends above it (the chain's own check
        names a level that is no lighter an issue)."""
        keep, sentence = LodChain.landed("wing", 3, 200, 1214, 1214)
        self.assertFalse(keep)
        self.assertEqual(
            sentence,
            "wing: ends at LOD2. LOD3 came to 1,214 triangles, not the 200 asked, "
            "no fewer than LOD2: the mesh reduces no further.",
        )
        self.assertFalse(LodChain.landed("wing", 3, 200, 1300, 1214)[0])

    def test_a_first_level_no_lighter_than_lod0_says_no_level_was_made(self):
        keep, sentence = LodChain.landed("cards", 1, 200, 400, 400)
        self.assertFalse(keep)
        self.assertEqual(
            sentence,
            "cards: no level made. LOD1 came to 400 triangles, not the 200 asked, "
            "no fewer than LOD0: the mesh reduces no further.",
        )

    def test_an_unknown_count_is_kept_and_the_chain_goes_on(self):
        self.assertEqual(LodChain.landed("chair", 1, 5000, None, 20000), (True, None))
        self.assertEqual(LodChain.landed("chair", 1, 5000, 4999, None), (True, None))


class GoalsTest(unittest.TestCase):
    """``goals``: what each level to generate is asked to be, a triangle
    count and the max deviation it is held to; with no count, the lightest
    level that strays no further."""

    def test_a_count_per_level_is_held_to_the_shape_limit(self):
        self.assertEqual(
            LodChain.goals(4000, [50, 12.5]),
            [(2000, MeshReduction.SHAPE_LIMIT, None), (500, MeshReduction.SHAPE_LIMIT, None)],
        )
        self.assertEqual(LodChain.goals(40000, [5000], unit="triangles"), [(5000, MeshReduction.SHAPE_LIMIT, None)])
        self.assertEqual(
            LodChain.goals(4000), [(count, MeshReduction.SHAPE_LIMIT, None) for count in LodChain.ladder(4000)]
        )

    def test_a_max_deviation_is_any_real_number(self):
        """A number that is no ``float`` (numpy's ``float32``) is one limit, not a list."""
        from fractions import Fraction

        self.assertEqual(LodChain.check_deviation(Fraction(3, 2)), [1.5])

    def test_one_max_deviation_holds_every_level(self):
        self.assertEqual(LodChain.goals(4000, [50, 12.5], deviation=1), [(2000, 1.0, None), (500, 1.0, None)])
        self.assertEqual(
            LodChain.goals(4000, deviation=0.5), [(count, 0.5, None) for count in LodChain.ladder(4000)]
        )

    def test_a_max_deviation_per_level(self):
        self.assertEqual(
            LodChain.goals(40000, [50, 25, 12.5], deviation=[0.5, 1, 2]),
            [(20000, 0.5, None), (10000, 1.0, None), (5000, 2.0, None)],
        )

    def test_max_deviations_are_one_or_one_per_level(self):
        """Fewer than the levels is no list a level can be read from: the
        field is out of step with the targets, and says so."""
        with self.assertRaises(ValueError) as caught:
            LodChain.goals(40000, [50, 25, 12.5], deviation=[0.5, 1])
        self.assertIn("2 max deviations for 3 levels", str(caught.exception))

    def test_a_level_keeps_the_max_deviation_stated_for_its_target(self):
        """A light mesh gets the lower targets only: each still held to the
        limit typed beside it, not the first's."""
        self.assertEqual(
            LodChain.goals(3000, [5000, 1000], unit="triangles", deviation=[0.5, 2]), [(1000, 2.0, None)]
        )
        self.assertEqual(
            LodChain.goals(200, [50, 25, 12.5], deviation=[0.5, 1, 2], floor=64), [(100, 0.5, None)]
        )

    def test_no_max_deviation_holds_no_level(self):
        self.assertEqual(LodChain.goals(4000, [50, 12.5], deviation=None), [(2000, None, None), (500, None, None)])
        self.assertEqual(LodChain.goals(4000, [50, 12.5], deviation=[]), [(2000, None, None), (500, None, None)])

    def test_more_max_deviations_than_levels_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            LodChain.goals(40000, [50, 25], deviation=[0.5, 1, 2])
        self.assertIn("3 max deviations for 2 levels", str(caught.exception))
        with self.assertRaises(ValueError):
            LodChain.goals(40000, levels=3, deviation=[0.5, 1, 2])

    def test_with_no_target_each_max_deviation_asks_for_the_lightest_that_holds(self):
        self.assertEqual(
            LodChain.goals(4000, LodChain.LIGHTEST, deviation=[0.5, 1, 2]),
            [(None, 0.5, None), (None, 1.0, None), (None, 2.0, None)],
        )
        self.assertEqual(LodChain.goals(4000, LodChain.LIGHTEST), [(None, MeshReduction.SHAPE_LIMIT, None)])

    def test_the_lightest_needs_a_max_deviation_and_each_higher_than_the_last(self):
        for deviation in (None, [], [1, 1], [0.5, 2, 2]):
            with self.assertRaises(ValueError, msg=deviation):
                LodChain.goals(4000, LodChain.LIGHTEST, deviation=deviation)
        with self.assertRaises(ValueError):
            LodChain.goals(4000, "heaviest")

    def test_a_mesh_too_light_for_a_level_gets_none(self):
        self.assertEqual(LodChain.goals(LodChain.MIN_TRIANGLES, LodChain.LIGHTEST, deviation=[0.5, 1]), [])
        self.assertEqual(LodChain.goals(100, [50, 25]), [])

    def test_stated_max_deviations_stay_in_range_and_never_fall(self):
        self.assertEqual(LodChain.check_deviation([0.5, 1, 2]), [0.5, 1.0, 2.0])
        self.assertEqual(LodChain.check_deviation(2), [2.0])
        self.assertEqual(LodChain.check_deviation([1, 1]), [1.0, 1.0])
        self.assertIsNone(LodChain.check_deviation(None))
        self.assertIsNone(LodChain.check_deviation([]))
        for values in ([1, 0.5], [0, 1], [-1], [150], [float("nan")], ["wide"], [0.5] * LodChain.MAX_LEVELS):
            with self.assertRaises(ValueError, msg=values):
                LodChain.check_deviation(values)
        with self.assertRaises(ValueError) as caught:
            LodChain.check_deviation([2, 1])
        self.assertIn("no lower than the last", str(caught.exception))

    def test_a_request_is_checked_whole_before_any_mesh_is_touched(self):
        LodChain.check_goals([50, 25], "percent", [1, 2])
        LodChain.check_goals(None, "percent", None)
        LodChain.check_goals(LodChain.LIGHTEST, "percent", [0.5, 1])
        for values, unit, deviation in (
            ([25, 50], "percent", 2),
            ([50, 25], "percent", [0.5, 1, 2]),
            ([50, 25], "percent", [2, 1]),
            ([50], "deviation", 2),
            (LodChain.LIGHTEST, "percent", None),
        ):
            with self.assertRaises(ValueError, msg=(values, unit, deviation)):
                LodChain.check_goals(values, unit, deviation)


class PartDeviationTest(unittest.TestCase):
    """``part_deviation``: how far a small part may stray before a level is
    left without it, one value for every level or one per level, riding each
    goal beside its max deviation."""

    def test_one_part_deviation_or_one_per_level_each_above_zero(self):
        self.assertEqual(LodChain.check_part_deviation(8), [8.0])
        self.assertEqual(LodChain.check_part_deviation([4, 8, 16]), [4.0, 8.0, 16.0])
        self.assertEqual(LodChain.check_part_deviation([16, 4]), [16.0, 4.0])  # any order: a level's own
        self.assertIsNone(LodChain.check_part_deviation(None))
        self.assertIsNone(LodChain.check_part_deviation([]))
        for values in ([0], [-1], [float("nan")], ["wide"], [8] * LodChain.MAX_LEVELS):
            with self.assertRaises(ValueError, msg=values):
                LodChain.check_part_deviation(values)

    def test_one_part_deviation_holds_every_level(self):
        self.assertEqual(
            LodChain.goals(40000, [50, 25], deviation=1, part_deviation=8), [(20000, 1.0, 8.0), (10000, 1.0, 8.0)]
        )

    def test_a_part_deviation_per_level(self):
        self.assertEqual(
            LodChain.goals(40000, [50, 25], deviation=1, part_deviation=[4, 16]),
            [(20000, 1.0, 4.0), (10000, 1.0, 16.0)],
        )
        self.assertEqual(
            LodChain.goals(4000, LodChain.LIGHTEST, deviation=[0.5, 2], part_deviation=[4, 16]),
            [(None, 0.5, 4.0), (None, 2.0, 16.0)],
        )

    def test_a_level_keeps_the_part_deviation_stated_for_its_target(self):
        self.assertEqual(
            LodChain.goals(3000, [5000, 1000], unit="triangles", deviation=[0.5, 2], part_deviation=[4, 16]),
            [(1000, 2.0, 16.0)],
        )

    def test_part_deviations_are_one_or_one_per_level(self):
        for part_deviation in ([4, 8], [4, 8, 16, 32]):
            with self.assertRaises(ValueError, msg=part_deviation) as caught:
                LodChain.goals(40000, [50, 25, 12.5], part_deviation=part_deviation)
            self.assertIn(f"{len(part_deviation)} part deviations for 3 levels", str(caught.exception))
        with self.assertRaises(ValueError):
            LodChain.check_goals([50, 25, 12.5], "percent", 2, part_deviation=[4, 8])


class PartThinningTest(unittest.TestCase):
    """``part_thinning``: how much of its silhouette any part may lose before it is made again on its own. A goal
    carries it fourth where one is stated, so a caller that states none reads the three it always did."""

    def test_one_part_thinning_or_one_per_level(self):
        self.assertEqual(
            LodChain.goals(40000, [50, 25], deviation=1, part_deviation=8, part_thinning=[25, 100]),
            [(20000, 1.0, 8.0, 25.0), (10000, 1.0, 8.0, 100.0)],
        )
        self.assertEqual(
            LodChain.goals(4000, LodChain.LIGHTEST, deviation=[0.5, 2], part_thinning=25),
            [(None, 0.5, None, 25.0), (None, 2.0, None, 25.0)],
        )
        self.assertEqual(LodChain.goals(40000, [50], deviation=1), [(20000, 1.0, None)])

    def test_a_level_keeps_the_part_thinning_stated_for_its_target(self):
        self.assertEqual(
            LodChain.goals(3000, [5000, 1000], unit="triangles", deviation=2, part_thinning=[10, 25]),
            [(1000, 2.0, None, 25.0)],
        )

    def test_what_it_takes(self):
        self.assertIsNone(LodChain.check_part_thinning(None))
        for values in ([0], [101], ["wide"], [25] * LodChain.MAX_LEVELS):
            with self.assertRaises(ValueError, msg=values):
                LodChain.check_part_thinning(values)
        with self.assertRaisesRegex(ValueError, "2 part thinnings for 3 levels"):
            LodChain.check_goals([50, 25, 12.5], part_thinning=[25, 50])

    def test_the_lowest_levels_holds_the_added_ones(self):
        self.assertEqual(LodChain.goals_to_add([8000, 4000], 1, part_thinning=[25, 100])["part_thinning"], 100.0)
        self.assertNotIn("part_thinning", LodChain.goals_to_add([8000, 4000], 1))
        self.assertEqual(
            LodChain.goals_to_add([8000, 4000], 1, part_thinning=LodChain.BY_SIGHT)["part_thinning"], LodChain.BY_SIGHT
        )

    def test_by_sight_each_level_may_lose_twice_what_the_one_above_may(self):
        """A level is shown at about half the size of the one above: the same loss covers half the pixels."""
        self.assertEqual(LodChain.thinnings(4), [25.0, 50.0, 75.0, 75.0])
        goals = LodChain.goals(40000, [50, 25], deviation=1, part_thinning=LodChain.BY_SIGHT)
        self.assertEqual([goal[3] for goal in goals], [LodChain.BY_SIGHT] * 2, "its number tells, once it stands")

    def test_a_field_of_its_own(self):
        rules = LodChain.typed_rules()
        fields = {"targets": "50%, 25%", "deviation": "1", "part_deviation": "8"}
        self.assertEqual(rules.problems({**fields, "part_thinning": "25, 100"}), {})
        self.assertEqual(list(rules.problems({**fields, "part_thinning": "25, 50, 100"})), ["part_thinning"])
        self.assertEqual(LodChain.typed_goals("50%", "1", "", "25")["part_thinning"], [25.0])
        self.assertEqual(LodChain.typed_goals("50%", "1", "", "")["part_thinning"], LodChain.BY_SIGHT)
        self.assertNotIn("part_thinning", LodChain.typed_goals("50%", "1", ""))

    def test_the_finish_is_told_it(self):
        told = []
        LodChain.descend(
            "chair", 20000, LodChain.goals(20000, [5000], unit="triangles", part_thinning=25),
            make=lambda index, count: count, measure=lambda level: (level, 0.1), discard=lambda level: None,
            finish=lambda *args: told.append(args),
        )  # fmt: skip
        self.assertEqual(told, [(5000, 1, 2.0, None, 25.0)])


class TypedFormTest(unittest.TestCase):
    """``typed_rules`` and ``typed_goals``: a LOD request as its fields
    hold it (Targets, Mesh Deviation, Part Deviation), each checked alone
    and against the others, blaming the field that is out of step."""

    def problems(self, targets="", deviation="", part_deviation=""):
        return LodChain.typed_rules().problems(
            {"targets": targets, "deviation": deviation, "part_deviation": part_deviation}
        )

    def test_fields_in_step_have_no_problem(self):
        self.assertEqual(self.problems("50%, 25%", "1", "8"), {})
        self.assertEqual(self.problems("50%, 25%", "1, 2", "4, 16"), {})
        self.assertEqual(self.problems("", "0.5, 1, 2", "4, 8, 16"), {})
        self.assertEqual(self.problems("5000, 1000", "", ""), {})

    def test_a_deviation_list_out_of_step_with_the_targets_is_its_own_problem(self):
        self.assertEqual(list(self.problems("50%, 25%", "1, 2, 3", "8")), ["deviation"])
        self.assertEqual(list(self.problems("50%, 25%, 12%", "1, 2", "8")), ["deviation"])

    def test_a_part_list_out_of_step_with_the_levels_is_its_own_problem(self):
        self.assertEqual(list(self.problems("50%, 25%", "1", "4, 8, 16")), ["part_deviation"])
        # No targets: each max deviation is a level.
        self.assertEqual(list(self.problems("", "0.5, 1", "4, 8, 16")), ["part_deviation"])

    def test_nothing_asked_marks_both_fields_that_could_ask(self):
        problems = self.problems("", "", "8")
        self.assertEqual(sorted(problems), ["deviation", "targets"])
        self.assertIn("State a target or a mesh deviation", problems["targets"])

    def test_a_field_that_is_wrong_alone_shows_only_its_own_problem(self):
        self.assertEqual(list(self.problems("50%, x", "1, 2, 3", "8")), ["targets"])
        self.assertEqual(list(self.problems("25%, 50%", "1", "8")), ["targets"])
        self.assertEqual(list(self.problems("50%", "2, 1", "8")), ["deviation"])
        self.assertEqual(list(self.problems("50%", "1", "0")), ["part_deviation"])

    def test_with_no_targets_each_deviation_must_rise(self):
        self.assertEqual(list(self.problems("", "1, 1", "")), ["deviation"])

    def test_typed_goals_are_the_keywords_a_host_generates_with(self):
        self.assertEqual(
            LodChain.typed_goals("50%, 25%", "1", "4, 16"),
            {"targets": [50.0, 25.0], "unit": "percent", "deviation": [1.0], "part_deviation": [4.0, 16.0]},
        )
        self.assertEqual(
            LodChain.typed_goals("", "0.5, 2"),
            {"targets": LodChain.LIGHTEST, "unit": "triangles", "deviation": [0.5, 2.0], "part_deviation": None},
        )

    def test_typed_goals_refuse_with_the_first_problem(self):
        with self.assertRaisesRegex(ValueError, "3 max deviations for 2 levels"):
            LodChain.typed_goals("50%, 25%", "1, 2, 3")


class DescendTest(unittest.TestCase):
    """``descend``: the levels below LOD0, made by a host's reducer and held
    to the shape. No level that breaks LOD0's shape is kept: a count that
    does is raised to the lightest that holds, and the chain ends there."""

    def setUp(self):
        self.made, self.measured, self.dropped, self.said = [], [], [], []

    def reducer(self, strays, floor=0):
        """A host's three callables over a mesh that strays ``strays(count)``
        percent at a count and reduces no further than *floor*."""

        def make(index, count):
            level = {"index": index, "asked": count, "count": max(int(count), floor)}
            self.made.append(level)
            return level

        def measure(level):
            self.measured.append(level)
            return level["count"], strays(level["count"])

        def discard(level):
            self.dropped.append(level)

        return {"make": make, "measure": measure, "discard": discard, "note": self.said.append}

    def descend(self, triangles, goals, strays, floor=0):
        kept = LodChain.descend("chair", triangles, goals, **self.reducer(strays, floor))
        alive = [level for level in self.made if not any(level is gone for gone in self.dropped)]
        self.assertEqual([id(level) for level in alive], [id(level) for level in kept], "every other level made was discarded")
        return [level["count"] for level in kept]

    def test_counts_that_hold_the_shape_are_made_as_asked(self):
        goals = LodChain.goals(20000, [5000, 1000], unit="triangles")
        self.assertEqual(self.descend(20000, goals, strays=lambda count: 200.0 / count), [5000, 1000])
        self.assertEqual(self.said, [])
        self.assertEqual(len(self.made), 2, "one reduction a level: nothing is searched")

    def test_a_count_that_breaks_the_shape_is_raised_to_the_lightest_that_holds(self):
        """It strays 10,000 / count percent: the limit is met from
        10,000 / SHAPE_LIMIT triangles up."""
        holds_from = 10000.0 / MeshReduction.SHAPE_LIMIT
        goals = LodChain.goals(20000, [8000, 1000, 200], unit="triangles")
        counts = self.descend(20000, goals, strays=lambda count: 10000.0 / count)
        self.assertEqual(counts[0], 8000)
        self.assertEqual(len(counts), 2, "the chain ends at the raised level: 200 would break it too")
        self.assertGreaterEqual(counts[1], holds_from)
        self.assertLessEqual(counts[1], holds_from * (1.0 + MeshReduction.TARGET_TOLERANCE) + 1)
        self.assertEqual(
            self.said,
            [f"chair: ends at LOD2 with {counts[1]:,} triangles, not the 1,000 asked: fewer strays past 2% of its size."],
        )

    def test_a_break_that_nothing_lighter_mends_makes_no_level(self):
        goals = LodChain.goals(20000, [5000, 1000], unit="triangles")
        counts = self.descend(20000, goals, strays=lambda count: 0.0 if count >= 4999 else 50.0)
        self.assertEqual(counts, [5000])
        self.assertEqual(
            self.said,
            ["chair: ends at LOD1. LOD2 at 1,000 triangles strays 50% of its size from LOD0, "
             "and nothing lighter than LOD1 stays within 2%."],
        )

    def test_a_first_level_that_breaks_with_nothing_lighter_says_no_level_was_made(self):
        goals = LodChain.goals(20000, [5000], unit="triangles")
        self.assertEqual(self.descend(20000, goals, strays=lambda count: 50.0), [])
        self.assertEqual(
            self.said,
            ["chair: no level made. LOD1 at 5,000 triangles strays 50% of its size from LOD0, "
             "and nothing lighter than LOD0 stays within 2%."],
        )

    def test_a_level_the_mesh_cannot_reach_still_ends_the_chain(self):
        goals = LodChain.goals(20000, [5000, 1000, 200], unit="triangles")
        self.assertEqual(self.descend(20000, goals, strays=lambda count: 0.0, floor=1214), [5000, 1214])
        self.assertEqual(
            self.said, ["chair: ends at LOD2 with 1,214 triangles, not the 1,000 asked: the mesh reduces no further."]
        )

    def test_a_deviation_per_level_makes_the_lightest_level_within_it(self):
        """It strays 1,000 / count percent: 0.5 is met from 2,000 triangles,
        1 from 1,000, 2 from 500."""
        goals = LodChain.goals(20000, LodChain.LIGHTEST, deviation=[0.5, 1, 2])
        counts = self.descend(20000, goals, strays=lambda count: 1000.0 / count)
        self.assertEqual(len(counts), 3)
        for count, least in zip(counts, (2000, 1000, 500)):
            self.assertGreaterEqual(count, least)
            self.assertLessEqual(count, least * (1.0 + MeshReduction.TARGET_TOLERANCE) + 1)
        self.assertEqual(self.said, [])
        self.assertLessEqual(len(self.made), 3 * 9, "a search is a handful of reductions a level")

    def test_a_deviation_nothing_lighter_stays_within_ends_the_chain(self):
        goals = LodChain.goals(20000, LodChain.LIGHTEST, deviation=[0.5, 1])
        counts = self.descend(20000, goals, strays=lambda count: 0.4 if count >= 9000 else 3.0)
        self.assertEqual(len(counts), 1)
        self.assertEqual(self.said, ["chair: ends at LOD1: nothing lighter stays within 1% of its size."])

    def test_a_deviation_nothing_lighter_meets_is_passed_over_for_the_next(self):
        """A mesh strays in steps, as its parts go: 0.4 percent from 9,000
        triangles, 1.5 from 3,000, 5 under. Nothing lighter than LOD1 stays
        within 1, so that level would be LOD1's twin; the next, within 2, is
        made in its place and takes its number."""
        goals = LodChain.goals(20000, LodChain.LIGHTEST, deviation=[0.5, 1, 2])
        counts = self.descend(20000, goals, strays=lambda count: 0.4 if count >= 9000 else 1.5 if count >= 3000 else 5.0)
        self.assertEqual(len(counts), 2)
        self.assertGreaterEqual(counts[0], 9000)
        self.assertGreaterEqual(counts[1], 3000)
        self.assertLessEqual(counts[1], 3000 * (1.0 + MeshReduction.TARGET_TOLERANCE) + 1)
        alive = [level["index"] for level in self.made if not any(level is gone for gone in self.dropped)]
        self.assertEqual(alive, [1, 2], "the levels kept are numbered without a gap")
        self.assertEqual(self.said, ["chair: 2 of 3 levels made: nothing lighter than LOD1 stays within 1% of its size."])

    def test_a_first_deviation_passed_over_still_leaves_the_looser_ones(self):
        goals = LodChain.goals(20000, LodChain.LIGHTEST, deviation=[0.5, 1, 2])
        counts = self.descend(20000, goals, strays=lambda count: 1.5 if count >= 3000 else 5.0)
        self.assertEqual(len(counts), 1)
        self.assertLessEqual(counts[0], 3000 * (1.0 + MeshReduction.TARGET_TOLERANCE) + 1)
        self.assertEqual(self.said, ["chair: 1 of 3 levels made: nothing lighter than LOD0 stays within 0.5% of its size."])

    def test_deviations_nothing_lighter_meets_to_the_last_end_the_chain_at_the_loosest(self):
        goals = LodChain.goals(20000, LodChain.LIGHTEST, deviation=[0.5, 1, 2])
        counts = self.descend(20000, goals, strays=lambda count: 0.4 if count >= 9000 else 3.0)
        self.assertEqual(len(counts), 1)
        self.assertEqual(self.said, ["chair: ends at LOD1: nothing lighter stays within 2% of its size."])

    def test_a_first_deviation_nothing_stays_within_says_no_level_was_made(self):
        goals = LodChain.goals(20000, LodChain.LIGHTEST, deviation=[0.5])
        self.assertEqual(self.descend(20000, goals, strays=lambda count: 3.0), [])
        self.assertEqual(self.said, ["chair: no level made: nothing lighter than LOD0 stays within 0.5% of its size."])

    def test_a_level_a_search_found_is_not_measured_again(self):
        """A search's trials are measured; the level it settles on, made
        once more, is known from its trial."""
        goals = LodChain.goals(20000, LodChain.LIGHTEST, deviation=[1.0])
        counts = self.descend(20000, goals, strays=lambda count: 10000.0 / count)
        self.assertEqual(len(counts), 1)
        asked = [level["asked"] for level in self.measured]
        self.assertEqual(len(asked), len(set(asked)), "no count is measured twice")

    def test_the_last_trial_is_kept_when_it_is_the_level_found(self):
        """Within 4 percent of a mesh that strays 10,000 / count: the search
        ends on a trial that holds, and that trial is the level."""
        goals = LodChain.goals(20000, LodChain.LIGHTEST, deviation=[4.0])
        (count,) = self.descend(20000, goals, strays=lambda count: 10000.0 / count)
        self.assertLessEqual(10000.0 / count, 4.0)
        self.assertEqual(sum(1 for level in self.made if level["asked"] == count), 1, "it is not made a second time")
        self.assertEqual(len(self.measured), len(self.made))

    def test_a_later_search_starts_from_what_the_earlier_ones_showed(self):
        """Every trial of a chain says how far the mesh strays at a count:
        the next level's search is not begun from nothing."""
        goals = LodChain.goals(20000, LodChain.LIGHTEST, deviation=[1.0, 2.0, 4.0])
        counts = self.descend(20000, goals, strays=lambda count: 10000.0 / count)
        self.assertEqual(len(counts), 3)
        for count, (_, limit, _) in zip(counts, goals):
            self.assertLessEqual(10000.0 / count, limit)
            self.assertGreaterEqual(10000.0 / count, limit / (1.0 + MeshReduction.TARGET_TOLERANCE) ** 2, "and it is the lightest")
        trials = [sum(1 for level in self.measured if level["index"] == index) for index in (1, 2, 3)]
        self.assertLess(trials[1], trials[0])
        self.assertLess(trials[2], trials[0])

    def test_a_trial_that_strayed_rules_out_every_lighter_count(self):
        """A reading is the farthest of the points sampled, so it can fall
        short and never passes: here the mesh strays 1.2 percent on a
        stretch of counts and reads 0.96 under it. LOD1's search saw the 1.2
        (at 3,540 triangles): no lighter level is taken for one within 1
        percent, whatever it would read."""

        def strays(count):
            if 3200 <= count <= 3700:
                return 1.2
            return 0.4 if count >= 4000 else 0.96 if count >= 2400 else 1.5 if count >= 1700 else 5.0

        goals = LodChain.goals(16894, LodChain.LIGHTEST, deviation=[0.5, 1, 2])
        counts = self.descend(16894, goals, strays=strays)
        self.assertIn(3540, [level["asked"] for level in self.measured if level["index"] == 1], "the trial that saw it")
        self.assertEqual(len(counts), 2, counts)
        self.assertGreaterEqual(counts[0], 4000)
        self.assertTrue(1700 <= counts[1] < 2400, counts)
        self.assertEqual(self.said, ["chair: 2 of 3 levels made: nothing lighter than LOD1 stays within 1% of its size."])

    def test_a_raised_count_is_never_lighter_than_the_count_asked(self):
        """LOD1's search tried 2,000 triangles and it held (the mesh loses
        its shape again above, to 2,500); LOD2 asked at 2,300 breaks: it is
        raised, not lowered to the count that was seen to hold."""
        def strays(count):
            return 0.3 if 1900 <= count <= 2100 else 3.0 if count < 2500 else 0.4

        seen = [(2000, 2000, 0.3)]
        reducer = self.reducer(strays)
        level, made = MeshReduction.lightest(
            2300,
            6000,
            MeshReduction.SHAPE_LIMIT,
            lambda count: reducer["make"](2, count),
            reducer["measure"],
            reducer["discard"],
            seen,
        )
        self.assertIsNotNone(level)
        self.assertGreaterEqual(made, 2500)

    def test_trials_that_disagree_still_give_levels_that_hold(self):
        """A mesh need not stray less at every higher count (here it holds
        its shape around 2,000 triangles and loses it again above): whatever
        the trials showed, a level kept was measured within a limit asked."""
        def strays(count):
            return 0.5 if 1900 <= count <= 2100 else 10000.0 / count

        goals = LodChain.goals(20000, LodChain.LIGHTEST, deviation=[1.0, 2.0, 4.0])
        counts = self.descend(20000, goals, strays=strays)
        self.assertTrue(counts)
        self.assertEqual(counts, sorted(counts, reverse=True))
        for count in counts:
            self.assertLessEqual(strays(count), 4.0)
        self.assertLessEqual(strays(counts[0]), 1.0)

    def test_a_looser_max_deviation_below_lets_the_chain_go_on_past_a_raised_level(self):
        """It strays 10,000 / count percent. LOD1 at 8,000 breaks its 1
        percent and is raised to about 10,000; LOD2 at 2,000 is held to 5
        percent, which it meets: the chain goes on, and says only the raise."""
        goals = LodChain.goals(20000, [8000, 2000], unit="triangles", deviation=[1, 5])
        counts = self.descend(20000, goals, strays=lambda count: 10000.0 / count)
        self.assertEqual(len(counts), 2)
        self.assertGreaterEqual(counts[0], 10000)
        self.assertEqual(counts[1], 2000)
        self.assertEqual(
            self.said,
            [f"chair: LOD1 has {counts[0]:,} triangles, not the 8,000 asked: fewer strays past 1% of its size."],
        )

    def test_a_count_held_to_a_limit_already_broken_is_not_made(self):
        """LOD1 at 8,000 broke 1 percent; LOD2 at 4,000, held to the same 1,
        would break it too and is not tried; LOD3, held to 5, is made and
        takes its number."""
        goals = LodChain.goals(20000, [8000, 4000, 2000], unit="triangles", deviation=[1, 1, 5])
        counts = self.descend(20000, goals, strays=lambda count: 10000.0 / count)
        self.assertEqual(len(counts), 2)
        self.assertEqual(counts[1], 2000)
        self.assertNotIn(4000, [level["asked"] for level in self.made])
        alive = [level["index"] for level in self.made if not any(level is gone for gone in self.dropped)]
        self.assertEqual(alive, [1, 2], "the levels kept are numbered without a gap")

    def test_a_break_nothing_lighter_mends_is_passed_over_for_a_looser_level(self):
        """LOD1 at 5,000 strays 3 percent and nothing under LOD0 stays
        within 1; the next count is held to 5 and stands as LOD1."""
        goals = LodChain.goals(20000, [5000, 1000], unit="triangles", deviation=[1, 5])
        counts = self.descend(20000, goals, strays=lambda count: 3.0)
        self.assertEqual(counts, [1000])
        self.assertEqual(
            self.said,
            ["chair: no level at 5,000 triangles: it strays 3% of its size from LOD0, "
             "and nothing lighter than LOD0 stays within 1%."],
        )

    def test_no_max_deviation_keeps_every_count_as_made(self):
        goals = LodChain.goals(20000, [5000, 1000], unit="triangles", deviation=None)
        self.assertEqual(self.descend(20000, goals, strays=lambda count: 50.0), [5000, 1000])
        self.assertEqual(self.said, [])
        self.assertEqual(len(self.made), 2)

    def test_levels_are_made_below_the_ones_that_stand(self):
        """``first`` and ``above``: a group keeps LOD1 and LOD2 (the lighter
        at 1,000 triangles) and the chain makes LOD3 on."""
        goals = LodChain.goals(20000, [500, 250], unit="triangles")
        kept = LodChain.descend("chair", 20000, goals, first=3, above=1000, **self.reducer(lambda count: 0.1))
        self.assertEqual([(level["index"], level["count"]) for level in kept], [(3, 500), (4, 250)])

    def test_a_level_made_below_the_ones_that_stand_is_lighter_than_the_last_of_them(self):
        goals = LodChain.goals(20000, [1000], unit="triangles")
        kept = LodChain.descend("chair", 20000, goals, first=3, above=1000, **self.reducer(lambda count: 0.1))
        self.assertEqual(kept, [])
        self.assertEqual(
            self.said,
            ["chair: ends at LOD2. LOD3 came to 1,000 triangles, not the 1,000 asked, no fewer than LOD2: "
             "the mesh reduces no further."],
        )

    def test_a_level_that_cannot_be_measured_is_kept_as_made(self):
        goals = LodChain.goals(20000, [5000, 1000], unit="triangles")
        self.assertEqual(self.descend(20000, goals, strays=lambda count: None), [5000, 1000])
        self.assertEqual(self.said, [])

    def test_what_ended_the_chain_goes_to_the_log_when_no_one_takes_it(self):
        reducer = self.reducer(lambda count: 50.0)
        reducer["note"] = None
        with self.assertLogs("pythontk.file_utils.lod_chain", level="WARNING") as caught:
            LodChain.descend("chair", 20000, LodChain.goals(20000, [5000], unit="triangles"), **reducer)
        self.assertIn("no level made", caught.output[0])


class DescendFinishTest(unittest.TestCase):
    """``descend(finish=)``: a host's last word on each level kept (it
    removes the parts that broke), told the limit the level was held to."""

    def chain(self, goals, finish):
        return LodChain.descend(
            "chair",
            20000,
            goals,
            make=lambda index, count: {"index": index, "count": count},
            measure=lambda level: (level["count"], 0.5),
            discard=lambda level: self.discarded.append(level["count"]),
            note=lambda sentence: self.said.append(sentence),
            finish=finish,
        )

    def setUp(self):
        self.said, self.finished, self.discarded = [], [], []

    def test_a_level_finished_as_heavy_as_the_one_above_is_no_level(self):
        """Finishing brought LOD2 from 1,000 to 4,800 triangles (its large
        parts made again): a near twin of LOD1's 5,000, so it is not kept,
        the chain ends there, and the 200 asked of LOD3 is not tried."""
        goals = LodChain.goals(20000, [5000, 1000, 200], unit="triangles")
        kept = self.chain(goals, lambda level, index, limit, part: 4800 if index == 2 else None)
        self.assertEqual([level["count"] for level in kept], [5000])
        self.assertEqual(self.discarded, [1000])
        self.assertEqual(
            self.said,
            ["chair: ends at LOD1. LOD2 came to 4,800 triangles with its parts made again, no lighter than LOD1."],
        )

    def test_a_first_level_finished_as_heavy_as_lod0_is_no_level(self):
        goals = LodChain.goals(20000, [5000], unit="triangles")
        kept = self.chain(goals, lambda level, index, limit, part: 19000)
        self.assertEqual((kept, self.discarded), ([], [5000]))
        self.assertEqual(
            self.said,
            ["chair: no level made. LOD1 came to 19,000 triangles with its parts made again, no lighter than LOD0."],
        )

    def test_a_level_finished_heavier_and_still_lighter_than_the_one_above_stands(self):
        """4,500 is lighter than 5,000 by more than the tolerance: a level,
        and the next is judged against it."""
        goals = LodChain.goals(20000, [5000, 1000, 200], unit="triangles")
        kept = self.chain(goals, lambda level, index, limit, part: 4500 if index == 2 else None)
        self.assertEqual([level["count"] for level in kept], [5000, 1000, 200])
        self.assertEqual((self.discarded, self.said), ([], []))

    def test_each_level_kept_is_finished_once_with_its_number_and_limits(self):
        goals = LodChain.goals(20000, [5000, 1000], unit="triangles", deviation=[1, 3], part_deviation=[4, 16])
        kept = self.chain(
            goals, lambda level, index, limit, part: self.finished.append((level["count"], index, limit, part))
        )
        self.assertEqual([level["count"] for level in kept], [5000, 1000])
        self.assertEqual(self.finished, [(5000, 1, 1.0, 4.0), (1000, 2, 3.0, 16.0)])

    def test_a_level_made_lighter_is_the_level_above_at_its_new_count(self):
        """Finishing took LOD1 from 5,000 to 900 triangles: the 1,000 asked
        of LOD2 is no lighter than it, so it is no level."""
        goals = LodChain.goals(20000, [5000, 1000], unit="triangles")
        kept = self.chain(goals, lambda level, index, limit, part: 900 if index == 1 else None)
        self.assertEqual([level["count"] for level in kept], [5000])
        self.assertEqual(len(self.said), 1)
        self.assertIn("ends at LOD1", self.said[0])


class DescendByPartsTest(unittest.TestCase):
    """``descend`` with a host's *by_parts*: the levels whose parts are judged by sight are made part by part."""

    def descend(self, goals, made, triangles=10000, **options):
        """A chain whose level *n* comes to ``made[n]``; the levels kept, and what each call was told."""
        self.said, self.asked, self.gone, self.whole = [], [], [], []

        def by_parts(index, count, limit, part, thinning):
            self.asked.append((index, count, limit, part, thinning))
            found = made[len(self.asked) - 1]
            return None if found is None else (("apart", found), found)

        def make(index, count):
            self.whole.append(count)
            return "whole", count

        return LodChain.descend(
            "pipes", triangles, goals, make=make, measure=lambda level: (level[1], 0.1),
            discard=self.gone.append, note=self.said.append, by_parts=by_parts, **options,
        )  # fmt: skip

    def goals(self, *targets, thinning=LodChain.BY_SIGHT, deviation=2):
        return LodChain.goals(10000, list(targets), deviation=deviation, part_thinning=thinning)

    def test_each_level_is_asked_with_its_own_limits_and_said_only_where_it_is_over(self):
        kept = self.descend(self.goals(50, 25), [5000, 2500])
        self.assertEqual(kept, [("apart", 5000), ("apart", 2500)])
        self.assertEqual([told[:2] for told in self.asked], [(1, 5000), (2, 2500)])
        self.assertEqual([told[4] for told in self.asked], LodChain.thinnings(2))
        self.assertEqual((self.said, self.whole), ([], []))

    def test_a_level_heavier_than_asked_stands_and_says_why(self):
        kept = self.descend(self.goals(50, 25), [6000, 4000])
        self.assertEqual(len(kept), 2)
        self.assertEqual(
            self.said,
            [
                "pipes: LOD1 has 6,000 triangles, not the 5,000 asked: its parts hold their forms with no fewer.",
                "pipes: ends at LOD2 with 4,000 triangles, not the 2,500 asked: its parts hold their forms with no fewer.",
            ],
        )

    def test_a_near_twin_of_the_level_above_is_no_level(self):
        kept = self.descend(self.goals(50, 25), [5000, 4900])
        self.assertEqual((kept, self.gone), ([("apart", 5000)], [("apart", 4900)]))
        self.assertIn("ends at LOD1. LOD2 came to 4,900 triangles, hardly lighter than LOD1", self.said[0])

    def test_a_looser_level_below_is_still_tried(self):
        """And where no level below may lose more, the chain ends at once."""
        kept = self.descend(self.goals(50, 25, 10, thinning=[10, 10, 60]), [5000, 4900, 2000])
        self.assertEqual(kept, [("apart", 5000), ("apart", 2000)])
        self.assertEqual(self.asked[2][0], 2, "no gap in the numbers")
        self.descend(self.goals(50, 25, 10, thinning=[10, 10, 10]), [5000, 4900, 2000])
        self.assertEqual(len(self.asked), 2)

    def test_a_level_that_is_none_is_said_whatever_comes_below(self):
        self.descend(self.goals(50, 25, 10, thinning=[10, 10, 60]), [5000, 4900, 2000])
        self.assertEqual(self.said, [
            "pipes: no level at 2,500 triangles: it came to 4,900 triangles, hardly lighter than LOD1: "
            "its parts hold their forms with no fewer.",
            "pipes: ends at LOD2 with 2,000 triangles, not the 1,000 asked: its parts hold their forms with no fewer.",
        ])
        self.descend(LodChain.goals(10000, LodChain.LIGHTEST, deviation=[1, 4], part_thinning=[25, 50]), [9800, 3000])
        self.assertIn("pipes: no level within 1%: it came to 9,800 triangles", self.said[0])

    def test_what_a_part_may_lose_is_told_by_the_number_a_level_is_kept_under(self):
        """LOD1 came to nothing lighter. What is made next is LOD1, seen from where that is: it is held as one."""
        kept = self.descend(self.goals(50, 25, deviation=[1, 2]), [9500, 2500])
        self.assertEqual(kept, [("apart", 2500)])
        self.assertEqual([told[4] for told in self.asked], [25.0, 25.0])
        self.assertEqual(self.descend(self.goals(50, 25, 10), [9500]), [], "asked the same again, it is not made again")
        self.assertEqual(len(self.said), 1)
        self.descend(self.goals(50, 25), [5000, 2500], first=2)
        self.assertEqual([told[4] for told in self.asked], [50.0, 75.0])

    def test_a_mesh_with_no_parts_is_reduced_whole(self):
        kept = self.descend(self.goals(50), [None])
        self.assertEqual((kept, self.whole), ([("whole", 5000)], [5000]))

    def test_a_level_whose_parts_may_go_is_reduced_whole(self):
        kept = self.descend(self.goals(50, 25, thinning=[25, 100]), [5000])
        self.assertEqual(kept, [("apart", 5000), ("whole", 2500)])

    def test_the_level_below_is_judged_by_what_the_finish_left(self):
        kept = self.descend(self.goals(50, 25), [5000, 2500], finish=lambda level, *_told: 2600)
        self.assertEqual(kept, [("apart", 5000)])


class PartSentencesTest(unittest.TestCase):
    """``left_out`` and ``made_again``: what a host did to a level's parts
    (``MeshReduction.broken_parts``, ``MeshReduction.failing_parts``), said
    in one sentence."""

    def test_the_levels_left_without_parts_are_said_in_one_sentence(self):
        self.assertIsNone(LodChain.left_out("truck", {}))
        self.assertIsNone(LodChain.left_out("truck", {2: (0, 0)}))
        self.assertEqual(
            LodChain.left_out("truck", {3: (40, 1424), 2: (1, 12), 1: (0, 0)}),
            "truck: parts that no longer held their shape are left out: 1 of LOD2 (12 triangles), "
            "40 of LOD3 (1,424 triangles).",
        )

    def test_the_levels_whose_parts_were_made_again_are_said_in_one_sentence(self):
        self.assertIsNone(LodChain.made_again("truck", {}))
        self.assertIsNone(LodChain.made_again("truck", {2: (0, 0)}))
        self.assertEqual(
            LodChain.made_again("truck", {3: (1, -1), 2: (3, 1212), 1: (0, 0)}),
            "truck: parts that lost their shape are made again on their own: 3 of LOD2 (1,212 more triangles), "
            "1 of LOD3 (1 fewer triangle).",
        )


class FitHeightsTest(unittest.TestCase):
    """``fit_heights``: what a group switches by once its levels are made or
    remade."""

    def test_heights_that_state_every_level_are_kept(self):
        self.assertEqual(LodChain.fit_heights([0.6, 0.2, 0.01], 3), [0.6, 0.2, 0.01])

    def test_fewer_levels_keep_the_switches_of_the_ones_left_and_the_cull(self):
        self.assertEqual(LodChain.fit_heights([0.6, 0.2, 0.01], 2), [0.6, 0.01])

    def test_a_level_added_switches_halfway_to_the_cull(self):
        self.assertEqual(LodChain.fit_heights([0.6, 0.0], 3), [0.6, 0.3, 0.0])
        self.assertEqual(LodChain.fit_heights([0.6, 0.2, 0.0], 5), [0.6, 0.2, 0.1, 0.05, 0.0])
        self.assertEqual(LodChain.fit_heights([0.5, 0.1], 3), [0.5, 0.3, 0.1])

    def test_no_heights_or_a_cull_alone_take_the_default_ladder(self):
        self.assertEqual(LodChain.fit_heights(None, 3), [0.5, 0.25, 0.0])
        self.assertEqual(LodChain.fit_heights([0.01], 3), [0.5, 0.25, 0.01])

    def test_a_level_removed_takes_the_switch_it_came_in_at(self):
        self.assertEqual(LodChain.drop_levels([0.5, 0.25, 0.125, 0.0], [2]), [0.5, 0.125, 0.0])
        self.assertEqual(LodChain.drop_levels([0.5, 0.25, 0.125, 0.01], [3]), [0.5, 0.25, 0.01])
        self.assertEqual(LodChain.drop_levels([0.5, 0.25, 0.125, 0.0], [1, 3]), [0.25, 0.0])

    def test_lod0_stays_and_so_does_a_level_under_it(self):
        for levels in ([0], [4], [1, 2, 3], [-1]):
            with self.assertRaises(ValueError, msg=levels):
                LodChain.drop_levels([0.5, 0.25, 0.125, 0.0], levels)

    def test_a_shortened_switch_list_names_the_levels_whose_value_is_gone(self):
        self.assertEqual(LodChain.dropped_switches([50, 25, 12.5], [50, 12.5]), [2])
        self.assertEqual(LodChain.dropped_switches([50, 25, 12.5], [25]), [1, 3])
        self.assertEqual(LodChain.dropped_switches([50, 25, 12.5], [50, 25, 12.5]), [])
        self.assertEqual(LodChain.dropped_switches([50.0612, 24.2], [50.0612]), [2])

    def test_a_list_that_is_not_the_old_one_with_values_taken_out_names_no_level(self):
        for after in ([50, 20], [12.5, 50], [50, 25, 12.5, 6], [60]):
            with self.assertRaises(ValueError, msg=after):
                LodChain.dropped_switches([50, 25, 12.5], after)

    def test_none_stated_is_the_default_ladder(self):
        self.assertEqual(LodChain.fit_heights(None, 3), [0.5, 0.25, 0.0])
        self.assertEqual(LodChain.fit_heights([], 2), [0.5, 0.0])


class HeightsTest(unittest.TestCase):
    def test_the_default_ladder_halves_and_ends_at_the_cull(self):
        self.assertEqual(LodChain.default_heights(3), [0.5, 0.25, 0.0])
        self.assertEqual(LodChain.default_heights(3, cull=0.01), [0.5, 0.25, 0.01])
        self.assertEqual(LodChain.default_heights(1), [0.0])

    def test_heights_must_fall_and_stay_in_range(self):
        LodChain.check_heights([0.5, 0.25, 0.0])
        for bad in ([0.25, 0.5, 0.0], [1.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, -0.1], []):
            with self.assertRaises(ValueError, msg=bad):
                LodChain.check_heights(bad)

    def test_fbx_states_the_transitions_in_percent(self):
        """FbxLODGroup: one threshold fewer than its children, in percent when
        ``ThresholdsUsedAsPercentage`` (a DCC writer's default, measured)."""
        self.assertEqual(LodChain.to_fbx_thresholds([0.5, 0.2, 0.0]), [50.0, 20.0])
        self.assertEqual(LodChain.from_fbx_thresholds([50.0, 20.0]), [0.5, 0.2, 0.0])
        self.assertEqual(LodChain.from_fbx_thresholds([50.0, 20.0], cull=0.01), [0.5, 0.2, 0.01])

    def test_kept_levels_keep_their_own_switch_and_the_groups_cull(self):
        """A write that ships some levels of a group: each kept level but the
        last switches where it did, and the last kept draws down to the
        group's cull -- a dropped middle level's range goes to the next kept
        one."""
        heights = [0.6, 0.3, 0.1, 0.01]
        self.assertEqual(LodChain.kept_heights(heights, [0, 1, 2, 3]), heights)
        self.assertEqual(LodChain.kept_heights(heights, [0, 1]), [0.6, 0.01])
        self.assertEqual(LodChain.kept_heights(heights, [0, 2]), [0.6, 0.01])
        self.assertEqual(LodChain.kept_heights(heights, [0, 1, 3]), [0.6, 0.3, 0.01])


class BoundsTest(unittest.TestCase):
    """What a name states is bounded before anything is sized by it: the
    reading runs on every export and every FBX-to-GLB conversion."""

    def test_a_level_number_past_the_limit_is_one_issue_read_at_once(self):
        import time

        nodes = [_node(p) for p in ("|x", "|x|x_LOD0", "|x|x_LOD20000000")]
        start = time.process_time()  # the work's own: a busy machine is no fault of it
        (group,) = LodChain.groups(nodes)
        self.assertLess(time.process_time() - start, 1.0)
        self.assertEqual(len(group["issues"]), 1, group["issues"])
        self.assertIn("20000000", group["issues"][0])

    def test_numbered_names_that_are_no_levels_say_so_once(self):
        """``Wall_LOD200`` / ``Wall_LOD300`` (a building model's level of
        development) is one issue, not one per missing level."""
        nodes = [_node(p) for p in ("|w", "|w|Wall_LOD200", "|w|Wall_LOD300")]
        (group,) = LodChain.groups(nodes)
        self.assertEqual(len(group["issues"]), 1, group["issues"])

    def test_containers_at_the_scene_root_name_what_they_are(self):
        nodes = [_node(p) for p in ("|LOD_0", "|LOD_1")]
        (group,) = LodChain.groups(nodes)
        self.assertFalse(any(issue.startswith(":") for issue in group["issues"]), group["issues"])


class RecordGroupsTest(unittest.TestCase):
    """``record_groups``: the ``lods`` record's entries both hosts publish."""

    def test_each_shipped_group_with_its_kept_levels_and_switches(self):
        nodes = [_node(p, t) for p, t in (("|seat", None), ("|seat|seat_LOD0", 90), ("|seat|seat_LOD1", 40), ("|seat|seat_LOD2", 9),
                                          ("|lamp", None), ("|lamp|lamp_LOD0", 9), ("|lamp|lamp_LOD1", 3))]
        entries = LodChain.record_groups(
            [{**group, "node": group["parent"], "nodes": group["levels"]} for group in LodChain.groups(nodes)],
            ships=lambda name: name != "seat_LOD1" and not name.startswith("lamp_LOD1"),
            heights_of=lambda path, count: [0.6, 0.3, 0.01][:count - 1] + [0.01] if count == 3 else [0.5, 0.0],
            paths_of=lambda **nodes: {f"{field}_path": at for field, at in nodes.items()},
        )
        placed = {"name_path": "|seat", "levels_path": ["|seat|seat_LOD0", "|seat|seat_LOD2"]}
        seat = {"name": "seat", "levels": ["seat_LOD0", "seat_LOD2"], "heights": [0.6, 0.01], **placed}
        self.assertEqual(entries, [seat])

    def test_groups_sharing_a_name_are_said(self):
        """A reader binds an entry by its group's name, so two groups of one
        name bind neither: the export says so, naming them (a production scene
        held two ``SWITCH_GEO`` meshes under different parents, 2026-11-11)."""
        nodes = [_node(p, t) for p, t in (("|a", None), ("|a|knob", None), ("|a|knob|knob_LOD0", 90), ("|a|knob|knob_LOD1", 40),
                                          ("|b", None), ("|b|knob", None), ("|b|knob|knob_LOD0", 90), ("|b|knob|knob_LOD1", 40))]
        said = []
        entries = LodChain.record_groups(
            LodChain.groups(nodes), ships=lambda name: True, heights_of=lambda path, count: [0.5, 0.0], note=said.append
        )
        self.assertEqual([e["name"] for e in entries], ["knob", "knob"])
        self.assertEqual(len(said), 1)
        self.assertIn("knob", said[0])
        with self.assertLogs("pythontk.file_utils.lod_chain", "WARNING"):  # no note: logged
            LodChain.record_groups(LodChain.groups(nodes), ships=lambda name: True, heights_of=lambda path, count: [0.5, 0.0])

    def test_heights_that_miss_a_level_or_do_not_fall_within_the_screen_are_refused(self):
        """``heights_of`` states one height per level, falling within 0..1; a
        producer's that does not is refused by the group's name, never shipped
        (2026-12-04 review: [0.5, 0.0] for three levels shipped as
        [0.5, 0.0, 0.0])."""
        nodes = [_node(p, t) for p, t in (("|seat", None), ("|seat|seat_LOD0", 90), ("|seat|seat_LOD1", 40), ("|seat|seat_LOD2", 9))]
        for bad in ([0.5, 0.0], [0.1, 0.5, 0.0], [1.5, 0.5, 0.0], [0.5, 0.25, 0.25]):
            with self.assertRaisesRegex(ValueError, "seat", msg=bad):
                LodChain.record_groups(LodChain.groups(nodes), ships=lambda name: True, heights_of=lambda path, count: bad)


class CostTest(unittest.TestCase):
    """The reading runs on every export: thousands of groups stay linear
    (2026-11-10 review: 3000 groups took 8 s to refine, 6000 under one
    parent 12 s to plan)."""

    def test_thousands_of_groups_read_and_refine_at_once(self):
        import time

        nodes, selected, drop = [_node("|props")], [], []
        for i in range(3000):
            group = f"|props|g{i}"
            nodes.append(_node(group))
            selected.append(group)
            for k in range(3):
                nodes.append(_node(f"{group}|g{i}_LOD{k}", 100 - k))
                if k:
                    drop.append(f"{group}|g{i}_LOD{k}")
        children = {g: [f"{g}|{g.rsplit('|', 1)[-1]}_LOD{k}" for k in range(3)] for g in selected}
        flat = [_node("|p")] + [_node(f"|p|g{i}_LOD{k}", 9 - k) for i in range(6000) for k in range(2)]
        start = time.process_time()  # the work's own: a busy machine is no fault of it
        kept = LodChain.refine_selection(selected, drop, children)
        LodChain.plan(nodes, "lod0")
        LodChain.plan(flat)
        self.assertLess(time.process_time() - start, 2.0)
        self.assertEqual(len(kept), 3000)


class LevelBoundsTest(unittest.TestCase):
    """A level whose world bounds stray from LOD0's pops at its switch (it
    moved, or lost or gained a part): said as a note, never a block -- the
    group still ships as authored."""

    @staticmethod
    def _group(*bounds):
        nodes = [_node("|seat")]
        for index, box in enumerate(bounds):
            node = _node(f"|seat|seat_LOD{index}", 100 - index)
            node["bounds"] = box
            nodes.append(node)
        (group,) = LodChain.groups(nodes)
        return group

    def test_levels_that_agree_say_nothing(self):
        group = self._group(((0, 0, 0), (1, 1, 1)), ((0.01, 0, 0), (0.99, 1, 1)))
        self.assertEqual((group["issues"], group["notes"]), ([], []))

    def test_a_level_that_moved_is_a_note_naming_it(self):
        group = self._group(((0, 0, 0), (1, 1, 1)), ((0, 0, 0), (1, 1, 1)), ((2, 0, 0), (3, 1, 1)))
        self.assertEqual(group["issues"], [])
        (note,) = group["notes"]
        self.assertIn("LOD2", note)
        self.assertNotIn("LOD1", note)

    def test_a_level_that_lost_a_part_is_a_note(self):
        group = self._group(((0, 0, 0), (4, 1, 1)), ((0, 0, 0), (1, 1, 1)))
        self.assertEqual(len(group["notes"]), 1, group["notes"])

    def test_unknown_bounds_are_not_measured(self):
        group = self._group(((0, 0, 0), (1, 1, 1)), None)
        self.assertEqual(group["notes"], [])


if __name__ == "__main__":
    unittest.main()

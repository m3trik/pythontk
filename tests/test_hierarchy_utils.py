#!/usr/bin/python
# coding=utf-8
"""
Unit tests for pythontk hierarchy_utils.

Run with:
    python -m pytest test_hierarchy_utils.py -v
    python test_hierarchy_utils.py
"""

import unittest

from pythontk.core_utils.hierarchy_utils.hierarchy_analyzer import (
    HierarchyAnalyzer,
    HierarchyDifference,
    DifferenceType,
)

from conftest import BaseTestCase


class DifferenceTypeTest(BaseTestCase):
    """Tests for DifferenceType enum."""

    def test_enum_values(self):
        """Test that all expected values exist."""
        self.assertEqual(DifferenceType.MISSING.value, "missing")
        self.assertEqual(DifferenceType.EXTRA.value, "extra")
        self.assertEqual(DifferenceType.MODIFIED.value, "modified")
        self.assertEqual(DifferenceType.MOVED.value, "moved")


class HierarchyDifferenceTest(BaseTestCase):
    """Tests for HierarchyDifference dataclass."""

    def test_init(self):
        """Test creating a HierarchyDifference."""
        diff = HierarchyDifference(
            type=DifferenceType.MISSING,
            path="parent|child",
            details={"reason": "Not found"},
        )

        self.assertEqual(diff.type, DifferenceType.MISSING)
        self.assertEqual(diff.path, "parent|child")
        self.assertEqual(diff.details, {"reason": "Not found"})

    def test_str(self):
        """Test string representation."""
        diff = HierarchyDifference(
            type=DifferenceType.EXTRA,
            path="root|item",
            details={"reason": "Unexpected"},
        )

        str_repr = str(diff)
        self.assertIn("extra", str_repr)
        self.assertIn("root|item", str_repr)


class HierarchyAnalyzerTest(BaseTestCase):
    """Tests for HierarchyAnalyzer class."""

    def test_compare_path_sets(self):
        """Test comparing path sets."""
        current = {"a|b", "a|c", "a|d"}
        reference = {"a|b", "a|c", "a|e"}

        result = HierarchyAnalyzer.compare_path_sets(current, reference)

        self.assertEqual(result["missing"], {"a|e"})
        self.assertEqual(result["extra"], {"a|d"})
        self.assertEqual(result["common"], {"a|b", "a|c"})

    def test_compare_path_sets_identical(self):
        """Test comparing identical path sets."""
        paths = {"a|b", "a|c"}
        result = HierarchyAnalyzer.compare_path_sets(paths, paths)

        self.assertEqual(result["missing"], set())
        self.assertEqual(result["extra"], set())
        self.assertEqual(result["common"], paths)

    def test_analyze_hierarchy_differences_missing(self):
        """Test finding missing items."""
        current_items = [{"path": "a|b"}, {"path": "a|c"}]
        reference_items = [{"path": "a|b"}, {"path": "a|c"}, {"path": "a|d"}]

        diffs = HierarchyAnalyzer.analyze_hierarchy_differences(
            current_items,
            reference_items,
            path_extractor=lambda x: x["path"],
        )

        missing_diffs = [d for d in diffs if d.type == DifferenceType.MISSING]
        self.assertEqual(len(missing_diffs), 1)
        self.assertEqual(missing_diffs[0].path, "a|d")

    def test_analyze_hierarchy_differences_extra(self):
        """Test finding extra items."""
        current_items = [{"path": "a|b"}, {"path": "a|c"}, {"path": "a|d"}]
        reference_items = [{"path": "a|b"}, {"path": "a|c"}]

        diffs = HierarchyAnalyzer.analyze_hierarchy_differences(
            current_items,
            reference_items,
            path_extractor=lambda x: x["path"],
        )

        extra_diffs = [d for d in diffs if d.type == DifferenceType.EXTRA]
        self.assertEqual(len(extra_diffs), 1)
        self.assertEqual(extra_diffs[0].path, "a|d")

    def test_analyze_hierarchy_differences_with_attributes(self):
        """Test finding modified items via attribute comparison."""
        current_items = [{"path": "a|b", "value": 10}]
        reference_items = [{"path": "a|b", "value": 20}]

        diffs = HierarchyAnalyzer.analyze_hierarchy_differences(
            current_items,
            reference_items,
            path_extractor=lambda x: x["path"],
            attribute_extractors={"value": lambda x: x["value"]},
        )

        modified_diffs = [d for d in diffs if d.type == DifferenceType.MODIFIED]
        self.assertEqual(len(modified_diffs), 1)
        self.assertIn("value", modified_diffs[0].details["attribute_changes"])

    def test_detect_moved_items(self):
        """Test detecting moved items."""
        missing = HierarchyDifference(
            type=DifferenceType.MISSING,
            path="parent1|item",
            details={},
        )
        extra = HierarchyDifference(
            type=DifferenceType.EXTRA,
            path="parent2|item",
            details={},
        )

        moves = HierarchyAnalyzer.detect_moved_items(
            [missing, extra], similarity_threshold=0.8
        )

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0].type, DifferenceType.MOVED)

    def test_detect_moved_items_prefers_best_pair(self):
        """A contested extra item goes to the MOST similar missing item.

        Regression pin: the original implementation was first-missing-wins —
        whichever missing item happened to be seen first claimed the extra,
        so results depended on input (set-hash) order.
        """
        # leaf "itemXX" vs "item12" -> ratio 0.667; "item1" vs "item12" -> 0.909
        weak = HierarchyDifference(DifferenceType.MISSING, "grp|itemXX", {})
        strong = HierarchyDifference(DifferenceType.MISSING, "grp|item1", {})
        extra = HierarchyDifference(DifferenceType.EXTRA, "other|item12", {})

        # weak listed first: first-missing-wins would hand it the extra.
        moves = HierarchyAnalyzer.detect_moved_items(
            [weak, strong, extra], similarity_threshold=0.6
        )

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0].details["from_path"], "grp|item1")
        self.assertEqual(moves[0].details["to_path"], "other|item12")
        self.assertGreater(moves[0].details["similarity"], 0.9)

    def test_detect_moved_items_ordered_by_similarity(self):
        """Moves are returned best-match-first regardless of input order."""
        weak_m = HierarchyDifference(DifferenceType.MISSING, "a|node_XYZ", {})
        weak_e = HierarchyDifference(DifferenceType.EXTRA, "b|node_QRS", {})
        strong_m = HierarchyDifference(DifferenceType.MISSING, "a|mesh1", {})
        strong_e = HierarchyDifference(DifferenceType.EXTRA, "b|mesh12", {})

        # Weaker pair listed first.
        moves = HierarchyAnalyzer.detect_moved_items(
            [weak_m, weak_e, strong_m, strong_e], similarity_threshold=0.5
        )

        self.assertEqual(len(moves), 2)
        similarities = [m.details["similarity"] for m in moves]
        self.assertEqual(similarities, sorted(similarities, reverse=True))
        self.assertEqual(moves[0].details["from_path"], "a|mesh1")

    def test_categorize_differences_by_type(self):
        """Test categorizing differences by type."""
        diffs = [
            HierarchyDifference(DifferenceType.MISSING, "a|b", {}),
            HierarchyDifference(DifferenceType.MISSING, "a|c", {}),
            HierarchyDifference(DifferenceType.EXTRA, "a|d", {}),
        ]

        categorized = HierarchyAnalyzer.categorize_differences(diffs)

        self.assertEqual(len(categorized["by_type"]["missing"]), 2)
        self.assertEqual(len(categorized["by_type"]["extra"]), 1)

    def test_categorize_differences_by_level(self):
        """Test categorizing differences by level."""
        diffs = [
            HierarchyDifference(DifferenceType.MISSING, "a", {}),
            HierarchyDifference(DifferenceType.MISSING, "a|b", {}),
            HierarchyDifference(DifferenceType.MISSING, "a|b|c", {}),
        ]

        categorized = HierarchyAnalyzer.categorize_differences(diffs)

        self.assertEqual(len(categorized["by_level"][1]), 1)
        self.assertEqual(len(categorized["by_level"][2]), 1)
        self.assertEqual(len(categorized["by_level"][3]), 1)

    def test_generate_diff_report_no_differences(self):
        """Test report generation with no differences."""
        report = HierarchyAnalyzer.generate_diff_report([])
        self.assertIn("No differences found", report)

    def test_generate_diff_report_with_differences(self):
        """Test report generation with differences."""
        diffs = [
            HierarchyDifference(DifferenceType.MISSING, "a|b", {"reason": "test"}),
        ]

        report = HierarchyAnalyzer.generate_diff_report(diffs)

        self.assertIn("HIERARCHY DIFFERENCE ANALYSIS REPORT", report)
        self.assertIn("1", report)  # Total count
        self.assertIn("MISSING", report)

    def test_generate_diff_report_without_a_limit_lists_every_item(self):
        """``max_items_per_category=None`` is the full report a file carries:
        every item and its details, no "... and N more"."""
        diffs = [
            HierarchyDifference(DifferenceType.MISSING, f"GRP|m{i}") for i in range(12)
        ] + [
            HierarchyDifference(
                DifferenceType.MOVED, "A|n", {"from_path": "B|n", "to_path": "A|n"}
            )
        ]

        report = HierarchyAnalyzer.generate_diff_report(
            diffs, max_items_per_category=None
        )

        for i in range(12):
            self.assertIn(f"GRP|m{i}\n", report)
        self.assertIn("    from_path: B|n", report)
        self.assertNotIn("more items", report)
        capped = HierarchyAnalyzer.generate_diff_report(diffs)
        self.assertIn("... and 2 more items", capped)

    def test_export_differences_to_dict(self):
        """Test exporting differences to dictionary."""
        diffs = [
            HierarchyDifference(DifferenceType.MISSING, "a|b", {"reason": "test"}),
            HierarchyDifference(DifferenceType.EXTRA, "a|c", {}),
        ]

        result = HierarchyAnalyzer.export_differences_to_dict(diffs)

        self.assertEqual(result["total_count"], 2)
        self.assertEqual(len(result["differences"]), 2)
        self.assertEqual(result["summary"]["missing"], 1)
        self.assertEqual(result["summary"]["extra"], 1)

    def test_filter_differences_by_type(self):
        """Test filtering differences by type."""
        diffs = [
            HierarchyDifference(DifferenceType.MISSING, "a|b", {}),
            HierarchyDifference(DifferenceType.EXTRA, "a|c", {}),
        ]

        filtered = HierarchyAnalyzer.filter_differences(
            diffs, types=[DifferenceType.MISSING]
        )

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].type, DifferenceType.MISSING)

    def test_filter_differences_by_pattern(self):
        """Test filtering differences by path pattern."""
        diffs = [
            HierarchyDifference(DifferenceType.MISSING, "group1|mesh", {}),
            HierarchyDifference(DifferenceType.MISSING, "group2|cube", {}),
        ]

        filtered = HierarchyAnalyzer.filter_differences(
            diffs, path_patterns=["group1*"]
        )

        self.assertEqual(len(filtered), 1)
        self.assertIn("group1", filtered[0].path)

    def test_filter_differences_exclude_pattern(self):
        """Test filtering differences with exclusion pattern."""
        diffs = [
            HierarchyDifference(DifferenceType.MISSING, "group1|mesh", {}),
            HierarchyDifference(DifferenceType.MISSING, "group2|cube", {}),
        ]

        filtered = HierarchyAnalyzer.filter_differences(
            diffs, exclude_patterns=["group1*"]
        )

        self.assertEqual(len(filtered), 1)
        self.assertIn("group2", filtered[0].path)


class HierarchyPairingPassesTest(BaseTestCase):
    """The missing/extra pairing passes both DCC Hierarchy Syncs run."""

    def test_reparented_pairs_a_unique_leaf_across_parents(self):
        pairs, missing, extra = HierarchyAnalyzer.detect_reparented(
            ["Grp|Leaf", "Grp|Gone"], ["Other|Leaf", "New"]
        )
        self.assertEqual(
            pairs,
            [
                {
                    "leaf": "Leaf",
                    "reference_path": "Grp|Leaf",
                    "current_path": "Other|Leaf",
                }
            ],
        )
        self.assertEqual((missing, extra), (["Grp|Gone"], ["New"]))

    def test_reparented_leaves_an_ambiguous_leaf_and_honours_the_host_veto(self):
        pairs, missing, _ = HierarchyAnalyzer.detect_reparented(
            ["A|Leaf", "B|Leaf"], ["C|Leaf"]
        )
        self.assertEqual((pairs, missing), ([], ["A|Leaf", "B|Leaf"]))
        vetoed = []
        pairs, missing, extra = HierarchyAnalyzer.detect_reparented(
            ["Grp|Leaf"],
            ["Other|Leaf"],
            compatible=lambda ref, cur: vetoed.append((ref, cur)) and False,
        )
        self.assertEqual((pairs, missing, extra), ([], ["Grp|Leaf"], ["Other|Leaf"]))
        self.assertEqual(vetoed, [("Grp|Leaf", "Other|Leaf")])

    def test_fuzzy_renames_pair_near_identical_leaves(self):
        pairs, missing, extra = HierarchyAnalyzer.detect_fuzzy_renames(
            ["Grp|Switchh", "Grp|Unrelated"], ["Grp|Switch"]
        )
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["target_name"], "Grp|Switchh")
        self.assertEqual(pairs[0]["current_name"], "Grp|Switch")
        self.assertGreaterEqual(pairs[0]["score"], 0.7)
        self.assertEqual((missing, extra), (["Grp|Unrelated"], []))
        self.assertEqual(
            HierarchyAnalyzer.detect_fuzzy_renames([], ["x"]), ([], [], ["x"])
        )

    def test_suffix_flattening_pairs_a_prefixed_leaf_under_the_same_parent(self):
        pairs, missing, extra = HierarchyAnalyzer.detect_suffix_flattening(
            ["Grp|BOOSTER_OFF", "Grp|Solo"],
            ["Grp|CONSOLE_BOOSTER_OFF", "Else|Solo_x"],
        )
        self.assertEqual(
            pairs,
            [
                {
                    "target_name": "Grp|BOOSTER_OFF",
                    "current_name": "Grp|CONSOLE_BOOSTER_OFF",
                    "score": 1.0,
                }
            ],
        )
        self.assertEqual((missing, extra), (["Grp|Solo"], ["Else|Solo_x"]))
        # A bare suffix with no ``_`` boundary is not a flattening.
        pairs, _, _ = HierarchyAnalyzer.detect_suffix_flattening(
            ["Grp|OFF"], ["Grp|BOOSTEROFF"]
        )
        self.assertEqual(pairs, [])

    def test_pair_differences_runs_the_passes_in_order(self):
        """A move is no rename, and each pass takes what the one before left."""
        missing = ["Grp|Leaf", "Grp|Switchh", "Grp|BOOSTER", "Grp|Gone"]
        extra = ["Other|Leaf", "Grp|Switch", "Grp|A_LONG_PARENT_NAME_BOOSTER"]
        paired = HierarchyAnalyzer.pair_differences(missing, extra)
        self.assertEqual([p["leaf"] for p in paired["reparented"]], ["Leaf"])
        self.assertEqual(
            [(p["target_name"], p["current_name"]) for p in paired["fuzzy_matches"]],
            [
                ("Grp|Switchh", "Grp|Switch"),
                ("Grp|BOOSTER", "Grp|A_LONG_PARENT_NAME_BOOSTER"),
            ],
        )
        self.assertEqual((paired["missing"], paired["extra"]), (["Grp|Gone"], []))
        self.assertEqual(
            [paired[f"total_{k}"] for k in ("missing", "extra", "reparented", "fuzzy")],
            [1, 0, 1, 2],
        )

    def test_pair_differences_without_fuzzy_keeps_the_exact_passes(self):
        paired = HierarchyAnalyzer.pair_differences(
            ["Grp|Switchh", "Grp|BOOSTER", "Grp|Leaf"],
            ["Grp|Switch", "Grp|A_LONG_PARENT_NAME_BOOSTER", "Leaf"],
            fuzzy=False,
            compatible=lambda reference, current: False,
        )
        self.assertEqual(paired["reparented"], [])
        self.assertEqual(
            [p["target_name"] for p in paired["fuzzy_matches"]], ["Grp|BOOSTER"]
        )
        self.assertEqual(paired["missing"], ["Grp|Switchh", "Grp|Leaf"])
        self.assertEqual(paired["extra"], ["Grp|Switch", "Leaf"])


if __name__ == "__main__":
    unittest.main(exit=False)

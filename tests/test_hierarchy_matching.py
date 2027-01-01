#!/usr/bin/python
# coding=utf-8
"""
Unit tests for pythontk HierarchyMatching.

Run with:
    python -m pytest test_hierarchy_matching.py -v
    python test_hierarchy_matching.py
"""

import unittest

from pythontk.core_utils.hierarchy_utils.hierarchy_matching import HierarchyMatching

from conftest import BaseTestCase


class HierarchyMatchingTest(BaseTestCase):
    """Tests for HierarchyMatching strategies.

    Items are plain path strings — matching uses source items as dict
    keys, so items must be hashable.
    """

    @staticmethod
    def _path(item):
        return item

    @staticmethod
    def _name(item):
        return item.split("|")[-1]

    def test_exact_path_match_ignores_namespaces(self):
        matches = HierarchyMatching.exact_path_match(
            ["ns:grp|ns:child"], ["grp|child", "grp|other"], self._path
        )
        self.assertEqual(matches["ns:grp|ns:child"], ["grp|child"])

    def test_tail_path_match(self):
        matches = HierarchyMatching.tail_path_match(
            ["oldroot|grp|child"],
            ["newroot|grp|child", "newroot|grp|other"],
            self._path,
            num_components=2,
        )
        self.assertEqual(matches["oldroot|grp|child"], ["newroot|grp|child"])

    def test_fuzzy_name_match_threshold(self):
        matches = HierarchyMatching.fuzzy_name_match(
            ["grp|item1"],
            ["x|item12", "x|unrelated"],
            self._name,
            similarity_threshold=0.8,
        )
        self.assertEqual(matches["grp|item1"], ["x|item12"])

        none = HierarchyMatching.fuzzy_name_match(
            ["grp|item1"],
            ["x|item12", "x|unrelated"],
            self._name,
            similarity_threshold=0.99,
        )
        self.assertEqual(none, {})

    def test_multi_strategy_prefers_earlier_strategy(self):
        matches = HierarchyMatching.multi_strategy_match(
            ["grp|child", "lost|node99"],
            ["grp|child", "found|node91"],
            self._path,
            get_name_func=self._name,
            fuzzy_threshold=0.7,
        )
        # First source matched exactly; second only via fuzzy fallback.
        self.assertEqual(matches["grp|child"], ["grp|child"])
        self.assertEqual(matches["lost|node99"], ["found|node91"])

    def test_multi_strategy_skips_fuzzy_without_name_func(self):
        matches = HierarchyMatching.multi_strategy_match(
            ["lost|node99"], ["found|node91"], self._path
        )
        self.assertEqual(matches, {})

    def test_multi_strategy_accepts_callable(self):
        def match_everything(items, targets):
            return {item: list(targets) for item in items}

        matches = HierarchyMatching.multi_strategy_match(
            ["a|b"], ["z|z"], self._path, strategies=[match_everything]
        )
        self.assertEqual(matches["a|b"], ["z|z"])

    def test_multi_strategy_unknown_name_skipped(self):
        matches = HierarchyMatching.multi_strategy_match(
            ["a|b"], ["a|b"], self._path, strategies=["bogus", "exact_path"]
        )
        self.assertEqual(matches["a|b"], ["a|b"])

    def test_pair_by_tail(self):
        def pairs(before, after, **kw):
            found = HierarchyMatching.pair_by_tail(before, after, **kw)
            return [(before[i], after[j]) for i, j in found]

        self.assertEqual(
            pairs(["|a|hand", "|b|hand"], ["|b|hand", "|a|hand"]), [("|a|hand", "|a|hand"), ("|b|hand", "|b|hand")]
        )
        # Under another parent, and without the one it had.
        self.assertEqual(pairs(["|a|arm|hand"], ["root|arm|hand"]), [("|a|arm|hand", "root|arm|hand")])
        self.assertEqual(pairs(["|a|hand"], ["hand"]), [("|a|hand", "hand")])
        # The longer end is found first, and leaves the shorter to the other.
        self.assertEqual(
            pairs(["|a|l|hand", "|a|r|hand"], ["x|r|hand", "y|hand"]),
            [("|a|l|hand", "y|hand"), ("|a|r|hand", "x|r|hand")],
        )
        # Either could be it: neither is.
        self.assertEqual(pairs(["|a|hand"], ["x|hand", "y|hand"]), [])
        self.assertEqual(pairs(["|l|hand", "|r|hand"], ["hand"]), [])
        # Written alike as many times on both sides: in order.
        self.assertEqual(HierarchyMatching.pair_by_tail(["a", "a"], ["a", "a"]), [(0, 0), (1, 1)])
        self.assertEqual(pairs(["a/b"], ["c/b"], path_separator="/"), [("a/b", "c/b")])
        self.assertEqual(pairs(["", "a"], ["", "b"]), [])

    def test_pair_by_tail_through_a_namespace_and_a_copy_number(self):
        def pairs(before, after):
            return [(before[i], after[j]) for i, j in HierarchyMatching.pair_by_tail(before, after)]

        rig = ["|rig", "|rig|arm"]
        for named in (["|ns:rig", "|ns:rig|ns:arm"], ["|a:b:rig", "|a:b:rig|arm"], ["|rig.001", "|rig.001|arm.002"]):
            self.assertEqual(pairs(rig, named), list(zip(rig, named)))
            self.assertEqual(pairs(named, rig), list(zip(named, rig)))
        # One written alike is the one, whatever else would answer to it cleaned.
        self.assertEqual(pairs(["|arm"], ["|ns:arm", "|arm.001", "|arm"]), [("|arm", "|arm")])
        self.assertEqual(pairs(["|arm", "|arm.001"], ["|arm.001"]), [("|arm.001", "|arm.001")])
        self.assertEqual(pairs(["|ns:arm"], ["|arm.001", "|arm"]), [("|ns:arm", "|arm")])
        # The whole of a path in a namespace is more of it than a name written alike.
        self.assertEqual(pairs(["|rig|arm|hand"], ["|x|hand", "|ns:rig|ns:arm|ns:hand"]), [("|rig|arm|hand", "|ns:rig|ns:arm|ns:hand")])
        # Either could be it: neither is.
        self.assertEqual(pairs(["|arm"], ["|a:arm", "|b:arm"]), [])
        self.assertEqual(pairs(["|arm", "|arm.001"], ["|arm.002", "|arm.003"]), [])

    def test_deprecated_private_alias_still_works(self):
        """Released mayatk builds call this — keep it delegating."""
        self.assertEqual(HierarchyMatching._clean_namespace("ns:x"), "x")


if __name__ == "__main__":
    unittest.main(exit=False)

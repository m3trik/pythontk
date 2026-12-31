#!/usr/bin/python
# coding=utf-8
"""
Unit tests for pythontk IterUtils.

Comprehensive edge case coverage for:
- make_iterable
- nested_depth
- flatten
- collapse_integer_sequence
- bit_array_to_list
- indices / rindex
- remove_duplicates
- filter_list / filter_dict
- split_list

Run with:
    python -m pytest test_iter.py -v
    python test_iter.py
"""

import itertools
import random
import unittest

from pythontk import IterUtils, MathUtils

from conftest import BaseTestCase


class FlatInteriorContractTest(BaseTestCase):
    """find_flat_interior_indices: flatness is a BAND around the run's first
    value ("values all fall within value_tolerance"), not an adjacent-diff
    test. Adjacent-diff creep let a slow excursion that returns to its start
    read as one flat run -- interior deleted -- which shipped as unit-
    independent cm-scale joint drift in exported animation (PROPS looms)."""

    TOL = 0.001

    def _assert_contract(self, values, result):
        removed, seg_starts, seg_lasts = result
        pairs = list(zip(list(seg_starts), list(seg_lasts)))
        for r in list(removed):
            owner = [(s, e) for s, e in pairs if s < r < e]
            self.assertTrue(owner, f"removed index {r} outside every segment")
            s, _e = owner[0]
            self.assertLess(
                abs(values[int(r)] - values[int(s)]),
                self.TOL,
                f"removed key {r} deviates from its run start beyond tolerance",
            )

    def test_round_trip_excursion_interior_survives(self):
        """Sub-tolerance steps out to 20x tolerance and back: NOT flat."""
        values = [0.0005 * min(t, 80 - t) for t in range(81)]  # peak 0.02
        removed, seg_starts, seg_lasts = IterUtils.find_flat_interior_indices(
            values, self.TOL
        )
        # The old adjacent-diff bug removed ALL 79 interiors, reconstructing
        # the peak as 0.0 (20x tolerance). Band-compliant trimming of a few
        # sub-tolerance keys is legal; wholesale collapse is the defect.
        self.assertLess(
            len(list(removed)), 40, "wholesale collapse of a round-trip excursion"
        )
        self._assert_contract(values, (removed, seg_starts, seg_lasts))

    def test_a_run_ends_no_farther_from_a_removed_key_than_the_tolerance(self):
        """Within one tolerance either side of its first value, a run could dip by
        nearly one and end nearly one above: two off once the dip was removed.
        Fixed: 2026-12-24
        """
        dips = [0.0, -0.0009, 0.0, 0.0009]
        cases = (dips, dips[::-1], [0.0, 0.0009, -0.0009, 0.0], [0.0] * 3 + dips + [0.0009] * 3)
        for values in cases:
            removed, starts, lasts = IterUtils.find_flat_interior_indices(values, self.TOL)
            for start, last in zip(starts, lasts):
                run = values[start : last + 1]
                self.assertLess(max(run) - min(run), self.TOL, values)
        # What stays within one tolerance altogether still goes.
        removed, _s, _e = IterUtils.find_flat_interior_indices([0.0, 0.0004, -0.0004, 0.0], self.TOL)
        self.assertEqual(list(removed), [1, 2])

    def test_a_value_that_is_no_number_ends_the_run(self):
        removed, _s, _e = IterUtils.find_flat_interior_indices([0.0] * 3 + [float("nan")] + [0.0] * 3, self.TOL)
        self.assertEqual(list(removed), [1, 5])

    def test_true_flat_run_still_collapses(self):
        """Genuinely constant runs keep collapsing to their boundary pair."""
        values = [0.0, 1e-06, -1e-06, 2e-06, 0.0, 1e-06, 0.0]
        removed, seg_starts, seg_lasts = IterUtils.find_flat_interior_indices(
            values, self.TOL
        )
        self.assertEqual(list(removed), [1, 2, 3, 4, 5])
        self.assertEqual((list(seg_starts), list(seg_lasts)), ([0], [6]))

    def test_holds_collapse_but_ramp_survives(self):
        """Interior keys of two holds go; the ramp between them stays."""
        values = [0.0] * 5 + [0.0025, 0.005, 0.0075] + [0.01] * 5
        removed, _s, _e = IterUtils.find_flat_interior_indices(values, self.TOL)
        self.assertEqual(list(removed), [1, 2, 3, 9, 10, 11])

    def test_monotonic_creep_is_not_flat(self):
        """Slow one-way creep never collapses (span exceeds tolerance)."""
        values = [0.0005 * t for t in range(61)]  # 0 .. 0.03
        result = IterUtils.find_flat_interior_indices(values, self.TOL)
        # Float rounding lets an occasional 3-key window fit the band; each
        # such removal is boundary-reproducible within tolerance. What must
        # NEVER happen is the creep collapsing wholesale.
        self.assertLess(len(list(result[0])), 21, "creep collapsed wholesale")
        self._assert_contract(values, result)


    def test_a_span_that_does_not_hold_ends_the_run(self):
        """Equal keys either side of a span the curve swings through are its
        shape: the run stops there, and the keys that face it stay."""
        values = [0.0] * 7
        strays = [0, 0, 0.5, 0, 0, 0]
        removed, seg_starts, seg_lasts = IterUtils.find_flat_interior_indices(
            values, self.TOL, strays=strays
        )
        self.assertEqual(list(removed), [1, 4, 5])
        self.assertEqual((list(seg_starts), list(seg_lasts)), ([0, 3], [2, 6]))

    def test_every_span_swinging_leaves_every_key(self):
        result = IterUtils.find_flat_interior_indices(
            [0.0] * 4, self.TOL, strays=[float("inf")] * 3
        )
        self.assertEqual([len(part) for part in result], [0, 0, 0])

    def test_spans_that_all_hold_change_nothing(self):
        values = [0.0] * 5 + [0.0025, 0.005, 0.0075] + [0.01] * 5
        told = IterUtils.find_flat_interior_indices(
            values, self.TOL, strays=[0.0] * (len(values) - 1)
        )
        plain = IterUtils.find_flat_interior_indices(values, self.TOL)
        self.assertEqual([list(p) for p in told], [list(p) for p in plain])

    def test_what_the_values_and_the_spans_leave_adds_up(self):
        """Each within the tolerance, the two together are not: keys 0.7 of it apart, and a
        span that strays 0.7 of it from the line between them."""
        values = [0.0, 0.7 * self.TOL, 0.0, 0.0]
        for stray, left in ((0.7, []), (0.2, [1, 2])):
            with self.subTest(stray=stray):
                removed, _s, _e = IterUtils.find_flat_interior_indices(
                    values, self.TOL, strays=[0, stray * self.TOL, 0]
                )
                self.assertEqual(list(removed), left)


class TestGroups(unittest.TestCase):
    """``group_linked`` and ``group_by_shared``: what is joined, directly or through others."""

    def test_links_join_through_others(self):
        links = [("d", "b"), ("b", "a"), ("e", "f")]
        self.assertEqual(
            IterUtils.group_linked("abcdefg", links), [["a", "b", "d"], ["c"], ["e", "f"], ["g"]]
        )

    def test_a_link_is_any_number_of_items_and_may_be_made_as_it_is_read(self):
        links = (row for row in ([], [3], [5, 1, 3], {4, 2}))
        self.assertEqual(IterUtils.group_linked(iter(range(7)), links), [[0], [1, 3, 5], [2, 4], [6]])

    def test_the_order_is_that_of_the_items_not_of_the_links(self):
        self.assertEqual(IterUtils.group_linked([9, 4, 7, 1], [(1, 4), (7, 9)]), [[9, 7], [4, 1]])
        self.assertEqual(IterUtils.group_linked([2, 1, 2], []), [[2], [1]])  # a repeat counts once
        self.assertEqual(IterUtils.group_linked([], []), [])

    def test_a_link_to_what_is_not_grouped_is_refused(self):
        with self.assertRaises(KeyError):
            IterUtils.group_linked("ab", [("a", "z")])

    def test_groups_match_the_connected_components_of_whole_numbers(self):
        rnd = random.Random(7)
        for count, joins in ((40, 15), (300, 260), (2000, 5000)):
            links = [(rnd.randrange(count), rnd.randrange(count)) for _ in range(joins)]
            labels = {}
            for i, label in enumerate(MathUtils.connected_components(count, links)):
                labels.setdefault(label, []).append(i)
            self.assertEqual(IterUtils.group_linked(range(count), links), list(labels.values()))

    def test_a_long_chain_does_not_exhaust_the_stack(self):
        count = 50000
        links = [(i, i + 1) for i in range(count - 1)]
        for chain in (links, links[::-1]):
            self.assertEqual(IterUtils.group_linked(range(count), chain), [list(range(count))])

    def test_what_shares_a_key_is_one_group(self):
        edges = {"e1": (1, 2), "e2": (7, 8), "e3": (3, 4), "e4": (2, 3), "e5": ()}
        self.assertEqual(
            IterUtils.group_by_shared(edges, edges.get), [["e1", "e3", "e4"], ["e2"], ["e5"]]
        )

    def test_what_shares_a_key_need_not_be_hashable(self):
        rows = [{"tags": "ab"}, {"tags": "c"}, {"tags": "b"}, {"tags": "c"}]
        groups = IterUtils.group_by_shared(iter(rows), lambda row: row["tags"])
        self.assertEqual(groups, [[rows[0], rows[2]], [rows[1], rows[3]]])
        self.assertIs(groups[0][1], rows[2])


class IterTest(BaseTestCase):
    """Iterator utilities test class with comprehensive edge case coverage."""

    # -------------------------------------------------------------------------
    # make_iterable Tests
    # -------------------------------------------------------------------------

    def test_make_iterable_custom_objects(self):
        """Test make_iterable wraps custom objects in tuples."""

        class ExampleClass:
            pass

        class ExampleClassWithAttr:
            __apimfn__ = True

        example_instance = ExampleClass()
        example_instance_with_attr = ExampleClassWithAttr()

        self.assertEqual(IterUtils.make_iterable(example_instance), (example_instance,))
        self.assertEqual(
            IterUtils.make_iterable(example_instance_with_attr),
            (example_instance_with_attr,),
        )

    def test_make_iterable_scalars(self):
        """Test make_iterable wraps scalars in tuples."""
        self.assertEqual(IterUtils.make_iterable("foo"), ("foo",))
        self.assertEqual(IterUtils.make_iterable(1), (1,))
        self.assertEqual(IterUtils.make_iterable(""), ("",))
        self.assertEqual(IterUtils.make_iterable(3.14), (3.14,))
        self.assertEqual(IterUtils.make_iterable(True), (True,))

    def test_make_iterable_none(self):
        """Test make_iterable handles None - returns empty tuple."""
        result = IterUtils.make_iterable(None)
        self.assertEqual(result, ())

    def test_make_iterable_bytes(self):
        """Test make_iterable handles bytes as scalar."""
        result = IterUtils.make_iterable(b"hello")
        self.assertEqual(result, (b"hello",))

    def test_make_iterable_collections_unchanged(self):
        """Test make_iterable leaves collections as-is."""
        self.assertEqual(IterUtils.make_iterable(["foo", "bar"]), ["foo", "bar"])
        self.assertEqual(IterUtils.make_iterable(("foo", "bar")), ("foo", "bar"))
        self.assertEqual(IterUtils.make_iterable({"foo": "bar"}), {"foo": "bar"})
        self.assertEqual(IterUtils.make_iterable(range(3)), range(3))
        self.assertEqual(IterUtils.make_iterable({1, 2, 3}), {1, 2, 3})

    def test_make_iterable_empty_collections(self):
        """Test make_iterable handles empty collections."""
        self.assertEqual(IterUtils.make_iterable([]), [])
        self.assertEqual(IterUtils.make_iterable(()), ())
        self.assertEqual(IterUtils.make_iterable({}), {})
        self.assertEqual(IterUtils.make_iterable(set()), set())

    def test_make_iterable_single_element_collections(self):
        """Test make_iterable handles single element collections."""
        self.assertEqual(IterUtils.make_iterable([42]), [42])
        self.assertEqual(IterUtils.make_iterable((42,)), (42,))
        self.assertEqual(IterUtils.make_iterable({42}), {42})

    def test_make_iterable_iterators(self):
        """Test make_iterable converts iterators to lists."""
        self.assertEqual(
            IterUtils.make_iterable(map(str, range(3))),
            list(map(str, range(3))),
        )
        self.assertEqual(
            IterUtils.make_iterable(filter(lambda x: x % 2 == 0, range(3))),
            list(filter(lambda x: x % 2 == 0, range(3))),
        )
        self.assertEqual(
            IterUtils.make_iterable(zip(["a", "b", "c"], range(3))),
            list(zip(["a", "b", "c"], range(3))),
        )

    def test_make_iterable_generators(self):
        """Test make_iterable returns generator as-is (not converted to list)."""
        from types import GeneratorType

        def gen():
            yield 1
            yield 2
            yield 3

        result = IterUtils.make_iterable(gen())
        self.assertIsInstance(result, GeneratorType)
        # Can still consume the generator
        self.assertEqual(list(result), [1, 2, 3])

    def test_make_iterable_generators_snapshot(self):
        """Test make_iterable with snapshot=True converts generator to list."""

        def gen():
            yield 1
            yield 2
            yield 3

        result = IterUtils.make_iterable(gen(), snapshot=True)
        self.assertEqual(result, [1, 2, 3])

    def test_make_iterable_nested_list(self):
        """Test make_iterable with nested structures."""
        nested = [[1, 2], [3, 4]]
        result = IterUtils.make_iterable(nested)
        self.assertEqual(result, [[1, 2], [3, 4]])

    # -------------------------------------------------------------------------
    # nested_depth Tests
    # -------------------------------------------------------------------------

    def test_nested_depth_basic(self):
        """Test nested_depth calculates nesting level correctly."""
        self.assertEqual(IterUtils.nested_depth([[1, 2], [3, 4]]), 1)
        self.assertEqual(IterUtils.nested_depth([1, 2, 3, 4]), 0)

    def test_nested_depth_deeply_nested(self):
        """Test nested_depth with deeply nested structures."""
        self.assertEqual(IterUtils.nested_depth([[[1]]]), 2)
        self.assertEqual(IterUtils.nested_depth([[[[1]]]]), 3)
        self.assertEqual(IterUtils.nested_depth([[[[[1]]]]]), 4)

    def test_nested_depth_empty_list(self):
        """Test nested_depth with empty list."""
        self.assertEqual(IterUtils.nested_depth([]), 0)

    def test_nested_depth_mixed_nesting(self):
        """Test nested_depth with mixed nesting levels."""
        # Should return max depth
        mixed = [[1, 2], [[3, 4]]]
        result = IterUtils.nested_depth(mixed)
        self.assertGreaterEqual(result, 1)

    def test_nested_depth_single_element(self):
        """Test nested_depth with single element."""
        self.assertEqual(IterUtils.nested_depth([42]), 0)
        self.assertEqual(IterUtils.nested_depth([[42]]), 1)

    def test_nested_depth_custom_typ_applies_at_all_levels(self):
        """A custom ``typ`` must constrain recursion too (regression: the
        recursive call dropped ``typ`` and reverted to the default types)."""
        # Tuples nested inside lists: with typ=(list,), tuple nesting below
        # the first level must not be counted.
        self.assertEqual(IterUtils.nested_depth([[(1, (2,))]], typ=(list,)), 1)
        # Sanity: default typ still counts the tuple levels.
        self.assertEqual(IterUtils.nested_depth([[(1, (2,))]]), 3)

    # -------------------------------------------------------------------------
    # flatten Tests
    # -------------------------------------------------------------------------

    def test_flatten_basic(self):
        """Test flatten unnests nested lists."""
        self.assertEqual(list(IterUtils.flatten([[1, 2], [3, 4]])), [1, 2, 3, 4])

    def test_flatten_deeply_nested(self):
        """Test flatten with deeply nested structures."""
        nested = [[[1, 2]], [[3, 4]]]
        result = list(IterUtils.flatten(nested))
        # Should flatten to some degree
        self.assertIn(1, result)
        self.assertIn(2, result)

    def test_flatten_empty_list(self):
        """Test flatten with empty list."""
        self.assertEqual(list(IterUtils.flatten([])), [])

    def test_flatten_empty_sublists(self):
        """Test flatten with empty sublists."""
        self.assertEqual(list(IterUtils.flatten([[], [1], []])), [1])

    def test_flatten_single_level(self):
        """Test flatten with already flat list."""
        self.assertEqual(list(IterUtils.flatten([1, 2, 3])), [1, 2, 3])

    def test_flatten_mixed_types(self):
        """Test flatten with mixed types."""
        result = list(IterUtils.flatten([[1, "a"], [2.5, None]]))
        self.assertEqual(result, [1, "a", 2.5, None])

    def test_flatten_preserves_strings(self):
        """Test flatten doesn't break apart strings."""
        result = list(IterUtils.flatten([["hello", "world"]]))
        self.assertIn("hello", result)
        self.assertIn("world", result)

    # -------------------------------------------------------------------------
    # collapse_integer_sequence Tests
    # -------------------------------------------------------------------------

    def test_collapse_integer_sequence_basic(self):
        """Test collapse_integer_sequence creates range notation."""
        lst = [19, 22, 23, 24, 25, 26]
        self.assertEqual(IterUtils.collapse_integer_sequence(lst), "19, 22-6")

    def test_collapse_integer_sequence_limit(self):
        """Test collapse_integer_sequence with limit parameter."""
        lst = [19, 22, 23, 24, 25, 26]
        self.assertEqual(IterUtils.collapse_integer_sequence(lst, 1), "19, ...")

    def test_collapse_integer_sequence_no_string(self):
        """Test collapse_integer_sequence returning list."""
        lst = [19, 22, 23, 24, 25, 26]
        self.assertEqual(
            IterUtils.collapse_integer_sequence(lst, None, False, False),
            ["19", "22..26"],
        )

    def test_collapse_integer_sequence_empty(self):
        """Test collapse_integer_sequence with empty list."""
        result = IterUtils.collapse_integer_sequence([])
        self.assertEqual(result, "")

    def test_collapse_integer_sequence_single(self):
        """Test collapse_integer_sequence with single element."""
        result = IterUtils.collapse_integer_sequence([5])
        self.assertEqual(result, "5")

    def test_collapse_integer_sequence_no_ranges(self):
        """Test collapse_integer_sequence with non-contiguous sequence."""
        result = IterUtils.collapse_integer_sequence([1, 3, 5, 7])
        self.assertIn("1", result)
        self.assertIn("3", result)

    def test_collapse_integer_sequence_all_contiguous(self):
        """Test collapse_integer_sequence with all contiguous."""
        result = IterUtils.collapse_integer_sequence([1, 2, 3, 4, 5])
        self.assertIn("1-5", result)

    # -------------------------------------------------------------------------
    # bit_array_to_list Tests
    # -------------------------------------------------------------------------

    def test_bit_array_to_list_basic(self):
        """Test bit_array_to_list converts bit flags to indices."""
        flags = bytes.fromhex("beef")
        bits = [flags[i // 8] & 1 << i % 8 != 0 for i in range(len(flags) * 8)]
        self.assertEqual(
            IterUtils.bit_array_to_list(bits),
            [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 14, 15, 16],
        )

    def test_bit_array_to_list_empty(self):
        """Test bit_array_to_list with empty array returns None."""
        self.assertIsNone(IterUtils.bit_array_to_list([]))

    def test_bit_array_to_list_all_false(self):
        """Test bit_array_to_list with all False bits."""
        self.assertEqual(IterUtils.bit_array_to_list([False, False, False]), [])

    def test_bit_array_to_list_all_true(self):
        """Test bit_array_to_list with all True bits - uses 1-based indexing."""
        self.assertEqual(IterUtils.bit_array_to_list([True, True, True]), [1, 2, 3])

    def test_bit_array_to_list_single_bit(self):
        """Test bit_array_to_list with single True bit - uses 1-based indexing."""
        self.assertEqual(IterUtils.bit_array_to_list([False, False, True]), [3])

    # -------------------------------------------------------------------------
    # indices / rindex Tests
    # -------------------------------------------------------------------------

    def test_indices_basic(self):
        """Test indices finds all occurrences of value."""
        self.assertEqual(tuple(IterUtils.indices([0, 1, 2, 2, 3], 2)), (2, 3))

    def test_indices_not_found(self):
        """Test indices returns empty when not found."""
        self.assertEqual(tuple(IterUtils.indices([0, 1, 2, 2, 3], 4)), ())

    def test_indices_empty_list(self):
        """Test indices with empty list."""
        self.assertEqual(tuple(IterUtils.indices([], 1)), ())

    def test_indices_single_occurrence(self):
        """Test indices with single occurrence."""
        self.assertEqual(tuple(IterUtils.indices([1, 2, 3], 2)), (1,))

    def test_indices_all_same(self):
        """Test indices when all elements are same."""
        self.assertEqual(tuple(IterUtils.indices([5, 5, 5, 5], 5)), (0, 1, 2, 3))

    def test_indices_with_none(self):
        """Test indices finding None values."""
        self.assertEqual(tuple(IterUtils.indices([None, 1, None], None)), (0, 2))

    def test_map_at_changes_the_values_at_a_path_in_a_copy(self):
        payload = {"objects": [{"name": "a", "n": 1}, {"name": "b"}, {}, 3], "name": "a"}
        mapped = IterUtils.map_at(payload, ("objects", "*", "name"), str.upper)
        self.assertEqual(mapped, {"objects": [{"name": "A", "n": 1}, {"name": "B"}, {}, 3], "name": "a"})
        self.assertEqual(payload["objects"][0]["name"], "a", "the given structure is left as it was")
        self.assertEqual(IterUtils.map_at({"a": ["x", "y"]}, ("a", "*"), str.upper), {"a": ["X", "Y"]})
        # A step that does not apply finds nothing there, as values_at.
        for path in (("absent",), ("objects", "name"), ("name", "*")):
            self.assertIs(IterUtils.map_at(payload, path, str.upper), payload, path)
        self.assertIsNone(IterUtils.map_at(None, ("a",), str.upper))

    def test_values_at_walks_keys_and_fans_out_over_lists(self):
        """One walker for a payload path (the scene records' node entries,
        FbxMedia's dependency fields). Added: 2026-11-01"""
        payload = {
            "objects": [{"name": "a", "maps": ["x.png"]}, {"name": "b"}, {}, "s"],
            "rigs": {"*": "a key named '*' is no wildcard"},
        }
        at = lambda *path: list(IterUtils.values_at(payload, path))  # noqa: E731
        self.assertEqual(at("objects", "*", "name"), ["a", "b"])
        self.assertEqual(at("objects", "*", "maps", "*"), ["x.png"])
        self.assertEqual(at(), [payload])
        self.assertEqual(at("missing", "*"), [])
        self.assertEqual(at("objects", "name"), [], "a key into a list finds nothing")
        self.assertEqual(at("rigs", "*"), [], "'*' fans out over a list alone")
        self.assertEqual(list(IterUtils.values_at(None, ("a",))), [])

    def test_rindex_basic(self):
        """Test rindex finds last occurrence of value."""
        self.assertEqual(IterUtils.rindex([0, 1, 2, 2, 3], 2), 3)

    def test_rindex_not_found(self):
        """Test rindex returns -1 when not found."""
        self.assertEqual(IterUtils.rindex([0, 1, 2, 2, 3], 4), -1)

    def test_rindex_single_occurrence(self):
        """Test rindex with single occurrence."""
        self.assertEqual(IterUtils.rindex([1, 2, 3], 2), 1)

    def test_rindex_first_element(self):
        """Test rindex when target is first element only."""
        self.assertEqual(IterUtils.rindex([5, 1, 2, 3], 5), 0)

    def test_rindex_empty_list(self):
        """Test rindex with empty list."""
        self.assertEqual(IterUtils.rindex([], 1), -1)

    # -------------------------------------------------------------------------
    # remove_duplicates Tests
    # -------------------------------------------------------------------------

    def test_remove_duplicates_basic(self):
        """Test remove_duplicates removes duplicate values."""
        self.assertEqual(IterUtils.remove_duplicates([0, 1, 2, 3, 2]), [0, 1, 2, 3])

    def test_remove_duplicates_keep_last(self):
        """Test remove_duplicates with keep_first=False."""
        self.assertEqual(
            IterUtils.remove_duplicates([0, 1, 2, 3, 2], False), [0, 1, 3, 2]
        )

    def test_remove_duplicates_empty_list(self):
        """Test remove_duplicates with empty list."""
        self.assertEqual(IterUtils.remove_duplicates([]), [])

    def test_remove_duplicates_no_duplicates(self):
        """Test remove_duplicates when no duplicates exist."""
        self.assertEqual(IterUtils.remove_duplicates([1, 2, 3]), [1, 2, 3])

    def test_remove_duplicates_all_same(self):
        """Test remove_duplicates when all elements are same."""
        self.assertEqual(IterUtils.remove_duplicates([5, 5, 5, 5]), [5])

    def test_remove_duplicates_single_element(self):
        """Test remove_duplicates with single element."""
        self.assertEqual(IterUtils.remove_duplicates([42]), [42])

    def test_remove_duplicates_with_none(self):
        """Test remove_duplicates with None values."""
        self.assertEqual(IterUtils.remove_duplicates([None, 1, None, 2]), [None, 1, 2])

    def test_remove_duplicates_preserves_order(self):
        """Test remove_duplicates preserves order."""
        self.assertEqual(
            IterUtils.remove_duplicates([3, 1, 4, 1, 5, 9, 2, 6, 5]),
            [3, 1, 4, 5, 9, 2, 6],
        )

    def test_remove_duplicates_with_strings(self):
        """Test remove_duplicates with strings."""
        self.assertEqual(
            IterUtils.remove_duplicates(["a", "b", "a", "c"]), ["a", "b", "c"]
        )

    # -------------------------------------------------------------------------
    # filter_list Tests
    # -------------------------------------------------------------------------

    def test_filter_list_basic(self):
        """Test filter_list includes/excludes items by pattern."""
        self.assertEqual(IterUtils.filter_list([0, 1, 2, 3, 2], [1, 2, 3], 2), [1, 3])

    def test_filter_list_with_patterns(self):
        """Test filter_list with glob patterns."""
        self.assertEqual(
            IterUtils.filter_list(
                [0, 1, "file.txt", "file.jpg"], ["*file*", 0], "*.txt"
            ),
            [0, "file.jpg"],
        )

    def test_filter_list_with_map_func(self):
        """Test filter_list with map_func."""
        self.assertEqual(
            IterUtils.filter_list(
                ["apple", "banana", "cherry"], "*a*", "*n*", map_func=lambda x: x[::-1]
            ),
            ["apple"],
        )

    def test_filter_list_with_check_unmapped(self):
        """Test filter_list with check_unmapped=True."""
        self.assertEqual(
            IterUtils.filter_list(
                ["apple", "banana", "cherry"],
                "*e*",
                "*n*",
                map_func=lambda x: x[::-1],
                check_unmapped=True,
            ),
            ["apple", "cherry"],
        )

    def test_filter_list_empty_list(self):
        """Test filter_list with empty list."""
        self.assertEqual(IterUtils.filter_list([], [1, 2], 3), [])

    def test_filter_list_no_matches(self):
        """Test filter_list when nothing matches."""
        self.assertEqual(IterUtils.filter_list([1, 2, 3], [10, 20], None), [])

    def test_filter_list_all_excluded(self):
        """Test filter_list when all items are excluded."""
        self.assertEqual(IterUtils.filter_list([1, 2, 3], [1, 2, 3], [1, 2, 3]), [])

    def test_filter_list_with_objects(self):
        """Test filter_list with object inputs."""

        class MyObject:
            def __init__(self, name):
                self.name = name

        obj1 = MyObject("object1")
        obj2 = MyObject("object2")
        obj3 = MyObject("object3")
        self.assertEqual(
            IterUtils.filter_list(
                [obj1, obj2, obj3],
                obj2,
                obj3,
                map_func=lambda x: x.name,
                check_unmapped=True,
            ),
            [obj2],
        )

    def test_filter_list_nested_tuples(self):
        """Test filter_list with nested tuples."""
        self.assertEqual(
            IterUtils.filter_list(
                [
                    ("bevel", "path/to/bevel.py"),
                    ("other_file", "path/to/other_file.py"),
                ],
                inc=["bevel"],
                exc=["path/to/bevel.py"],
            ),
            [("bevel",)],
        )

    def test_filter_list_single_element(self):
        """Test filter_list with single element list."""
        self.assertEqual(IterUtils.filter_list([42], [42], None), [42])
        self.assertEqual(IterUtils.filter_list([42], None, [42]), [])

    def test_filter_list_delimiter_comma(self):
        """Test filter_list with comma delimiter (default)."""
        files = ["scene.ma", "scene.mb", "scene.fbx", "scene.obj"]
        result = IterUtils.filter_list(files, inc="*.ma, *.mb")
        self.assertEqual(result, ["scene.ma", "scene.mb"])

    def test_filter_list_delimiter_semicolon(self):
        """Test filter_list with semicolon delimiter."""
        files = ["scene.ma", "scene.mb", "scene.fbx", "scene.obj"]
        result = IterUtils.filter_list(files, inc="*.ma; *.mb", delimiter=";")
        self.assertEqual(result, ["scene.ma", "scene.mb"])

    def test_filter_list_delimiter_tuple(self):
        """Test filter_list with tuple of delimiters."""
        files = ["scene.ma", "scene.mb", "scene.fbx", "scene.obj", "scene.abc"]
        # Mixed delimiters: comma and semicolon
        result = IterUtils.filter_list(
            files, inc="*.ma, *.mb; *.fbx", delimiter=(",", ";")
        )
        self.assertEqual(result, ["scene.ma", "scene.mb", "scene.fbx"])

    def test_filter_list_delimiter_tuple_with_exclusion(self):
        """Test filter_list with tuple delimiters for both inc and exc."""
        files = ["test_a.ma", "test_b.ma", "backup_c.ma", "final_d.ma"]
        result = IterUtils.filter_list(
            files,
            inc="test_*, backup_*; final_*",
            exc="*_b*",
            delimiter=(",", ";"),
        )
        self.assertEqual(result, ["test_a.ma", "backup_c.ma", "final_d.ma"])

    def test_filter_list_delimiter_no_split_needed(self):
        """Test filter_list when pattern has no delimiters."""
        files = ["scene.ma", "scene.mb", "scene.fbx"]
        result = IterUtils.filter_list(files, inc="*.ma", delimiter=(",", ";"))
        self.assertEqual(result, ["scene.ma"])

    def test_filter_list_delimiter_with_whitespace(self):
        """Test filter_list strips whitespace around patterns."""
        files = ["a.txt", "b.txt", "c.txt"]
        result = IterUtils.filter_list(files, inc="  a.txt  ,  b.txt  ")
        self.assertEqual(result, ["a.txt", "b.txt"])

    def test_filter_list_match_all_and_logic(self):
        """Test filter_list with match_all=True for AND logic."""
        files = [
            "JET_cockpit_module.ma",
            "JET_wing_module.ma",
            "A320_cockpit_module.ma",
            "JET_engine.ma",
            "random_file.ma",
        ]
        result = IterUtils.filter_list(
            files,
            inc="*_module.ma;JET*",
            delimiter=(",", ";"),
            match_all=True,
        )
        self.assertEqual(result, ["JET_cockpit_module.ma", "JET_wing_module.ma"])

    def test_filter_list_match_all_false_or_logic(self):
        """Test filter_list with match_all=False (default) for OR logic."""
        files = [
            "JET_cockpit_module.ma",
            "JET_wing_module.ma",
            "A320_cockpit_module.ma",
            "JET_engine.ma",
        ]
        result = IterUtils.filter_list(
            files,
            inc="*_module.ma;JET*",
            delimiter=(",", ";"),
            match_all=False,
        )
        # OR logic: matches either pattern
        self.assertEqual(
            result,
            [
                "JET_cockpit_module.ma",
                "JET_wing_module.ma",
                "A320_cockpit_module.ma",
                "JET_engine.ma",
            ],
        )

    def test_filter_list_match_all_single_pattern(self):
        """Test filter_list with match_all=True and single pattern."""
        files = ["test.ma", "test.mb", "other.ma"]
        result = IterUtils.filter_list(files, inc="*.ma", match_all=True)
        self.assertEqual(result, ["test.ma", "other.ma"])

    def test_filter_list_match_all_no_match(self):
        """Test filter_list with match_all=True when no item matches all patterns."""
        files = ["file_a.ma", "file_b.mb", "other.fbx"]
        result = IterUtils.filter_list(
            files,
            inc="*.ma;*_c*",  # No file ends with .ma AND contains _c
            delimiter=(",", ";"),
            match_all=True,
        )
        self.assertEqual(result, [])

    def test_filter_list_negate_prefix_inline_exclude(self):
        """negate_prefix moves a prefixed include pattern to the exclude set."""
        items = ["keep_one", "keep_drop", "other"]
        # Include anything with 'keep', but drop anything with 'drop'.
        result = IterUtils.filter_list(items, inc="*keep*, !*drop*", negate_prefix="!")
        self.assertEqual(result, ["keep_one"])

    def test_filter_list_negate_prefix_only_negated(self):
        """A query of only negated terms excludes those, keeps the rest."""
        items = ["alpha", "beta", "temp_x"]
        result = IterUtils.filter_list(items, inc="!*temp*", negate_prefix="!")
        self.assertEqual(result, ["alpha", "beta"])

    def test_filter_list_negate_prefix_off_by_default(self):
        """Without negate_prefix the marker is matched literally (no split)."""
        items = ["keep", "!keep"]
        # No negate_prefix → "!*keep*" matches only the literal-'!' item.
        result = IterUtils.filter_list(items, inc="!*keep*")
        self.assertEqual(result, ["!keep"])

    def test_filter_list_negate_prefix_bare_marker_dropped(self):
        """A bare prefix (no remainder) is dropped, not treated as exclude-all."""
        items = ["a", "b"]
        result = IterUtils.filter_list(items, inc="!, *a*", negate_prefix="!")
        self.assertEqual(result, ["a"])

    def test_filter_list_negate_prefix_strips_whitespace_after_marker(self):
        """A space after the marker ("! *drop*") still excludes, not a dead pattern."""
        items = ["keep_one", "keep_drop", "other"]
        result = IterUtils.filter_list(items, inc="*keep*, ! *drop*", negate_prefix="!")
        self.assertEqual(result, ["keep_one"])
        # A prefix followed by only whitespace is a bare marker → dropped.
        self.assertEqual(
            IterUtils.filter_list(["a", "b"], inc="!   , *a*", negate_prefix="!"),
            ["a"],
        )

    def test_filter_list_match_all_with_exclusion(self):
        """Test filter_list with match_all=True combined with exclusion."""
        files = [
            "JET_cockpit_module.ma",
            "JET_wing_module.ma",
            "JET_backup_module.ma",
        ]
        result = IterUtils.filter_list(
            files,
            inc="*_module.ma;JET*",
            exc="*backup*",
            delimiter=(",", ";"),
            match_all=True,
        )
        self.assertEqual(result, ["JET_cockpit_module.ma", "JET_wing_module.ma"])

    # -------------------------------------------------------------------------
    # filter_dict Tests
    # -------------------------------------------------------------------------

    def test_filter_dict_basic(self):
        """Test filter_dict filters dictionary by keys/values."""
        dct = {1: "1", "two": 2, 3: "three"}
        self.assertEqual(
            IterUtils.filter_dict(dct, exc="*t*", values=True),
            {1: "1", "two": 2},
        )

    def test_filter_dict_by_keys(self):
        """Test filter_dict filtering by keys."""
        dct = {1: "1", "two": 2, 3: "three"}
        self.assertEqual(
            IterUtils.filter_dict(dct, exc="t*", keys=True),
            {1: "1", 3: "three"},
        )

    def test_filter_dict_exact_match(self):
        """Test filter_dict with exact match."""
        dct = {1: "1", "two": 2, 3: "three"}
        self.assertEqual(
            IterUtils.filter_dict(dct, exc=1, keys=True),
            {"two": 2, 3: "three"},
        )

    def test_filter_dict_empty(self):
        """Test filter_dict with empty dictionary."""
        self.assertEqual(IterUtils.filter_dict({}, exc="*", keys=True), {})

    def test_filter_dict_no_matches(self):
        """Test filter_dict when no matches for exclusion."""
        dct = {"a": 1, "b": 2}
        self.assertEqual(IterUtils.filter_dict(dct, exc="*z*", keys=True), dct)

    def test_filter_dict_all_excluded(self):
        """Test filter_dict when everything is excluded."""
        dct = {"a": 1, "b": 2}
        result = IterUtils.filter_dict(dct, exc="*", keys=True)
        self.assertEqual(result, {})

    # -------------------------------------------------------------------------
    # split_list Tests
    # -------------------------------------------------------------------------

    def test_split_list_2parts(self):
        """Test split_list with 2parts mode."""
        lA = [1, 2, 3, 5, 7, 8, 9]
        lB = [1, "2", 3, 5, "7", 8, 9]
        self.assertEqual(IterUtils.split_list(lA, "2parts"), [[1, 2, 3, 5], [7, 8, 9]])
        self.assertEqual(
            IterUtils.split_list(lB, "2parts"), [[1, "2", 3, 5], ["7", 8, 9]]
        )

    def test_split_list_2parts_plus(self):
        """Test split_list with 2parts+ mode."""
        lA = [1, 2, 3, 5, 7, 8, 9]
        lB = [1, "2", 3, 5, "7", 8, 9]
        self.assertEqual(
            IterUtils.split_list(lA, "2parts+"), [[1, 2, 3], [5, 7, 8], [9]]
        )
        self.assertEqual(
            IterUtils.split_list(lB, "2parts+"), [[1, "2", 3], [5, "7", 8], [9]]
        )

    def test_split_list_2chunks(self):
        """Test split_list with 2chunks mode."""
        lA = [1, 2, 3, 5, 7, 8, 9]
        lB = [1, "2", 3, 5, "7", 8, 9]
        self.assertEqual(
            IterUtils.split_list(lA, "2chunks"),
            [[1, 2], [3, 5], [7, 8], [9]],
        )
        self.assertEqual(
            IterUtils.split_list(lB, "2chunks"),
            [[1, "2"], [3, 5], ["7", 8], [9]],
        )

    def test_split_list_contiguous(self):
        """Test split_list with contiguous mode."""
        lA = [1, 2, 3, 5, 7, 8, 9]
        lB = [1, "2", 3, 5, "7", 8, 9]
        self.assertEqual(
            IterUtils.split_list(lA, "contiguous"),
            [[1, 2, 3], [5], [7, 8, 9]],
        )
        self.assertEqual(
            IterUtils.split_list(lB, "contiguous"),
            [[1, "2", 3], [5], ["7", 8, 9]],
        )

    def test_split_list_range(self):
        """Test split_list with range mode."""
        lA = [1, 2, 3, 5, 7, 8, 9]
        lB = [1, "2", 3, 5, "7", 8, 9]
        self.assertEqual(IterUtils.split_list(lA, "range"), [[1, 3], [5], [7, 9]])
        self.assertEqual(IterUtils.split_list(lB, "range"), [[1, 3], [5], ["7", 9]])

    def test_split_list_empty(self):
        """Empty list yields [] in the parts branch instead of raising.

        Regression: n collapsed to 0 for an empty list, making range()'s step
        zero (ValueError). Clamped to >= 1, matching the parts+ branch.
        """
        self.assertEqual(IterUtils.split_list([], "2parts"), [])

    def test_split_list_single_element(self):
        """Test split_list with single element."""
        self.assertEqual(IterUtils.split_list([42], "2parts"), [[42]])

    def test_split_list_two_elements(self):
        """Test split_list with two elements."""
        result = IterUtils.split_list([1, 2], "2parts")
        self.assertEqual(len(result), 2)

    # -------------------------------------------------------------------------
    # Regression Tests
    # -------------------------------------------------------------------------

    def test_split_list_parts_plus_shorter_than_n(self):
        """Regression: '<n>parts+' where n exceeds element count must not crash.

        Previously len(lst) // n floored to 0, producing range(0, 1, 0) ->
        ValueError. The divisor is now clamped to >= 1.
        """
        self.assertEqual(IterUtils.split_list([42], "2parts+"), [[42]])
        # Empty list should yield [] rather than raising in the parts+ branch.
        self.assertEqual(IterUtils.split_list([], "2parts+"), [])

    def test_filter_results_dict_forwards_inc_exc(self):
        """Regression: @filter_results must forward inc/exc to filter_dict.

        Previously inc/exc were consumed by the list-arg extraction and never
        reached filter_dict, so decorated functions returning a dict came back
        unfiltered.
        """

        @IterUtils.filter_results
        def get_map():
            return {"a.png": 1, "b.jpg": 2}

        # Inclusion filter on keys.
        self.assertEqual(get_map(inc="*.png", keys=True), {"a.png": 1})
        # Exclusion filter on keys.
        self.assertEqual(get_map(exc="*.jpg", keys=True), {"a.png": 1})
        # No filter args -> full dict unchanged.
        self.assertEqual(get_map(keys=True), {"a.png": 1, "b.jpg": 2})

    def test_find_extrema_indices_keeps_shape_defining_keys_only(self):
        """Unbake selection: endpoints, peaks/valleys and flat-run boundaries
        survive; monotone tweens and flat-run interiors are dropped."""
        # rise 0..3 (peak at 3), fall to 0 (valley at 6), hold flat 6..9, rise.
        values = [0, 1, 2, 3, 2, 1, 0, 0, 0, 0, 1, 2]
        keep = list(IterUtils.find_extrema_indices(values, 1e-5))
        self.assertEqual(keep, [0, 3, 6, 9, 11])

    def test_find_extrema_indices_noise_within_tolerance_is_flat(self):
        """Sub-tolerance jitter on a hold must not spawn keys."""
        values = [0.0, 1.0, 2.0, 2.0 + 1e-7, 2.0 - 1e-7, 2.0, 1.0, 0.0]
        keep = list(IterUtils.find_extrema_indices(values, 1e-5))
        self.assertEqual(keep, [0, 2, 5, 7])

    def test_find_extrema_indices_degenerate_lengths(self):
        self.assertEqual(list(IterUtils.find_extrema_indices([])), [])
        self.assertEqual(list(IterUtils.find_extrema_indices([5.0])), [0])
        self.assertEqual(list(IterUtils.find_extrema_indices([5.0, 6.0])), [0, 1])
        # A pure monotone ramp keeps only its ends.
        self.assertEqual(list(IterUtils.find_extrema_indices(range(20))), [0, 19])


class TestAllPairs(unittest.TestCase):
    OPTIONS = {
        "a": "123456", "b": "12345", "c": "1234", "d": "1234", "e": "123", "f": "123",
        "g": [True, False], "h": [True, False], "i": [None, [1]], "j": "12",
    }

    @staticmethod
    def pairs(row, names=None):
        """The pairs of values *row* holds, those with one of *names* when given."""
        return {
            (a, repr(row[a]), b, repr(row[b]))
            for a, b in itertools.combinations(row, 2)
            if names is None or a in names or b in names
        }

    def wanted(self, options, allowed=lambda row: True, names=None):
        return set().union(*(
            self.pairs({a: x, b: y}, names)
            for a, b in itertools.combinations(options, 2)
            for x in options[a]
            for y in options[b]
            if allowed({a: x, b: y})
        ))

    def held(self, rows, names=None):
        return set().union(*(self.pairs(row, names) for row in rows))

    def test_every_two_values_meet_in_few_rows(self):
        rows = IterUtils.all_pairs(self.OPTIONS)
        self.assertEqual(self.held(rows), self.wanted(self.OPTIONS))
        self.assertTrue(all(list(row) == list(self.OPTIONS) for row in rows))
        # No fewer than the two largest need, and near it.
        self.assertGreaterEqual(len(rows), 30)
        self.assertLessEqual(len(rows), 40)
        self.assertEqual(rows, IterUtils.all_pairs(self.OPTIONS))

    def test_what_cannot_be_is_in_no_row_and_costs_no_other_pair(self):
        def allowed(row):
            return not (row.get("a") == "1" and row.get("b") == "2") and not (
                row.get("c") == "3" and row.get("d") in ("1", "2")
            )

        rows = IterUtils.all_pairs(self.OPTIONS, allowed)
        self.assertTrue(all(allowed(row) for row in rows))
        self.assertEqual(self.held(rows), self.wanted(self.OPTIONS, allowed))

    def test_no_pair_is_missed_that_an_allowed_row_holds(self):
        """Values that rule out others left a pair to luck, and it was given up after thirty tries."""
        cases = [
            ((3, 3, 2, 2), [{"d": 0, "c": 1}, {"c": 0, "d": 0}, {"c": 0, "d": 1}, {"a": 1, "d": 1}]),
            (
                (3, 3, 3, 2, 2),
                [{"c": 1, "b": 0}, {"a": 1, "e": 0}, {"c": 0, "d": 0}, {"b": 2, "d": 1}, {"e": 1, "d": 1}, {"e": 1, "c": 1}, {"d": 1, "b": 0}],
            ),
        ]
        for sizes, never in cases:
            options = {name: list(range(size)) for name, size in zip("abcde", sizes)}

            def allowed(row):
                return not any(pair.items() <= row.items() for pair in never)

            every = [dict(zip(options, values)) for values in itertools.product(*options.values())]
            with self.subTest(sizes=sizes):
                rows = IterUtils.all_pairs(options, allowed)
                self.assertEqual(self.held(rows), self.held([row for row in every if allowed(row)]))
                self.assertTrue(all(map(allowed, rows)))

    def test_a_name_with_no_value_left_is_seen_at_once(self):
        """Two values each rule out one of a third name's: every completion of the others was tried first."""
        options = {**{f"n{i}": range(4) for i in range(12)}, "z": (0, 1)}
        asked = []

        def allowed(row):
            asked.append(1)
            return not (row.get("n0") == 1 and row.get("z") == 0 or row.get("n1") == 1 and row.get("z") == 1)

        rows = IterUtils.all_pairs(options, allowed)
        self.assertLess(len(asked), 300_000)
        self.assertNotIn(("n0", "1", "n1", "1"), self.held(rows))

    def test_a_pair_only_a_third_value_rules_out_is_left_out(self):
        options = {"a": "12", "b": "12", "c": "1"}
        rows = IterUtils.all_pairs(
            options, lambda row: not (row.get("a") == "1" and row.get("b") == "1" and "c" in row)
        )
        self.assertNotIn(("a", "'1'", "b", "'1'"), self.held(rows))
        self.assertEqual(len(rows), 3)

    def test_settled_rows_are_completed_and_repeated_only_where_needed(self):
        scenes = IterUtils.all_pairs(self.OPTIONS)
        options = {**self.OPTIONS, "axis": "xyz", "pivot": ["object", "world"], "merge": [-1, 0, 1]}
        rows = IterUtils.all_pairs(options, rows=scenes)
        own = ("axis", "pivot", "merge")
        self.assertEqual(self.held(rows, own), self.wanted(options, names=own))
        settled = [{n: row[n] for n in self.OPTIONS} for row in rows]
        self.assertEqual(settled[: len(scenes)], scenes)
        self.assertTrue(all(row in scenes for row in settled))
        self.assertLessEqual(len(rows), len(scenes) + 5)

    def test_little_to_pair(self):
        self.assertEqual(IterUtils.all_pairs({}), [])
        self.assertCountEqual(IterUtils.all_pairs({"a": "12"}), [{"a": "1"}, {"a": "2"}])
        self.assertEqual(IterUtils.all_pairs({"a": "1", "b": "1"}), [{"a": "1", "b": "1"}])


if __name__ == "__main__":
    unittest.main(exit=False)

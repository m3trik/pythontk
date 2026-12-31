# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.core_utils.engines.shots.shot_sequencer`` (ShotSequencer).

The class is the ripple-editing orchestration mayatk's and blendertk's
``ShotSequencer`` subclass.  Used directly it is a bounds-only sequencer, and
every bounds expectation below was RECORDED from mayatk's ``ShotSequencer``
running headless (``maya.cmds`` unavailable, so bounds-only) before the
orchestration was hoisted here -- these pin that the hoist preserved it.

The second half drives a recording subclass to pin the hook contract: which
scene hooks each operation reaches, in which order, with which arguments.
"""

import copy
import inspect
import itertools
import math
import os
import random
import shutil
import sys
import tempfile
import unittest
from typing import NamedTuple

_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from pythontk import (  # noqa: E402
    SceneRecords,
    ShotBoundaryConflict,
    ShotPlanner,
    ShotSequencer,
    ShotStore,
)
from pythontk.core_utils.engines.shots.shot_apply import ShotApply  # noqa: E402


class _SequencerTest(unittest.TestCase):
    """Three shots A [1, 10], B [15, 30], C [35, 50]; prefs sandboxed."""

    SEQUENCER = ShotSequencer

    def setUp(self):
        self._prefs_tmp = tempfile.mkdtemp(prefix="shot_sequencer_prefs_")
        ShotStore._prefs_dir_override = self._prefs_tmp
        ShotStore._active = None
        ShotStore._persistence = None
        self.seq = self.SEQUENCER()
        for name, (start, end) in zip("ABC", ((1, 10), (15, 30), (35, 50))):
            self.seq.define_shot(name, start, end, objects=[name.lower()])

    def tearDown(self):
        ShotStore._prefs_dir_override = None
        ShotStore._active = None
        shutil.rmtree(self._prefs_tmp, ignore_errors=True)

    def sid(self, name):
        return self.seq.shot_by_name(name).shot_id

    def bounds(self):
        return [(s.name, s.start, s.end) for s in self.seq.sorted_shots()]

    def assertBounds(self, *expected):
        self.assertEqual(self.bounds(), list(expected))


class TestBoundsOnlyEdits(_SequencerTest):
    def test_apply_gap_all(self):
        self.assertTrue(self.seq.apply_gap(3))
        self.assertBounds(("A", 1, 10), ("B", 13, 28), ("C", 31, 46))

    def test_apply_gap_scoped(self):
        self.assertTrue(self.seq.apply_gap(2, scope="start", shot_id=self.sid("B")))
        self.assertBounds(("A", 1, 10), ("B", 12, 27), ("C", 32, 47))

    def test_apply_gap_end_moves_the_successor(self):
        self.assertTrue(self.seq.apply_gap(8, scope="end", shot_id=self.sid("A")))
        self.assertBounds(("A", 1, 10), ("B", 18, 33), ("C", 38, 53))

    def test_apply_gap_start_end(self):
        self.seq.apply_gap(1, scope="start_end", shot_id=self.sid("B"))
        self.assertBounds(("A", 1, 10), ("B", 11, 26), ("C", 27, 42))

    def test_apply_gap_says_false_when_nothing_moved(self):
        """Bug: ``"all"`` said True whatever the respace did, and a scoped
        gap said True once it had asked ``move_shot``, though the shots
        already sat that far apart."""
        self.assertFalse(self.seq.apply_gap(5))
        self.assertFalse(self.seq.apply_gap(5, scope="start_end", shot_id=self.sid("B")))
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50))

    def test_an_unknown_option_is_refused(self):
        """Bug: each fell through to another behavior unsaid: an unknown
        scope moved nothing, an unknown edge padded nothing or trimmed both,
        and an unknown mode fit."""
        calls = (
            ("scope", lambda: self.seq.apply_gap(3, scope="both", shot_id=self.sid("B"))),
            ("edge", lambda: self.seq.add_shot_space(self.sid("A"), 5, edge="tail")),
            ("mode", lambda: self.seq.fit_shot_to_content(self.sid("A"), mode="shrink")),
            ("edge", lambda: self.seq.fit_shot_to_content(self.sid("A"), edge="start")),
        )
        for option, call in calls:
            with self.subTest(option=option):
                with self.assertRaisesRegex(ValueError, f"^{option} must be one of"):
                    call()
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50))

    def test_move_shot_ripples_downstream_both_ways(self):
        self.seq.move_shot(self.sid("B"), 20)
        self.assertBounds(("A", 1, 10), ("B", 20, 35), ("C", 40, 55))
        self.seq.move_shot(self.sid("B"), 17)
        self.assertBounds(("A", 1, 10), ("B", 17, 32), ("C", 37, 52))

    def test_slide_upstream_moves_the_shots_before(self):
        self.seq.slide_shot(self.sid("B"), 11, direction="upstream")
        self.assertBounds(("A", -3, 6), ("B", 11, 26), ("C", 35, 50))

    def test_slide_without_ripple_is_clamped_by_the_neighbour(self):
        self.seq.slide_shot(self.sid("B"), 2, direction=None)
        self.assertBounds(("A", 1, 10), ("B", 10, 25), ("C", 35, 50))

    def test_slide_to_a_fractional_frame_lands_on_the_grid(self):
        self.seq.slide_shot(self.sid("B"), 17.4, direction="downstream")
        self.assertBounds(("A", 1, 10), ("B", 17, 32), ("C", 37, 52))

    def test_set_shot_start(self):
        self.seq.set_shot_start(self.sid("B"), 18)
        self.assertBounds(("A", 1, 10), ("B", 18, 33), ("C", 38, 53))

    def test_set_shot_start_without_ripple(self):
        self.seq.set_shot_start(self.sid("B"), 17, ripple=False)
        self.assertBounds(("A", 1, 10), ("B", 17, 32), ("C", 35, 50))

    def test_resize_shot_tail_ripples_by_the_delta(self):
        self.seq.resize_shot(self.sid("A"), 1, 21)
        self.assertBounds(("A", 1, 21), ("B", 26, 41), ("C", 46, 61))

    def test_resize_shot_ripples_both_sides(self):
        self.seq.resize_shot(self.sid("B"), 13, 33)
        self.assertBounds(("A", -1, 8), ("B", 13, 33), ("C", 38, 53))

    def test_resize_bounds_grow_and_shrink_keep_the_gaps(self):
        self.seq.resize_shot_bounds(self.sid("B"), 13, 33)
        self.assertBounds(("A", -1, 8), ("B", 13, 33), ("C", 38, 53))

    def test_resize_bounds_shrink_pulls_neighbours_in(self):
        self.seq.resize_shot_bounds(self.sid("B"), 18, 25)
        self.assertBounds(("A", 4, 13), ("B", 18, 25), ("C", 30, 45))

    def test_resize_bounds_normalizes_an_inverted_range(self):
        self.seq.resize_shot_bounds(self.sid("B"), 30, 16)
        self.assertBounds(("A", 2, 11), ("B", 16, 30), ("C", 35, 50))

    def test_resize_object_grows_the_shot_and_ripples(self):
        self.seq.resize_object(self.sid("B"), "b", 15, 30, 15, 36)
        self.assertBounds(("A", 1, 10), ("B", 15, 36), ("C", 41, 56))

    def test_move_object_in_shot_grows_to_enclose_the_landing(self):
        self.seq.move_object_in_shot(self.sid("B"), "b", 15, 30, 25)
        self.assertBounds(("A", 1, 10), ("B", 15, 40), ("C", 45, 60))

    def test_missing_ids_raise(self):
        for call in (
            lambda: self.seq.slide_shot(999, 3),
            lambda: self.seq.resize_shot_bounds(999, 1, 2),
            lambda: self.seq.delete_shot(999),
            lambda: self.seq.add_shot_space(999, 2),
            lambda: self.seq.move_shot_to_position(999, 1),
            lambda: self.seq.swap_shots(999, self.sid("A")),
            lambda: self.seq.swap_shots(self.sid("A"), 999),
            lambda: self.seq.copy_shot_content(999, self.sid("A")),
            lambda: self.seq.copy_shot_content(self.sid("A"), 999),
            lambda: self.seq.fit_shot_to_content(999),
            lambda: self.seq.move_object_in_shot(999, "x", 1, 2, 3),
        ):
            with self.assertRaisesRegex(ValueError, "No shot with id 999"):
                call()


class TestTopology(_SequencerTest):
    def test_move_to_position(self):
        self.seq.move_shot_to_position(self.sid("C"), 1)  # at the default gap, 10
        self.assertBounds(("C", 1, 16), ("A", 26, 35), ("B", 45, 60))

    def test_swap_trades_places_whole_by_default(self):
        self.seq.swap_shots(self.sid("A"), self.sid("C"))  # the default gap, 10
        self.assertBounds(("C", 1, 16), ("B", 26, 41), ("A", 51, 60))
        self.assertEqual(self.seq.shot_by_name("A").objects, ["a"])

    def test_swap_retains_fields_in_place(self):
        store = self.seq.store
        a, c = self.sid("A"), self.sid("C")
        store.update_shot(a, description="intro", locked=True, metadata={"step": "1"})
        store.update_shot(c, description="outro", metadata={"step": "3"})
        self.seq.swap_shots(a, c, retain=("name", "description", "locked", "metadata"))
        # C's animation and members now play first, under the first place's
        # name, notes, lock and step; the shot ids travel with the animation.
        self.assertBounds(("A", 1, 16), ("B", 26, 41), ("C", 51, 60))
        first, last = self.seq.sorted_shots()[0], self.seq.sorted_shots()[-1]
        self.assertEqual((first.shot_id, first.objects), (c, ["c"]))
        self.assertEqual(
            (first.description, first.locked, first.metadata),
            ("intro", True, {"step": "1"}),
        )
        self.assertEqual(
            (last.description, last.locked, last.metadata),
            ("outro", False, {"step": "3"}),
        )

    def test_swap_keeps_the_system_member_tags_with_their_members(self):
        store = self.seq.store
        a, c = self.sid("A"), self.sid("C")
        store.add_system_members(a, ["a2"])
        store.update_shot(c, metadata={"step": "3"})
        self.seq.swap_shots(a, c, retain=("metadata",))
        meta_a = self.seq.shot_by_id(a).metadata
        self.assertEqual(meta_a.get("step"), "3")
        self.assertEqual(store.system_members(self.seq.shot_by_id(a)), {"a2"})
        self.assertNotIn(store.SYSTEM_MEMBERS, self.seq.shot_by_id(c).metadata)

    def test_swap_neighbours(self):
        self.seq.swap_shots(self.sid("B"), self.sid("A"), retain=("name",))
        self.assertBounds(("A", 1, 16), ("B", 26, 35), ("C", 45, 60))

    def test_swap_refuses_a_field_it_cannot_retain(self):
        with self.assertRaisesRegex(ValueError, "objects"):
            self.seq.swap_shots(self.sid("A"), self.sid("C"), retain=("objects",))
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50))

    def test_insert_after(self):
        # The store's default gap, 10 (maintainer 2026-10-11), after A.
        block = self.seq.insert_shot("N", 5, after_shot_id=self.sid("A"))
        self.assertEqual((block.name, block.start, block.end), ("N", 20, 25))
        self.assertBounds(("A", 1, 10), ("N", 20, 25), ("B", 30, 45), ("C", 50, 65))

    def test_insert_at_front(self):
        self.seq.insert_shot("N", 4, at_position=1, gap=2)
        self.assertBounds(("N", 1, 5), ("A", 7, 16), ("B", 21, 36), ("C", 41, 56))

    def test_insert_appends_by_default(self):
        self.seq.insert_shot("N", 6)  # the default gap, 10, after C
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50), ("N", 60, 66))

    def test_new_shot_takes_the_next_name_and_the_initial_length(self):
        self.seq.store.initial_shot_length = 20
        block = self.seq.new_shot(after_shot_id=self.sid("A"))
        self.assertEqual((block.name, block.objects), ("Shot_4", []))
        self.assertBounds(  # the default gap, 10, after A
            ("A", 1, 10), ("Shot_4", 20, 40), ("B", 45, 60), ("C", 65, 80)
        )

    def test_insert_moves_the_shots_after_it_by_position(self):
        """A zero-length shot on the next shot's start frame stays before the
        shot inserted after it.

        Bug: the push took every shot starting at the next shot's frame, so
        Z moved past N: A, N, Z, B.
        Fixed: 2026-10-12
        """
        store = self.seq.store
        for name in "BC":
            store.remove_shot(self.sid(name))
        store.define_shot("Z", 15, 15)
        store.define_shot("B", 15, 30)
        self.seq.insert_shot("N", 5, after_shot_id=self.sid("Z"))
        self.assertBounds(("A", 1, 10), ("Z", 15, 15), ("N", 25, 30), ("B", 30, 45))

    def test_overlapping_shots_sharing_a_start_move_together(self):
        """Two overlapping shots on one start frame move together, the shot
        before the insert with its keys, as the frame rule always moved them.

        Bug: moved by position, B1 stayed while its keys -- in the window B2
        owns, B1's own one empty -- went with B2: keys left their shot.
        Fixed: 2026-10-13
        """
        store = self.seq.store
        for name in "BC":
            store.remove_shot(self.sid(name))
        store.define_shot("B1", 15, 30)
        store.define_shot("B2", 15, 40)
        moved = []

        def apply_plan(plan, retime_gaps=False):
            moved.extend(sid for sid in plan.sequence)
            ShotSequencer._apply_plan(self.seq, plan, retime_gaps)

        self.seq._apply_plan = apply_plan
        self.seq.insert_shot("N", 5, after_shot_id=self.sid("B1"))
        self.assertIn(self.sid("B1"), moved, "B1 and its keys move")
        self.assertBounds(("A", 1, 10), ("B1", 30, 45), ("B2", 30, 55), ("N", 40, 45))

    def test_insert_placement_is_where_insert_shot_puts_it(self):
        """The one placement rule, read before anything moves: the new
        shot's bounds and how far the shots from its position on move."""
        self.assertEqual(self.seq.insert_placement(1, 5), (20, 25, 15, (1, 2)))
        self.assertEqual(self.seq.insert_placement(0, 4, gap=2), (1, 5, 6, (0, 1, 2)))
        self.assertEqual(self.seq.insert_placement(3, 6), (60, 66, 0.0, ()))
        # A timeline as a plan has it: rows moved by a planned ripple.
        c = self.seq.shot_by_name("C")
        line = [(1, 10, None), (100, 115, c)]
        self.assertEqual(
            self.seq.insert_placement(2, 6, line=line), (125, 131, 0.0, ())
        )
        # A start the caller knows (content the store does not hold).
        self.assertEqual(
            self.seq.insert_placement(1, 5, start=12), (12, 17, 15, (1, 2))
        )

    def test_insert_at_a_start_the_caller_knows(self):
        """``start`` places the new shot where the caller says; the shots
        after it still move by its length plus the gap."""
        self.seq.insert_shot("N", 5, after_shot_id=self.sid("A"), start=12)
        self.assertBounds(("A", 1, 10), ("N", 12, 17), ("B", 30, 45), ("C", 50, 65))
        self.seq.insert_shot("T", 6, start=90)  # appended: nothing moves
        self.assertEqual(self.bounds()[-1], ("T", 90, 96))

    def test_insert_refuses_a_taken_name_before_anything_moves(self):
        with self.assertRaisesRegex(ValueError, "another shot is named 'B'"):
            self.seq.insert_shot("B", 6, after_shot_id=self.sid("A"))
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50))

    def test_delete_closes_the_vacated_span(self):
        result = self.seq.delete_shot(self.sid("B"))
        self.assertEqual(result, {"curves_cut": 0, "closed": 20.0, "name": "B"})
        self.assertBounds(("A", 1, 10), ("C", 15, 30))

    def test_delete_can_leave_the_hole(self):
        result = self.seq.delete_shot(self.sid("B"), close_gap=False)
        self.assertEqual(result["closed"], 0.0)
        self.assertBounds(("A", 1, 10), ("C", 35, 50))

    def test_delete_last_closes_nothing(self):
        self.assertEqual(self.seq.delete_shot(self.sid("C"))["closed"], 0.0)
        self.assertBounds(("A", 1, 10), ("B", 15, 30))

    def test_merge_keeps_the_earliest_and_unions(self):
        self.seq.shot_by_name("A").description = "one"
        self.seq.shot_by_name("B").description = "two"
        merged = self.seq.merge_shots([self.sid("B"), self.sid("A")])
        self.assertEqual((merged.name, merged.start, merged.end), ("A", 1, 30))
        self.assertEqual(merged.objects, ["a", "b"])
        self.assertEqual(merged.description, "one / two")
        self.assertBounds(("A", 1, 30), ("C", 35, 50))

    def test_merge_can_rename(self):
        merged = self.seq.merge_shots([self.sid("B"), self.sid("C")], name="BC")
        self.assertEqual((merged.name, merged.start, merged.end), ("BC", 15, 50))

    def test_merge_needs_two_shots(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            self.seq.merge_shots([self.sid("A"), 999])

    def test_a_repeated_id_is_one_shot(self):
        """Bug: each repeat was a shot to fold in, so the keeper removed
        itself: ``[A, A]`` deleted A and returned ``None``, ``[A, A, B]``
        deleted both."""
        with self.assertRaisesRegex(ValueError, "at least two"):
            self.seq.merge_shots([self.sid("A"), self.sid("A")])
        merged = self.seq.merge_shots([self.sid("A"), self.sid("A"), self.sid("B")])
        self.assertEqual((merged.name, merged.start, merged.end), ("A", 1, 30))
        self.assertBounds(("A", 1, 30), ("C", 35, 50))

    def test_a_merge_over_a_shot_left_out_is_refused(self):
        """Bug: merging A and C grew A over B, two shots claiming one span."""
        with self.assertRaisesRegex(ValueError, "'B' lies between"):
            self.seq.merge_shots([self.sid("A"), self.sid("C")])
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50))

    def test_split(self):
        tail = self.seq.split_shot(self.sid("B"), 20)
        self.assertEqual((tail.name, tail.start, tail.end), ("B_2", 20, 30))
        self.assertEqual(tail.objects, ["b"])
        self.assertBounds(("A", 1, 10), ("B", 15, 20), ("B_2", 20, 30), ("C", 35, 50))

    def test_a_split_names_its_tail_the_next_of_its_family(self):
        """Bug: a split named its tail ``<name>_2``, made unique, so a tail
        split again, or its head split a second time, was ``B_2_2``
        (scripts-a6's review of the demo, 2026-11-28). A tail is its family's
        next, ``<root>_<n>`` from 2: the root the shot's name, less the
        ``_<n>`` a split gave it while that root still names a shot or the
        step it links to. A name of its own keeps its number (``SH_2``)."""
        tail = self.seq.split_shot(self.sid("B"), 20)
        self.assertEqual(self.seq.split_shot(self.sid("B"), 17).name, "B_3")
        self.assertEqual(self.seq.split_shot(tail.shot_id, 25).name, "B_4")
        self.seq.store.update_shot(self.sid("C"), name="SH_2")
        self.assertEqual(self.seq.split_shot(self.sid("SH_2"), 40).name, "SH_2_2")

    def test_split_with_a_gap_ripples_the_tail(self):
        self.seq.split_shot(self.sid("B"), 22, name="B2", gap=4)
        self.assertBounds(("A", 1, 10), ("B", 15, 22), ("B2", 26, 34), ("C", 39, 54))

    def test_split_on_a_bound_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not inside B"):
            self.seq.split_shot(self.sid("B"), 15)

    def test_a_negative_split_gap_is_refused(self):
        """Bug: the tail rippled back over the head, B [15, 22] and B2
        [18, 26] claiming the same frames."""
        with self.assertRaisesRegex(ValueError, "gap"):
            self.seq.split_shot(self.sid("B"), 22, name="B2", gap=-4)
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50))

    def test_split_refuses_a_taken_tail_name_before_trimming(self):
        with self.assertRaises(ValueError):
            self.seq.split_shot(self.sid("B"), 20, name="C")
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50))

    def test_a_split_links_the_tail_to_its_heads_step(self):
        """Bug: the tail got a name and a description and nothing relating
        it to its head's step (2026-10-11). The split writes a non-binding
        link (``ShotStore.STEP_LINK``), never the head's binding: a step has
        one shot. The export ships no section (2026-10-20, no reader read
        it): the link is the store's (``ShotStore.step_links``)."""
        b = self.sid("B")
        self.seq.store.update_shot(b, metadata={"step": "B01", "section": "B"})
        tail = self.seq.split_shot(b, 20, name="B01_2")
        self.assertEqual(tail.metadata, {ShotStore.STEP_LINK: "B01"})
        self.assertEqual(self.seq.store.shot_by_id(b).metadata["step"], "B01")
        again = self.seq.split_shot(tail.shot_id, 25)  # a tail split again
        self.assertEqual(again.metadata, {ShotStore.STEP_LINK: "B01"})
        store = self.seq.store
        self.assertEqual(
            {store.shot_by_id(i).name: step for i, step in store.step_links().items()},
            {"B01_2": "B01", "B01_3": "B01"},  # its step's family (the head is B)
        )
        clips = store.to_export_view()[SceneRecords.SHOTS.key]["shots"]
        self.assertFalse([c for c in clips if "section" in c])
        self.assertEqual(self.seq.split_shot(self.sid("A"), 5).metadata, {})


class TestSpacing(_SequencerTest):
    def test_add_trailing_space(self):
        self.assertEqual(
            self.seq.add_shot_space(self.sid("A"), 5, edge="trailing"), (0.0, 5.0)
        )
        self.assertBounds(("A", 1, 15), ("B", 20, 35), ("C", 40, 55))

    def test_add_leading_space_holds_the_start(self):
        self.assertEqual(
            self.seq.add_shot_space(self.sid("A"), 3, edge="leading"), (0.0, 3.0)
        )
        self.assertBounds(("A", 1, 13), ("B", 18, 33), ("C", 38, 53))

    def test_add_space_both(self):
        self.assertEqual(
            self.seq.add_shot_space(self.sid("B"), 2, edge="both"), (0.0, 4.0)
        )
        self.assertBounds(("A", 1, 10), ("B", 15, 34), ("C", 39, 54))

    def test_removing_head_room_of_an_empty_shot_is_a_no_op(self):
        self.assertEqual(
            self.seq.add_shot_space(self.sid("B"), -3, edge="leading"), (0.0, 0.0)
        )
        self.assertEqual(self.seq.add_shot_space(self.sid("B"), 0), (0.0, 0.0))
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50))

    def test_removing_tail_room_of_an_empty_shot_shrinks_it(self):
        """Nothing is left behind a shrinking end, so its whole span is room."""
        self.assertEqual(
            self.seq.add_shot_space(self.sid("A"), -4, edge="trailing"), (0.0, -4.0)
        )
        self.assertBounds(("A", 1, 6), ("B", 11, 26), ("C", 31, 46))

    def test_respace(self):
        self.seq.respace(gap=2, start_frame=5)
        self.assertBounds(("A", 5, 14), ("B", 16, 31), ("C", 33, 48))

    def test_respace_honours_a_locked_gap(self):
        self.seq.store.lock_gap(self.sid("A"), self.sid("B"))
        self.seq.respace(gap=1, start_frame=1)
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 31, 46))

    def test_fit_trim_extend_without_content_do_nothing(self):
        b = self.sid("B")
        self.assertEqual(self.seq.fit_shot_to_content(b), (0.0, 0.0))
        self.assertEqual(self.seq.trim_shot_to_content(b), (0.0, 0.0))
        self.assertEqual(self.seq.extend_shot_to_fit(b), (0.0, 0.0))
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50))


class TestPureQueries(_SequencerTest):
    def test_sequence_separation_is_one_frame_past_the_gap(self):
        self.assertEqual(self.seq.sequence_separation(), 11.0)  # default gap 10
        self.seq.store.gap = 0
        self.assertEqual(self.seq.sequence_separation(), 1.0)
        self.seq.store.gap = 4
        self.assertEqual(self.seq.sequence_separation(), 5.0)

    def test_envelopes(self):
        self.assertEqual(
            [self.seq._shot_envelope(self.sid(n)) for n in "ABC"],
            [
                (1.0, 15.0, False, False),
                (15.0, 35.0, False, False),
                (35.0, 1e9, False, False),
            ],
        )
        self.assertIsNone(self.seq._shot_envelope(999))

    def test_source_shot_by_range(self):
        self.assertEqual(
            self.seq.source_shot_id({"start": 16, "end": 20}), self.sid("B")
        )
        self.assertIsNone(self.seq.source_shot_id({"start": 11, "end": 12}))

    def test_point_segment_is_a_marker(self):
        seg = ShotSequencer._point_segment("x", 4.0)
        self.assertEqual((seg["start"], seg["end"], seg["duration"]), (4.0, 4.0, 0.0))
        self.assertTrue(seg["marker"] and seg["is_stepped"])

    def test_round_trip_builds_the_store_class(self):
        self.seq.set_object_hidden("a", True)
        again = ShotSequencer.from_dict(self.seq.to_dict())
        self.assertIs(type(again.store), ShotSequencer.STORE_CLASS)
        self.assertEqual(
            [(s.name, s.start, s.end) for s in again.sorted_shots()], self.bounds()
        )
        self.assertTrue(again.is_object_hidden("a"))

    def test_reconcile_without_a_scene(self):
        self.assertEqual(
            self.seq.reconcile_system_edits(),
            {"keys_moved": 0, "keys_removed": 0, "holds": 0},
        )

    def test_reconcile_forgets_behavior_claims_on_a_deleted_curve(self):
        """A curve holding only behavior keys (a highlight, a fade) was swept
        by neither the gap-hold nor the boundary pass, so its claims outlived
        it -- a production scene held 399 on 24 curves the scene no longer
        had -- and a key later set on a curve of that name at a claimed frame
        read as the tool's.  Renamed claims are followed first."""

        class _Scene(ShotSequencer):
            live = {"lid_highlight"}
            followed = []

            def _curve_for_key(self, key):
                return key if key in self.live else None

            def _follow_unresolved_claims(self, curves):
                self.followed.append(sorted(curves))
                return False

        seq = _Scene()
        led = seq.ledger
        led.record_authored("lid_highlight", 10, 0, "highlight", "lid")
        led.record_authored("gone_highlight", 10, 0, "highlight", "gone")

        seq.reconcile_system_edits()

        self.assertEqual(led.authored(), [("lid_highlight", 10.0)])
        self.assertEqual(seq.followed, [["gone_highlight", "lid_highlight"]])

    def test_define_shot_discovers_members_through_the_hook(self):
        shot = self.seq.define_shot("D", 60, 70)
        self.assertEqual(shot.objects, [])

    def test_detect_next_prefers_a_candidate_after_every_shot(self):
        cands = [
            {"name": "x", "start": 5, "end": 9, "objects": []},
            {"name": "y", "start": 52, "end": 60, "objects": []},
        ]
        self.seq.detect_shots = lambda **kw: cands
        self.assertEqual(self.seq.detect_next_shot()["name"], "y")

    def test_detect_next_falls_back_to_a_non_overlapping_candidate(self):
        cands = [
            {"name": "x", "start": 5, "end": 9, "objects": []},
            {"name": "y", "start": 31, "end": 33, "objects": []},
            {"name": "z", "start": 40, "end": 45, "objects": []},
        ]
        self.seq.detect_shots = lambda **kw: cands
        self.assertEqual(self.seq.detect_next_shot()["name"], "y")

    def test_detect_next_without_detection(self):
        self.assertIsNone(self.seq.detect_next_shot())


# ---------------------------------------------------------------- hook contract


class _SceneStore(ShotStore):
    """A store subclass, to prove ``STORE_CLASS`` is what gets built."""


class _Recording(ShotSequencer):
    """Scene present; every hook records its call."""

    STORE_CLASS = _SceneStore

    def __init__(self, *a, **kw):
        self.calls = []
        self.segments = {}
        self.times = []
        self.scans = []  # what each seam scan reads, in turn (the last repeats)
        self.pin_results = []  # what each pin call reports, in turn (then 0)
        super().__init__(*a, **kw)

    def _scene_available(self):
        return True

    class _Batch:
        def __init__(self, calls):
            self.calls = calls

        def __enter__(self):
            self.calls.append(("batch", "enter"))

        def __exit__(self, *exc):
            self.calls.append(("batch", "exit"))

    def _content_batch(self):
        return self._Batch(self.calls)

    def _apply_plan(self, plan, retime_gaps=False):
        self.calls.append(("apply_plan", retime_gaps))
        super()._apply_plan(plan, retime_gaps)

    def _reconcile_boundaries(self, plan):
        self.calls.append(("reconcile_boundaries",))
        return lambda: self.calls.append(("finish",))

    def _move_content_keys(
        self, objects, lo, hi, delta, lo_open=False, hi_closed=False
    ):
        self.calls.append(("move_content", list(objects), lo, hi, delta))

    def _keyed_transform_times(self):
        return {"stray": [1.0]}

    def _move_audio_sequence(self, seq, delta):
        self.calls.append(("move_audio", seq["obj"], delta))

    def move_attribute_keys(self, obj, attr, delta, times=None, window=None):
        self.calls.append(("move_attr", obj, attr, delta, window))
        return 0

    def copy_attribute_keys(self, obj, attr, delta, times=None, window=None, sent=None):
        self.calls.append(("copy_attr", obj, attr, delta, window))
        return 1

    def collect_object_segments(self, shot_id, **kwargs):
        return list(self.segments.get(shot_id, []))

    def _animator_times_in(self, obj, attr, window):
        self.calls.append(("animator_times", obj, attr, window))
        return [t for t in self.times if window[0] <= t <= window[1]]

    def _object_key_probe(self, obj):
        self.calls.append(("probe", obj))
        return lambda frame: False

    def _gap_hold_seams(self):
        self.calls.append(("seams",))
        if len(self.scans) > 1:
            return self.scans.pop(0)
        return dict(self.scans[0]) if self.scans else {"s": []}

    def _pin_bound_keys(self, pins):
        self.calls.append(("pin", pins))
        return self.pin_results.pop(0) if self.pin_results else 0

    def _release_gap_holds(self, seams):
        self.calls.append(("release", seams))
        return 0

    def _apply_gap_holds(self, seams):
        self.calls.append(("hold", seams))
        return 0

    def _reconcile_boundary_keys(self, bounds=None, follow=True):
        """Every claim stands: there are no keys here to look one up among."""
        return 0, 0


class _ContentScene(_Recording):
    """Each shot's content: its motion (``segments``) and its first and last
    animator key inside its span (``keys``, a hold's head and tail included)."""

    def __init__(self, *a, **kw):
        self.keys = {}
        self.gaps_keyed = False
        super().__init__(*a, **kw)

    def _key_extent(self, shot, probe_outside, reach=None):
        first, last = self.keys.get(shot.shot_id, (None, None))
        return first, last, None, None, []

    def _gaps_keyed(self, windows):
        return [self.gaps_keyed] * len(windows)

    def _retime_closing_gaps(self, retimes):
        self.calls.append(("retime_gaps", [(r.lo, r.hi, r.new_width) for r in retimes]))
        return len(retimes)


class TestRemovingRoomStopsAtTheContent(_SequencerTest):
    """A negative pad takes back only EMPTY room, read as the trim reads
    content: the sequences a shot plays and its keys inside its span.

    Bug: the tail was not clamped at all.  B [15, 30] with keys to 25, asked
    for 10 frames back, ended at 20 with its keys still to 25, and C was
    pulled back onto them.  The head read the motion alone, so a held key
    before the motion counted as room."""

    SEQUENCER = _ContentScene

    def content(self, name, motion, keys):
        sid = self.sid(name)
        start, end = motion
        self.seq.segments[sid] = [{"obj": name.lower(), "start": start, "end": end}]
        self.seq.keys[sid] = keys

    def test_a_tail_removal_stops_at_the_last_key(self):
        self.content("B", (15, 25), (15, 25))
        self.assertEqual(
            self.seq.add_shot_space(self.sid("B"), -10, edge="trailing"), (0.0, -5.0)
        )
        self.assertBounds(("A", 1, 10), ("B", 15, 25), ("C", 30, 45))

    def test_a_tail_removal_keeps_a_held_tail(self):
        """The motion ends at 22; the hold's last key at 27 is still content."""
        self.content("B", (15, 22), (15, 27))
        self.assertEqual(
            self.seq.add_shot_space(self.sid("B"), -10, edge="trailing"), (0.0, -3.0)
        )
        self.assertBounds(("A", 1, 10), ("B", 15, 27), ("C", 32, 47))

    def test_a_head_removal_keeps_a_held_head(self):
        """The motion starts at 22; the hold's first key at 18 is content."""
        self.content("B", (22, 30), (18, 30))
        self.assertEqual(
            self.seq.add_shot_space(self.sid("B"), -10, edge="leading"), (0.0, -3.0)
        )
        self.assertBounds(("A", 1, 10), ("B", 15, 27), ("C", 32, 47))

    def test_content_end_reads_the_same_content(self):
        self.content("B", (15, 22), (15, 27.4))
        self.assertEqual(self.seq.content_end(self.sid("B")), 28)

    def test_a_head_removal_leaves_the_keyed_gap_before_it(self):
        """B's start stays, so the gap before it is not closing: A [1, 10]'s
        keys in the gap [10, 15] are neither retimed nor in the way.
        Changed: 2026-12-23 -- the removal was a slide, held a frame short of
        A, and took back 4 of the 10 frames."""
        self.content("B", (25, 30), (25, 30))
        self.seq.gaps_keyed = True
        self.assertEqual(
            self.seq.add_shot_space(self.sid("B"), -10, edge="leading"), (0.0, -10.0)
        )
        self.assertBounds(("A", 1, 10), ("B", 15, 20), ("C", 25, 40))
        self.assertNotIn("retime_gaps", [c[0] for c in self.seq.calls])

    def test_a_flush_shot_reclaims_its_head_room(self):
        """Bug: B's start never moves, yet the slide behind the removal
        stopped at the shot before: flush on A, B reclaimed none of its ten
        frames."""
        self.seq.set_shot_edge(self.sid("A"), new_end=15)  # A [1, 15], flush
        self.content("B", (25, 30), (25, 30))
        self.assertEqual(
            self.seq.add_shot_space(self.sid("B"), -10, edge="leading"), (0.0, -10.0)
        )
        self.assertBounds(("A", 1, 15), ("B", 15, 20), ("C", 25, 40))

    def test_both_ends_give_back_their_own_room(self):
        """Five frames at the head, two at the tail, each edge's own."""
        self.content("B", (20, 28), (20, 28))
        self.assertEqual(
            self.seq.add_shot_space(self.sid("B"), -10, edge="both"), (0.0, -7.0)
        )
        self.assertBounds(("A", 1, 10), ("B", 15, 23), ("C", 28, 43))


class _Curve(NamedTuple):
    """One object's curve as the hooks take it."""

    keys: dict  # {frame: value}: the scene's own, so a write lands in it
    wave: float


class _Held(float):
    """The value of a key its curve holds up to the next."""


class _KeyedScene(ShotSequencer):
    """A scene in memory: one curve per object (``{object: {frame: value}}``),
    linear between its keys (held, for one of ``stepped``; bulging by its height
    in ``waves``) and held outside them, moved by the real plans.

    It fills the hooks that read and write keys and no other, so every rule
    about them is the sequencer's own."""

    TOL = 1e-3

    def __init__(self, *a, **kw):
        self.curves = {}
        self.stepped = ()
        self.waves = {}
        super().__init__(*a, **kw)

    def play(self, obj, t):
        curve = self.curves[obj]
        times = sorted(curve)
        a = max((k for k in times if k <= t), default=times[0])
        b = min((k for k in times if k >= t), default=times[-1])
        if b <= a:  # on a key, or past either end
            return float(curve[b if t < times[0] else a])
        if obj in self.stepped or isinstance(curve[a], _Held):
            return float(curve[a])
        u = (t - a) / (b - a)
        wave = self.waves.get(obj, 0.0) * 4 * u * (1 - u)
        return curve[a] + (curve[b] - curve[a]) * u + wave

    def rests(self, obj, t):
        """A hold, or two keys on one level."""
        curve = self.curves[obj]
        sides = [k for k in curve if k < t], [k for k in curve if k > t]
        level = all(sides) and curve[max(sides[0])] == curve[min(sides[1])]
        return level or self.holds(obj, t)

    def holds(self, obj, t):
        before = [k for k in self.curves[obj] if k < t]
        return bool(before) and isinstance(self.curves[obj][max(before)], _Held)

    def _scene_available(self):
        return True

    def _keyed_transform_times(self):
        return {obj: sorted(curve) for obj, curve in self.curves.items() if curve}

    def _curve_for_key(self, key):
        if key not in self.curves:
            return None
        return _Curve(self.curves[key], self.waves.get(key, 0.0))

    def _keyed_curves(self, objects):
        return [(o, c) for o in objects if (c := self._curve_for_key(o)) and c.keys]

    def _object_curves(self, obj, attr=None):
        return self._keyed_curves([obj])

    _content_curves = _object_curves

    def _object_key_times(self, obj, window=None):
        return [t for _k, c in self._object_curves(obj) for t in self._key_times(c, window)]

    @staticmethod
    def _key_times(curve, window=None):
        lo, hi = window or (-math.inf, math.inf)
        return [t for t in sorted(curve.keys) if lo <= t <= hi]

    @classmethod
    def _key_values(cls, curve, lo, hi):
        return [curve.keys[t] for t in cls._key_times(curve, (lo, hi))]

    @classmethod
    def _key_shapes(cls, curve, lo, hi):
        half = "set" if curve.wave else "level"
        return [(not curve.wave, half, half) for _t in cls._key_times(curve, (lo, hi))]

    @staticmethod
    def _holds_past(curve, last):
        return True

    @classmethod
    def _curve_moves_in(cls, curve, lo, hi):
        return len(set(cls._key_values(curve, lo, hi))) > 1

    @classmethod
    def _cut_keys(cls, curve, lo, hi):
        gone = cls._key_times(curve, (lo, hi))
        for t in gone:
            del curve.keys[t]
        return bool(gone)

    @classmethod
    def _commit_curve_move(
        cls, curve, times, delta, eps=1e-3, ledger=None, ledger_key=None
    ):
        found = [cls._key_time_at(curve, t, eps) for t in times]
        run = {t + delta: curve.keys.pop(t) for t in found}
        for t in run:  # one that lands on a key replaces it
            if cls._cut_keys(curve, t - eps, t + eps) and ledger is not None:
                ledger.release(ledger_key, t)
        curve.keys.update(run)
        if ledger is not None:
            ledger.remap(ledger_key, [(t, t + delta) for t in found])
        return True

    @classmethod
    def recreate_curve_keys(cls, curve, pairs, eps=1e-3, ledger=None, ledger_key=None):
        run = {new: curve.keys.pop(old) for old, new in pairs}
        curve.keys.update(run)
        ledger.remap(ledger_key, pairs)
        return True

    def _retime_closing_gaps(self, retimes):
        done = 0
        for gap in retimes:
            for key, curve in self._keyed_curves(self._content_objects()):
                times = [t for t in self._key_times(curve) if gap.lo < t < gap.hi]
                pairs = [(t, gap.lo + (t - gap.lo) * gap.scale) for t in times]
                self.recreate_curve_keys(curve, pairs, ledger=self.ledger, ledger_key=key)
                done += bool(pairs)
        return done

    def _copy_keys(self, key, curve, times, delta):
        run = {t + delta: curve.keys[t] for t in times}
        self._cut_keys(curve, min(run) - self.TOL, max(run) + self.TOL)
        curve.keys.update(run)
        return len(run)

    def _insert_pins(self, wanted):
        done = []
        for key, curve, frames in wanted:
            for t in frames:
                keyed = sorted(curve.keys)
                if t in keyed or not keyed[0] < t < keyed[-1]:
                    continue
                after = next(k for k in keyed if k > t)
                if self.play(key, t) != curve.keys[after] or curve.wave:
                    curve.keys[t] = self.play(key, t)
                    done.append((key, t))
        return done, 0

    @classmethod
    def _key_held_pose(cls, curve, frame, edge, times):
        curve.keys[frame] = curve.keys[max((t for t in times if t < frame), default=times[0])]
        return True

    def _curves_keyed_in(self, objects, window):
        return [
            (obj, times, lambda t, o=obj: self.play(o, t))
            for obj in objects
            if (times := self._animator_times_in(obj, None, window))
        ]

    def _motion_segments(self, nodes, shot, ignore, motion_rate, ignore_holds):
        """Each run between two keys that changes value, cut to the shot (the
        hosts' ``SegmentKeys``): a held one from its first key too, unless
        that key is outside."""
        out = []
        for obj in nodes:
            curve = self.curves[obj]
            keyed = sorted(curve)
            for a, b in zip(keyed, keyed[1:]):
                if curve[a] == curve[b] or b < shot.start or a > shot.end:
                    continue
                if obj in self.stepped and a < shot.start:
                    a = b
                start, end = max(a, shot.start), min(b, shot.end)
                out.append({"obj": obj, "start": start, "end": end})
        return out

    def _plays(self, curve, frames):
        obj = next(o for o, keys in self.curves.items() if keys is curve.keys)
        return [self.play(obj, t) for t in frames]

    def _pin_bound_poses(
        self, objects, window, pins, attr=None, crossing=False, cut=False, moving=False
    ):
        lo, hi = window
        for obj in objects:
            times = sorted(self.curves[obj])
            if moving and self._plays_one_pose(self._curve_for_key(obj), times):
                continue
            if not any(lo <= t <= hi for t in times) and not (
                crossing and times[0] < lo and times[-1] > hi
            ):
                continue
            for frame, shot_id, edge in pins:
                if edge == "end" and self.rests(obj, frame) and not (cut or moving):
                    continue  # it plays that pose without a key
                if frame not in self.curves[obj]:
                    self.curves[obj][frame] = self.play(obj, frame)
                    self.ledger.record_key(obj, frame, shot_id, edge, stays=True)
        return 0

    def _apply_plan(self, plan, retime_gaps=False):
        conflicts, _merges = self._pose_collisions(plan)
        if conflicts:  # as the hosts' ``_reconcile_boundaries`` does
            raise ShotBoundaryConflict(conflicts)

        def move(objects, lo, hi, delta, over=False, lo_open=False, hi_closed=False):
            lo += self.TOL if lo_open else -self.TOL
            hi += self.TOL if hi_closed else -self.TOL
            for obj in objects:
                curve = self.curves[obj]
                run = {t: curve.pop(t) for t in list(curve) if lo <= t <= hi}
                curve.update({t + delta: v for t, v in run.items()})
                self.ledger.remap(obj, [(t, t + delta) for t in run])

        def shift(lo, hi, delta, lo_open=False):
            for name, t in self.sounds.items():
                if (lo < t if lo_open else lo <= t) and t < hi:
                    self.sounds[name] = t + delta

        ShotApply.apply(
            plan,
            self.store,
            move_keys=move,
            shift_audio=shift,
            objects_for=lambda _sid: list(self.curves),
        )

    sounds = {}  # {name: the frame it starts on}

    def _audio_events(self):
        return {name: [(t, None)] for name, t in self.sounds.items()}

    def _move_audio_sequence(self, seq, delta):
        self.sounds[seq["obj"]] += delta


class _GapsHeldScene(_KeyedScene):
    """Its gaps are held, as a host holds them."""

    def _apply_gap_holds(self, seams):
        for key, times in seams.items():
            for t in times:
                value = self.curves[key][t]
                if not isinstance(value, _Held):
                    self.ledger.record_step(key, t, "auto", "auto", value)
                    self.curves[key][t] = _Held(value)
        return 0

    def _is_gap_hold(self, curve, t, claim):
        return isinstance(curve.keys[t], _Held)

    def _take_back_hold(self, curve, t, claim):
        curve.keys[t] = float(curve.keys[t])


class _LockedScene(_KeyedScene):
    """Its keys neither move nor go."""

    @staticmethod
    def _open_curves(curves):
        return []

    @classmethod
    def _cut_keys(cls, curve, lo, hi):
        return False

    @classmethod
    def _commit_curve_move(cls, curve, times, delta, **claims):
        """Nothing moved, so no claim does."""
        return False


class TestARefusedDelete(_SequencerTest):
    """A delete that would land the next shot on a pose that stays is refused
    before it writes: A [0, 20], B [40, 60], C [80, 100], ``rig`` in all three
    and ``cam`` in none.

    Bug (2026-12-26): the ripple was refused after B's keys were cut, so B and
    its keys were gone until an undo."""

    SEQUENCER = _KeyedScene

    def scene(self, sequencer=_KeyedScene, **curves):
        self.seq = sequencer()
        rig = {0.0: 0.0, 20.0: 1.0, 40.0: 3.0, 60.0: 4.0, 80.0: 9.0, 100.0: 2.0}
        self.seq.curves = {"rig": rig, **curves}
        for name, start, end in (("A", 0, 20), ("B", 40, 60), ("C", 80, 100)):
            self.seq.define_shot(name, start, end, objects=["rig"])

    def state(self):
        seq = self.seq
        return copy.deepcopy((seq.store.snapshot_bounds(), seq.curves, seq.ledger.to_dict()))

    def assertRefused(self, label, **how):
        was = self.state()
        with self.assertRaises(ShotBoundaryConflict) as said:
            self.seq.delete_shot(self.sid("B"), **how)
        self.assertEqual(self.state(), was)
        self.assertEqual({c[0] for c in said.exception.conflicts}, {label})

    def test_a_key_the_shot_does_not_own_is_in_the_way(self):
        self.scene(cam={40.0: 3.0, 80.0: 9.0})
        self.assertRefused("cam")

    def test_a_pose_the_next_shot_only_holds_meets_it_too(self):
        """C plays ``cam``'s last 9, and the delete keys that on C's start."""
        self.scene(cam={30.0: 0.0, 40.0: 3.0, 60.0: 9.0})
        self.assertRefused("cam")

    def test_a_curve_that_keeps_its_keys_is_known_before_the_cut(self):
        self.scene(_LockedScene)
        self.assertRefused("rig")

    def test_a_delete_that_keeps_the_keys_cuts_no_sample_of_its_own(self):
        self.scene(cam={10.0: 5.0, 40.0: 5.0, 60.0: 5.0})
        self.seq.ledger.record_key("cam", 40.0, self.sid("B"), "start")
        self.assertRefused("rig", delete_contents=False)

    def test_the_shots_own_empty_sample_is_in_no_ones_way(self):
        self.scene(cam={10.0: 5.0, 40.0: 5.0, 60.0: 5.0, 80.0: 9.0})
        self.seq.ledger.record_key("cam", 40.0, self.sid("B"), "start")
        self.seq.delete_shot(self.sid("B"))
        self.assertBounds(("A", 0, 20), ("C", 40, 60))
        self.assertEqual(self.seq.curves["cam"][40.0], 9.0)

    def test_the_plan_leaves_the_shots_in_their_order(self):
        self.scene()
        ids = [s.shot_id for s in self.seq.store.shots]
        shots = self.seq.sorted_shots()
        self.seq._plan_delete(shots[1], shots[2], True)
        self.assertEqual([s.shot_id for s in self.seq.store.shots], ids)


class _HeldScene(_KeyedScene):
    """One object's keys are on a layer the DCC keeps as it is (``held``)."""

    held = ""

    def _half_held(self, lo, hi, obj=None, attr=None):
        there = self.held and obj in (None, self.held)
        keyed = there and any(lo <= t <= hi for t in self.curves[self.held])
        return f"Nothing was changed: {self.held} is locked" if keyed else ""

    def _insert_pins(self, wanted):
        return super()._insert_pins([w for w in wanted if w[0] != self.held])

    def _pin_bound_poses(self, objects, *args, **kwargs):
        return super()._pin_bound_poses(
            [o for o in objects if o != self.held], *args, **kwargs
        )

    def scale_shot_keys(self, old_start, old_end, new_start, new_end):
        for obj in self.curves:
            self.scale_object_keys(obj, old_start, old_end, new_start, new_end)

    def scale_object_keys(self, obj, old_start, old_end, new_start, new_end):
        ratio = (new_end - new_start) / ((old_end - old_start) or 1.0)
        keys = self.curves[obj]
        run = {t: keys.pop(t) for t in list(keys) if old_start <= t <= old_end}
        keys.update({new_start + (t - old_start) * ratio: v for t, v in run.items()})


class TestAnEditIsWholeOrNotAtAll(_SequencerTest):
    """Every public edit, over a scene where some keys must stay: it leaves the
    scene as it was and says why, or needs none of those keys.

    Bug (2026-12-26, twice): the question was asked edit by edit. A split with a
    gap, a clip dragged past its shot, a slide, a Move to Shot refused after they
    had written, saying nothing was changed.

    The edits are the class's public methods, called with values drawn by the
    name of each parameter: a new one is walked with no line added here."""

    ROUNDS = 40
    SHOTS = (("A", 0.0, 20.0), ("B", 25.0, 45.0), ("C", 50.0, 70.0))
    HELD = {
        "in every shot": (0, 12, 22, 32, 45, 47, 60, 75),
        "in the first": (2, 12),
        "in the middle one": (32, 40),
        "in the last": (55, 65),
        "in a gap": (21, 23),
        "past the end": (80, 90),
    }

    def scene(self, times, held=""):
        self.seq = seq = _HeldScene()
        seq.curves = {
            "a": {float(t): float(t % 7) for t in range(0, 71, 5)},
            "b": {float(t): t / 10 for t in times},
        }
        for name, start, end in self.SHOTS:
            seq.define_shot(name, start, end, objects=["a", "b"])
        seq.held = held
        return seq

    def state(self):
        seq = self.seq
        return copy.deepcopy((seq.store.snapshot_bounds(), seq.curves, seq.ledger.to_dict()))

    def edits(self):
        for name in dir(ShotSequencer):
            method = inspect.getattr_static(ShotSequencer, name)
            if inspect.isfunction(method) and not name.startswith("_"):
                yield name, inspect.signature(method).parameters

    def value(self, name, draw):
        """One value a parameter called *name* takes, or ``None``: its default."""

        def frame():
            return float(draw.randint(-5, 80))

        a, b, c = (self.sid(n) for n in "ABC")
        if name.endswith(("shot_id", "source_id", "dest_id", "other_id")):
            return draw.choice((a, b, c))
        if name.endswith(("start", "end", "_time", "_frame")) or name in ("lo", "hi"):
            return frame()
        return {
            "shot_ids": lambda: draw.choice(([a, b], [b, c], [a, b, c])),
            "sequences": lambda: self.runs(draw),
            "seq": lambda: self.runs(draw)[0],
            "obj": lambda: draw.choice("ab"),
            "obj_name": lambda: "a",
            "name": lambda: "New",
            "attr": lambda: draw.choice((None, "tx")),
            "delta": lambda: float(draw.randint(-6, 6)),
            "frames": lambda: float(draw.randint(-6, 6)),
            "duration": lambda: 10.0,
            "gap": lambda: float(draw.randint(0, 8)),
            "reach": lambda: draw.choice((None, 4.0)),
            "window": lambda: draw.choice((None, (0.0, 20.0), (25.0, 45.0))),
            "times": lambda: draw.choice((None, [10.0], [55.0, 60.0])),
            "edge": lambda: draw.choice(("leading", "trailing", "both")),
            "mode": lambda: draw.choice(("fit", "trim", "extend")),
            "scope": lambda: draw.choice(("all", "start", "end", "start_end")),
            "direction": lambda: draw.choice(("downstream", "upstream", None)),
            "at_position": lambda: draw.choice((None, 1, 2, 4)),
            "target_pos": lambda: draw.choice((1, 2, 3)),
            "index": lambda: 1,
            "bounds": lambda: {a: (0.0, 20.0)},
            **dict.fromkeys(
                ("scale", "push", "clamp", "ripple", "delete_contents", "close_gap"),
                lambda: draw.random() < 0.5,
            ),
        }.get(name, lambda: None)()

    def runs(self, draw):
        lo, hi = draw.choice(((0.0, 20.0), (25.0, 45.0), (50.0, 70.0), (30.0, 35.0)))
        objects = draw.choice(("a", "b", "ab"))
        return [{"kind": "anim", "obj": o, "start": lo, "end": hi} for o in objects]

    def call(self, name, parameters, seed):
        """Run it: what it was given, and the refusal it raised."""
        draw, given = random.Random(seed), {}
        for p in list(parameters.values())[1:]:
            value = self.value(p.name, draw) if p.kind is not p.VAR_KEYWORD else None
            if value is not None:
                given[p.name] = value
            elif p.default is p.empty and p.kind is not p.VAR_KEYWORD and p.name != "attr":
                self.fail(f"{name}: no value here for a parameter called {p.name!r}")
        for lo, hi in (("old_start", "old_end"), ("new_start", "new_end"), ("start", "end")):
            if lo in given and hi in given:
                given[lo], given[hi] = sorted((given[lo], given[hi]))
        if "attr" in parameters:
            given.setdefault("attr", None)
        if {"after_shot_id", "at_position"} <= set(given):
            del given["at_position"]
        try:
            getattr(self.seq, name)(**given)
        except ShotBoundaryConflict as said:
            return given, said
        except ValueError:
            return given, None
        return given, None

    def test_no_public_edit_stops_half_way(self):
        refused = {}
        for where, times in self.HELD.items():
            for name, parameters in self.edits():
                for seed in range(self.ROUNDS):
                    self.scene(times)
                    was = self.state()
                    _given, open_said = self.call(name, parameters, seed)
                    moved = not was[1]["b"].items() <= self.seq.curves["b"].items()
                    self.scene(times, held="b")
                    was = self.state()
                    given, said = self.call(name, parameters, seed)
                    where_it_was = (where, name, given)
                    if said is not None:
                        self.assertEqual(self.state(), was, where_it_was)
                        refused[name] = refused.get(name, 0) + 1
                    elif open_said is None:
                        self.assertFalse(moved, where_it_was)
                        self.assertEqual(self.seq.curves["b"], was[1]["b"], where_it_was)
        self.assertGreater(len(refused), 20, refused)


class TestARefusedEditLeavesNothingHalfDone(_SequencerTest):
    """Bug (2026-12-27): an edit that moves other shots had written its bounds,
    or cut what it replaces, by the time their keys turned out to land on another
    pose: the shots lay over each other, or the content was gone."""

    def _scene(self, shots, curves):
        self.seq = _KeyedScene(store=ShotStore())
        self.seq.curves = {obj: dict(keys) for obj, keys in curves.items()}
        for name, start, end, objects in shots:
            self.seq.define_shot(name, start, end, objects=objects)

    def _state(self):
        return self.bounds(), {o: dict(c) for o, c in self.seq.curves.items()}

    def test_a_shots_content_replaced_by_a_shorter_one(self):
        """Another object plays on in the frames it would give up: its end stops there."""
        a = {0: 0.0, 10: 5.0}
        b = {20: 0.0, 40: 5.0}
        other = {20: 0.0, 25: 0.0, 36: 7.0, 50: 2.0, 60: 0.0}
        self._scene(
            [("A", 0, 10, ["a"]), ("B", 20, 40, ["b"]), ("C", 50, 60, ["c"])],
            {"a": a, "b": b, "c": other},
        )
        c, ids = self.seq.curves["c"], {s.name: s for s in self.seq.sorted_shots()}
        self.seq.copy_shot_content(self.sid("A"), self.sid("B"))
        self.assertEqual((ids["B"].start, ids["B"].end), (20, 36))
        self.assertEqual([c[t] for t in (20, 25, 36)], [0.0, 0.0, 7.0])
        opens = ids["C"].start
        self.assertEqual((opens, c[opens], c[opens + 10]), (46, 2.0, 0.0))
        self.assertEqual([self.seq.play("a", 20 + t) for t in (0, 10)], [0.0, 5.0])


class _SplitScene(_KeyedScene):
    """A seam pulled apart keeps its pose on both sides, and one closed on one
    pose keeps one key, as the hosts' ``_reconcile_boundaries`` keeps them."""

    def _reconcile_boundaries(self, plan, retimes=()):
        conflicts, merges = self._pose_collisions(plan)
        if conflicts:
            raise ShotBoundaryConflict(conflicts)
        for key, curve, t in self._merge_losers(merges):
            self._cut_sample(curve, t, self.ledger, key, keep=1)
        pins = self._pin_keyless_seams(self._opened_seams(plan))
        shared = [
            (key, curve, curve[boundary], shot, new_start)
            for prev, shot, boundary, new_start in ShotPlanner.boundary_splits(self.store, plan)
            for key, curve in self.curves.items()
            if boundary in curve
            and (max(curve) > boundary or self._parted(plan, prev, shot) and len(curve) > 1)
        ]
        for _key, curve, t in self._pins_landed_on(plan, pins):
            self._cut_keys(curve, t, t)

        def finish():
            for key, curve, pose, shot, new_start in shared:
                if new_start not in curve:  # as the hosts: what landed there stays
                    curve[new_start] = pose
                    self.ledger.record_key(key, new_start, shot, "start")

        return finish

    def _apply_plan(self, plan, retime_gaps=False):
        finish = self._reconcile_boundaries(plan)
        super()._apply_plan(plan, retime_gaps)
        finish()

    def scale_shot_keys(self, old_start, old_end, new_start, new_end):
        by = (new_end - new_start) / (old_end - old_start)
        for key, curve in self._keyed_curves(self._content_objects()):
            times = self._key_times(curve, (old_start, old_end))
            pairs = [(t, new_start + (t - old_start) * by) for t in times]
            self.recreate_curve_keys(curve, pairs, ledger=self.ledger, ledger_key=key)


class _KeptKeys(dict):
    """The keys of a referenced curve: no write changes them."""

    def _stays(self, *_a, **_k):
        return None

    __setitem__ = __delitem__ = update = setdefault = clear = _stays

    def pop(self, t, *default):
        return self.get(t, *default)


class _ReferencedScene(_SplitScene):
    """A curve of :class:`_KeptKeys` neither moves nor goes; the others do."""

    @staticmethod
    def _open_curves(curves):
        return [c for c in curves if not isinstance(c.keys, _KeptKeys)]


class TestAnEditLeavesWhatOtherShotsPlay(_SequencerTest):
    """An object on the timeline of several shots plays in each the poses it
    played before the edit, whatever the edit moved beside it."""

    SEQUENCER = _SplitScene

    def scene(self, shots, **curves):
        self.seq = self.SEQUENCER()
        self.seq.curves = {
            obj: {float(t): float(v) for t, v in keys.items()} for obj, keys in curves.items()
        }
        for name, (start, end) in shots.items():
            self.seq.define_shot(name, start, end, objects=sorted(curves))

    def plays(self, obj, name, frames=None):
        """*obj*'s pose on each frame of shot *name* (its first *frames*)."""
        shot = self.seq.shot_by_name(name)
        n = int(shot.end - shot.start) + 1 if frames is None else frames
        return [round(self.seq.play(obj, shot.start + i), 6) for i in range(n)]

    def test_a_clip_that_grows_its_shot_over_a_touching_one(self):
        """Bug (2026-12-26): the shot's new bound was written before the
        neighbor rippled, so the seam they share was not seen as one: an object
        with no key there played on at another speed in both shots."""
        for moved, run, old, new in (("A", (5, 18), 5, 10), ("B", (25, 40), 25, 12)):
            with self.subTest(grown=moved):
                self.scene(
                    {"A": (0, 20), "B": (20, 50)},
                    clip={run[0]: 0, run[1]: 1},
                    b={0: 0, 50: 5},
                )
                was = self.plays("b", "A"), self.plays("b", "B")
                self.seq.move_object_in_shot(self.sid(moved), "clip", *run, new)
                (a0, a1), (b0, b1) = [(s.start, s.end) for s in self.seq.sorted_shots()]
                self.assertGreater((a1 - a0) + (b1 - b0), 50, "one of them grew")

                def play(lo, n):
                    return [round(self.seq.play("b", lo + i), 6) for i in range(n)]

                self.assertEqual((play(a0, 21), play(b1 - 30, 31)), was)

    BEFORE = {  # an edit that moves the first shot, A [10, 20], B [25, 45]: its new start
        "slide right": (lambda s, a, b: s.slide_shot(a, 18), 18),
        "slide alone": (lambda s, a, b: s.slide_shot(a, 13, direction=None), 13),
        "slide left": (lambda s, a, b: s.slide_shot(a, 5), 5),
        "slide left alone": (lambda s, a, b: s.slide_shot(a, 5, direction=None), 5),
        "slide over all": (lambda s, a, b: s.slide_shot(a, -30, direction=None), -30),
        "ripple": (lambda s, a, b: s.slide_shot(b, 18, direction="upstream"), 3),
        "grow": (lambda s, a, b: s.resize_shot_bounds(b, 13, 45), -2),
        "respace": (lambda s, a, b: s.respace(5, start_frame=4), 4),
        "retime": (lambda s, a, b: s.resize_shot(b, 13, 45), -2),  # B is what it retimes
        "retime in": (lambda s, a, b: s.resize_shot(b, 30, 45), 15),
        "insert": (lambda s, a, b: s.insert_shot("N", 6, at_position=1, gap=2), 18),
    }

    def test_the_first_shot_leaves_what_stands_before_it(self):
        """Bugs (2026-12-27, 2026-12-29): a curve that runs into the first shot from
        a key before it, which stays, played on into the shot at another speed;
        and a shot laid over such a key had it between its own, or the edit was
        refused.  Those it is laid over give way, as a gap's keys do."""
        curves = {
            "into": {0: 0, 15: 3, 20: 3, 25: 3, 40: 5},
            "over": {-20: 1, 0: 4, 7: 0, 8: 2, 10: 1, 20: 4, 25: 4, 45: 9},
            "level": {0: 2, 15: 2, 20: 2, 25: 2, 40: 5},
            "through": {-60: 0, 90: 15},
        }
        for by, (edit, start) in self.BEFORE.items():
            with self.subTest(by=by):
                self.scene({"A": (10, 20), "B": (25, 45)}, **curves)
                held = "A" if "retime" in by else "AB"
                was = {(o, n): self.plays(o, n) for o in curves for n in held}
                edit(self.seq, self.sid("A"), self.sid("B"))
                self.assertEqual(self.seq.shot_by_name("A").start, start)
                for (obj, name), poses in was.items():
                    self.assertEqual(self.plays(obj, name)[-len(poses) :], poses, (obj, name))
                over = self.seq.curves["over"]
                self.assertEqual([over[t] for t in sorted(over)][:4], [1, 4, 0, 2])
                self.assertEqual(sorted(over)[4], start, "nothing before it is in it")
                stay = {t for t in curves["over"] if t < min(start, 10)}
                self.assertLessEqual(stay, set(over), "what it does not reach stays")
                self.assertNotIn(start, self.seq.curves["level"])

    def test_a_touching_shot_that_opens_later(self):
        """Bug (2026-12-29): the shot before it came along by a way of its own, and
        opened on another pose where a curve ran into it."""
        for by, edit in {
            "drag": lambda b: self.seq.resize_shot_bounds(b, 35, 60),
            "trim": lambda b: self.seq.trim_shot_to_content(b, "leading"),
            "retime": lambda b: self.seq.resize_shot(b, 35, 60),
        }.items():
            with self.subTest(by=by):
                self.scene({"A": (10, 30), "B": (30, 60)}, into={0: 0, 15: 3, 30: 3, 40: 3, 50: 5})
                was = self.plays("into", "A")
                edit(self.sid("B"))
                self.assertGreater(self.seq.shot_by_name("A").start, 10)
                self.assertEqual(self.plays("into", "A"), was)

    def test_the_first_shot_retimed_over_what_stands_before_it(self):
        """Bug (2026-12-29): its keys were laid between those it did not have."""
        for edit in (
            lambda a: self.seq.resize_shot(a, 5, 20),
            lambda a: self.seq.set_shot_edge(a, new_start=5, scale=True),
        ):
            self.scene({"A": (10, 20)}, over={0: 4, 7: 0, 8: 2, 11: 1, 20: 4})
            opens = self.seq.play("over", 10)
            edit(self.sid("A"))
            over = self.seq.curves["over"]
            self.assertEqual([over[t] for t in sorted(over)], [4, 0, 2, opens, 1, 4])
            self.assertEqual(sorted(over)[3:], [5, 6.5, 20])

    def test_a_curve_that_runs_through_every_shot(self):
        """Bug (2026-12-29): with no key in any of them, the ones that stayed played
        it at another speed once the first was keyed."""
        shots = {"A": (10, 20), "B": (30, 50), "C": (60, 80)}
        for by, edit in {
            "later": lambda s: s.slide_shot(self.sid("A"), 15, None),
            "earlier": lambda s: s.slide_shot(self.sid("A"), 5, None),
            "together": lambda s: s.slide_shot(self.sid("B"), 35, "upstream"),
            "the last": lambda s: s.slide_shot(self.sid("C"), 70, None),
            "the end": lambda s: s.resize_shot_bounds(self.sid("B"), 30, 55),
            "clip": lambda s: s.move_object_in_shot(self.sid("B"), "clip", 35, 45, 45),
        }.items():
            with self.subTest(by=by):
                self.scene(shots, ramp={0: 0, 100: 10}, clip={35: 0, 45: 1})
                was = {n: self.plays("ramp", n) for n in shots}
                edit(self.seq)
                self.assertNotEqual(
                    {n: (float(a), float(b)) for n, (a, b) in shots.items()},
                    {s.name: (s.start, s.end) for s in self.seq.shots},
                )
                self.assertEqual({n: self.plays("ramp", n, len(was[n])) for n in shots}, was)

    def test_a_curve_keyed_in_a_shot_that_is_retimed(self):
        """Bug (2026-12-29): one that runs on into the shots beside it, with no key
        on a bound, played those at another speed; on the bound that stays put too."""
        for gap in (0, 10):
            shots = {"A": (10, 20), "B": (20 + gap, 40 + gap), "C": (40 + 2 * gap, 60 + 2 * gap)}
            start, end = shots["B"]
            for by, edit in {
                "longer": lambda s, b: s.resize_shot(b, start, end + 5),
                "shorter": lambda s, b: s.resize_shot(b, start, end - 5),
                "opens later": lambda s, b: s.resize_shot(b, start + 5, end),
                "drawn in": lambda s, b: s.resize_shot(b, start + 1, end - 6),
                "shorter alone": lambda s, b: s.set_shot_edge(b, new_end=end - 5, scale=True),
                "later alone": lambda s, b: s.set_shot_edge(b, new_start=start + 5, scale=True),
            }.items():
                with self.subTest(gap=gap, by=by):
                    self.scene(shots, ramp={0: 0, start + 8: 10, 100: 0}, by={0: 0, 100: 9})
                    was = {(o, n): self.plays(o, n) for o in ("ramp", "by") for n in "AC"}
                    edit(self.seq, self.sid("B"))
                    self.seq.reconcile_system_edits()
                    self.assertNotIn(10, (self.seq.curves["ramp"].get(start + 8.0),))
                    self.assertEqual({(o, n): self.plays(o, n) for o, n in was}, was)
                    own = [t for t in self.seq.curves["ramp"] if not self.seq.ledger.owns_key("ramp", t)]
                    self.assertEqual(len(own), 3, "a key put in is the system's")

    def test_a_held_key_after_a_shot_is_laid_on_no_other(self):
        """Bug (2026-12-29): it stops no slide, as it moves nothing, and was laid
        between the next shot's keys, or on one: then the slide was refused, with
        the pose the first shot opens on already keyed."""
        shots = {"A": (17, 41), "B": (46, 65), "C": (70, 88)}
        for by in range(1, 5):
            with self.subTest(by=by):
                self.scene(shots, runs={0: 0, 25: 5}, held={35: 1, 69: 1, 73: 2, 88: 2})
                was = {(o, n): self.plays(o, n) for o in ("runs", "held") for n in shots}
                self.seq.slide_shot(self.sid("B"), 46 + by, "upstream")
                self.assertEqual(self.seq.shot_by_name("B").start, 46 + by)
                self.assertEqual({(o, n): self.plays(o, n) for o, n in was}, was)

    def test_a_sound_goes_with_the_shot_it_starts_in(self):
        """Bugs (2026-12-29): one on the first frame of a shot that touches the one
        before it stayed behind; one in the gap after a shot landed in the next."""
        shots = {"A": (0, 20), "B": (20, 40), "C": (60, 80)}
        sounds = {"a": ("A", 0), "seam": ("B", 0), "end": ("B", 20), "gap": ("B", 32), "c": ("C", 0)}
        for by, edit in {
            "move": lambda s, b: s.move_shot(b, 25),
            "alone": lambda s, b: s.slide_shot(b, 25, None),
            "far": lambda s, b: s.slide_shot(b, 45, None),
            "together": lambda s, b: s.slide_shot(b, 25, "upstream"),
            "gap": lambda s, b: s.apply_gap(6, scope="start", shot_id=b),
            "respace": lambda s, b: s.respace(20, start_frame=5),
            "swap": lambda s, b: s.swap_shots(b, self.sid("C")),
            "end": lambda s, b: s.resize_shot_bounds(b, 20, 45),
            "retime": lambda s, b: s.resize_shot(b, 20, 45),
        }.items():
            with self.subTest(by=by):
                self.scene(shots, a={0: 0, 80: 8})
                self.seq.sounds = {n: shots[s][0] + float(t) for n, (s, t) in sounds.items()}
                was = dict(self.seq.sounds)
                edit(self.seq, self.sid("B"))
                self.assertNotEqual(self.seq.sounds, was)
                at = {n: self.seq.shot_by_name(s).start + t for n, (s, t) in sounds.items()}
                if by in ("end", "retime"):  # what is past its old end goes with the gap
                    at["gap"] += 5
                self.assertEqual(self.seq.sounds, at)
                spans = [(s.start, s.end) for s in self.seq.shots]
                self.assertFalse([1 for lo, hi in spans if lo <= at["gap"] <= hi], "in no shot")

    def test_a_sound_in_a_gap_that_narrows(self):
        """Bug (2026-12-29): the next shot came to lie over its start, and played it."""
        shots = {"A": (0, 20), "B": (40, 60)}
        for by, edit in {
            "slide": lambda s, b: s.slide_shot(b, 26, None),
            "move": lambda s, b: s.move_shot(b, 21),
            "gap": lambda s, b: s.apply_gap(3, scope="start", shot_id=b),
            "respace": lambda s, b: s.respace(6, start_frame=5),
            "flush": lambda s, b: s.respace(0, start_frame=0),
            "again": lambda s, b: (s.respace(0, start_frame=0), s.respace(0, start_frame=0)),
            "retime": lambda s, b: s.set_shot_edge(b, new_start=26, scale=True),
            "retime flush": lambda s, b: s.set_shot_edge(b, new_start=20, scale=True),
        }.items():
            with self.subTest(by=by):
                self.scene(shots, a={0: 0, 60: 0})
                self.seq.sounds = {"a": 7.0, "near": 22.0, "far": 38.0, "b": 40.0}
                edit(self.seq, self.sid("B"))
                a, b = self.seq.sorted_shots()
                now = self.seq.sounds
                self.assertEqual(now["a"] - a.start, 7)
                if "retime" not in by:  # that leaves the sounds of its shot
                    self.assertEqual(now["b"], b.start)
                self.assertTrue(a.end <= now["near"] <= now["far"] < b.start, now)
                self.assertTrue(all(t == int(t) for t in now.values()), now)

    def test_a_sound_a_gap_has_room_for_stays(self):
        self.scene({"A": (0, 20), "B": (40, 60)}, a={0: 0, 60: 0})
        self.seq.sounds = {"near": 22.0, "next": 25.0}
        self.seq.slide_shot(self.sid("B"), 26, None)
        self.assertEqual(self.seq.sounds, {"near": 22.0, "next": 25.0})

    def test_a_curve_through_a_shot_that_touches_the_one_retimed(self):
        """Bug (2026-12-29): the one key the two share was held as the last of the
        retimed one, and the other stood still from its first frame."""
        for by, edit in {
            "earlier": lambda s, a: s.set_shot_edge(a, new_start=-2, scale=True),
            "shorter": lambda s, a: s.set_shot_edge(a, new_end=18, scale=True),
            "later": lambda s, a: s.resize_shot(a, 4, 20),
            "longer": lambda s, a: s.resize_shot(a, 0, 24),
        }.items():
            with self.subTest(by=by):
                self.scene({"A": (0, 20), "B": (20, 40), "C": (41, 60)}, runs={10: 0, 50: 4})
                was = {n: self.plays("runs", n) for n in "BC"}
                edit(self.seq, self.sid("A"))
                self.seq.reconcile_system_edits()
                self.assertEqual({n: self.plays("runs", n) for n in "BC"}, was)

    def test_a_shot_deleted_whose_keys_stay(self):
        """Bugs (2026-12-29): the shot before it was let go of its last key, and ran
        to the first one left; the next, landing on that shot's end, lay over them."""
        for at, keys in (
            ((21, 50, 50, 90), {0: 0, 10: 2, 21: 5, 35: 1, 50: 5, 60: 0}),
            ((25, 50, 55, 90), {0: 0, 10: 2, 25: 5, 40: 1, 55: 5, 65: 0}),
            ((20, 50, 50, 90), {0: 0, 10: 2, 20: 5, 35: 1, 50: 5, 60: 0}),
            ((20, 50, 50, 90), {0: 0, 10: 2, 50: 5, 60: 0}),  # A ends on no key
        ):
            shots = {"A": (0, 20), "B": at[:2], "C": at[2:]}
            for how, last in (
                (dict(delete_contents=False), "C"),
                (dict(delete_contents=False, close_gap=False), "C"),
                (dict(delete_contents=False), "B"),
                (dict(), "C"),  # with its keys: *stays* is none of its objects
            ):
                with self.subTest(at=at, how=how, last=last):
                    held = {n: span for n, span in shots.items() if n <= last}
                    self.scene(held, stays=keys, own={30: 1, 40: 1})
                    self.seq.store.update_shot(self.sid("B"), objects=["own"])
                    was = {n: self.plays("stays", n) for n in held if n != "B"}
                    self.seq.delete_shot(self.sid("B"), **how)
                    self.assertEqual({n: self.plays("stays", n) for n in was}, was)
                    self.assertGreaterEqual(len(self.seq.curves["stays"]), len(keys))

    def test_a_shot_deleted_with_the_key_a_hold_ends_on(self):
        """Bug (2026-12-29): the shot before it, on one level up to that key, ran on to
        the next one left."""
        for close in (True, False):
            with self.subTest(close_gap=close):
                shots = {"A": (0, 20), "B": (20, 40), "C": (50, 80)}
                self.scene(shots, a={-7: 0, 47: 0, 69: 5, 80: 0})
                was = self.plays("a", "A"), self.plays("a", "C")
                self.seq.delete_shot(self.sid("B"), close_gap=close)
                self.assertEqual((self.plays("a", "A"), self.plays("a", "C")), was)

    def test_a_shots_start_set_to_a_part_of_a_frame(self):
        """Bug (2026-12-29): it was a slide written twice, one of them unrounded."""
        self.scene({"A": (10, 20), "B": (25, 45)}, a={12: 0, 18: 3, 30: 1})
        for at, start in ((10.2, 10), (12.6, 13)):
            self.seq.set_shot_start(self.sid("A"), at, ripple=False)
            self.assertEqual([s.start for s in self.seq.sorted_shots()], [start, 25])
        self.assertIn(15.0, self.seq.curves["a"], "its keys on whole frames")

    def test_keys_a_caller_parked_before_the_first_shot(self):
        """A clip drag parks its keys far before every shot while the room is made:
        they stand there for nothing, and where they lie is where it finds them.
        What else stands there gives way (bug, 2026-12-29: it did not)."""
        clip = {12: 0, 18: 3, -1005: 7, -1000: 8}
        self.scene({"A": (10, 20), "B": (25, 45)}, clip=clip, into={0: 0, 7: 2, 15: 3, 20: 5})
        was = self.plays("into", "A")
        self.seq.parked = -1000.0
        with self.seq.pending_bounds({self.sid("B"): (15, 45)}):
            self.seq.ripple_upstream(self.sid("B"), 15, -10)
        self.assertEqual(
            self.seq.curves["clip"], {(t - 10 if t > 0 else t): v for t, v in clip.items()}
        )
        self.assertEqual(self.plays("into", "A"), was)

    def test_a_reorder(self):
        """Bug (2026-12-26): a shot an object has no key in held or crossed a
        pose; between its new neighbors it played toward theirs."""
        shots = {"A": (0, 20), "B": (25, 45), "C": (50, 70), "D": (75, 95)}
        curves = {
            "held": {5: 0, 15: 3, 80: 3, 90: 8},  # still in B and C
            "crossing": {10: 0, 85: 9},  # through B and C, no key in either
            "keyed": {t: t % 7 for t in range(0, 96, 5)},
            "late": {60: 1, 65: 4},  # its first pose held before it, its last after
            "still": {30: 2, 40: 2},
        }
        for what, edit in {
            "first": lambda s: s.move_shot_to_position(self.sid("C"), 1),
            "last": lambda s: s.move_shot_to_position(self.sid("B"), 4),
            "swap": lambda s: s.swap_shots(self.sid("A"), self.sid("C")),
        }.items():
            with self.subTest(order=what):
                self.scene(shots, **curves)
                self.seq.store.gap = 5
                was = {(o, n): self.plays(o, n) for o in curves for n in shots}
                edit(self.seq)
                for (obj, name), poses in was.items():
                    self.assertEqual(self.plays(obj, name), poses, (obj, name))
                self.assertEqual(len(self.seq.curves["still"]), 2, "no key it needs")

    def test_a_reorder_of_touching_shots(self):
        """Bug (2026-12-26): of the pose two shots share on their seam, the one
        laid elsewhere kept none, and one that held it toward its end or start
        without a key played its new neighbor's."""
        shots = {"A": (0, 20), "B": (20, 40), "C": (40, 60), "D": (60, 80)}
        curves = {
            "opens": {20: 2, 35: 7, 65: 0, 75: 3},  # its first pose on A's end
            "closes": {0: 0, 20: 5, 45: 5, 60: 1},  # its last on D's start
            "keyed": {t: t % 7 for t in range(0, 81, 5)},
        }
        for i, name in enumerate(shots):
            for place in range(1, 5):
                if place == i + 1:
                    continue
                with self.subTest(shot=name, place=place):
                    self.scene(shots, **curves)
                    self.seq.store.gap = 5
                    was = {(o, n): self.plays(o, n) for o in curves for n in shots}
                    self.seq.move_shot_to_position(self.sid(name), place)
                    now = {(o, n): self.plays(o, n) for o, n in was}
                    self.assertEqual(now, was)

    def test_a_reorder_that_moves_two_shots_further_apart(self):
        """They stay neighbors, at the store's gap instead of their own."""
        self.scene(
            {"A": (0, 20), "B": (25, 45), "C": (46, 66), "D": (67, 87)},
            crossing={10: 0, 80: 7},
        )
        self.seq.store.gap = 10
        was = {n: self.plays("crossing", n) for n in "ABCD"}
        self.seq.move_shot_to_position(self.sid("A"), 2)
        self.assertEqual({n: self.plays("crossing", n) for n in "ABCD"}, was)

    def test_a_reorder_that_closes_a_gap_is_not_refused_for_its_own_pins(self):
        self.scene({"A": (0, 20), "B": (25, 45), "C": (50, 70)}, b={3: 0, 62: 7})
        self.seq.store.gap = 0
        self.seq.move_shot_to_position(self.sid("C"), 1)
        self.assertEqual([s.name for s in self.seq.sorted_shots()], ["C", "A", "B"])

    def test_nor_one_that_lays_another_shot_against_an_old_seam(self):
        """Bug (2026-12-27): B's start and A's end are one frame, so the pose kept
        there for B met the first key of C, laid against A: refused, after the
        pose was keyed. In Maya the frame got both keys."""
        self.scene({"A": (0, 20), "B": (20, 40), "C": (41, 61)}, b={5: 0, 41: 9, 55: 3})
        self.seq.store.gap = 0
        # C up to its last key: it is held from there on.
        def plays():
            return (self.plays("b", "B"), self.plays("b", "C", 15))

        was = plays()
        self.seq.move_shot_to_position(self.sid("C"), 2)
        self.assertEqual([s.name for s in self.seq.sorted_shots()], ["A", "C", "B"])
        self.assertEqual(plays(), was)

    def test_nor_for_a_key_that_comes_to_lie_on_one(self):
        """Bug (2026-12-27): a stray key ten frames past the last shot goes along
        with it, onto the first frame of the next in the new order."""
        self.scene({"A": (0, 20), "B": (25, 45), "C": (50, 70)}, b={-5: 2, 10: 0, 62: 7, 80: 3})
        self.seq.store.gap = 10
        self.seq.move_shot_to_position(self.sid("C"), 1)
        self.assertEqual([s.name for s in self.seq.sorted_shots()], ["C", "A", "B"])

    def test_a_clip_sent_in_front_of_a_shots_content(self):
        """Bug (2026-12-26): the room made for it at the destination's start
        stretched whatever ran on from the shot before, which has no key of its
        own on its end."""
        for copied in (False, True):
            with self.subTest(copied=copied):
                self.scene(
                    {"S1": (21, 41), "S2": (46, 76), "S3": (81, 105)},
                    a={25: 5, 39: 2, 81: 0, 100: 4},
                    b={50: 1, 90: 7},
                )
                was = [self.plays(o, "S2") for o in "ab"]
                run = [{"kind": "anim", "obj": "a", "start": 25.0, "end": 39.0}]
                send = "copy_sequences_to_shot" if copied else "move_sequences_to_shot"
                getattr(self.seq, send)(run, self.sid("S3"))
                self.assertGreater(self.seq.shot_by_name("S3").end, 105)
                self.assertEqual([self.plays(o, "S2") for o in "ab"], was)

    def test_two_clips_that_share_a_key_each_take_it(self):
        """Bug (2026-12-28): sent from two shots that touch, the later clip came
        without the key it opened on, and played toward its second from the last
        of the first."""
        shots = {"C": (0, 20), "A": (30, 50), "B": (50, 70)}
        rig = {30: 0, 40: 5, 50: 1, 60: 7, 70: 2}
        for how in ("move", "copy"):
            with self.subTest(how):
                self.scene(shots, rig=rig)
                was = self.plays("rig", "A"), self.plays("rig", "B")
                runs = [
                    {"kind": "anim", "obj": "rig", "start": float(lo), "end": float(hi)}
                    for lo, hi in (shots["A"], shots["B"])
                ]
                send = getattr(self.seq, how + "_sequences_to_shot")
                send(runs, self.sid("C"))
                there = self.plays("rig", "C")
                n = len(there) - len(was[1])
                self.assertEqual((there[:21], there[n:]), was)

    def test_a_shot_slid_over_the_keys_of_a_gap(self):
        """Bug (2026-12-27): the gap's keys were pushed on through every shot
        before it, or the slide was refused where one met a pose of the shot's.
        They are retimed into what is left of the gap, as a respace does."""
        for step in (1, 2, 3, 4):
            for start in (89, 88, 85, 82, 81, 80):
                with self.subTest(key_every=step, start=start):
                    self.scene(
                        {"A": (0, 30), "B": (40, 80), "C": (90, 120)},
                        rig={t: t * 7 % 11 for t in range(0, 121, step)},
                    )
                    self.seq.reconcile_system_edits()  # as after any edit: each gap held
                    n = len(self.seq.curves["rig"])
                    was = [self.plays("rig", name) for name in "ABC"]
                    self.seq.slide_shot(self.sid("C"), start, None)
                    self.assertEqual([self.plays("rig", name) for name in "ABC"], was)
                    self.assertEqual(self.seq.shot_by_name("C").start, max(start, 81))
                    self.assertGreaterEqual(len(self.seq.curves["rig"]), n, "none lost")

    def test_a_copy_over_a_shot_that_touches_others(self):
        """Bug (2026-12-27): the copy took the frame two shots share, and the one
        beside it ran to the copy's pose. What follows moves on by a frame."""
        touching = {"A": (0, 20), "B": (20, 40), "C": (40, 60)}
        apart = dict(touching, C=(50, 70))
        keys = {0: 0, 10: 5, 20: 1, 29: 3, 40: 6, 50: 7, 60: 2, 70: 4}
        same = {0: 1, 10: 5, 20: 1, 29: 3, 40: 1, 50: 7, 60: 1, 70: 1}
        for shots, rig, source, over in (
            (touching, keys, "A", "C"),
            (touching, keys, "B", "C"),
            (apart, keys, "C", "B"),
            (touching, same, "A", "B"),  # one pose: they still touch
            (touching, same, "C", "B"),
        ):
            with self.subTest(shots=shots, rig=rig, source=source, over=over):
                self.scene(shots, rig=rig)
                self.seq.reconcile_system_edits()
                was = {name: self.plays("rig", name) for name in shots}
                self.seq.copy_shot_content(self.sid(source), self.sid(over))
                now = {name: self.plays("rig", name) for name in shots}
                self.assertEqual(now, {**was, over: was[source]})

    def test_a_copy_takes_none_of_the_animators_keys_past_the_shot(self):
        """Bug (2026-12-28): a copied object the destination does not list lost its
        keys after it, all of them past the last shot; and those in it, cut late,
        kept the destination longer than the copy."""
        shots, after = {"A": (0, 20), "B": (30, 50)}, {100: 7, 110: 2, 120: 5}
        for rig in ({0: 1, 10: 5, 20: 3}, {0: 1, 10: 5, 20: 3, 35: 4, 45: 9}):
            for ends in ((0, 20), (0, 10)):
                with self.subTest(keys=len(rig), source=ends):
                    self.scene({**shots, "A": ends}, rig={**rig, **after}, own={30: 0, 50: 4})
                    self.seq.store.update_shot(self.sid("A"), objects=["rig"])
                    self.seq.store.update_shot(self.sid("B"), objects=["own"])
                    was = self.plays("rig", "A")
                    self.seq.copy_shot_content(self.sid("A"), self.sid("B"))
                    self.assertEqual(self.plays("rig", "B"), was)
                    kept = {t: v for t, v in self.seq.curves["rig"].items() if t > 60}
                    self.assertEqual(kept, after)

    def test_a_copy_that_grows_the_last_shot_moves_what_follows_it(self):
        """Bug (2026-12-29): the copied object's keys after the last shot were cut
        as far as the shot grew. They follow it, as a shot after it would."""
        self.scene({"A": (0, 30), "B": (40, 60)}, rig={0: 1, 10: 5, 30: 3, 65: 7, 68: 2, 90: 5}, own={40: 0, 60: 4})
        self.seq.store.update_shot(self.sid("A"), objects=["rig"])
        self.seq.store.update_shot(self.sid("B"), objects=["own"])
        was = self.plays("rig", "A")
        self.seq.copy_shot_content(self.sid("A"), self.sid("B"))
        self.assertEqual(self.seq.shot_by_name("B").end, 70)
        self.assertEqual(self.plays("rig", "B"), was)
        self.assertEqual({t: v for t, v in self.seq.curves["rig"].items() if t > 70}, {75: 7, 78: 2, 100: 5})

    def test_keys_picked_in_several_shots_go_as_picked(self):
        """Bug (2026-12-29): the Graph view sends one run for all the keys picked on
        a curve. What the shots after the destination moved on by was added to the
        keys before it too: keys beside the picked ones went, or none did."""
        shots = {"A": (0, 20), "B": (20, 40), "C": (40, 60)}
        for name, picks, keys in (
            ("C", (10, 50), range(61)),
            ("B", (10, 50), range(71)),
            ("C", (10, 30, 50), range(0, 61, 10)),
            ("B", (10, 50, 65), range(0, 71, 5)),
        ):
            for how in ("move", "copy"):
                with self.subTest(to=name, picks=picks, every=keys.step, how=how):
                    # each key a value of its own, which says which it was
                    self.scene(shots, rig={t: 100 + t for t in keys})
                    run = {"kind": "anim", "obj": "rig", "start": float(picks[0]), "end": float(picks[-1])}
                    send = getattr(self.seq, how + "_sequences_to_shot")
                    send([dict(run, times=[float(t) for t in picks])], self.sid(name))
                    dest = self.seq.shot_by_name(name)
                    now = {t: [at for at, v in self.seq.curves["rig"].items() if v == 100 + t] for t in keys}
                    self.assertEqual([t for t, at in now.items() if not at], [], "lost")
                    for pick in picks:
                        self.assertTrue(any(dest.start <= at <= dest.end for at in now[pick]), pick)
                    sent = {pick for pick in picks if not shots[name][0] <= pick <= shots[name][1]}
                    others = {t for t in keys if not shots[name][0] <= t <= shots[name][1]}
                    gone = {t for t in others if all(dest.start <= at <= dest.end for at in now[t])}
                    self.assertEqual(gone, sent if how == "move" else set())

    def test_a_key_past_the_last_shot_goes_in_alone(self):
        """Bug (2026-12-29): the last shot grew over the keys after it, and took the
        one beside the key that was picked."""
        for how, left in (("move", {}), ("copy", {56: 45})):
            with self.subTest(how):
                self.scene({"A": (0, 20), "B": (20, 40)}, rig={t: t for t in (0, 10, 20, 30, 40, 45, 46)})
                run = {"kind": "anim", "obj": "rig", "start": 45.0, "end": 45.0, "times": [45.0]}
                getattr(self.seq, how + "_sequences_to_shot")([run], self.sid("B"))
                self.assertEqual(
                    self.seq.curves["rig"], {0: 0, 10: 10, 20: 20, 30: 30, 40: 40, 51: 45, **left, 57: 46}
                )

    def test_a_copy_that_fails_gives_the_source_its_keys_back(self):
        shots = {"A": (0, 20), "B": (30, 50), "C": (60, 80)}
        self.scene(shots, rig={-10: 0, 10: 5, 35: 9, 70: 2})
        was = {t: v for t, v in self.seq.curves["rig"].items() if t < 25}

        def fail(*_a, **_k):
            raise RuntimeError("the curve took no key")

        self.seq._copy_keys = fail
        with self.assertRaisesRegex(RuntimeError, "took no key"):
            self.seq.copy_shot_content(self.sid("A"), self.sid("C"))
        self.assertEqual({t: v for t, v in self.seq.curves["rig"].items() if t < 25}, was)

    def test_a_shot_that_cannot_come_in_keeps_the_copied_one_longer(self):
        """Bug (2026-12-28): its new end was refused after its keys were cut."""
        self.scene({"A": (0, 10), "B": (20, 50), "C": (60, 80)}, rig={0: 1, 10: 4, 60: 2, 80: 3})
        was = self.plays("rig", "A")

        def refuse(*_a, **_k):
            raise ShotBoundaryConflict([])

        self.seq.resize_shot_bounds = refuse
        self.seq.copy_shot_content(self.sid("A"), self.sid("B"))
        self.assertEqual(self.bounds()[1], ("B", 20, 50))
        self.assertEqual(self.plays("rig", "B", 11), was)

    def test_an_animators_key_on_a_seam_stays_theirs(self):
        """Bug (2026-12-28): parted and closed again, the seam kept the copy the
        parting made, the system's, and the next edge drag deleted the key."""
        shots = {"A": (0, 20), "B": (20, 40), "C": (40, 60), "D": (60, 80)}
        rig = {0: 1, 7: 4, 20: 1, 30: 6, 40: 1, 47: 8, 60: 2, 70: 5, 80: 3}
        edits = {
            "a slide there and back": lambda sid: [
                self.seq.slide_shot(sid("C"), start) for start in (50, 40)
            ],
            "a copy beside it": lambda sid: self.seq.copy_shot_content(sid("A"), sid("B")),
            "a copy of another": lambda sid: self.seq.copy_shot_content(sid("D"), sid("B")),
        }
        for name, edit in edits.items():
            with self.subTest(name):
                self.scene(shots, rig=rig, own={60: 0, 70: 5, 80: 3})
                if name == "a copy of another":
                    self.seq.store.update_shot(self.sid("D"), objects=["own"])
                edit(self.sid)
                starts = [self.seq.shot_by_name(n).start for n in "CD"]
                owned = [t for t in starts if self.seq.ledger.owns_key("rig", t)]
                self.assertEqual(owned, [], "still the animator's")
                self.assertLessEqual(set(starts), set(self.seq.curves["rig"]))

    def test_a_copy_takes_what_its_source_plays_from_outside_it(self):
        """Bug (2026-12-28): only the keys inside the source were copied, so the
        copy ran from the shot before it to its first key, and on past its last."""
        shots = {"A": (0, 20), "B": (30, 50), "C": (60, 80)}
        for name, rig, closes in (
            # Its ramp out ran to a key the copy replaces: that pose is keyed.
            ("a ramp in and out", {0: 0, 10: 4, 40: 10, 70: 4, 80: 8}, {50.0: 8.0}),
            ("holds", {0: 0, 10: 4, 35: 4, 40: 10, 45: 6, 55: 6, 70: 2}, {}),
        ):
            with self.subTest(name):
                self.scene(shots, rig=rig)
                self.seq.reconcile_system_edits()
                was = {shot: self.plays("rig", shot) for shot in shots}
                keys = {t: v for t, v in self.seq.curves["rig"].items() if t < 60}
                self.seq.copy_shot_content(self.sid("B"), self.sid("C"))
                now = {shot: self.plays("rig", shot) for shot in shots}
                self.assertEqual(now, {**was, "C": was["B"]})
                left = {t: v for t, v in self.seq.curves["rig"].items() if t < 60}
                self.assertEqual(left, {**keys, **closes}, "no key borrowed stays")

    def test_a_curve_that_keeps_its_keys_holds_no_shot_apart(self):
        """Bug (2026-12-28): a referenced curve that moves across a seam kept the
        shots a frame apart, and its keys, which never land, refused the slide."""
        shots = {"A": (0, 20), "B": (20, 40), "C": (50, 70)}
        rig, ref = {0: 0, 10: 3, 20: 1, 30: 5, 40: 1, 60: 7, 70: 1, 50: 1}, {20: 5, 21: 9}
        self.SEQUENCER = _ReferencedScene
        self.scene(shots, rig=rig)
        self.seq.curves["ref"] = _KeptKeys(ref)
        for start in (21, 20):
            self.seq.slide_shot(self.sid("B"), start)
            self.assertEqual(self.seq.shot_by_name("B").start, start)
        self.seq.copy_shot_content(self.sid("C"), self.sid("B"))
        self.assertEqual(self.seq.shot_by_name("B").start, 20)

    def test_a_refused_copy_over_a_touching_shot_cuts_nothing(self):
        self.scene({"A": (0, 20), "B": (20, 40)}, rig={0: 0, 20: 1, 30: 5, 40: 6})
        was = self.seq.store.snapshot_bounds(), dict(self.seq.curves["rig"])

        def refuse(*_a, **_k):
            raise ShotBoundaryConflict([])

        self.seq._apply_plan = refuse
        with self.assertRaises(ShotBoundaryConflict):
            self.seq.copy_shot_content(self.sid("A"), self.sid("B"))
        self.assertEqual((self.seq.store.snapshot_bounds(), self.seq.curves["rig"]), was)

    def test_clips_sent_to_a_shot_that_touches_others(self):
        """Bug (2026-12-28): a clip landing on the frame two shots share gave the
        one beside it its pose, and a moved one took a pose of its source's
        neighbors along."""
        touching = {"A": (0, 20), "B": (20, 40), "C": (40, 60), "D": (60, 80)}
        apart = {"A": (0, 20), "B": (25, 45), "C": (45, 65), "D": (70, 90)}
        dense = {t: t * 7 % 11 for t in range(0, 91, 5)}
        sparse = {4: 0, 14: 5, 32: 2, 38: 6, 52: 1, 58: 3, 72: 4, 78: 9}
        # Its first pose is played before it, its last after it.
        inner = {t: v for t, v in dense.items() if 20 <= t <= 60}
        for shots, rig in itertools.product((touching, apart), (dense, sparse, inner)):
            keyed = [n for n, (a, b) in shots.items() if sum(a <= t <= b for t in rig) > 1]
            for source, dest in itertools.permutations(keyed, 2):
                for first, last in ((0, -1), (0, 1), (-2, -1)):
                    for how in ("move", "copy"):
                        case = dict(shots=shots["B"], keys=len(rig), sent=source + dest)
                        with self.subTest(how=how, run=(first, last), **case):
                            self.check_sent(shots, rig, source, dest, first, last, how)

    def check_sent(self, shots, rig, source, dest, first, last, how):
        self.scene(shots, rig=rig, still={30: 2, 50: 2})
        self.seq.reconcile_system_edits()
        lo, hi = shots[source]
        keyed = [t for t in sorted(rig) if lo <= t <= hi]
        start, end = float(keyed[first]), float(keyed[last])
        was = {name: self.plays("rig", name) for name in shots}
        poses = [round(self.seq.play("rig", start + i), 6) for i in range(int(end - start) + 1)]
        send = getattr(self.seq, how + "_sequences_to_shot")
        send([{"kind": "anim", "obj": "rig", "start": start, "end": end}], self.sid(dest))
        now = {name: self.plays("rig", name) for name in shots}
        for name in set(shots) - {dest} - ({source} if how == "move" else set()):
            self.assertEqual(now[name], was[name], name)

        def text(run):
            return ",".join(map(str, run)) + ","

        self.assertIn("," + text(poses), "," + text(now[dest]), "the clip plays")
        a, b = shots[dest]
        own = [t - a for t in sorted(rig) if a <= t <= b]
        kept = was[dest][own[0] : own[-1] + 1]
        self.assertIn("," + text(kept), "," + text(now[dest]), "and what was there")
        self.assertEqual(len(self.seq.curves["still"]), 2, "no key it needs")
        for t, sid, edge in self.seq.ledger.key_records("rig"):
            self.assertEqual(t, getattr(self.seq.shot_by_id(sid), edge))

    def test_a_refused_move_or_copy_to_a_touching_shot_changes_nothing(self):
        for how in ("move", "copy"):
            self.scene({"A": (0, 20), "B": (20, 40)}, rig={0: 0, 10: 1, 20: 1, 30: 5, 40: 6})
            was = self.seq.store.snapshot_bounds(), dict(self.seq.curves["rig"])

            def refuse(*_a, **_k):
                raise ShotBoundaryConflict([])

            self.seq._apply_plan = refuse
            run = [{"kind": "anim", "obj": "rig", "start": 0.0, "end": 10.0}]
            with self.subTest(how=how), self.assertRaises(ShotBoundaryConflict):
                getattr(self.seq, how + "_sequences_to_shot")(run, self.sid("B"))
            now = self.seq.store.snapshot_bounds(), self.seq.curves["rig"]
            self.assertEqual(now, was, how)

    def test_a_shot_that_grows_as_far_as_the_next_ones_start(self):
        """Bug (2026-12-28): with its new end written first the two read as
        touching, and the pose of the one was keyed on the other's bound too."""
        for edge, name, keys, was in (
            ("trailing", "A", {5: 0, 24.5: 3}, {0: 1, 18: 4, 25: 7, 40: 2}),
            ("leading", "B", {20.5: 0, 40: 3}, {0: 1, 20: 4, 28: 7, 40: 2}),
        ):
            with self.subTest(edge=edge):
                self.scene({"A": (0, 20), "B": (25, 45)}, clip=keys, rig=was)
                poses = self.plays("rig", "A"), self.plays("rig", "B")
                self.seq.extend_shot_to_fit(self.sid(name), edge=edge, reach=5)
                a, b = self.seq.sorted_shots()
                self.assertEqual((a.end - a.start) + (b.end - b.start), 45, "it grew")

                def play(lo, n):
                    return [round(self.seq.play("rig", lo + i), 6) for i in range(n)]

                self.assertEqual((play(a.start, 21), play(b.end - 20, 21)), poses)
                closes, opens = play(a.end, 1), play(b.start, 1)
                self.assertNotEqual(closes, opens, "no pose of the other's on its bound")

    def test_a_gap_stays_held_on_a_curve_no_shot_lists_any_more(self):
        """Bug (2026-12-28): a copy over the only shot that listed an object keyed
        on a marker channel let go the hold before another shot."""
        self.scene({"A": (0, 20), "B": (25, 45)}, rig={0: 1, 45: 2}, mark={10: 3, 30: 7})
        self.seq._content_objects = lambda: ["rig"]
        self.assertNotIn("mark", self.seq._gap_hold_seams())
        self.seq.ledger.record_step("mark", 10.0, "auto", "auto")
        self.assertEqual(self.seq._gap_hold_seams()["mark"], [10.0])

    def test_a_slide_that_clears_the_keys_of_a_gap_leaves_them(self):
        self.scene({"A": (0, 40), "B": (90, 120)}, rig={0: 1, 40: 5, 46: 7, 90: 0, 120: 3})
        self.seq.slide_shot(self.sid("B"), 50, None)
        self.assertIn(46.0, self.seq.curves["rig"])

    def test_a_refused_clip_drag_changes_nothing(self):
        """Bug (2026-12-26): refused for two poses the ripple would land on one
        frame, the shot had its new start and lay over the shot before it."""
        self.scene({"A": (0, 20), "B": (25, 50)}, clip={25: 0, 40: 1}, b={0: 0, 30: 5})
        was = self.seq.store.snapshot_bounds(), dict(self.seq.curves["clip"])

        def refuse(*_a, **_k):
            raise ShotBoundaryConflict([])

        self.seq._apply_plan = refuse
        with self.assertRaises(ShotBoundaryConflict):
            self.seq.move_object_in_shot(self.sid("B"), "clip", 25, 40, 10)
        self.assertEqual((self.seq.store.snapshot_bounds(), self.seq.curves["clip"]), was)


class _Keys(ShotSequencer):
    """A curve is its keys, spelled out: ``{t: (value, holds, in, out)}``."""

    @staticmethod
    def _key_times(curve, window=None):
        lo, hi = window or (-math.inf, math.inf)
        return [t for t in sorted(curve) if lo <= t <= hi]

    @classmethod
    def _key_values(cls, curve, lo, hi):
        return [curve[t][0] for t in cls._key_times(curve, (lo, hi))]

    @classmethod
    def _key_shapes(cls, curve, lo, hi):
        return [curve[t][1:] for t in cls._key_times(curve, (lo, hi))]

    @staticmethod
    def _holds_past(curve, last):
        return True


class _Cycling(_Keys):
    """Its keys play again past an end of the curve."""

    @staticmethod
    def _repeats_keys(curve):
        return True


class _SplitGapsHeldScene(_GapsHeldScene, _SplitScene):
    pass


class TestAnEditLeavesHeldGapsToo(TestAnEditLeavesWhatOtherShotsPlay):
    """The same edits where the gaps are held, as in a host."""

    SEQUENCER = _SplitGapsHeldScene
    # They name the keys of gaps that are not held, or a pin that follows its bound.
    test_a_copy_takes_what_its_source_plays_from_outside_it = None
    test_a_gap_stays_held_on_a_curve_no_shot_lists_any_more = None
    test_a_shot_that_grows_as_far_as_the_next_ones_start = None

    def scene(self, shots, **curves):
        super().scene(shots, **curves)
        self.seq.reconcile_system_edits()


class TestAKeyThatHoldsNothing(unittest.TestCase):
    """``_sample_is_redundant``: what may be cut without changing the curve."""

    LEVEL = (True, "level", "level")

    def redundant(self, keys, t, **kw):
        return _Keys._sample_is_redundant(dict(enumerate(keys)), t, **kw)

    def test_a_key_inside_a_hold_is(self):
        self.assertTrue(self.redundant([(1.0, *self.LEVEL)] * 3, 1))

    def test_a_key_of_another_value_is_not(self):
        keys = [(1.0, *self.LEVEL), (1.5, *self.LEVEL), (1.0, *self.LEVEL)]
        self.assertFalse(self.redundant(keys, 1))

    def test_one_that_keeps_a_curved_plateau_flat_is_not(self):
        """The halves facing into the span would bulge without it."""
        curved = (1.0, False, "set", "set")
        self.assertFalse(self.redundant([curved] * 3, 1))

    def test_level_halves_play_the_span_flat(self):
        keys = [
            (1.0, False, "set", "level"),
            (1.0, False, "level", "level"),
            (1.0, False, "level", "set"),
        ]
        self.assertTrue(self.redundant(keys, 1))

    def test_one_the_curve_swings_out_beside_is_not(self):
        """Bug (2026-12-27): beside a step, or between level halves, a key was cut
        for its value alone, and the swing its own halves give went with it."""
        for before, halves, after in (
            ((True, "level", "level"), ("level", "set"), "set"),
            ((False, "set", "level"), ("set", "level"), "level"),
            ((False, "set", "level"), ("level", "set"), "level"),
        ):
            keys = [(1.0, *before), (1.0, False, *halves), (1.0, True, after, "level")]
            self.assertFalse(self.redundant(keys, 1), (before, halves, after))

    def test_a_half_its_neighbor_computes_again_keeps_it(self):
        """The one facing AWAY from the cut: the damage no value shows."""
        for before, after in (("derived", "level"), ("level", "derived")):
            keys = [
                (1.0, True, before, "level"),
                (1.0, True, "level", "level"),
                (1.0, True, "level", after),
            ]
            self.assertFalse(self.redundant(keys, 1), (before, after))

    def test_an_end_key_is_only_where_the_curve_holds_past_it(self):
        keys = [(1.0, *self.LEVEL)] * 3
        for end in (0, 2):
            self.assertTrue(self.redundant(keys, end))
            self.assertFalse(self.redundant(keys, end, terminal=False))
        self.addCleanup(setattr, _Keys, "_holds_past", _Keys.__dict__["_holds_past"])
        _Keys._holds_past = staticmethod(lambda curve, last: not last)
        self.assertTrue(self.redundant(keys, 0))
        self.assertFalse(self.redundant(keys, 2), "it runs on")

    def test_neither_end_key_is_where_the_curve_plays_its_keys_again(self):
        """Bug (2026-12-25): the side the key is on was asked alone, but the
        two end keys time every repeat, on whichever side it plays."""
        keys = dict(enumerate([(1.0, *self.LEVEL)] * 3))
        redundant = [_Cycling._sample_is_redundant(keys, t) for t in range(3)]
        self.assertEqual(redundant, [False, True, False])

    def test_a_curves_only_key_is_not(self):
        self.assertFalse(self.redundant([(1.0, *self.LEVEL)], 0))


class TestWhatAShotsKeysMean(_SequencerTest):
    """The rules over the key hooks, in a scene that fills those alone:
    A [0, 50], B [60, 100], C [110, 150]."""

    SEQUENCER = _KeyedScene

    def setUp(self):
        super().setUp()
        self.seq = self.SEQUENCER()
        for name, (start, end) in zip("ABC", ((0, 50), (60, 100), (110, 150))):
            self.seq.define_shot(name, start, end, objects=["rig"])
        self.b = self.seq.shot_by_name("B")

    def curve(self):
        return self.seq._curve_for_key("rig")

    # ---- what holds a bound

    def test_the_extent_is_the_animators_moving_keys(self):
        self.seq.curves = {"rig": {60.0: 0.0, 70.0: 0.0, 80.0: 3.0, 90.0: 3.0}}
        self.seq.ledger.record_key("rig", 90.0, self.b.shot_id, "end")
        first, last, before, after, on_bound = self.seq._key_extent(self.b, False)
        self.assertEqual((first, last), (70.0, 80.0))
        self.assertEqual((before, after), (None, None))
        self.assertEqual(on_bound, [("rig", 60.0)], "it holds nothing")

    def test_a_curve_that_never_moves_there_holds_no_bound(self):
        self.seq.curves = {"rig": {60.0: 1.0, 75.0: 1.0, 100.0: 1.0, 120.0: 2.0}}
        self.assertEqual(
            self.seq._key_extent(self.b, False), (None, None, None, None, [])
        )

    def test_the_outer_probe_reads_the_shots_own_gap(self):
        self.seq.curves = {"rig": {t: t for t in (55.0, 70.0, 80.0, 105.0, 120.0)}}
        self.assertEqual(self.seq._key_extent(self.b, True)[2:4], (None, 105.0))
        self.assertEqual(self.seq._key_extent(self.b, True, 8.0)[2:4], (55.0, 105.0))
        self.assertEqual(self.seq._key_extent(self.b, True, 4.0)[2:4], (None, None))

    # ---- what is drawn in it

    def test_a_slow_drift_is_one_track_with_its_curves(self):
        """Its motion is below the rate the segments are read at.  Bug: the
        track named no curve, so its clip said no attribute."""
        self.seq.curves = {"rig": {60.0: 0.0, 100.0: 0.1}}
        self.seq._motion_segments = lambda *a, **k: []
        (seg,) = self.seq.collect_object_segments(self.b.shot_id)
        self.assertEqual((seg["start"], seg["end"]), (60.0, 100.0))
        self.assertEqual(seg["curves"], [self.curve()])

    def test_a_still_member_shows_the_animators_few_marks(self):
        self.seq.curves = {"rig": {60.0: 1.0, 70.0: 1.0, 100.0: 1.0}}
        self.seq.ledger.record_key("rig", 100.0, self.b.shot_id, "end")
        marks = self.seq.collect_object_segments(self.b.shot_id)
        self.assertEqual([(m["start"], m["end"]) for m in marks], [(60.0,) * 2, (70.0,) * 2])
        self.seq.curves = {"rig": {float(t): 1.0 for t in range(60, 100, 2)}}
        self.assertEqual(self.seq.collect_object_segments(self.b.shot_id), [], "a bake")

    def test_a_shot_with_no_member_left_is_filled_with_what_moves(self):
        self.seq.curves = {"cam": {60.0: 0.0, 90.0: 5.0}}
        self.seq._shot_nodes = lambda shot: [o for o in shot.objects if o in self.seq.curves]
        self.seq._find_keyed_transforms = lambda lo, hi: ["cam"]
        segs = self.seq.collect_object_segments(self.b.shot_id)
        self.assertEqual([s["obj"] for s in segs], ["cam"])
        self.assertIn("cam", self.b.objects)

    # ---- what goes, and what is refused

    def test_a_refused_cut_keeps_the_claims(self):
        self.seq.curves = {"rig": {60.0: 0.0, 70.0: 1.0, 80.0: 2.0}}
        led = self.seq.ledger
        led.record_key("rig", 60.0, self.b.shot_id, "start")
        locked = _LockedScene(store=self.seq.store)
        locked.curves = self.seq.curves
        self.assertEqual(locked._cut_shot_content(self.b.shot_id), 0)
        self.assertFalse(locked._cut_sample(self.curve(), 60.0, led, "rig"))
        self.assertTrue(led.owns_key("rig", 60.0))
        self.assertEqual(self.seq._cut_shot_content(self.b.shot_id), 1)
        self.assertFalse(led.owns_key("rig", 60.0))

    def test_a_curve_keeps_its_last_two_keys(self):
        self.seq.curves = {"rig": {60.0: 1.0, 70.0: 1.0}}
        self.assertFalse(self.seq._cut_sample(self.curve(), 60.0))
        self.assertEqual(sorted(self.seq.curves["rig"]), [60.0, 70.0])

    def test_a_carried_sample_goes_only_while_it_holds_its_pose(self):
        led = self.seq.ledger
        self.seq.curves = {"rig": {60.0: 1.0, 70.0: 2.0}}
        led.record_key("rig", 60.0, self.b.shot_id, "start")
        self.seq._cut_carried_sample("rig", self.curve(), 60.0, 1.5)
        self.assertEqual(sorted(self.seq.curves["rig"]), [60.0, 70.0], "another pose")
        self.assertTrue(led.owns_key("rig", 60.0))
        self.seq._cut_carried_sample("rig", self.curve(), 60.0, 1.0)
        self.assertEqual(sorted(self.seq.curves["rig"]), [70.0])
        self.assertFalse(led.owns_key("rig", 60.0))
        self.seq._cut_carried_sample("rig", self.curve(), 70.0, 2.0)
        self.assertEqual(sorted(self.seq.curves["rig"]), [70.0], "its last key")

    def test_only_the_key_named_is_cut_a_hair_from_another(self):
        """Bug (2026-12-26): two shots may each keep their own pose a hair
        apart (measured on a production assembly), and cutting the one took
        the other."""
        for cut, left in (
            (lambda curve: self.seq._cut_sample(curve, 60.0002), 60.0),
            (lambda curve: self.seq._cut_sample(curve, 60.0), 60.0002),
            (
                lambda curve: self.seq._cut_carried_sample("rig", curve, 60.0, 2.0),
                60.0002,
            ),
        ):
            self.seq.curves = {"rig": {60.0: 2.0, 60.0002: 2.0, 70.0: 1.0, 80.0: 0.0}}
            cut(self.curve())
            self.assertEqual(sorted(self.seq.curves["rig"]), [left, 70.0, 80.0])

    # ---- what gives way where moved keys land

    def _land(self, keys, times, delta, claimed=()):
        """The curve after a move of *times*, and the claims left on it."""
        self.seq.curves = {"rig": {float(t): v for t, v in keys.items()}}
        self.seq.ledger.forget_curve("rig")
        for t in claimed:
            self.seq.ledger.record_key("rig", t, self.b.shot_id, "start")
        self.seq.move_attribute_keys("rig", None, delta, times)
        return self.seq.curves["rig"], self.seq.ledger.key_times("rig")

    def test_a_hold_in_the_way_is_absorbed(self):
        keys = {100: 5.0, 120: 5.0, 140: 5.0, 150: 9.0, 160: 1.0}
        now, claims = self._land(keys, [140, 150, 160], -20.0, [120.0, 150.0])
        self.assertEqual(now, {100.0: 5.0, 120.0: 5.0, 130.0: 9.0, 140.0: 1.0})
        self.assertEqual(claims, [130.0], "the hold's went with it")

    def test_poses_in_the_way_are_pushed_clear_as_one_block(self):
        """In the direction of travel, by one delta, a key the block would land
        on with it: 130, 135 and 136 keep the frames between them."""
        keys = {110: 1.0, 120: 2.0, 130: 5.0, 135: 8.0, 136: 5.0, 149: 0.0}
        now, claims = self._land(keys, [110, 120], 15.0, [130.0, 136.0, 149.0])
        self.assertEqual(
            now, {125.0: 1.0, 135.0: 2.0, 136.0: 5.0, 141.0: 8.0, 142.0: 5.0, 149.0: 0.0}
        )
        self.assertEqual(claims, [136.0, 142.0, 149.0], "each on its key")
        keys = {0: 3.0, 40: 2.0, 41: 7.0, 60: 1.0, 70: 4.0}
        now, _claims = self._land(keys, [60, 70], -20.0)
        self.assertEqual(now, {0.0: 3.0, 38.0: 2.0, 39.0: 7.0, 40.0: 1.0, 50.0: 4.0})

    def test_a_push_stops_at_the_shots_bound(self):
        """Bug (2026-12-27): on a curve keyed all along it, a push ran on
        through every shot on that side. What has no room before the bound is
        retimed into it, its claims with it, and the bound's pose is keyed."""
        keys = {t: float(t * 7 % 11) for t in range(0, 151, 2)}  # all three shots
        for run, delta in (((80, 100), -5), ((80, 100), -19), ((60, 80), 5), ((62, 80), 18)):
            with self.subTest(run=run, delta=delta):
                times = [t for t in keys if run[0] <= t <= run[1]]
                claimed = 70.0 if delta < 0 else 90.0
                now, claims = self._land(keys, times, float(delta), [claimed])
                stays = [t for t in keys if not 60 < t < 100 and t not in times]
                self.assertEqual({t: now.get(t) for t in stays}, {t: keys[t] for t in stays})
                self.assertEqual([now[t + delta] for t in times], [keys[t] for t in times])
                self.assertEqual(len(now), len(keys), "no pose is lost")
                rest = sorted(t for t in now if t not in stays and t - delta not in times)
                self.assertTrue(all(60 < t < 100 for t in rest), rest)
                self.assertEqual(
                    [now[t] for t in rest],
                    [keys[t] for t in keys if t not in stays and t not in times],
                )
                self.assertEqual([now[t] for t in claims], [keys[claimed]])
        self.seq.ledger.forget_curve("rig")
        now, claims = self._land({0: 1.0, 57: 2.0, 63: 4.0, 80: 5.0, 90: 0.0}, [80, 90], -19.0)
        self.assertEqual(sorted(now), [0.0, 57.0, 60.0, 60.75, 61.0, 71.0])
        self.assertEqual((now[60.0], claims), (3.0, [60.0]), "B's start, pinned")

    def test_a_push_between_shots_that_touch(self):
        """No room before the seam: what is in the way shares the one frame
        past it, and no key of the shot there moves."""
        self.seq = self.SEQUENCER()
        for name, (start, end) in zip("AB", ((0, 40), (40, 80))):
            self.seq.define_shot(name, start, end, objects=["rig"])
        self.b = self.seq.shot_by_name("B")
        keys = {t: float(t * 7 % 11) for t in range(0, 81, 2)}
        now, _claims = self._land(keys, [t for t in keys if t >= 60], -20.0)
        self.assertEqual({t: now.get(t) for t in range(0, 39, 2)}, {t: keys[t] for t in range(0, 39, 2)})
        self.assertEqual([now[t - 20.0] for t in range(60, 81, 2)], [keys[t] for t in range(60, 81, 2)])
        between = [v for t, v in sorted(now.items()) if 39 <= t < 40]
        self.assertEqual(between, [keys[t] for t in range(40, 60, 2)])
        # One key there is pushed a frame, as ever.
        now, _claims = self._land({0: 1.0, 40: 2.0, 60: 5.0, 80: 3.0}, [60, 80], -20.0)
        self.assertEqual(now, {0.0: 1.0, 39.0: 2.0, 40.0: 5.0, 60.0: 3.0})

    def test_a_lone_key_whose_pose_waits_there_merges_into_it(self):
        keys = {0: 0.0, 20: 1.0, 40: 5.0, 41: 5.0, 60: 9.0}
        now, claims = self._land(keys, [20], 20.0, [40.0, 41.0])
        self.assertEqual(now, {0.0: 0.0, 40.0: 1.0, 41.0: 5.0, 60.0: 9.0})
        self.assertEqual(claims, [41.0])
        # On a shot's bound too: the pose has its room there already.
        for shot in self.seq.sorted_shots():
            self.seq.store.remove_shot(shot.shot_id)
        self.seq.define_shot("A", 0, 41, objects=["rig"])
        self.seq.define_shot("B", 41, 80, objects=["rig"])
        now, _claims = self._land(keys, [20], 20.0)
        self.assertEqual(now, {0.0: 0.0, 40.0: 1.0, 41.0: 5.0, 60.0: 9.0})

    def test_some_keys_of_a_run_push_nothing(self):
        """Keys left between them: they take frames, not a region."""
        keys = {0: 1.0, 10: 2.0, 20: 3.0, 25: 6.0, 30: 4.0}
        now, _claims = self._land(keys, [0, 20], 10.0)
        self.assertEqual(now, {10.0: 1.0, 25.0: 6.0, 30.0: 3.0})

    def test_a_run_is_every_key_between_its_first_and_last(self):
        self.seq.curves = {"rig": {10.0: 1.0, 30.0: 2.0, 50.0: 3.0}}

        def run(times):
            return self.seq._is_contiguous_run(self.curve(), times)

        self.assertTrue(run([10.0, 30.0002, 50.0]), "a hair off is the same key")
        self.assertFalse(run([10.0, 50.0]))
        self.assertFalse(run([10.0, 40.0]), "as many keys, but not these")
        self.assertFalse(run([20.0]), "no key there")

    def test_keys_the_scene_keeps_are_claimed_where_they_are(self):
        """Bug (2026-12-25): a hold absorbed or a pose merged in the way of a
        move dropped its claims before anyone knew whether it had gone."""
        self.seq = _LockedScene(store=self.seq.store)
        for keys, times, delta, claimed in (
            ({0: 0.0, 20: 5.0, 30: 5.0, 40: 5.0, 60: 9.0}, [60], -30.0, [30.0]),
            ({0: 0.0, 20: 3.0, 40: 5.0, 41: 5.0, 60: 9.0}, [20], 20.0, [40.0]),
        ):
            now, claims = self._land(keys, times, delta, claimed)
            self.assertEqual(now, {float(t): v for t, v in keys.items()})
            self.assertEqual(claims, claimed)

    def test_what_a_run_plays_is_held_only_where_it_went(self):
        for scene, went in ((_KeyedScene, True), (_LockedScene, False)):
            held = []

            class Scene(scene):
                @classmethod
                def _hold_interior_tangents(cls, *_run, **_claims):
                    return lambda: held.append("put back")

            seq = Scene(store=self.seq.store)
            seq.curves = {"rig": {0.0: 0.0, 20.0: 3.0, 40.0: 5.0}}
            seq.move_attribute_keys("rig", None, 10.0, [0.0, 20.0])
            self.assertEqual(bool(held), went)

    def test_the_envelope_says_which_shot_a_shared_sample_moves_with(self):
        for lo_open, hi_closed, moved in (
            (False, False, [55.0, 65.0, 80.0]),
            (True, True, [50.0, 65.0, 85.0]),
        ):
            self.seq.curves = {"rig": {50.0: 1.0, 60.0: 2.0, 80.0: 3.0}}
            self.seq._move_content_keys(["rig"], 50.0, 80.0, 5.0, lo_open, hi_closed)
            self.assertEqual(sorted(self.seq.curves["rig"]), moved)

    # ---- one object's keys

    def test_a_key_a_hair_off_lands_where_it_was_asked(self):
        self.seq.curves = {"rig": {70.0000002: 1.0, 90.0: 2.0}}
        self.assertEqual(self.seq.move_attribute_keys("rig", None, 5.0, [70.0]), 1)
        self.assertEqual(self.seq.curves["rig"], {75.0: 1.0, 90.0: 2.0})

    def test_a_behaviors_key_is_copied_but_never_moved(self):
        self.seq.curves = {"rig": {70.0: 1.0, 80.0: 2.0}}
        self.seq.ledger.record_authored("rig", 70.0, self.b.shot_id, "fade", "rig")
        self.assertEqual(self.seq.move_attribute_keys("rig", None, 1.0), 1)
        self.assertEqual(sorted(self.seq.curves["rig"]), [70.0, 81.0])
        self.assertEqual(self.seq.copy_attribute_keys("rig", None, 50.0), 2)
        self.assertEqual(sorted(self.seq.curves["rig"]), [70.0, 81.0, 120.0, 131.0])

    def test_a_curve_two_objects_play_is_copied_once(self):
        """Bug (2026-12-27): copied again for the second object, it pushed its
        own first copy aside."""
        self.seq.curves, sent = {"rig": {70.0: 1.0, 80.0: 2.0}}, {}
        how = {"window": (70.0, 80.0), "sent": sent}
        copies = [self.seq.copy_attribute_keys("rig", None, 50.0, **how) for _ in "ab"]
        self.assertEqual(copies, [2, 0])
        self.assertEqual(sorted(self.seq.curves["rig"]), [70.0, 80.0, 120.0, 130.0])

    def test_one_shared_delta_is_a_move_and_mixed_ones_are_not(self):
        calls = []

        class Movers(ShotSequencer):
            @classmethod
            def move_curve_keys(cls, curve, times, delta, **how):
                calls.append(("move", curve, times, delta, how))

            @classmethod
            def recreate_curve_keys(cls, curve, pairs, **how):
                calls.append(("recreate", curve, pairs, how))

        Movers._commit_key_pairs("crv", [(1, 3, 7), (5, 7.0000001, None)], ledger=1)
        Movers._commit_key_pairs("crv", [(1, 3, 7), (5, 8, 7)], ledger=1)
        self.assertEqual(
            calls,
            [
                ("move", "crv", [1, 5], 2, {"ledger": 1}),
                ("recreate", "crv", [(1, 3), (5, 8)], {"ledger": 1}),
            ],
        )

    def test_an_edit_by_hand_is_sorted_into_values_and_moves(self):
        a, b = self.seq.shot_by_name("A").shot_id, self.b.shot_id
        self.seq.ledger.record_authored("rig", 80.0, b, "fade", "rig")
        curves, extents, left, count = self.seq._plan_key_edits(
            [
                ("crv", "rig", [(40.0, 5.0, 0.0), (70.0, -5.0, 2.0), (90.0, 0.0, 1.0)]),
                ("crv", "rig", [(80.0, 3.0, 0.0), (105.0, 1.0, 0.0)]),
            ]
        )
        values, moves = curves["crv"]
        self.assertEqual(values, [(70.0, 2.0), (90.0, 1.0)])
        self.assertEqual(moves, [(40.0, 45.0, a), (70.0, 65.0, b), (105.0, 106.0, None)])
        self.assertEqual(extents, {a: (45.0, 45.0), b: (65.0, 65.0)})
        self.assertEqual((left, count), ({"fade"}, 4))

    def test_a_curve_two_objects_share_is_edited_once(self):
        rows = [(70.0, 5.0, 1.0)]
        curves, *_rest = self.seq._plan_key_edits(
            [("crv", "rig", rows), ("crv", "rig", rows + [(80.0, 5.0, 1.0)])]
        )
        values, moves = curves["crv"]
        self.assertEqual(values, [(70.0, 1.0), (80.0, 1.0)])
        self.assertEqual([m[:2] for m in moves], [(70.0, 75.0), (80.0, 85.0)])

    def test_a_seam_key_is_the_shots_it_moves_into(self):
        a, b = self.seq.shot_by_name("A").shot_id, self.b.shot_id
        self.b.start = 50.0
        self.assertEqual(self.seq._shot_at(50.0, 1.0), b)
        self.assertEqual(self.seq._shot_at(50.0, -1.0), a)
        self.assertEqual(self.seq._shot_at(50.0), a)
        self.assertIsNone(self.seq._shot_at(105.0))

    # ---- the system's samples

    def test_a_sample_follows_its_bound_or_leaves_it(self):
        b = self.b.shot_id
        ramp = {70.0: 0.0, 80.0: 4.0, 100.0: 6.0, 120.0: 9.0}
        for keys, to, follow, left, claimed in (
            (ramp, 96.0, True, [70.0, 80.0, 96.0, 120.0], [96.0]),
            (ramp, 96.0, False, sorted(ramp), []),  # disowned where it is
            (ramp, 80.0, True, sorted(ramp), []),  # its new frame is keyed
            ({**ramp, 80.0: 6.0, 120.0: 6.0}, 96.0, True, [70.0, 80.0, 120.0], []),
            ({70.0: 0.0, 80.0: 4.0}, 96.0, True, [70.0, 80.0], []),  # gone
        ):
            with self.subTest(keys=keys, to=to, follow=follow):
                self.seq.curves = {"rig": dict(keys)}
                self.seq.ledger.release("rig", 0.0, 200.0)
                self.seq.ledger.record_key("rig", 100.0, b, "end")
                self.b.end = to
                self.seq._reconcile_boundary_keys(follow=follow)
                self.assertEqual(sorted(self.seq.curves["rig"]), left)
                self.assertEqual(self.seq.ledger.key_times("rig"), claimed)

    def test_a_curve_the_scene_lost_is_forgotten(self):
        self.seq.ledger.record_key("gone", 100.0, self.b.shot_id, "end")
        self.seq._reconcile_boundary_keys()
        self.assertEqual(self.seq.ledger.key_records("gone"), [])

    def test_a_pin_is_claimed_for_the_first_bound_that_named_it(self):
        self.seq.curves = {"rig": {40.0: 0.0, 120.0: 8.0}}
        a, b = self.seq.shot_by_name("A").shot_id, self.b.shot_id
        pins = {"rig": [(50.0, a, "end"), (50.0, b, "start")], "gone": [(60.0, b, "start")]}
        self.assertEqual(self.seq._pin_bound_keys(pins), 1)
        self.assertEqual(self.seq.curves["rig"][50.0], 1.0)
        self.assertEqual(self.seq.ledger.key_records("rig"), [(50.0, a, "end")])

    # ---- the gaps

    def test_a_gap_is_held_from_the_last_key_before_it(self):
        self.seq.curves = {
            "rig": {10.0: 0.0, 55.0: 1.0, 70.0: 2.0, 90.0: 3.0, 130.0: 4.0},
            "late": {55.0: 0.0, 70.0: 1.0},  # nothing in A to hold
        }
        self.assertEqual(
            self.seq._gap_hold_seams(), {"rig": [55.0, 90.0], "late": [70.0]}
        )

    def test_a_hold_is_taken_back_only_from_the_key_it_was_put_on(self):
        self.seq.curves = {"rig": {10.0: 0.0, 40.0: 1.0, 70.0: 2.0, 90.0: 3.0}}
        taken = []
        self.seq._is_gap_hold = lambda curve, t, claim: t != 70.0
        self.seq._take_back_hold = lambda curve, t, claim: taken.append(t)
        for t in (40.0, 70.0, 90.0, 95.0):  # held still; re-tangented; stale; gone
            self.seq.ledger.record_step("rig", t, "auto", "auto")
        self.assertEqual(self.seq._release_gap_holds({"rig": [40.0]}), 1)
        self.assertEqual(taken, [90.0])
        self.assertEqual(self.seq.ledger.step_times("rig"), [40.0])

    def test_a_gap_with_only_the_systems_sample_is_not_keyed(self):
        self.seq.curves = {"rig": {55.0: 0.0, 105.0: 1.0}}
        self.seq.ledger.record_key("rig", 55.0, self.b.shot_id, "start")
        self.assertEqual(
            self.seq._gaps_keyed([(51.0, 59.0), (101.0, 109.0), (5.0, 1.0)]),
            [False, True, False],
        )

    # ---- two poses on one frame

    def test_two_poses_landing_on_one_frame_are_told_from_one(self):
        self.seq.curves = {"rig": {20.0: 1.0, 50.0: 2.0, 60.0: 5.0, 80.0: 6.0}}
        plan = ShotPlanner.plan_respace(self.seq.store, 0.0, 0.0)
        conflicts, merges = self.seq._pose_collisions(plan)
        self.assertEqual(conflicts, [("rig", 50.0, [2.0, 5.0])])
        self.seq.curves["rig"][60.0] = 2.0
        conflicts, merges = self.seq._pose_collisions(plan)
        self.assertEqual((conflicts, [m[2:] for m in merges]), ([], [(50.0, [60.0], [50.0])]))

    # ---- audio

    def test_audio_runs_to_its_stop_or_the_range(self):
        self.seq._audio_events = lambda: {"vo": [(10.0, 30.0), (140.0, None)]}
        rows = self.seq._collect_audio_sequences(20.0, 150.0)
        self.assertEqual([(r["start"], r["end"]) for r in rows], [(10.0, 30.0), (140.0, 150.0)])
        self.seq._audio_events = lambda: {"vo": [(140.0, 180.0)]}
        self.assertEqual(self.seq._trailing_content_extent(self.seq.shot_by_name("C")), 180.0)


class TestAHeadRemovalIsARippleDelete(_SequencerTest):
    """Room taken off a head is deleted where it is: the start holds, what
    follows the room comes back onto it, and nothing before it moves.

    Bug: the removal slid the shot back and put its start back, so it stopped
    at the shot before (flush, it took back nothing) and whatever the room
    held rode out into the gap.

    A [0, 10], B [10 + gap, 40 + gap] with ten empty frames at its head, then
    C; ``rig`` is one curve shared by all three, so at gap 0 A's closing key
    is on B's start."""

    SEQUENCER = _KeyedScene
    GAPS = (0, 10)

    def scene(self, gap, opens=4.0, **unlisted):
        """B's content opens on *opens*; A closes on 4, which is held up to
        B's content where the two differ."""
        self.gap = gap
        self.seq = self.SEQUENCER()
        self.seq.stepped = ("rig",) if opens != 4.0 else ()
        self.seq.curves = {
            "rig": {
                0.0: 0.0,
                10.0: 4.0,
                20.0 + gap: opens,
                40.0 + gap: 8.0,
                40.0 + 2 * gap: 8.0,
                60.0 + 2 * gap: 1.0,
            },
            **unlisted,
        }
        for name, start, end in (
            ("A", 0, 10),
            ("B", 10 + gap, 40 + gap),
            ("C", 40 + 2 * gap, 60 + 2 * gap),
        ):
            self.seq.define_shot(name, start, end, objects=["rig"])
        self.was = self.shows()

    def shows(self):
        """What each shot's content plays, frame by frame from its end back
        (B's from the end of its room: 20 frames)."""
        return {
            (name, obj): [
                round(self.seq.play(obj, self.seq.shot_by_name(name).end - i), 6)
                for i in range(frames + 1)
            ]
            for name, frames in (("A", 10), ("B", 20), ("C", 20))
            for obj in self.seq.curves
        }

    def remove(self, frames):
        return self.seq.add_shot_space(self.sid("B"), -frames, edge="leading")

    def assertRemoved(self, frames):
        g = self.gap
        self.assertBounds(
            ("A", 0, 10),
            ("B", 10 + g, 40 + g - frames),
            ("C", 40 + 2 * g - frames, 60 + 2 * g - frames),
        )

    def assertPlaysTheSame(self):
        now = self.shows()
        for key, before in self.was.items():
            self.assertEqual(now[key], before, key)

    def test_all_of_it_goes_where_the_poses_agree(self):
        """Flush, the content's first key lands on the frame A closes on."""
        for gap in self.GAPS:
            with self.subTest(gap=gap):
                self.scene(gap)
                self.assertEqual(self.remove(30), (0.0, -10.0))
                self.assertRemoved(10)
                self.assertPlaysTheSame()

    def test_a_shared_frame_is_never_repainted(self):
        """The flush-seam rule: that frame is A's, so content opening on
        another pose keeps one frame of room -- and asking again takes no
        more.  Across a gap the start is B's own, and all of it goes."""
        for gap, taken in ((0, 9), (10, 10)):
            with self.subTest(gap=gap):
                self.scene(gap, opens=6.0)
                self.assertEqual(self.remove(30), (0.0, -float(taken)))
                self.assertRemoved(taken)
                self.assertPlaysTheSame()
                self.assertEqual(self.remove(30), (0.0, 0.0))
                self.assertRemoved(taken)

    def test_part_of_it_goes_exactly_and_the_rest_stays_removable(self):
        """Nothing put in to hold a pose counts as content afterwards."""
        for gap, left in ((0, 1), (10, 2)):
            with self.subTest(gap=gap):
                self.scene(gap, opens=6.0, cam={5.0: 0.0, 55.0 + 2 * gap: 9.0})
                self.assertEqual(self.remove(4), (0.0, -4.0))
                self.assertEqual(self.remove(4), (0.0, -4.0))
                self.assertRemoved(8)
                self.assertPlaysTheSame()
                self.assertEqual(self.remove(4), (0.0, -float(left)))
                self.assertPlaysTheSame()

    def test_motion_into_the_shot_leaves_no_room(self):
        """A curve running from A's closing key to B's first plays from B's
        first frame on, as the trim and the tracks read it."""
        for gap in self.GAPS:
            with self.subTest(gap=gap):
                self.scene(gap, opens=6.0)
                self.seq.stepped = ()
                self.assertEqual(self.remove(30), (0.0, 0.0))
                self.assertRemoved(0)

    def test_a_clip_ending_on_the_seam_is_the_shot_befores(self):
        """A's narration runs to its last frame, which is B's first."""
        self.scene(0)
        clip = {"kind": "audio", "obj": "vo", "start": 2, "end": 10}
        self.seq._collect_audio_sequences = lambda lo, hi: [clip] if lo <= 10 else []
        self.assertEqual(self.remove(30), (0.0, -10.0))

    def test_an_unlisted_objects_key_is_not_empty_room(self):
        """The camera B does not list moves four frames into the room: its
        key is kept, and the removal stops there."""
        for gap, taken in ((0, 3), (10, 4)):
            with self.subTest(gap=gap):
                at = 14.0 + gap
                self.scene(gap, cam={0.0: 0.0, at: 5.0, 60.0 + 2 * gap: 9.0})
                with self.assertLogs("pythontk", "INFO") as said:
                    self.assertEqual(self.remove(30), (0.0, -float(taken)))
                self.assertIn("cam", "".join(said.output))
                self.assertRemoved(taken)
                self.assertEqual(self.seq.curves["cam"][at - taken], 5.0)
                self.assertPlaysTheSame()

    def test_an_unlisted_key_on_the_start_is_kept(self):
        """Across a gap the start is B's own to repaint, unless another
        object is keyed there: then the content lands a frame after it."""
        self.scene(10, cam={0.0: 0.0, 20.0: 5.0, 80.0: 9.0})
        self.assertEqual(self.remove(30), (0.0, -9.0))
        self.assertEqual(self.seq.curves["cam"][20.0], 5.0)
        self.assertPlaysTheSame()

    def test_a_flat_bake_is_no_obstacle(self):
        """A proxy keyed on every other frame at one value plays nothing: the
        room's keys of it go, and it still holds its value."""
        for gap in self.GAPS:
            with self.subTest(gap=gap):
                self.scene(gap, proxy={float(t): 3.0 for t in range(0, 81, 2)})
                self.assertEqual(self.remove(30), (0.0, -10.0))
                self.assertPlaysTheSame()

    def test_an_object_keyed_only_in_the_room_keeps_its_pose(self):
        for gap in self.GAPS:
            with self.subTest(gap=gap):
                self.scene(gap, prop={15.0 + gap: 3.0})
                self.assertEqual(self.remove(30), (0.0, -10.0))
                self.assertEqual(set(self.seq.curves["prop"].values()), {3.0})

    def test_the_gap_before_the_shot_is_left_alone(self):
        """A's lead-out keyed in the gap stays on its frames, and nothing the
        room held rides out into it."""
        self.scene(10, opens=6.0)
        self.seq.curves["rig"][14.0] = 7.0
        self.assertEqual(self.remove(30), (0.0, -10.0))
        self.assertEqual(
            {t: v for t, v in self.seq.curves["rig"].items() if 10 <= t <= 20},
            {10.0: 4.0, 14.0: 7.0, 20.0: 6.0},
        )
        self.assertPlaysTheSame()

    def test_a_start_pin_is_replaced_by_the_content(self):
        """The system's own sample on B's start holds no room, and goes once
        the content is on the start."""
        self.scene(10, opens=6.0)
        self.seq.curves["rig"][20.0] = 4.0
        self.seq.ledger.record_key("rig", 20.0, self.sid("B"), "start")
        self.assertEqual(self.remove(30), (0.0, -10.0))
        self.assertEqual(self.seq.curves["rig"][20.0], 6.0)
        self.assertFalse(self.seq.ledger.owns_key("rig", 20.0))
        self.assertPlaysTheSame()

    def test_a_take_stays_on_its_content(self):
        for gap in self.GAPS:
            with self.subTest(gap=gap):
                self.scene(gap)
                sid = self.sid("B")
                self.seq.store.set_takes(sid, [("Open", 25 + gap, 35 + gap)])
                self.remove(4)
                (take,) = self.seq.store.take_records(self.seq.shot_by_id(sid))
                self.assertEqual((take["start"], take["end"]), (11, 21))

    def test_the_first_shot_leaves_its_lead_in(self):
        self.scene(10)
        self.seq.store.remove_shot(self.sid("A"))
        self.assertEqual(self.remove(30), (0.0, -10.0))
        self.assertBounds(("B", 20, 40), ("C", 50, 70))
        self.assertEqual(sorted(self.seq.curves["rig"])[:3], [0.0, 10.0, 20.0])


class TestAShrinkGivesUpOnlyEmptyFrames(_SequencerTest):
    """An edge moving in (a trim, a plain drag, room taken off a tail) gives up
    frames nothing plays in, whoever is keyed there, and what follows closes on
    the new bound.

    Bug: the start of a flush shot was read as its content, though that frame
    is the shot before's closing pose, so Trim head took nothing.  And the
    keys of an object the shot does not list were not read at all: one on the
    end met the gap's next key on one frame (the hosts refused the edit), and
    any other was left among the next shot's.

    A [0, 50], B [50 + gap, 100 + gap], C after the same gap; ``rig`` is
    listed by all three."""

    SEQUENCER = _KeyedScene
    #: what each edit asks of B: ``(edge, call)``
    TAIL = {
        "trim": lambda seq, sid: seq.trim_shot_to_content(sid, edge="trailing"),
        "drag": lambda seq, sid: seq.resize_shot_bounds(
            sid, seq.shot_by_id(sid).start, seq.shot_by_id(sid).end - 40
        ),
        "space": lambda seq, sid: seq.add_shot_space(sid, -40, edge="trailing"),
    }
    HEAD = {
        "trim": lambda seq, sid: seq.trim_shot_to_content(sid, edge="leading"),
        "drag": lambda seq, sid: seq.resize_shot_bounds(
            sid, seq.shot_by_id(sid).start + 40, seq.shot_by_id(sid).end
        ),
    }

    def scene(self, gap, stepped=(), rig=None, **unlisted):
        """B's own content plays from 20 to 30 frames into it, unless *rig*."""
        self.seq = self.SEQUENCER()
        self.seq.stepped = stepped
        b, c = 50 + gap, 100 + 2 * gap
        self.b = b
        self.seq.curves = {
            "rig": dict(
                rig
                or {
                    10.0: 0.0,
                    50.0: 4.0,
                    b + 20.0: 4.0,
                    b + 30.0: 9.0,
                    c + 10.0: 9.0,
                    c + 20.0: 2.0,
                }
            ),
            **unlisted,
        }
        for name, start in (("A", 0), ("B", b), ("C", c)):
            self.seq.define_shot(name, start, start + 50, objects=["rig"])
        self.was = self.plays(gap)

    def plays(self, gap):
        """``{(shot, object, frame of the shot): pose}``, before any edit."""
        return {
            (name, obj, off): self.seq.play(obj, i * (50 + gap) + off)
            for i, name in enumerate("ABC")
            for obj in self.seq.curves
            for off in range(51)
        }

    def assertPlaysTheSame(self, edge):
        """Every shot, on the frames it kept; a flush shot's first frame is
        the shot before's."""
        shots = self.seq.sorted_shots()
        for i, shot in enumerate(shots):
            gone = 50 - int(shot.end - shot.start) if edge == "head" else 0
            flush = i and shots[i - 1].end == shot.start
            for obj in self.seq.curves:
                for off in range(1 if flush else 0, int(shot.end - shot.start) + 1):
                    self.assertAlmostEqual(
                        self.seq.play(obj, shot.start + off),
                        self.was[shot.name, obj, gone + off],
                        5,
                        (shot.name, obj, off),
                    )

    def animated(self, obj, lo, hi):
        """The animator's keys of *obj* in there: ``{frame: pose}``."""
        times = self.seq._animator_times_in(obj, None, (lo, hi))
        return {t: self.seq.curves[obj][t] for t in times}

    def each(self, calls, *gaps):
        """``(gap, edit, subTest)`` for every edit of *calls* at every gap."""
        return [
            (gap, lambda c=c: c(self.seq, self.sid("B")), self.subTest(gap=gap, how=h))
            for gap in gaps
            for h, c in calls.items()
        ]

    def test_a_flush_heads_room_goes(self):
        """The seam's one key is A's closing pose, which B only holds."""
        for gap, edit, sub in self.each(self.HEAD, 0, 10):
            with sub:
                self.scene(gap)
                edit()
                self.assertBounds(
                    ("A", 20, 70),
                    ("B", 70 + gap, 100 + gap),
                    ("C", 100 + 2 * gap, 150 + 2 * gap),
                )
                self.assertPlaysTheSame("head")

    def test_a_flush_head_opening_on_another_pose_keeps_its_cut(self):
        """The closing rule: one frame holds one pose, so A ends a frame
        before B's first where the two differ."""
        rig = {10.0: 0.0, 50.0: 4.0, 70.0: 6.0, 80.0: 9.0, 110.0: 9.0, 120.0: 2.0}
        for _gap, edit, sub in self.each(self.HEAD, 0):
            with sub:
                self.scene(0, stepped=("rig",), rig=rig)
                edit()
                self.assertBounds(("A", 19, 69), ("B", 70, 100), ("C", 100, 150))
                self.assertPlaysTheSame("head")

    def test_motion_from_the_seam_is_content(self):
        rig = {10.0: 0.0, 50.0: 4.0, 80.0: 9.0, 110.0: 9.0, 120.0: 2.0}
        for _gap, edit, sub in self.each(self.HEAD, 0):
            with sub:
                self.scene(0, rig=rig)
                edit()
                self.assertBounds(("A", 0, 50), ("B", 50, 100), ("C", 100, 150))

    def test_a_key_that_only_holds_on_the_end_opens_the_gap(self):
        """An object B does not list, still through B: its key on the end is
        the pose the gap opens on, and goes along to the new end."""
        for gap, edit, sub in self.each(self.TAIL, 10):
            with sub:
                for stepped in ((), ("lamp",)):
                    self.scene(gap, stepped, lamp={110.0: 1.0, 113.0: 3.0, 140.0: 5.0})
                    edit()
                    self.assertBounds(("A", 0, 50), ("B", 60, 90), ("C", 100, 150))
                    self.assertPlaysTheSame("tail")
                    self.assertEqual(
                        self.animated("lamp", 0, 200),
                        {90.0: 1.0, 93.0: 3.0, 120.0: 5.0},
                    )

    def test_a_key_that_only_holds_on_the_start_closes_the_gap(self):
        for gap, edit, sub in self.each(self.HEAD, 10):
            with sub:
                for stepped in ((), ("lamp",)):
                    self.scene(gap, stepped, lamp={20.0: 5.0, 57.0: 3.0, 60.0: 1.0})
                    edit()
                    self.assertBounds(("A", 20, 70), ("B", 80, 110), ("C", 120, 170))
                    self.assertPlaysTheSame("head")
                    self.assertEqual(
                        self.animated("lamp", 70.5, 200),
                        {77.0: 3.0, 80.0: 1.0},
                    )

    def test_a_tail_stops_where_another_object_still_plays(self):
        for gap, edit, sub in self.each(self.TAIL, 0, 10):
            with sub:
                b = 50.0 + gap
                self.scene(
                    gap,
                    cam={b + 5: 0.0, b + 35: 7.0, b + 40: 7.0, b + 95 + gap: 1.0},
                    stepped=("cam",),
                )
                with self.assertLogs("pythontk", "INFO") as said:
                    edit()
                self.assertIn("cam", "".join(said.output))
                self.assertEqual(self.seq.shot_by_name("B").end, b + 35)
                self.assertPlaysTheSame("tail")

    def test_a_head_stops_where_another_object_plays(self):
        """A held change at its key; a moving one where it starts from."""
        for stepped, at in ((("cam",), 12), ((), 6)):
            for gap, edit, sub in self.each(self.HEAD, 0, 10):
                with sub:
                    b = 50.0 + gap
                    self.scene(gap, stepped, cam={b + 6: 0.0, b + 12: 7.0, b + 70: 1.0})
                    edit()
                    self.assertEqual(self.seq.shot_by_name("B").start, b + at)
                    self.assertPlaysTheSame("head")

    def test_a_fit_still_grows_over_the_keys_before_the_first_shot(self):
        """Read past the start only where the content opens on it."""
        self.scene(0, rig={5.0: 0.0, 40.0: 4.0, 80.0: 9.0})
        self.seq.shot_by_name("A").start = 20.0
        self.seq._key_extent = lambda *a, **k: (40.0, 40.0, 5.0, None, [])
        self.seq.collect_shot_sequences = lambda sid: []
        self.seq.fit_shot_to_content(self.sid("A"), mode="fit", edge="leading")
        self.assertEqual(self.seq.shot_by_name("A").start, 5)

    def test_another_objects_opening_pose_is_content(self):
        """Held from the start's own key, then changed: across a gap that pose
        is the shot's, as a member's is; on a flush seam it is A's."""
        for gap, at in ((0, 9), (10, 0)):
            for how, call in self.HEAD.items():
                with self.subTest(gap=gap, how=how):
                    b = 50.0 + gap
                    self.scene(gap, ("cam",), cam={10.0: 5.0, b: 1.0, b + 9: 8.0})
                    call(self.seq, self.sid("B"))
                    self.assertEqual(self.seq.shot_by_name("B").start, b + at)
                    self.assertPlaysTheSame("head")

    def test_a_still_objects_keys_leave_with_the_frames(self):
        """A pose keyed only in the frames given up is still played."""
        for gap, edit, sub in self.each(self.TAIL, 0, 10):
            with sub:
                b = 50.0 + gap
                self.scene(gap, ("prop",), prop={b + 40: 3.0, b + 45: 3.0, b + 80: 8.0})
                edit()
                self.assertEqual(self.seq.shot_by_name("B").end, b + 30)
                self.assertPlaysTheSame("tail")

    def test_motion_between_two_equal_keys_is_not_empty(self):
        """Bug: the keys alone were compared, so a bounce between two of one
        pose read as a hold, and was cut."""
        for calls, first, bound in ((self.TAIL, 33, 44), (self.HEAD, 6, 6)):
            for gap, edit, sub in self.each(calls, 0, 10):
                with sub:
                    b = 50.0 + gap
                    keys = {b + first: 2.0, b + first + 5: 2.0, b + first + 11: 2.0}
                    self.scene(gap, ball=keys)
                    self.seq.waves = {"ball": 3.0}
                    self.was = self.plays(gap)
                    edit()
                    shot = self.seq.shot_by_name("B")
                    head = calls is self.HEAD
                    self.assertEqual(shot.start if head else shot.end, b + bound)
                    self.assertPlaysTheSame("head" if head else "tail")

    def test_a_drag_stops_at_a_sound(self):
        """As the trim does.  Bug: the later shots ripple from the new bound,
        so a clip the edge passed moved inside its own shot, or lost its
        start.  Music that runs on past both sides holds nothing."""
        for gap, clip, tail, head in (
            (10, (75, 97), 97, 75),
            (10, (0, 400), 90, 80),
            (10, (105, 130), 110, 80),
            (10, (40, 64), 90, 60),
            (0, (40, 50), 80, 70),
        ):
            for calls, bound in ((self.TAIL, tail), (self.HEAD, head)):
                with self.subTest(gap=gap, clip=clip, head=calls is self.HEAD):
                    self.scene(gap)
                    self.seq._collect_audio_sequences = lambda lo, hi, c=clip: [
                        {"kind": "audio", "obj": "vo", "start": c[0], "end": c[1]}
                        for _ in range(c[0] <= hi and c[1] >= lo)
                    ]
                    calls["drag"](self.seq, self.sid("B"))
                    shot = self.seq.shot_by_name("B")
                    self.assertEqual(shot.end if calls is self.TAIL else shot.start, bound)

    def test_an_edge_no_shot_is_beyond_stops_at_the_shots_own_content(self):
        """Nothing lands on the frames before the first shot, or after the
        last, so what another object plays there is not lost."""
        cam = {3.0: 0.0, 40.0: 5.0, 125.0: 1.0, 165.0: 8.0}
        self.scene(10, cam=cam)
        self.assertEqual(self.seq.content_end(self.sid("C")), 140)
        self.TAIL["trim"](self.seq, self.sid("C"))
        self.HEAD["trim"](self.seq, self.sid("A"))
        self.assertBounds(("A", 10, 50), ("B", 60, 110), ("C", 120, 140))
        self.assertEqual({t: self.seq.curves["cam"][t] for t in cam}, cam)

    def test_a_host_that_reads_no_curves_has_none_cut(self):
        """An older host answers the new read with nothing: none is deleted."""
        self.scene(10, lamp={95.0: 1.0, 100.0: 1.0})
        self.seq._curves_keyed_in = lambda objects, window: []
        self.TAIL["trim"](self.seq, self.sid("B"))
        self.assertEqual(len(self.animated("lamp", 0, 200)), 2)

    def test_the_used_end_is_where_the_trim_puts_it(self):
        """Assess reports the tail a trim takes, no more."""
        self.scene(10, ("cam",), cam={65.0: 0.0, 95.0: 7.0, 150.0: 1.0})
        self.assertEqual(self.seq.content_end(self.sid("B")), 95)
        self.TAIL["trim"](self.seq, self.sid("B"))
        self.assertEqual(self.seq.shot_by_name("B").end, 95)


class TestHookContract(_SequencerTest):
    SEQUENCER = _Recording

    def names(self):
        return [c[0] for c in self.seq.calls]

    def test_store_class_is_built(self):
        self.assertIsInstance(self.seq.store, _SceneStore)
        self.assertIsInstance(
            _Recording.from_dict(self.seq.to_dict()).store, _SceneStore
        )

    def test_a_slide_to_a_part_of_a_frame(self):
        """It lands on a frame; one that rounds back onto the shot's own start
        moves nothing (Maya rippled the part of a frame)."""
        self.seq.store.snap_whole_frames = True
        self.seq.calls.clear()
        self.assertEqual(self.seq.slide_shot(self.sid("B"), 15.3), 15)
        self.assertEqual(self.names(), [])
        self.assertEqual(self.seq.slide_shot(self.sid("B"), 17.6), 18)
        self.assertBounds(("A", 1, 10), ("B", 18, 33), ("C", 38, 53))

    def test_a_slide_is_one_plan(self):
        """Bug (2026-12-29): a slide moved its ripple, then its shot: a key the
        two sides of a seam share a segment with stood for a moment another
        length from it, and a handle beside it turned (Blender)."""
        for start, direction, bounds in (
            (18, None, (("A", 1, 10), ("B", 18, 33), ("C", 35, 50))),
            (16, "downstream", (("A", 1, 10), ("B", 16, 31), ("C", 33, 48))),
            (18, "upstream", (("A", 3, 12), ("B", 18, 33), ("C", 33, 48))),
        ):
            with self.subTest(direction=direction):
                self.seq.calls.clear()
                self.seq.slide_shot(self.sid("B"), start, direction, _enforce=False)
                self.assertEqual(self.names().count("apply_plan"), 1)
                self.assertNotIn("move_content", self.names())
                self.assertBounds(*bounds)

    def test_gap_holds_are_enforced_with_a_scene(self):
        self.seq.calls.clear()
        self.seq.reconcile_system_edits()
        self.assertEqual(self.names(), ["seams", "release", "hold"])

    def test_respace_without_a_shot(self):
        seq = _Recording()
        seq.respace(gap=2)
        self.assertEqual(seq.sorted_shots(), [])

    def test_respace_asks_for_gap_retiming(self):
        self.seq.calls.clear()
        self.seq.respace(gap=2)
        self.assertIn(("apply_plan", True), self.seq.calls)

    def test_ripples_do_not_retime_gaps(self):
        self.seq.calls.clear()
        self.seq.resize_shot_bounds(self.sid("A"), 1, 12)
        self.assertEqual(
            [c for c in self.seq.calls if c[0] == "apply_plan"], [("apply_plan", False)]
        )

    def test_scene_edits_are_batched(self):
        """Bug: a slide (the band move, a gap handle's slide) moved its
        ripple and its pivot outside any batch, so Maya re-rendered its
        derived audio once per step."""
        for op in (
            lambda: self.seq.set_shot_start(self.sid("B"), 18),
            lambda: self.seq.slide_shot(self.sid("B"), 16),  # B is at 18 now
            lambda: self.seq.add_shot_space(self.sid("A"), 2, edge="trailing"),
        ):
            self.seq.calls.clear()
            op()
            batch = [c for c in self.seq.calls if c[0] == "batch"]
            self.assertEqual(batch, [("batch", "enter"), ("batch", "exit")])

    def test_sequence_moves_dispatch_by_kind(self):
        """A run's keys are copied (a move then takes the originals out); a sound
        is one placement, and moves."""
        self.seq.calls.clear()
        runs = [
            {"kind": "anim", "obj": "b", "start": 15, "end": 20},
            {"kind": "anim", "obj": "b", "attr": "tx", "start": 16, "end": 20},
            {"kind": "audio", "obj": "trk", "start": 17, "end": 20},
        ]
        self.seq.move_sequences_to_shot(runs, self.sid("C"))
        self.assertEqual(
            [c for c in self.seq.calls if c[0] in ("copy_attr", "move_attr", "move_audio")],
            [
                ("copy_attr", "b", None, 20.0, (15, 20)),
                ("copy_attr", "b", "tx", 20.0, (16, 20)),
                ("move_audio", "trk", 20.0),
            ],
        )

    def test_gap_overhang_is_read_through_the_hook(self):
        self.seq.times = [31.0, 33.0]
        seq = {"kind": "anim", "obj": "b", "start": 20, "end": 30}
        self.seq._absorb_gap_overhang(seq, 35)
        self.assertEqual(seq["end"], 33.0)
        self.assertIn(("animator_times", "b", None, (30.001, 34.999)), self.seq.calls)

    def test_an_overhang_inside_a_shot_is_not_taken(self):
        self.seq.times = [36.0]
        seq = {"kind": "anim", "obj": "b", "start": 20, "end": 30}
        self.seq._absorb_gap_overhang(seq, 40)
        self.assertEqual(seq["end"], 30)

    def test_move_object_in_shot_probes_the_object(self):
        self.seq.calls.clear()
        self.seq.move_object_in_shot(self.sid("B"), "b", 15, 30, 16)
        self.assertEqual(self.seq.calls[0], ("probe", "b"))

    def test_membership_follows_the_segments_with_a_scene(self):
        b = self.sid("B")
        self.seq.segments[b] = [{"obj": "x", "start": 16, "end": 20}]
        self.seq._recompute_shot_objects(b)
        self.assertEqual(self.seq.shot_by_id(b).objects, ["x"])

    def test_empty_room_reads_the_sequences(self):
        b = self.sid("B")
        self.seq.segments[b] = [{"obj": "b", "start": 19, "end": 25}]
        self.assertEqual(self.seq._empty_room(self.seq.shot_by_id(b)), (4.0, 5.0))

    def test_fit_trims_to_the_sequences(self):
        b = self.sid("B")
        self.seq.segments[b] = [{"obj": "b", "start": 18, "end": 25}]
        self.assertEqual(self.seq.fit_shot_to_content(b, mode="trim"), (3.0, -5.0))
        self.assertBounds(("A", 4, 13), ("B", 18, 25), ("C", 30, 45))

    def test_a_run_ending_on_the_next_shots_pin_lands_in_front(self):
        """Found 2026-10-11 by the SOL gap-0 acceptance: at gap 0 a run's
        drawn extent ended on the next shot's claimed start pin -- the
        SYSTEM's sample, on the shared frame -- so Move to Shot read a block
        from BEFORE the destination as one from after it and appended it
        behind the destination's content, where the shot after played it
        (KEYS 78 off over all 81 frames).  The run is the animator's keys."""
        seq = _Recording()
        for name, (start, end) in zip("PQR", ((0, 50), (50, 100), (100, 150))):
            seq.define_shot(name, start, end, objects=["p"])
        q = seq.shot_by_name("Q").shot_id
        seq.segments[q] = [{"obj": "p", "start": 50, "end": 90}]
        seq.times = [0.0, 20.0, 40.0]  # the animator's keys; 50 is Q's pin
        seq.calls.clear()
        seq.move_sequences_to_shot(
            [{"kind": "anim", "obj": "p", "start": 0.0, "end": 50.0}], q
        )
        sent = [c for c in seq.calls if c[0] == "copy_attr"]
        # (Q stands a frame clear of P while it lands, and closes up after.)
        self.assertEqual(sent, [("copy_attr", "p", None, 51.0, (0.0, 40.0))])
        self.assertEqual(seq.shot_by_id(q).start, 50.0)

    def test_markers_are_not_sequences(self):
        b = self.sid("B")
        self.seq.segments[b] = [ShotSequencer._point_segment("b", 20.0)]
        self.assertEqual(self.seq.collect_shot_sequences(b), [])


class TestGapHoldPins(_SequencerTest):
    """A gap hold stops where the next shot starts: before any hold is written
    that shot's start is pinned (``_pin_bound_keys``).

    Bug (BACKLOG 2026-10-04, measured in a fresh Blender 5.1 and mayapy): the
    hold steps the last key before the next shot, and with no key ON that
    shot's start the held value ran on to its first key -- a no-op
    ``respace(gap=20)`` over gaps already 20 changed 4 frames of one shot and
    6 of the next, by up to 7.9 units.  The pin that stops it ran only inside
    a respace that changed a gap's width.
    """

    SEQUENCER = _Recording

    def pins(self):
        return [call[1] for call in self.seq.calls if call[0] == "pin"]

    def test_a_hold_is_stopped_on_the_next_shots_start_before_it_is_written(self):
        self.seq.scans = [{"crv": [12.0]}]  # a key in the A-B gap
        self.seq.calls.clear()
        self.seq._enforce_gap_holds()
        self.assertEqual(self.pins(), [{"crv": [(15.0, self.sid("B"), "start")]}])
        self.assertEqual(
            [call[0] for call in self.seq.calls], ["seams", "pin", "release", "hold"]
        )

    def test_a_seam_inside_its_shot_still_holds_from_there(self):
        """No key in the gap: the seam is A's own last key and the hold starts
        on it, as it always has -- only where the hold STOPS is pinned."""
        self.seq.scans = [{"crv": [8.0]}]
        self.seq.calls.clear()
        self.seq._enforce_gap_holds()
        self.assertEqual(self.pins(), [{"crv": [(15.0, self.sid("B"), "start")]}])
        self.assertEqual(self.seq.calls[-1], ("hold", {"crv": [8.0]}))

    def test_the_seams_are_read_again_while_a_pin_pass_changes_anything(self):
        """A DCC may put a key a hair off the bound ON it instead of pinning
        beside it, which moves a seam: holds go on the seams the last pass
        read."""
        b, c = self.sid("B"), self.sid("C")
        self.seq.scans = [{"crv": [8.0]}, {"crv": [8.0, 32.0]}]
        self.seq.pin_results = [1, 0]
        self.seq.calls.clear()
        self.seq._enforce_gap_holds()
        self.assertEqual(
            self.pins(),
            [
                {"crv": [(15.0, b, "start")]},
                {"crv": [(15.0, b, "start"), (35.0, c, "start")]},
            ],
        )
        self.assertEqual(
            self.seq.calls[-2:],
            [("release", {"crv": [8.0, 32.0]}), ("hold", {"crv": [8.0, 32.0]})],
        )

    def test_a_shots_start_pin_is_never_held(self):
        """A curve that passes through B keyless is pinned on B's start to
        stop the A-B hold, and that pin is then its only key in B -- the
        seam of the B-C gap.  Held, it would hold B still from its first
        frame; the curve has nothing in B to hold."""
        b, c = self.sid("B"), self.sid("C")
        self.seq.ledger.record_key("crv", 15.0, b, "start")
        self.seq.ledger.record_key("thru", 15.0, b, "start")
        self.seq.scans = [{"crv": [8.0, 15.0], "thru": [15.0]}]
        self.seq.calls.clear()
        self.seq._enforce_gap_holds()
        # Not held, but the crossing it opens is ended on B's own end and the
        # next shot's start pinned: the gap after B holds from there on the
        # next pass, and a ripple of C no longer re-times the segment.
        self.assertEqual(
            self.pins()[0],
            {
                "crv": [(15.0, b, "start"), (30.0, b, "end"), (35.0, c, "start")],
                "thru": [(30.0, b, "end"), (35.0, c, "start")],
            },
        )
        self.assertEqual(self.seq.calls[-1], ("hold", {"crv": [8.0]}))

    def test_a_seam_the_system_already_holds_is_not_pinned_again(self):
        """Its key steps, so the span it opens is a hold no pin splits."""
        self.seq.ledger.record_step("crv", 12.0, "auto", "auto")
        self.seq.scans = [{"crv": [12.0], "other": [32.0]}]
        self.seq.calls.clear()
        self.seq._enforce_gap_holds()
        self.assertEqual(self.pins(), [{"other": [(35.0, self.sid("C"), "start")]}])

    def test_without_a_scene_nothing_is_pinned(self):
        self.assertEqual(ShotSequencer()._pin_bound_keys({"crv": [(1.0, 0, "")]}), 0)


class TestGapHoldPinsKeepNoMemory(_SequencerTest):
    """Every gap-hold pass offers every unheld seam its pin, reading the scene
    afresh: it keeps no memory of the last pass.

    A memo of settled seams (tried 2026-10-11 for the New Shot cost) went
    stale whenever the keys changed by any path but the sequencer's own: an
    undo put the curve back without its pin while the memo still called the
    seam settled, and the next edit held the gap on past the next shot's
    start.  The cost is the ``_insert_pins`` hook's to keep low where there is
    nothing to write (mayatk ``_pinnable_frames``, blendertk ``_pinnable``).
    """

    SEQUENCER = _Recording

    def pins(self):
        return [call[1] for call in self.seq.calls if call[0] == "pin"]

    def enforce(self):
        self.seq.calls.clear()
        self.seq._enforce_gap_holds()
        return self.pins()

    def test_a_second_pass_offers_the_same_pins_again(self):
        self.seq.scans = [{"crv": [8.0], "other": [32.0]}]
        first = self.enforce()
        self.assertEqual(
            first,
            [
                {
                    "crv": [(15.0, self.sid("B"), "start")],
                    "other": [(35.0, self.sid("C"), "start")],
                }
            ],
        )
        self.assertEqual(self.enforce(), first, "nothing remembered between passes")

    def test_a_new_shot_offers_every_unheld_gap(self):
        """The hook decides what an untouched gap needs (nothing, cheaply)."""
        self.seq.scans = [{"crv": [8.0], "other": [32.0, 48.0]}]
        self.enforce()
        self.seq.calls.clear()
        new = self.seq.insert_shot("D", 10, gap=10)
        self.assertEqual(
            self.pins(),
            [
                {
                    "crv": [(15.0, self.sid("B"), "start")],
                    "other": [
                        (35.0, self.sid("C"), "start"),
                        (60.0, new.shot_id, "start"),
                    ],
                }
            ],
        )


class TestRespaceHoldsTailsFirst(_SequencerTest):
    """BACKLOG 2026-10-05 (maintainer 2026-10-10: tails keep HOLDING): a
    respace pinned every bound shape-preservingly, so a shot tail the hold had
    not reached yet was pinned where the curve PLAYED ON toward the next
    shot's first key -- after a respace it played on, after any other op it
    held.  The respace now holds every gap BEFORE its plan pins anything, so
    a held tail is a hold segment the pin declines."""

    SEQUENCER = _Recording

    def test_every_gap_is_held_before_the_plan_is_applied(self):
        self.seq.calls.clear()
        self.seq.respace(gap=7)
        names = [call[0] for call in self.seq.calls]
        applied = names.index("apply_plan")
        self.assertEqual(names[:applied], ["seams", "release", "hold"])
        self.assertIn("hold", names[applied:], "and again on the new seams")


class _SeamScene(_Recording):
    """Records which contiguous seams each whole-shot move leaves open --
    through the plan writer as a DCC's does, and the pivot mover."""

    def _apply_plan(self, plan, retime_gaps=False):
        self.calls.append(("opened", self._opened_seams(plan)))
        super()._apply_plan(plan, retime_gaps)

    def _reconcile_boundaries(self, plan):
        self.calls.append(("opened", self._opened_seams(plan)))
        return super()._reconcile_boundaries(plan)


class TestPendingBounds(_SequencerTest):
    """A seam is pinned where a move LEAVES a gap (BACKLOG 2026-10-07): an
    edit that moves its neighbors before it writes its own new bound opens a
    gap for a moment that its next write closes, and declares where it ends
    (``pending_bounds``) so that moment is no split."""

    SEQUENCER = _SeamScene

    def opened(self):
        return [call[1] for call in self.seq.calls if call[0] == "opened"]

    def flush(self, *names):
        """Make each named shot end where the next one starts."""
        for name in names:
            shots = self.seq.sorted_shots()
            i = next(k for k, s in enumerate(shots) if s.name == name)
            self.seq.store.update_shot(shots[i].shot_id, end=shots[i + 1].start)

    def test_nested_blocks_merge_with_the_outer_side_winning(self):
        seq = self.seq
        with seq.pending_bounds({1: (5.0, None)}):
            with seq.pending_bounds({1: (7.0, 9.0), 2: (1.0, 2.0)}):
                self.assertEqual(
                    seq._pending_bounds_map, {1: (5.0, 9.0), 2: (1.0, 2.0)}
                )
            self.assertEqual(seq._pending_bounds_map, {1: (5.0, None)})
        self.assertEqual(seq._pending_bounds_map, {})

    def test_a_declared_bound_closes_the_ripples_moment_of_gap(self):
        """Move to Shot's expansion: the neighbor ripples, then the bound."""
        self.flush("A")
        a, b = self.sid("A"), self.sid("B")
        plan = ShotPlanner.plan_ripple_downstream(self.seq.store, a, 20.0, 5.0)
        self.assertEqual(self.seq._opened_seams(plan), [(a, b, 15.0, 20.0)])
        with self.seq.pending_bounds({a: (1.0, 20.0)}):
            self.assertEqual(self.seq._opened_seams(plan), [])

    def test_a_slide_splits_only_the_seam_it_really_opens(self):
        """B slides +5 flush with C: C ripples first, then B follows -- the
        B|C seam moves whole and is never split; A|B, flush too, is, from
        the FIRST plan on: C's ripple already re-times a segment crossing
        A|B to a key in C (2026-10-11, a production ramp through 30 shots)."""
        self.flush("A", "B")
        a, b = self.sid("A"), self.sid("B")
        self.seq.calls.clear()
        self.seq.move_shot(b, 20)
        reports = self.opened()
        self.assertEqual(reports[0], [(a, b, 15.0, 20.0)], "before C moves")
        self.assertTrue(all(r in ([], [(a, b, 15.0, 20.0)]) for r in reports))

    def test_a_leading_pad_still_opens_its_head_seam(self):
        """Room at B's head is room A's content does not fill -- reported
        from the first plan of the pad on, B|C never."""
        self.flush("A", "B")
        a, b = self.sid("A"), self.sid("B")
        self.seq.calls.clear()
        self.seq.add_shot_space(b, 5, edge="leading")
        reports = self.opened()
        self.assertEqual(reports[0], [(a, b, 15.0, 20.0)])
        self.assertTrue(all(r in ([], [(a, b, 15.0, 20.0)]) for r in reports))


class _MergeScene(_Recording):
    """Records which bounds each boundary-sample pass resolves."""

    def _reconcile_boundary_keys(self, bounds=None, follow=True):
        self.calls.append(("bound_keys", bounds, follow))
        return 0, 0


class TestMergeRetiresItsInnerBounds(_SequencerTest):
    """Every bound a merge makes interior has its claimed samples retired IN
    PLACE -- the keeper's own end included.

    Bug (found 2026-10-05 with the gap-hold pins): the keeper's end sample
    was left to the reconcile, which FOLLOWED it to the merged end -- across
    every key the merge took in.  Measured in a fresh Blender 5.1: a pin on
    A's end carried 40 frames on reshaped 84 frames of the curve.
    """

    SEQUENCER = _MergeScene

    def test_the_keepers_end_is_retired_in_place_not_followed(self):
        a, b = self.sid("A"), self.sid("B")
        self.seq.calls.clear()
        self.seq.merge_shots([b, a])
        self.assertEqual(
            [call for call in self.seq.calls if call[0] == "bound_keys"],
            [
                ("bound_keys", {b: (None, None)}, True),
                ("bound_keys", {a: (1.0, None)}, True),
                ("bound_keys", None, True),  # the reconcile after it
            ],
        )
        self.assertBounds(("A", 1, 30), ("C", 35, 50))


class _VacateScene(_Recording):
    """Records the content cut and the neighbor pose pins put before it."""

    def _cut_shot_content(self, shot_id):
        self.calls.append(("cut", shot_id))
        return 0

    def _pin_bound_poses(self, objects, window, pins, attr=None, **_):
        self.calls.append(("pose_pins", sorted(objects), window, pins, attr))
        return 0

    def _freeze_left_behind(self, objects, window, attr=None):
        self.calls.append(("freeze", sorted(objects), window, attr))
        return 0


class _ClashScene(_Recording):
    """A scene whose named seams hold two different poses: the DCC hook
    answers a read of one shot's end against another's start (as they are
    when it is asked, before anything moves) by name."""

    def __init__(self, *a, **kw):
        self.clashing = set()  # {(preceding name, following name)}
        self.differ = set()  # {(frame_a, frame_b)} read as two poses
        super().__init__(*a, **kw)

    def _poses_differ(self, pairs, objects=None):
        self.calls.append(("clash_check", list(pairs)))
        out = []
        for a, b in pairs:
            if (a, b) in self.differ:
                out.append(True)
                continue
            ends = {s.name for s in self.store.shots if abs(s.end - a) < 1e-6}
            starts = {s.name for s in self.store.shots if abs(s.start - b) < 1e-6}
            out.append(any((x, y) in self.clashing for x in ends for y in starts))
        return out


class TestAClosingSeamStaysOneFrameApartWhereItsPosesDiffer(_SequencerTest):
    """The maintainer's rule (2026-10-11) for every op that closes a seam to
    gap 0 -- delete, the scoped gap collapse, respace to 0: a seam closes
    flush where its two poses (keyed or held) agree and stays exactly one
    frame apart where they differ, never refused and never re-timing a
    shot.  Replaces the respace's refusal (``ShotBoundaryConflict``) and the
    delete's silent hand-over of the next shot's opening (BACKLOG
    2026-10-11, S1 and S2)."""

    SEQUENCER = _ClashScene

    def test_respace_to_zero_leaves_a_disagreeing_seam_one_frame_apart(self):
        self.seq.clashing = {("A", "B")}
        self.seq.respace(gap=0, start_frame=1)
        self.assertBounds(("A", 1, 10), ("B", 11, 26), ("C", 26, 41))

    def test_an_agreeing_seam_closes_flush(self):
        self.seq.respace(gap=0, start_frame=1)
        self.assertBounds(("A", 1, 10), ("B", 10, 25), ("C", 25, 40))

    def test_respacing_twice_is_idempotent(self):
        self.seq.clashing = {("A", "B")}
        self.seq.respace(gap=0, start_frame=1)
        self.seq.respace(gap=0, start_frame=1)
        self.assertBounds(("A", 1, 10), ("B", 11, 26), ("C", 26, 41))
        self.seq.clashing = set()  # the poses now agree: it closes flush
        self.seq.respace(gap=0, start_frame=1)
        self.assertBounds(("A", 1, 10), ("B", 10, 25), ("C", 25, 40))

    def test_a_delete_closing_onto_a_disagreeing_seam_keeps_one_frame(self):
        seq = _ClashScene()
        for name, (start, end) in zip("PQR", ((0, 50), (50, 100), (100, 150))):
            seq.define_shot(name, start, end, objects=[name.lower()])
        seq.clashing = {("P", "R")}
        seq.delete_shot(seq.shot_by_name("Q").shot_id)
        self.assertEqual(
            [(s.name, s.start, s.end) for s in seq.sorted_shots()],
            [("P", 0, 50), ("R", 51, 101)],
        )

    def test_a_scoped_collapse_keeps_one_frame_where_the_poses_differ(self):
        self.seq.clashing = {("A", "B")}
        self.seq.apply_gap(0, scope="end", shot_id=self.sid("A"))
        self.assertBounds(("A", 1, 10), ("B", 11, 26), ("C", 31, 46))

    def test_the_seams_kept_as_straight_cuts_are_reported(self):
        """The maintainer's words (2026-10-12): a seam kept a frame apart is
        a straight cut -- no empty frame between the shots, the gap hold
        stepping the transition."""
        self.seq.clashing = {("A", "B")}
        with self.assertLogs(
            "pythontk.core_utils.engines.shots.shot_sequencer", "INFO"
        ) as logs:
            self.seq.respace(gap=0, start_frame=1)
        self.assertEqual(len(logs.records), 1)
        self.assertIn(
            "1 seam kept as a straight cut (poses differ): A|B", logs.output[0]
        )

    def test_a_band_move_lands_a_frame_short_where_the_poses_differ(self):
        """A body drag is ``move_shot``: B dropped onto A's end."""
        self.seq.clashing = {("A", "B")}
        self.seq.move_shot(self.sid("B"), 10)
        self.assertBounds(("A", 1, 10), ("B", 11, 26), ("C", 31, 46))

    def test_a_band_move_lands_flush_where_the_poses_agree(self):
        self.seq.move_shot(self.sid("B"), 10)
        self.assertBounds(("A", 1, 10), ("B", 10, 25), ("C", 30, 45))

    def test_a_slide_stops_a_frame_short_of_either_neighbour(self):
        """A gap handle's plain drag: the shot alone, clamped by both sides."""
        self.seq.clashing = {("A", "B"), ("B", "C")}
        self.seq.slide_shot(self.sid("B"), 5, direction=None)
        self.assertBounds(("A", 1, 10), ("B", 11, 26), ("C", 35, 50))
        self.seq.slide_shot(self.sid("B"), 40, direction=None)
        self.assertBounds(("A", 1, 10), ("B", 19, 34), ("C", 35, 50))

    def test_a_slide_lands_flush_where_the_poses_agree(self):
        self.seq.slide_shot(self.sid("B"), 20, direction=None)
        self.assertBounds(("A", 1, 10), ("B", 20, 35), ("C", 35, 50))

    def test_a_slide_returns_the_start_it_landed_on(self):
        """What a drag's release reads to say how far the slide got: the asked
        start, short of it where a neighbor held it, the shot's own with no
        room (a gap drag snapped back and nothing was said)."""
        self.seq.clashing = {("A", "B"), ("B", "C")}
        b = self.sid("B")
        self.assertEqual(self.seq.slide_shot(b, 17, direction=None), 17)
        self.assertEqual(self.seq.slide_shot(b, 40, direction=None), 19)
        self.assertEqual(self.seq.slide_shot(b, 40, direction=None), 19)
        self.assertBounds(("A", 1, 10), ("B", 19, 34), ("C", 35, 50))

    def test_a_ctrl_edge_stops_a_frame_short_where_the_poses_differ(self):
        self.seq.clashing = {("A", "B"), ("B", "C")}
        self.seq.set_shot_edge(self.sid("A"), new_end=15, push=True)
        self.seq.set_shot_edge(self.sid("C"), new_start=30, push=True)
        self.assertBounds(("A", 1, 14), ("B", 15, 30), ("C", 31, 50))

    def test_a_ctrl_edge_lands_flush_where_the_poses_agree(self):
        self.seq.set_shot_edge(self.sid("A"), new_end=15, push=True)
        self.seq.set_shot_edge(self.sid("C"), new_start=30, push=True)
        self.assertBounds(("A", 1, 15), ("B", 15, 30), ("C", 30, 50))

    def test_a_shift_edge_stops_a_frame_short_where_the_poses_differ(self):
        """Bug (2026-11-01): it landed flush, and the retimed opening key on the
        closing one, or in Maya 1.7e-7 of a frame after it."""
        self.seq.clashing = {("A", "B"), ("B", "C")}
        self.seq.set_shot_edge(self.sid("A"), new_end=15, scale=True)
        self.seq.set_shot_edge(self.sid("C"), new_start=30, scale=True)
        self.assertBounds(("A", 1, 14), ("B", 15, 30), ("C", 31, 50))

    def test_a_ctrl_edge_pushed_past_the_neighbour_is_no_closing(self):
        """The frames a push takes are the neighbor's content, one pose
        each: the neighbor's facing bound gives way to the edge, as before."""
        self.seq.clashing = {("A", "B")}
        self.seq.set_shot_edge(self.sid("A"), new_end=20, push=True)
        self.assertBounds(("A", 1, 20), ("B", 20, 30), ("C", 35, 50))

    def test_a_plan_leaving_no_seam_flush_reads_no_poses(self):
        """Only a flush seam can put two poses on one frame, so a plan that
        leaves none asks the DCC nothing (each ask reads every curve the plan
        moves: a second of a production delete)."""
        self.seq.clashing = {("A", "B")}
        self.seq.calls.clear()
        self.seq.respace(gap=10, start_frame=1)
        self.assertNotIn("clash_check", [c[0] for c in self.seq.calls])
        self.seq.respace(gap=0, start_frame=1)
        self.assertIn("clash_check", [c[0] for c in self.seq.calls])


class TestAHeadLanding(_SequencerTest):
    """A run from before the destination lands on its first frame (maintainer
    2026-09-23), a frame after the shot before where that one closes on another
    pose (the closing rule, 2026-10-11)."""

    SEQUENCER = _ClashScene

    def send(self):
        self.seq = _ClashScene()
        for name, (start, end) in zip("PQR", ((0, 50), (50, 100), (100, 150))):
            self.seq.define_shot(name, start, end, objects=[name.lower()])
        self.seq.times = [10.0, 30.0]
        run = {"kind": "anim", "obj": "p", "start": 10.0, "end": 30.0}
        return lambda: self.seq.move_sequences_to_shot([run], self.sid("Q"))

    def test_it_keeps_a_frame_where_the_poses_differ(self):
        send = self.send()
        self.seq.differ = {(50.0, 51.0)}  # P's end vs the block, a frame clear
        send()
        self.assertBounds(("P", 0, 50), ("Q", 51, 101), ("R", 101, 151))
        self.assertIn(("copy_attr", "p", None, 41.0, (10.0, 30.0)), self.seq.calls)

    def test_it_is_flush_where_the_poses_agree(self):
        self.send()()
        self.assertBounds(("P", 0, 50), ("Q", 50, 100), ("R", 100, 150))


class _ShrinkScene(_ClashScene):
    """A clash scene that records its pose pins too."""

    def _pin_bound_poses(self, objects, window, pins, attr=None, crossing=False, **_):
        self.calls.append(("pose_pins", window, pins, crossing))
        return 0


class TestAPlainShrinkClosesItsFlushSeam(_SequencerTest):
    """A plain edge shrink (``resize_shot_bounds``) of a shot FLUSH with its
    neighbor pins both poses first -- the shot's on its new bound, the
    neighbor's on the old seam -- and ripples the neighbor onto the new
    bound under the closing rule: flush where they agree, a frame short
    where they differ (BACKLOG 2026-10-11: a ramp crossing the seam keyless
    was compressed between the two shots' keys, SOL "C02_2" 0.096 off)."""

    SEQUENCER = _ShrinkScene

    def setUp(self):
        super().setUp()
        self.seq.shot_by_name("B").start = 10.0  # A [1, 10] | B [10, 30] flush

    def pins(self):
        return [c[2] for c in self.seq.calls if c[0] == "pose_pins"]

    def test_the_next_shot_lands_a_frame_short_where_the_poses_differ(self):
        self.seq.differ = {(6.0, 10.0)}  # A's pose at 6 vs B's at 10
        self.seq.calls.clear()
        self.seq.resize_shot_bounds(self.sid("A"), 1, 6)
        self.assertBounds(("A", 1, 6), ("B", 7, 27), ("C", 32, 47))
        a, b = self.sid("A"), self.sid("B")
        self.assertEqual(self.pins(), [[(6.0, a, "end")], [(10.0, b, "start")]])
        first_move = next(
            i for i, c in enumerate(self.seq.calls) if c[0] == "apply_plan"
        )
        pinned = [i for i, c in enumerate(self.seq.calls) if c[0] == "pose_pins"]
        self.assertLess(pinned[-1], first_move, "pinned before anything moves")

    def test_the_next_shot_lands_flush_where_the_poses_agree(self):
        self.seq.resize_shot_bounds(self.sid("A"), 1, 6)
        self.assertBounds(("A", 1, 6), ("B", 6, 26), ("C", 31, 46))

    def test_a_head_shrink_brings_the_shot_before_on(self):
        self.seq.differ = {(10.0, 14.0)}  # A's pose at 10 vs B's at 14
        self.seq.calls.clear()
        self.seq.resize_shot_bounds(self.sid("B"), 14, 30)
        self.assertBounds(("A", 4, 13), ("B", 14, 30), ("C", 35, 50))
        a, b = self.sid("A"), self.sid("B")
        self.assertEqual(self.pins(), [[(10.0, a, "end")], [(14.0, b, "start")]])

    def test_the_old_seams_claim_is_the_neighbours(self):
        a, b = self.sid("A"), self.sid("B")
        self.seq.ledger.record_key("crv", 10.0, a, "end", stays=True)
        self.seq.differ = {(6.0, 10.0)}
        self.seq.resize_shot_bounds(a, 1, 6)
        self.assertEqual(self.seq.ledger.key_records("crv"), [(10.0, b, "start")])
        self.assertTrue(self.seq.ledger.key_stays("crv", 10.0))

    def test_a_shrink_beside_a_gap_pins_both_sides_and_keeps_the_gap(self):
        """Across a gap nothing closes: the gap keeps its width, and both
        sides of it are pinned (a ramp crossing it keyless was re-timed)."""
        b, c = self.sid("B"), self.sid("C")
        self.seq.calls.clear()
        self.seq.resize_shot_bounds(b, 10, 26)
        self.assertBounds(("A", 1, 10), ("B", 10, 26), ("C", 31, 46))
        self.assertEqual(self.pins(), [[(26.0, b, "end")], [(35.0, c, "start")]])

    def test_a_grow_beside_a_gap_pins_where_the_shot_played_to(self):
        b, c = self.sid("B"), self.sid("C")
        self.seq.calls.clear()
        self.seq.resize_shot_bounds(b, 10, 33)
        self.assertBounds(("A", 1, 10), ("B", 10, 33), ("C", 38, 53))
        self.assertEqual(self.pins(), [[(30.0, b, "end")], [(35.0, c, "start")]])

    def test_a_flush_grow_is_the_splits_to_pin(self):
        self.seq.calls.clear()
        self.seq.resize_shot_bounds(self.sid("A"), 1, 14)
        self.assertEqual(self.pins(), [])


class TestContentLeavingAShotKeepsItsNeighboursPoses(_SequencerTest):
    """Content leaving a shot -- deleted, or sent to another shot -- first
    pins the pose each shot BESIDE it plays at its facing bound, so what the
    removed keys gave those shots (a held last value, the ramp into or out
    of them) stays theirs.

    Bug (found 2026-10-11 by a production scene's acceptance, gap 10):
    deleting a shot whose last key held a curve's value for the rest of the
    timeline left the next shot playing the shot BEFORE's value instead --
    KEYS 78 units off over all 81 frames of "A02", SOLENOID 7.2 over 256 of
    "C02"; Move to Shot of a run out of "A01_2" did the same to "A02"."""

    SEQUENCER = _VacateScene

    def pins(self):
        return [c for c in self.seq.calls if c[0] in ("pose_pins", "cut")]

    def test_a_delete_pins_both_neighbours_before_the_cut(self):
        a, b, c = self.sid("A"), self.sid("B"), self.sid("C")
        self.seq.calls.clear()
        self.seq.delete_shot(b)
        self.assertEqual(
            self.pins(),
            [
                (
                    "pose_pins",
                    ["a", "b", "c", "stray"],  # every curve the closing re-times
                    (14.999, 34.999),  # the cut's window: 35 is C's
                    [(35.0, c, "start"), (10.0, a, "end")],
                    None,
                ),
                ("cut", b),
            ],
        )

    def test_a_delete_keeping_its_content_pins_nothing(self):
        self.seq.calls.clear()
        self.seq.delete_shot(self.sid("B"), delete_contents=False)
        self.assertEqual(self.pins(), [])

    def test_a_delete_pins_its_flush_neighbours_too(self):
        """At gap 0 the bounds a deleted shot shares are its neighbors' once
        it is gone (maintainer 2026-10-11): both are pinned, and where the
        next shot lands is the closing rule's (it was left unpinned, and
        "A02" played the deleted shot's closing pose, KEYS 80 off)."""
        seq = _VacateScene()
        for name, (start, end) in zip("PQR", ((0, 50), (50, 100), (100, 150))):
            seq.define_shot(name, start, end, objects=[name.lower()])
        p, q, r = (seq.shot_by_name(n).shot_id for n in "PQR")
        seq.calls.clear()
        seq.delete_shot(q)
        calls = [c for c in seq.calls if c[0] in ("pose_pins", "cut")]
        self.assertEqual([c[0] for c in calls], ["pose_pins", "cut"])
        self.assertEqual(calls[0][3], [(100.0, r, "start"), (50.0, p, "end")])

    def test_a_next_shot_one_gap_away_is_pinned_whatever_closes(self):
        seq = _VacateScene()
        for name, (start, end) in zip("PQR", ((0, 50), (50, 100), (110, 150))):
            seq.define_shot(name, start, end, objects=[name.lower()])
        p, q, r = (seq.shot_by_name(n).shot_id for n in "PQR")
        seq.calls.clear()
        seq.delete_shot(q)
        self.assertEqual(
            [c[3] for c in seq.calls if c[0] == "pose_pins"],
            [[(110.0, r, "start"), (50.0, p, "end")]],
        )

    def test_move_to_shot_pins_the_poses_the_run_gives_the_shots_beside_it(self):
        a, c = self.sid("A"), self.sid("C")
        self.seq.calls.clear()
        self.seq.move_sequences_to_shot(
            [{"kind": "anim", "obj": "b", "start": 17.0, "end": 28.0}], a
        )
        beside = [(10.0, a, "end"), (35.0, c, "start")]
        pins = ("pose_pins", ["b"], (16.999, 28.001), beside, None)
        writes = [x[0] for x in self.seq.calls].index
        self.assertLess(self.seq.calls.index(pins), writes("apply_plan"))
        self.assertLess(self.seq.calls.index(pins), writes("copy_attr"))

    def test_a_copy_leaves_its_source_as_it_is(self):
        self.seq.calls.clear()
        run = {"kind": "anim", "obj": "b", "start": 17.0, "end": 28.0}
        self.seq.copy_sequences_to_shot([run], self.sid("A"))
        done = [x for x in self.seq.calls if x[0] in ("pose_pins", "freeze")]
        self.assertEqual([x for x in done if x[1] == ["b"]], [], "nothing leaves")

    def test_move_to_shot_holds_what_the_run_leaves_behind_first(self):
        """The keys a run leaves in its source keep the slopes they play
        into their own content (BACKLOG 2026-10-11: the source re-timed up
        to its last stayed key, SOL "A01_2" / "C02")."""
        self.seq.calls.clear()
        self.seq.move_sequences_to_shot(
            [{"kind": "anim", "obj": "b", "start": 17.0, "end": 28.0}], self.sid("A")
        )
        frozen = [x for x in self.seq.calls if x[0] == "freeze"]
        self.assertEqual(frozen, [("freeze", ["b"], (16.999, 28.001), None)])
        first_move = next(
            i
            for i, x in enumerate(self.seq.calls)
            if x[0] in ("copy_attr", "apply_plan")
        )
        self.assertLess(self.seq.calls.index(frozen[0]), first_move)


class _PointClipScene(_Recording):
    """The point-clip hooks over a scripted curve list."""

    def __init__(self, *a, **kw):
        self.mark_curves = []
        super().__init__(*a, **kw)

    def _point_clip_curves(self, obj, t, attr_name=None, shot=None, eps=1e-3):
        self.calls.append(("curves", obj, t, attr_name, shot and shot.name))
        return [(f"{obj}.{curve}", curve) for curve in self.mark_curves]

    def _shift_keys(self, key, curve, times, delta):
        self.calls.append(("shift", key, curve, times, delta))


class TestPointClipDrag(_SequencerTest):
    """A point (stepped) clip is a MARK -- an animator's key on a member that
    holds still in its shot, drawn from its content channels whether the key
    steps or not -- so its drag moves exactly what the mark was drawn from.

    Bug (BACKLOG 2026-10-04): the rule lived in each DCC and they disagreed.
    mayatk moved only keys with a ``step`` out-tangent, so a mark on a plain
    key (a Move to Shot arrival) dragged nothing while the shot still grew to
    enclose the drop; blendertk moved every fcurve keyed on that frame,
    channels the mark never drew included.
    """

    SEQUENCER = _PointClipScene

    def test_the_drag_moves_every_curve_the_mark_was_drawn_from(self):
        self.seq.mark_curves = ["tx", "vis"]
        self.seq.calls.clear()
        self.seq.move_stepped_keys("hold", 20.0, 24.0)
        self.assertEqual(
            self.seq.calls,
            [
                ("curves", "hold", 20.0, None, "B"),  # read in the shot it sits in
                ("shift", "hold.tx", "tx", [20.0], 4.0),
                ("shift", "hold.vis", "vis", [20.0], 4.0),
            ],
        )

    def test_a_behaviors_key_stays_where_its_build_put_it(self):
        self.seq.mark_curves = ["tx", "vis"]
        self.seq.ledger.record_authored("hold.tx", 20.0, 0, "fade", "hold")
        self.seq.calls.clear()
        self.seq.move_stepped_keys("hold", 20.0, 24.0)
        self.assertEqual(
            self.seq.calls[1:], [("shift", "hold.vis", "vis", [20.0], 4.0)]
        )

    def test_a_sub_row_clip_names_its_channel(self):
        self.seq.mark_curves = ["tx"]
        self.seq.calls.clear()
        self.seq.move_stepped_keys("hold", 20.0, 18.0, attr_name="translateX")
        self.assertEqual(self.seq.calls[0], ("curves", "hold", 20.0, "translateX", "B"))

    def test_a_drag_that_goes_nowhere_reads_nothing(self):
        self.seq.mark_curves = ["tx"]
        self.seq.calls.clear()
        self.seq.move_stepped_keys("hold", 20.0, 20.0)
        self.assertEqual(self.seq.calls, [])

    def test_without_a_scene_nothing_moves(self):
        ShotSequencer().move_stepped_keys("hold", 20.0, 24.0)  # no hook, no error


class TestShotEdge(_SequencerTest):
    """``set_shot_edge``: a bound moves and nothing ripples (the Ctrl drag).

    With *push* the edge may cross the neighbor's facing bound, which gives
    way (2026-10-06: Ctrl "would not let me drag to encompass keys in the
    adjacent shot"); a flush neighbor follows a shrink, so the seam moves.
    """

    def test_without_push_the_edge_stops_at_the_neighbour(self):
        self.assertTrue(self.seq.set_shot_edge(self.sid("A"), new_end=20))
        self.assertBounds(("A", 1, 15), ("B", 15, 30), ("C", 35, 50))

    def test_at_a_flush_neighbour_without_push_nothing_moves(self):
        self.seq.set_shot_edge(self.sid("A"), new_end=15)
        self.assertFalse(self.seq.set_shot_edge(self.sid("A"), new_end=22))
        self.assertBounds(("A", 1, 15), ("B", 15, 30), ("C", 35, 50))

    def test_push_crosses_the_neighbour_whose_bound_gives_way(self):
        self.assertTrue(self.seq.set_shot_edge(self.sid("A"), new_end=20, push=True))
        self.assertBounds(("A", 1, 20), ("B", 20, 30), ("C", 35, 50))

    def test_push_leaves_the_neighbour_one_frame(self):
        self.seq.set_shot_edge(self.sid("A"), new_end=45, push=True)
        self.assertBounds(("A", 1, 29), ("B", 29, 30), ("C", 35, 50))

    def test_push_on_the_start_edge(self):
        self.seq.set_shot_edge(self.sid("B"), new_start=5, push=True)
        self.assertBounds(("A", 1, 5), ("B", 5, 30), ("C", 35, 50))

    def test_a_flush_neighbour_follows_a_shrink(self):
        self.seq.set_shot_edge(self.sid("A"), new_end=15)
        self.seq.set_shot_edge(self.sid("A"), new_end=12, push=True)
        self.assertBounds(("A", 1, 12), ("B", 12, 30), ("C", 35, 50))

    def test_a_shrink_beside_a_gap_leaves_the_neighbour(self):
        self.seq.set_shot_edge(self.sid("A"), new_end=6, push=True)
        self.assertBounds(("A", 1, 6), ("B", 15, 30), ("C", 35, 50))

    def test_a_retime_never_pushes(self):
        self.seq.set_shot_edge(self.sid("A"), new_end=20, scale=True, push=True)
        self.assertBounds(("A", 1, 15), ("B", 15, 30), ("C", 35, 50))

    def test_an_edge_past_the_opposite_one_stops_at_zero_duration(self):
        self.seq.set_shot_edge(self.sid("B"), new_end=3)
        self.assertBounds(("A", 1, 10), ("B", 15, 15), ("C", 35, 50))

    def test_both_edges_given_inverted_are_swapped_not_stored_inverted(self):
        """As resize_shot_bounds normalizes: start 28 / end 20 is [20, 28]."""
        self.seq.set_shot_edge(self.sid("B"), new_start=28, new_end=20)
        self.assertBounds(("A", 1, 10), ("B", 20, 28), ("C", 35, 50))

    def test_both_edges_clamped_past_each_other_stop_at_zero_duration(self):
        """Bug: a span asked for wholly past a neighbor was clamped one edge
        at a time, and the clamp carried that edge past the other: B stored
        as [10, 8]."""
        self.assertTrue(self.seq.set_shot_edge(self.sid("B"), new_start=3, new_end=8))
        self.assertBounds(("A", 1, 10), ("B", 10, 10), ("C", 35, 50))

    def test_both_edges_clamped_past_the_next_shot_stop_on_its_start(self):
        """Same bug on the far side: B stored as [40, 35], sorted after C."""
        self.seq.set_shot_edge(self.sid("B"), new_start=40, new_end=60)
        self.assertBounds(("A", 1, 10), ("B", 35, 35), ("C", 35, 50))

    def test_both_edges_pushed_past_each_other_stop_at_zero_duration(self):
        """Same bug with *push*: B stored as [2, 1]."""
        self.seq.set_shot_edge(self.sid("B"), new_start=0, new_end=1, push=True)
        self.assertBounds(("A", 1, 2), ("B", 2, 2), ("C", 35, 50))

    def test_a_change_marks_the_store_dirty(self):
        dirty = []
        self.seq.store.mark_dirty = lambda: dirty.append(True)
        self.seq.set_shot_edge(self.sid("A"), new_end=12)
        self.assertTrue(dirty)


class _RetimeRecorder(ShotSequencer):
    """Bounds only; records each retime handed to the scene."""

    def __init__(self, *a, **kw):
        self.retimes = []
        super().__init__(*a, **kw)

    def scale_shot_keys(self, old_start, old_end, new_start, new_end):
        self.retimes.append((old_start, old_end, new_start, new_end))

    def scale_object_keys(self, obj, old_start, old_end, new_start, new_end):
        self.retimes.append((obj, old_start, old_end, new_start, new_end))


class _LookScene(ShotSequencer):
    """Bounds only, over a scene where each object's curves are ``<obj>_opacity``
    and ``<obj>_visibility``; records each retime and move handed to it."""

    def __init__(self, *a, **kw):
        self.edits = []
        self.keyed = {}  # curve -> the animator's key times on it
        super().__init__(*a, **kw)

    def _ledger_curves(self, obj, attr=None):
        return [f"{obj}_{a}" for a in ("opacity", "visibility") if attr in (None, a)]

    def _animator_times_in(self, obj, attr, window):
        return [
            t
            for crv in self._ledger_curves(obj, attr)
            for t in self.keyed.get(crv, ())
            if window[0] <= t <= window[1]
        ]

    def scale_object_keys(self, obj, old_start, old_end, new_start, new_end):
        self.edits.append(("scale", obj, old_start, old_end, new_start, new_end))

    def move_attribute_keys(self, obj, attr, delta, times=None, window=None):
        self.edits.append(("move", obj, attr, delta, window))
        return 0


class TestAnObjectsEditNamesTheLooksItLeaves(_SequencerTest):
    """One object's keys edited (its clip scaled or moved): the behaviors
    holding a key on its curves inside the span are reported, the hosts'
    movers leaving those keys where they are.

    Bug: a clip's scale or move carried a look's keys with the motion and the
    next build put them back over their take, so the clip split in two there
    and nothing said why.  A take keeps its frames through an object's edit,
    so the look keyed over it keeps its own.
    """

    SEQUENCER = _LookScene

    def setUp(self):
        super().setUp()
        led = self.seq.ledger
        for t in (25, 30):
            led.record_authored("b_opacity", t, self.sid("B"), "hide", "b")
            led.record_authored("b_visibility", t, self.sid("B"), "hide", "b")
        led.record_authored("b_opacity", 18, self.sid("B"), "highlight", "b")
        # Another object's look in the same span, and this one's outside it.
        led.record_authored("c_opacity", 28, self.sid("B"), "show", "c")
        led.record_authored("b_opacity", 40, self.sid("C"), "ghost", "b")
        # The scene's keys: the looks', and the animator's own at 16 and 22.
        self.seq.keyed = {
            "b_opacity": [16, 18, 25, 30, 40],
            "b_visibility": [22, 25, 30],
            "c_opacity": [28],
        }

    def test_the_looks_on_an_objects_curves_in_a_span_are_named(self):
        self.assertEqual(self.seq.looks_on("b", 15, 30), ["hide", "highlight"])
        self.assertEqual(self.seq.looks_on("b", 20, 30), ["hide"])
        self.assertEqual(self.seq.looks_on("b", 31, 39), [])
        self.assertEqual(self.seq.looks_on("c", 15, 30), ["show"])

    def test_one_attribute_narrows_them(self):
        self.assertEqual(self.seq.looks_on("b", 15, 24, attr="opacity"), ["highlight"])
        self.assertEqual(self.seq.looks_on("b", 15, 24, attr="visibility"), [])

    def test_a_scaled_clip_reports_the_looks_it_leaves(self):
        kept = self.seq.resize_object(self.sid("B"), "b", 15, 30, 15, 36)
        self.assertEqual(kept, ["hide", "highlight"])
        self.assertEqual(self.seq.edits, [("scale", "b", 15, 30, 15, 36)])

    def test_a_moved_clip_reports_the_looks_it_leaves(self):
        kept = self.seq.move_object_in_shot(self.sid("B"), "b", 20, 30, 18)
        self.assertEqual(kept, ["hide"])
        self.assertEqual(self.seq.edits, [("move", "b", None, -2, (20, 30))])
        self.assertEqual(self.seq.move_object_keys("b", 15, 19, 16), ["highlight"])

    def test_a_span_of_looks_alone_has_nothing_to_move(self):
        self.assertTrue(self.seq.only_looks_on("b", 25, 30))
        self.assertTrue(self.seq.only_looks_on("b", 18, 18, attr="opacity"))
        self.assertFalse(self.seq.only_looks_on("b", 20, 30), "the key at 22 moves")
        self.assertTrue(self.seq.only_looks_on("b", 20, 30, attr="opacity"))
        self.assertFalse(self.seq.only_looks_on("b", 31, 39), "no look, no claim")

    def test_a_bound_sample_under_a_look_is_not_counted_twice(self):
        """A key the system claims twice (a look on a shot's bound) is one key."""
        self.seq.ledger.record_key("b_opacity", 30, self.sid("B"), "end")
        self.seq.keyed["b_opacity"] = [16, 18, 25, 40]  # 30 is no animator key now
        self.seq.keyed["b_visibility"] = [22, 25, 28, 30]
        self.assertFalse(self.seq.only_looks_on("b", 25, 30), "the key at 28 moves")

    def test_a_clip_of_looks_alone_is_not_moved_and_no_bound_grows(self):
        kept = self.seq.move_object_in_shot(self.sid("B"), "b", 25, 30, 32)
        self.assertEqual(kept, ["hide"])
        self.assertEqual(self.seq.resize_object(self.sid("B"), "b", 25, 30, 25, 45), ["hide"])
        self.assertEqual(self.seq.edits, [])
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50))

    def test_a_sequence_names_its_looks_by_its_span_or_its_named_keys(self):
        run = {"kind": "anim", "obj": "b", "start": 20, "end": 30}
        self.assertEqual(self.seq.sequence_looks(run), (["hide"], False))
        self.assertEqual(self.seq.sequence_looks(dict(run, start=25)), (["hide"], True))
        keys = dict(run, attr="opacity", times=[18, 25])
        self.assertEqual(self.seq.sequence_looks(keys), (["hide", "highlight"], True))
        self.assertEqual(
            self.seq.sequence_looks(dict(keys, times=[16, 18])), (["highlight"], False)
        )
        self.assertEqual(
            self.seq.sequence_looks({"kind": "audio", "obj": "b", "start": 20, "end": 30}),
            ([], False),
        )

    def test_move_to_shot_sends_no_sequence_of_looks_alone(self):
        """Sent, it moved no key and still listed the object in the destination."""
        run = {"kind": "anim", "obj": "b", "start": 25, "end": 30}
        left = self.seq.move_sequences_to_shot([run], self.sid("C"))
        self.assertEqual(left, ["hide"])
        self.assertEqual(self.seq.edits, [])
        self.assertNotIn("b", self.seq.shot_by_id(self.sid("C")).objects)
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 50))

    def test_a_span_no_behavior_keyed_reports_nothing(self):
        self.assertEqual(self.seq.resize_object(self.sid("A"), "a", 1, 10, 1, 8), [])
        self.assertEqual(self.seq.move_object_in_shot(self.sid("A"), "a", 1, 5, 3), [])

    def test_a_host_that_names_no_curves_reports_nothing(self):
        self.seq._ledger_curves = lambda obj, attr=None: []
        self.assertEqual(
            self.seq.resize_object(self.sid("B"), "b", 15, 30, 15, 36), []
        )


class TestARetimeKeepsAFrame(_SequencerTest):
    """A retime squeezed under one frame stops at one, as an editor's clip
    stops at its least length; the edge that moved further gives way.

    Bug: retimed into no span, every key landed on one frame and each curve
    kept one of them.  A [1, 10] Shift-dragged past its start (a gap's left
    edge, which the overlay does not hold at the shot's start) was stored
    [1, 1] and its keys retimed [1, 10] -> [1, 1].
    """

    SEQUENCER = _RetimeRecorder

    def test_a_shift_end_edge_past_the_start_stops_a_frame_from_it(self):
        self.assertTrue(self.seq.set_shot_edge(self.sid("A"), new_end=-5, scale=True))
        self.assertBounds(("A", 1, 2), ("B", 15, 30), ("C", 35, 50))
        self.assertEqual(self.seq.retimes, [(1, 10, 1, 2)])

    def test_a_shift_start_edge_past_the_end_stops_a_frame_from_it(self):
        self.assertTrue(self.seq.set_shot_edge(self.sid("B"), new_start=40, scale=True))
        self.assertBounds(("A", 1, 10), ("B", 29, 30), ("C", 35, 50))
        self.assertEqual(self.seq.retimes, [(15, 30, 29, 30)])

    def test_both_shift_edges_clamped_onto_a_neighbour_keep_a_frame(self):
        """The clamp carried both edges onto C's start; the start gives way."""
        self.seq.set_shot_edge(self.sid("B"), new_start=40, new_end=60, scale=True)
        self.assertBounds(("A", 1, 10), ("B", 34, 35), ("C", 35, 50))
        self.assertEqual(self.seq.retimes, [(15, 30, 34, 35)])

    def test_a_bound_only_edge_still_stops_at_zero_duration(self):
        """No key moves, so nothing collapses (TestShotEdge pins the bounds)."""
        self.seq.set_shot_edge(self.sid("B"), new_end=3)
        self.assertBounds(("A", 1, 10), ("B", 15, 15), ("C", 35, 50))
        self.assertEqual(self.seq.retimes, [])

    def test_resize_shot_to_a_point_keeps_a_frame(self):
        self.seq.resize_shot(self.sid("B"), 20, 20)
        self.assertBounds(("A", 6, 15), ("B", 20, 21), ("C", 26, 41))
        self.assertEqual(self.seq.retimes, [(15, 30, 20, 21)])

    def test_resize_object_to_a_point_keeps_a_frame(self):
        self.seq.resize_object(self.sid("B"), "b", 15, 30, 20, 20)
        self.assertEqual(self.seq.retimes, [("b", 15, 30, 20, 21)])

    def test_resize_object_normalizes_an_inverted_range(self):
        """As resize_shot does: a reversed span would play the keys backwards."""
        self.seq.resize_object(self.sid("B"), "b", 15, 30, 25, 18)
        self.assertEqual(self.seq.retimes, [("b", 15, 30, 18, 25)])

    def test_a_shot_already_under_a_frame_is_not_grown_by_the_floor(self):
        """The floor is the shot's own span where that is less: a drag that
        shrinks never grows it."""
        self.seq.set_shot_edge(self.sid("B"), new_end=3)  # B [15, 15]
        self.assertFalse(self.seq.set_shot_edge(self.sid("B"), new_start=20, scale=True))
        self.assertBounds(("A", 1, 10), ("B", 15, 15), ("C", 35, 50))
        self.assertEqual(self.seq.retimes, [])


class _EdgeScene(_Recording):
    """Objects that MOVE over a frame window each (``movers``)."""

    def __init__(self, *a, **kw):
        self.movers = {}
        super().__init__(*a, **kw)

    def _find_keyed_transforms(self, start, end, **kwargs):
        return sorted(
            name for name, (lo, hi) in self.movers.items() if lo < end and hi > start
        )

    def collect_object_segments(self, shot_id, **kwargs):
        shot = self.shot_by_id(shot_id)
        return [
            {"obj": name}
            for name, (lo, hi) in self.movers.items()
            if name in shot.objects and lo < shot.end and hi > shot.start
        ]


class TestShotEdgeMembers(_SequencerTest):
    """The keys a bound hands over take their objects' membership with them."""

    SEQUENCER = _EdgeScene

    def objects(self, name):
        return sorted(self.seq.shot_by_name(name).objects)

    def test_keyed_transforms_reads_the_hosts_hook(self):
        """The public reader a panel lists a range's movers with is the
        adapter's ``_find_keyed_transforms``, keywords and all."""
        self.seq.movers = {"b": (21, 30), "a": (1, 5)}
        self.assertEqual(self.seq.keyed_transforms(20, 40), ["b"])
        self.assertEqual(self.seq.keyed_transforms(0, 40, evaluated=True), ["a", "b"])

    def test_a_push_adopts_what_moves_in_the_frames_taken(self):
        self.seq.movers = {"b": (21, 30), "b_head": (16, 19)}
        self.seq.store.update_shot(self.sid("B"), objects=["b", "b_head"])
        self.seq.set_shot_edge(self.sid("A"), new_end=20, push=True)
        self.assertEqual(self.objects("A"), ["a", "b_head"])
        self.assertEqual(self.objects("B"), ["b"], "it no longer moves in B")

    def test_a_member_moving_on_both_sides_belongs_to_both(self):
        self.seq.movers = {"b": (15, 30)}
        self.seq.set_shot_edge(self.sid("A"), new_end=20, push=True)
        self.assertEqual(self.objects("A"), ["a", "b"])
        self.assertEqual(self.objects("B"), ["b"])

    def test_a_flush_shrink_hands_the_tail_to_the_neighbour(self):
        self.seq.movers = {"a": (1, 9), "a_tail": (12, 15)}
        self.seq.store.update_shot(self.sid("A"), objects=["a", "a_tail"])
        self.seq.set_shot_edge(self.sid("A"), new_end=15)
        self.seq.set_shot_edge(self.sid("A"), new_end=11, push=True)
        self.assertEqual(self.objects("A"), ["a"])
        self.assertEqual(self.objects("B"), ["a_tail", "b"])

    def test_a_grow_into_the_gap_adopts_what_moves_there(self):
        self.seq.movers = {"lead_out": (11, 13)}
        self.seq.set_shot_edge(self.sid("A"), new_end=14)
        self.assertEqual(self.objects("A"), ["a", "lead_out"])

    def test_a_retime_leaves_membership_alone(self):
        self.seq.movers = {"lead_out": (11, 13)}
        self.seq.set_shot_edge(self.sid("A"), new_end=14, scale=True)
        self.assertEqual(self.objects("A"), ["a"])


class TestCopySequences(_SequencerTest):
    """``copy_sequences_to_shot``: Move to Shot's placement, the keys copied --
    the source keeps its content and its members, and audio is not copied."""

    SEQUENCER = _Recording

    def test_a_copy_lands_where_a_move_would_and_leaves_the_source(self):
        a, c = self.sid("A"), self.sid("C")
        self.seq.calls.clear()
        self.seq.copy_sequences_to_shot(
            [
                {"kind": "anim", "obj": "a", "start": 2, "end": 8},
                {"kind": "audio", "obj": "trk", "start": 2, "end": 8},
            ],
            c,
        )
        writes = ("copy_attr", "move_attr", "move_audio")
        self.assertEqual(
            [call for call in self.seq.calls if call[0] in writes],
            [("copy_attr", "a", None, 33.0, (2, 8))],
        )
        self.assertEqual(self.seq.shot_by_id(a).objects, ["a"], "the source keeps it")
        self.assertEqual(self.seq.shot_by_id(c).objects, ["a", "c"])

    def test_a_copy_of_audio_alone_does_nothing(self):
        self.seq.calls.clear()
        self.seq.copy_sequences_to_shot(
            [{"kind": "audio", "obj": "trk", "start": 2, "end": 8}], self.sid("C")
        )
        self.assertEqual(self.seq.calls, [])


class _ReplaceScene(_VacateScene):
    """Runs that ride their shots (``runs``: ``{shot id: [(obj, from, to)]}``,
    offsets from the shot's start), and the copy hook recorded."""

    def __init__(self, *a, **kw):
        self.runs = {}
        super().__init__(*a, **kw)

    def collect_object_segments(self, shot_id, **kwargs):
        shot = self.shot_by_id(shot_id)
        return [
            {"obj": obj, "start": shot.start + lo, "end": shot.start + hi}
            for obj, lo, hi in self.runs.get(shot_id, ())
        ]

    def _cut_shot_content(self, shot_id):
        self.runs.pop(shot_id, None)
        return super()._cut_shot_content(shot_id)


class TestCopyShotContent(_SequencerTest):
    """``copy_shot_content``: the destination's animation is replaced by the
    source's -- its own keys cut, the source's length taken, the source's
    runs copied at the same offsets from its start -- and its record stays."""

    SEQUENCER = _ReplaceScene

    def writes(self):
        return [c for c in self.seq.calls if c[0] in ("cut", "copy_attr")]

    def test_a_later_source_replaces_an_earlier_shot(self):
        a, c = self.sid("A"), self.sid("C")
        self.seq.store.update_shot(
            a, description="intro", metadata={"step": "1"}, objects=["a", "doc_a"]
        )
        self.seq.runs = {a: [("a", 0, 9)], c: [("c", 0, 15)]}
        self.seq.calls.clear()
        self.assertEqual(self.seq.copy_shot_content(c, a), 1)
        # A takes C's 15 frames; B and C ripple by 6 -- and the copy reads C
        # where the ripple left it.
        self.assertBounds(("A", 1, 16), ("B", 21, 36), ("C", 41, 56))
        self.assertEqual(
            self.writes(), [("cut", a), ("copy_attr", "c", None, -40.0, (41, 56))]
        )
        shot = self.seq.shot_by_id(a)
        self.assertEqual(
            (shot.name, shot.description, shot.metadata, shot.objects),
            # Its animated member gave way; the manifest's one stayed.
            ("A", "intro", {"step": "1"}, ["c", "doc_a"]),
        )
        self.assertEqual(self.seq.shot_by_id(c).objects, ["c"], "the source keeps it")

    def test_an_earlier_source_replaces_a_later_shot(self):
        a, c = self.sid("A"), self.sid("C")
        self.seq.runs = {a: [("a", 2, 8)]}
        self.seq.calls.clear()
        self.seq.copy_shot_content(a, c)
        self.assertBounds(("A", 1, 10), ("B", 15, 30), ("C", 35, 44))
        self.assertEqual(
            # The whole shot: a hold it opens or closes on is copied too.
            self.writes(), [("cut", c), ("copy_attr", "a", None, 34.0, (1, 10))]
        )

    def test_a_shot_cannot_replace_itself(self):
        with self.assertRaisesRegex(ValueError, "its own"):
            self.seq.copy_shot_content(self.sid("A"), self.sid("A"))
        self.assertEqual(self.writes(), [])


class TestSwapPlaceMembers(_SequencerTest):
    """With metadata retained, a swap leaves the members a shot does not
    animate in the place (they are the step's), and the animated ones travel
    with their keys."""

    SEQUENCER = _Recording

    def test_unanimated_members_stay_with_the_retained_metadata(self):
        store = self.seq.store
        a, c = self.sid("A"), self.sid("C")
        store.update_shot(a, objects=["a", "doc_a"], metadata={"step": "1"})
        store.update_shot(c, objects=["c", "doc_c"], metadata={"step": "3"})
        self.seq.segments = {a: [{"obj": "a"}], c: [{"obj": "c"}]}
        self.seq.swap_shots(a, c, retain=("metadata",))
        shot_a, shot_c = self.seq.shot_by_id(a), self.seq.shot_by_id(c)
        self.assertEqual(
            (shot_a.objects, shot_a.metadata), (["a", "doc_c"], {"step": "3"})
        )
        self.assertEqual(
            (shot_c.objects, shot_c.metadata), (["c", "doc_a"], {"step": "1"})
        )

    def test_a_member_keyed_only_with_holds_travels_with_its_keys(self):
        """A lone flat key (a render-effect off-state) is content: motion-only
        segments would leave its member behind while its key moved."""
        store = self.seq.store
        a, c = self.sid("A"), self.sid("C")
        store.update_shot(a, objects=["a", "flat_a"])
        holds = {a: [{"obj": "flat_a"}]}
        base = self.seq.collect_object_segments

        def segments(shot_id, ignore_holds=True, **kw):
            extra = [] if ignore_holds else holds.get(shot_id, [])
            return base(shot_id, **kw) + extra

        self.seq.collect_object_segments = segments
        self.seq.swap_shots(a, c, retain=("metadata",))
        # flat_a went with its key; the keyless "a" and "c" stayed in place.
        self.assertEqual(self.seq.shot_by_id(a).objects, ["c", "flat_a"])
        self.assertEqual(self.seq.shot_by_id(c).objects, ["a"])

    def test_without_metadata_retained_every_member_travels(self):
        store = self.seq.store
        a, c = self.sid("A"), self.sid("C")
        store.update_shot(a, objects=["a", "doc_a"])
        self.seq.segments = {a: [{"obj": "a"}], c: [{"obj": "c"}]}
        self.seq.swap_shots(a, c, retain=("name",))
        self.assertEqual(self.seq.shot_by_id(a).objects, ["a", "doc_a"])


class TestTakesKeepTheirContent(_SequencerTest):
    """A take is a span of its shot's content, counted from the shot's start:
    every edit that writes a bound keeps each take on the frames it plays (or
    carries it with the content), drops one left no room and says so, and
    never ships a clip of no length.  A01 [0, 100] takes A01_1 [10-40],
    A01_2 [60-90]; A02 [110, 200] takes A02_1 [120-150], A02_2 [150-190]."""

    def setUp(self):
        super().setUp()
        self.seq = ShotSequencer()
        self.seq.store.snap_whole_frames = False
        a = self.seq.define_shot("A01", 0, 100)
        b = self.seq.define_shot("A02", 110, 200)
        self.seq.store.set_takes(a.shot_id, [("A01_1", 10, 40), ("A01_2", 60, 90)])
        self.seq.store.set_takes(b.shot_id, [("A02_1", 120, 150), ("A02_2", 150, 190)])
        ShotStore.set_active(self.seq.store)

    def takes(self, name):
        return self.seq.store.takes_of(self.seq.shot_by_name(name))

    def test_a_pushed_neighbour_keeps_its_takes_on_their_frames(self):
        """Bug: ``set_shot_edge(push=True)`` wrote the neighbor's facing
        bound with no rebase, so A02's takes moved with its start though its
        content did not: [130-160], [160-190] for content at [120-150],
        [150-190].
        Fixed: 2026-11-26"""
        self.seq.set_shot_edge(self.sid("A01"), new_end=130, push=True)
        self.assertBounds(("A01", 0, 130), ("A02", 130, 200))
        self.assertEqual(self.takes("A02"), [("A02_1", 130, 150), ("A02_2", 150, 190)])
        self.seq.set_shot_edge(self.sid("A02"), new_start=70, push=True)
        self.assertBounds(("A01", 0, 70), ("A02", 70, 200))
        self.assertEqual(self.takes("A01"), [("A01_1", 10, 40), ("A01_2", 60, 70)])

    def test_every_bound_edit_keeps_the_takes_on_their_content(self):
        """Each sequencer edit a scene-free sequencer drives, from the takes
        above: a resize that leaves the keys keeps the frames, a retime
        scales them, a move or a ripple carries them."""
        cases = (
            (
                "resize_shot_bounds",
                lambda s, a: s.resize_shot_bounds(a, 5, 95),
                [(10, 40), (60, 90)],
            ),
            (
                "resize_shot",
                lambda s, a: s.resize_shot(a, 0, 200),
                [(20, 80), (120, 180)],
            ),
            ("move_shot", lambda s, a: s.move_shot(a, 50), [(60, 90), (110, 140)]),
            (
                "add_shot_space leading",
                lambda s, a: s.add_shot_space(a, 10, "leading"),
                [(20, 50), (70, 100)],
            ),
            (
                "add_shot_space trailing",
                lambda s, a: s.add_shot_space(a, -20, "trailing"),
                [(10, 40), (60, 80)],
            ),
            (
                "set_shot_edge",
                lambda s, a: s.set_shot_edge(a, new_start=20),
                [(20, 40), (60, 90)],
            ),
            (
                "set_shot_edge scaled",
                lambda s, a: s.set_shot_edge(a, new_end=50, scale=True),
                [(5, 20), (30, 45)],
            ),
        )
        for label, edit, spans in cases:
            with self.subTest(label):
                self.setUp()
                edit(self.seq, self.sid("A01"))
                self.assertEqual(
                    self.takes("A01"), [("A01_1",) + spans[0], ("A01_2",) + spans[1]]
                )
                self.assertEqual(
                    [t["name"] for t in ShotStore.declared_takes()],
                    ["A01_1", "A01_2", "A02_1", "A02_2"],
                )

    def test_a_trim_that_leaves_a_take_no_room_drops_it(self):
        with self.assertLogs("pythontk.core_utils.engines.shots.shot_model", "WARNING"):
            self.seq.add_shot_space(self.sid("A01"), -45, "trailing")
        self.assertEqual(self.takes("A01"), [("A01_1", 10, 40)])
        self.assertNotIn("A01_2", [t["name"] for t in ShotStore.declared_takes()])

    def test_every_bound_write_is_a_rebase_or_says_why_none_is_needed(self):
        """A sweep of the module: each method writing a shot's ``start`` or
        ``end`` itself either rebases the takes, or is listed here with why
        they need none.  A new bound write fails until it is decided."""
        import ast
        import inspect

        from pythontk.core_utils.engines.shots import shot_sequencer

        grows_end = {  # the start stays and the end only grows: every take stays inside
            "_open_tail",
        }
        writers = set()
        tree = ast.parse(inspect.getsource(shot_sequencer.ShotSequencer))
        for method in ast.walk(tree):
            if not isinstance(method, ast.FunctionDef):
                continue
            for node in ast.walk(method):
                targets = node.targets if isinstance(node, ast.Assign) else []
                for target in targets:
                    elts = target.elts if isinstance(target, ast.Tuple) else [target]
                    if any(
                        isinstance(e, ast.Attribute) and e.attr in ("start", "end")
                        for e in elts
                    ):
                        writers.add(method.name)
        rebasing = writers - grows_end
        self.assertTrue(
            grows_end <= writers,
            "a listed method no longer writes a bound: drop it",
        )
        for name in sorted(rebasing):
            with self.subTest(name):
                source = inspect.getsource(getattr(shot_sequencer.ShotSequencer, name))
                self.assertIn(
                    "rebase_takes",
                    source,
                    f"{name} writes a bound: rebase the takes, or list why not",
                )

    def test_a_merge_keeps_every_take_of_the_shots_it_fuses(self):
        """Bug: ``merge_shots`` removed the absorbed shots and grew the
        keeper, so A02's takes went with it: [0, 200] declared only A01's
        takes and the export range (0, 100), frames 110-200 in no clip.
        Each take is carried at its frames under its name.
        Fixed: 2026-11-26"""
        kept = self.seq.merge_shots([self.sid("A02"), self.sid("A01")])
        self.assertEqual((kept.name, kept.start, kept.end), ("A01", 0, 200))
        self.assertEqual(
            self.seq.store.takes_of(kept),
            [
                ("A01_1", 10, 40),
                ("A01_2", 60, 90),
                ("A02_1", 120, 150),
                ("A02_2", 150, 190),
            ],
        )
        self.assertEqual(ShotStore.declared_range(), (10, 190))

    def test_a_merge_of_a_shot_that_is_its_own_take_keeps_it_as_a_take(self):
        """A shot that declares no takes is its own clip, named by it: merged
        into a shot of takes, it is one of them."""
        own = self.seq.define_shot("A03", 210, 240)
        kept = self.seq.merge_shots([self.sid("A02"), own.shot_id])
        self.assertEqual(
            self.seq.store.takes_of(kept),
            [("A02_1", 120, 150), ("A02_2", 150, 190), ("A03", 210, 240)],
        )
        plain = (
            self.seq.define_shot("B01", 300, 320),
            self.seq.define_shot("B02", 320, 340),
        )
        merged = self.seq.merge_shots([s.shot_id for s in plain])
        self.assertIsNone(
            self.seq.store.takes_of(merged),
            "neither declares takes: the merged shot is its own",
        )

    def test_a_split_of_a_step_with_two_takes_names_its_tail_freely(self):
        """Bug: the tail's default name (``A01_2``) was the head's own take,
        and the store refused it: the Shot Sequencer's lane splits with no name, so
        Split failed on every two-take step.
        Fixed: 2026-11-26"""
        tail = self.seq.split_shot(self.sid("A01"), 50)
        self.assertNotIn(tail.name.casefold(), {"a01_1", "a01_2"})
        self.assertEqual(self.takes("A01"), [("A01_1", 10, 40)])
        self.assertEqual(self.takes(tail.name), [("A01_2", 60, 90)], "the take past the cut moves to the tail")

    def test_a_split_keeps_every_take_on_its_frames(self):
        """Bug: a split dropped every take lying past the cut from the head
        with a warning, and carried none into the tail: its frames left the
        export.
        Fixed: 2026-11-26 -- one wholly after the cut moves to the tail, one
        across it is cut there and its rest is a take of the tail."""

        def exported():
            frames = set()
            for shot in self.seq.sorted_shots():
                for _name, lo, hi in self.seq.store.takes_of(shot) or [(shot.name, shot.start, shot.end)]:
                    frames.update(range(int(lo), int(hi) + 1))
            return frames

        a = self.sid("A01")
        self.seq.store.set_takes(a, [("A01_1", 10, 40), ("A01_2", 30, 70), ("A01_3", 60, 90), ("A01_all", None, None)])
        before = exported()
        with self.assertLogs("pythontk.core_utils.engines.shots.shot_sequencer", "WARNING") as logs:
            self.seq.split_shot(a, 50, name="A01_tail")
        self.assertEqual(
            self.takes("A01"),
            [("A01_all", 0, 50), ("A01_1", 10, 40), ("A01_2", 30, 50)],
            "before the cut stays; across it, up to the cut",
        )
        self.assertEqual(
            self.takes("A01_tail"),
            [("A01_2_2", 50, 70), ("A01_all_2", 50, 100), ("A01_3", 60, 90)],
            "the rest, and what lay past the cut, at its frames",
        )
        self.assertIn("'A01_2_2'", "\n".join(logs.output))
        self.assertEqual(exported(), before, "every frame a take played still exports")
        tail = self.seq.split_shot(self.sid("A01_tail"), 80, name="A01_end", gap=5)
        self.assertEqual(self.takes(tail.name), [("A01_3_2", 85, 95), ("A01_all_2_2", 85, 105)], "riding a gap")

    def test_a_swap_keeping_its_records_keeps_the_names_and_carries_the_spans(self):
        """Bug: retained metadata exchanged the takes whole, so each place
        kept its own spans over the other's content: A02's [120-150],
        [150-190] read over A01's keys.  The offsets belong to the keys (they
        travel); the take names to the step (they stay).
        Fixed: 2026-11-26"""
        self.seq.store.gap = 10
        self.seq.swap_shots(
            self.sid("A01"), self.sid("A02"), retain=("name", "metadata")
        )
        self.assertBounds(("A01", 0, 90), ("A02", 100, 200))
        self.assertEqual(
            self.takes("A01"),
            [("A01_1", 10, 40), ("A01_2", 40, 80)],
            "A02's content's spans",
        )
        self.assertEqual(
            self.takes("A02"),
            [("A02_1", 110, 140), ("A02_2", 160, 190)],
            "A01's content's spans",
        )

    def test_a_swap_whose_takes_do_not_pair_keeps_the_names_unplaced(self):
        """Two names over one span cannot be paired: each name is the whole
        shot (every frame still exported), for a build or a person to place,
        and it is said."""
        a03 = self.seq.define_shot("A03", 210, 240)
        self.seq.store.set_takes(a03.shot_id, [("A03", 210, 240)])
        with self.assertLogs("pythontk.core_utils.engines.shots.shot_model", "WARNING"):
            self.seq.swap_shots(
                self.sid("A01"), a03.shot_id, retain=("name", "metadata")
            )
        a01 = self.seq.shot_by_name("A01")
        self.assertEqual(
            self.takes("A01"),
            [("A01_1", a01.start, a01.end), ("A01_2", a01.start, a01.end)],
        )
        self.assertEqual(self.takes("A03")[0][0], "A03")

    def test_a_swap_without_its_records_carries_the_takes_whole(self):
        self.seq.store.gap = 10
        self.seq.swap_shots(self.sid("A01"), self.sid("A02"))
        self.assertBounds(("A02", 0, 90), ("A01", 100, 200))
        self.assertEqual(self.takes("A02"), [("A02_1", 10, 40), ("A02_2", 40, 80)])
        self.assertEqual(self.takes("A01"), [("A01_1", 110, 140), ("A01_2", 160, 190)])


class TestCopyKeepsTheTakeNamesOverTheCopiedSpans(_SequencerTest):
    """Bug: ``copy_shot_content`` replaced the destination's animation and
    kept its take spans, cut for the animation that was gone.  The copied
    content brings its spans; the destination keeps its names.
    Fixed: 2026-11-26"""

    SEQUENCER = _ReplaceScene

    def test_the_destination_keeps_its_take_names_over_the_sources_spans(self):
        store = self.seq.store
        a, c = self.sid("A"), self.sid("C")
        store.set_takes(a, [("A_1", 1, 5), ("A_2", 5, 10)])
        store.set_takes(c, [("C_1", 35, 45), ("C_2", 45, 50)])
        self.seq.copy_shot_content(c, a)
        shot = self.seq.shot_by_id(a)
        self.assertEqual((shot.start, shot.end), (1, 16))
        self.assertEqual(store.takes_of(shot), [("A_1", 1, 11), ("A_2", 11, 16)])
        self.assertEqual(
            store.takes_of(self.seq.shot_by_id(c)),
            [("C_1", 41, 51), ("C_2", 51, 56)],
            "the source keeps its own",
        )


class TestDescribeKeySelection(unittest.TestCase):
    """The Shot Sequencer footer's line for a key selection (2026-10-10:
    "footer should show key specific info when keys are selected like frame
    range, etc")."""

    describe = staticmethod(ShotSequencer.describe_key_selection)

    def test_no_keys_says_nothing(self):
        self.assertEqual(self.describe([]), "")
        self.assertEqual(self.describe([("|a|Box01", "tx", [])]), "")

    def test_one_key_names_its_frame_and_channel(self):
        self.assertEqual(
            self.describe([("|grp|Box01", "translateX", [120.0])]),
            "1 key · frame 120 · translateX on Box01",
        )

    def test_many_keys_give_the_range_and_how_many_channels_and_objects(self):
        rows = [
            ("Box01", "translateX", [100, 140]),
            ("Box01", "translateY", [100, 140]),
            ("Lid", "rotateZ", [180.5]),
            ("Lid", None, [100]),  # an object-level clip: no channel
        ]
        self.assertEqual(
            self.describe(rows),
            "6 keys · frames 100–180.50 (80.50f, 3 frames keyed) "
            "· 3 channels on 2 objects",
        )

    def test_keys_of_no_named_object_name_none(self):
        self.assertEqual(
            self.describe([("", None, [3, 4])]),
            "2 keys · frames 3–4 (1f)",
        )

    def test_object_level_keys_on_one_object(self):
        self.assertEqual(
            self.describe([("Box01", "", [1, 10])]),
            "2 keys · frames 1–10 (9f) · on Box01",
        )


class TestPastePairs(unittest.TestCase):
    """``ShotSequencer.paste_pairs``: which copied key row each destination
    row of the Shot Sequencer's Ctrl+V receives -- lifted from mayatk's key
    menu so blendertk's pastes the same way (2026-10-11)."""

    pair = staticmethod(ShotSequencer.paste_pairs)

    def test_a_lone_row_goes_on_every_destination(self):
        self.assertEqual(
            self.pair([("A", "tx", "k")], [("B", "ty"), ("C", "tz")]),
            [("B", "ty", "k"), ("C", "tz", "k")],
        )

    def test_a_row_lands_on_the_same_objects_attribute(self):
        rows = [("A", "tx", "ka"), ("B", "tx", "kb"), ("A", "ty", "kay")]
        self.assertEqual(
            self.pair(rows, [("B", "tx"), ("A", "ty")]),
            [("B", "tx", "kb"), ("A", "ty", "kay")],
        )

    def test_other_objects_take_the_copied_ones_in_order_cycling(self):
        rows = [("A", "tx", "ka"), ("B", "tx", "kb")]
        self.assertEqual(
            self.pair(rows, [("C", "tx"), ("D", "tx"), ("E", "tx")]),
            [("C", "tx", "ka"), ("D", "tx", "kb"), ("E", "tx", "ka")],
        )

    def test_an_attribute_not_copied_gets_nothing(self):
        rows = [("A", "tx", "ka"), ("A", "ty", "kay")]
        self.assertEqual(self.pair(rows, [("A", "rz")]), [])

    def test_the_injected_leaf_matches_two_spellings_of_one_object(self):
        rows = [("|grp|A", "tx", "ka"), ("|grp|B", "tx", "kb")]
        leaf = lambda name: name.split("|")[-1]  # noqa: E731
        self.assertEqual(self.pair(rows, [("B", "tx")], leaf=leaf), [("B", "tx", "kb")])
        self.assertEqual(self.pair(rows, [("B", "tx")]), [("B", "tx", "ka")])


if __name__ == "__main__":
    unittest.main()

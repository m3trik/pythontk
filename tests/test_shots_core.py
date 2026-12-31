# !/usr/bin/python
# coding=utf-8
"""Tests for the DCC-agnostic shot model core (``pythontk.core_utils.engines.shots``).

Pure-Python, DCC-free.  Covers:

- the planner (``shot_plan``) — collision-safe ordering, envelope computation,
  pivot handling, round-trips, and cycle parking (adapted from mayatk's
  ``test_shot_plan.py``; the assertions are the correctness gate and hold
  unchanged in logic);
- :class:`ShotBlock` — duration and ``classify_objects``;
- :class:`ShotStore` — CRUD, observer, gap-locking, snap, ``compute_gap``, and
  ``to_dict`` / ``from_dict`` round-trip;
- the pure detection math — ``cluster_segments_by_gap`` and
  ``boundaries_from_key_entries``;
- the ``shot_apply.apply`` skeleton — bounds-only default plus the three-phase
  writer-backed path (park / ordered / land) and the +INF envelope cap.
"""

import json
import os
import sys
import shutil
import tempfile
import unittest
from contextlib import contextmanager

# Make ``import pythontk`` resolvable when run directly (pytest / unittest) from
# any cwd: the dir two levels up contains the ``pythontk`` package.
_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from pythontk.core_utils.engines.shots import shot_model
from pythontk.core_utils.engines.shots.shot_model import ShotBlock, ShotStore
from pythontk.core_utils.engines.shots.shot_conformance import ShotStoreConformance
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.core_utils.engines.shots.shot_plan import (
    ShotBoundaryConflict,
    ShotMove,
    ShotPlanner,
)
from pythontk.core_utils.engines.shots.shot_apply import ShotApply
from pythontk.core_utils.engines.shots.shot_detection import (
    ShotDetection,
    STANDARD_TRANSFORM_ATTRS,
)


class _ShotTest(unittest.TestCase):
    """Base case: isolate the cross-scene prefs file and class state.

    ``save_user_prefs`` writes the user's real prefs JSON under
    ``user_config_root``; pointing ``ShotStore._prefs_dir_override`` at a temp
    dir keeps every case sandboxed. Class-level singleton state is reset so
    cases can't leak into one another.
    """

    def setUp(self):
        self._prefs_tmp = tempfile.mkdtemp(prefix="shots_prefs_")
        ShotStore._prefs_dir_override = self._prefs_tmp
        ShotStore._active = None
        ShotStore._persistence = None
        ShotStore._auto_export_disabled = False
        ShotStore._invalidation_listeners = []

    def tearDown(self):
        ShotStore._prefs_dir_override = None
        shutil.rmtree(self._prefs_tmp, ignore_errors=True)
        ShotStore._active = None
        ShotStore._persistence = None
        ShotStore._invalidation_listeners = []


def _store(shots):
    s = ShotStore(list(shots))
    s.snap_whole_frames = False
    return s


# ===========================================================================
# Planner  (adapted from mayatk/tests/test_shot_plan.py)
# ===========================================================================


class TestPlanRespace(_ShotTest):
    def test_forward_shift_orders_back_to_front(self):
        """Gap growth shifts shots forward by varying deltas.  Executing
        back-to-front prevents a shot's move range from overlapping the
        still-unmoved next shot's source window."""
        store = _store(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 11, 20, []),
                ShotBlock(3, "C", 21, 30, []),
            ]
        )
        plan = ShotPlanner.plan_respace(store, gap=20, start_frame=1)
        self.assertEqual(plan.sequence, [3, 2, 1])

    def test_backward_shift_orders_front_to_back(self):
        store = _store(
            [
                ShotBlock(1, "A", 10, 20, []),
                ShotBlock(2, "B", 40, 50, []),
                ShotBlock(3, "C", 70, 80, []),
            ]
        )
        plan = ShotPlanner.plan_respace(store, gap=0, start_frame=0)
        self.assertEqual(plan.sequence, [1, 2, 3])

    def test_non_moving_shots_absent_from_sequence(self):
        """Shots whose new position equals their old position do not
        need to be executed and must be omitted from ``sequence``."""
        store = _store(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 20, 30, []),
            ]
        )
        # gap=10, start=0 → A stays, B stays.
        plan = ShotPlanner.plan_respace(store, gap=10, start_frame=0)
        self.assertEqual(plan.sequence, [])
        self.assertFalse(plan.moves[1].moves)
        self.assertFalse(plan.moves[2].moves)

    def test_envelope_extends_to_next_shot_start(self):
        """Each shot's envelope must cover up to the next shot's start
        so fade tails in the trailing gap travel with the owning shot."""
        store = _store(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 20, 30, []),
            ]
        )
        plan = ShotPlanner.plan_respace(store, gap=5, start_frame=0)
        a = plan.moves[1]
        b = plan.moves[2]
        self.assertEqual(a.env_start, 0)
        self.assertEqual(a.env_end, 20)  # up to B's old start, not A's old end
        self.assertEqual(b.env_start, 20)
        self.assertGreater(b.env_end, 1e8)  # last shot is unbounded

    def test_locked_gap_preserves_width(self):
        """A locked gap must keep its current width when respacing."""
        store = _store(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 25, 35, []),  # gap of 15
                ShotBlock(3, "C", 40, 50, []),  # gap of 5
            ]
        )
        store.lock_gap(1, 2)  # preserve 15-frame gap between A and B
        plan = ShotPlanner.plan_respace(store, gap=0, start_frame=0)
        self.assertAlmostEqual(plan.moves[1].new_start, 0)
        self.assertAlmostEqual(plan.moves[1].new_end, 10)
        self.assertAlmostEqual(plan.moves[2].new_start, 25)  # 10 + 15 (locked)
        self.assertAlmostEqual(plan.moves[3].new_start, 35)  # 25+10 (gap=0)

    def test_empty_store_returns_empty_plan(self):
        plan = ShotPlanner.plan_respace(_store([]), gap=5, start_frame=0)
        self.assertEqual(plan.moves, {})
        self.assertEqual(plan.sequence, [])

    def test_snap_applied_when_enabled(self):
        """store.snap must round new positions when snap_whole_frames=True."""
        store = ShotStore(
            [
                ShotBlock(1, "A", 0, 10.4, []),
                ShotBlock(2, "B", 15.7, 22.3, []),
            ]
        )
        store.snap_whole_frames = True
        plan = ShotPlanner.plan_respace(store, gap=3.6, start_frame=0.4)
        self.assertEqual(plan.moves[1].new_start, 0.0)
        # duration not snapped in-place but new_end is
        for m in plan.moves.values():
            self.assertEqual(m.new_start, round(m.new_start))
            self.assertEqual(m.new_end, round(m.new_end))


class TestPlanGapRetimes(_ShotTest):
    """Which gaps change width -- the half of a respace that is NOT a rigid move.

    A shot keeps its duration, so its content can travel with it unchanged. A
    gap's whole purpose in a respace is to change width, so content living in
    one has to be retimed instead. Measured on a 12-shot production assembly,
    carrying it rigidly instead left a gap's own key 13 frames PAST the
    following shot's content, and cost the PRECEDING shot -- which never moved
    -- 42 of its 109 frames to the tangent change that caused.
    """

    def _shots(self):
        # Two 100-frame shots with a 135-frame gap, then a 15-frame one: the
        # shape that produced the report.
        return [
            ShotBlock(shot_id=1, name="A", start=0, end=100),
            ShotBlock(shot_id=2, name="B", start=235, end=335),
            ShotBlock(shot_id=3, name="C", start=350, end=450),
        ]

    def test_a_shrinking_gap_is_reported_with_its_new_width(self):
        store = _store(self._shots())
        plan = ShotPlanner.plan_respace(store, gap=15, start_frame=0)
        gaps = ShotPlanner.plan_gap_retimes(store, plan)
        self.assertEqual([(g.left_id, g.right_id) for g in gaps], [(1, 2)])
        gap = gaps[0]
        self.assertEqual((gap.lo, gap.hi), (100, 235))
        self.assertEqual(gap.new_width, 15)
        self.assertTrue(gap.shrinks)
        self.assertFalse(gap.grows)
        self.assertAlmostEqual(gap.scale, 15.0 / 135.0)

    def test_a_growing_gap_is_distinguished_from_a_shrinking_one(self):
        """They cannot run at the same moment: a scale is only safe while the
        timeline it writes into is empty, and that is before the moves for one
        and after them for the other."""
        store = _store(self._shots())
        plan = ShotPlanner.plan_respace(store, gap=60, start_frame=0)
        by_pair = {
            (g.left_id, g.right_id): g
            for g in ShotPlanner.plan_gap_retimes(store, plan)
        }
        self.assertTrue(by_pair[(1, 2)].shrinks)  # 135 -> 60
        self.assertTrue(by_pair[(2, 3)].grows)  # 15 -> 60

    def test_a_pure_translation_retimes_nothing(self):
        """Every shot moving by the same delta keeps every gap, so a plain slide
        of the whole sequence must not pay for -- or be changed by -- any of
        this."""
        store = _store(
            [
                ShotBlock(shot_id=1, name="A", start=0, end=100),
                ShotBlock(shot_id=2, name="B", start=115, end=215),
                ShotBlock(shot_id=3, name="C", start=230, end=330),
            ]
        )
        plan = ShotPlanner.plan_respace(store, gap=15, start_frame=40)
        self.assertEqual(ShotPlanner.plan_gap_retimes(store, plan), [])

    def test_a_ripple_that_leaves_its_pivot_behind_still_changes_a_gap(self):
        """The pivot is excluded from a ripple by design, so the gap between it
        and the first shot that DID move is stretched by the full delta -- and
        content in that gap has to be retimed exactly as in a respace. Not an
        edge case: it is what a downstream ripple always does."""
        store = _store(self._shots())
        plan = ShotPlanner.plan_ripple_downstream(store, 1, after_frame=0, delta=50)
        gaps = ShotPlanner.plan_gap_retimes(store, plan)
        self.assertEqual([(g.left_id, g.right_id) for g in gaps], [(1, 2)])
        self.assertTrue(gaps[0].grows)
        self.assertEqual(gaps[0].new_width, 185)
        self.assertEqual(gaps[0].left_delta, 0.0)

    def test_the_left_delta_is_how_far_the_gap_itself_travels(self):
        """The gap's content rides the PRECEDING shot, so its left edge moves by
        that shot's delta -- which is where the post-move scale is anchored."""
        store = _store(self._shots())
        plan = ShotPlanner.plan_respace(store, gap=15, start_frame=50)
        gap = ShotPlanner.plan_gap_retimes(store, plan)[0]
        self.assertEqual(gap.left_delta, 50)

    def test_a_collapsed_gap_scales_to_zero_rather_than_dividing(self):
        store = _store(self._shots())
        plan = ShotPlanner.plan_respace(store, gap=0, start_frame=0)
        for gap in ShotPlanner.plan_gap_retimes(store, plan):
            self.assertEqual(gap.new_width, 0)
            self.assertEqual(gap.scale, 0.0)

    def test_contiguous_shots_have_no_gap_to_retime(self):
        store = _store(
            [
                ShotBlock(shot_id=1, name="A", start=0, end=100),
                ShotBlock(shot_id=2, name="B", start=100, end=200),
            ]
        )
        plan = ShotPlanner.plan_respace(store, gap=30, start_frame=0)
        self.assertEqual(ShotPlanner.plan_gap_retimes(store, plan), [])


class TestPlanRipple(_ShotTest):
    def test_downstream_excludes_pivot_and_earlier(self):
        store = _store(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 20, 30, []),  # pivot
                ShotBlock(3, "C", 40, 50, []),
                ShotBlock(4, "D", 60, 70, []),
            ]
        )
        plan = ShotPlanner.plan_ripple_downstream(
            store, pivot_shot_id=2, after_frame=30, delta=5
        )
        self.assertNotIn(1, plan.moves)  # upstream of after_frame
        self.assertNotIn(2, plan.moves)  # pivot excluded
        self.assertIn(3, plan.moves)
        self.assertIn(4, plan.moves)
        # Forward shift → back-to-front order.
        self.assertEqual(plan.sequence, [4, 3])

    def test_upstream_excludes_pivot_and_later(self):
        store = _store(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 20, 30, []),
                ShotBlock(3, "C", 40, 50, []),  # pivot
                ShotBlock(4, "D", 60, 70, []),
            ]
        )
        plan = ShotPlanner.plan_ripple_upstream(
            store, pivot_shot_id=3, before_frame=40, delta=-5
        )
        self.assertIn(1, plan.moves)
        self.assertIn(2, plan.moves)
        self.assertNotIn(3, plan.moves)  # pivot excluded
        self.assertNotIn(4, plan.moves)  # downstream of before_frame
        # Backward shift → front-to-back order.
        self.assertEqual(plan.sequence, [1, 2])

    def test_carry_gap_hands_the_pivots_trailing_gap_to_the_first_moved_shot(self):
        """A bound change ripples EVERYTHING beyond the bound -- the content
        parked in the gap after the pivot included (the user's rule, 2026-09-06:
        "only the current shot changes, everything else ripples").  Without it
        a fade tail in that gap stayed put while the next shot moved, and a
        grow swallowed it or a shrink landed the neighbor on it.  The pivot's
        own bound sample stays: the window opens just past ``after_frame``."""
        store = _store(
            [
                ShotBlock(1, "A", 0, 10, []),  # pivot
                ShotBlock(2, "B", 20, 30, []),
                ShotBlock(3, "C", 40, 50, []),
            ]
        )
        plan = ShotPlanner.plan_ripple_downstream(store, 1, 10, 5, carry_gap=True)
        b, c = plan.moves[2], plan.moves[3]
        self.assertEqual(b.env_start, 10, "B's window opens at the pivot's bound")
        self.assertTrue(b.env_lo_open, "...but the bound sample itself is A's")
        self.assertEqual((c.env_start, c.env_lo_open), (40, False), "only the first")

    def test_the_default_ripple_moves_shots_alone(self):
        """A whole-shot move carries its own trailing gap, so the ripple it
        asks for must not carry it too (the keys would move twice)."""
        store = _store([ShotBlock(1, "A", 0, 10, []), ShotBlock(2, "B", 20, 30, [])])
        plan = ShotPlanner.plan_ripple_downstream(store, 1, 10, 5)
        self.assertEqual(
            (plan.moves[2].env_start, plan.moves[2].env_lo_open), (20, False)
        )

    def test_carry_gap_never_cuts_into_the_shot_it_moves(self):
        """A bound moved ONTO the next shot's start leaves that shot its own
        opening sample.  The key-drag handlers ripple BEFORE the dragged keys
        land, so the sample on that frame is the NEIGHBOR's opening pose, not
        the pivot's: a window opening just past it stranded the pose in the
        gap, one frame past the landed key, with the neighbor opening on
        nothing (measured 2026-09-22).  The carried window trims the gap and
        never the shot it moves."""
        store = _store([ShotBlock(1, "A", 0, 10, []), ShotBlock(2, "B", 20, 30, [])])
        plan = ShotPlanner.plan_ripple_downstream(store, 1, 20, 5, carry_gap=True)
        self.assertEqual(
            (plan.moves[2].env_start, plan.moves[2].env_lo_open), (20, False)
        )
        # Short of the neighbor it still trims the gap: the sample on the
        # bound stays with the pivot and the rest of the gap rides.
        gap = ShotPlanner.plan_ripple_downstream(store, 1, 15, 5, carry_gap=True)
        self.assertEqual((gap.moves[2].env_start, gap.moves[2].env_lo_open), (15, True))

    def test_carry_gap_upstream_caps_the_last_window_at_the_pivots_bound(self):
        store = _store(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 20, 30, []),
                ShotBlock(3, "C", 40, 50, []),  # pivot
            ]
        )
        plan = ShotPlanner.plan_ripple_upstream(store, 3, 35, -5, carry_gap=True)
        self.assertEqual(
            (plan.moves[2].env_end, plan.moves[2].env_hi_closed), (35, False)
        )
        self.assertEqual(
            plan.moves[1].env_end, 20, "only the last moved shot is capped"
        )
        plain = ShotPlanner.plan_ripple_upstream(store, 3, 35, -5)
        self.assertEqual(plain.moves[2].env_end, 40, "the default reaches the pivot")

    def test_carry_gap_upstream_never_cuts_into_the_shot_it_moves(self):
        """The mirror: a key dragged onto the PREVIOUS shot's keyed end grows
        the pivot's head to that end, and capping the window there cut the
        neighbor's own closing sample off -- stranded inside the gap it left
        (measured 2026-09-22).  Only a bound in the gap caps the window."""
        store = _store([ShotBlock(1, "P", 0, 10, []), ShotBlock(2, "A", 20, 30, [])])
        onto = ShotPlanner.plan_ripple_upstream(store, 2, 10, -10, carry_gap=True)
        self.assertEqual(
            (onto.moves[1].env_end, onto.moves[1].env_hi_closed), (20, False)
        )
        inside = ShotPlanner.plan_ripple_upstream(store, 2, 5, -15, carry_gap=True)
        self.assertEqual(inside.moves[1].env_end, 20, "into the shot: still whole")

    def test_carry_gap_upstream_takes_what_a_head_shrink_gave_up(self):
        """The downstream carry's mirror: a bound PAST the pivot's start (its
        head shrunk, the shot before flush and following it on) widens the
        window to that bound, so the frames the pivot gave up ride."""
        store = _store([ShotBlock(1, "P", 0, 10, []), ShotBlock(2, "A", 10, 30, [])])
        plan = ShotPlanner.plan_ripple_upstream(store, 2, 14, 4, carry_gap=True)
        self.assertEqual(
            (plan.moves[1].env_end, plan.moves[1].env_hi_closed), (14, False)
        )
        plain = ShotPlanner.plan_ripple_upstream(store, 2, 14, 4)
        self.assertEqual(
            (plain.moves[1].env_end, plain.moves[1].env_hi_closed), (10, True)
        )

    def test_a_bound_dragged_into_the_neighbour_still_ripples_it(self):
        """A key dragged INSIDE the next shot grows the pivot past that shot's
        start; the neighbor is downstream by ORDER and must still move, and it
        moves WHOLE.  The carried window opening at the new bound stripped the
        keys the bound now covered off it -- the neighbor played torn.  The
        drag grammar keeps neighbors intact (keeping covered keys is Ctrl's
        job), and the sample on a CONTIGUOUS start stays the pivot's
        fencepost."""
        store = _store([ShotBlock(1, "A", 0, 30, []), ShotBlock(2, "B", 30, 60, [])])
        plan = ShotPlanner.plan_ripple_downstream(store, 1, 35, 5, carry_gap=True)
        b = plan.moves[2]
        self.assertEqual((b.new_start, b.env_start, b.env_lo_open), (35, 30, True))
        gapped = _store([ShotBlock(1, "A", 0, 20, []), ShotBlock(2, "B", 30, 60, [])])
        plan = ShotPlanner.plan_ripple_downstream(gapped, 1, 35, 15, carry_gap=True)
        b = plan.moves[2]
        self.assertEqual((b.new_start, b.env_start, b.env_lo_open), (45, 30, False))

    def test_insert_and_delete_ripple_without_carry(self):
        """Insert and delete ripple from a shot's own start with pivot -1 and
        no carry, so the sample on that start moves with its shot as before.
        Carry cannot change that: it trims a gap, never the shot it moves."""
        store = _store([ShotBlock(1, "A", 0, 10, []), ShotBlock(2, "B", 20, 30, [])])
        plain = ShotPlanner.plan_ripple_downstream(store, -1, 20, 5)
        self.assertEqual(
            (plain.moves[2].env_start, plain.moves[2].env_lo_open), (20, False)
        )
        carried = ShotPlanner.plan_ripple_downstream(store, -1, 20, 5, carry_gap=True)
        self.assertEqual(
            (carried.moves[2].env_start, carried.moves[2].env_lo_open), (20, False)
        )

    def test_zero_delta_returns_empty_plan(self):
        store = _store(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 20, 30, []),
            ]
        )
        plan = ShotPlanner.plan_ripple_downstream(store, 1, 10, 0)
        self.assertEqual(plan.moves, {})
        self.assertEqual(plan.sequence, [])


class TestAClosedEndLandingOnAClosedStartMovesOnce(_ShotTest):
    """Found 2026-10-11 by the SOL gap-0 acceptance: deleting an EMPTY shot
    moved a key two shots later TWICE.  The ripple's windows only TOUCHED
    (D's new ``[70, 100]`` against C's old ``[100, 120)``), which the order
    read as no overlap -- but both ends are CLOSED there (D's flush with the
    shot after it, C's no longer flush with the shot before), so D's closing
    sample landed on 100 and C's window, moved after it, swept it on to 50:
    on the production assembly a door's -95 pose arrived 200 frames early and
    played from frame 0."""

    def _plan(self):
        # A [0,50]  (B [50,100] deleted)  C [100,120] D [120,150] E [150,200]
        store = _store(
            [
                ShotBlock(0, "A", 0, 50, []),
                ShotBlock(2, "C", 100, 120, []),
                ShotBlock(3, "D", 120, 150, []),
                ShotBlock(4, "E", 150, 200, []),
            ]
        )
        return store, ShotPlanner.plan_ripple_downstream(store, -1, 100.0, -50.0)

    def test_the_shot_whose_window_it_lands_in_moves_first(self):
        _store_, plan = self._plan()
        order = plan.sequence + plan.parked
        self.assertIn(2, order)
        self.assertIn(3, order)
        if 3 in plan.sequence and 2 in plan.sequence:
            self.assertLess(plan.sequence.index(2), plan.sequence.index(3), order)

    def test_every_key_moves_exactly_once(self):
        store, plan = self._plan()
        keys = {110.0: "c", 130.0: "d", 150.0: "d|e seam", 170.0: "e"}

        def move_keys(_objs, lo, hi, delta, over=False, lo_open=False, hi_closed=False):
            for t in sorted(keys):
                if ShotPlanner.in_window(t, lo, hi, lo_open, hi_closed, 1e-3):
                    keys[t + delta] = keys.pop(t)

        ShotApply.apply(plan, store, move_keys=move_keys)
        self.assertEqual(
            sorted(keys.items()),
            [(60.0, "c"), (80.0, "d"), (100.0, "d|e seam"), (120.0, "e")],
        )


class TestShotMove(_ShotTest):
    def test_moves_flag_ignores_sub_epsilon_deltas(self):
        m = ShotMove(
            shot_id=1,
            old_start=0,
            old_end=10,
            new_start=1e-9,
            new_end=10 + 1e-9,
            env_start=0,
            env_end=20,
        )
        self.assertFalse(m.moves)

    def test_delta_reflects_new_minus_old(self):
        m = ShotMove(1, 5, 15, 8, 18, 5, 20)
        self.assertAlmostEqual(m.delta, 3.0)


class TestPlannerPublicSurface(_ShotTest):
    """The names mayatk / blendertk use reach them through the root."""

    def test_root_exports_the_planner_vocabulary(self):
        import pythontk as ptk
        from pythontk.core_utils.engines.shots import shot_plan

        for name in ("ShotBoundaryConflict", "GapRetime", "ShotPlanner"):
            self.assertIs(getattr(ptk, name), getattr(shot_plan, name))

    def test_last_shot_envelope_ends_at_unbounded(self):
        shots = [ShotBlock(1, "A", 0, 10, []), ShotBlock(2, "B", 20, 30, [])]
        _lo, env_end, _open, _closed = ShotPlanner.envelope_for(shots, 1)
        self.assertEqual(env_end, ShotPlanner.UNBOUNDED)
        self.assertLess(ShotPlanner.envelope_for(shots, 0)[1], ShotPlanner.UNBOUNDED)


class TestRespaceRoundTrip(_ShotTest):
    """Gap up then back down must restore original shot positions."""

    def test_gap_round_trip_restores_positions(self):
        store = _store(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 20, 30, []),
                ShotBlock(3, "C", 40, 50, []),
            ]
        )
        orig = {s.shot_id: (s.start, s.end) for s in store.sorted_shots()}

        def _apply(plan):
            for sid in plan.sequence:
                shot = store.shot_by_id(sid)
                m = plan.moves[sid]
                shot.start = m.new_start
                shot.end = m.new_end

        _apply(ShotPlanner.plan_respace(store, gap=30, start_frame=0))
        _apply(ShotPlanner.plan_respace(store, gap=10, start_frame=0))

        restored = {s.shot_id: (s.start, s.end) for s in store.sorted_shots()}
        self.assertEqual(restored, orig)


class TestPlanReorder(_ShotTest):
    """`plan_reorder` lifts a shot to a new 1-based position and re-lays the
    whole set out sequentially, reusing the shared collision resolver."""

    def _abc(self):
        return _store(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 20, 30, []),
                ShotBlock(3, "C", 40, 50, []),
            ]
        )

    def _apply_bounds(self, store, plan):
        """Commit a plan's new bounds (bounds-only, mirrors headless apply)."""
        for sid in plan.sequence + plan.parked:
            shot = store.shot_by_id(sid)
            m = plan.moves[sid]
            shot.start, shot.end = m.new_start, m.new_end

    def test_move_first_to_last_reorders_and_relays_out(self):
        store = self._abc()  # A[0,10] B[20,30] C[40,50], gap 10
        plan = ShotPlanner.plan_reorder(store, shot_id=1, target_pos=3, gap=10)
        self._apply_bounds(store, plan)
        order = [(s.name, s.start, s.end) for s in store.sorted_shots()]
        # B first (anchored at old first-start 0), then C, then A appended.
        self.assertEqual(order, [("B", 0, 10), ("C", 20, 30), ("A", 40, 50)])

    def test_move_last_to_first(self):
        store = self._abc()
        plan = ShotPlanner.plan_reorder(store, shot_id=3, target_pos=1, gap=10)
        self._apply_bounds(store, plan)
        order = [s.name for s in store.sorted_shots()]
        self.assertEqual(order, ["C", "A", "B"])

    def test_durations_preserved(self):
        store = _store(
            [
                ShotBlock(1, "A", 0, 5, []),  # dur 5
                ShotBlock(2, "B", 20, 40, []),  # dur 20
                ShotBlock(3, "C", 50, 58, []),  # dur 8
            ]
        )
        plan = ShotPlanner.plan_reorder(store, shot_id=1, target_pos=3, gap=10)
        self._apply_bounds(store, plan)
        durs = {s.name: s.duration for s in store.shots}
        self.assertEqual(durs, {"A": 5, "B": 20, "C": 8})

    def test_unchanged_position_is_empty_plan(self):
        plan = ShotPlanner.plan_reorder(self._abc(), shot_id=2, target_pos=2, gap=10)
        self.assertEqual(plan.moves, {})

    def test_unknown_id_is_empty_plan(self):
        plan = ShotPlanner.plan_reorder(self._abc(), shot_id=999, target_pos=1, gap=10)
        self.assertEqual(plan.moves, {})

    def test_single_shot_is_empty_plan(self):
        plan = ShotPlanner.plan_reorder(
            _store([ShotBlock(1, "A", 0, 10, [])]), 1, 1, 10
        )
        self.assertEqual(plan.moves, {})

    def test_target_pos_clamped(self):
        store = self._abc()
        # position 99 clamps to last slot -> A ends up last, same as pos 3.
        plan = ShotPlanner.plan_reorder(store, shot_id=1, target_pos=99, gap=10)
        self._apply_bounds(store, plan)
        self.assertEqual([s.name for s in store.sorted_shots()], ["B", "C", "A"])

    def test_reordered_plan_partition_is_valid(self):
        """The move set must split cleanly into sequence ∪ parked (disjoint)."""
        store = self._abc()
        plan = ShotPlanner.plan_reorder(store, shot_id=1, target_pos=3, gap=10)
        moving = {sid for sid, m in plan.moves.items() if m.moves}
        self.assertEqual(set(plan.sequence) | set(plan.parked), moving)
        self.assertEqual(set(plan.sequence) & set(plan.parked), set())


class TestPlanOrder(_ShotTest):
    """`plan_order` lays the shots out in a given id order -- the primitive
    `plan_reorder` and a swap both build."""

    # The helpers alone: subclassing TestPlanReorder ran its tests twice.
    _abc = TestPlanReorder._abc
    _apply_bounds = TestPlanReorder._apply_bounds

    def test_swapped_order_trades_places_and_keeps_durations(self):
        store = _store(
            [
                ShotBlock(1, "A", 0, 5, []),
                ShotBlock(2, "B", 20, 40, []),
                ShotBlock(3, "C", 50, 58, []),
            ]
        )
        plan = ShotPlanner.plan_order(store, [3, 2, 1], gap=10)
        self._apply_bounds(store, plan)
        order = [(s.name, s.start, s.end) for s in store.sorted_shots()]
        self.assertEqual(order, [("C", 0, 8), ("B", 18, 38), ("A", 48, 53)])

    def test_envelopes_read_the_keys_where_they_are_now(self):
        store = self._abc()
        plan = ShotPlanner.plan_order(store, [3, 2, 1], gap=10)
        self.assertEqual(plan.moves[3].env_start, 40)
        self.assertEqual(plan.moves[1].env_start, 0)

    def test_current_order_is_empty_plan(self):
        self.assertEqual(ShotPlanner.plan_order(self._abc(), [1, 2, 3], 10).moves, {})

    def test_an_order_missing_or_repeating_a_shot_is_refused(self):
        for order in ([1, 2], [1, 2, 2], [1, 2, 3, 4]):
            with self.assertRaisesRegex(ValueError, "not a permutation"):
                ShotPlanner.plan_order(self._abc(), order, 10)


class TestRespaceCollisionParking(_ShotTest):
    """Mixed-sign respace deltas form an ordering cycle (a forward mover
    and a backward mover each land in the other's unread envelope).  The
    planner must park the cycle members instead of raising."""

    def _cycle_store(self):
        # gap 30: B moves forward (+29), C moves backward (-21) — the
        # exact reproduction that used to raise "collision cycle".
        return _store(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 11, 20, []),
                ShotBlock(3, "C", 100, 110, []),
            ]
        )

    def test_cycle_members_are_parked_not_raised(self):
        plan = ShotPlanner.plan_respace(self._cycle_store(), gap=30, start_frame=0)
        moving = {sid for sid, m in plan.moves.items() if m.moves}
        self.assertTrue(plan.parked, "cycle members must be parked")
        self.assertEqual(set(plan.sequence) | set(plan.parked), moving)
        self.assertEqual(
            set(plan.sequence) & set(plan.parked), set(), "disjoint partition"
        )
        # The park offset must clear every old/new envelope edge.
        self.assertGreater(plan.park_offset, 110)


# ===========================================================================
# shot_apply.apply skeleton  (pure — writer callables injected)
# ===========================================================================


class TestApplySkeleton(_ShotTest):
    def _cycle_store(self):
        s = ShotStore(
            [
                ShotBlock(1, "A", 0, 10, []),
                ShotBlock(2, "B", 11, 20, []),
                ShotBlock(3, "C", 100, 110, []),
            ]
        )
        s.snap_whole_frames = False
        return s

    def test_bounds_only_commits_final_positions(self):
        """No ``move_keys`` → in-memory bounds-only commit (headless path)."""
        store = self._cycle_store()
        ShotApply.apply(ShotPlanner.plan_respace(store, gap=30, start_frame=0), store)
        by = {s.name: s for s in store.shots}
        self.assertEqual((by["A"].start, by["A"].end), (0, 10))
        self.assertEqual((by["B"].start, by["B"].end), (40, 49))
        self.assertEqual((by["C"].start, by["C"].end), (79, 89))

    def test_empty_plan_is_noop(self):
        store = _store([ShotBlock(1, "A", 0, 10, [])])
        calls = []
        ShotApply.apply(
            ShotPlanner.plan_respace(store, gap=0, start_frame=0),
            store,
            move_keys=lambda *a, **k: calls.append(a),
        )
        self.assertEqual(calls, [])

    def test_objects_for_replaces_the_member_list_in_every_phase(self):
        """A host hands over its keyed CONTENT per envelope; the writer never
        sees the shot's own list then.  Membership stays a label."""
        store = self._cycle_store()
        for s in store.shots:
            s.objects = [f"member_of_{s.name}"]
        plan = ShotPlanner.plan_respace(store, gap=30, start_frame=0)
        seen = []
        ShotApply.apply(
            plan,
            store,
            move_keys=lambda objects, *a, **k: seen.append(sorted(objects)),
            objects_for=lambda sid: ["everything", f"keyed_in_{sid}"],
        )
        self.assertEqual(len(seen), 4)
        self.assertTrue(
            all(
                "everything" in objs and not any("member_of" in o for o in objs)
                for objs in seen
            ),
            seen,
        )
        self.assertEqual(
            {o for objs in seen for o in objs if o.startswith("keyed")},
            {"keyed_in_2", "keyed_in_3"},
        )

    def test_three_phase_writer_calls_and_inf_cap(self):
        """Parked cycle → phase-0 park + phase-2 land, both ``over=True``, and
        the last shot's +INF envelope must be capped (never propagated raw)."""
        store = self._cycle_store()
        plan = ShotPlanner.plan_respace(store, gap=30, start_frame=0)
        self.assertEqual(set(plan.parked), {2, 3})  # B and C park
        self.assertEqual(plan.sequence, [])

        key_calls = []
        audio_calls = []

        def move_keys(objects, lo, hi, delta, over=False, **window):
            key_calls.append(
                {
                    "objects": list(objects),
                    "lo": lo,
                    "hi": hi,
                    "delta": delta,
                    "over": over,
                }
            )

        def shift_audio(lo, hi, delta, **window):
            audio_calls.append((lo, hi, delta))

        ShotApply.apply(plan, store, move_keys=move_keys, shift_audio=shift_audio)

        # Bounds still committed.
        by = {s.name: s for s in store.shots}
        self.assertEqual((by["B"].start, by["B"].end), (40, 49))
        self.assertEqual((by["C"].start, by["C"].end), (79, 89))

        # 2 parked shots × (phase 0 + phase 2) = 4 key writes; sequence empty.
        self.assertEqual(len(key_calls), 4)
        self.assertEqual(len(audio_calls), 4)
        self.assertTrue(
            all(c["over"] for c in key_calls),
            "park/land moves must use over=True",
        )
        # INF cap: no upper bound may carry the raw +INF sentinel (1e9).
        self.assertTrue(
            all(c["hi"] < 1e9 / 2 for c in key_calls),
            "the +INF last-shot envelope must be capped when parking",
        )


# ===========================================================================
# ShotBlock
# ===========================================================================


class TestShotBlock(_ShotTest):
    def test_duration(self):
        self.assertEqual(ShotBlock(0, "S", 5, 20).duration, 15)

    def test_classify_all_valid_without_metadata(self):
        shot = ShotBlock(0, "S", 0, 10, objects=["a", "b"])
        self.assertEqual(shot.classify_objects(), {"a": "valid", "b": "valid"})

    def test_classify_uses_object_status(self):
        shot = ShotBlock(
            0,
            "S",
            0,
            10,
            objects=["a", "b"],
            metadata={"object_status": {"a": "missing_object", "b": "valid"}},
        )
        self.assertEqual(shot.classify_objects(), {"a": "missing_object", "b": "valid"})

    def test_classify_leaf_name_fallback(self):
        """Status keyed by short name still matches long DAG-path objects."""
        shot = ShotBlock(
            0,
            "S",
            0,
            10,
            objects=["|grp|a", "|grp|b"],
            metadata={"object_status": {"a": "user_animated"}},
        )
        result = shot.classify_objects()
        self.assertEqual(result["|grp|a"], "user_animated")
        self.assertEqual(result["|grp|b"], "valid")

    def test_classify_scene_discovered_for_non_csv(self):
        shot = ShotBlock(
            0,
            "S",
            0,
            10,
            objects=["a", "z"],
            metadata={"csv_objects": ["a"]},
        )
        result = shot.classify_objects()
        self.assertEqual(result["a"], "valid")
        self.assertEqual(result["z"], "scene_discovered")


class TestMemberIdentity(_ShotTest):
    """One identity rule for "is doc name X this shot member?":
    ``ShotStore.names_member`` -- the member's path ends with the name's,
    namespace-blind -- used by the planner, Assess and the sequencer's
    classification alike.

    Bug: shot members are stored as long DAG paths while the manifest's
    ``csv_objects`` hold the doc's short names, and each consumer compared
    them its own way (raw, leaf, or not at all) -- the planner raw, so every
    doc member read as scene-discovered.
    Fixed: 2026-10-01
    """

    def test_member_key_drops_path_and_namespace(self):
        key = ShotStore.member_key
        self.assertEqual(key("|grp|PROPS:door_geo"), "door_geo")
        self.assertEqual(key("a:b:door_geo"), "door_geo")
        self.assertEqual(key("door_geo"), "door_geo")

    def test_classify_matches_namespaced_members_to_doc_names(self):
        shot = ShotBlock(
            0,
            "S",
            0,
            10,
            objects=["|set|AC:door_geo", "|set|cam"],
            metadata={
                "csv_objects": [{"name": "door_geo", "kind": "scene"}],
                "object_status": {"door_geo": "missing_behavior"},
            },
        )
        result = shot.classify_objects()
        self.assertEqual(result["|set|AC:door_geo"], "missing_behavior")
        self.assertEqual(result["|set|cam"], "scene_discovered")

    def test_a_doc_name_that_is_a_path_tail_names_only_the_members_it_ends(self):
        """Bug: a doc name was compared with a member by the leaf alone, so
        ``DOOR|LATCH`` named the member ``|rig|PANEL|LATCH`` and a sheet adding
        the second latch read as nothing new (``ShotStore.names_member``).
        Fixed: 2026-11-26"""
        names = ShotStore.names_member
        self.assertTrue(names("PANEL|LATCH", "|rig|PANEL|LATCH"))
        self.assertTrue(names("LATCH", "|rig|PANEL|AC:LATCH"), "a plain name is its leaf, namespace dropped")
        self.assertTrue(names("PANEL|LATCH", "PANEL|LATCH"), "a doc name a build recorded")
        self.assertFalse(names("DOOR|LATCH", "|rig|PANEL|LATCH"))
        self.assertFalse(names("PANEL|LATCH", "LATCH"), "a tail longer than the name")
        shot = ShotBlock(
            0,
            "S",
            0,
            10,
            objects=["|rig|PANEL|LATCH", "|rig|DOOR|LATCH"],
            metadata={
                "csv_objects": [{"name": "PANEL|LATCH", "kind": "scene"}],
                "object_status": {"PANEL|LATCH": "valid"},
            },
        )
        self.assertEqual(
            shot.classify_objects(),
            {"|rig|PANEL|LATCH": "valid", "|rig|DOOR|LATCH": "scene_discovered"},
        )

    class _BareNames(shot_model.PureShotsHost):
        """A host keeping members as bare object names (Blender's): the path
        is in each object's parents, ``.001`` read without its suffix."""

        PARENTS = {"LATCH": "PANEL", "LATCH.001": "DOOR", "PANEL": "RIG", "DOOR": "RIG", "LIGHTS.001": "SOLENOID_LOC"}

        def member_lineage(self, member):
            if member not in self.PARENTS:
                return str(member).split("|")
            line, node = [], member
            while node is not None:
                line.append(node.split(".")[0])
                node = self.PARENTS.get(node)
            return line[::-1]

    def test_a_path_tail_names_a_bare_named_member_by_its_hosts_lineage(self):
        """Bug: a doc name's path tail was compared with a member's own name as
        its path, and Blender keeps a bare name: a step listing
        ``SOLENOID_LOC|LIGHTS`` showed its own ``LIGHTS`` as unlisted (panel
        and Assess).
        Fixed: 2026-11-26 -- ``ShotsHost.member_lineage``."""
        host = self._BareNames()
        names = ShotStore.names_member
        self.assertTrue(names("PANEL|LATCH", "LATCH", host))
        self.assertFalse(names("DOOR|LATCH", "LATCH", host))
        self.assertTrue(names("DOOR|LATCH", "LATCH.001", host), "the lineage reads a node's name without .001")
        self.assertTrue(names("LATCH", "LATCH", host))
        self.assertFalse(names("LATCH", "LATCH.001", host), "a bare name keeps the bare-name rule: the name as stored")
        self.assertEqual(
            ShotStore.name_pairs(["SOLENOID_LOC|LIGHTS", "PANEL|LATCH", "LATCH"], ["LIGHTS.001", "LATCH", "LATCH.001"], host),
            [("SOLENOID_LOC|LIGHTS", "LIGHTS.001"), ("PANEL|LATCH", "LATCH"), ("LATCH", "LATCH")],
        )
        self.assertFalse(names("PANEL|LATCH", "LATCH"), "the pure default: the member as stored is its path")
        ShotStore.set_host(host)
        self.addCleanup(ShotStore.set_host, None)
        self.assertTrue(names("PANEL|LATCH", "LATCH"), "the running host by default")
        shot = ShotBlock(0, "S", 0, 10, objects=["LATCH", "LATCH.001"],
                         metadata={"csv_objects": [{"name": "PANEL|LATCH", "kind": "scene"}]})
        self.assertEqual(shot.classify_objects(), {"LATCH": "valid", "LATCH.001": "scene_discovered"})

    def test_pure_resolver_finds_every_name(self):
        self.assertEqual(ShotStore().member_nodes("door"), ["door"])
        self.assertEqual(ShotStore().resolve_member("door"), ("door", "found"))

    def test_resolve_member_reads_the_nodes_a_name_answers_to(self):
        class _Scene(shot_model.PureShotsHost):
            NODES = {"lid": ["|a|lid", "|b|lid"], "door": ["|AC:door"],
                     # A group whose mesh inside it carries its name: one object, the group (2026-11-25, a
                     # production button; an engine's delivery reader already reads such a chain as one).
                     "button": ["|panel|button", "|panel|button|geo|button"]}

            def member_nodes(self, name):
                return list(self.NODES.get(name, []))

        store = ShotStore(host=_Scene())
        self.assertEqual(store.resolve_member("door"), ("|AC:door", "found"))
        self.assertEqual(store.resolve_member("lid"), ("lid", "ambiguous"))
        self.assertEqual(store.resolve_member("hinge"), ("hinge", "missing"))
        self.assertEqual(store.resolve_member("button"), ("|panel|button", "found"))

    def test_rename_members_merges_two_names_for_one_node(self):
        """A build stores a doc name it cannot resolve as written, and the
        scene scan later adds the node's long path beside it: one node, two
        members (a production scene's A01_1 held ``KEYS`` and
        ``|INTERACTIVE|KEYS_GRP|KEYS`` and shipped ``KEYS`` twice).  Re-pointing
        the doc name leaves one member, and the sets follow it."""
        store = _store([])
        shot = store.define_shot("A", 0, 10, objects=["KEYS", "|g|KEYS", "|g|lid"])
        store.set_object_pinned("KEYS")
        store.set_object_hidden("KEYS")
        store.locked_objects = {"KEYS"}

        self.assertTrue(store.rename_members({"KEYS": "|g|KEYS"}))

        self.assertEqual(shot.objects, ["|g|KEYS", "|g|lid"])
        self.assertEqual(store.pinned_objects, {"|g|KEYS"})
        self.assertEqual(store.hidden_objects, {"|g|KEYS"})
        self.assertEqual(store.locked_objects, {"|g|KEYS"})

    def test_rename_members_is_a_no_op_without_a_held_name(self):
        store = _store([])
        shot = store.define_shot("A", 0, 10, objects=["|g|lid"])
        self.assertFalse(store.rename_members({"KEYS": "|g|KEYS", "x": "x"}))
        self.assertEqual(shot.objects, ["|g|lid"])

    def test_held_names_are_members_and_object_sets(self):
        store = _store([])
        store.define_shot("A", 0, 10, objects=["|g|lid"])
        store.set_object_pinned("TYPO")
        store.locked_objects = {"|g|cam"}
        self.assertEqual(store.held_names(), {"|g|lid", "TYPO", "|g|cam"})

    def test_new_statuses_have_colors(self):
        from pythontk.core_utils.engines.shots.shot_model import SHOT_PALETTE

        for key in (
            "not_in_shot",
            "ambiguous_object",
            "behavior_conflict",
            "unknown_behavior",
            "not_in_doc",
            "no_objects",
        ):
            self.assertIn(key, SHOT_PALETTE, key)

    def test_every_status_names_its_severity(self):
        """A UI marks a status by its severity (a glyph, an icon), not only
        by its color: SHOT_STATUS_LEVELS names the level each status is
        colored as."""
        from pythontk import Palette
        from pythontk.core_utils.engines.shots.shot_model import (
            SHOT_PALETTE,
            SHOT_STATUS_LEVELS,
        )

        levels = Palette.status()
        for status, level in SHOT_STATUS_LEVELS.items():
            self.assertIn(level, levels, status)
            self.assertEqual(SHOT_PALETTE[status], levels[level], status)
        for level in levels:
            self.assertEqual(SHOT_STATUS_LEVELS.get(level, level), level)


# ===========================================================================
# ShotStore — CRUD / observer / gap-lock / snap / compute_gap / (de)serialize
# ===========================================================================


class TestShotStoreCrud(_ShotTest):
    def test_define_shot_assigns_incrementing_ids(self):
        s = ShotStore()
        a = s.define_shot("A", 0, 10)
        b = s.define_shot("B", 20, 30)
        self.assertEqual(a.shot_id, 0)
        self.assertEqual(b.shot_id, 1)
        self.assertEqual(len(s.shots), 2)

    def test_define_shot_snaps_and_dedupes_objects(self):
        s = ShotStore()  # snap on by default
        shot = s.define_shot("A", 0.4, 10.6, objects=["b", "a", "a"])
        self.assertEqual(shot.start, 0.0)
        self.assertEqual(shot.end, 11.0)
        self.assertEqual(shot.objects, ["a", "b"])  # sorted, de-duplicated

    def test_update_shot(self):
        s = _store([])
        shot = s.define_shot("A", 0, 10)
        s.update_shot(shot.shot_id, start=5, end=25, name="A2")
        self.assertEqual((shot.start, shot.end, shot.name), (5, 25, "A2"))

    def test_update_shot_inverted_bounds_clamped(self):
        s = _store([])
        shot = s.define_shot("A", 0, 10)
        s.update_shot(shot.shot_id, end=-5)  # end below start
        self.assertEqual(shot.end, shot.start)

    def test_update_missing_shot_returns_none(self):
        self.assertIsNone(ShotStore().update_shot(999, start=1))

    def test_remove_shot(self):
        s = ShotStore()
        shot = s.define_shot("A", 0, 10)
        self.assertTrue(s.remove_shot(shot.shot_id))
        self.assertFalse(s.remove_shot(shot.shot_id))
        self.assertEqual(s.shots, [])

    def test_a_removed_shot_leaves_its_claims_to_no_shot(self):
        """Bug: ``remove_shot`` left the shot's claims on its id, and
        ``define_shot`` hands the next shot that id -- which then held the
        removed shot's keys as its own (its Build deleted them as behaviors
        its doc had dropped).  The keys stay in the scene, so their claims
        stay too, owned by no shot; undoing the removal gives them back.
        Fixed: 2026-10-04
        """
        from pythontk.core_utils.engines.shots.shot_ledger import NO_OWNER

        s = ShotStore()
        s.define_shot("A", 0, 10)
        b = s.define_shot("B", 20, 30)
        s.edit_ledger.record_key("c", 30.0, b.shot_id, "end")
        s.edit_ledger.record_authored("d", 20.0, b.shot_id, "show", "door", "x")
        s.push_boundary_snapshot()
        s.remove_shot(b.shot_id)
        self.assertEqual(s.edit_ledger.key_records("c"), [(30.0, NO_OWNER, "")])
        self.assertEqual(s.edit_ledger.authored(owner=NO_OWNER), [("d", 20.0)])

        self.assertTrue(s.restore_boundary_snapshot())
        self.assertEqual(s.edit_ledger.key_records("c"), [(30.0, b.shot_id, "end")])
        self.assertEqual(s.edit_ledger.authored(owner=b.shot_id), [("d", 20.0)])
        self.assertTrue(s.redo_boundary_snapshot())
        self.assertEqual(s.edit_ledger.authored(owner=b.shot_id), [])

        c = s.define_shot("C", 20, 30)
        self.assertEqual(c.shot_id, b.shot_id, "the id is handed on")
        self.assertEqual(s.edit_ledger.authored_pairs(c.shot_id), set())
        self.assertEqual(s.edit_ledger.key_records("c"), [(30.0, NO_OWNER, "")])

    def test_a_loaded_claim_no_shot_owns_is_owned_by_none(self):
        """Bug: data saved before ``remove_shot`` disowned claims still names
        removed shots as owners, so the next shot given such an id inherited
        them on load.  Loading leaves them to no shot; live owners keep theirs.
        Fixed: 2026-10-04
        """
        from pythontk.core_utils.engines.shots.shot_ledger import NO_OWNER

        s = ShotStore()
        a = s.define_shot("A", 0, 10)
        s.edit_ledger.record_key("c", 10.0, a.shot_id, "end")
        s.edit_ledger.record_key("c", 30.0, 7, "end")  # shot 7 was removed
        s.edit_ledger.record_authored("d", 20.0, 7, "show", "door", "x")

        loaded = ShotStore.from_dict(s.to_dict())
        self.assertEqual(
            loaded.edit_ledger.key_records("c"),
            [(10.0, a.shot_id, "end"), (30.0, NO_OWNER, "")],
        )
        self.assertEqual(loaded.edit_ledger.authored(owner=NO_OWNER), [("d", 20.0)])
        self.assertEqual(loaded.edit_ledger.authored_pairs(7), set())

    def test_append_shot_gap_placement(self):
        s = _store([])
        a = s.append_shot("A", duration=10)  # start 0
        b = s.append_shot("B", duration=5, gap=3)  # start a.end + 3 = 13
        self.assertEqual((a.start, a.end), (0, 10))
        self.assertEqual((b.start, b.end), (13, 18))

    def test_lookups(self):
        s = ShotStore()
        a = s.define_shot("A", 0, 10)
        self.assertIs(s.shot_by_id(a.shot_id), a)
        self.assertIs(s.shot_by_name("A"), a)
        self.assertIsNone(s.shot_by_id(42))
        self.assertIsNone(s.shot_by_name("X"))

    def test_sorted_shots(self):
        s = ShotStore()
        s.define_shot("B", 20, 30)
        s.define_shot("A", 0, 10)
        self.assertEqual([sh.name for sh in s.sorted_shots()], ["A", "B"])

    def test_remove_object_from_shots(self):
        s = ShotStore()
        s.define_shot("A", 0, 10, objects=["a", "b"])
        s.define_shot("B", 20, 30, objects=["a"])
        s.set_object_pinned("a")
        s.remove_object_from_shots("a")
        self.assertNotIn("a", s.shots[0].objects)
        self.assertNotIn("a", s.shots[1].objects)
        self.assertNotIn("a", s.pinned_objects)


class TestShotStoreObserver(_ShotTest):
    def test_listener_receives_typed_events(self):
        s = ShotStore()
        events = []
        s.add_listener(events.append)
        shot = s.define_shot("A", 0, 10)
        s.update_shot(shot.shot_id, name="A2")
        s.remove_shot(shot.shot_id)
        self.assertEqual(
            [type(e).__name__ for e in events],
            ["ShotDefined", "ShotUpdated", "ShotRemoved"],
        )

    def test_remove_listener(self):
        s = ShotStore()
        events = []
        s.add_listener(events.append)
        s.remove_listener(events.append)
        s.define_shot("A", 0, 10)
        self.assertEqual(events, [])

    def test_batch_update_coalesces_to_single_batch_complete(self):
        s = ShotStore()
        events = []
        s.add_listener(events.append)
        with s.batch_update():
            s.define_shot("A", 0, 10)
            s.define_shot("B", 20, 30)
        self.assertEqual([type(e).__name__ for e in events], ["BatchComplete"])

    def test_broken_listener_does_not_break_store(self):
        s = ShotStore()
        ok = []

        def boom(evt):
            raise RuntimeError("nope")

        s.add_listener(boom)
        s.add_listener(ok.append)
        # A raising listener must not break the store, but it must be logged
        # (asserting via assertLogs also keeps the warning off the console).
        with self.assertLogs(shot_model._log, level="WARNING"):
            s.define_shot("A", 0, 10)
        self.assertEqual(len(ok), 1)  # the healthy listener still fired

    def test_set_active_shot_fires_once(self):
        s = ShotStore()
        shot = s.define_shot("A", 0, 10)
        events = []
        s.add_listener(events.append)
        s.set_active_shot(shot.shot_id)
        self.assertEqual(s.active_shot_id, shot.shot_id)
        s.set_active_shot(shot.shot_id)  # same id → no second event
        self.assertEqual([type(e).__name__ for e in events], ["ActiveShotChanged"])


class TestShotStoreGapLock(_ShotTest):
    def test_gap_lock_unlock(self):
        s = ShotStore()
        self.assertFalse(s.is_gap_locked(1, 2))
        s.lock_gap(1, 2)
        self.assertTrue(s.is_gap_locked(1, 2))
        s.unlock_gap(1, 2)
        self.assertFalse(s.is_gap_locked(1, 2))

    def test_lock_all_unlock_all(self):
        s = ShotStore()
        a = s.define_shot("A", 0, 10)
        b = s.define_shot("B", 20, 30)
        c = s.define_shot("C", 40, 50)
        s.lock_all_gaps()
        self.assertTrue(s.is_gap_locked(a.shot_id, b.shot_id))
        self.assertTrue(s.is_gap_locked(b.shot_id, c.shot_id))
        s.unlock_all_gaps()
        self.assertEqual(s.locked_gaps, set())

    def test_a_lock_survives_the_shots_around_its_gap_changing(self):
        """A lock names its gap by the flanking ids, and those went stale on
        every insert or delete beside it -- the gaps that replaced the locked
        one opened unlocked, silently (2026-09-07: "I locked all gaps and
        they automatically became unlocked a few operations later")."""
        s = ShotStore()
        a = s.define_shot("A", 0, 10)
        b = s.define_shot("B", 20, 30)
        c = s.define_shot("C", 40, 50)
        s.lock_all_gaps()
        ab, bc = (a.shot_id, b.shot_id), (b.shot_id, c.shot_id)

        n = s.define_shot("N", 12, 18)  # inserted into the locked gap A-B
        self.assertEqual(
            s.locked_gaps,
            {(a.shot_id, n.shot_id), (n.shot_id, b.shot_id), bc},
            "both gaps that replaced A-B inherit its lock",
        )
        s.remove_shot(n.shot_id)
        self.assertEqual(
            s.locked_gaps, {ab, bc}, "the gap that replaced two locked ones is locked"
        )
        s.remove_shot(b.shot_id)
        self.assertEqual(s.locked_gaps, {(a.shot_id, c.shot_id)})
        s.remove_shot(a.shot_id)
        self.assertEqual(s.locked_gaps, set(), "no shot before C: nothing to lock")

    def test_undo_and_redo_put_the_locks_of_their_moment_back(self):
        s = ShotStore()
        a = s.define_shot("A", 0, 10)
        b = s.define_shot("B", 20, 30)
        c = s.define_shot("C", 40, 50)
        s.lock_all_gaps()
        s.push_boundary_snapshot()
        s.remove_shot(b.shot_id)
        self.assertEqual(s.locked_gaps, {(a.shot_id, c.shot_id)})
        self.assertTrue(s.restore_boundary_snapshot())
        self.assertEqual(
            s.locked_gaps,
            {(a.shot_id, b.shot_id), (b.shot_id, c.shot_id)},
            "undoing the delete brings B back with its two locks",
        )
        self.assertTrue(s.redo_boundary_snapshot())
        self.assertEqual(s.locked_gaps, {(a.shot_id, c.shot_id)})


class TestShotStoreDerived(_ShotTest):
    def test_snap_rounds_when_enabled(self):
        s = ShotStore()  # snap on
        self.assertEqual(s.snap(10.4), 10.0)
        self.assertEqual(s.snap(10.6), 11.0)

    def test_snap_passthrough_when_disabled(self):
        s = _store([])
        self.assertEqual(s.snap(10.4), 10.4)

    def test_compute_gap_median(self):
        s = _store([])
        s.define_shot("A", 0, 10)
        s.define_shot("B", 20, 30)  # gap 10
        s.define_shot("C", 50, 60)  # gap 20
        self.assertEqual(s.compute_gap(), 15.0)  # mean of [10, 20]

    def test_compute_gap_fewer_than_two_shots(self):
        s = ShotStore()
        s.gap = 7.0
        s.define_shot("A", 0, 10)
        self.assertEqual(s.compute_gap(), 7.0)

    def test_rescale_to_fps_moves_every_claim(self):
        """Bug: a frame-rate change moved the shot bounds and left every
        ledger claim on the old clock -- its key moved with the clock, so the
        claim named a frame nothing sat on, and the key read as the
        animator's.  The hand-off already retimed claims on a clock change.
        Fixed: 2026-10-04
        """
        s = _store([])
        s.scene_fps = 30.0
        shot = s.define_shot("A", 100, 300)
        led = s.edit_ledger
        led.record_authored("door.v", 100.0, shot.shot_id, "show", "door", "s")
        led.record_key("door.tx", 300.0, shot.shot_id, "end")
        led.record_step("door.tx", 290.0, "auto", "auto")
        s.rescale_to_fps(24.0)
        self.assertEqual((shot.start, shot.end), (80.0, 240.0))
        self.assertEqual(led.authored(owner=shot.shot_id), [("door.v", 80.0)])
        self.assertEqual(led.key_records("door.tx"), [(240.0, shot.shot_id, "end")])
        self.assertEqual(led.step_times("door.tx"), [232.0])


class TestShotStoreSerialisation(_ShotTest):
    def test_to_from_dict_round_trip(self):
        s = _store([])
        s.define_shot(
            "A",
            0,
            10,
            objects=["a"],
            description="first",
            metadata={"section": "intro"},
        )
        s.define_shot("B", 20, 30, objects=["b"], locked=True)
        s.set_object_hidden("a")
        s.set_object_pinned("b")
        s.gap = 5.0
        s.detection_mode = "skip_zero"
        s.detection_threshold = 8.0
        s.lock_gap(0, 1)
        s.source_csv = "x.csv"
        s.manifest_edits = {"x.csv": {"version": 1, "steps": {"A": {"name": "A1"}}}}
        s.manifest_tags = {"x.csv": {"A": "tag3"}, "": {"B": "tag1"}}
        s.clip_name_strategy = "sequence"

        data = s.to_dict()
        restored = ShotStore.from_dict(data)
        # A restored store must serialize back to the identical dict.
        self.assertEqual(restored.to_dict(), data)

    def test_a_new_store_defaults_to_the_production_gap(self):
        """Maintainer 2026-10-11: a NEW store defaults to a gap of 10 (the
        production spacing); a gap of 0 shared a seam frame between shots."""
        self.assertEqual(ShotStore.DEFAULT_GAP, 10.0)
        self.assertEqual(ShotStore().gap, 10.0)
        self.assertEqual(ShotStore().to_dict()["gap"], 10.0)

    def test_a_saved_scene_keeps_its_gap(self):
        """Existing scenes keep their saved gap -- 0 included -- and a payload
        written before the gap was saved reads as the old default, 0."""
        data = _store([]).to_dict()
        for saved in (0.0, 4.0, 10.0):
            data["gap"] = saved
            self.assertEqual(ShotStore.from_dict(data).gap, saved)
        del data["gap"]
        self.assertEqual(ShotStore.from_dict(data).gap, 0.0)

    def test_manifest_edits_read_tolerantly(self):
        """A scene saved before the field, or holding a malformed layer,
        loads with what is readable."""
        data = _store([]).to_dict()
        del data["manifest_edits"]
        self.assertEqual(ShotStore.from_dict(data).manifest_edits, {})
        data["manifest_edits"] = {"ok.csv": {"steps": {}}, "bad.csv": "garbage"}
        self.assertEqual(
            ShotStore.from_dict(data).manifest_edits, {"ok.csv": {"steps": {}}}
        )

    def test_manifest_tags_read_tolerantly(self):
        """A scene saved before the field loads with no tags; a malformed
        layer or tag is dropped, the readable rest kept."""
        data = _store([]).to_dict()
        del data["manifest_tags"]
        self.assertEqual(ShotStore.from_dict(data).manifest_tags, {})
        data["manifest_tags"] = {
            "ok.csv": {"A": "tag2", "B": 7, "C": ""},
            "bad.csv": "garbage",
        }
        self.assertEqual(
            ShotStore.from_dict(data).manifest_tags, {"ok.csv": {"A": "tag2"}}
        )

    def test_manifest_options_round_trip_and_read_tolerantly(self):
        """How the scene reads each sheet (2026-10-12): kept with the store,
        absent from an older scene, a malformed record dropped."""
        store = _store([])
        store.manifest_options = {
            "x.csv": {"template": "default", "values": {"object_case": "upper"}}
        }
        data = store.to_dict()
        self.assertEqual(
            ShotStore.from_dict(data).manifest_options, store.manifest_options
        )
        del data["manifest_options"]
        self.assertEqual(ShotStore.from_dict(data).manifest_options, {})
        data["manifest_options"] = {
            "a.csv": {"template": 3, "values": "x"},
            "b.csv": "garbage",
        }
        self.assertEqual(
            ShotStore.from_dict(data).manifest_options,
            {"a.csv": {"template": None, "values": {}}},
        )

    def test_the_behavior_modes_survive_a_save(self):
        """The scene's behavior modes (``ManifestEdits.set_behavior_modes``)
        are saved with the options, a record of modes alone stays one, and a
        malformed modes entry is dropped."""
        store = _store([])
        store.manifest_options = {
            "x.csv": {
                "template": "default",
                "values": {},
                "behaviors": {"key": ["highlight"], "marker": ["show"]},
            },
            "y.csv": {"behaviors": {"key": [], "marker": ["hide"]}},
        }
        data = json.loads(json.dumps(store.to_dict()))
        self.assertEqual(
            ShotStore.from_dict(data).manifest_options, store.manifest_options
        )
        data["manifest_options"]["x.csv"]["behaviors"] = {"key": "highlight"}
        self.assertEqual(
            ShotStore.from_dict(data).manifest_options["x.csv"],
            {"template": "default", "values": {}},
        )

    def test_to_export_view_shape(self):
        """One record, one join key: a shot ships what a clip cannot hold --
        its description and its shipped metadata (``shipped_metadata``) --
        joined to its take by clip name; its frames are the take's (one take
        per shot), so the record states none (version 2, 2026-11-05). An
        empty description or metadata is left out rather than written empty,
        and a shot never ships its members nor a key not shipped (the tools'
        bookkeeping, which stays in the scene)."""
        s = _store([])
        s.set_shipped_metadata(["section", "beats"])
        s.define_shot(
            "Intro_Shot",
            0,
            10,
            objects=["|grp|hero"],
            description="d",
            metadata={"section": "A", "beats": (1, 2), "object_status": {}},
        )
        s.define_shot("Plain", 20, 30, metadata={"step_link": "A"})
        view = s.to_export_view()
        self.assertEqual(list(view), [SceneRecords.SHOTS.key])
        meta = view[SceneRecords.SHOTS.key]
        # The scene's rate rides too: what a GLB, carrying the record as it
        # stands, cannot hold (24, the pure store's).
        self.assertEqual(meta, {"version": 3, "shots": meta["shots"], "fps": 24.0})
        self.assertEqual(
            meta["shots"][0],
            {
                "clip": "Intro_Shot",
                "description": "d",
                # A tuple ships as JSON spells it.
                "metadata": {"section": "A", "beats": [1, 2]},
            },
        )
        # Nothing to say: the clip alone.
        self.assertEqual(meta["shots"][1], {"clip": "Plain"})

    def test_a_scene_saved_before_shipped_metadata_ships_the_manifests_fields(self):
        """A store saved before it declared what ships (no
        ``shipped_metadata`` in its data: every scene built before
        2026-11-05) ships the manifest's own fields
        (``ShotStore.MANIFEST_FIELDS``) -- never nothing until someone builds
        again -- and still none of the tools' bookkeeping."""
        s = _store([])
        s.set_shipped_metadata(["section"])
        s.define_shot(
            "A01",
            0,
            10,
            metadata={"section": "A", "object_status": {}, "manifest_built": 1},
        )
        data = s.to_dict()
        del data["shipped_metadata"]
        old = ShotStore.from_dict(data)
        self.assertEqual(old.shipped_metadata, ShotStore.MANIFEST_FIELDS)
        (entry,) = old.to_export_view()[SceneRecords.SHOTS.key]["shots"]
        self.assertEqual(entry, {"clip": "A01", "metadata": {"section": "A"}})

    def test_a_store_that_ships_no_metadata_says_so_and_ships_none(self):
        """An explicit empty ``shipped_metadata`` is a choice, kept as made:
        the shots ship their clips alone."""
        s = _store([])
        s.set_shipped_metadata([])
        s.define_shot("A01", 0, 10, metadata={"section": "A", "step": "A01"})
        reopened = ShotStore.from_dict(s.to_dict())
        self.assertEqual(reopened.shipped_metadata, frozenset())
        (entry,) = reopened.to_export_view()[SceneRecords.SHOTS.key]["shots"]
        self.assertEqual(entry, {"clip": "A01"})

    def test_a_metadata_value_json_cannot_hold_ships_as_its_string_warned(self):
        """The metadata dict is the scene's: a shipped value JSON cannot hold
        is shipped as its string form (the stored record's own rule) and
        said, naming the shot."""
        s = _store([])
        s.set_shipped_metadata(["tags", "ok"])
        s.define_shot("Odd", 0, 10, metadata={"tags": {"b"}, "ok": 1})
        with self.assertLogs(level="WARNING") as logged:
            (entry,) = s.to_export_view()[SceneRecords.SHOTS.key]["shots"]
        self.assertEqual(entry["metadata"], {"tags": "{'b'}", "ok": 1})
        self.assertTrue(any("'Odd'" in line for line in logged.output), logged.output)

    def test_no_machine_path_reaches_the_export_view(self):
        """A behavior's ``source_path`` (the author's audio file) is the
        authoring store's: the shot keeps it, so the manifest re-keys from it,
        but the delivery's record carries name, behavior and kind only
        (``ShotStore.AUTHORING_ONLY_KEYS``) -- an FBX or GLB never ships a
        machine path."""
        path = "C:\\Users\\artist\\vo\\vo_01.wav"
        s = ShotStore()
        s.define_shot(
            "Intro",
            1,
            100,
            metadata={
                "behaviors": [
                    {
                        "name": "vo_01",
                        "behavior": "play",
                        "kind": "audio",
                        "source_path": path,
                    }
                ]
            },
        )
        view = s.to_export_view()
        (entry,) = view[SceneRecords.SHOTS.key]["shots"]
        self.assertEqual(
            entry["metadata"]["behaviors"],
            [{"name": "vo_01", "behavior": "play", "kind": "audio"}],
        )
        self.assertNotIn("vo_01.wav", json.dumps(view))
        self.assertNotIn("Users", json.dumps(view))
        # The authoring store keeps it.
        (shot,) = s.sorted_shots()
        self.assertEqual(shot.metadata["behaviors"][0]["source_path"], path)

    def test_the_takes_are_the_stores_one_per_shot_named_by_the_record(self):
        """``ShotStore.declared_takes``: the export-time take list -- each
        shot's clip name and range, in timeline order, named by the same
        pass that names the record's clips."""
        s = _store([])
        s.define_shot("Late", 20, 30)
        s.define_shot("Early", 0, 10)
        s.clip_name_strategy = "sequence"
        ShotStore.set_active(s)
        self.addCleanup(ShotStore.clear_active)
        self.assertEqual(
            ShotStore.declared_takes(),
            [
                {"name": "010_Early", "start": 0, "end": 10},
                {"name": "020_Late", "start": 20, "end": 30},
            ],
        )
        (record,) = s.export_records()
        clips = [e["clip"] for e in record.payload["shots"]]
        self.assertEqual(clips, [t["name"] for t in ShotStore.declared_takes()])


class TestTakesInsideAShot(_ShotTest):
    """A shot is a step, and holds the takes its step plays: each a named span
    inside it, an export's clip (the maintainer, 2026-11-25: a step's shot is
    never split into parts; its two either-order actions still ship a clip each)."""

    def store(self):
        s = _store([])
        s.set_shipped_metadata(["section"])
        s.define_shot("IN_01", 0, 50)  # a step that only speaks
        s.define_shot("A01", 60, 300, description="Unlock both locks", metadata={"section": "A"})
        s.define_shot("A02", 310, 400)
        s.define_shot("Old", 410, 450)  # a scene of takes cut as shots: it declares none
        ShotStore.set_active(s)
        self.addCleanup(ShotStore.clear_active)
        return s

    def test_an_export_declares_a_shots_takes_and_a_shot_that_plays_none_declares_none(self):
        s = self.store()
        self.assertIsNone(s.takes_of(s.shot_by_name("A01")), "none declared: the shot is its own take")
        s.set_takes(s.shot_by_name("IN_01").shot_id, [])
        s.set_takes(s.shot_by_name("A01").shot_id, [("A01_1", 60, 171), ("A01_2", 181, 291)])
        s.set_takes(s.shot_by_name("A02").shot_id, [("A02", None, None)])  # no span: the whole shot
        self.assertEqual(
            ShotStore.declared_takes(),
            [
                {"name": "A01_1", "start": 60, "end": 171},
                {"name": "A01_2", "start": 181, "end": 291},
                {"name": "A02", "start": 310, "end": 400},
                {"name": "Old", "start": 410, "end": 450},
            ],
        )
        self.assertEqual(ShotStore.declared_range(), (60, 450), "what the export ships")
        (record,) = s.export_records()
        self.assertEqual(
            record.payload["shots"][:2],
            [
                {"clip": "A01_1", "description": "Unlock both locks", "metadata": {"section": "A"}},
                {"clip": "A01_2", "description": "Unlock both locks", "metadata": {"section": "A"}},
            ],
            "each take ships its step's words, joined by its clip",
        )
        self.assertEqual([e["clip"] for e in record.payload["shots"]], [t["name"] for t in ShotStore.declared_takes()])

    def test_takes_ride_their_shot_and_are_kept_with_the_scene(self):
        s = self.store()
        a01 = s.shot_by_name("A01")
        s.set_takes(a01.shot_id, [("A01_1", 60, 171), ("A01_2", 181, 291)])
        from pythontk.core_utils.engines.shots.shot_sequencer import ShotSequencer

        seq = ShotSequencer(store=s)
        seq.move_shot(a01.shot_id, 100)  # moved whole, its content with it
        self.assertEqual(s.takes_of(a01), [("A01_1", 100, 211), ("A01_2", 221, 331)])
        again = ShotStore.from_dict(json.loads(json.dumps(s.to_dict())))
        self.assertEqual(again.takes_of(again.shot_by_name("A01")), [("A01_1", 100, 211), ("A01_2", 221, 331)])
        # Bounds written with no key moved: each take keeps its frames.
        s.update_shot(a01.shot_id, start=90, end=360)
        self.assertEqual(s.takes_of(a01), [("A01_1", 100, 211), ("A01_2", 221, 331)])
        seq.resize_shot_bounds(a01.shot_id, 95, 360, clamp=False)  # an edge drag
        self.assertEqual(s.takes_of(a01), [("A01_1", 100, 211), ("A01_2", 221, 331)])
        # A retime scales them with the keys.
        s.update_shot(a01.shot_id, start=100, end=340)
        seq.resize_shot(a01.shot_id, 100, 580)  # twice as long
        self.assertEqual(s.takes_of(a01), [("A01_1", 100, 322), ("A01_2", 342, 562)])
        s.set_takes(a01.shot_id, None)
        self.assertIsNone(s.takes_of(a01), "none declared again")

    def test_a_take_is_inside_its_shot_and_named_as_no_other_clip(self):
        s = self.store()
        a01 = s.shot_by_name("A01").shot_id
        for takes, why in (
            ([("A01_1", 50, 100)], "outside"),
            ([("A01_1", 200, 200)], "no length"),
            ([("A01_1", 60, 100), ("a01_1", 110, 150)], "twice in one shot"),
            ([("A02", 60, 100)], "another shot's name"),
            ([("bad name", 60, 100)], "no clip name"),
        ):
            with self.assertRaises(ValueError, msg=why):
                s.set_takes(a01, takes)
        s.set_takes(a01, [("A01_1", 60, 100)])
        with self.assertRaises(ValueError, msg="another shot's take"):
            s.set_takes(s.shot_by_name("A02").shot_id, [("A01_1", 310, 350)])
        self.assertIsNotNone(s.name_error("A01_1"), "a shot cannot take a take's name")
        s.set_takes(s.shot_by_name("A02").shot_id, [("A02", 310, 350)])  # its own shot's name is its to use

    def test_a_frame_rate_change_scales_each_take_with_its_shot(self):
        """Bug: ``rescale_to_fps`` scaled a shot's bounds and left its takes'
        offsets (frames from the shot's start) as they were: at 24 to 30 fps
        a shot [240, 480] read [300, 600] with takes [300-420], [420-540],
        its last fifth in no clip and never exported.
        Fixed: 2026-11-26"""
        s = _store([])
        s.scene_fps = 24.0
        shot = s.define_shot("A01", 240, 480)
        s.set_takes(shot.shot_id, [("A01_1", 240, 360), ("A01_2", 360, 480)])
        s.rescale_to_fps(30.0)
        self.assertEqual((shot.start, shot.end), (300, 600))
        self.assertEqual(s.takes_of(shot), [("A01_1", 300, 450), ("A01_2", 450, 600)])

    def test_a_name_the_store_derives_is_no_take_of_any_shot(self):
        """Bug: ``unique_name`` derived from the shots' names alone while a
        take's name is a clip too, so a split's default tail (``A01_2``) was
        the head's own take and the store refused it.
        Fixed: 2026-11-26"""
        s = _store([])
        a01 = s.define_shot("A01", 0, 100)
        s.set_takes(a01.shot_id, [("A01_1", 0, 40), ("A01_2", 60, 100)])
        for base in ("A01_2", "a01_1"):
            name = s.unique_name(base)
            self.assertNotIn(name.casefold(), {"a01_1", "a01_2"}, base)
            self.assertIsNone(s.name_error(name), base)

    def test_a_take_its_shot_leaves_no_room_for_is_dropped_and_said(self):
        """Bug: rebasing and reading a take clamped both its ends into the
        shot, so one a trim left no room for was kept as 50..50 and an export
        declared a clip of no length.  It is dropped and said; one the bounds
        cut is cut.
        Fixed: 2026-11-26"""
        s = _store([])
        ShotStore.set_active(s)
        self.addCleanup(ShotStore.clear_active)
        a01 = s.define_shot("A01", 0, 100)
        s.set_takes(a01.shot_id, [("A01_1", 0, 40), ("A01_2", 60, 100)])
        with self.assertLogs(shot_model._log, "WARNING") as said:
            s.update_shot(a01.shot_id, end=50)
        self.assertIn("A01_2", "\n".join(said.output))
        self.assertEqual(s.takes_of(a01), [("A01_1", 0, 40)])
        self.assertEqual(ShotStore.declared_takes(), [{"name": "A01_1", "start": 0, "end": 40}])
        # A record past its shot that no rebase saw (written as saved) is
        # read as none, never as a clip of no length.
        meta = dict(a01.metadata)
        meta[ShotStore.TAKES] = [{"name": "A01_1", "start": 0, "end": 40}, {"name": "A01_3", "start": 60, "end": 90}]
        a01.metadata = meta
        self.assertEqual(s.takes_of(a01), [("A01_1", 0, 40)])


class TestPersistedPayloadPinned(_ShotTest):
    """Characterization pin: what a store saves is a contract older scenes
    hold, so its spelling and bytes never move with the code."""

    def test_the_saved_record_is_pinned_byte_for_byte(self):
        store = ShotStoreConformance.fill(ShotStore())
        self.assertEqual(
            SceneRecords.SHOT_STORE.encode(store.to_dict()),
            ShotStoreConformance.payload(),
        )

    def test_a_reloaded_store_saves_the_same_bytes(self):
        payload = ShotStoreConformance.payload()
        restored = ShotStore.from_dict(SceneRecords.SHOT_STORE.decode(payload))
        self.assertEqual(SceneRecords.SHOT_STORE.encode(restored.to_dict()), payload)

    def test_the_case_document_carries_the_payload(self):
        doc = ShotStoreConformance.cases()
        self.assertEqual(
            [c["payload"] for c in doc["cases"]], [ShotStoreConformance.payload()]
        )
        self.assertIn(
            '"member_ids": {"pin_cube": "U-1"}',
            ShotStoreConformance.payload({"pin_cube": "U-1"}),
        )


# ===========================================================================
# The host adapter (``ShotsHost``) -- the one store over a fake host
# ===========================================================================


class _FakeHost(shot_model.PureShotsHost):
    """A host double over the pure defaults: a scene of plain values, and a
    record of what the store asked of it."""

    def __init__(self, available=True, keys_keep_time=True):
        self._available = available
        self.keys_keep_time = keys_keep_time
        self.asked = []
        self.published = []
        self.producer = []
        self.synced = []
        self.backend = None
        self.undone = None

    def available(self):
        return self._available

    def persistence(self):
        self.asked.append("persistence")
        return self.backend

    def scene_fps(self):
        return 30.0

    def detection(self):
        host = self

        class Detection:
            @staticmethod
            def detect_shot_regions(gap_threshold):
                host.asked.append(("auto", gap_threshold))
                return [{"name": "A", "start": 0, "end": 10, "objects": []}]

            @staticmethod
            def regions_from_selected_keys(gap_threshold, key_filter):
                host.asked.append(("keys", gap_threshold, key_filter))
                return []

        return Detection

    def follow_renames(self, store):
        self.asked.append("follow_renames")
        return False

    def audio_spans(self):
        return [(5.0, 8.0), (40.0, None)]

    @contextmanager
    def undo_step(self, store, label, snapshot):
        """A native queue of one named step per edit: paired when the edit
        changed the records, its marker the label."""
        self.asked.append(("undo_step", label, snapshot))
        edit = store.EditHandle()
        try:
            yield edit
        finally:
            edit.tag = (edit.changed, label)

    def step_crossed(self, marker, redo):
        return marker is None or marker == self.undone

    def install_undo_sync(self, on_step):
        self.synced.append(("install", on_step))

    def remove_undo_sync(self, on_step):
        self.synced.append(("remove", on_step))

    def publish_records(self, records):
        self.published.append(dict(records))
        return "data_export"

    def export_producer(self, enabled):
        self.producer.append(enabled)

    def transfer(self):
        return _FakeTransfer(self)


class _FakeTransfer(object):
    """The fake host's hand-off naming: names upper-cased on the carrier,
    every claim on ``HERO``."""

    def __init__(self, host):
        self.host = host

    def spell(self, name):
        return name.upper()

    def curve_refs(self):
        return lambda key: ("HERO", key)

    def curve_key(self, node, label):
        return label if node == "hero" else None

    def key_exists(self, curve, time):
        return True

    def resolve(self, name):
        return name.lower()

    def channels(self, names):
        self.host.asked.append(("channels", names))
        return None

    def write_channels(self, node, records):
        self.host.asked.append(("write_channels", node, records))
        return 1

    def audio(self):
        return []

    def write_audio(self, clips):
        return 0


class _HostTest(_ShotTest):
    """Isolates the process-wide host state a test injects or registers."""

    def setUp(self):
        super().setUp()
        saved = (
            ShotStore._host,
            ShotStore._host_source,
            dict(ShotStore._host_resolvers),
        )

        def restore():
            ShotStore._host, ShotStore._host_source = saved[0], saved[1]
            ShotStore._host_resolvers.clear()
            ShotStore._host_resolvers.update(saved[2])

        self.addCleanup(restore)
        ShotStore._host = ShotStore._host_source = None
        ShotStore._host_resolvers.clear()


class TestShotsHostSeam(_HostTest):
    """How a store finds its host: injected, registered, or the pure one."""

    def test_with_no_host_a_store_runs_on_the_pure_defaults(self):
        store = ShotStore()
        self.assertIsInstance(store.host, shot_model.PureShotsHost)
        self.assertIsInstance(store.host, shot_model.ShotsHost)
        self.assertIsNone(store.host_state)

    def test_the_pure_host_answers_every_member_of_the_protocol(self):
        members = {
            name for name in vars(shot_model.ShotsHost) if not name.startswith("_")
        } | set(shot_model.ShotsHost.__annotations__)
        missing = [m for m in members if not hasattr(shot_model.PureShotsHost, m)]
        self.assertEqual(missing, [])

    def test_a_registered_host_is_resolved_on_first_ask_and_kept(self):
        host = _FakeHost()
        asked = []
        ShotStore.register_host("fake", lambda: asked.append(1) or host)
        self.assertIs(ShotStore().host, host)
        self.assertIs(ShotStore.running_host(), host)
        self.assertEqual(asked, [1], "resolved once, then kept")

    def test_a_host_not_running_declines_and_the_pure_one_answers(self):
        ShotStore.register_host("absent", lambda: None)
        self.assertIsInstance(ShotStore.running_host(), shot_model.PureShotsHost)
        late = _FakeHost()
        ShotStore.register_host("late", lambda: late)
        self.assertIs(ShotStore.running_host(), late, "the pure answer is not kept")

    def test_an_injected_host_wins_and_a_store_can_take_its_own(self):
        injected, own = _FakeHost(), _FakeHost()
        ShotStore.register_host("fake", lambda: _FakeHost())
        ShotStore.set_host(injected)
        self.assertIs(ShotStore().host, injected)
        self.assertIs(ShotStore(host=own).host, own)

    def test_a_reregistered_host_drops_its_old_adapter_and_the_store_on_it(self):
        """A library re-imported (a reload, a test harness's purge) replaces
        its adapter, and the active store bound to the old one goes, as on a
        scene change -- the next ``active()`` loads through the new one."""
        old, new = _FakeHost(), _FakeHost()
        ShotStore.register_host("fake", lambda: old)
        ShotStore.set_active(ShotStore())
        heard = []
        ShotStore.add_invalidation_listener(heard.append)
        ShotStore.register_host("fake", lambda: new)
        self.assertIsNone(ShotStore._active)
        self.assertEqual(len(heard), 1)
        self.assertIn(("remove", ShotStore._on_native_step), old.synced)
        self.assertIs(ShotStore.active().host, new)

    def test_a_reregistered_host_drops_the_old_librarys_backend(self):
        """With no store active, the backend the old adapter installed goes
        too (a scene change left it, ``invalidate``): the next ``active()``
        installs the new library's."""

        class Backend:
            removed = 0

            def load(self):
                return None

            def save(self, data):
                pass

            def remove_callbacks(self):
                Backend.removed += 1

        old, new = _FakeHost(), _FakeHost()
        old.backend, new.backend = Backend(), Backend()
        ShotStore.register_host("fake", lambda: old)
        ShotStore.active()
        ShotStore.invalidate()
        ShotStore.register_host("fake", lambda: new)
        self.assertIsNone(ShotStore._persistence)
        self.assertEqual(Backend.removed, 1)
        ShotStore.active()
        self.assertIs(ShotStore._persistence, new.backend)

    def test_a_reregistration_flushes_what_the_dropped_store_held(self):
        class Backend:
            data = None

            def load(self):
                return None

            def save(self, data):
                self.data = data

        class Deferred(_FakeHost):
            def schedule_flush(self, store):
                """Writes on idle: the edit below is still pending."""

        old = Deferred()
        old.backend = Backend()
        ShotStore.register_host("fake", lambda: old)
        ShotStore.active().define_shot("Pending", 0, 10)
        self.assertIsNone(old.backend.data)
        ShotStore.register_host("fake", lambda: _FakeHost())
        self.assertEqual([s["name"] for s in old.backend.data["shots"]], ["Pending"])

    def test_a_reregistration_unarms_the_old_adapter_on_both_branches(self):
        """A store on another host stays, but the replaced adapter's undo
        sync goes and the new one subscribes: left armed, every native undo
        was followed twice."""
        old, new = _FakeHost(), _FakeHost()
        ShotStore.register_host("fake", lambda: old)
        ShotStore.running_host()
        ShotStore.set_active(ShotStore(host=_FakeHost()))  # arms ``old``
        ShotStore.register_host("fake", lambda: new)
        self.assertIn(("remove", ShotStore._on_native_step), old.synced)
        self.assertIn(("install", ShotStore._on_native_step), new.synced)

    def test_a_store_made_before_any_host_is_rehomed_when_one_registers(self):
        """A store activated on the pure default -- the host library not yet
        imported -- moves onto the host and into the scene, when the scene
        holds no shot record of its own."""

        class Backend:
            data = None

            def load(self):
                return self.data

            def save(self, data):
                self.data = data

        store = ShotStore.active()
        with store.scene_edit("Define"):
            store.define_shot("Early", 0, 10)
        self.assertTrue(store.has_boundary_snapshot(), "an untagged pure point")
        host = _FakeHost()
        host.backend = Backend()
        ShotStore.register_host("fake", lambda: host)
        self.assertIs(ShotStore._active, store)
        self.assertIs(store.host, host)
        self.assertIs(ShotStore._persistence, host.backend)
        self.assertEqual([s["name"] for s in host.backend.data["shots"]], ["Early"])
        self.assertIn(("install", ShotStore._on_native_step), host.synced)
        # The pure host's points never paired with a native step: kept, the
        # next unrelated native undo read the untagged one as crossed and
        # reverted the shots -- and saved the revert.
        self.assertFalse(store.has_boundary_snapshot(redo=False))
        self.assertFalse(store.has_boundary_snapshot(redo=True))
        ShotStore._on_native_step(redo=False)
        self.assertEqual([s.name for s in store.shots], ["Early"])
        self.assertEqual([s["name"] for s in host.backend.data["shots"]], ["Early"])

    def test_a_rehomed_store_takes_its_hosts_clock_without_moving_its_shots(self):
        """The pure store's frames were typed against the scene's clock: the
        host's rate is recorded as it is, never rescaled to -- recording the
        pure 24 fps made a 30 fps scene's next load stretch every shot."""

        class Backend:
            data = None

            def load(self):
                return self.data

            def save(self, data):
                self.data = data

        store = ShotStore.active()
        store.define_shot("Early", 0, 30)
        self.assertEqual(store.scene_fps, 24.0)
        host = _FakeHost(keys_keep_time=True)  # scene_fps() 30
        host.backend = Backend()
        ShotStore.register_host("fake", lambda: host)
        self.assertIs(store.host, host)
        self.assertEqual(store.scene_fps, 30.0)
        self.assertEqual(host.backend.data["scene_fps"], 30.0)
        self.assertEqual([(s.start, s.end) for s in store.shots], [(0, 30)])
        ShotStore.invalidate()
        again = ShotStore.active()
        self.assertIsNot(again, store)
        self.assertEqual(
            [(s.name, s.start, s.end) for s in again.shots], [("Early", 0, 30)]
        )

    def test_a_scenes_own_record_wins_over_a_store_made_before_its_host(self):
        class Backend:
            def __init__(self, data):
                self.data = data

            def load(self):
                return self.data

            def save(self, data):
                self.data = data

        ShotStore.active().define_shot("Early", 0, 10)
        host = _FakeHost()
        saved = {"shots": [{"shot_id": 0, "name": "Saved", "start": 0, "end": 5}]}
        host.backend = Backend(saved)
        ShotStore.register_host("fake", lambda: host)
        self.assertIsNone(ShotStore._active, "dropped, as a scene open drops one")
        self.assertEqual([s.name for s in ShotStore.active().shots], ["Saved"])

    def test_an_injected_registered_host_is_still_dropped_on_reregistration(self):
        """An entry point injects the adapter its library registered
        (``set_host(MayaShotsHost.resolve())``): a re-import of that library
        must still replace it, as when the resolver found it."""
        old, new = _FakeHost(), _FakeHost()
        ShotStore.register_host("fake", lambda: old)
        ShotStore.set_host(old)
        store = ShotStore.active()
        self.assertIs(store.host, old)
        ShotStore.register_host("fake", lambda: new)
        self.assertIs(ShotStore.running_host(), new)
        self.assertIsNot(ShotStore._active, store)
        self.assertIn(("remove", ShotStore._on_native_step), old.synced)
        self.assertIs(ShotStore.active().host, new)
        self.assertIn(("install", ShotStore._on_native_step), new.synced)

    def test_an_injected_unregistered_host_survives_a_reregistration(self):
        injected = _FakeHost()
        ShotStore.register_host("fake", lambda: _FakeHost())
        ShotStore.set_host(injected)
        ShotStore.register_host("fake", lambda: _FakeHost())
        self.assertIs(ShotStore.running_host(), injected)

    def test_an_injected_pure_host_is_never_rehomed(self):
        ShotStore.set_host(shot_model.PureShotsHost())
        store = ShotStore.active()
        store.define_shot("Mine", 0, 10)
        ShotStore.register_host("fake", lambda: _FakeHost())
        self.assertIs(ShotStore._active, store)
        self.assertIsInstance(store.host, shot_model.PureShotsHost)

    def test_a_store_on_another_host_survives_a_reregistration(self):
        ShotStore.register_host("fake", lambda: _FakeHost())
        ShotStore.running_host()
        kept = ShotStore(host=_FakeHost())
        ShotStore.set_active(kept)
        ShotStore.register_host("fake", lambda: _FakeHost())
        self.assertIs(ShotStore._active, kept)

    def test_class_level_calls_ask_the_running_host(self):
        host = _FakeHost()
        ShotStore.set_host(host)
        ShotStore.set_active(ShotStore())
        self.assertIn(("install", ShotStore._on_native_step), host.synced)
        ShotStore.enable_auto_export()
        self.assertEqual(host.producer, [True])
        ShotStore.disable_auto_export()
        self.assertEqual(host.producer, [True, False])

    def test_has_animation_asks_the_running_host(self):
        class Animated(_FakeHost):
            def has_animation(self):
                return True

        ShotStore.set_host(Animated())
        self.assertTrue(ShotStore.has_animation())


class TestTheSharedBodiesOverAHost(_HostTest):
    """What both hosts did alike, written once on the store, over a fake."""

    def test_active_installs_the_hosts_persistence_once(self):
        class Backend:
            def __init__(self):
                self.data = None

            def load(self):
                return self.data

            def save(self, data):
                self.data = data

        host = _FakeHost()
        host.backend = Backend()
        ShotStore.set_host(host)
        store = ShotStore.active()
        self.assertIs(ShotStore._persistence, host.backend)
        self.assertIs(ShotStore.active(), store)
        self.assertEqual(host.asked.count("persistence"), 1)

    def test_detect_regions_dispatches_on_the_detection_mode(self):
        host = _FakeHost()
        store = ShotStore(host=host)
        store.detection_threshold = 7.0
        self.assertEqual([c["name"] for c in store.detect_regions()], ["A"])
        store.detection_mode = "skip_zero"
        self.assertEqual(store.detect_regions(), [])
        self.assertEqual(
            [a for a in host.asked if isinstance(a, tuple)],
            [("auto", 7.0), ("keys", 7.0, "skip_zero")],
        )

    def test_publish_export_view_commits_the_shot_record_or_its_clear(self):
        host = _FakeHost()
        store = ShotStore(host=host)
        store.define_shot("Intro", 1, 50)
        self.assertEqual(store.publish_export_view(), "data_export")
        record = host.published[-1][SceneRecords.SHOTS]
        self.assertEqual(record.payload["shots"][0]["clip"], "Intro")
        store.remove_shot(store.shots[0].shot_id)
        store.publish_export_view()
        self.assertEqual(host.published[-1], {SceneRecords.SHOTS: None})

    def test_publish_export_view_outside_a_host_writes_nothing(self):
        host = _FakeHost(available=False)
        store = ShotStore(host=host)
        store.define_shot("Intro", 1, 50)
        self.assertIsNone(store.publish_export_view())
        self.assertEqual(host.published, [])

    def test_scene_edit_settles_its_point_by_what_the_hosts_step_recorded(self):
        """The restore point's books are the store's, once for every host:
        tagged with the step's marker; dropped when nothing reached the queue
        and the records held still, or when the body canceled."""
        host = _FakeHost()
        store = ShotStore(host=host)
        store.define_shot("A", 0, 10)
        heard = []
        store.add_listener(heard.append)
        with store.scene_edit("Grow"):
            store.update_shot(0, end=20)
        with store.scene_edit("Nothing"):
            pass
        with store.scene_edit("Cancelled") as edit:
            edit.cancel()
        with store.scene_edit("Bare", snapshot=False):
            store.update_shot(0, end=25)
        self.assertEqual(
            [a for a in host.asked if a[0] == "undo_step"],
            [
                ("undo_step", "Grow", True),
                ("undo_step", "Nothing", True),
                ("undo_step", "Cancelled", True),
                ("undo_step", "Bare", False),
            ],
        )
        self.assertEqual(len(store._boundary_undo), 1, "only Grow kept a point")
        self.assertEqual(store.peek_boundary_tag(), (True, "Grow"))
        self.assertEqual(
            [e.label for e in heard if isinstance(e, shot_model.ShotsEdited)],
            ["Grow"],
        )
        self.assertIn("follow_renames", host.asked, "renames followed first")

    def test_an_unpaired_step_that_changed_the_records_keeps_its_point(self):
        """Nothing reached the queue, but the store's records moved: the
        point stays, so an undo of the edit can still put them back."""

        class Unpaired(_FakeHost):
            @contextmanager
            def undo_step(self, store, label, snapshot):
                edit = store.EditHandle()
                yield edit
                edit.tag = (False, "before")

        store = ShotStore(host=Unpaired())
        store.define_shot("A", 0, 10)
        with store.scene_edit("Grow"):
            store.update_shot(0, end=20)
        self.assertEqual(store.peek_boundary_tag(), (False, "before"))

    def test_a_native_step_is_crossed_by_the_marker_its_point_carries(self):
        host = _FakeHost()
        store = ShotStore(host=host)
        store.define_shot("A", 0, 10)
        with store.scene_edit("Grow"):
            store.update_shot(0, end=20)
        host.undone = "Grow"
        self.assertTrue(store._native_step_crossed())
        host.undone = "Other"
        self.assertFalse(store._native_step_crossed())
        store.push_boundary_snapshot(tag=(False, "Other"))
        self.assertFalse(store._native_step_crossed(), "an unpaired point never is")
        store.push_boundary_snapshot()  # untagged: a legacy push
        self.assertTrue(store._native_step_crossed(first=True))
        self.assertFalse(store._native_step_crossed(first=False))
        self.assertFalse(ShotStore()._native_step_crossed(), "no native queue")

    def test_a_raising_body_says_nothing(self):
        host = _FakeHost()
        store = ShotStore(host=host)
        heard = []
        store.add_listener(heard.append)
        with self.assertRaises(RuntimeError):
            with store.scene_edit("Boom"):
                raise RuntimeError("refused")
        self.assertFalse([e for e in heard if isinstance(e, shot_model.ShotsEdited)])

    def test_the_pure_step_keeps_the_pure_rules(self):
        store = ShotStore()
        store.define_shot("A", 0, 10)
        with store.scene_edit("Grow"):
            store.update_shot(0, end=20)
        self.assertTrue(store.has_boundary_snapshot())
        with store.scene_edit("Nothing") as edit:
            edit.cancel()
        store.restore_boundary_snapshot()
        self.assertEqual(store.shot_by_id(0).end, 10.0, "the cancel left one point")

    def test_audio_windows_overlap_the_hosts_clip_spans(self):
        store = ShotStore(host=_FakeHost())
        self.assertEqual(
            store._audio_windows([(0, 4), (6, 7), (50, 60)]), [False, True, True]
        )

    def test_rescale_follows_the_hosts_clock_rule(self):
        for keep_time, expected in ((True, (2.0, 20.0)), (False, (1.0, 10.0))):
            store = ShotStore(host=_FakeHost(keys_keep_time=keep_time))
            store.scene_fps = 24.0
            store.define_shot("A", 1, 10)
            heard = []
            store.add_listener(heard.append)
            store.rescale_to_fps(48.0)
            shot = store.shots[0]
            self.assertEqual((shot.start, shot.end), expected)
            self.assertEqual(store.scene_fps, 48.0)
            self.assertEqual(
                any(isinstance(e, shot_model.BatchComplete) for e in heard), keep_time
            )

    def test_a_hosts_legacy_prefs_are_read_once_while_the_file_is_absent(self):
        """They are taken as the file's are -- an unreadable value keeps the
        store's own -- and written through, so the file answers next time."""

        class Legacy(_FakeHost):
            def legacy_prefs(self):
                self.asked.append("legacy")
                return {"detection_mode": "all", "fit_mode": "bogus", "gap": 3}

        host = Legacy()
        store = ShotStore(host=host)
        store._restore_user_prefs()
        self.assertEqual((store.detection_mode, store.fit_mode), ("all", "extend_only"))
        self.assertTrue(ShotStore._prefs_path().exists(), "written through")
        again = ShotStore(host=host)
        again._restore_user_prefs()
        self.assertEqual(again.detection_mode, "all")
        self.assertEqual(host.asked.count("legacy"), 1)

    def test_an_older_ledger_is_handed_to_the_host_on_load(self):
        class Migrating(_FakeHost):
            def migrate_ledger(self, store):
                self.asked.append(("migrate", store.edit_ledger.source_version))

        host = Migrating()
        ShotStore.set_host(host)
        store = ShotStore()
        store.edit_ledger.record_key("crv", 1.0)
        data = store.to_dict()
        ShotStore.from_dict(data)  # the current format: nothing to migrate
        data["edit_ledger"] = {"version": 1, "steps": {}, "keys": {}}
        ShotStore.from_dict(data)
        self.assertEqual([a for a in host.asked if a[0] == "migrate"], [("migrate", 1)])


class TestTheHandOffOverAHost(_HostTest):
    """``export_transfer`` / ``apply_transfer`` and the record crossings: the
    codec's half written once, the host only naming curves and finding keys."""

    def _source(self):
        host = _FakeHost()
        ShotStore.set_host(host)
        store = ShotStore()
        ShotStore.set_active(store)
        store.define_shot("Intro", 1, 20, objects=["hero", "prop"])
        store.edit_ledger.record_key("translateX", 10.0, owner=0, edge="start")
        return host, store

    def test_export_transfer_is_the_codec_over_the_hosts_naming(self):
        from pythontk.core_utils.engines.shots.shot_transfer import ShotTransfer

        host, store = self._source()
        section = ShotStore.export_transfer(objects=["hero"])
        hooks = host.transfer()
        expected = ShotTransfer.encode(
            store.to_dict(),
            spell=hooks.spell,
            curve_ref=hooks.curve_refs(),
            objects=["hero"],
            channels=None,
            audio=[],
        )
        self.assertEqual(section, expected)
        self.assertEqual(section["store"]["shots"][0]["objects"], ["HERO"])
        self.assertIn("follow_renames", host.asked, "renames followed first")
        self.assertIn(("channels", ["hero"]), host.asked)

    def test_export_transfer_outside_a_host_is_none(self):
        ShotStore.set_host(_FakeHost(available=False))
        ShotStore.active().define_shot("Intro", 1, 20)
        self.assertIsNone(ShotStore.export_transfer())

    def test_apply_transfer_lands_the_section_in_the_active_store(self):
        _host, _store = self._source()
        section = ShotStore.export_transfer()
        ShotStore.clear_active()
        landed = ShotStore.apply_transfer(section)
        self.assertIs(landed, ShotStore._active)
        self.assertEqual([s.name for s in landed.shots], ["Intro"])
        self.assertEqual(landed.shots[0].objects, ["hero", "prop"])
        self.assertTrue(landed.edit_ledger.owns_key("translateX", 10.0))
        self.assertEqual(landed.scene_fps, 30.0, "onto this scene's clock")

    def test_a_section_without_shots_writes_no_store_where_there_was_none(self):
        # A render effect's keys cross in the section (its channels) with no
        # shot beside them: a scene with no shots gains no empty record.
        saved = []

        class Backend:
            def load(self):
                return None

            def save(self, data):
                saved.append(data)

            def remove_callbacks(self):
                pass

        ShotStore.set_host(_FakeHost())
        ShotStore._persistence = Backend()
        ShotStore.apply_transfer({"store": {"shots": [], "markers": [], "gap": 10.0}})
        self.assertEqual(saved, [])

    def test_apply_transfer_needs_a_section_and_a_host(self):
        ShotStore.set_host(_FakeHost())
        self.assertIsNone(ShotStore.apply_transfer({}))
        ShotStore.set_host(_FakeHost(available=False))
        self.assertIsNone(ShotStore.apply_transfer({"store": {"shots": []}}))

    def test_the_crossing_hooks_read_the_context(self):
        from pythontk.core_utils.engines.scene_export.record_transfer import (
            TransferContext,
        )

        _host, _store = self._source()
        out = ShotStore.transfer_out(
            TransferContext(rename=lambda n: f"ns:{n}", objects=["hero"])
        )
        self.assertEqual(out["store"]["shots"][0]["objects"], ["ns:hero"])
        ShotStore.clear_active()
        ctx = TransferContext(rename=lambda n: n.split(":")[-1])
        ShotStore.transfer_in(out, ctx)
        self.assertEqual(ShotStore._active.shots[0].objects, ["hero"])

    def test_the_crossing_leaves_an_attributes_keys_to_its_node(self):
        """The file states them as the node's own curves, which land with it."""
        from pythontk.core_utils.engines.scene_export.record_transfer import (
            TransferContext,
        )
        from pythontk.core_utils.engines.shots.shot_transfer import ShotTransfer

        host, _store = self._source()
        section = ShotStore.export_transfer()
        spin = {"value": 0.0, "keys": [[1.0, 0.0, "linear"], [11.0, 90.0, "linear"]]}
        section[ShotTransfer.CHANNELS_KEY] = {"HERO": {"spin": spin}}
        ShotStore.clear_active()
        ShotStore.transfer_in(section, TransferContext(rename=str.lower))
        self.assertEqual([asked for asked in host.asked if asked[0] == "write_channels"], [])
        self.assertEqual([s.name for s in ShotStore.active().shots], ["Intro"])

    def test_a_carrier_merge_or_discard_reloads_the_store(self):
        _host, store = self._source()
        ShotStore.merge_carrier({}, {}, None)
        self.assertIs(ShotStore._active, store, "nothing of the store's merged")
        ShotStore.discard_carrier({}, {SceneRecords.SHOT_STORE: {}}, None)
        self.assertIsNone(ShotStore._active)


class TestShotNames(_ShotTest):
    """A shot's name is its clip name on every carrier, so the store refuses a
    name the export would have to respell -- instead of respelling it silently
    on the way out (2026-09-18: names typed as "Step 9.1" shipped as
    "Step_9_1", and a second "Shot 1" as "Shot_1_1")."""

    #: Each would reach the FBX take / engine clip / join key as something else.
    ILLEGAL = ("Shot 1", "Step 9.1", "Fade-In!", "café", "a/b", "")

    def _clips(self, store):
        view = store.to_export_view()
        return [r["clip"] for r in view[SceneRecords.SHOTS.key]["shots"]]

    def test_define_refuses_a_name_the_carrier_would_respell(self):
        s = _store([])
        for name in self.ILLEGAL:
            with self.subTest(name=name):
                self.assertIsNotNone(s.name_error(name))
                with self.assertRaises(ValueError):
                    s.define_shot(name, 0, 10)
        self.assertEqual(s.shots, [])

    def test_a_refused_rename_edits_nothing(self):
        s = _store([])
        shot = s.define_shot("Intro", 0, 10, description="d")
        with self.assertRaises(ValueError):
            s.update_shot(shot.shot_id, start=5, name="Intro 2", description="x")
        self.assertEqual((shot.name, shot.start, shot.description), ("Intro", 0, "d"))

    def test_names_must_differ_by_more_than_case(self):
        """An engine joins clip names ignoring case: Intro and intro are one clip."""
        s = _store([])
        intro = s.define_shot("Intro", 0, 10)
        with self.assertRaises(ValueError):
            s.define_shot("intro", 20, 30)
        # A shot's own name is no collision: re-casing it is a rename.
        s.update_shot(intro.shot_id, name="INTRO")
        self.assertEqual(intro.name, "INTRO")

    def test_every_accepted_name_reaches_the_carrier_verbatim(self):
        """Including the forms the legacy respelling collapsed or stripped."""
        names = ["Intro", "A__B", "Shot_", "_lead", "01_x", "b"]
        s = _store([])
        for i, name in enumerate(names):
            s.define_shot(name, i * 10, i * 10 + 5)
        self.assertEqual(self._clips(s), names)
        # ... and through the stored JSON record the deliverable carries, and
        # the take list the export splits.
        (shots_rec,) = s.export_records()
        decoded = shots_rec.spec.decode(shots_rec.text)
        self.assertEqual([r["clip"] for r in decoded["shots"]], names)
        ShotStore.set_active(s)
        self.addCleanup(ShotStore.clear_active)
        self.assertEqual([t["name"] for t in ShotStore.declared_takes()], names)

    def test_descriptions_travel_verbatim(self):
        """JSON holds any text, so a description is never refused or respelled."""
        text = 'café — "quoted" \\ back\nslash\ttab ✓'
        s = _store([])
        s.define_shot("A", 0, 10, description=text)
        (shots_rec,) = s.export_records()
        decoded = shots_rec.spec.decode(shots_rec.text)
        self.assertEqual(decoded["shots"][0]["description"], text)

    def test_a_legacy_name_still_exports_and_says_so(self):
        """A store loaded from before the rule: respelled as before, but said."""
        s = _store(
            [
                ShotBlock(0, "Shot 1", 0, 10),
                ShotBlock(1, "Intro", 20, 30),
                ShotBlock(2, "intro", 40, 50),
            ]
        )
        with self.assertLogs(shot_model._log, "WARNING") as logs:
            clips = self._clips(s)
        self.assertEqual(clips, ["Shot_1", "Intro", "intro_1"])
        self.assertIn("'Shot 1' -> 'Shot_1'", logs.output[0])
        self.assertIn("'intro' -> 'intro_1'", logs.output[0])

    def test_legal_names_export_without_a_warning(self):
        s = _store([])
        s.define_shot("Intro", 0, 10)
        with self.assertLogs(shot_model._log, "WARNING") as logs:
            shot_model._log.warning("sentinel")  # assertLogs needs one record
            self._clips(s)
        self.assertEqual(len(logs.output), 1, logs.output)

    def test_unique_name_derives_a_legal_unused_name(self):
        s = _store([])
        self.assertEqual(s.unique_name("Shot", first=1), "Shot_1")
        s.define_shot("Shot_1", 0, 10)
        self.assertEqual(s.unique_name("Shot", first=1), "Shot_2")
        self.assertEqual(s.unique_name("shot_1"), "shot_1_2")
        # Derived from a legacy name: legal all the same.
        self.assertEqual(s.unique_name("Step 9.1_2"), "Step_9_1_2")
        self.assertIsNone(s.name_error(s.unique_name("Step 9.1_2")))

    def test_a_name_cannot_take_what_a_legacy_name_exports_as(self):
        """Accepted beside a legacy "Shot 1", ``Shot_1`` would ship as
        ``Shot_1_1``: the legal name respelled, the very thing refused."""
        s = _store([ShotBlock(0, "Shot 1", 0, 10)])
        error = s.name_error("Shot_1")
        self.assertIsNotNone(error)
        self.assertIn("exported as 'Shot_1'", error)
        with self.assertRaises(ValueError):
            s.define_shot("shot_1", 20, 30)
        self.assertEqual(s.unique_name("Shot", first=1), "Shot_2")

    def test_a_name_cannot_take_a_legacy_twins_suffixed_clip(self):
        """Legacy case twins export de-duplicated (``Intro`` / ``intro_1``);
        a new ``Intro_1`` would ship as ``Intro_1_1`` -- respelled, the very
        thing name validation exists to prevent."""
        s = _store([ShotBlock(0, "Intro", 0, 10), ShotBlock(1, "intro", 20, 30)])
        clips = [c for c, _s, _e in s.resolve_clip_specs(s.sorted_shots())]
        self.assertEqual(clips, ["Intro", "intro_1"])
        self.assertIn("exports as 'intro_1'", s.name_error("Intro_1"))
        self.assertIsNone(s.name_error("Intro_2"))
        # Renaming the twin itself is not a collision with its own clip.
        self.assertIsNone(s.name_error("intro_9", shot_id=1))

    def test_detected_candidates_take_the_next_free_default_name(self):
        """Detection numbers its candidates from 1; beside ``Shot_1`` /
        ``Shot_2`` the new shots are ``Shot_3`` / ``Shot_4``, not
        ``Shot_1_2`` / ``Shot_2_2``."""

        class Detection:
            @staticmethod
            def detect_shot_regions(gap_threshold):
                return [
                    {"name": "Shot_1", "start": 100, "end": 110},
                    {"name": "Shot_2", "start": 120, "end": 130},
                ]

        class Detecting(shot_model.PureShotsHost):
            def detection(self):
                return Detection

        s = ShotStore([], host=Detecting())
        s.define_shot("Shot_1", 0, 10)
        s.define_shot("Shot_2", 20, 30)
        # As the Shot Sequencer's Detect names a found cluster.
        created = [
            s.define_shot(s.default_name(c["name"]), c["start"], c["end"])
            for c in s.detect_regions()
        ]
        self.assertEqual([c.name for c in created], ["Shot_3", "Shot_4"])
        self.assertEqual(s.default_name("Walk"), "Walk")
        self.assertEqual(s.default_name("Walk Cycle"), "Shot_5")
        self.assertEqual(s.default_name(None), "Shot_5")

    def test_a_restore_puts_names_back_without_revalidating(self):
        """Undoing a swap passes through a moment where two shots share a name."""
        s = _store([])
        a = s.define_shot("P", 0, 10)
        b = s.define_shot("Q", 20, 30)
        s.push_boundary_snapshot()
        s.update_shot(a.shot_id, name="R")
        s.update_shot(b.shot_id, name="P")
        s.update_shot(a.shot_id, name="Q")
        self.assertTrue(s.restore_boundary_snapshot())
        self.assertEqual((a.name, b.name), ("P", "Q"))


class TestUserPrefs(_ShotTest):
    """Cross-scene prefs persist to the zero-dep JSON file (no Qt) and restore."""

    def test_save_restore_round_trip(self):
        s1 = ShotStore([])
        s1.detection_mode = "skip_zero"
        s1.detection_threshold = 12.0
        s1.fit_mode = "fit_contents"
        s1.initial_shot_length = 150.0
        s1.snap_whole_frames = False
        s1.select_on_load = True
        s1.save_user_prefs()

        # A fresh store starts at defaults (ShotStore() does NOT auto-restore —
        # only ShotStore.active() does), then restores the saved values from disk.
        s2 = ShotStore([])
        s2.detection_mode = "auto"  # differs from the saved value
        s2._restore_user_prefs()
        self.assertEqual(s2.detection_mode, "skip_zero")
        self.assertEqual(s2.detection_threshold, 12.0)
        self.assertEqual(s2.fit_mode, "fit_contents")
        self.assertEqual(s2.initial_shot_length, 150.0)
        self.assertFalse(s2.snap_whole_frames)
        self.assertTrue(s2.select_on_load)

    def test_restore_missing_file_is_noop(self):
        # No file written yet -> restore leaves the store's values untouched.
        s = ShotStore([])
        s.detection_mode = "all"
        s.detection_threshold = 7.0
        s._restore_user_prefs()
        self.assertEqual(s.detection_mode, "all")
        self.assertEqual(s.detection_threshold, 7.0)

    def test_a_save_never_writes_the_users_prefs(self):
        """Bug: every store save -- a build, a sequencer drag, a test --
        rewrote the cross-scene prefs with whatever store saved last, so each
        test run reset the user's Shots preferences to the defaults.
        Fixed: 2026-10-03
        """
        s = ShotStore([])
        s.fit_mode = "fit_contents"
        s.define_shot("A", 0, 10)  # mark_dirty -> save
        self.assertFalse(ShotStore._prefs_path().exists())
        s.save_user_prefs()  # the panel's explicit save still writes
        self.assertTrue(ShotStore._prefs_path().exists())

    def test_prefs_path_uses_override_dir(self):
        # The temp override (set in setUp) keeps prefs out of the real config root.
        path = ShotStore._prefs_path()
        self.assertEqual(str(path.parent), self._prefs_tmp)

    def test_an_unreadable_prefs_file_is_said_and_changes_nothing(self):
        """Bug: an unreadable prefs file was dropped without a word, by a read
        restated beside ``UserConfig.load_file``, which says so.
        Fixed: 2026-12-03"""
        from pythontk.core_utils import user_config

        ShotStore._prefs_path().write_text("{not json", encoding="utf-8")
        s = ShotStore([])
        s.detection_mode = "all"
        with self.assertLogs(user_config.logger, level="WARNING") as caught:
            s._restore_user_prefs()
        self.assertEqual(s.detection_mode, "all")
        self.assertTrue(any("could not read" in m for m in caught.output), caught.output)

    def test_a_prefs_save_that_fails_is_said(self):
        """Bug: a failed write left the preferences unsaved without a word.
        Fixed: 2026-12-03"""
        from unittest import mock

        from pythontk.core_utils.user_config import UserConfig

        s = ShotStore([])
        with mock.patch.object(UserConfig, "save_file", side_effect=OSError("disk full")):
            with self.assertLogs(shot_model._log, level="WARNING") as caught:
                s.save_user_prefs()
        self.assertTrue(any("preferences" in m for m in caught.output), caught.output)


class TestAFailureAStoreOutlivesIsSaid(_ShotTest):
    """A failure the store goes on past -- a backend's callbacks not removed,
    the export view not published -- is logged, never raised. Bug: each was
    passed over in silence, and a callback left behind can write the old
    store's data into a new scene. Fixed: 2026-12-03"""

    class _Backend:
        def load(self):
            return None

        def save(self, data):
            pass

        def remove_callbacks(self):
            raise RuntimeError("the scene callback is gone")

    def test_a_backend_whose_callbacks_stay_is_said_on_clear(self):
        ShotStore._persistence = self._Backend()
        with self.assertLogs(shot_model._log, level="WARNING") as caught:
            ShotStore.clear_active()
        self.assertIsNone(ShotStore._persistence)
        self.assertTrue(any("callbacks" in m for m in caught.output), caught.output)

    def test_an_export_view_that_fails_is_said_and_the_save_stands(self):
        from unittest import mock

        backend = self._Backend()
        backend.save = mock.Mock()
        s = ShotStore([])
        s._persistence = backend
        s.auto_publish_export = True
        with mock.patch.object(ShotStore, "publish_export_view", side_effect=RuntimeError("no carrier")):
            with self.assertLogs(shot_model._log, level="WARNING") as caught:
                s.save()
        backend.save.assert_called_once()
        self.assertTrue(any("export view" in m for m in caught.output), caught.output)


class TestStoreHooks(_ShotTest):
    """The overridable DCC hooks resolve with pure defaults on BOTH the class
    and an instance."""

    def test_has_animation_callable_on_class(self):
        # Regression: has_animation is a @staticmethod (mirroring Maya), so a
        # controller's class-level ``ShotStore.has_animation()`` call resolves.
        # An instance-method port would raise TypeError: missing 'self'.
        self.assertFalse(ShotStore.has_animation())
        self.assertFalse(ShotStore([]).has_animation())

    def test_pure_hook_defaults(self):
        s = ShotStore([ShotBlock(1, "A", 0, 10, ["x"])])
        self.assertEqual(s.detect_regions(), [])
        self.assertEqual(s.assess(), {1: "valid"})
        self.assertEqual(s._scene_fps(), s.scene_fps)
        # No scene to lose anything from: every member held, every window
        # keyed, so the pure store never calls a shot stale.
        self.assertEqual(s._existing_objects(["a", "b"]), {"a", "b"})
        self.assertEqual(s._keyed_windows([(0, 10), (20, 30)]), [True, True])
        self.assertEqual(s.stale_shots(), [])

    def test_flush_pending_stores_what_the_active_store_holds_unwritten(self):
        """A DCC store writes on idle (Maya coalesces a mutation into one
        deferred write), so its record can be an edit behind; a crossing
        reads the record, and asks for what the live store holds first."""

        class Backend:
            data, saves = None, 0

            def load(self):
                return self.data

            def save(self, data):
                self.data, self.saves = data, self.saves + 1

        class Deferred(shot_model.PureShotsHost):
            def schedule_flush(self, store):
                """Writes on idle, as a DCC host does."""

        backend = Backend()
        ShotStore._persistence = backend
        saved_host = ShotStore._host, ShotStore._host_source
        ShotStore.set_host(Deferred())
        try:
            ShotStore.active().define_shot("A", 0.0, 10.0)
            self.assertEqual(backend.saves, 0)
            ShotStore.flush_pending()
            self.assertEqual([s["name"] for s in backend.data["shots"]], ["A"])
            ShotStore.flush_pending()
            self.assertEqual(backend.saves, 1)  # nothing pending: nothing written
        finally:
            ShotStore._host, ShotStore._host_source = saved_host


class TestReleaseReplaced(_ShotTest):
    """``ShotStore.release_replaced`` -- the claims of a key a DCC key edit
    (Align / Invert Keys) REPLACED go with it.

    Left on the frame, every claim passed to the key that landed there: a
    behavior's authored claim made the next Build delete that animator key as
    a dropped behavior (BACKLOG 2026-10-04, Align / Invert Keys).
    """

    class _Backend:
        saves = 0

        def load(self):
            return None

        def save(self, data):
            self.saves += 1

    def test_a_replaced_key_takes_every_claim_on_its_frame_and_only_there(self):
        store = ShotStore()
        led = store.edit_ledger
        led.record_step("crv", 20.0, "auto", "auto")
        led.record_key("crv", 20.0, 0, "end")
        led.record_authored("crv", 20.0, 0, "show", "door")
        led.record_authored("crv", 30.0, 0, "show", "door")
        led.record_authored("other", 20.0, 0, "show", "lamp")

        released = store.release_replaced()("crv", [20.0])

        self.assertEqual(released, 3)
        self.assertFalse(led.owns_any("crv", 20.0))
        self.assertFalse(led.owns_step("crv", 20.0))
        self.assertTrue(led.owns_authored("crv", 30.0))
        self.assertTrue(led.owns_authored("other", 20.0))

    def test_frames_given_as_a_generator_reach_every_owner(self):
        """A curve claimed under two keys (two owners of one shared curve):
        a generator of frames was used up by the first key, so the second
        owner's claim stayed."""

        class TwoOwners(shot_model.PureShotsHost):
            def curve_ledger_keys(self, store, objects):
                return lambda curve: [f"a|{curve}", f"b|{curve}"]

        store = ShotStore(host=TwoOwners())
        for owner in "ab":
            store.edit_ledger.record_authored(f"{owner}|x", 20.0, 0, "show", owner)

        released = store.release_replaced()("x", (t for t in [20.0]))

        self.assertEqual(released, 2)
        self.assertFalse(store.edit_ledger.authored())

    def test_a_deleted_curve_takes_every_claim_on_it(self):
        """``frames=None``: the CURVE is gone (a static curve the optimizer
        dropped, a corrupted one Repair deleted, one whose keys could not even
        be read) -- every claim on it goes, whatever its frame."""
        store = ShotStore()
        led = store.edit_ledger
        led.record_step("crv", 20.0, "auto", "auto")
        led.record_key("crv", 5.0, 0, "start")
        led.record_authored("crv", 30.0, 0, "show", "door")
        led.record_authored("other", 20.0, 0, "show", "lamp")

        released = store.release_replaced()("crv", None)

        self.assertEqual(released, 3)
        self.assertFalse(led.owns_any("crv", 5.0))
        self.assertFalse(led.owns_any("crv", 20.0))
        self.assertFalse(led.owns_any("crv", 30.0))
        self.assertTrue(led.owns_authored("other", 20.0))

    def test_a_release_is_saved_and_a_no_op_writes_nothing(self):
        backend = self._Backend()
        ShotStore.set_persistence(backend)
        store = ShotStore()
        store.edit_ledger.record_authored("crv", 20.0, 0, "show", "door")
        on_replace = store.release_replaced()

        self.assertEqual(on_replace("crv", [10.0]), 0)
        self.assertEqual(backend.saves, 0, "a frame with no claim saved the store")
        on_replace("crv", [20.0])
        self.assertEqual(backend.saves, 1, "the released claim was never saved")

    def test_a_dcc_hook_names_the_keys_a_curve_is_claimed_under(self):
        """A DCC whose curves carry no name (Blender) keys a claim by owner and
        channel; the hook maps the curve the edit hands over to those keys."""

        class OwnerKeyed(shot_model.PureShotsHost):
            def curve_ledger_keys(self, store, objects):
                return lambda curve: [f"{obj}|{curve}" for obj in objects]

        store = ShotStore(host=OwnerKeyed())
        led = store.edit_ledger
        for key in ("a|x", "b|x", "a|y"):
            led.record_authored(key, 20.0, 0, "show", key[0])

        self.assertEqual(store.release_replaced(["a", "b"])("x", [20.0]), 2)
        self.assertEqual(led.authored(), [("a|y", 20.0)])

    def test_it_releases_on_the_ledger_a_restore_put_back(self):
        """An undo restore replaces ``edit_ledger`` with a new object: a
        callback built before it must release on the store's ledger as it is
        when the edit runs, not on the one it saw when it was made."""
        store = ShotStore()
        on_replace = store.release_replaced()
        store.push_boundary_snapshot()
        store.edit_ledger.record_authored("crv", 20.0, 0, "show", "door")
        store.restore_boundary_snapshot()
        store.redo_boundary_snapshot()
        self.assertTrue(store.edit_ledger.owns_authored("crv", 20.0))

        self.assertEqual(on_replace("crv", [20.0]), 1)
        self.assertFalse(store.edit_ledger.owns_authored("crv", 20.0))


class TestRemapMoved(_ShotTest):
    """``ShotStore.remap_moved`` -- a claimed key a DCC key edit (Align /
    Invert Keys) MOVES carries its claims to its new frame, as the shot
    sequencer's own key moves do.

    Left on the old frame, a claim passed to whatever key arrived there, and
    the key that moved read as the animator's: the next Build deleted the one
    and keyed the behavior again beside the other.
    """

    class _Backend:
        saves = 0

        def load(self):
            return None

        def save(self, data):
            self.saves += 1

    def test_a_moved_key_carries_every_claim_to_its_new_frame(self):
        store = ShotStore()
        led = store.edit_ledger
        led.record_authored("crv", 15.0, 0, "show", "door")
        led.record_step("crv", 15.0, "auto", "auto")
        led.record_authored("crv", 30.0, 0, "hide", "door")

        # The in-place Invert of {10, 15, 25, 30}: 15 and 25 trade frames.
        moved = store.remap_moved()(
            "crv", [(10.0, 30.0), (15.0, 25.0), (25.0, 15.0), (30.0, 10.0)]
        )

        self.assertEqual(moved, 3)
        self.assertEqual(led.authored(), [("crv", 10.0), ("crv", 25.0)])
        self.assertEqual(led.step_times("crv"), [25.0])

    def test_two_claimed_keys_that_trade_frames_trade_claims(self):
        """Every pair is matched against the claims as they stood: applied one
        after the other, the second move took the first one's claim back."""
        store = ShotStore()
        led = store.edit_ledger
        led.record_authored("crv", 15.0, 0, "show", "door")
        led.record_authored("crv", 25.0, 1, "hide", "lamp")

        store.remap_moved()("crv", [(15.0, 25.0), (25.0, 15.0)])

        self.assertEqual(led.authored(obj="door"), [("crv", 25.0)])
        self.assertEqual(led.authored(obj="lamp"), [("crv", 15.0)])

    def test_a_move_is_saved_and_a_no_op_writes_nothing(self):
        backend = self._Backend()
        ShotStore.set_persistence(backend)
        store = ShotStore()
        store.edit_ledger.record_authored("crv", 15.0, 0, "show", "door")
        on_move = store.remap_moved()

        self.assertEqual(on_move("crv", [(40.0, 50.0)]), 0)
        self.assertEqual(backend.saves, 0, "a move of nothing claimed saved the store")
        on_move("crv", [(15.0, 25.0)])
        self.assertEqual(backend.saves, 1, "the moved claim was never saved")

    def test_a_dcc_hook_names_the_keys_a_curve_is_claimed_under(self):
        class OwnerKeyed(shot_model.PureShotsHost):
            def curve_ledger_keys(self, store, objects):
                return lambda curve: [f"{obj}|{curve}" for obj in objects]

        store = ShotStore(host=OwnerKeyed())
        store.edit_ledger.record_authored("a|x", 15.0, 0, "show", "a")
        store.edit_ledger.record_authored("b|x", 15.0, 0, "show", "b")

        self.assertEqual(store.remap_moved(["a", "b"])("x", [(15.0, 25.0)]), 2)
        self.assertEqual(store.edit_ledger.authored(), [("a|x", 25.0), ("b|x", 25.0)])


class TestKeyEdit(_ShotTest):
    """``ShotStore.key_edit`` -- what a panel runs a key edit inside: it hands
    out the edit's ``on_replace`` / ``on_move`` and makes the edit a
    ``scene_edit`` (one undo step with a restore point, so an undo puts the
    claims back with the keys) -- but only when the store claims anything, so
    a scene with no shots gets no restore point."""

    class _Recording(shot_model.PureShotsHost):
        """A host recording each undo step a scene edit ran."""

        def __init__(self):
            self.edits = []

        @contextmanager
        def undo_step(self, store, label, snapshot):
            self.edits.append(label)
            yield store.EditHandle()

    def test_a_store_with_claims_runs_the_edit_as_a_scene_edit(self):
        store = ShotStore(host=self._Recording())
        store.edit_ledger.record_authored("crv", 20.0, 0, "show", "door")

        with store.key_edit("Align Keys") as (on_replace, on_move):
            on_replace("crv", [20.0])

        self.assertEqual(store.host.edits, ["Align Keys"])
        self.assertTrue(store.has_boundary_snapshot())
        self.assertFalse(store.edit_ledger.owns_authored("crv", 20.0))

    def test_a_store_with_no_claims_pushes_no_restore_point(self):
        store = ShotStore(host=self._Recording())

        with store.key_edit("Align Keys") as (on_replace, on_move):
            self.assertEqual(on_replace("crv", [20.0]), 0)
            self.assertEqual(on_move("crv", [(10.0, 20.0)]), 0)

        self.assertEqual(
            store.host.edits, [], "a scene with no shots entered a scene edit"
        )
        self.assertFalse(store.has_boundary_snapshot())

    def test_undoing_the_edit_puts_back_the_claim_it_released(self):
        """The restore point is taken BEFORE the edit, so the restore the
        DCC's undo triggers brings the released claim back."""
        store = ShotStore()
        store.edit_ledger.record_authored("crv", 20.0, 0, "show", "door")

        with store.key_edit("Align Keys") as (on_replace, _on_move):
            on_replace("crv", [20.0])
        self.assertFalse(store.edit_ledger.owns_authored("crv", 20.0))

        self.assertTrue(store.restore_boundary_snapshot())
        self.assertTrue(store.edit_ledger.owns_authored("crv", 20.0))

    def test_both_hooks_share_one_key_resolution(self):
        """``claim_hooks`` / ``key_edit`` resolve a curve's ledger keys ONCE for
        both hooks: a DCC that resolves owners by scanning the scene
        (blendertk) paid that scan once per hook, per edit."""

        class Counting(shot_model.PureShotsHost):
            resolutions = 0

            def curve_ledger_keys(self, store, objects):
                Counting.resolutions += 1
                return super().curve_ledger_keys(store, objects)

        store = ShotStore(host=Counting())
        store.edit_ledger.record_authored("crv", 20.0, 0, "show", "door")

        on_replace, on_move = store.claim_hooks(["door"])
        self.assertEqual(Counting.resolutions, 1)
        self.assertEqual(on_move("crv", [(20.0, 30.0)]), 1)
        self.assertEqual(on_replace("crv", [30.0]), 1)

        with store.key_edit("Align Keys", ["door"]):
            pass
        self.assertEqual(Counting.resolutions, 2, "key_edit resolved per hook")

    def test_the_pure_scene_edit_records_a_restore_point_only_when_asked(self):
        store = ShotStore()
        with store.scene_edit("Probe", snapshot=False):
            pass
        self.assertFalse(store.has_boundary_snapshot())
        with store.scene_edit("Probe"):
            pass
        self.assertTrue(store.has_boundary_snapshot())

    def test_a_cancelled_scene_edit_leaves_no_restore_point(self):
        """``cancel()`` declares the body a no-op: its restore point goes, the
        redo branch the push cleared comes back, and no edit is announced --
        the one no-op idiom of the Shot Sequencer panel, over every store."""
        store = ShotStore()
        shot = store.define_shot("A", 0, 10)
        with store.scene_edit("Probe"):
            store.update_shot(shot.shot_id, end=20)
        self.assertTrue(store.restore_boundary_snapshot())
        self.assertTrue(store.has_boundary_snapshot(redo=True))
        heard = []
        store.add_listener(heard.append)
        with store.scene_edit("Probe") as edit:
            edit.cancel()
        self.assertFalse(store.has_boundary_snapshot())
        self.assertTrue(store.has_boundary_snapshot(redo=True), "the redo branch stays")
        self.assertEqual(
            [e for e in heard if isinstance(e, shot_model.ShotsEdited)], []
        )


class _PublishHost(shot_model.PureShotsHost):
    """A host with a carrier: records what each publish committed
    (``{SceneRecords.SHOTS: record or None}``; ``None`` clears it).

    The pure core's host reaches no carrier, so its publish writes nothing
    and returns ``None``; this one is what a DCC host is to the store.
    """

    def __init__(self):
        self.published = []

    def available(self):
        return True

    def publish_records(self, records):
        self.published.append(dict(records))
        return "carrier"


class TestExportViewRefresh(_ShotTest):
    """``refresh_export_view`` -> ``publish_export_view`` — the pre-export path.

    The published payloads are what a host's carrier receives
    (:class:`_PublishHost`).
    """

    def test_pure_publish_hook_is_a_noop_returning_none(self):
        # No DCC carrier in the pure core — the hook resolves and does nothing,
        # populated or empty, so refresh_export_view is safe to call anywhere.
        populated = ShotStore([ShotBlock(1, "A", 0, 10, ["x"])])
        self.assertIsNone(populated.publish_export_view())
        self.assertIsNone(ShotStore([]).publish_export_view())

    def test_refresh_without_active_store_creates_no_shots(self):
        # ``active()`` materializes an empty in-memory store on first access;
        # the refresh must ride that without inventing content to publish.
        ShotStore.refresh_export_view()
        self.assertEqual(ShotStore.active().shots, [])

    def test_empty_store_export_view_is_the_clearing_payload(self):
        # Pinned literally: this is what a DCC subclass writes onto its carrier
        # for an empty store, and empty channels are what clear it.
        store = ShotStore([])
        self.assertEqual(
            store.to_export_view(),
            {SceneRecords.SHOTS.key: {"version": 3, "shots": [], "fps": 24.0}},
        )

    def test_empty_store_still_publishes(self):
        # Contract: an empty store MUST reach the host -- as the record's
        # clear.  Guarding on ``store.shots`` skipped it, so deleting the last
        # shot left the previous publish's takes riding into the next export.
        store = ShotStore([], host=_PublishHost())
        ShotStore.set_active(store)

        ShotStore.refresh_export_view()

        self.assertEqual(store.host.published, [{SceneRecords.SHOTS: None}])

    def test_populated_store_publishes_its_takes(self):
        store = ShotStore([], host=_PublishHost())
        store.snap_whole_frames = False
        store.define_shot("Intro", 0, 10, objects=["|grp|hero"], description="d")
        ShotStore.set_active(store)

        ShotStore.refresh_export_view()

        self.assertEqual(len(store.host.published), 1)
        (record,) = store.host.published[0].values()
        self.assertEqual(
            record.payload,
            {
                "version": 3,
                # What a clip cannot hold, joined to its take by name: the
                # take is the timing (one per shot), so no frame or clip mode
                # ships, and no member -- and the scene's rate, which a GLB
                # carrying the record cannot hold.
                "shots": [{"clip": "Intro", "description": "d"}],
                "fps": 24.0,
            },
        )
        self.assertNotIn("fbx_takes", record.payload)

    def test_export_records_publish_one_form_whatever_the_context(self):
        """The producer form: there is one form (one take per shot), so no
        exporter decision rides the record, and an empty store yields
        nothing -- which a commit turns into a clear."""
        from pythontk.core_utils.engines.scene_export.export_snapshot import (
            ExportContext,
        )

        store = ShotStore([])
        self.assertIsNone(store.export_records(ExportContext()))
        store.snap_whole_frames = False
        store.define_shot("Intro", 0, 10)
        (record,) = store.export_records(ExportContext())
        self.assertEqual(record.spec, SceneRecords.SHOTS)
        self.assertEqual(
            record.payload, {"version": 3, "shots": [{"clip": "Intro"}], "fps": 24.0}
        )
        self.assertEqual(store.export_records()[0].payload, record.payload)

    def test_an_animated_scene_with_no_shots_ships_its_rate(self):
        """The frame rate is the scene's animation's, not its shots': a scene
        that animates and declares no shot still ships the record --
        ``{version, shots: [], fps}`` -- so its GLB states its rate and a
        playblast need not ask. A scene that animates nothing ships none.
        Added: 2026-11-05."""
        from pythontk.core_utils.engines.scene_export.export_snapshot import (
            ExportContext,
        )

        class _Animated(shot_model.PureShotsHost):
            def has_animation(self):
                return True

        animated = ShotStore([], host=_Animated())
        (record,) = animated.export_records(ExportContext())
        self.assertEqual(
            record.payload,
            {"version": SceneRecords.SHOTS.version, "shots": [], "fps": 24.0},
        )
        self.assertEqual(SceneRecords.problems(SceneRecords.SHOTS, record.payload), [])
        self.assertIsNone(ShotStore([]).export_records(ExportContext()))

    def test_a_write_that_carries_no_animation_ships_no_rate(self):
        """What THIS write carries decides, not the scene: an animated scene
        exported with its animation off (``ExportContext.animated`` False,
        which each DCC's ``FbxUtils.export_context`` reads off its writer)
        ships no record -- no animation exported, no record. A context that
        cannot say (``None``: a context built without a writer) leaves it to
        the scene. Added: 2026-11-05."""
        from pythontk.core_utils.engines.scene_export.export_snapshot import (
            ExportContext,
        )

        class _Animated(shot_model.PureShotsHost):
            def has_animation(self):
                return True

        animated = ShotStore([], host=_Animated())
        self.assertIsNone(animated.export_records(ExportContext(animated=False)))
        (record,) = animated.export_records(ExportContext(animated=True))
        self.assertEqual(record.payload["shots"], [])
        self.assertIsNotNone(animated.export_records(ExportContext()))
        static = ShotStore([])
        self.assertIsNone(static.export_records(ExportContext(animated=True)))

    def test_refresh_republishes_on_every_call(self):
        # The refresh is the canonical *pre-export* step: it must reproject
        # each time, not memoise, or a mutation between exports is lost.
        store = ShotStore([], host=_PublishHost())
        ShotStore.set_active(store)

        ShotStore.refresh_export_view()
        store.define_shot("Intro", 0, 10, objects=["hero"])
        ShotStore.refresh_export_view()

        first, second = store.host.published
        self.assertIsNone(first[SceneRecords.SHOTS])
        self.assertEqual(len(second[SceneRecords.SHOTS].payload["shots"]), 1)


class TestASplitOffShotIsLinkedToItsStep(_ShotTest):
    """Bug: a shot split off a step's shot carried nothing relating it to its
    step -- the split gave it a name and a description -- for 8 of
    a production scene's 28 clips (A01_2, A03_2, B06_2 ...).
    Fixed: 2026-10-11 -- a non-binding step link (``ShotStore.step_links``):
    the split writes it; a tail split before that is linked by its
    ``<step>_<n>`` name, at read time. The export ships no section
    (2026-10-20, no reader read it): the link is the store's, read by the
    manifest."""

    @staticmethod
    def _steps(store):
        """``{shot name: step}``: the step each shot belongs with -- its own
        binding, else its link."""
        links = store.step_links()
        return {
            shot.name: (shot.metadata or {}).get("step") or links.get(shot.shot_id)
            for shot in store.sorted_shots()
        }

    def _sol(self):
        """SOL's shape: built heads renamed ``<step>_1``, unbound tails."""
        store = _store([])
        meta = lambda step, sec: {"step": step, "section": sec}  # noqa: E731
        store.define_shot("A01_1", 0, 111, metadata=meta("A01", "A"))
        store.define_shot("A01_2", 121, 231)
        store.define_shot("A02", 241, 321, metadata=meta("A02", "A"))
        store.define_shot("B06_1", 731, 871, metadata=meta("B06", "B"))
        store.define_shot("B06_2", 881, 941)
        store.define_shot("B06_2_2", 951, 961)
        store.define_shot("Extra_2", 1000, 1010)
        return store

    def test_an_old_tail_is_linked_to_its_step_by_its_name(self):
        store = self._sol()
        self.assertEqual(
            self._steps(store),
            {
                "A01_1": "A01",
                "A01_2": "A01",
                "A02": "A02",
                "B06_1": "B06",
                "B06_2": "B06",
                "B06_2_2": "B06",  # split again: one ``_<n>`` at a time
                "Extra_2": None,  # no step of that name is bound
            },
        )
        view = store.to_export_view()[SceneRecords.SHOTS.key]["shots"]
        self.assertFalse([e for e in view if "section" in e], "no section ships")

    def test_the_link_is_read_never_written(self):
        store = self._sol()
        before = store.to_dict()
        store._dirty = False
        links = store.step_links()
        self.assertEqual(
            sorted(links.values()), ["A01", "B06", "B06"], "bound shots are not listed"
        )
        self.assertEqual(store.to_dict(), before)
        self.assertFalse(store._dirty)

    def test_a_written_link_wins_over_the_name_and_a_binding_over_both(self):
        store = self._sol()
        tail = store.shot_by_name("A01_2")
        store.update_shot(tail.shot_id, metadata={store.STEP_LINK: "B06"})
        self.assertEqual(self._steps(store)["A01_2"], "B06")
        store.update_shot(tail.shot_id, metadata={"step": "A01b"})
        self.assertEqual(self._steps(store)["A01_2"], "A01b", "its own step")
        self.assertNotIn(tail.shot_id, store.step_links())


class TestAScopedExportShipsEveryTake(_ShotTest):
    """A shot is a span of time: every take ships whatever the export set,
    and the record names no members -- no reader of the file read them; the
    takes and the scene's store hold them (2026-10-20). Until then each clip
    named the members the write carried (2026-10-11), the record
    export-scoped for them."""

    def setUp(self):
        super().setUp()
        self.store = _store([])
        self.store.define_shot("A", 0, 10, objects=["|set|door", "|tmp|old"])
        self.store.define_shot("B", 10, 20, objects=["|tmp|old"])

    def test_every_take_ships_and_names_no_member(self):
        from pythontk.core_utils.engines.scene_export.export_snapshot import (
            ExportContext,
        )

        self.assertFalse(SceneRecords.SHOTS.export_scoped)
        for ctx in (ExportContext(scope=("|set",)), ExportContext()):
            with self.subTest(scope=ctx.scope):
                (record,) = self.store.export_records(ctx)
                shots = record.payload["shots"]
                self.assertEqual([s["clip"] for s in shots], ["A", "B"])
                self.assertFalse([s for s in shots if "objects" in s])


class _IdHost(shot_model.PureShotsHost):
    """A host whose scene is :attr:`scene` ``{node id: name now}``: the id a
    host saves per member (Maya: node UUIDs)."""

    def __init__(self, scene=None):
        self.scene = dict(scene or {})

    def member_ids(self, names):
        by_name = {name: uid for uid, name in self.scene.items()}
        return {n: by_name[n] for n in names if n in by_name}


class TestRenamedMembersByTheirSavedId(_ShotTest):
    """Bug: members are stored by name, so a HOLD shot -- nothing keyed in
    its frames -- whose member was renamed with the store not told read as
    stale and its take left the export.
    Fixed: 2026-10-11 -- each held name's node id is saved with the store
    (``member_ids``, additive) and the export names a renamed member as it
    is now (the host's ``existing_objects``); the store is not changed."""

    def test_a_save_keeps_each_id_through_a_rename(self):
        store = ShotStore(host=_IdHost({"u1": "door", "u2": "lid"}))
        store.define_shot("A", 0, 10, objects=["door", "lid"])
        self.assertEqual(store.to_dict()["member_ids"], {"door": "u1", "lid": "u2"})
        store.host.scene = {"u1": "door_v2", "u2": "lid"}  # renamed behind its back
        saved = store.to_dict()
        self.assertEqual(saved["member_ids"], {"door": "u1", "lid": "u2"})
        # Its take ships; the record names no members (2026-10-20).
        view = store.to_export_view()[SceneRecords.SHOTS.key]["shots"]
        self.assertEqual([s["clip"] for s in view], ["A"])
        self.assertEqual(store.shot_by_name("A").objects, ["door", "lid"])
        self.assertEqual(ShotStore.from_dict(saved).member_ids, saved["member_ids"])

    def test_a_name_no_longer_held_drops_its_id(self):
        store = ShotStore(host=_IdHost({"u1": "door"}))
        shot = store.define_shot("A", 0, 10, objects=["door"])
        store.to_dict()
        store.update_shot(shot.shot_id, objects=[])
        self.assertEqual(store.to_dict()["member_ids"], {})

    def test_the_hosts_own_ids_stay_through_an_edit(self):
        """An id under a name no object can have (it ends in NUL) names no
        member to be dropped with: Blender's of a claim's action, and of the
        scene that says whose the ids are."""
        store = ShotStore(host=_IdHost({"u1": "door"}))
        store.member_ids = {"lid": "u2", "doorAction\0": "u3", "\0": "u4"}
        store.define_shot("A", 0, 10, objects=["door"])
        kept = {"door": "u1", "doorAction\0": "u3", "\0": "u4"}
        self.assertEqual(store.to_dict()["member_ids"], kept)
        self.assertEqual(ShotStore.from_dict(store.to_dict()).member_ids, kept)

    def test_a_payload_without_ids_reads_and_a_malformed_one_is_dropped(self):
        data = ShotStore().to_dict()
        del data["member_ids"]
        self.assertEqual(ShotStore.from_dict(data).member_ids, {})
        data["member_ids"] = {"a": "u", "b": 3, "c": ""}
        self.assertEqual(ShotStore.from_dict(data).member_ids, {"a": "u"})
        data["member_ids"] = ["junk"]
        self.assertEqual(ShotStore.from_dict(data).member_ids, {})


class TestTransientEdit(_ShotTest):
    """``ShotStore.transient_edit``: the bracket an export or a bridge send
    holds, so the Shot Sequencer's keying refresh credits none of its key
    edits to a shot (both DCC listeners read :meth:`in_transient_edit`).
    Added: 2026-10-11"""

    def test_nested_brackets_hold_until_the_outermost_closes(self):
        self.assertFalse(ShotStore.in_transient_edit())
        with ShotStore.transient_edit():
            with ShotStore.transient_edit():
                self.assertTrue(ShotStore.in_transient_edit())
            self.assertTrue(ShotStore.in_transient_edit())
        self.assertFalse(ShotStore.in_transient_edit())

    def test_a_raising_body_releases_it_and_every_subclass_reads_one_count(self):
        class _DccStore(ShotStore):
            pass

        with self.assertRaises(RuntimeError):
            with _DccStore.transient_edit():
                self.assertTrue(ShotStore.in_transient_edit())
                raise RuntimeError("the write failed")
        self.assertFalse(_DccStore.in_transient_edit())
        self.assertEqual(ShotStore._transient_depth, 0)


class _SceneHost(shot_model.PureShotsHost):
    """A host whose scene holds :attr:`held` objects and keys the frames in
    :attr:`keys` -- the two facts ``stale_shots`` asks a host for -- keys each
    held object on :attr:`member_keys` ``{name: frames}`` and plays
    :attr:`audio` ``(start, stop)`` spans (stop ``None`` plays on)."""

    def __init__(self, held=(), keys=(), member_keys=None, audio=()):
        self.held = frozenset(held)
        self.keys = tuple(keys)
        self.member_keys = dict(member_keys or {})
        self.audio = tuple(audio)

    def existing_objects(self, store, names):
        return {n for n in names if n in self.held}

    def keyed_windows(self, store, windows):
        return [any(a <= t <= b for t in self.keys) for a, b in windows]

    def audio_spans(self):
        return self.audio

    def members_keyed_windows(self, store, entries):
        out = []
        for names, (a, b) in entries:
            live = [n for n in names if n in self.held]
            out.append(
                None
                if not live
                else any(a <= t <= b for n in live for t in self.member_keys.get(n, ()))
            )
        return out


class TestStaleShots(_ShotTest):
    """A shot whose objects AND keys are gone describes nothing in the scene:
    what a Save As copy keeps of animation it deleted (2026-09-24, a module
    forked from an 18-shot assembly declared all 18 as takes and its GLB
    carried none).  The store keeps it, and so does an export -- a take that
    holds still, named on the export -- unless ``drop_stale_shots`` leaves
    the stale shots out (2026-10-21: "we probably shouldn't remove stale
    shots by default, but that can be an option")."""

    def _store(self, shots, held=(), keys=()):
        store = ShotStore(list(shots), host=_SceneHost(held, keys))
        store.snap_whole_frames = False
        return store

    def test_a_shot_whose_objects_and_keys_are_gone_is_stale(self):
        store = self._store(
            [
                ShotBlock(0, "A", 0, 10, ["|g|x", "|g|y"]),
                ShotBlock(1, "B", 20, 30, ["z"]),
            ]
        )
        self.assertEqual([s.name for s in store.stale_shots()], ["A", "B"])

    def test_one_surviving_member_keeps_the_shot(self):
        store = self._store([ShotBlock(0, "A", 0, 10, ["x", "gone"])], held={"x"})
        self.assertEqual(store.stale_shots(), [])

    def test_keys_in_the_window_keep_a_shot_whose_members_were_renamed(self):
        """A rename leaves the member unresolvable but its keys where they
        were -- the exporter's own name repairs rename mid-export."""
        store = self._store(
            [ShotBlock(0, "A", 0, 10, ["old"]), ShotBlock(1, "B", 20, 30, ["old"])],
            keys=(5,),
        )
        self.assertEqual([s.name for s in store.stale_shots()], ["B"])

    def test_a_shot_naming_no_members_is_never_stale(self):
        """Nothing tells it from a hold, which keys nothing in its window."""
        store = self._store([ShotBlock(0, "Hold", 0, 10)])
        self.assertEqual(store.stale_shots(), [])

    def _gone_and_kept(self):
        return self._store(
            [
                ShotBlock(0, "Gone", 0, 10, ["lost"]),
                ShotBlock(1, "Kept", 20, 30, ["x", "lost"]),
            ],
            held={"x"},
        )

    def test_an_export_ships_stale_shots_by_default_and_names_them(self):
        from pythontk.core_utils.engines.scene_export.export_snapshot import (
            ExportContext,
        )

        store = self._gone_and_kept()
        self.assertFalse(store.drop_stale_shots, "kept unless asked")
        ctx = ExportContext()
        (record,) = store.export_records(ctx)
        self.assertEqual(
            [e["clip"] for e in record.payload["shots"]], ["Gone", "Kept"]
        )
        (note,) = ctx.notes
        self.assertIn("Gone (0-10)", note)
        self.assertIn("exported as takes that hold still", note)
        self.assertNotIn("Kept", note)

    def test_drop_stale_shots_leaves_them_out_and_says_so(self):
        from pythontk.core_utils.engines.scene_export.export_snapshot import (
            ExportContext,
        )

        store = self._gone_and_kept()
        store.drop_stale_shots = True
        store.clip_name_strategy = "sequence"
        ctx = ExportContext()
        (record,) = store.export_records(ctx)
        (entry,) = record.payload["shots"]
        # Named BEFORE the stale shot is left out: "sequence" numbers clips
        # by position, and the survivor must keep the name it shipped under.
        self.assertEqual(entry["clip"], "020_Kept")
        (note,) = ctx.notes
        self.assertIn("Gone (0-10)", note)
        self.assertIn("left out of the export", note)
        # The store and its plain view are untouched: only the export scopes.
        self.assertEqual(len(store.shots), 2)
        self.assertEqual(
            len(store.to_export_view()[SceneRecords.SHOTS.key]["shots"]), 2
        )

    def test_the_setting_rides_the_saved_store(self):
        store = self._gone_and_kept()
        store.drop_stale_shots = True
        self.assertTrue(ShotStore.from_dict(store.to_dict()).drop_stale_shots)
        self.assertFalse(ShotStore.from_dict({}).drop_stale_shots)

    def test_an_authoring_publish_checks_the_scene_only_to_leave_shots_out(self):
        """A publish follows every shot edit: with nothing to leave out it
        must not walk the scene's curves for an answer it would not use."""
        store = self._gone_and_kept()
        asked = []
        scene_check = store._existing_objects
        store._existing_objects = lambda names: asked.append(1) or scene_check(names)
        (record,) = store.export_records()
        self.assertEqual(len(record.payload["shots"]), 2)
        self.assertEqual(asked, [], "no scene check while every shot ships")
        store.drop_stale_shots = True
        with self.assertLogs(shot_model._log, "INFO") as logged:
            (record,) = store.export_records()
        self.assertEqual(len(record.payload["shots"]), 1)
        self.assertEqual(asked, [1])
        self.assertIn("1 stale shot(s) left out", logged.output[0])

    def test_a_wholly_stale_store_clears_its_record_and_range_only_when_dropping(self):
        store = self._store([ShotBlock(0, "A", 0, 10, ["lost"])])
        ShotStore.set_active(store)
        (record,) = store.export_records()
        self.assertEqual([e["clip"] for e in record.payload["shots"]], ["A"])
        self.assertEqual(ShotStore.declared_range(), (0, 10))
        store.drop_stale_shots = True
        with self.assertLogs(shot_model._log, "INFO"):
            self.assertIsNone(
                store.export_records(), "a commit turns None into a clear"
            )
        self.assertIsNone(ShotStore.declared_range())

    def test_remove_stale_shots_takes_only_the_stale_and_moves_nothing(self):
        """Records only -- a Sequencer delete ripples the shots after it
        upstream, which would retime the live ones."""
        store = self._store(
            [
                ShotBlock(0, "Gone", 0, 10, ["lost"]),
                ShotBlock(1, "Live", 20, 30, ["x"]),
                ShotBlock(2, "AlsoGone", 40, 50, ["lost"]),
            ],
            held={"x"},
        )
        ledger = store.edit_ledger
        ledger.record_key("lostCurve", 10, owner=0, edge="end")
        ledger.record_key("xCurve", 30, owner=1, edge="end")
        store.set_active_shot(2)

        removed = store.remove_stale_shots()

        self.assertEqual([s.name for s in removed], ["Gone", "AlsoGone"])
        (live,) = store.shots
        self.assertEqual((live.name, live.start, live.end), ("Live", 20, 30))
        # Dropped, not disowned: an ownerless claim would be inherited by the
        # next key set on that curve and frame.
        self.assertEqual(ledger.key_records("lostCurve"), [])
        self.assertEqual(ledger.key_records("xCurve"), [(30.0, 1, "end")])
        self.assertIsNone(store.active_shot_id)
        self.assertEqual(store.remove_stale_shots(), [], "nothing left to remove")

    def test_remove_stale_shots_drops_their_behavior_claims_too(self):
        """Bug: only the bound samples went; the claims of the keys the
        shot's behaviors wrote stayed on its id, for the next shot given it.
        Fixed: 2026-10-04
        """
        store = self._store(
            [
                ShotBlock(0, "Gone", 0, 10, ["lost"]),
                ShotBlock(1, "Live", 20, 30, ["x"]),
            ],
            held={"x"},
        )
        ledger = store.edit_ledger
        ledger.record_authored("lostOpacity", 0.0, 0, "show", "lost")
        ledger.record_authored("xOpacity", 20.0, 1, "show", "x")
        store.remove_stale_shots()
        self.assertEqual(ledger.authored(), [("xOpacity", 20.0)])

    def test_a_scene_check_that_raises_declares_every_shot(self):
        """The check must never cost the shot record: a producer that raised
        would leave the carrier's stored (stale) record to ship instead."""

        class Broken(_SceneHost):
            def existing_objects(self, store, names):
                raise RuntimeError("scene unreadable")

        store = ShotStore([ShotBlock(0, "A", 0, 10, ["lost"])], host=Broken())
        store.snap_whole_frames = False
        store.drop_stale_shots = True  # the one publish that asks the scene
        with self.assertLogs(shot_model._log, "WARNING"):
            (record,) = store.export_records()
        (entry,) = record.payload["shots"]
        self.assertEqual(entry["clip"], "A")

    def test_the_declared_range_spans_the_shots_the_export_declares(self):
        store = self._store(
            [
                ShotBlock(0, "Live", 20, 30, ["x"]),
                ShotBlock(1, "Stale", 40, 90, ["lost"]),
            ],
            held={"x"},
        )
        ShotStore.set_active(store)
        self.assertEqual(ShotStore.declared_range(), (20, 90))
        store.drop_stale_shots = True
        self.assertEqual(ShotStore.declared_range(), (20, 30))


class TestScopedShotDeletes(_ShotTest):
    """One delete, three scopes: stale, empty, all (2026-10-07: "consolidate
    to one global delete shots button ... delete stale, delete all, delete
    empty").  Every scope removes records only -- no key, no other shot."""

    def _store(self, shots, held=(), keys=(), member_keys=None):
        store = ShotStore(list(shots), host=_SceneHost(held, keys, member_keys))
        store.snap_whole_frames = False
        return store

    def test_an_empty_shot_names_nothing_and_keys_nothing(self):
        store = self._store(
            [
                ShotBlock(0, "Live", 0, 10, ["x"]),
                ShotBlock(1, "Empty", 20, 30),
                ShotBlock(2, "Unnamed but keyed", 40, 50),
            ],
            held={"x"},
            keys=(45,),
            member_keys={"x": (5,)},
        )
        self.assertEqual([s.name for s in store.empty_shots()], ["Empty"])

    def test_a_shot_whose_members_key_nothing_in_it_is_empty(self):
        """2026-10-10: "delete empty is leaving behind empty shots" -- a shot
        that names objects (a new shot adopts the ones keyed on its start; a
        shot whose keys were deleted keeps its members) and holds nothing.
        Keys elsewhere in the scene do not fill it."""
        store = self._store(
            [ShotBlock(0, "Named", 20, 30, ["x"])],
            held={"x"},
            keys=(25,),  # another object's key: not this shot's
            member_keys={"x": (0, 50)},
        )
        self.assertEqual([s.name for s in store.empty_shots()], ["Named"])

    def test_a_member_key_inside_keeps_a_named_shot(self):
        store = self._store(
            [ShotBlock(0, "Named", 20, 30, ["x"])],
            held={"x"},
            member_keys={"x": (25,)},
        )
        self.assertEqual(store.empty_shots(), [])

    def test_a_key_on_a_bound_is_the_neighbours(self):
        """At a zero gap the frame a new shot starts on is the last frame of
        the shot before it, keys and all -- whether the new shot names the
        objects keyed there or not."""
        for objects in ([], ["x"]):
            store = self._store(
                [ShotBlock(0, "A", 0, 10, ["x"]), ShotBlock(1, "New", 10, 20, objects)],
                held={"x"},
                keys=(0, 10),
                member_keys={"x": (0, 10)},
            )
            self.assertEqual([s.name for s in store.empty_shots()], ["New"], objects)

    def test_a_key_on_an_unshared_bound_is_the_shots_own(self):
        """Across a gap nothing else owns the frame: a pose keyed on the
        shot's own start is its content."""
        store = self._store(
            [ShotBlock(0, "A", 0, 10, ["x"]), ShotBlock(1, "Posed", 20, 30, ["x"])],
            held={"x"},
            member_keys={"x": (5, 20)},
        )
        self.assertEqual(store.empty_shots(), [])

    def test_a_stale_shot_is_empty_too(self):
        """Its objects are gone and nothing is keyed in it: it holds nothing.
        Stale stays the narrower scope."""
        store = self._store([ShotBlock(0, "Stale", 0, 10, ["lost"])])
        self.assertEqual([s.name for s in store.empty_shots()], ["Stale"])
        self.assertEqual([s.name for s in store.shots_in_scope("stale")], ["Stale"])

    def test_audio_playing_through_a_shot_fills_it(self):
        """Its on and off keys outside the shot, a clip still plays in it: the
        Sequencer draws it as the shot's content.  An open clip (no stop)
        plays on from its start."""
        store = self._store(
            [
                ShotBlock(0, "Narrated", 20, 30, ["x"]),
                ShotBlock(1, "Before", 40, 50, ["x"]),
                ShotBlock(2, "Open", 60, 70, ["x"]),
            ],
            held={"x"},
        )
        store.host.audio = ((10.0, 35.0), (55.0, None))
        self.assertEqual([s.name for s in store.empty_shots()], ["Before"])

    def test_renamed_members_with_keys_in_the_shot_are_not_empty(self):
        """No name resolves, but the scene keys the window: the shot's content
        lives on under another name (the stale rule's half, asked here too)."""
        store = self._store([ShotBlock(0, "Renamed", 0, 10, ["old"])], keys=(5,))
        self.assertEqual(store.empty_shots(), [])

    def test_each_scope_removes_its_own_and_moves_nothing(self):
        def fresh():
            return self._store(
                [
                    ShotBlock(0, "Live", 0, 10, ["x"]),
                    ShotBlock(1, "Empty", 20, 30),
                    ShotBlock(2, "Stale", 40, 50, ["lost"]),
                ],
                held={"x"},
                member_keys={"x": (5,)},
            )

        for scope, gone in (
            ("stale", ["Stale"]),
            ("empty", ["Empty", "Stale"]),
            ("all", ["Live", "Empty", "Stale"]),
        ):
            store = fresh()
            removed = store.remove_shots_in_scope(scope)
            self.assertEqual([s.name for s in removed], gone, scope)
            for shot in store.sorted_shots():
                original = fresh().shot_by_name(shot.name)
                self.assertEqual((shot.start, shot.end), (original.start, original.end))

    def test_an_unknown_scope_is_refused(self):
        with self.assertRaises(ValueError):
            self._store([]).shots_in_scope("selected")


# ===========================================================================
# Pure detection math
# ===========================================================================


class TestClusterSegmentsByGap(_ShotTest):
    def test_two_clusters_split_by_gap(self):
        segments = [
            {"start": 0, "end": 10, "obj": "a"},
            {"start": 12, "end": 20, "obj": "b"},  # 12-10=2 <= gap → same cluster
            {"start": 40, "end": 50, "obj": "c"},  # 40-20=20 > gap → new cluster
        ]
        out = ShotDetection.cluster_segments_by_gap(
            segments, gap_threshold=5, min_duration=2
        )
        self.assertEqual(len(out), 2)
        self.assertEqual((out[0]["start"], out[0]["end"]), (0, 20))
        self.assertEqual(out[0]["objects"], ["a", "b"])
        # A name the store accepts as it is: the clip every carrier writes.
        self.assertEqual(out[0]["name"], "Shot_1")
        self.assertEqual((out[1]["start"], out[1]["end"]), (40, 50))
        self.assertEqual(out[1]["objects"], ["c"])

    def test_min_duration_filter(self):
        segments = [
            {"start": 0, "end": 1, "obj": "a"},  # duration 1 < 2 → dropped
            {"start": 30, "end": 40, "obj": "b"},  # kept
        ]
        out = ShotDetection.cluster_segments_by_gap(
            segments, gap_threshold=5, min_duration=2
        )
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["objects"], ["b"])

    def test_empty(self):
        self.assertEqual(ShotDetection.cluster_segments_by_gap([]), [])

    def test_does_not_mutate_input(self):
        segments = [
            {"start": 30, "end": 40, "obj": "b"},
            {"start": 0, "end": 10, "obj": "a"},
        ]
        snapshot = [dict(seg) for seg in segments]
        ShotDetection.cluster_segments_by_gap(segments)
        self.assertEqual(segments, snapshot)  # sorted a copy, not in place


class TestBoundariesFromKeyEntries(_ShotTest):
    def test_all_mode_contiguous(self):
        entries = [(0, 1, "a"), (20, 1, "b"), (40, 1, "c")]
        out = ShotDetection.boundaries_from_key_entries(
            entries, gap_threshold=5, key_filter="all"
        )
        self.assertEqual(len(out), 3)
        self.assertEqual((out[0]["start"], out[0]["end"]), (0, 20))
        self.assertEqual((out[1]["start"], out[1]["end"]), (20, 40))
        self.assertEqual((out[2]["start"], out[2]["end"]), (40, 41))  # last +1

    def test_all_mode_merges_within_gap(self):
        entries = [(0, 1, "a"), (3, 1, "b"), (40, 1, "c")]  # 0 & 3 merge (<=5)
        out = ShotDetection.boundaries_from_key_entries(
            entries, gap_threshold=5, key_filter="all"
        )
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["objects"], ["a", "b"])
        self.assertEqual((out[0]["start"], out[0]["end"]), (0, 40))

    def test_skip_zero_drops_zero_keys(self):
        entries = [(0, 0, "a"), (20, 1, "b"), (40, 0, "c")]
        out = ShotDetection.boundaries_from_key_entries(
            entries, gap_threshold=5, key_filter="skip_zero"
        )
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["start"], 20)
        self.assertEqual(out[0]["objects"], ["b"])

    def test_zero_as_end_pairs_starts_with_ends(self):
        entries = [(0, 1, "a"), (10, 0, "a"), (20, 1, "b"), (35, 0, "b")]
        out = ShotDetection.boundaries_from_key_entries(
            entries, key_filter="zero_as_end"
        )
        self.assertEqual(len(out), 2)
        self.assertEqual((out[0]["start"], out[0]["end"]), (0, 10))
        self.assertEqual((out[1]["start"], out[1]["end"]), (20, 35))

    def test_empty(self):
        self.assertEqual(ShotDetection.boundaries_from_key_entries([]), [])


class TestDetectionConstants(_ShotTest):
    def test_standard_transform_attrs(self):
        self.assertIn("translateX", STANDARD_TRANSFORM_ATTRS)
        self.assertIn("visibility", STANDARD_TRANSFORM_ATTRS)
        self.assertEqual(len(STANDARD_TRANSFORM_ATTRS), 10)


class TestClusterSpans(unittest.TestCase):
    """``ShotDetection.cluster_spans``: the one sweep behind every key-timing
    overlap grouping (mayatk ``AnimUtils._group_overlapping_keyframes`` /
    ``SegmentKeys._group_by_overlap``, blendertk ``StaggerKeys._group_units``,
    and :meth:`ShotDetection.cluster_segments_by_gap`).

    The expectations were recorded from those four implementations before they
    were routed through this one: strict overlap, touch, an epsilon bridge and
    a frame gap are the same sweep with a different join threshold.
    """

    @staticmethod
    def _seg(obj, start, end):
        return {"obj": obj, "start": start, "end": end}

    def _fixture(self):
        seg = self._seg
        return [
            seg("c", 20, 30),
            seg("a", 0, 10),
            seg("b", 10, 15),
            seg("a", 5, 12),
            seg("d", 30.001, 40),
            seg("e", 40.0025, 41),
            seg("f", 50, 60),
        ]

    @staticmethod
    def _objs(clusters):
        return [[m["obj"] for m in c] for c in clusters]

    def test_strict_overlap_keeps_touching_spans_apart(self):
        # The mayatk AnimUtils / SegmentKeys default and blendertk's
        # merge_touching=False: a span joins only when it starts BEFORE the
        # cluster's running end -- b (10-15) joins because the second a
        # (5-12) already carried the end to 12.
        out = ShotDetection.cluster_spans(self._fixture())
        self.assertEqual(self._objs(out), [["a", "a", "b"], ["c"], ["d"], ["e"], ["f"]])

    def test_inclusive_joins_a_touching_span(self):
        spans = [self._seg("x", 0, 10), self._seg("y", 10, 20)]
        self.assertEqual(len(ShotDetection.cluster_spans(spans)), 2)
        joined = ShotDetection.cluster_spans(spans, inclusive=True)
        self.assertEqual(self._objs(joined), [["x", "y"]])

    def test_epsilon_gap_bridges_only_what_it_reaches(self):
        # SegmentKeys' inclusive mode: a 1e-3 seam (d at 30.001) is bridged by
        # the 2e-3 tolerance, a 2.5e-3 one (e at 40.0025) is not.
        out = ShotDetection.cluster_spans(self._fixture(), gap=2e-3, inclusive=True)
        self.assertEqual(self._objs(out), [["a", "a", "b"], ["c", "d"], ["e"], ["f"]])

    def test_frame_gap_matches_cluster_segments_by_gap(self):
        out = ShotDetection.cluster_spans(self._fixture(), gap=5, inclusive=True)
        self.assertEqual(
            [sorted({m["obj"] for m in c}) for c in out],
            [["a", "b", "c", "d", "e"], ["f"]],
        )
        detected = ShotDetection.cluster_segments_by_gap(
            self._fixture(), gap_threshold=5, min_duration=0
        )
        self.assertEqual(
            [d["objects"] for d in detected], [["a", "b", "c", "d", "e"], ["f"]]
        )

    def test_a_seam_exactly_gap_wide_is_measured_by_subtraction(self):
        # Pinned on purpose (decided 2026-09-27): the join test is
        # ``start - cluster_end <= gap`` -- the form shot DETECTION
        # (``cluster_segments_by_gap``) always used -- not the
        # ``start <= cluster_end + gap`` that both sequencer controllers'
        # per-object clip merge and SegmentKeys' inclusive grouping wrote.
        # The two differ by one float ULP at a seam exactly ``gap`` wide:
        # 8.3 - 3.3 == 5.000000000000001 > 5.0 splits, where 3.3 + 5.0 == 8.3
        # joined. Keeping the subtraction makes a displayed clip block and a
        # detected shot split at the same seam; do not switch forms.
        seg = self._seg
        spans = [seg("a", 0.3, 3.3), seg("b", 8.3, 12.3)]
        out = ShotDetection.cluster_spans(spans, gap=5.0, inclusive=True)
        self.assertEqual(self._objs(out), [["a"], ["b"]])
        detected = ShotDetection.cluster_segments_by_gap(
            spans, gap_threshold=5.0, min_duration=0
        )
        self.assertEqual([d["objects"] for d in detected], [["a"], ["b"]])
        # A seam that subtracts to exactly 5.0 still joins (inclusive).
        exact = [seg("a", 0.25, 3.25), seg("b", 8.25, 12.25)]
        joined = ShotDetection.cluster_spans(exact, gap=5.0, inclusive=True)
        self.assertEqual(self._objs(joined), [["a", "b"]])

    def test_running_end_not_last_member_decides_a_join(self):
        seg = self._seg
        spans = [seg("long", 0, 100), seg("short", 10, 20), seg("late", 50, 60)]
        self.assertEqual(
            self._objs(ShotDetection.cluster_spans(spans)), [["long", "short", "late"]]
        )

    def test_members_keep_start_order_and_ties_keep_input_order(self):
        seg = self._seg
        spans = [seg("second", 5, 9), seg("tie_1", 0, 6), seg("tie_2", 0, 3)]
        self.assertEqual(
            self._objs(ShotDetection.cluster_spans(spans)),
            [["tie_1", "tie_2", "second"]],
        )

    def test_span_accessor_clusters_plain_tuples(self):
        # The interval-merge form (SegmentKeys' static-interval merge,
        # blendertk's transform motion intervals).
        spans = [(12, 20), (0, 5), (5, 8), (30, 31)]
        out = ShotDetection.cluster_spans(spans, inclusive=True, span=lambda iv: iv)
        self.assertEqual(out, [[(0, 5), (5, 8)], [(12, 20)], [(30, 31)]])

    def test_empty_and_input_untouched(self):
        self.assertEqual(ShotDetection.cluster_spans([]), [])
        spans = self._fixture()
        snapshot = [dict(s) for s in spans]
        ShotDetection.cluster_spans(spans, gap=5, inclusive=True)
        self.assertEqual(spans, snapshot)


class TestSnapEnclosesContent(unittest.TestCase):
    """``ShotStore.snap(frame, direction)``: a bound that must ENCLOSE
    content snaps outward.

    Rounded to the nearest frame, a start could land up to half a frame PAST
    a shot's first key -- a retime leaves keys on fractional frames: measured
    on the production assembly, a trim moved "Step 4.1"'s start to 985 over
    its fade's first key at 984.556, leaving that key in the span the trim
    gave up, where the neighbor's envelope carries it on the next edit.
    Added: 2026-09-19
    """

    def test_nearest_is_unchanged_and_down_up_enclose(self):
        store = ShotStore()
        self.assertEqual(store.snap(984.556), 985.0)
        self.assertEqual(store.snap(984.556, "down"), 984.0)
        self.assertEqual(store.snap(1031.222, "up"), 1032.0)
        self.assertEqual(store.snap(40.0, "down"), 40.0, "a whole frame stays")
        # Float noise off a whole frame is not a frame of content.
        self.assertEqual(store.snap(40.0000001, "up"), 40.0)
        self.assertEqual(store.snap(39.9999999, "down"), 40.0)

    def test_direction_is_ignored_when_snapping_is_off(self):
        store = ShotStore()
        store.snap_whole_frames = False
        self.assertEqual(store.snap(984.556, "down"), 984.556)

    def test_an_unknown_direction_is_refused(self):
        with self.assertRaises(ValueError):
            ShotStore().snap(984.556, "outward")


class TestEnclosingBounds(unittest.TestCase):
    """``ShotStore.enclosing_bounds``: the bounds a shot takes so content
    landing on ``[lo, hi]`` sits inside it -- the grow a key or clip dragged
    past a bound asks for, and never onto a contiguous seam.

    Two shots that touch share ONE sample, the preceding shot's. Measured
    2026-09-23 through mayatk's real key handler: A [0,50] and B [50,100],
    A's key dragged 40 -> 60 grew A to 60 and rippled B to [60,110], so the
    key landed on B's first frame -- B opened on A's pose, its own a frame
    late. Decided by the maintainer that day: the shot grows one frame past
    the seam, so the shots still touch and B keeps its opening pose.
    Added: 2026-09-23
    """

    @staticmethod
    def _store(*spans):
        return ShotStore(
            [ShotBlock(i, f"S{i}", s, e, []) for i, (s, e) in enumerate(spans)]
        )

    def test_a_landing_on_a_contiguous_seam_grows_one_frame_past_it(self):
        store = self._store((0, 50), (50, 100))
        self.assertEqual(store.enclosing_bounds(0, 60.0, 60.0), (0.0, 61.0))

    def test_a_landing_on_the_existing_seam_does_too(self):
        store = self._store((0, 50), (50, 100))
        self.assertEqual(store.enclosing_bounds(0, 50.0, 50.0), (0.0, 51.0))

    def test_upstream_mirrors_it(self):
        store = self._store((0, 50), (50, 100))
        self.assertEqual(store.enclosing_bounds(1, 45.0, 45.0), (44.0, 100.0))

    def test_a_landing_off_the_seam_or_by_a_gap_is_unchanged(self):
        store = self._store((0, 50), (50, 100))
        self.assertEqual(store.enclosing_bounds(0, 59.5, 59.5), (0.0, 60.0))
        self.assertEqual(store.enclosing_bounds(0, 45.0, 45.0), (0.0, 50.0))
        gapped = self._store((0, 50), (60, 100))
        self.assertEqual(gapped.enclosing_bounds(0, 60.0, 60.0), (0.0, 60.0))

    def test_the_last_shot_has_no_seam_to_step_past(self):
        store = self._store((0, 50), (50, 100))
        self.assertEqual(store.enclosing_bounds(1, 120.0, 120.0), (50.0, 120.0))

    def test_an_unkeyed_seam_has_no_pose_to_protect(self):
        """With no key ON the seam nothing is displaced: a step would only shift
        the neighbor a frame. The predicate is asked about the seam frame."""
        store = self._store((0, 50), (50, 100))
        asked = []

        def keyed(frame):
            asked.append(frame)
            return False

        self.assertEqual(store.enclosing_bounds(0, 60.0, 60.0, keyed), (0.0, 60.0))
        self.assertEqual(store.enclosing_bounds(1, 45.0, 45.0, keyed), (45.0, 100.0))
        self.assertEqual(asked, [50.0, 50.0])
        self.assertEqual(
            store.enclosing_bounds(0, 60.0, 60.0, lambda f: f == 50.0), (0.0, 61.0)
        )


class TestEditLedgerRemap(unittest.TestCase):
    """``ShotEditLedger.remap`` moves every claim ONCE, all pairs at once.

    Bug: the pairs were applied one after another, so a claim moved onto the
    source frame of a LATER pair was moved a second time whenever that later
    key was not claimed itself.  Every mover hands ``remap`` the pairs of ALL
    the keys it moved, claimed or not, so any ripple whose delta equals a key
    spacing hit it: measured in Maya, a respace moving a shot +10 over its
    start pin at 60 and an animator key at 70 left the pin at 70 and its
    claim at 80 -- on the animator's key, where the next reconcile could cut
    or disown it while the real pin went unclaimed.
    Fixed: 2026-09-19
    """

    def test_a_claim_moves_once_whatever_it_lands_on(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_key("c", 60.0, 1, "start")
        led.record_step("c", 60.0, "auto", "auto")
        led.remap("c", [(60.0, 70.0), (70.0, 80.0), (90.0, 100.0)])
        self.assertEqual(led.key_records("c"), [(70.0, 1, "start")])
        self.assertEqual(led.step_times("c"), [70.0])

    def test_a_scale_moves_a_claim_once_past_an_unclaimed_key(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_key("c", 25.0, 0, "end")
        led.remap("c", [(t, t * 2.0) for t in (10.0, 25.0, 50.0)])  # x2 about 0
        self.assertEqual(led.key_records("c"), [(50.0, 0, "end")])

    def test_claims_that_trade_places_each_move_once(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_key("c", 10.0, 1, "a")
        led.record_key("c", 20.0, 2, "b")
        self.assertEqual(led.remap("c", [(10.0, 20.0), (20.0, 10.0)]), 2)
        self.assertEqual(led.key_records("c"), [(10.0, 2, "b"), (20.0, 1, "a")])

    def test_unclaimed_and_unmoved_pairs_are_ignored(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_key("c", 5.0, 0, "start")
        self.assertEqual(led.remap("c", [(5.0, 5.0), (7.0, 9.0)]), 0)
        self.assertEqual(led.remap("other", [(5.0, 6.0)]), 0)
        self.assertEqual(led.key_records("c"), [(5.0, 0, "start")])


class TestEditLedgerRenameCurve(unittest.TestCase):
    """``ShotEditLedger.rename_curve`` re-keys every claim on a renamed curve.

    A curve key built from its owner's name (blendertk's
    ``"<object>|<path>|<index>"``) goes stale on a rename while the claims it
    carries still stand; dropping them would hand the system's samples to the
    animator.  Added 2026-10-04 with blendertk's rename-following reconcile.
    """

    def test_every_register_moves_to_the_new_key(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_key("old|location|0", 10.0, 1, "end")
        led.record_step("old|location|0", 10.0, "auto", "auto")
        self.assertTrue(led.rename_curve("old|location|0", "new|location|0"))
        self.assertEqual(led.key_records("new|location|0"), [(10.0, 1, "end")])
        self.assertEqual(led.step_times("new|location|0"), [10.0])
        self.assertEqual(led.key_records("old|location|0"), [])
        self.assertNotIn("old|location|0", led.curves)

    def test_claims_already_on_the_new_key_are_kept_without_duplicates(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_key("a", 10.0, 1, "end")
        led.record_key("b", 10.0, 2, "start")
        led.record_key("b", 20.0, 2, "end")
        led.rename_curve("a", "b")
        self.assertEqual(led.key_records("b"), [(10.0, 2, "start"), (20.0, 2, "end")])

    def test_an_unclaimed_or_same_name_rename_reports_false(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_key("a", 1.0, 0, "start")
        self.assertFalse(led.rename_curve("nothing", "b"))
        self.assertFalse(led.rename_curve("a", "a"))
        self.assertEqual(led.key_records("a"), [(1.0, 0, "start")])


class TestEditLedgerAuthored(unittest.TestCase):
    """The ``authored`` register: keys a behavior (a fade, a highlight) wrote.

    They are the manifest's to replace -- re-applying a behavior after its
    shot moved or its template changed takes its own keys out first -- and
    only theirs: a key on the same channel the ledger does not hold is the
    animator's.  They travel with every move (``remap`` / ``shift``) like the
    other claims, and a cut releases them with the key.
    """

    def _led(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_authored("door.opacity", 10.0, 3, "show", "door")
        led.record_authored("door.opacity", 25.0, 3, "show", "door")
        led.record_authored("door.opacity", 90.0, 3, "hide", "door")
        led.record_authored("lid.opacity", 10.0, 4, "show", "lid")
        return led

    def test_recorded_keys_are_owned_and_queryable(self):
        led = self._led()
        self.assertTrue(led.owns_authored("door.opacity", 25.0))
        self.assertFalse(led.owns_authored("door.opacity", 26.0))
        self.assertEqual(
            led.authored(owner=3, obj="door", behavior="show"),
            [("door.opacity", 10.0), ("door.opacity", 25.0)],
        )
        self.assertEqual(led.authored(owner=4), [("lid.opacity", 10.0)])
        self.assertFalse(
            led.record_authored("door.opacity", 25.0, 3, "show", "door")
        )

    def test_the_keys_in_a_span_are_listed_by_curve_with_their_behavior(self):
        """What one clip's retime holds still: each curve's behavior keys
        inside the span, in time order, whichever shot or object keyed them."""
        led = self._led()
        self.assertEqual(
            led.authored_in(10.0, 30.0),
            {
                "door.opacity": [(10.0, "show"), (25.0, "show")],
                "lid.opacity": [(10.0, "show")],
            },
        )
        self.assertEqual(led.authored_in(26.0, 89.0), {})

    def test_the_behavior_that_wrote_a_key_is_named(self):
        led = self._led()
        self.assertEqual(led.behavior_at("door.opacity", 25.0), "show")
        self.assertEqual(led.behavior_at("door.opacity", 26.0), "")
        self.assertEqual(led.behavior_at("no.curve", 25.0), "")

    def test_owns_any_covers_every_system_write_but_steps(self):
        led = self._led()
        led.record_key("door.tx", 1.0, 3, "start")
        led.record_step("door.tx", 5.0, "auto", "auto")
        self.assertTrue(led.owns_any("door.opacity", 90.0))
        self.assertTrue(led.owns_any("door.tx", 1.0))
        # A stepped tangent claims the key's TANGENT, not the key: the key
        # itself is still the animator's.
        self.assertFalse(led.owns_any("door.tx", 5.0))

    def test_claims_follow_moves_and_cuts(self):
        led = self._led()
        led.shift("door.opacity", 0.0, 30.0, 100.0)
        self.assertEqual(
            led.authored(owner=3, behavior="show"),
            [("door.opacity", 110.0), ("door.opacity", 125.0)],
        )
        led.remap("lid.opacity", [(10.0, 12.0)])
        self.assertTrue(led.owns_authored("lid.opacity", 12.0))
        self.assertEqual(led.release("door.opacity", 90.0), 1)
        self.assertEqual(led.authored(owner=3, behavior="hide"), [])

    def test_release_authored_and_disown(self):
        led = self._led()
        self.assertTrue(led.release_authored("lid.opacity", 10.0))
        self.assertEqual(led.authored(owner=4), [])
        self.assertEqual(led.disown_shot(3), 3)
        from pythontk.core_utils.engines.shots.shot_ledger import NO_OWNER

        self.assertEqual(len(led.authored(owner=NO_OWNER)), 3)

    def test_a_disowned_claim_passes_to_the_next_key_on_its_frame(self):
        """Bug: a claim whose shot was removed (disowned: its key stays)
        refused every later claim on its frame, so a shot keying that frame
        never owned its own key -- its re-apply left the key behind.
        Fixed: 2026-10-04
        """
        from pythontk.core_utils.engines.shots.shot_ledger import NO_OWNER

        led = self._led()
        led.disown_shot(3)
        self.assertTrue(
            led.record_authored("door.opacity", 10.0, 7, "show", "door", "new")
        )
        self.assertEqual(led.authored(owner=7), [("door.opacity", 10.0)])
        self.assertEqual(led.authored_stamps(7, "door", "show"), {"new"})
        self.assertEqual(len(led.authored(owner=NO_OWNER)), 2)
        # A claim a shot still owns stays its own.
        self.assertFalse(led.record_authored("lid.opacity", 10.0, 7, "show", "lid"))
        self.assertEqual(led.authored(owner=4), [("lid.opacity", 10.0)])

    def test_round_trips_and_tolerates_old_payloads(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = self._led()
        again = ShotEditLedger.from_dict(led.to_dict())
        self.assertEqual(again.authored(), led.authored())
        # A scene saved before the register existed loads with it empty.
        self.assertEqual(ShotEditLedger.from_dict({"keys": {}}).authored(), [])
        self.assertNotIn("authored", ShotEditLedger().to_dict())


class TestEditLedgerRelease(unittest.TestCase):
    """``ShotEditLedger.release`` drops EVERY claim a cut key held.

    A system cut takes the step claim and the sample claim with the key: a
    move remaps only the claims of keys it finds, so one left on the frame is
    inherited by whatever lands there next -- measured 2026-09-23, a gap
    collapse's merge cuts left 66 such claims on a production assembly.  The
    two halves were released by hand at every cut site of both sequencers.
    """

    def test_a_frame_drops_both_claims_and_only_there(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_key("c", 50.0, 0, "end")
        led.record_step("c", 50.0, "auto", "auto")
        led.record_key("c", 60.0, 1, "start")
        self.assertEqual(led.release("c", 50.0), 2)
        self.assertEqual(led.key_times("c"), [60.0])
        self.assertEqual(led.step_times("c"), [])
        self.assertEqual(led.release("c", 50.0), 0)

    def test_a_window_drops_every_claim_inside_it_ends_included(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        for t in (10.0, 20.0, 30.0, 40.0):
            led.record_key("c", t, 0, "start")
        led.record_step("c", 20.0, "auto", "auto")
        led.record_step("c", 45.0, "auto", "auto")
        self.assertEqual(led.release("c", 20.0, 40.0), 4)
        self.assertEqual(led.key_times("c"), [10.0])
        self.assertEqual(led.step_times("c"), [45.0])

    def test_owns_key_is_the_sample_twin_of_owns_step(self):
        """Whether a key is the system's decides whether it may be claimed
        where it lands (a carried pose stays the animator's when it was)."""
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_key("c", 50.0, 0, "end")
        self.assertTrue(led.owns_key("c", 50.0))
        self.assertFalse(led.owns_key("c", 60.0))
        self.assertFalse(led.owns_key("other", 50.0))
        led.release("c", 50.0)
        self.assertFalse(led.owns_key("c", 50.0))


class TestEditLedgerStepIdentity(unittest.TestCase):
    """A step claim knows the key it was made on (2026-10-10).

    A Graph Editor paste over the frame a gap hold claims replaces the key,
    and the claim stayed: the next shot edit that moved the seam "restored"
    the old interpolation onto the animator's pasted -- stepped -- key.
    """

    def _ledger(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_step("c", 40.0, "auto", "auto", 6.0)
        return led

    def test_the_claim_reads_without_being_released(self):
        led = self._ledger()
        self.assertEqual(led.claimed_step("c", 40.0), ("auto", "auto", 6.0))
        self.assertTrue(led.owns_step("c", 40.0), "reading must not release")
        self.assertIsNone(led.claimed_step("c", 41.0))

    def test_a_key_pasted_over_the_claim_is_not_the_stepped_key(self):
        """A Maya paste lands a FIXED in side, and the copied value."""
        led = self._ledger()
        claim = led.claimed_step("c", 40.0)
        self.assertFalse(led.is_same_key(claim, "fixed", 9.0))

    def test_a_re_posed_or_re_derived_key_is_still_the_stepped_key(self):
        led = self._ledger()
        claim = led.claimed_step("c", 40.0)
        self.assertTrue(led.is_same_key(claim, "auto", 7.5), "re-posed: same in side")
        self.assertTrue(led.is_same_key(claim, "fixed", 6.0), "neighbour insert")

    def test_a_claim_without_a_value_is_always_the_same_key(self):
        """A scene saved before values were kept behaves as it always did."""
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger.from_dict({"steps": {"c": [[40.0, "auto", "auto"]]}})
        claim = led.claimed_step("c", 40.0)
        self.assertEqual(claim, ("auto", "auto", None))
        self.assertTrue(led.is_same_key(claim, "fixed", 9.0))

    def test_the_value_survives_a_save(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger.from_dict(self._ledger().to_dict())
        self.assertEqual(led.claimed_step("c", 40.0), ("auto", "auto", 6.0))
        self.assertEqual(led.release_step("c", 40.0), ("auto", "auto"))


class TestEditLedgerFormat2(unittest.TestCase):
    """Ledger v2 (maintainer 2026-10-11): one versioned format, older ledgers
    loading as today.  A step claim carries the halves its hold touched --
    the key's IN half the hold froze and its OUT half before the step -- and
    knows its key by value + that in-half, not by the in side's type (a
    Blender paste copies the easing: BACKLOG 2026-10-10)."""

    def _ledger(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_step(
            "c", 40.0, "auto", "fixed", 6.0, in_half=[12.5, 1.0], out_half=[-3.0, 2.5]
        )
        return led

    def test_a_step_claim_keeps_its_halves_through_a_save(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        data = self._ledger().to_dict()
        self.assertEqual(data["version"], ShotEditLedger.FORMAT_VERSION)
        led = ShotEditLedger.from_dict(data)
        claim = led.claimed_step("c", 40.0)
        self.assertEqual(claim, ("auto", "fixed", 6.0), "unpacks as before")
        self.assertEqual((claim.in_half, claim.out_half), ([12.5, 1.0], [-3.0, 2.5]))
        self.assertEqual(led.source_version, ShotEditLedger.FORMAT_VERSION)

    def test_a_format_1_payload_loads_as_before(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger.from_dict({"steps": {"c": [[40.0, "auto", "auto", 6.0]]}})
        self.assertEqual(led.source_version, 1)
        claim = led.claimed_step("c", 40.0)
        self.assertEqual(claim, ("auto", "auto", 6.0))
        self.assertIsNone(claim.in_half)
        self.assertTrue(led.is_same_key(claim, "auto", 7.5), "the format-1 rule")

    def test_a_format_2_claim_knows_its_key_by_value_and_in_half(self):
        led = self._ledger()
        claim = led.claimed_step("c", 40.0)
        self.assertTrue(led.is_same_key(claim, "fixed", 6.0, in_half=[12.5, 1.0]))
        self.assertFalse(
            led.is_same_key(claim, "auto", 7.5, in_half=[12.5, 1.0]),
            "same in side, another value: a paste (the type says nothing)",
        )
        self.assertFalse(
            led.is_same_key(claim, "fixed", 6.0, in_half=[20.0, 1.0]),
            "same value, another slope: the animator's",
        )
        self.assertTrue(
            led.is_same_key(claim, "fixed", 6.0), "no half to compare: the value"
        )

    def test_an_empty_ledger_writes_nothing(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        self.assertEqual(ShotEditLedger().to_dict(), {})

    def test_a_new_clock_drops_the_halves(self):
        """The halves are slopes on the clock they were read on."""
        led = self._ledger()
        led.retime(1.0, offset=10.0)
        self.assertEqual(led.claimed_step("c", 50.0).in_half, [12.5, 1.0])
        led.retime(1.25)
        claim = led.claimed_step("c", 62.5)
        self.assertEqual(claim, ("auto", "fixed", 6.0))
        self.assertIsNone(claim.in_half)


class TestEditLedgerStays(unittest.TestCase):
    """A split's seam pin is claimed ``stays`` (BACKLOG 2026-10-07): when its
    bound moves it is disowned in place instead of following."""

    def test_the_mark_round_trips_and_older_claims_carry_none(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_key("c", 50.0, 0, "end", stays=True)
        led.record_key("c", 60.0, 1, "start")
        back = ShotEditLedger.from_dict(led.to_dict())
        self.assertTrue(back.key_stays("c", 50.0))
        self.assertFalse(back.key_stays("c", 60.0))
        self.assertEqual(back.key_records("c"), [(50.0, 0, "end"), (60.0, 1, "start")])
        self.assertEqual(
            led.to_dict()["keys"]["c"],
            [[50.0, 0, "end", True], [60.0, 1, "start"]],
            "an unmarked claim keeps its three-field record",
        )

    def test_the_mark_travels_with_its_key(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_key("c", 50.0, 0, "end", stays=True)
        led.remap("c", [(50.0, 55.0)])
        self.assertTrue(led.key_stays("c", 55.0))
        self.assertFalse(led.key_stays("c", 50.0))


class TestBoundaryLedger(unittest.TestCase):
    """The store-scoped boundary-snapshot ledger.

    Scene keys ride the DCC's undo queue; shot bounds live here, outside
    it.  One ledger per store (= per scene) is shared by every panel that
    mutates boundaries, so an undo after ANY panel's edit restores the
    right snapshot — per-controller stacks desynced from each other.
    """

    def _store(self):
        store = ShotStore()
        store.define_shot("A", 0, 50)
        store.define_shot("B", 60, 100)
        return store

    def test_the_edit_ledger_rides_the_restore_point(self):
        """Undo puts the claims back where the keys go back to; redo moves
        them forward again.  A claim left at the post-edit frame after an
        undo names an animator key as the system's sample."""
        store = self._store()
        store.edit_ledger.record_key("crv", 10.0, 0, "end")
        store.edit_ledger.record_step("crv", 10.0, "auto", "auto")
        store.push_boundary_snapshot()
        store.edit_ledger.remap("crv", [(10.0, 20.0)])
        store.edit_ledger.record_key("other", 5.0, 1, "start")
        self.assertTrue(store.restore_boundary_snapshot())
        self.assertEqual(store.edit_ledger.key_times("crv"), [10.0])
        self.assertEqual(store.edit_ledger.step_times("crv"), [10.0])
        self.assertEqual(store.edit_ledger.key_times("other"), [])
        self.assertTrue(store.redo_boundary_snapshot())
        self.assertEqual(store.edit_ledger.key_times("crv"), [20.0])
        self.assertEqual(store.edit_ledger.key_times("other"), [5.0])

    def test_restore_returns_the_pre_edit_bounds(self):
        store = self._store()
        store.push_boundary_snapshot()
        store.update_shot(0, start=10, end=70)
        self.assertTrue(store.restore_boundary_snapshot())
        self.assertEqual(
            (store.shot_by_id(0).start, store.shot_by_id(0).end), (0.0, 50.0)
        )

    def test_restore_removes_shots_created_after_the_snapshot(self):
        """Undo of an insert must not leave a phantom overlapping shot."""
        store = self._store()
        store.push_boundary_snapshot()
        store.update_shot(1, start=180, end=220)  # the ripple
        store.define_shot("Inserted", 60, 170)  # the insert
        store.restore_boundary_snapshot()
        self.assertIsNone(store.shot_by_name("Inserted"))
        self.assertEqual(
            (store.shot_by_id(1).start, store.shot_by_id(1).end), (60.0, 100.0)
        )

    def test_redo_reapplies_what_undo_stepped_back_from(self):
        """Without the redo side, a DCC redo re-applies the scene keys while
        the bounds stay restored — the keys-outside-their-shot state."""
        store = self._store()
        store.push_boundary_snapshot()
        store.update_shot(0, start=0, end=80)
        store.update_shot(1, start=90, end=130)
        store.restore_boundary_snapshot()
        self.assertEqual(store.shot_by_id(0).end, 50.0)
        self.assertTrue(store.redo_boundary_snapshot())
        self.assertEqual(store.shot_by_id(0).end, 80.0)
        self.assertEqual(store.shot_by_id(1).start, 90.0)
        # And undo works again after the redo.
        self.assertTrue(store.restore_boundary_snapshot())
        self.assertEqual(store.shot_by_id(0).end, 50.0)

    def test_a_new_edit_invalidates_the_redo_branch(self):
        store = self._store()
        store.push_boundary_snapshot()
        store.update_shot(0, end=80)
        store.restore_boundary_snapshot()
        store.push_boundary_snapshot()  # a NEW edit begins
        store.update_shot(0, end=95)
        self.assertFalse(
            store.redo_boundary_snapshot(),
            "a new edit must clear the redo branch, mirroring every undo queue",
        )
        self.assertEqual(store.shot_by_id(0).end, 95.0, "and leave the edit intact")

    def test_discard_drops_a_noop_restore_point(self):
        store = self._store()
        store.push_boundary_snapshot()
        store.discard_boundary_snapshot()  # the edit turned out to be a no-op
        self.assertFalse(store.restore_boundary_snapshot())

    def test_restore_on_empty_ledger_is_a_safe_noop(self):
        store = self._store()
        self.assertFalse(store.restore_boundary_snapshot())
        self.assertFalse(store.redo_boundary_snapshot())

    def test_ledger_is_capped(self):
        store = self._store()
        for _ in range(store._BOUNDARY_LEDGER_CAP + 10):
            store.push_boundary_snapshot()
        self.assertEqual(len(store._boundary_undo), store._BOUNDARY_LEDGER_CAP)

    def test_clear_drops_both_sides(self):
        store = self._store()
        store.push_boundary_snapshot()
        store.update_shot(0, end=80)
        store.restore_boundary_snapshot()
        store.push_boundary_snapshot()
        store.clear_boundary_snapshots()
        self.assertFalse(store._boundary_undo)
        self.assertFalse(store._boundary_redo)

    def test_restore_recreates_shots_deleted_after_the_snapshot(self):
        """Undo of a delete: the keys were never deleted with the store
        record, so re-creating it from the snapshot is a faithful restore
        — full identity included, not just bounds."""
        store = self._store()
        store.update_shot(
            0, name="Hero", description="the money shot", objects=["cubeA"]
        )
        store.shot_by_id(0).metadata["camera"] = "cam1"
        store.push_boundary_snapshot()
        store.remove_shot(0)
        self.assertIsNone(store.shot_by_id(0))
        store.restore_boundary_snapshot()
        shot = store.shot_by_id(0)
        self.assertIsNotNone(shot, "the deleted shot must be re-created")
        self.assertEqual(
            (shot.name, shot.description, shot.objects, shot.metadata),
            ("Hero", "the money shot", ["cubeA"], {"camera": "cam1"}),
            "with its FULL identity, not just bounds",
        )

    def test_redo_of_an_insert_recreates_the_inserted_shot(self):
        """Redo re-applies the scene keys (the ripple); without membership
        re-creation the inserted shot's record stayed gone while the keys
        moved — the asymmetric half of the phantom-shot fix."""
        store = self._store()
        store.push_boundary_snapshot()
        store.update_shot(1, start=180, end=220)  # the ripple
        inserted = store.define_shot("Inserted", 60, 170)
        store.restore_boundary_snapshot()  # undo removes it
        self.assertIsNone(store.shot_by_id(inserted.shot_id))
        store.redo_boundary_snapshot()
        again = store.shot_by_id(inserted.shot_id)
        self.assertIsNotNone(again, "redo must bring the inserted shot back")
        self.assertEqual(
            (again.name, again.start, again.end), ("Inserted", 60.0, 170.0)
        )
        self.assertEqual(
            (store.shot_by_id(1).start, store.shot_by_id(1).end), (180.0, 220.0)
        )

    def test_snapshot_includes_objects(self):
        store = self._store()
        store.update_shot(0, objects=["cubeA"])
        store.push_boundary_snapshot()
        store.update_shot(0, objects=["cubeA", "cubeB"])
        store.restore_boundary_snapshot()
        self.assertEqual(store.shot_by_id(0).objects, ["cubeA"])

    def test_undo_and_redo_carry_the_active_shot(self):
        """Undoing a new shot returns to the shot that was active before it,
        and redo makes the new one active again.  Reported 2026-10-07: an
        undone new shot left the store's active id naming a removed shot."""
        store = self._store()
        store.set_active_shot(1)
        store.push_boundary_snapshot()
        new = store.define_shot("C", 110, 150)
        store.set_active_shot(new.shot_id)
        store.restore_boundary_snapshot()
        self.assertEqual(store.active_shot_id, 1)
        store.redo_boundary_snapshot()
        self.assertEqual(store.active_shot_id, new.shot_id)

    def test_changed_since_snapshot(self):
        """What a DCC's scene_edit asks to know an edit changed the records."""
        store = self._store()
        self.assertFalse(store.changed_since_snapshot(), "no restore point yet")
        store.push_boundary_snapshot()
        self.assertFalse(store.changed_since_snapshot())
        store.update_shot(0, end=40)
        self.assertTrue(store.changed_since_snapshot())

    def test_removing_the_active_shot_clears_it(self):
        """An active id naming no shot is a dangling reference every reader
        has to guard; the removal drops it, and says so."""
        store = self._store()
        store.set_active_shot(1)
        seen = []
        store.add_listener(seen.append)
        store.remove_shot(1)
        self.assertIsNone(store.active_shot_id)
        self.assertIn("ActiveShotChanged", [type(e).__name__ for e in seen])
        store.set_active_shot(0)
        store.remove_shot(1)  # not the active one: left alone
        self.assertEqual(store.active_shot_id, 0)


class TestShotsEdited(unittest.TestCase):
    """``scene_edit`` says when an edit changed the shot records -- the one
    event a panel follows for every edit made anywhere, including the many
    that change bounds by hand and announce nothing else (2026-10-07: "the
    manifest doesn't refresh properly on many actions")."""

    def setUp(self):
        self.store = ShotStore()
        self.events = []
        self.store.add_listener(self.events.append)
        self.shot = self.store.define_shot("S0", 0, 50)
        self.events.clear()

    def _edited(self):
        return [e for e in self.events if isinstance(e, shot_model.ShotsEdited)]

    def test_an_edit_that_changed_the_records_is_announced(self):
        with self.store.scene_edit("trim"):
            self.shot.end = 40.0  # as the engine's bound edits write it
            self.store.mark_dirty()
        (event,) = self._edited()
        self.assertEqual(event.label, "trim")

    def test_an_edit_that_changed_nothing_is_not(self):
        with self.store.scene_edit("noop"):
            pass
        self.assertEqual(self._edited(), [])

    def test_an_active_shot_change_names_the_one_it_replaced(self):
        other = self.store.define_shot("S1", 60, 90)
        self.store.set_active_shot(self.shot.shot_id)
        self.store.set_active_shot(other.shot_id)
        changes = [
            (e.shot_id, e.previous)
            for e in self.events
            if isinstance(e, shot_model.ActiveShotChanged)
        ]
        self.assertEqual(
            changes, [(self.shot.shot_id, None), (other.shot_id, self.shot.shot_id)]
        )

    def test_a_failed_edit_is_not(self):
        with self.assertRaises(RuntimeError):
            with self.store.scene_edit("boom"):
                self.shot.end = 40.0
                raise RuntimeError("refused")
        self.assertEqual(self._edited(), [])


class TestARefusedEdit(unittest.TestCase):
    """``scene_edit(on_refusal=)``: an edit the planner refuses
    (:class:`ShotBoundaryConflict`) is answered, not raised -- the one bracket
    every panel's refusable edit runs in, where each used to catch it by hand
    and the copies drifted (one dropped the restore point, one reported before
    the redraw that overwrote the notice, the gap drags caught nothing)."""

    CONFLICT = [("ctlA_translateX", 20.0, [0.0, 5.0])]

    def setUp(self):
        self.host = _FakeHost()
        self.store = ShotStore(host=self.host)
        self.shot = self.store.define_shot("A", 0, 10)
        self.events = []
        self.store.add_listener(self.events.append)
        self.refusals = []

    def _refuse(self, write=False):
        if write:  # a staged edit: one stage wrote before a later one refused
            self.store.update_shot(self.shot.shot_id, end=20)
        raise ShotBoundaryConflict(self.CONFLICT)

    def test_a_refusal_is_handed_over_not_raised(self):
        with self.store.scene_edit("Gap", on_refusal=self.refusals.append) as edit:
            self._refuse()
        self.assertEqual(len(self.refusals), 1)
        self.assertIsInstance(self.refusals[0], ShotBoundaryConflict)
        self.assertIs(edit.refused, self.refusals[0], "the handle carries it")
        self.assertIn("ctlA_translateX", str(edit.refused), "it names the curves")

    def test_without_on_refusal_it_still_raises(self):
        with self.assertRaises(ShotBoundaryConflict):
            with self.store.scene_edit("Gap"):
                self._refuse()

    def test_an_unrelated_error_still_raises(self):
        with self.assertRaises(ValueError):
            with self.store.scene_edit("Gap", on_refusal=self.refusals.append):
                raise ValueError("unrelated")
        self.assertEqual(self.refusals, [])

    def test_an_edit_that_ran_was_not_refused(self):
        with self.store.scene_edit("Grow", on_refusal=self.refusals.append) as edit:
            self.store.update_shot(self.shot.shot_id, end=20)
        self.assertIsNone(edit.refused)
        self.assertEqual(self.refusals, [])

    def test_a_refusal_before_any_write_changes_nothing_and_says_nothing(self):
        with self.store.scene_edit("Gap", on_refusal=self.refusals.append):
            self._refuse()
        self.assertEqual((self.shot.start, self.shot.end), (0.0, 10.0))
        self.assertFalse(self.store.has_boundary_snapshot(), "no dead restore point")
        self.assertFalse(
            [e for e in self.events if isinstance(e, shot_model.ShotsEdited)]
        )

    def test_a_refusal_after_a_write_keeps_the_point_that_undoes_it(self):
        """The host is told the records changed, so its queue gets the step
        that undoes them.  Bug (2026-12-25): only a body that did not raise
        said so; in Maya, Ctrl+Z after the refusal took back the edit before
        it and the shots stayed as the refusal had left them."""
        with self.store.scene_edit("Gap", on_refusal=self.refusals.append):
            self._refuse(write=True)
        self.assertEqual(self.store.peek_boundary_tag(), (True, "Gap"))
        self.store.restore_boundary_snapshot()
        self.assertEqual(self.shot.end, 10.0, "an undo puts the stage back")

    def test_the_answer_comes_once_the_step_has_closed(self):
        """A panel redraws in ``on_refusal``: it must see the step closed and
        its restore point settled, never the edit half-way."""
        seen = []

        def answer(exc):
            seen.append((self.store.peek_boundary_tag(), self.shot.end))

        with self.store.scene_edit("Gap", on_refusal=answer):
            self._refuse(write=True)
        self.assertEqual(seen, [((True, "Gap"), 20.0)], "tagged: the step closed")

    def test_one_that_changed_the_records_is_still_not_announced(self):
        with self.store.scene_edit("Gap", on_refusal=self.refusals.append):
            self._refuse(write=True)
        self.assertFalse(
            [e for e in self.events if isinstance(e, shot_model.ShotsEdited)]
        )


class TestARestoreKeepsTheOrder(unittest.TestCase):
    """Two shots on one frame are listed in the order the store holds them."""

    def test_an_undone_delete_puts_the_shot_back_where_it_stood(self):
        """Bug (2026-12-25): it came back last, so of two shots that start on
        one frame the undone one changed places with the other."""
        store = ShotStore()
        first = store.define_shot("A", 0, 10)
        store.define_shot("B", 0, 20)
        store.push_boundary_snapshot()
        store.remove_shot(first.shot_id)
        store.restore_boundary_snapshot()
        self.assertEqual([s.name for s in store.sorted_shots()], ["A", "B"])


class TestToolMarkers(unittest.TestCase):
    """A tool's timeline markers (the manifest's marked behaviors): tagged
    with their owner, written through ``set_markers`` (which tells the
    sequencer), and undone with the edit that placed them -- a hand's markers
    are never part of a restore point."""

    MARK = {"time": 10.0, "note": "Fade In: door", "data": {"owner": "tool"}}
    HAND = {"time": 20.0, "note": "the animator's"}

    def setUp(self):
        self.store = ShotStore()
        self.events = []
        self.store.add_listener(self.events.append)

    def _changed(self):
        return [e for e in self.events if isinstance(e, shot_model.MarkersChanged)]

    def test_owner(self):
        self.assertEqual(ShotStore.marker_owner(self.MARK), "tool")
        self.assertEqual(ShotStore.marker_owner(self.HAND), "")
        self.assertEqual(ShotStore.marker_owner({"data": None}), "")

    def test_set_markers_announces_a_change_only(self):
        self.assertTrue(self.store.set_markers([self.MARK]))
        self.assertFalse(self.store.set_markers([dict(self.MARK)]))
        self.assertEqual(len(self._changed()), 1)
        self.assertIsNot(self.store.markers[0], self.MARK, "copied in")

    def test_undo_takes_out_a_tools_markers_and_keeps_a_hands(self):
        with self.store.scene_edit("build"):
            self.store.set_markers([self.MARK])
        self.store.markers.append(dict(self.HAND))  # placed after, by hand
        self.events.clear()
        self.assertTrue(self.store.restore_boundary_snapshot())
        self.assertEqual(self.store.markers, [self.HAND])
        # One redraw, with the shots: the markers' change rides the batch.
        self.assertEqual(self._changed(), [])
        self.assertEqual([type(e) for e in self.events], [shot_model.BatchComplete])
        self.assertTrue(self.store.redo_boundary_snapshot())
        self.assertEqual(self.store.markers, [self.HAND, self.MARK])

    def test_a_marker_only_edit_is_an_edit(self):
        with self.store.scene_edit("build"):
            self.store.set_markers([self.MARK])
        self.assertEqual(
            [e.label for e in self.events if isinstance(e, shot_model.ShotsEdited)],
            ["build"],
        )


class TestSystemMembers(unittest.TestCase):
    """``add_system_members``: members the shot system adds on its own are
    tagged (``SYSTEM_MEMBERS``) so a tool comparing a shot with what it made
    reads past them (BACKLOG 2026-10-10)."""

    def setUp(self):
        self.store = ShotStore()
        self.shot = self.store.define_shot("A", 0, 50, objects=["|grp|door"])

    def test_adds_tags_and_keeps_every_member(self):
        added = self.store.add_system_members(
            self.shot.shot_id, ["|rig|cube", "|grp|door"]
        )
        self.assertEqual(added, ["|rig|cube"])
        self.assertEqual(self.shot.objects, ["|grp|door", "|rig|cube"])
        self.assertEqual(self.shot.metadata[ShotStore.SYSTEM_MEMBERS], ["cube"])
        self.assertEqual(self.store.system_members(self.shot), {"cube"})

    def test_nothing_new_changes_nothing(self):
        events = []
        self.store.add_listener(events.append)
        self.assertEqual(
            self.store.add_system_members(self.shot.shot_id, ["|grp|door"]), []
        )
        self.assertEqual(events, [])
        self.assertNotIn(ShotStore.SYSTEM_MEMBERS, self.shot.metadata)

    def test_a_member_that_leaves_takes_its_tag(self):
        self.store.add_system_members(self.shot.shot_id, ["|rig|cube"])
        self.store.update_shot(self.shot.shot_id, objects=["|grp|door"])
        self.assertNotIn(ShotStore.SYSTEM_MEMBERS, self.shot.metadata)
        self.store.update_shot(self.shot.shot_id, objects=["|grp|door", "|rig|cube"])
        self.assertEqual(self.store.system_members(self.shot), set())

    def test_the_tag_rides_the_restore_point(self):
        self.store.push_boundary_snapshot()
        self.store.add_system_members(self.shot.shot_id, ["|rig|cube"])
        self.store.restore_boundary_snapshot()
        self.assertEqual(self.shot.objects, ["|grp|door"])
        self.assertNotIn(ShotStore.SYSTEM_MEMBERS, self.shot.metadata)
        self.store.redo_boundary_snapshot()
        self.assertEqual(self.store.system_members(self.shot), {"cube"})


class TestBoundaryLedgerTags(unittest.TestCase):
    """Restore points carry an opaque DCC tag.

    A restore point and the DCC undo step that accompanies it are two
    different stacks and do NOT always come in pairs — an edit that moved
    only BOUNDS records nothing natively.  The store keeps whatever marker
    the DCC layer hands it so that layer can tell the cases apart.
    """

    def _store(self):
        store = ShotStore()
        store.define_shot("A", 0, 50)
        store.define_shot("B", 60, 100)
        return store

    def test_untagged_push_peeks_none(self):
        store = self._store()
        store.push_boundary_snapshot()
        self.assertIsNone(store.peek_boundary_tag())
        self.assertTrue(store.has_boundary_snapshot())

    def test_peek_is_none_when_empty_and_has_is_false(self):
        store = self._store()
        self.assertIsNone(store.peek_boundary_tag())
        self.assertFalse(store.has_boundary_snapshot())
        self.assertFalse(store.has_boundary_snapshot(redo=True))

    def test_tag_stamps_the_newest_restore_point(self):
        store = self._store()
        store.push_boundary_snapshot()
        self.assertTrue(store.tag_boundary_snapshot((False, "other_op")))
        self.assertEqual(store.peek_boundary_tag(), (False, "other_op"))

    def test_tagging_an_empty_ledger_reports_failure(self):
        self.assertFalse(self._store().tag_boundary_snapshot((True, "x")))

    def test_tag_only_touches_the_top_entry(self):
        store = self._store()
        store.push_boundary_snapshot(tag=(True, "first"))
        store.push_boundary_snapshot()
        store.tag_boundary_snapshot((False, "second"))
        self.assertEqual(store.peek_boundary_tag(), (False, "second"))
        store.restore_boundary_snapshot()
        self.assertEqual(store.peek_boundary_tag(), (True, "first"))

    def test_tag_rides_across_to_the_redo_side(self):
        """Redoing an edit re-applies the same DCC step (or, unpaired, none)."""
        store = self._store()
        store.push_boundary_snapshot(tag=(False, "bounds_only"))
        store.update_shot(0, end=70)
        store.restore_boundary_snapshot()
        self.assertEqual(store.peek_boundary_tag(redo=True), (False, "bounds_only"))
        self.assertTrue(store.has_boundary_snapshot(redo=True))
        store.redo_boundary_snapshot()
        self.assertEqual(store.peek_boundary_tag(), (False, "bounds_only"))

    def test_tagged_entries_still_restore_bounds(self):
        store = self._store()
        store.push_boundary_snapshot(tag=(True, "chunk_1"))
        store.update_shot(0, start=10, end=70)
        self.assertTrue(store.restore_boundary_snapshot())
        self.assertEqual(
            (store.shot_by_id(0).start, store.shot_by_id(0).end), (0.0, 50.0)
        )


class TestOrderedPhaseOverwrites(unittest.TestCase):
    """Phase 1 must let keys pass their neighbors.

    Its topological order only orders the moves the PLAN contains.  A shared
    curve can carry keys no shot owns (keys inside a shot that does not list
    that object); those never move, and a clamping "move" semantic collapses
    the traveling key onto the first one it meets — landing it at the wrong
    frame, duplicated.  Reproduced on a real production scene.
    """

    def test_ordered_moves_pass_over(self):
        store = ShotStore()
        store.define_shot("A", 0, 50, objects=["obj"])
        store.define_shot("B", 60, 100, objects=["obj"])
        calls = []

        def move_keys(objects, lo, hi, delta, over=False, **window):
            calls.append(over)

        ShotApply.apply(
            ShotPlanner.plan_respace(store, gap=20, start_frame=0),
            store,
            move_keys=move_keys,
        )
        self.assertTrue(calls, "the plan must have moved something")
        self.assertTrue(
            all(calls), "every phase must pass over=True (see the MoveKeys protocol)"
        )


class TestDiscardRestoresTheRedoBranch(unittest.TestCase):
    """``discard_boundary_snapshot`` is the inverse of the push before it.

    A push clears the redo branch, which is right for a real edit.  But
    several paths push UP FRONT and only then discover the edit was a no-op
    (a drag that scaled nothing, a trim with zero delta, a delete whose every
    cutKey failed on a locked attr) — and those were costing the user their
    redo branch with nothing on screen to explain it.
    """

    def _store_with_redo(self):
        store = ShotStore()
        store.define_shot("A", 0, 50)
        store.define_shot("B", 60, 100)
        store.push_boundary_snapshot(tag=(False, "edit"))
        store.update_shot(0, end=40)
        store.restore_boundary_snapshot()  # -> a redo branch now exists
        return store

    def test_a_no_op_edit_keeps_the_redo_branch(self):
        store = self._store_with_redo()
        store.push_boundary_snapshot(tag=(False, "noop"))
        store.discard_boundary_snapshot()
        self.assertTrue(store.has_boundary_snapshot(redo=True))
        self.assertEqual(store.peek_boundary_tag(redo=True), (False, "edit"))

    def test_the_restored_redo_branch_still_applies(self):
        store = self._store_with_redo()
        store.push_boundary_snapshot()
        store.discard_boundary_snapshot()
        self.assertTrue(store.redo_boundary_snapshot())
        self.assertEqual(store.shot_by_id(0).end, 40.0)

    def test_a_real_edit_still_invalidates_the_redo_branch(self):
        store = self._store_with_redo()
        store.push_boundary_snapshot(tag=(True, "real"))
        store.update_shot(1, end=90)
        self.assertFalse(store.has_boundary_snapshot(redo=True))

    def test_discard_still_drops_the_undo_entry(self):
        store = self._store_with_redo()
        depth = len(store._boundary_undo)
        store.push_boundary_snapshot()
        store.discard_boundary_snapshot()
        self.assertEqual(len(store._boundary_undo), depth)

    def test_a_second_discard_cannot_resurrect_a_consumed_branch(self):
        """The stash is a single slot; consuming the redo branch clears it."""
        store = self._store_with_redo()
        store.redo_boundary_snapshot()  # consumes the branch
        store.push_boundary_snapshot()
        store.discard_boundary_snapshot()
        self.assertFalse(store.has_boundary_snapshot(redo=True))

    def test_discard_on_an_empty_ledger_is_harmless(self):
        store = ShotStore()
        store.define_shot("A", 0, 50)
        self.assertFalse(store.discard_boundary_snapshot())
        self.assertFalse(store.has_boundary_snapshot())
        self.assertFalse(store.has_boundary_snapshot(redo=True))

    def test_a_second_discard_drops_nothing(self):
        """One discard per push (BACKLOG 2026-10-05, maintainer 2026-10-10).

        mayatk's ``scene_edit`` drops the point of an edit that changed
        nothing, and the caller then discards "its" no-op point as before: a
        second pop took the restore point of the edit BEFORE it, so undoing
        that edit left its shot state behind."""
        store = ShotStore()
        store.define_shot("A", 0, 50)
        store.push_boundary_snapshot(tag=(True, "real"))
        store.update_shot(0, end=40)
        store.push_boundary_snapshot(tag=(False, "noop"))
        self.assertTrue(store.discard_boundary_snapshot())
        self.assertFalse(store.discard_boundary_snapshot())
        self.assertEqual(store.peek_boundary_tag(), (True, "real"))
        self.assertTrue(store.restore_boundary_snapshot())
        self.assertEqual(store.shot_by_id(0).end, 50.0)

    def test_no_discard_after_the_point_was_applied(self):
        store = ShotStore()
        store.define_shot("A", 0, 50)
        store.push_boundary_snapshot()
        store.update_shot(0, end=40)
        store.push_boundary_snapshot()
        store.update_shot(0, end=30)
        store.restore_boundary_snapshot()
        self.assertFalse(store.discard_boundary_snapshot())
        self.assertEqual(len(store._boundary_undo), 1)

    def test_a_capped_push_is_still_discardable_once(self):
        """At the ledger cap a push drops the OLDEST point, so a depth count
        cannot tell a discardable push from a spent one; the per-push token
        can."""
        store = ShotStore()
        store.define_shot("A", 0, 50)
        for _ in range(store._BOUNDARY_LEDGER_CAP):
            store.push_boundary_snapshot()
        store.push_boundary_snapshot(tag="newest")
        self.assertTrue(store.discard_boundary_snapshot())
        self.assertFalse(store.discard_boundary_snapshot())
        self.assertEqual(len(store._boundary_undo), store._BOUNDARY_LEDGER_CAP - 1)


class _QueueHost(shot_model.PureShotsHost):
    """A host whose "native queue" is a list of markers, as a DCC's is a
    chunk name (mayatk) or an edit serial (blendertk): ``undone`` names the
    step the last undo moved, which crosses the point tagged with it."""

    def __init__(self):
        self.undone = None
        self.installs = 0
        self.removals = 0

    def step_crossed(self, marker, redo):
        return marker is None or marker == self.undone

    def install_undo_sync(self, on_step):
        self.installs += 1

    def remove_undo_sync(self, on_step):
        self.removals += 1


class TestFollowNativeStep(unittest.TestCase):
    """The STORE follows the DCC's undo (BACKLOG 2026-10-05 / 2026-10-07):
    with only a Sequencer listening, an edit made with no Sequencer this
    session was undone in its keys and kept in its shots and claims."""

    def setUp(self):
        saved_host = ShotStore._host, ShotStore._host_source
        ShotStore.clear_active()
        self.host = _QueueHost()
        ShotStore.set_host(self.host)
        self.store = ShotStore()
        self.store.define_shot("A", 0, 50)
        self.heard = []
        ShotStore.add_native_step_listener(self.heard.append)
        self.addCleanup(ShotStore.remove_native_step_listener, self.heard.append)

        def restore():
            ShotStore.clear_active()
            ShotStore._host, ShotStore._host_source = saved_host

        self.addCleanup(restore)

    def _edit(self, marker, end):
        self.store.push_boundary_snapshot(tag=(True, marker))
        self.store.update_shot(0, end=end)

    def test_the_active_store_follows_an_undo_of_its_own_edit(self):
        ShotStore.set_active(self.store)
        self._edit("chunk_1", 40)
        self.host.undone = "chunk_1"
        ShotStore._on_native_step()
        self.assertEqual(self.store.shot_by_id(0).end, 50.0)
        self.assertEqual(
            [(e.redo, e.applied) for e in self.heard], [(False, 1)], self.heard
        )
        ShotStore._on_native_step(redo=True)
        self.assertEqual(self.store.shot_by_id(0).end, 40.0)
        self.assertEqual(self.heard[-1].applied, 1)

    def test_somebody_elses_undo_applies_nothing_and_is_still_heard(self):
        ShotStore.set_active(self.store)
        self._edit("chunk_1", 40)
        self.host.undone = "unrelated"
        ShotStore._on_native_step()
        self.assertEqual(self.store.shot_by_id(0).end, 40.0)
        self.assertEqual([e.applied for e in self.heard], [0])

    def test_a_jump_applies_every_point_it_crossed_newest_first(self):
        class Jump(_QueueHost):
            def step_crossed(self, marker, redo):
                return True

        store = ShotStore(host=Jump())
        store.define_shot("A", 0, 50)
        for end in (40, 30):
            store.push_boundary_snapshot(tag=(True, end))
            store.update_shot(0, end=end)
        self.assertEqual(store.follow_native_step(), 2)
        self.assertEqual(store.shot_by_id(0).end, 50.0)
        self.assertEqual(store.follow_native_step(redo=True), 2)
        self.assertEqual(store.shot_by_id(0).end, 30.0)

    def test_held_sync_follows_nothing(self):
        ShotStore.set_active(self.store)
        self._edit("chunk_1", 40)
        self.host.undone = "chunk_1"
        with ShotStore.native_undo_sync_held():
            ShotStore._on_native_step()
        self.assertEqual(self.store.shot_by_id(0).end, 40.0)
        self.assertEqual(self.heard, [])

    def test_no_active_store_applies_nothing(self):
        self._edit("chunk_1", 40)
        self.host.undone = "chunk_1"
        ShotStore._on_native_step()  # self.store was never made active
        self.assertEqual(self.store.shot_by_id(0).end, 40.0)
        self.assertEqual([e.applied for e in self.heard], [0])

    def test_events_raised_while_following_say_so(self):
        ShotStore.set_active(self.store)
        self._edit("chunk_1", 40)
        self.host.undone = "chunk_1"
        during = []
        self.store.add_listener(
            lambda e: during.append(
                (type(e).__name__, self.store.following_native_step)
            )
        )
        ShotStore._on_native_step()
        self.assertEqual(during, [("BatchComplete", True)])
        self.assertFalse(self.store.following_native_step)

    def test_active_and_set_active_install_and_clear_active_removes(self):
        ShotStore.set_active(self.store)
        ShotStore.active()
        self.assertEqual(self.host.installs, 2)
        ShotStore.clear_active()
        self.assertEqual(self.host.removals, 1)

    def test_the_pure_store_follows_nothing(self):
        store = ShotStore(host=shot_model.PureShotsHost())
        store.define_shot("A", 0, 50)
        store.push_boundary_snapshot()
        store.update_shot(0, end=40)
        self.assertEqual(store.follow_native_step(), 0)
        self.assertEqual(store.shot_by_id(0).end, 40.0)


class TestFencepostEnvelope(unittest.TestCase):
    """Contiguous shots share one sample; the preceding shot owns it.

    A shot spans the samples ``start..end``, so at gap 0 shot N's closing
    sample and shot N+1's opening sample are the same frame number.  The
    envelope's two closure flags decide it once, for every consumer, and
    the result must PARTITION: never both shots, never neither.
    """

    def _shots(self, *pairs):
        return [
            ShotBlock(i, chr(65 + i), lo, hi, []) for i, (lo, hi) in enumerate(pairs)
        ]

    def test_contiguous_shots_close_the_upper_bound_and_open_the_lower(self):
        shots = self._shots((0, 40), (40, 80), (80, 120))
        self.assertEqual(ShotPlanner.envelope_for(shots, 0), (0, 40, False, True))
        self.assertEqual(ShotPlanner.envelope_for(shots, 1), (40, 80, True, True))
        env = ShotPlanner.envelope_for(shots, 2)
        self.assertEqual(env[0], 80)
        self.assertTrue(env[2], "the last shot still declines its opening sample")
        self.assertFalse(env[3], "and its unbounded end closes nothing")

    def test_a_gapped_boundary_keeps_the_plain_half_open_window(self):
        shots = self._shots((0, 40), (50, 90))
        self.assertEqual(ShotPlanner.envelope_for(shots, 0), (0, 50, False, False))
        self.assertEqual(ShotPlanner.envelope_for(shots, 1)[:3], (50, 1.0e9, False))

    def test_every_shared_sample_belongs_to_exactly_one_shot(self):
        shots = self._shots((0, 40), (40, 80), (80, 120))

        def owners(t):
            return [
                s.name
                for i, s in enumerate(shots)
                if ShotPlanner.in_window(t, *ShotPlanner.envelope_for(shots, i))
            ]

        self.assertEqual(owners(40.0), ["A"], "shared sample -> preceding shot")
        self.assertEqual(owners(80.0), ["B"])
        self.assertEqual(owners(0.0), ["A"], "the very first sample still lands")
        for t in (0.5, 39.5, 40.5, 79.5, 119.0):
            self.assertEqual(len(owners(t)), 1, f"frame {t} must have one owner")

    def test_trailing_gap_content_still_travels_with_the_preceding_shot(self):
        shots = self._shots((0, 40), (50, 90))
        self.assertTrue(
            ShotPlanner.in_window(45.0, *ShotPlanner.envelope_for(shots, 0)),
            "a fade tail in the gap belongs to the shot it trails",
        )
        self.assertFalse(
            ShotPlanner.in_window(45.0, *ShotPlanner.envelope_for(shots, 1))
        )


class TestBoundarySplits(unittest.TestCase):
    """Opening a gap pulls a shared sample apart; the following shot needs a copy."""

    def _store(self, *pairs):
        st = ShotStore()
        st.shots = [
            ShotBlock(i, chr(65 + i), lo, hi, []) for i, (lo, hi) in enumerate(pairs)
        ]
        return st

    def test_a_respace_that_opens_a_gap_reports_the_following_shot(self):
        st = self._store((0, 40), (40, 80))
        plan = ShotPlanner.plan_respace(st, gap=10, start_frame=0)
        self.assertEqual(ShotPlanner.boundary_splits(st, plan), [(0, 1, 40.0, 50.0)])

    def test_a_respace_that_keeps_the_gap_at_zero_reports_nothing(self):
        st = self._store((0, 40), (40, 80))
        plan = ShotPlanner.plan_respace(st, gap=0, start_frame=0)
        self.assertEqual(ShotPlanner.boundary_splits(st, plan), [])

    def test_an_already_gapped_boundary_is_not_a_split(self):
        st = self._store((0, 40), (50, 90))
        plan = ShotPlanner.plan_respace(st, gap=20, start_frame=0)
        self.assertEqual(ShotPlanner.boundary_splits(st, plan), [])

    def test_a_shot_absent_from_the_plan_counts_as_stationary(self):
        """Only the following shot moves: the boundary still splits."""
        st = self._store((0, 40), (40, 80))
        plan = ShotPlanner.plan_ripple_downstream(st, 0, 40.0, 15.0)
        self.assertNotIn(0, plan.moves, "the pivot is excluded by construction")
        self.assertEqual(ShotPlanner.boundary_splits(st, plan), [(0, 1, 40.0, 55.0)])

    def test_a_reorder_parts_a_pair_too(self):
        """Bug (2026-12-26): the following shot laid before the preceding one
        opens no gap after it, so no split was reported, and the shot lost the
        opening pose keyed on the seam."""
        st = self._store((0, 40), (40, 80), (80, 120))
        plan = ShotPlanner.plan_order(st, [1, 0, 2], 10)
        self.assertEqual(
            ShotPlanner.boundary_splits(st, plan),
            [(0, 1, 40.0, 0.0), (1, 2, 80.0, 100.0)],
        )

    def test_a_shot_laid_flush_after_another_has_that_ones_closing_pose(self):
        st = self._store((0, 40), (40, 80), (80, 120))
        plan = ShotPlanner.plan_order(st, [2, 1, 0], 0)
        self.assertEqual(ShotPlanner.boundary_splits(st, plan), [(1, 2, 80.0, 0.0)])

    def test_a_pending_bound_closes_a_transient_split(self):
        """BACKLOG 2026-10-07: Move to Shot ripples the neighbor BEFORE it
        writes its own grown bound, so the plan alone opens 40 -> 45 for a
        moment.  The caller's final end closes it: no split is reported, and
        no keyless seam is pinned in the landing's way."""
        st = self._store((0, 40), (40, 80))
        plan = ShotPlanner.plan_ripple_downstream(st, 0, 45.0, 5.0)
        self.assertEqual(ShotPlanner.boundary_splits(st, plan), [(0, 1, 40.0, 45.0)])
        self.assertEqual(
            ShotPlanner.boundary_splits(st, plan, pending={0: (0.0, 45.0)}), []
        )

    def test_a_pending_side_wins_over_the_plan_and_none_defers_to_it(self):
        st = self._store((0, 40), (40, 80))
        plan = ShotPlanner.plan_ripple_downstream(st, 0, 40.0, 15.0)
        self.assertEqual(
            ShotPlanner.boundary_splits(st, plan, pending={1: (50.0, None)}),
            [(0, 1, 40.0, 50.0)],
            "a gap still open once the caller is done, where the caller leaves it",
        )
        self.assertEqual(
            ShotPlanner.boundary_splits(st, plan, pending={0: (None, None)}),
            [(0, 1, 40.0, 55.0)],
        )

    def test_a_seam_the_edit_opens_later_is_reported_before_its_first_plan(self):
        """A move of R rippling downstream moves S FIRST, in a plan of its
        own, and only then R: the seam Q|R the edit opens is touched by
        neither shot in that first plan, yet a segment crossing it to a key
        in S is re-timed by it.  Found 2026-10-11 by a production scene's
        acceptance (a door ramp through 30 flush shots, 0.003 off in each):
        the pin came at the second plan, onto the already re-timed ramp."""
        st = self._store((0, 50), (50, 100), (100, 150), (150, 200))
        plan = ShotPlanner.plan_ripple_downstream(st, 2, 150.0, 7.0)
        self.assertEqual(sorted(plan.moves), [3], "the ripple moves S alone")
        pending = {2: (107.0, 157.0), 3: (157.0, 207.0)}
        self.assertEqual(
            ShotPlanner.boundary_splits(st, plan, pending=pending),
            [(1, 2, 100.0, 107.0)],
        )


class TestAClosingSeamStaysOneFrameApartWhereItsPosesDiffer(unittest.TestCase):
    """The maintainer's rule (2026-10-11) for every op that closes a seam to
    gap 0: flush where the two poses agree, exactly one frame apart where
    they differ -- never refused, never re-timing a shot.  The planner lays
    the frame; which seams differ is the DCC's answer."""

    def _store(self, *pairs):
        st = ShotStore()
        st.shots = [
            ShotBlock(i, chr(65 + i), lo, hi, []) for i, (lo, hi) in enumerate(pairs)
        ]
        return st

    @staticmethod
    def _bounds(st, plan):
        return [
            (plan.moves[s.shot_id].new_start, plan.moves[s.shot_id].new_end)
            for s in st.sorted_shots()
        ]

    def test_a_widened_seam_gets_one_frame_and_the_rest_close_flush(self):
        st = self._store((0, 50), (60, 100), (110, 150))
        plan = ShotPlanner.plan_respace(st, 0.0, 0.0, seam_gaps={1: 1.0})
        self.assertEqual(self._bounds(st, plan), [(0, 50), (51, 91), (91, 131)])

    def test_a_seam_gap_never_narrows_a_wider_gap(self):
        st = self._store((0, 50), (60, 100))
        plan = ShotPlanner.plan_respace(st, 10.0, 0.0, seam_gaps={1: 1.0})
        self.assertEqual(self._bounds(st, plan), [(0, 50), (60, 100)])

    @staticmethod
    def _new(plan):
        return {sid: (m.new_start, m.new_end) for sid, m in plan.moves.items()}

    def test_only_the_seams_an_edit_closes_are_named(self):
        """Only a seam going from apart to flush can bring two poses onto one
        frame: one already flush shares its one sample, one left apart none."""
        st = self._store((0, 50), (60, 100), (110, 150), (150, 170))
        plan = ShotPlanner.plan_respace(st, 0.0, 0.0, seam_gaps={2: 1.0})
        self.assertEqual(ShotPlanner.closing_seams(st, self._new(plan)), [(0, 1)])
        # A ripple: (1, 2) closes; (2, 3) was flush and moves as one.
        ripple = ShotPlanner.plan_ripple_downstream(st, -1, 105.0, -10.0)
        self.assertEqual(ShotPlanner.closing_seams(st, self._new(ripple)), [(1, 2)])

    def test_bounds_name_only_what_moves(self):
        """An edge edit's plan is the one shot's new bounds."""
        st = self._store((0, 50), (60, 100))
        self.assertEqual(ShotPlanner.closing_seams(st, {0: (0, 60)}), [(0, 1)])
        self.assertEqual(ShotPlanner.closing_seams(st, {0: (0, 59)}), [])
        self.assertEqual(ShotPlanner.closing_seams(st, {1: (50, 90)}), [(0, 1)])


class TestKeylessSeam(unittest.TestCase):
    """The seam a split has to pin (BACKLOG 2026-10-07): no key ON it, a key
    before it, and one after it."""

    def test_a_curve_crossing_the_seam_keyless(self):
        self.assertTrue(ShotPlanner.keyless_seam([0, 40, 100], 50))

    def test_a_key_on_the_seam_is_the_shared_sample_instead(self):
        self.assertFalse(ShotPlanner.keyless_seam([0, 40, 50.0004, 100], 50))

    def test_a_curve_the_preceding_shot_only_interpolates_is_a_seam_too(self):
        """Keyed only shots before it, the preceding shot still PLAYS that
        segment.  Found 2026-10-11 by a production scene's acceptance: a
        door ramp keyed at 1061 and 3230 runs through 30 flush shots, and a
        band move at 2116 re-timed it in every one of them (up to 0.003)."""
        self.assertTrue(ShotPlanner.keyless_seam([-30, 100], 50))

    def test_the_curve_must_cross_the_seam(self):
        self.assertFalse(ShotPlanner.keyless_seam([0, 40], 50))


class TestKeyCollisions(unittest.TestCase):
    """Collapsing a gap converges two samples on one frame.

    Maya neither refuses nor overwrites there — it stacks a duplicate a
    fraction of a frame away — so the caller has to know beforehand.
    """

    def test_grouping_matches_a_linear_scan_on_dense_curves(self):
        """The grouping bisects (a baked curve's linear scan cost a production
        slide 12 s, 2026-10-11); it must group exactly as the scan did."""
        import random

        def scan(windows, times, eps=1.0e-3):
            landings = []
            for t in times:
                delta = 0.0
                for lo, hi, lo_open, hi_closed, d in windows:
                    if ShotPlanner.in_window(t, lo, hi, lo_open, hi_closed, eps):
                        delta = d
                        break
                landings.append((float(t) + delta, float(t), abs(delta) > 1e-6))
            groups = []
            for dest, src, moving in sorted(landings):
                for dst, movers, still in groups:
                    if abs(dst - dest) <= eps:
                        (movers if moving else still).append(src)
                        break
                else:
                    groups.append(
                        (dest, [src] if moving else [], [] if moving else [src])
                    )
            return [g for g in groups if len(g[1]) + len(g[2]) > 1 and g[1]]

        rng = random.Random(20261011)
        for _ in range(200):
            times = sorted(
                {round(rng.uniform(0, 300) * 4) / 4 for _ in range(rng.randint(2, 80))}
            )
            windows, lo = [], 0.0
            for _w in range(rng.randint(1, 4)):
                hi = lo + rng.choice((25.0, 40.0, 50.0))
                d = rng.choice((-10.0, -5.0, 0.0, 5.0, 10.0, -0.0005))
                windows.append((lo, hi, rng.random() < 0.5, rng.random() < 0.5, d))
                lo = hi + rng.choice((0.0, 5.0, 10.0))
            self.assertEqual(
                ShotPlanner.key_collisions(windows, times), scan(windows, times)
            )

    def test_a_mover_landing_on_a_stationary_key_is_reported(self):
        windows = [(50.0, 90.0, False, False, -10.0)]  # B collapses onto A
        self.assertEqual(
            ShotPlanner.key_collisions(windows, [10.0, 40.0, 50.0, 70.0]),
            [(40.0, [50.0], [40.0])],
        )

    def test_a_clear_destination_is_not_reported(self):
        windows = [(50.0, 90.0, False, False, -10.0)]
        self.assertEqual(ShotPlanner.key_collisions(windows, [10.0, 50.0, 70.0]), [])

    def test_keys_that_travel_together_never_collide(self):
        """The whole window shifts, so its keys keep their spacing."""
        windows = [(0.0, 100.0, False, False, 25.0)]
        self.assertEqual(ShotPlanner.key_collisions(windows, [10.0, 20.0, 30.0]), [])

    def test_two_movers_converging_on_one_frame_are_reported(self):
        windows = [
            (0.0, 45.0, False, False, 10.0),
            (45.0, 90.0, False, False, -10.0),
        ]
        got = ShotPlanner.key_collisions(windows, [30.0, 50.0])
        self.assertEqual(got, [(40.0, [30.0, 50.0], [])])

    def test_a_group_with_no_mover_is_not_a_collision(self):
        """Two stationary keys cannot already share a frame."""
        self.assertEqual(ShotPlanner.key_collisions([], [10.0, 20.0]), [])


class TestOneShotMovedPlan(unittest.TestCase):
    """One shot moving alone uses the engine's own window, so a shared sample is
    no other shot's than in a plan that moves them all."""

    def _store(self, *pairs):
        st = ShotStore()
        st.shots = [
            ShotBlock(i, chr(65 + i), lo, hi, []) for i, (lo, hi) in enumerate(pairs)
        ]
        st.snap_whole_frames = False
        return st

    def test_the_move_carries_the_shots_own_envelope_and_flags(self):
        st = self._store((0, 40), (40, 80))
        plan = ShotPlanner.plan_shift(st, {1: 20})
        mv = plan.moves[1]
        self.assertEqual((mv.old_start, mv.old_end), (40, 80))
        self.assertEqual((mv.new_start, mv.new_end), (60, 100))
        self.assertTrue(mv.env_lo_open, "A closes on 40, so B must decline it")
        self.assertEqual(mv.env_start, 40)

    def test_only_the_named_shot_is_in_the_plan(self):
        st = self._store((0, 40), (40, 80), (80, 120))
        plan = ShotPlanner.plan_shift(st, {1: 20})
        self.assertEqual(list(plan.moves), [1], "nothing is rippled")
        self.assertEqual(plan.parked, [])

    def test_a_zero_delta_move_is_planned_but_not_sequenced(self):
        st = self._store((0, 40), (40, 80))
        plan = ShotPlanner.plan_shift(st, {1: 0})
        self.assertIn(1, plan.moves)
        self.assertFalse(plan.moves[1].moves)
        self.assertEqual(plan.sequence, [], "a shot that does not move is not applied")

    def test_an_unknown_shot_yields_an_empty_plan(self):
        st = self._store((0, 40))
        self.assertEqual(ShotPlanner.plan_shift(st, {99: 10}).moves, {})

    def test_the_duration_is_preserved(self):
        st = self._store((10, 55))
        mv = ShotPlanner.plan_shift(st, {0: 90}).moves[0]
        self.assertEqual(mv.new_end - mv.new_start, 45)


class TestMoveWindows(unittest.TestCase):
    """The window tuples a collision test consumes come from the engine."""

    def _store(self, *pairs):
        st = ShotStore()
        st.shots = [
            ShotBlock(i, chr(65 + i), lo, hi, []) for i, (lo, hi) in enumerate(pairs)
        ]
        return st

    def test_only_moving_shots_contribute_a_window(self):
        st = self._store((0, 40), (40, 80))
        plan = ShotPlanner.plan_respace(st, gap=10, start_frame=0)
        # A stays at [0,40]; only B moves.
        self.assertEqual(len(ShotPlanner.move_windows(plan)), 1)

    def test_each_window_carries_bounds_flags_and_delta(self):
        st = self._store((0, 40), (40, 80))
        plan = ShotPlanner.plan_respace(st, gap=10, start_frame=0)
        lo, hi, lo_open, hi_closed, delta = ShotPlanner.move_windows(plan)[0]
        self.assertEqual((lo, delta), (40, 10.0))
        self.assertTrue(lo_open, "B declines the sample A closes on")
        self.assertIsInstance(hi_closed, bool)
        self.assertGreater(hi, lo)

    def test_neighbors_that_go_on_together_are_one_write(self):
        """A ripple wrote every curve once a shot (2026-12-28: a slide past 200
        shots took 23 s, 1.4 as one)."""
        by = {1: 5, 2: 5, 3: 5, 4: 8}  # the gap before the third parts no run
        spans = ((0, 20), (20, 40), (40, 60), (70, 90), (90, 100))
        for objects, wrote in (
            (lambda _sid: ["a"], [(90, 8), (20, 5)]),
            (lambda sid: ["ab"[sid == 2]], [(90, 8), (70, 5), (40, 5), (20, 5)]),
        ):
            with self.subTest(writes=len(wrote)):
                st = self._store(*spans)
                plan = ShotPlanner.plan_shift(st, by)
                keys, audio, told = [], [], []
                ShotApply.apply(
                    plan,
                    st,
                    move_keys=lambda _objs, lo, _hi, d, **_k: keys.append((lo, d)),
                    shift_audio=lambda lo, _hi, d, **_k: audio.append((lo, d)),
                    progress_callback=lambda at, of, _say: told.append((at, of)),
                    objects_for=objects,
                )
                self.assertEqual((keys, audio), (wrote, wrote))
                self.assertEqual(told, [(n, 4) for n in range(5)])
                self.assertEqual([s.start for s in st.shots], [0, 25, 45, 75, 98])
                self.assertEqual([s.end for s in st.shots], [20, 45, 65, 95, 108])

    def test_one_window_covers_a_run(self):
        st = self._store((0, 20), (20, 40), (40, 60), (70, 90))
        plan = ShotPlanner.plan_shift(st, {1: 5, 2: 5, 3: 5})
        ((lo, hi, lo_open, _closed, delta),) = ShotPlanner.move_windows(plan)
        self.assertEqual((lo, lo_open, delta), (20, True, 5))
        self.assertGreater(hi, 90)
        self.assertEqual(ShotPlanner.plan_shift(st, {}).moves, {})

    def test_a_plan_that_moves_nothing_has_no_windows(self):
        st = self._store((0, 40), (50, 90))
        plan = ShotPlanner.plan_respace(st, gap=10, start_frame=0)
        self.assertEqual(ShotPlanner.move_windows(plan), [])

    def test_the_windows_feed_key_collisions_directly(self):
        """The two are a matched pair — pin the shape by using it."""
        st = self._store((0, 40), (50, 90))
        plan = ShotPlanner.plan_respace(st, gap=0, start_frame=0)
        windows = ShotPlanner.move_windows(plan)
        self.assertEqual(
            ShotPlanner.key_collisions(windows, [10.0, 40.0, 50.0]),
            [(40.0, [50.0], [40.0])],
            "B's opening sample collapses onto A's closing one",
        )


class TestStoreEffectRecipe(unittest.TestCase):
    """The scene's effect recipe is a store setting: saved with the scene,
    changed through one call that tells every panel."""

    def test_a_new_store_holds_the_defaults(self):
        from pythontk.core_utils.engines.shots.effect_recipe import EffectRecipe

        self.assertEqual(ShotStore().effect_recipe, EffectRecipe())

    def test_round_trips_through_the_scene_record(self):
        store = ShotStore()
        store.update_effect_recipe(pulse_period=2.0, fade_frames=24)
        again = ShotStore.from_dict(store.to_dict())
        self.assertEqual(again.effect_recipe, store.effect_recipe)
        self.assertEqual(again.effect_recipe.fade_frames, 24.0)

    def test_a_scene_saved_before_the_recipe_loads_the_defaults(self):
        state = ShotStore().to_dict()
        del state["effect_recipe"]
        self.assertEqual(
            ShotStore.from_dict(state).effect_recipe, ShotStore().effect_recipe
        )

    def test_update_saves_and_announces_once(self):
        store = ShotStore()
        events, saved = [], []
        store.add_listener(events.append)
        store._schedule_flush = lambda: saved.append(store.effect_recipe.pulse_duty)
        self.assertTrue(store.update_effect_recipe(pulse_duty=0.5))
        self.assertEqual(saved, [0.5])
        self.assertEqual([type(e).__name__ for e in events].count("SettingsChanged"), 1)
        events.clear()
        self.assertFalse(store.update_effect_recipe(pulse_duty=0.5))
        self.assertEqual(events, [])
        with self.assertRaises(TypeError):
            store.update_effect_recipe(no_such_field=1)

    def test_watch_settings_follows_the_active_store(self):
        """What a panel showing a store setting subscribes with: it hears the
        active store's setting changes and batches, moves to the next store
        when the scene changes (and is told so), never hears the store it
        left, and unsubscribing leaves nothing registered."""
        saved = (
            ShotStore._active,
            ShotStore._persistence,
            ShotStore._prefs_dir_override,
            ShotStore._invalidation_listeners,
        )

        def restore():
            (
                ShotStore._active,
                ShotStore._persistence,
                ShotStore._prefs_dir_override,
                ShotStore._invalidation_listeners,
            ) = saved

        self.addCleanup(restore)
        prefs = tempfile.TemporaryDirectory()
        self.addCleanup(prefs.cleanup)
        ShotStore._active, ShotStore._persistence = None, None
        ShotStore._prefs_dir_override = prefs.name
        ShotStore._invalidation_listeners = []

        calls = []
        unsubscribe = ShotStore.watch_settings(lambda: calls.append(1))
        first = ShotStore.active()
        first.update_effect_recipe(fade_frames=20)
        self.assertEqual(len(calls), 1)
        with first.batch_update():
            first.define_shot("A", 0, 10)
        self.assertEqual(len(calls), 2)

        ShotStore.invalidate()  # a scene opened
        self.assertEqual(len(calls), 3, "told the store changed")
        self.assertEqual(first._listeners, [])
        second = ShotStore.active()
        self.assertIsNot(second, first)
        second.update_effect_recipe(fade_frames=21)
        self.assertEqual(len(calls), 4)
        first.update_effect_recipe(fade_frames=30)
        self.assertEqual(len(calls), 4, "the store it left is not heard")

        unsubscribe()
        second.update_effect_recipe(fade_frames=22)
        self.assertEqual(len(calls), 4)
        self.assertEqual(second._listeners, [])
        self.assertEqual(ShotStore._invalidation_listeners, [])


class TestLedgerRecipeStamps(unittest.TestCase):
    """An authored claim carries the recipe its key was made under."""

    def test_stamps_and_pairs(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger()
        led.record_authored("door.highlight", 10.0, 3, "highlight", "door", "abc")
        led.record_authored("door.highlight", 50.0, 3, "highlight", "door", "abc")
        led.record_authored("door.opacity", 10.0, 3, "show", "door")
        led.record_authored("lid.opacity", 10.0, 4, "show", "lid", "x")
        self.assertEqual(led.authored_stamps(3, "door", "highlight"), {"abc"})
        self.assertEqual(led.authored_stamps(3, "door", "show"), {""})
        self.assertEqual(led.authored_stamps(3, "door", "hide"), set())
        self.assertEqual(
            led.authored_pairs(3), {("door", "highlight"), ("door", "show")}
        )
        again = ShotEditLedger.from_dict(led.to_dict())
        self.assertEqual(again.authored_stamps(3, "door", "highlight"), {"abc"})

    def test_a_claim_saved_before_stamps_loads_unstamped(self):
        from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger

        led = ShotEditLedger.from_dict(
            {"authored": {"c": [[10.0, 3, "show", "door"]]}}
        )
        self.assertEqual(led.authored_stamps(3, "door", "show"), {""})


class TestRenamedBehaviors(unittest.TestCase):
    """A scene saved before a behavior was renamed reads under its name now (CODE_STANDARD section 5: saved
    data is published). Found in review: ``fade_in`` / ``fade_out`` became ``show`` / ``hide``, and a saved
    scene's shot entries, key claims and modes kept the old names, which no reader knows any more."""

    def _saved(self):
        store = ShotStore()
        shot = store.define_shot("A01", 0, 30, objects=["DOOR"])
        shot.metadata["behaviors"] = [
            {"name": "DOOR", "behavior": "fade_in"},
            {"name": "DOOR", "behavior": "highlight"},
            {"name": "LID", "behavior": "fade_out"},
        ]
        store.edit_ledger.record_authored("DOOR_visibility", 0.0, shot.shot_id, "fade_in", "DOOR")
        store.edit_ledger.record_authored("LID_visibility", 30.0, shot.shot_id, "fade_out", "LID")
        store.manifest_options["sheet.csv"] = {
            "behaviors": {"key": ["fade_in", "highlight"], "marker": ["fade_out"]}
        }
        return store.to_dict(), shot.shot_id

    def test_a_load_reads_each_old_name_as_its_name_now(self):
        data, shot_id = self._saved()
        store = ShotStore.from_dict(data)
        self.assertEqual(
            [entry["behavior"] for entry in store.shots[0].metadata["behaviors"]],
            ["show", "highlight", "hide"],
        )
        self.assertEqual(
            store.edit_ledger.authored_pairs(shot_id), {("DOOR", "show"), ("LID", "hide")}
        )
        modes = store.manifest_options["sheet.csv"]["behaviors"]
        self.assertEqual((sorted(modes["key"]), modes["marker"]), (["highlight", "show"], ["hide"]))

    def test_a_name_no_row_lists_is_left_as_it_is(self):
        store = ShotStore()
        shot = store.define_shot("A01", 0, 30, objects=["DOOR"])
        shot.metadata["behaviors"] = [{"name": "DOOR", "behavior": "my_own"}, {"name": "DOOR"}]
        self.assertFalse(store.rename_behaviors(ShotStore.BEHAVIOR_RENAMES))
        self.assertTrue(store.rename_behaviors({"my_own": "theirs"}))
        self.assertEqual(shot.metadata["behaviors"][0]["behavior"], "theirs")


class TestRestorePointsHoldTheirTakes(_ShotTest):
    """A restore point is the state it recorded: undo puts each take back
    where it was, redo where the edit left it.  Bug: the point shared its take
    records with the live shot, and the restore rebased the recorded takes by
    the undone move, so an undone move shifted every take by the move."""

    @staticmethod
    def _takes(store):
        return store.take_records(store.shot_by_id(0))

    def test_undoing_a_move_keeps_the_takes_on_their_content(self):
        store = ShotStore()
        store.define_shot("A", 0, 100)
        store.set_takes(0, [("Wave", 20, 60)])
        with store.scene_edit("move"):
            shot = store.shot_by_id(0)
            shot.start, shot.end = 50.0, 150.0  # as ShotSequencer.slide_shot writes them
        store.restore_boundary_snapshot()
        self.assertEqual(self._takes(store), [{"name": "Wave", "start": 20.0, "end": 60.0}])
        store.redo_boundary_snapshot()
        shot = store.shot_by_id(0)
        self.assertEqual((shot.start, shot.end), (50.0, 150.0))
        self.assertEqual(self._takes(store), [{"name": "Wave", "start": 20.0, "end": 60.0}])

    def test_undoing_a_trim_gives_a_cut_take_back_whole(self):
        store = ShotStore()
        store.define_shot("A", 0, 100)
        store.set_takes(0, [("Wave", 0, 30)])
        with store.scene_edit("trim"):
            shot = store.shot_by_id(0)
            old = (shot.start, shot.end)
            shot.start = 20.0
            store.rebase_takes(shot, *old)  # an edge drag: the keys stay
        self.assertEqual(self._takes(store), [{"name": "Wave", "start": 0.0, "end": 10.0}])
        store.restore_boundary_snapshot()
        self.assertEqual(self._takes(store), [{"name": "Wave", "start": 0.0, "end": 30.0}])


class TestAnEmptyStoreTakesTheScenesRate(_HostTest):
    """A store with no shots holds no frame: a rate change makes the new rate
    its own, without a write, so the first shots are saved under the rate they
    were typed at.  Bug: the hosts skipped an empty store, it kept the rate it
    opened at, and every reopen stretched the shots by the change."""

    def _host(self, record):
        class Clock(_FakeHost):
            fps = 24.0

            def scene_fps(self):
                return self.fps

        class Scene:
            def load(self):
                return record.get("data")

            def save(self, data):
                record["data"] = data

        host = Clock()
        host.backend = Scene()
        ShotStore.set_host(host)
        return host

    def test_shots_typed_after_a_rate_change_reopen_where_they_were(self):
        record = {}
        host = self._host(record)
        store = ShotStore.active()
        host.fps = 30.0
        store.rescale_to_fps(30.0)  # the host's frame-rate hook
        self.assertNotIn("data", record)  # no shots: nothing is written
        self.assertEqual(store.scene_fps, 30.0)
        store.define_shot("Intro", 0, 120)
        ShotStore.invalidate()
        self.assertEqual([(s.start, s.end) for s in ShotStore.active().shots], [(0.0, 120.0)])

    def test_a_loaded_record_with_no_shots_takes_the_scenes_rate(self):
        record = {"data": {"scene_fps": 24.0, "shots": []}}
        host = self._host(record)
        host.fps = 30.0
        store = ShotStore.active()
        self.assertEqual(store.scene_fps, 30.0)
        store.define_shot("Intro", 0, 120)
        self.assertEqual(record["data"]["scene_fps"], 30.0)


class TestAReplacedStoreWritesNothing(_HostTest):
    """A store that is no longer the active one writes nothing: a write it
    queued (Maya flushes on idle) lands in whatever record the backend reaches
    by then.  Bug: scene A's queued flush wrote A's shots over scene B's."""

    def _deferred(self, record):
        queue = []

        class Deferred(_FakeHost):
            def schedule_flush(self, store):
                queue.append(store._flush_dirty)

        class Scene:
            def load(self):
                return record.get("data")

            def save(self, data):
                record["data"] = data

        host = Deferred()
        host.backend = Scene()
        ShotStore.set_host(host)
        return queue

    def test_a_write_queued_before_a_scene_change_is_dropped(self):
        record = {}
        queue = self._deferred(record)
        ShotStore.active().define_shot("SceneA", 0, 50)
        record["data"] = {"shots": [{"shot_id": 0, "name": "SceneB", "start": 0, "end": 80}]}
        ShotStore.invalidate()  # scene B opened
        self.assertEqual([s.name for s in ShotStore.active().shots], ["SceneB"])
        for flush in queue:
            flush()  # idle
        self.assertEqual([s["name"] for s in record["data"]["shots"]], ["SceneB"])

    def test_a_store_replaced_by_set_active_writes_nothing_and_writes_again_once_back(self):
        record = {}
        queue = self._deferred(record)
        first = ShotStore.active()
        first.define_shot("First", 0, 50)
        second = ShotStore()
        ShotStore.set_active(second)
        for flush in queue:
            flush()
        self.assertNotIn("data", record)
        ShotStore.set_active(first)
        first.save()
        self.assertEqual([s["name"] for s in record["data"]["shots"]], ["First"])


class TestListenersThatUnsubscribe(_ShotTest):
    """A listener that unsubscribes while an event is delivered costs no other
    listener that event (bug: the list was iterated as it shrank)."""

    def test_the_next_store_listener_still_hears_it(self):
        store = ShotStore()
        heard = []

        def first(_event):
            heard.append("first")
            store.remove_listener(first)

        store.add_listener(first)
        store.add_listener(lambda _event: heard.append("second"))
        store.define_shot("A", 0, 10)
        self.assertEqual(heard, ["first", "second"])

    def test_the_next_invalidation_listener_still_hears_it(self):
        heard = []

        def first(_event):
            heard.append("first")
            ShotStore.remove_invalidation_listener(first)

        ShotStore.add_invalidation_listener(first)
        ShotStore.add_invalidation_listener(lambda _event: heard.append("second"))
        ShotStore.invalidate()
        self.assertEqual(heard, ["first", "second"])


class TestAnEditWhoseStepNeverOpened(_ShotTest):
    """An edit whose undo step the host could not open ran nothing, so it
    leaves no restore point and costs no redo (bug: the point stayed, and the
    next undo restored a state no edit had left)."""

    def test_it_leaves_the_ledger_as_it_was(self):
        class Refusing(shot_model.PureShotsHost):
            refuse = False

            @contextmanager
            def undo_step(self, store, label, snapshot):
                if self.refuse:
                    raise RuntimeError("could not open the undo chunk")
                with super().undo_step(store, label, snapshot) as edit:
                    yield edit

        host = Refusing()
        store = ShotStore(host=host)
        store.define_shot("A", 0, 10)
        with store.scene_edit("grow"):
            store.update_shot(0, end=20)
        store.restore_boundary_snapshot()  # a redo now waits
        host.refuse = True
        with self.assertRaises(RuntimeError):
            with store.scene_edit("move"):
                pass
        self.assertFalse(store.has_boundary_snapshot())
        self.assertTrue(store.has_boundary_snapshot(redo=True))


class TestRemovingAnObjectFromShots(_ShotTest):
    """Removing an object is a member edit like any other: the listeners hear
    it, and the object leaves every set that names a member."""

    def test_it_is_heard_and_leaves_every_object_set(self):
        store = ShotStore()
        store.define_shot("A", 0, 10, objects=["a", "b"])
        store.add_system_members(0, ["c"])
        for attr in ShotStore.OBJECT_SETS:
            getattr(store, attr).add("a")
        events = []
        store.add_listener(events.append)
        store.remove_object_from_shots("a")
        store.remove_object_from_shots("c")
        self.assertEqual(store.shot_by_id(0).objects, ["b"])
        for attr in ShotStore.OBJECT_SETS:
            self.assertNotIn("a", getattr(store, attr), attr)
        self.assertFalse(store.system_members(store.shot_by_id(0)))
        self.assertEqual([type(e).__name__ for e in events], ["BatchComplete"] * 2)
        store.update_shot(0, objects=["b", "c"])  # a hand adds it back: the hand's
        self.assertEqual(store.system_members(store.shot_by_id(0)), set())


class TestARenamedSystemMemberKeepsItsTag(_ShotTest):
    """A member the shot system added stays the system's when the host follows
    its rename (bug: the tag was keyed by the old name and pruned, so the
    manifest read the renamed member as a hand's edit)."""

    def test_the_tag_follows_the_rename(self):
        store = ShotStore()
        store.define_shot("A", 0, 10, objects=["door"])
        store.add_system_members(0, ["lid"])
        store.rename_members({"lid": "lid_geo"})
        self.assertEqual(store.system_members(store.shot_by_id(0)), {"lid_geo"})


if __name__ == "__main__":
    unittest.main()

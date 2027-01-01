# coding=utf-8
"""Commit a resolved :class:`MovePlan` via injected writer callables.

Pure orchestration skeleton that walks a plan built by
:mod:`pythontk.core_utils.engines.shots.shot_plan` in its predetermined
execution order.  It contains NO DCC imports: the actual keyframe / audio writes are
supplied by the caller as *strategy callables* (``move_keys`` / ``shift_audio``).
mayatk and blendertk pass closures that write to their scene; the pure core
falls back to a bounds-only commit when no ``move_keys`` is given.

Three-phase discipline (only when ``move_keys`` is supplied):
    Phase 0 — park cycle members' keys beyond every envelope.
    Phase 1 — apply the collision-safe ordered moves, committing bounds.
    Phase 2 — land the parked shots at their final positions.

The +INF last-shot envelope is capped just above the plan's real content top
whenever any shot is parked, so an unbounded move window can never sweep
already-parked content into a second shift.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

from pythontk.core_utils.engines.shots.shot_model import ShotStore
from pythontk.core_utils.engines.shots.shot_plan import _EPS, _INF, MovePlan, ShotPlanner


# ``move_keys`` protocol:
#     move_keys(objects, env_lo, env_hi, delta, over=False,
#               lo_open=False, hi_closed=False) -> None
# Shift the keys of *objects* -- the shot's own list, or whatever
# ``objects_for`` names for it -- whose time falls in the envelope
# ``[env_lo, env_hi)`` by *delta* frames.  ``lo_open`` / ``hi_closed`` reshape
# the bounds for a SHARED sample between contiguous shots — the fencepost rule
# in ``shot_plan._envelope_for``; a writer MUST honor them or two shots claim
# one frame.  ``over=True`` must let keys pass
# neighboring keys on the same curve; EVERY phase passes it.  The park / land
# phases teleport a shot's keys across other shots' content, and the ordered
# phase needs it too: its topological order only orders the moves the plan
# CONTAINS, and a shared curve can carry keys no shot owns (keys inside a
# shot that does not list that object).  Those are never in the plan, never
# move, and a clamping "move" semantic collapses the traveling key onto the
# first one it meets — landing it at the wrong frame, duplicated.
MoveKeys = Callable[..., None]

# ``shift_audio`` protocol:
#     shift_audio(env_lo, env_hi, delta, lo_open=False) -> None
# Shift the sounds that start in ``[env_lo, env_hi)`` by *delta*: a sound is
# the shot's it starts in, the gap after that shot included.  No two shots
# share one, so the fencepost of ``move_keys`` is not asked: a sound on a seam
# starts with the shot that does.  ``lo_open`` leaves out one on *env_lo*, for
# a window that opens in the gap before its shot (``carry_gap``): the end of
# the shot before.  Optional; ``None`` skips audio entirely (the common pure
# case).
ShiftAudio = Callable[..., None]


class ShotApply:
    """Commit a resolved ``MovePlan`` through injected writer callables.

    Walks a plan from :mod:`~pythontk.core_utils.engines.shots.shot_plan`
    in its predetermined order, calling the writers the host supplies — so
    the commit order is testable without a DCC.
    """

    @staticmethod
    def apply(
        plan: MovePlan,
        store: ShotStore,
        move_keys: Optional[MoveKeys] = None,
        shift_audio: Optional[ShiftAudio] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        objects_for: Optional[Callable[[int], Iterable[str]]] = None,
    ) -> None:
        """Execute ``plan`` against ``store`` (and, via ``move_keys``, a scene).

        When ``move_keys`` is ``None`` (the pure default) only the in-memory shot
        bounds are committed — the graceful-degradation path shared with headless
        callers.  When a ``move_keys`` strategy is supplied, the full three-phase
        park / ordered / land treatment runs, invoking ``move_keys`` (and, if
        given, ``shift_audio``) for each shot's owned envelope before committing
        its new bounds: once for neighbors that move by the same frames
        (:meth:`ShotPlanner.move_runs`).

        Parameters:
            plan: The resolved :class:`MovePlan` to execute.
            store: The :class:`ShotStore` whose shot bounds are committed.
            move_keys: Scene keyframe writer (see :data:`MoveKeys`).  ``None`` →
                bounds-only commit.
            shift_audio: Scene audio writer (see :data:`ShiftAudio`).  ``None`` →
                no audio shifting.
            progress_callback: Optional ``(current, total, message)`` reporter,
                invoked once per shot plus a final "Done".
            objects_for: ``shot_id -> objects`` -- what ``move_keys`` moves
                inside that shot's envelope.  ``None`` moves the shot's own
                ``objects`` list.  A host whose envelopes partition the
                timeline hands over its whole keyed CONTENT here, so a shot
                carries everything keyed inside it without that having to
                be written into its member list first: membership is a
                label the host decides on its own terms (motion, authorship),
                the envelope is the contract for what moves.
        """
        if not plan.sequence and not plan.parked:
            return

        total = len(plan.sequence) + len(plan.parked)
        shots_by_id = {s.shot_id: s for s in store.shots}

        def _objects(shot):
            return shot.objects if objects_for is None else objects_for(shot.shot_id)

        # ---- bounds-only path (no scene writer) ------------------------------
        if move_keys is None:
            for i, shot_id in enumerate(plan.sequence + plan.parked):
                if progress_callback:
                    progress_callback(i, total, f"Applying shot: {shot_id}")
                move = plan.moves[shot_id]
                shot = shots_by_id.get(shot_id)
                if shot is not None:
                    shot.start = move.new_start
                    shot.end = move.new_end
            store.mark_dirty()
            if progress_callback and total:
                progress_callback(total, total, "Done")
            return

        # ---- writer-backed three-phase path ----------------------------------
        park = plan.park_offset

        # The timeline-last shot's envelope end is the +INF sentinel so its
        # trailing content travels with it.  Propagating that literal 1e9 into a
        # move window — and, after parking, into ``1e9 + park`` — is hazardous:
        # the unbounded window would sweep already-parked content into a second
        # shift.  When any shot is parked, cap +INF at the plan's real content top
        # plus one frame; the park zone sits ``+1000`` frames above content, so a
        # capped window clears it by a wide, precision-safe margin while still
        # covering all of the last shot's own content.
        cap = ShotPlanner._content_top(plan.moves) + 1.0 if plan.parked else _INF

        def _capped(env_end: float) -> float:
            return env_end if env_end < _INF / 2 else cap

        def _audio(moves, delta: float, by: float = 0.0) -> None:
            if shift_audio is not None:
                first = min(moves, key=lambda m: m.env_start)
                lo, hi = first.env_start, max(m.env_end for m in moves)
                carried = first.env_lo_open and lo < first.old_start - _EPS
                shift_audio(lo + by, _capped(hi) + by, delta, lo_open=carried)

        # Phase 0 — park cycle members' keys beyond every envelope.
        for shot_id in plan.parked:
            move = plan.moves[shot_id]
            shot = shots_by_id.get(shot_id)
            if shot is None:
                continue
            move_keys(
                _objects(shot),
                move.env_start,
                _capped(move.env_end),
                park,
                over=True,
                lo_open=move.env_lo_open,
                hi_closed=move.env_hi_closed,
            )
            _audio([move], park)

        # Phase 1 — ordered moves, neighbors that go on together in one write:
        # a ripple of two hundred shots moves a curve's keys once.
        ordered = [plan.moves[sid] for sid in plan.sequence if sid in shots_by_id]
        done = 0
        for same in ShotPlanner.move_runs(
            ordered, key=lambda m: _objects(shots_by_id[m.shot_id])
        ):
            lo, hi, lo_open, hi_closed, delta = ShotPlanner.run_window(same)
            window = dict(lo_open=lo_open, hi_closed=hi_closed)
            # over=True: see the MoveKeys protocol note — unowned keys on a
            # shared curve are not in the plan and would clamp this move.
            objects = _objects(shots_by_id[same[0].shot_id])
            move_keys(objects, lo, _capped(hi), delta, over=True, **window)
            _audio(same, delta)
            for move in same:
                if progress_callback:
                    progress_callback(done, total, f"Applying shot: {move.shot_id}")
                done += 1
                shot = shots_by_id[move.shot_id]
                shot.start, shot.end = move.new_start, move.new_end

        # Phase 2 — land parked shots at their final positions.
        for i, shot_id in enumerate(plan.parked):
            if progress_callback:
                progress_callback(
                    len(plan.sequence) + i, total, f"Applying shot: {shot_id}"
                )
            move = plan.moves[shot_id]
            shot = shots_by_id.get(shot_id)
            if shot is None:
                continue
            move_keys(
                _objects(shot),
                move.env_start + park,
                _capped(move.env_end) + park,
                move.delta - park,
                over=True,
                lo_open=move.env_lo_open,
                hi_closed=move.env_hi_closed,
            )
            _audio([move], move.delta - park, park)
            shot.start = move.new_start
            shot.end = move.new_end

        # Bounds were written directly (not via update_shot) — flag the
        # store so the mutation survives a scene save.
        store.mark_dirty()

        if progress_callback and total:
            progress_callback(total, total, "Done")


# Unused in the pure skeleton but part of the public surface: callers that
# want to type-annotate their strategies can import these protocol aliases.
__all__ = ["ShotApply", "MoveKeys", "ShiftAudio"]

# !/usr/bin/python
# coding=utf-8
"""Shot sequencer core -- ripple-editing orchestration over a :class:`ShotStore`.

The timeline operations every sequencer performs -- define, expand, resize,
slide, ripple, insert, delete, merge, split, pad, respace, apply a gap, move
sequences between shots, fit a shot to its content -- decided once, here, in
plain Python.  What the operations DO to a scene (move keys, retime them, cut
them, shift audio, hold gaps, read where content sits) is a set of narrow
hooks a DCC adapter overrides (Template Method): mayatk's and blendertk's
``ShotSequencer`` subclass this class and supply their scene I/O, so the two
share one orchestration instead of two hand-kept copies.

With no adapter the hooks are pure no-ops and the class is a complete
**bounds-only** sequencer: every operation plans and commits the shot bounds
exactly as a DCC would, and no scene is touched -- the same degradation the
DCC adapters fall back to headless, and what the tests here exercise.

The hooks, and the rules about keys written over them, are
:mod:`~pythontk.core_utils.engines.shots._shot_keys`.
"""

from __future__ import annotations

import bisect
import contextlib
from functools import partial
import logging
import math
from dataclasses import replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from pythontk.core_utils.engines.shots._shot_keys import (
    _EPS,
    _KEY_TOL,
    _POSE_TOL,
    _edits,
    _ShotKeyRules,
    _ShotSequencerHooks,  # noqa: F401 -- the contract the DCC suites read here
)
from pythontk.core_utils.engines.shots.shot_model import ShotBlock, ShotStore
from pythontk.core_utils.engines.shots.shot_plan import (
    GapRetime,
    ShotBoundaryConflict,
    ShotPlanner,
)

# The least span a retime leaves (frames), as an editor's clip stops at its
# least length: retimed into none, every key lands on one frame and each curve
# keeps one of them.
_RETIME_FLOOR = 1.0
# As far as an edit reaches along the timeline.
_FAR = ShotPlanner.UNBOUNDED

_log = logging.getLogger(__name__)

__all__ = ["ShotSequencer"]


class ShotSequencer(_ShotKeyRules):
    """Manages a :class:`ShotStore` and provides ripple editing on top of it.

    The DCC-free half of mayatk's / blendertk's ``ShotSequencer``: every
    timeline operation is decided here and reaches the scene only through
    the hooks on :class:`_ShotSequencerHooks` (see the module docstring).
    Used directly it is a bounds-only sequencer.

    Parameters:
        shots: Initial shot list (creates an internal store of
            :attr:`STORE_CLASS`).
        store: Existing store to wrap.  Takes precedence over *shots*.
    """

    #: ``{shot_id: (start, end)}`` an enclosing edit is about to write
    #: (:meth:`pending_bounds`).  Replaced, never mutated in place.
    _pending_bounds_map: Dict[int, Tuple[Optional[float], Optional[float]]] = {}

    #: The last frame before every shot where a drag has parked the keys it is
    #: about to land: they are no pose of their curve there.
    parked: float = -_FAR

    def __init__(
        self,
        shots: Optional[List[ShotBlock]] = None,
        store: Optional[ShotStore] = None,
    ):
        if store is not None:
            self.store = store
        else:
            self.store = self.STORE_CLASS(shots)

    @contextlib.contextmanager
    def pending_bounds(
        self, bounds: Dict[int, Tuple[Optional[float], Optional[float]]]
    ):
        """Declare the bounds an edit is about to write, for every whole-shot
        move made inside the block.

        A split seam is pinned where the move LEAVES a gap (the one rule,
        maintainer 2026-10-10: an op on one shot never changes what another
        plays inside its own span -- a keyless seam pulled apart re-timed the
        shot before it from its first frame).  An edit that moves its
        neighbors BEFORE it writes its own new bound opens a gap that its
        next write closes, and judged move by move that transient gap is a
        split: a retime filling its new span, a dragged clip's shot growing
        around where it lands.  Pinned there, the seam is a key the landing has
        to fight.  Inside this block :meth:`_opened_seams` judges each pair on
        the bounds declared here (:meth:`ShotPlanner.boundary_splits`
        ``pending=``).

        Nested blocks merge, the OUTER declaration winning per side: the
        outermost edit knows where its whole sequence ends.

        Parameters:
            bounds: ``{shot_id: (start, end)}``; ``None`` on a side leaves
                that side to the moves themselves.
        """
        outer = self._pending_bounds_map
        merged = {k: tuple(v) for k, v in (bounds or {}).items()}
        for sid, (o_start, o_end) in outer.items():
            i_start, i_end = merged.get(sid, (None, None))
            merged[sid] = (
                o_start if o_start is not None else i_start,
                o_end if o_end is not None else i_end,
            )
        self._pending_bounds_map = merged
        try:
            yield
        finally:
            self._pending_bounds_map = outer

    def _bound_ahead(
        self, edge: float, way: float
    ) -> Optional[Tuple[float, int, str]]:
        """``(frame, shot_id, "start" | "end")``: the shot bound nearest *edge*
        on the side *way* points to (-1: earlier), by the bounds an edit is
        about to write (:meth:`pending_bounds`).  A bound on *edge* counts
        where the shot lies on that side.  ``None``: no shot there."""
        ahead = []
        for shot in self.store.shots:
            pending = self._pending_bounds_map.get(shot.shot_id, (None, None))
            for name, now, new, faces in (
                ("end", shot.end, pending[1], way < 0),
                ("start", shot.start, pending[0], way > 0),
            ):
                frame = now if new is None else new
                off = round(way * (frame - edge), 3)
                if off > _KEY_TOL or (faces and off > -_KEY_TOL):
                    # A seam two shots share is the end of the first.
                    ahead.append((off, name, frame, shot.shot_id))
        off, name, frame, shot_id = min(ahead, default=(0.0, "", 0.0, None))
        return (frame, shot_id, name) if ahead else None

    def _opened_seams(self, plan) -> List[Tuple[int, int, float, float]]:
        """The contiguous seams *plan* leaves OPEN once the enclosing edit is
        done (:meth:`pending_bounds`): where a DCC's
        :meth:`_reconcile_boundaries` pins a keyless seam with the preceding
        shot's own pose (:meth:`ShotPlanner.keyless_seam`).  The KEYED
        shared sample keeps :meth:`ShotPlanner.boundary_splits` without
        *pending*: its copy is how a landing on the seam leaves the
        neighbor its opening pose (``ShotStore.enclosing_bounds``)."""
        return ShotPlanner.boundary_splits(
            self.store, plan, pending=self._pending_bounds_map
        )

    def _parted(self, plan, prev_id: int, shot_id: int) -> bool:
        """Whether *plan* leaves *shot_id* elsewhere than right after *prev_id*
        (a reorder): the pose they shared is then BOTH shots' own, on a curve
        with keys on one side of it alone too -- what holds it there, for the
        one with none, is another shot's key or none at all."""
        starts = {s.shot_id: s.start for s in self.sorted_shots()}
        starts.update((i, move.new_start) for i, move in plan.moves.items())
        order = sorted(starts, key=starts.get)
        return order.index(shot_id) != order.index(prev_id) + 1

    # ---- what an edit touches (:func:`_edits`) ----------------------------

    def _reach(
        self,
        shot_id: int,
        back: bool = False,
        on: bool = True,
        opens: Optional[float] = None,
    ) -> List[tuple]:
        """The frames an edit of *shot_id* whole touches: its own, the gap on
        each side, and with *back* / *on* all the shots before / after it.
        *opens*: its new start, which the first shot may lay over earlier keys."""
        shots = self.sorted_shots()
        i = next((i for i, s in enumerate(shots) if s.shot_id == shot_id), None)
        if i is None:
            return []  # the edit says so itself
        lo, hi = shots[i].start, shots[i].end
        if opens is not None:
            lo = min(lo, opens)
        if back or i:
            lo = -_FAR if back else min(lo, shots[i - 1].end + _KEY_TOL)
        if on or i + 1 == len(shots):
            hi = _FAR
        else:
            hi = max(hi, shots[i + 1].start - _KEY_TOL)
        return [(lo, hi)]

    def _edge_reach(
        self, shot_id: int, lo: float, hi: float, grow: bool = False
    ) -> List[tuple]:
        """The frames past each edge of *shot_id* that an edit moves, onto *lo*
        and *hi* (*grow*: outward only): the shots there ripple."""
        shot = self.shot_by_id(shot_id)
        if shot is None:
            return []
        lo, hi = sorted((lo, hi))
        if grow:
            lo, hi = min(lo, shot.start), max(hi, shot.end)
        out = []
        if abs(lo - shot.start) > _EPS:
            out.append((-_FAR, max(lo, shot.start) - _KEY_TOL))
        if abs(hi - shot.end) > _EPS:
            out.append((min(hi, shot.end) + _KEY_TOL, _FAR))
        return out

    def _sent_reach(self, sequences, dest_shot_id, **_) -> List[tuple]:
        """What a Move or Copy to Shot touches: the runs' own keys, one's
        overhang in the gap after it too (:meth:`_absorb_gap_overhang`), and
        all from the destination on."""
        starts = [s.start for s in self.sorted_shots()]
        runs = [s for s in sequences if s["kind"] == "anim"]
        return self._reach(dest_shot_id) + [
            (
                run["start"] - _KEY_TOL,
                min([t for t in starts if t > run["end"] + _EPS] or [_FAR]) - _KEY_TOL,
                run["obj"],
                run.get("attr"),
            )
            for run in runs
        ]

    def _inserted_reach(self, after_shot_id, at_position, **_) -> List[tuple]:
        """What an insert touches: the shots from its place on."""
        shots = self.sorted_shots()
        i = len(shots)
        if after_shot_id is not None:
            i = 1 + next((i for i, s in enumerate(shots) if s.shot_id == after_shot_id), i)
        elif at_position is not None:
            i = max(0, int(at_position) - 1)
        return self._reach(shots[i].shot_id) if i < len(shots) else []

    def _plan_reach(self, plan, **_) -> List[tuple]:
        """The frames *plan* moves the keys of, with those it retimes: a gap it
        closes, and what the first shot comes to lie on (:meth:`_run_plan`)."""
        windows = ShotPlanner.move_windows(plan)
        if not windows:
            return []
        first = self.sorted_shots()[0]
        head = plan.moves.get(first.shot_id)
        return [
            (min(w[0] for w in windows), max(w[1] for w in windows)),
            (head.new_start if head else _FAR, first.start - _KEY_TOL),
            *(
                (gap.lo + _KEY_TOL, gap.hi - _KEY_TOL)
                for gap, *_sides, closes in self._changed_gaps(plan)
                if closes
            ),
        ]

    def _changed_gaps(self, plan) -> List[tuple]:
        """``[(gap, lo, hi, closes), ...]``: each gap *plan* makes wider or narrower,
        where the keys of the shot before it end and those of the one after begin
        (a bound's ripple takes the gap along: ``carry_gap``), and whether it closes
        over keys that stay in it.  Not one a shot gives frames up to: the edit of
        its edge holds that itself (:meth:`_hold_edge_neighbours`)."""
        out = []
        for gap in ShotPlanner.plan_gap_retimes(
            self.store, plan, pending=self._pending_bounds_map
        ):
            left, right = plan.moves.get(gap.left_id), plan.moves.get(gap.right_id)
            lo = right.env_start if right and right.env_start < gap.hi - _EPS else gap.lo
            hi = left.env_end if left else gap.hi
            if gap.lo <= lo and hi <= gap.hi:
                closes = gap.shrinks and (lo, hi) == (gap.lo, gap.hi)
                out.append((gap, lo, hi, closes))
        return out

    # ---- delegated properties -------------------------------------------

    @property
    def shots(self) -> List[ShotBlock]:
        return self.store.shots

    @shots.setter
    def shots(self, value: List[ShotBlock]):
        self.store.shots = value

    @property
    def hidden_objects(self) -> set:
        return self.store.hidden_objects

    @hidden_objects.setter
    def hidden_objects(self, value: set):
        self.store.hidden_objects = value

    @property
    def markers(self) -> List[Dict[str, Any]]:
        return self.store.markers

    @markers.setter
    def markers(self, value: List[Dict[str, Any]]):
        self.store.markers = value

    def is_object_hidden(self, obj_name: str) -> bool:
        return self.store.is_object_hidden(obj_name)

    def set_object_hidden(self, obj_name: str, hidden: bool = True) -> None:
        self.store.set_object_hidden(obj_name, hidden)

    def sorted_shots(self) -> List[ShotBlock]:
        return self.store.sorted_shots()

    @staticmethod
    def describe_key_selection(
        rows: Iterable[Tuple[Any, Optional[str], Optional[Iterable[float]]]],
    ) -> str:
        """The footer line for a key selection: how many keys, on which
        frames, on how many channels of how many objects.

        Parameters:
            rows: ``[(obj, attr, times)]`` -- one per clip holding selected
                keys; *attr* ``None`` (or ``""``) for an object-level clip.

        Returns:
            ``""`` when no key is selected, else e.g.
            ``"12 keys · frames 100–180 (80f, 3 frames keyed) · 4 channels
            on 2 objects"``
            or ``"1 key · frame 120 · translateX on Box01"``.
        """

        def frame(t: float) -> str:
            return f"{t:.0f}" if abs(t - round(t)) < 1e-6 else f"{t:.2f}"

        times, channels, objects, n = set(), [], [], 0
        for obj, attr, keys in rows:
            keys = list(keys or ())
            if not keys:
                continue
            n += len(keys)
            times.update(keys)
            if obj and obj not in objects:
                objects.append(obj)
            if attr and (obj, attr) not in channels:
                channels.append((obj, attr))
        if not n:
            return ""
        parts = [f"{n} key{'s' if n != 1 else ''}"]
        lo, hi = min(times), max(times)
        if len(times) == 1:
            parts.append(f"frame {frame(lo)}")
        else:
            # How many frames the keys sit on -- said only when they share some.
            keyed = f", {len(times)} frames keyed" if len(times) != n else ""
            parts.append(f"frames {frame(lo)}–{frame(hi)} ({frame(hi - lo)}f{keyed})")
        if not objects:
            return " · ".join(parts)
        where = (
            ShotStore.leaf_name(objects[0])
            if len(objects) == 1
            else f"{len(objects)} objects"
        )
        if len(channels) == 1:
            parts.append(f"{channels[0][1]} on {where}")
        elif channels:
            parts.append(f"{len(channels)} channels on {where}")
        else:
            parts.append(f"on {where}")
        return " · ".join(parts)

    @staticmethod
    def paste_pairs(
        rows: Iterable[Tuple[Any, str, Any]],
        destinations: Iterable[Tuple[Any, str]],
        leaf: Optional[Callable[[Any], Any]] = None,
    ) -> List[Tuple[Any, str, Any]]:
        """Which copied row each destination row of a key paste receives --
        the Shot Sequencer's key clipboard, in both DCCs.

        A lone copied row goes on every destination, as a Graph Editor pastes
        one curve onto each selected one.  Otherwise a row lands on the
        destination of its own attribute: on the same object when that is
        among them, else the n-th destination object of an attribute takes
        the n-th copied object of it (cycling), so copying two objects and
        pasting onto two others pairs them in order.  A destination whose
        attribute was not copied gets nothing.

        Parameters:
            rows: ``[(obj, attr, keys)]`` -- the copied rows; *keys* is
                carried through untouched.
            destinations: ``[(obj, attr)]`` -- the rows pasted onto.
            leaf: Maps an object name to the name two rows' objects are
                compared by (mayatk: the DAG leaf, as a copy and a paste may
                spell one node long and short); identity by default.

        Returns:
            ``[(dest_obj, dest_attr, keys)]`` in destination order.
        """
        rows = list(rows)
        destinations = list(destinations)
        if len(rows) == 1:
            return [(obj, attr, rows[0][2]) for obj, attr in destinations]
        same_name = leaf or (lambda name: name)
        by_attr: Dict[str, List[Tuple[Any, Any]]] = {}
        for obj, attr, keys in rows:
            by_attr.setdefault(attr, []).append((obj, keys))
        seen: Dict[str, int] = {}
        pairs = []
        for obj, attr in destinations:
            sources = by_attr.get(attr)
            if not sources:
                continue
            keys = next((k for o, k in sources if same_name(o) == same_name(obj)), None)
            if keys is None:
                i = seen.get(attr, 0)
                keys = sources[i % len(sources)][1]
                seen[attr] = i + 1
            pairs.append((obj, attr, keys))
        return pairs

    def shot_by_id(self, shot_id: int) -> Optional[ShotBlock]:
        return self.store.shot_by_id(shot_id)

    def shot_by_name(self, name: str) -> Optional[ShotBlock]:
        return self.store.shot_by_name(name)

    @property
    def ledger(self):
        """The store's :class:`~pythontk.ShotEditLedger` (system-write claims)."""
        return self.store.edit_ledger

    # ---- definition -------------------------------------------------------

    def keyed_transforms(self, start: float, end: float, **kwargs) -> List[str]:
        """The objects moving inside ``[start, end]``, as the host's adapter
        reads them (its ``_find_keyed_transforms`` hook; none without a scene):
        what :meth:`define_shot` takes as a new shot's members and a panel lists
        for a range.

        Parameters:
            start: First frame.
            end: Last frame.
            **kwargs: The adapter's read options (``evaluated=True`` also counts
                one key of a curve moving through the window).
        """
        return self._find_keyed_transforms(start, end, **kwargs)

    def define_shot(
        self,
        name: str,
        start: float,
        end: float,
        objects: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        locked: bool = False,
        description: str = "",
    ) -> ShotBlock:
        """Define a shot manually from a name and range.

        Parameters:
            name: Human-readable label.
            start: First frame.
            end: Last frame.
            objects: Object names.  If ``None``, automatically discovers all
                objects with keyframes in [start, end]
                (:meth:`_find_keyed_transforms`).
            metadata: Arbitrary key/value pairs to persist with the shot.
            locked: Mark this shot as user-finalized.
            description: Human-readable description of the shot.

        Returns:
            The newly created :class:`ShotBlock`.
        """
        if objects is None:
            objects = self._find_keyed_transforms(start, end)
        return self.store.define_shot(
            name=name,
            start=start,
            end=end,
            objects=objects,
            metadata=metadata,
            locked=locked,
            description=description,
        )

    def _refuse_name(self, name: str) -> None:
        """Raise ``ValueError`` when the store would refuse *name* for a new
        shot (``ShotStore.name_error``).

        For an operation that edits the scene BEFORE it defines the shot (a
        ripple, a trim): ``define_shot`` refuses only once it is reached, which
        is after the edit it cannot undo.
        """
        error = self.store.name_error(name)
        if error:
            raise ValueError(error)

    def _tail_name(self, shot) -> str:
        """The name a split gives *shot*'s tail (:meth:`split_shot`): its
        family's next, ``<root>_<n>`` from 2 (``ShotStore.unique_name``).  The
        root is the shot's name, less the ``_<n>`` a split gave it while that
        root still names a shot of the store or the step the shot is with:
        B01's tails are B01_2, B01_3, never B01_2_2.  A name of its own keeps
        its number (``SH_2``'s tail is ``SH_2_2``; ``IN_01``'s, ``IN_01_2``)."""
        root, _, number = shot.name.rpartition("_")
        if root and number.isdigit() and int(number) >= 2 and number[0] != "0":
            def key(name):
                return str(name).casefold()

            family = {key(s.name) for s in self.store.shots if s is not shot}
            step = (shot.metadata or {}).get("step") or self.store.step_links().get(
                shot.shot_id
            )
            if step:
                family.add(key(step))
            if key(root) in family:
                return self.store.unique_name(root, first=2)
        return self.store.unique_name(shot.name, first=2)

    def detect_next_shot(
        self,
        gap_threshold: float = 5.0,
        ignore: Optional[str] = None,
        motion_rate: float = 1e-3,
    ) -> Optional[Dict[str, Any]]:
        """Detect the first animation cluster after all existing shots.

        Useful for incremental shot building — discovers the next
        unregistered animation region without re-scanning the entire
        timeline.

        Parameters:
            gap_threshold: Minimum gap (frames) between clusters.
            ignore: Attribute pattern(s) to exclude.
            motion_rate: Per-frame rate threshold (see :meth:`detect_shots`).

        Returns:
            A candidate shot dict (``name``, ``start``, ``end``,
            ``objects``) or ``None`` if no uncovered animation remains.
        """
        candidates = self.detect_shots(
            gap_threshold=gap_threshold,
            ignore=ignore,
            motion_rate=motion_rate,
        )
        if not candidates:
            return None

        existing = self.store.sorted_shots()
        if not existing:
            return candidates[0]

        # Find the first candidate whose start is beyond all existing shots
        last_end = max(s.end for s in existing)
        for cand in candidates:
            if cand["start"] >= last_end:
                return cand

        # Fall back: find candidates that don't overlap any existing shot
        for cand in candidates:
            if not any(
                cand["start"] < shot.end and cand["end"] > shot.start
                for shot in existing
            ):
                return cand

        return None

    # ---- sequences --------------------------------------------------------

    @staticmethod
    def _point_segment(obj: str, t: float) -> Dict[str, Any]:
        """The zero-length, stepped segment the widget draws as a key marker."""
        return {
            "obj": obj,
            "curves": [],
            "keyframes": [t],
            "start": t,
            "end": t,
            "duration": 0.0,
            "segment_range": (t, t),
            "is_stepped": True,
            "stepped_key_time": t,
            # A mark, not motion: drawn, but never content for a trim, a fit
            # or a membership backfill (see collect_shot_sequences).
            "marker": True,
        }

    def collect_shot_sequences(
        self,
        shot_id: int,
        include_audio: bool = True,
    ) -> List[Dict[str, Any]]:
        """Return all sequences (anim + audio) inside a shot's range.

        Each item is a dict with ``"kind"`` (``"anim"`` or ``"audio"``),
        ``"obj"`` (object name or audio track id), ``"start"``, ``"end"``.
        Anim segments come from :meth:`collect_object_segments`; audio
        comes from :meth:`_collect_audio_sequences`.
        """
        anim = self.collect_object_segments(shot_id)
        # A value-less key drawn as a marker is not a sequence: counting it
        # made a flat member's key on the bound untrimmable again.
        result: List[Dict[str, Any]] = [
            {
                "kind": "anim",
                "obj": seg["obj"],
                "start": seg["start"],
                "end": seg["end"],
            }
            for seg in anim
            if not seg.get("marker")
        ]
        if include_audio:
            shot = self.shot_by_id(shot_id)
            if shot is not None:
                result.extend(self._collect_audio_sequences(shot.start, shot.end))
        return result

    def _copy_sequence(
        self, seq: Dict[str, Any], new_start: float, sent: Optional[dict] = None
    ) -> None:
        """Copy an anim sequence so the copy begins at *new_start*, through
        :meth:`copy_attribute_keys` (a whole object's run is every attribute's
        keys in its window; *sent* is its)."""
        delta = new_start - seq["start"]
        if abs(delta) < _EPS or seq["kind"] != "anim":
            return
        self.copy_attribute_keys(
            seq["obj"],
            seq.get("attr"),
            delta,
            times=seq.get("times"),
            window=(seq["start"], seq["end"]),
            sent=sent,
        )

    def _recompute_shot_objects(self, shot_id: int, only=None, keep=()) -> None:
        """Rebuild ``shot.objects`` from animation that actually lives in the shot.

        Scans every anim sequence inside the shot's frame range and keeps
        only the objects that contribute keys.  Locked / pinned objects
        are preserved even when they have no remaining keys.  Audio is
        out of scope — audio tracks are not part of ``shot.objects``.
        Without a scene (:meth:`_scene_available`) membership stands.

        *only* narrows the re-decision to those objects: every other member
        stands as it was.  A move re-decides what it moved and nothing else --
        a member keyed nowhere in the shot (manifest-authored, or pinned by
        hand before its keys existed) is not the move's to drop.  Measured on
        a production assembly: one clip moved out of an 8-member shot left it
        with 2, and the 10-member destination with 5.

        *keep* names objects this shot owns whatever the scan finds -- what a
        caller just placed here.  Membership is derived from MOTION, so a lone
        flat key (a render-effect off-state, an anim bookend) moved into a
        shot was disowned by it the moment it arrived: no track, no clip,
        nothing to show the user the key had landed.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            return
        if not self._scene_available():
            return
        anim_objs = {seg["obj"] for seg in self.collect_object_segments(shot_id)}
        keep = self.store.pinned_objects | self.store.locked_objects | set(keep)
        current = set(shot.objects)
        if only is None:
            new_objs = current & (anim_objs | keep) | anim_objs
        else:
            subject = set(only)
            new_objs = (current - subject) | (subject & (anim_objs | keep))
        new_objs = sorted(new_objs)
        if new_objs != sorted(shot.objects):
            self.store.update_shot(shot_id, objects=new_objs)

    def source_shot_id(self, seq: Dict[str, Any]) -> Optional[int]:
        """The shot_id that currently contains *seq* (by frame range), or None."""
        for sh in self.store.shots:
            if sh.start - _EPS <= seq["start"] and seq["end"] <= sh.end + _EPS:
                return sh.shot_id
        return None

    def sequence_separation(self) -> float:
        """Room to leave between a moved sequence and what it lands after.

        Strictly MORE than the inter-shot gap, and never less than a frame.
        Both halves matter for how the result reads: at zero the arriving clip
        butts against the existing one and the two draw as a single merged
        run, which makes a non-destructive move look like it overwrote
        something; at exactly the shot gap the seam inside a shot is
        indistinguishable from a seam BETWEEN shots.  One frame past the gap
        is the tightest spacing that is unambiguously neither.
        """
        return self.store.snap(max(float(self.store.gap) + 1.0, 1.0))

    def move_sequences_to_shot(
        self,
        sequences: List[Dict[str, Any]],
        dest_shot_id: int,
    ) -> List[str]:
        """Move *sequences* (anim and/or audio) into *dest_shot_id*.

        A key a behavior wrote stays in its source shot, over its take
        (:meth:`looks_on`), and a sequence of such keys alone is not sent
        (:meth:`sequence_looks`).

        Sequences are grouped by source shot so each subgroup moves as a unit,
        preserving internal offsets — a multi-object selection keeps its
        shape.  Content keeps its ORDER: a group that sat before the
        destination is the head of what is already there, one that sat after
        it is the tail.

            - From before, onto objects the destination already animates: the
              shot's time is inserted at its start (:meth:`add_shot_space`,
              leading) -- every object's content and every downstream shot
              move later by the room the block needs -- and the group lands
              at the destination start, in front.  The block carries its own
              overhang (:meth:`_absorb_gap_overhang`), and when it sat within
              a shot-gap of the destination the room is its own displacement,
              so the block and the content it joins shift as one run.
              Measured on a production assembly: the on-ramp of a highlight
              pulse sat one frame inside the previous shot, its partner in
              the gap, the rest of the train in the destination; appending
              sent the key to the far end of the shot, and moving it alone
              flipped the ramp.
            - From after, onto objects the destination already animates: the
              group lands AFTER the last of that content, separated by
              :meth:`sequence_separation`.
            - Onto objects with nothing there: anchored to the destination
              start, nothing pushed.

        Neither direction can reach outside the destination: the head case
        makes its room by insertion rather than by placing content ahead of
        the shot's start (which put it on top of the previous shot), and the
        tail case grows the shot.

        Nothing is overwritten and nothing is trimmed: the destination grows
        to enclose whatever landed (:meth:`extend_shot_to_fit`), rippling its
        neighbors so their spacing is preserved.

        After the move, ``shot.objects`` is recomputed for the destination and
        every source shot that lost content.

        Parameters:
            sequences: dicts with ``"kind"``, ``"obj"``, ``"start"``,
                ``"end"`` (as produced by :meth:`collect_shot_sequences`).
            dest_shot_id: Target shot's id.

        Returns:
            The behaviors whose keys stayed where they were.
        """
        left, sent = set(), []
        for seq in sequences:
            looks, alone = self.sequence_looks(seq)
            left.update(looks)
            if not alone:
                sent.append(seq)
        self._send_sequences_to_shot(sent, dest_shot_id, copy=False)
        return sorted(left)

    def sequence_looks(self, seq: Dict[str, Any]) -> Tuple[List[str], bool]:
        """``(looks, alone)`` for a sequence (:meth:`collect_shot_sequences`'s
        shape): the behaviors keyed in it, and whether their keys are all it
        holds -- its named keys (``"times"``), else its span.  A move leaves
        those keys (:meth:`looks_on`), so one of them alone has nothing to
        send.  Audio holds none."""
        if seq.get("kind") != "anim":
            return [], False
        obj, attr = seq["obj"], seq.get("attr")
        times = seq.get("times")
        if times:
            named = [self.looks_on(obj, t, t, attr=attr) for t in times]
            return sorted({n for names in named for n in names}), all(named)
        lo, hi = seq["start"], seq["end"]
        looks = self.looks_on(obj, lo, hi, attr=attr)
        return looks, bool(looks) and self.only_looks_on(obj, lo, hi, attr=attr)

    def copy_sequences_to_shot(
        self,
        sequences: List[Dict[str, Any]],
        dest_shot_id: int,
    ) -> None:
        """Copy *sequences* into *dest_shot_id*, the originals left in place.

        :meth:`move_sequences_to_shot`'s placement exactly -- in front of the
        destination's content for what came from before it, after it for what
        came from after, the room opened and the shot grown to hold it -- with
        the keys copied (:meth:`copy_attribute_keys`, the animator's own:
        tangents, no claims) instead of moved.  The sources keep their content
        and their members; the destination takes the copied objects as
        members.  Audio sequences are skipped: a clip is one placement of its
        track, not keys to duplicate.

        Parameters:
            sequences: as :meth:`move_sequences_to_shot` takes them.
            dest_shot_id: Target shot's id.
        """
        self._send_sequences_to_shot(sequences, dest_shot_id, copy=True)

    @_edits(_sent_reach)
    def _send_sequences_to_shot(
        self,
        sequences: List[Dict[str, Any]],
        dest_shot_id: int,
        copy: bool,
    ) -> None:
        """Move or *copy* *sequences* into *dest_shot_id* -- the one placement
        behind :meth:`move_sequences_to_shot` and :meth:`copy_sequences_to_shot`,
        while the destination stands clear (:meth:`_standing_clear`)."""
        dest = self.shot_by_id(dest_shot_id)
        if dest is None:
            raise ValueError(f"No shot with id {dest_shot_id}")
        groups: Dict[Optional[int], List[Dict[str, Any]]] = {}
        for seq in (part for whole in sequences for part in self._by_shot(whole)):
            if copy and seq["kind"] != "anim":
                continue
            self._animator_run(seq)
            if not dest.start - _EPS <= seq["start"] <= seq["end"] <= dest.end + _EPS:
                groups.setdefault(self.source_shot_id(seq), []).append(seq)
        if not groups:
            return
        objects = {
            seq["obj"] for group in groups.values() for seq in group if seq["kind"] == "anim"
        }
        # What it holds of them is content to clear, of a member or not.
        if objects - set(dest.objects):
            self.store.update_shot(
                dest_shot_id, objects=sorted(objects | set(dest.objects))
            )
        runs_to: Dict[str, float] = {}  # object -> how far into it its content runs
        for seq in self.collect_shot_sequences(dest_shot_id):
            far = seq["end"] - dest.start
            runs_to[seq["obj"]] = max(runs_to.get(seq["obj"], far), far)
        separation = self.sequence_separation()

        # A group from before the destination is the head of what is there, one
        # from after it the tail.
        ids = [shot.shot_id for shot in self.sorted_shots()]
        at = ids.index(dest_shot_id)
        heads = {
            sid
            for sid, group in groups.items()
            if sid in ids[:at]
            or (sid is None and max(s["end"] for s in group) < dest.start - _EPS)
        }
        head = [seq for sid in heads for seq in groups[sid]]
        for seq in head:
            self._absorb_gap_overhang(seq, dest.start)
        block = min((s["start"] for s in head), default=0.0)
        block_end = max((s["end"] for s in head), default=0.0)
        lead = dest.start - block_end
        later = self.shot_by_id(ids[at + 1]) if ids[at + 1 :] else dest
        stood = later.end

        def follow() -> None:
            """The runs from after the destination traveled with what it pushed."""
            nonlocal stood
            by, stood = later.end - stood, later.end
            for sid, group in groups.items():
                for seq in group if sid not in heads and abs(by) > _EPS else ():
                    seq["start"] += by
                    seq["end"] += by
                    if seq.get("times"):
                        seq["times"] = [t + by for t in seq["times"]]

        held = set(runs_to)
        with self._standing_clear(dest_shot_id) as put:
            follow()
            for sid, group in groups.items() if not copy else ():
                for seq in group:
                    self._leave_shot(seq, sid)

            if any(seq["obj"] in runs_to for seq in head):
                # The block's own displacement when it already sat within a
                # shot-gap of the destination -- it and the content it joins
                # then shift as ONE run, spacing intact -- and otherwise its
                # span plus the standard clip separation.  Up, never nearest:
                # a room short of a fractional block lands the block's last
                # key after the first key it was put in front of.
                room = self.store.snap(block_end - block + min(lead, separation), "up")
                self._open_head(dest, room)
                runs_to = {obj: far + room for obj, far in runs_to.items()}
                follow()

            # Every landing spot, before anything moves.  Earliest group first,
            # so a multi-source move stacks in the order the content sat in.
            placements: List[tuple] = []  # (seq, target_start)
            needed = dest.end
            for sid, group in sorted(
                groups.items(), key=lambda kv: min(s["start"] for s in kv[1])
            ):
                base = min(s["start"] for s in group)
                there = [runs_to[s["obj"]] for s in group if s["obj"] in runs_to]
                if sid in heads:  # in front, keeping the block's own spacing
                    anchor = dest.start + base - block
                elif there:
                    anchor = self.store.snap(dest.start + max(there) + separation)
                else:  # nothing of this group's to clear, so nothing is pushed
                    anchor = dest.start
                for seq in group:
                    target = anchor + seq["start"] - base
                    far = target + seq["end"] - seq["start"]
                    placements.append((seq, target))
                    needed = max(needed, far)
                    # Later groups stack behind this one.
                    far -= dest.start
                    runs_to[seq["obj"]] = max(runs_to.get(seq["obj"], far), far)

            # The room first, THEN land in it: grown afterwards, the
            # destination's landed keys would sit inside the next shot's span.
            # Up, never nearest: the destination encloses what lands in it.
            end = self.store.snap(needed, "up")
            if end - dest.end > _EPS:
                ended = dest.end
                self._open_tail(dest, end)
                self._push_past_last(dest, ended, objects)
                follow()
            # A move is a copy whose originals are then taken out.
            sent: Dict[str, set] = {} if copy else self._authored_keys()
            for seq, target in placements:
                if seq["kind"] == "audio":
                    self._move_audio_sequence(seq, target - seq["start"])
                    continue
                self._yield_bound_samples(
                    dest_shot_id, seq, target, all_=seq["obj"] not in held
                )
                self._copy_sequence(seq, target, sent)
            if not copy:
                self._take_out(sent, {claim for claim in put if claim[1] in groups})
            for sid in {dest_shot_id} | (set() if copy else set(groups) - {None}):
                # What landed here is this shot's, motion or not.
                self._recompute_shot_objects(
                    sid, only=objects, keep=objects if sid == dest_shot_id else ()
                )

        # A safety net for anything the arithmetic could not predict (audio
        # whose carrier resolved differently, a curve that refused a move).
        # Its end alone: nothing lands before the start, and a sound that ran
        # in over it already is no reason to push the shots before.
        self.extend_shot_to_fit(dest_shot_id, edge="trailing")
        self.reconcile_system_edits()

    @contextlib.contextmanager
    def _standing_clear(self, shot_id: int):
        """The one rule behind every edit that replaces or adds to what
        *shot_id* holds: no other shot plays anything else after it.

        Inside the block *shot_id* stands a frame clear of the shots it
        touches, and it and each shot beside it key the pose they play on the
        bounds that face (:meth:`_pin_bound_poses`).  After it the frame closes
        again where the two poses agree (the closing rule of every slide,
        :meth:`_closing_slide_start`), and a key put in that holds nothing
        where it came to lie is cut (:meth:`_absorb_new_claims`).  Yields the
        claims of the poses put in (:meth:`_bound_claims`), but for one a shot
        closes on: the frame they shared was its own."""
        one = self.store.snap(1.0) or 1.0
        with self._content_batch(), self.store.batch_update():
            had = self._bound_claims()
            shots = self.sorted_shots()
            at = [s.shot_id for s in shots].index(shot_id)
            beside = shots[max(0, at - 1) : at + 2]
            touching = {s.shot_id for s in beside[1:] if self._is_flush(s)}

            def shifted(frames: float, floors: Dict[int, float]):
                """Each shot of *touching* that many frames on, with all after it."""
                by, on = {}, 0.0
                for shot in self.sorted_shots():
                    if shot.shot_id in touching:
                        on += frames + floors.get(shot.shot_id, 0.0)
                    by[shot.shot_id] = on
                return ShotPlanner.plan_shift(self.store, by)

            self._run_plan(shifted(one, {}))
            pins = [
                (float(getattr(a, edge)), a.shot_id, edge)
                for pair in zip(beside, beside[1:])
                for a, edge in zip(pair, ("end", "start"))
            ]
            stood = had | {c for c in self._bound_claims() if c[2] == "end"}
            if self._scene_available() and pins:
                self._pin_bound_poses(
                    self._content_objects(), (-_FAR, _FAR), pins, moving=True
                )
            try:
                yield self._bound_claims() - stood
            finally:
                closed, _apart = self._close_flush_seams(partial(shifted, -one))
                with contextlib.suppress(ShotBoundaryConflict):
                    self._run_plan(closed)
                self._absorb_new_claims(had)

    def _yield_bound_samples(self, shot_id: int, seq, target: float, all_: bool) -> None:
        """Cut what the system keyed to hold a bound of *shot_id* where *seq*
        lands from *target* on: it gives way to the keys that land.  *all_*: of
        an object the shot held nothing of, anywhere."""
        lo, hi = target - _KEY_TOL, target + seq["end"] - seq["start"] + _KEY_TOL
        if all_:
            lo, hi = -_FAR, _FAR
        for key, curve in self._object_curves(seq["obj"], seq.get("attr")):
            for t, owner, _edge in self.ledger.key_records(key):
                if owner == shot_id and lo <= t <= hi:
                    self._cut_sample(curve, t, self.ledger, key, keep=1)

    def _by_shot(self, seq: Dict[str, Any]) -> List[Dict[str, Any]]:
        """*seq* as one sequence for each shot, and each gap, its named keys stand
        in: an edit moves each by a distance of its own.  A key on a frame two
        shots share goes with the one named beside it."""
        shots = self.sorted_shots()
        parts: List[List[float]] = []
        there: set = set()  # where every key of the last part stands
        for t in sorted(seq.get("times") or ()):
            places = {s.shot_id for s in shots if s.start - _EPS <= t <= s.end + _EPS}
            places = places or {("gap", sum(s.start < t for s in shots))}
            there &= places
            if not there:
                parts.append([])
                there = places
            parts[-1].append(t)
        if len(parts) < 2:
            return [seq]
        return [dict(seq, times=part, start=part[0], end=part[-1]) for part in parts]

    def _push_past_last(self, shot, ended: float, objects) -> None:
        """The keys *objects* have after the last shot make room for what it grew
        by, from *ended* on, as a shot after it would."""
        if shot.end - ended <= _EPS or shot.shot_id != self.sorted_shots()[-1].shot_id:
            return
        for key, curve in list(self._keyed_curves(objects)):
            after = self._key_times(curve, (ended + _KEY_TOL, _FAR))
            self._shift_keys(key, curve, after, shot.end - ended)

    def _authored_keys(self) -> Dict[str, set]:
        """The keys a behavior wrote, as :meth:`copy_attribute_keys` leaves them
        out of what it sends: its build places them, so no move takes one
        (:meth:`looks_on`)."""
        led = self.ledger
        return {
            key: {(t, None) for t in self._key_times(curve) if led.owns_authored(key, t)}
            for key in led.authored_curves()
            if (curve := self._curve_for_key(key)) is not None
        }

    def _take_out(self, sent: Dict[str, set], put: set) -> None:
        """Cut the originals of the keys *sent* (:meth:`copy_attribute_keys`), and of
        the poses *put* on their shots' bounds (:meth:`_standing_clear`) those
        they gave: not one a behavior wrote or the system held before, nor one on
        a frame two shots share, which is the neighbor's pose too."""
        led = self.ledger
        seams = [shot.start for shot in self.shots if self._is_flush(shot)]
        for key, went in sent.items():
            times = {t for t, _landing in went}
            curve = self._curve_for_key(key)
            if curve is None:
                continue
            gone = [t for t in times if not led.owns_any(key, t)]
            keyed = self._key_times(curve)
            for t, owner, edge in led.key_records(key):
                ahead = [k for k in keyed if (k > t if edge == "start" else k < t)]
                beside = ahead[0 if edge == "start" else -1] if ahead else None
                if (key, owner, edge) in put and beside in times:
                    gone.append(t)
            for t in gone:
                if self._nearest_index(seams, t) is None:
                    self._cut_sample(curve, t, led, key, keep=1)

    def _leave_shot(self, seq: Dict[str, Any], shot_id: Optional[int]) -> None:
        """Before *seq* leaves *shot_id*: the poses it gave the shots beside it
        are keyed on the facing bounds (:meth:`_hold_neighbour_poses`), and the
        keys it leaves behind keep the slopes they play into the shot's own
        content (:meth:`_freeze_left_behind`), so the shot plays the same up to
        its last stayed key."""
        if shot_id is None or seq["kind"] != "anim":
            return
        lo, hi = seq["start"], seq["end"]
        seams = [shot.start for shot in self.shots if self._is_flush(shot)]
        # A key on a frame two shots share stays, the rest of the run goes.
        inset = [
            -_KEY_TOL if self._nearest_index(seams, t) is None else _KEY_TOL
            for t in (lo, hi)
        ]
        window = lo + inset[0], hi - inset[1]
        self._freeze_left_behind([seq["obj"]], window, attr=seq.get("attr"))
        self._hold_neighbour_poses(
            shot_id,
            [seq["obj"]],
            window,
            attr=seq.get("attr"),
            crossing=False,
            moving=True,
        )

    @staticmethod
    def _plan_bounds(plan) -> Dict[int, Tuple[float, float]]:
        """``{shot_id: (start, end)}`` of *plan* -- a :class:`MovePlan`'s moves'
        new bounds, or a bounds dict as it is."""
        if isinstance(plan, dict):
            return plan
        return {sid: (m.new_start, m.new_end) for sid, m in plan.moves.items()}

    def _close_flush_seams(
        self,
        make_plan: Callable[[Dict[int, float]], Any],
        seams: Optional[Callable[[Any], List[Tuple[int, int]]]] = None,
        poses: Optional[Callable[[int, int], tuple]] = None,
        keep: Optional[Callable[[List[Tuple[int, int]]], List[bool]]] = None,
    ):
        """Build an op's plan with every seam it closes decided: flush where
        the two poses agree, kept as a straight cut where they differ --
        exactly one frame apart, no empty frame between the shots, the gap
        hold stepping the transition (the user's words, 2026-10-12).

        The maintainer's rule (2026-10-11) for every op that closes a seam to
        gap 0 -- a delete, the scoped gap collapse, a respace to 0, a band
        move, a slide, a Ctrl edge, Move to Shot's landing: one frame holds
        one pose, so a seam whose two poses differ keeps a frame of its own,
        and the op is never refused and never re-times a shot.  "Poses" are
        keyed AND held -- the value each curve plays there, read by the DCC
        (:meth:`_poses_differ`) before anything moves.  A widened seam can
        move what follows it, so the plan is asked again until no new seam
        closes; a seam left apart re-closes on a later op only once its poses
        agree.  The seams kept apart -- kept as straight cuts -- are reported in
        one info line (:meth:`_report_straight_cuts`).

        Parameters:
            make_plan: ``{shot_id: frames} -> plan``, the op's own planner
                (a :class:`MovePlan`, or ``{shot_id: (start, end)}``) with a
                floor on the gap BEFORE each named shot.
            seams: ``plan -> [(prev_id, next_id), ...]``, the seams the op
                closes; default :meth:`ShotPlanner.closing_seams` -- flush
                once the plan applies, apart now.
            poses: ``(prev_id, next_id) -> [(frame_a, frame_b, objects),
                ...]``, where each side's pose is read now (any pair that
                differs keeps the seam apart); default the previous shot's
                end and the next one's start, every content curve
                (``objects`` ``None``).
            keep: ``[(prev_id, next_id), ...] -> [bool, ...]``, the op's own
                further reason a seam keeps its frame though its poses agree
                (:meth:`respace`: its gap holds keys, :meth:`_seams_hold_keys`);
                default none.

        Returns:
            ``(plan, {shot_id: frames})`` -- the plan to apply and the seams
            it keeps apart.
        """
        one = self.store.snap(1.0) or 1.0
        widen: Dict[int, float] = {}
        why: Dict[int, str] = {}  # each kept seam's reason, for the report
        plan = make_plan(widen)
        if not self._scene_available():
            return plan, widen
        asked: set = set()
        for _ in range(len(self.store.shots)):
            if seams is not None:
                found = seams(plan)
            else:
                found = ShotPlanner.closing_seams(self.store, self._plan_bounds(plan))
            todo = [pair for pair in found if pair not in asked]
            if not todo:
                break
            asked.update(todo)
            clash = []
            kept = keep(todo) if keep is not None else [False] * len(todo)
            for (prev_id, next_id), differ, held in zip(
                todo, self._seam_poses_differ(todo, poses), kept
            ):
                if differ or held:
                    clash.append(next_id)
                    why[next_id] = "poses differ" if differ else "gap holds keys or a sound"
            if not clash:
                break
            for sid in clash:
                widen[sid] = one
            plan = make_plan(widen)
        if widen:
            self._report_straight_cuts(widen, why)
        return plan, widen

    def _report_straight_cuts(self, widen: Dict[int, float], why: Dict[int, str]):
        """The one info line naming the seams :meth:`_close_flush_seams` kept
        apart, by reason -- "kept as straight cuts": no empty frame sits
        between the two shots, the gap hold steps the transition (maintainer
        2026-10-12)."""
        shots = self.sorted_shots()
        groups: Dict[str, List[str]] = {}
        for i, shot in enumerate(shots):
            if shot.shot_id in widen and i > 0:
                groups.setdefault(why.get(shot.shot_id, "poses differ"), []).append(
                    f"{shots[i - 1].name}|{shot.name}"
                )
        count = sum(len(v) for v in groups.values())
        _log.info(
            "%d seam%s kept as %s %s",
            count,
            "" if count == 1 else "s",
            "a straight cut" if count == 1 else "straight cuts",
            "; ".join(
                f"({reason}): {', '.join(names)}" for reason, names in groups.items()
            ),
        )

    def _seams_hold_keys(self, pairs: List[Tuple[int, int]]) -> List[bool]:
        """Per seam ``(prev_id, next_id)``: whether the gap between the two
        shots holds the animator's keys now (:meth:`_gaps_keyed`), or a sound
        starts in it, which would start in the next shot.

        The further reason :meth:`respace` and a slide
        (:meth:`_closing_slide_start`) keep a seam's frame.  A gap's keys are
        retimed into its new width, and a width of 0 is refused -- that would
        cut or stack the animator's keys -- so a seam closed flush over a
        keyed gap left the keys where they were, and the shot after played
        them: a production scene pulled into Blender with its stepped keys,
        a respace to 0 played A04 0.0012 off.  One frame apart, the keys keep
        a gap to be retimed into (a slide's: :meth:`_retime_closing_gap`).
        """
        windows = []
        for prev_id, next_id in pairs:
            prev, nxt = self.shot_by_id(prev_id), self.shot_by_id(next_id)
            windows.append((prev.end + _KEY_TOL, nxt.start - _KEY_TOL))
        return [
            keyed or bool(self._sounds_between(lo - 2 * _KEY_TOL, hi))
            for keyed, (lo, hi) in zip(self._gaps_keyed(windows), windows)
        ]

    def _sounds_between(self, lo: float, hi: float) -> List[Tuple[float, str]]:
        """``(start, track)`` of each sound that starts from *lo* on, before *hi*."""
        events = self._audio_events().items()
        return sorted((t, k) for k, clips in events for t, _stop in clips if lo <= t < hi)

    def _retime_gap_sounds(self, lo: float, hi: float, new_lo: float, width: float) -> None:
        """The gap from *lo* to *hi* is about to be *width* wide, from *new_lo*: where
        the shot after would come to lie on the start of a sound in it, all of them are
        squeezed into what is left, as its keys are, each to a whole frame.  A track
        has one start a frame: the second of two stays."""
        if width >= hi - lo - _EPS or not self._sounds_between(new_lo + width, hi):
            return
        taken, last = set(), math.ceil(width - _EPS) - 1
        for start, track in self._sounds_between(lo + _KEY_TOL, hi):
            at = math.floor((start - lo) * width / (hi - lo) + _EPS)
            to = new_lo + max(min(max(at, 1), last), 0)
            if (track, to) not in taken:
                taken.add((track, to))
                clip = {"kind": "audio", "obj": track, "start": start, "end": start}
                self._move_audio_sequence(clip, to - start)

    def _seam_poses_differ(self, pairs, poses=None) -> List[bool]:
        """:meth:`_poses_differ` for seams ``[(prev_id, next_id), ...]``: each
        read where *poses* says (``(frame_a, frame_b, objects)``), default the
        previous shot's end and the next shot's start over the whole content.
        One DCC read per object set."""
        asks: List[tuple] = []  # (seam index, object key, (frame_a, frame_b))
        for n, (prev_id, next_id) in enumerate(pairs):
            if poses is not None:
                reads = poses(prev_id, next_id)
            else:
                prev, nxt = self.shot_by_id(prev_id), self.shot_by_id(next_id)
                reads = [(prev.end, nxt.start, None)]
            for frame_a, frame_b, objects in reads:
                key = None if objects is None else tuple(sorted(objects))
                asks.append((n, key, (float(frame_a), float(frame_b))))
        out: List[bool] = [False] * len(pairs)
        for key in {k for _n, k, _f in asks}:
            mine = [a for a in asks if a[1] == key]
            got = self._poses_differ(
                [f for _n, _k, f in mine], None if key is None else list(key)
            )
            for (n, _k, _f), differ in zip(mine, got):
                out[n] = out[n] or bool(differ)
        return out

    def _hold_neighbour_poses(
        self,
        shot_id: int,
        objects: Iterable[str],
        window: Tuple[float, float],
        attr: Optional[str] = None,
        crossing: bool = True,
        moving: bool = False,
        cut: bool = False,
    ) -> int:
        """Pin, before content of *objects* inside *window* leaves *shot_id*,
        the pose each shot beside it plays on its facing bound
        (:meth:`_pin_bound_poses`): the previous shot's end, the next shot's
        start.  A seam shared with *shot_id* is pinned too -- the frame is the
        neighbor's once *shot_id* is gone (the delete's cut leaves a flush
        closing sample to the next shot), and where the next shot then lands is
        the closing rule's (:meth:`_close_flush_seams`).  *crossing*: so is
        every curve crossing *window* keyless, which a delete's closing would
        re-time; a move closes nothing and leaves those alone.  *moving*: as an
        order change asks it (:meth:`_pin_bound_poses`), of every curve whose
        pose is about to change beside these bounds.  *cut*: the keys in
        *window* are deleted next.

        The one rule (maintainer 2026-10-10): an op on one shot never changes
        what another plays inside its own span.  The keys leaving were the
        neighbors' too wherever a curve's segment crossed into them -- the
        ramp out of the previous shot's last key, the value the leaving shot's
        last key held over every shot after it.  Measured 2026-10-11 on a
        production assembly at gap 10: deleting "A01_2" left "A02" playing
        KEYS 78 units off over all 81 of its frames, deleting "C01" moved
        "C02"'s SOLENOID by 7.2 over 256; at gap 0 the delete handed "A02"
        the deleted shot's closing pose -- KEYS 80 off.

        Returns the number of keys pinned.
        """
        shots = self.sorted_shots()
        idx = next((i for i, s in enumerate(shots) if s.shot_id == shot_id), None)
        objects = list(objects or ())
        if idx is None or not objects:
            return 0
        prev = shots[idx - 1] if idx > 0 else None
        nxt = shots[idx + 1] if idx + 1 < len(shots) else None
        pins: List[Tuple[float, int, str]] = []
        if prev is not None:
            pins.append((float(prev.end), prev.shot_id, "end"))
        if nxt is not None:
            pins.append((float(nxt.start), nxt.shot_id, "start"))
        if not pins:
            return 0
        if cut:  # the start first: keyed, it may close the hold an end stands in
            pins.reverse()
        return self._pin_bound_poses(
            objects,
            (float(window[0]), float(window[1])),
            pins,
            attr=attr,
            crossing=crossing,
            moving=moving,
            cut=cut,
        )

    def _animator_run(self, seq: Dict[str, Any]) -> None:
        """Narrow *seq*, in place, to the animator's own keys inside it.

        A run's drawn extent is its MOTION, and motion can run on into a
        sample the system planted for a bound -- a pin follows its bound, so
        it is never content to send (:meth:`_animator_times_in`).  Measured
        2026-10-11 on a production assembly at gap 0: a clip ending on the
        next shot's claimed start pin, on the shared frame, read as content
        from AFTER the destination; Move to Shot appended it behind the
        destination's own, the curve's last pose became the moved block's
        and the shot after played it -- KEYS 78 units off over all 81 frames.

        A key selection (``"times"``), an audio clip and a run with no key of
        the animator's in it are left as they are, and a run is only ever
        narrowed: read a key-time tolerance wide, so a key ON an end (stored
        single-precision in Blender) still holds that end.  In place, like
        :meth:`_absorb_gap_overhang`: the caller's dict reports what moved.
        """
        if seq["kind"] != "anim" or seq.get("times"):
            return
        lo, hi = seq["start"], seq["end"]
        tol = self.ledger.eps
        own = self._animator_times_in(seq["obj"], seq.get("attr"), (lo - tol, hi + tol))
        if own:
            seq["start"], seq["end"] = max(lo, min(own)), min(hi, max(own))

    def _absorb_gap_overhang(self, seq: Dict[str, Any], dest_start: float) -> None:
        """Widen a head-bound *seq* over its own keys hanging in the gap.

        A run's keys that continue past its shot's end into the gap facing
        the destination are the run's own overhang -- the on-ramp of a pulse
        whose train sits in the destination, a fade-out -- and the panel
        cannot even select them (nothing draws a gap key).  Left behind, they
        would sit AFTER the landed run in time and the ramp between them
        would flip: measured on a production assembly, an on-ramp
        ``2279 (0) -> 2288 (1)`` moved by its first key alone read
        ``2288 (1) -> 2295 (0)``, a flicker at the shot start.

        Only a pure overhang is taken: if any key of the run's curves lies
        between the run and the destination INSIDE a shot (the rest of the
        source shot, a shot in between), those gap keys belong to that later
        run and *seq* is left as it is.  Samples the system itself wrote for
        a shot bound (the ledger's claimed keys -- a seam hold at the source's
        end) are nobody's run: they neither pin the overhang nor travel
        (:meth:`_animator_times_in` reports the animator's keys only).
        """
        if seq.get("kind") != "anim":
            return
        eps = 1e-3
        lo, hi = seq["end"] + eps, dest_start - eps
        if hi <= lo:
            return
        found: List[float] = list(
            self._animator_times_in(seq["obj"], seq.get("attr"), (lo, hi))
        )
        if not found:
            return
        shots = self.store.shots
        if any(sh.start - eps <= t <= sh.end + eps for t in found for sh in shots):
            return
        seq["end"] = max(found)
        if seq.get("times") is not None:
            seq["times"] = sorted(set(seq["times"]) | set(found))

    # ---- fit / trim / extend ----------------------------------------------

    def fit_shot_to_content(
        self,
        shot_id: int,
        mode: str = "fit",
        edge: str = "both",
        reach: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Resize a shot's boundaries to its sequence content, rippling neighbors.

        Mode controls direction:
            ``"fit"`` — boundaries snap exactly to content (both expand and
                contract as needed).
            ``"trim"`` — only contract empty space; boundaries move *inward*
                and never past content.
            ``"extend"`` — only expand to enclose out-of-range content;
                boundaries move *outward* and never inward.

        *edge* restricts which end may move: ``"both"`` (default),
        ``"leading"`` (head only) or ``"trailing"`` (tail only).

        *reach* bounds how far outside the shot the ``"extend"`` / ``"fit"``
        probe looks, in frames, and widens it to BOTH gaps: the user's
        "extend to the keys I set" gesture, whose keys sit just past either
        bound.  ``None`` (the default, the implicit auto-extend) keeps the
        envelope rule -- the trailing gap only, the leading gap belonging to
        the previous shot (see :meth:`_key_extent`).  A neighbor's span is
        never read either way.

        Neighboring shots ripple by the head/tail deltas so spacing is
        preserved.  Scene edits are batched (:meth:`_content_batch`).

        Returns:
            ``(head_delta, tail_delta)`` — the amount the start/end moved.

        Raises:
            ValueError: If *shot_id* does not exist, or *mode* or *edge* is
                none of its values.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")
        self._check_choice("mode", mode, ("fit", "trim", "extend"))
        self._check_choice("edge", edge, ("both", "leading", "trailing"))

        sequences = self.collect_shot_sequences(shot_id)

        # ``sequences`` reports MOTION: ``collect_object_segments`` drops hold
        # spans so a clip reads as the animation it plays rather than as the
        # frames it occupies.  A BOUND may not move past a key, though — so
        # the in-bounds KEY extent is folded in beside the motion extent.
        # Without it a shot whose tail is a long hold read as empty at the
        # end: the trim put the bound in front of keys that then stayed
        # behind while the downstream ripple pulled the next shot's content
        # back on top of them.  Measured on a production assembly, "Step 4.1"
        # [991, 1590] collected motion out to 1313 while two of its members
        # hold keys to 1533, and one trailing trim moved "Step 4.8" from 1605
        # to 1328 — interleaving two shots' animation on six curves.
        #
        # For "extend" / "fit" the probe must ALSO look outside the current
        # range, which ``collect_shot_sequences`` clips away, to reveal
        # overrun.
        probe_outside = mode in ("extend", "fit")
        inner_start, inner_end, outer_start, outer_end, on_bound = self._key_extent(
            shot, probe_outside, reach=reach
        )

        probes = (inner_start, outer_start, outer_end)
        if not sequences and all(v is None for v in probes):
            return 0.0, 0.0

        seq_start = min(s["start"] for s in sequences) if sequences else None
        seq_end = max(s["end"] for s in sequences) if sequences else None

        def _combine(agg, *vals):
            present = [v for v in vals if v is not None]
            return agg(present) if present else None

        content_start = _combine(min, seq_start, inner_start, outer_start)
        content_end = _combine(max, seq_end, inner_end, outer_end)

        if mode == "extend":
            # One-sided rescue: content that drifted entirely past ONE edge
            # leaves the other side None — substituting the shot's own
            # boundary keeps extend usable in exactly the case it exists
            # for (enclosing out-of-range content).
            if content_start is None:
                content_start = shot.start
            if content_end is None:
                content_end = shot.end

        if content_start is None or content_end is None:
            return 0.0, 0.0

        if mode == "trim":
            content_start = max(shot.start, content_start)
        if mode != "extend" and edge != "trailing":
            content_start = self._opening(shot, content_start, sequences)

        if mode == "trim":
            new_start = max(shot.start, content_start)
            new_end = min(shot.end, content_end)
        elif mode == "extend":
            new_start = min(shot.start, content_start)
            new_end = max(shot.end, content_end)
        else:  # "fit"
            new_start = content_start
            new_end = content_end

        # What none of the shot's members plays, another object may.
        new_start, new_end = self._stopped_shrink(
            shot,
            shot.start if edge == "trailing" else new_start,
            shot.end if edge == "leading" else new_end,
            say=True,
        )

        # Outward: rounded to the NEAREST frame, a start could land past the
        # first key and an end short of the last -- fractional content is what
        # a retime leaves (a trim put "Step 4.1"'s start at 985 over a key at
        # 984.556, handing that key to the neighbor's envelope).  The edge
        # *edge* excludes is not snapped at all: it does not move.
        new_start = (
            shot.start if edge == "trailing" else self.store.snap(new_start, "down")
        )
        new_end = shot.end if edge == "leading" else self.store.snap(new_end, "up")
        if abs(new_start - shot.start) < _EPS and abs(new_end - shot.end) < _EPS:
            return 0.0, 0.0
        return self._fit_edges(shot, new_start, new_end, on_bound)

    @_edits(
        lambda self, shot, new_start, new_end, **_: self._edge_reach(
            shot.shot_id, new_start, new_end
        )
    )
    def _fit_edges(
        self, shot, new_start: float, new_end: float, on_bound: list
    ) -> Tuple[float, float]:
        """The writing half of :meth:`fit_shot_to_content`: *shot*'s edges on
        its content, the shots past each rippled."""
        shot_id, old_start, old_end = shot.shot_id, shot.start, shot.end
        head_delta = new_start - old_start
        tail_delta = new_end - old_end

        with self._content_batch():
            # A redundant key sitting ON a bound that is moving inward goes
            # first (see _key_extent), then the shot's own samples follow the
            # shrinking bounds BEFORE the neighbors ripple onto the frames it
            # is giving up.  A GROWING edge waits for the reconcile after the
            # ripple: with carry_gap the frames it uncovers are still the
            # gap's until the ripple has moved that content away.
            self._cut_passed_bound_keys(
                on_bound, old_start, old_end, new_start, new_end
            )
            # What each side plays across a moved edge, pinned (and a flush
            # shrink's closing), as a plain edge edit does it -- a grow from
            # its new bound (below).
            closing = self._hold_edge_neighbours(
                shot, new_start, new_end, grow_from_new=True
            )
            self._reconcile_pending_bounds(
                shot_id,
                new_start if head_delta > _EPS else old_start,
                new_end if tail_delta < -_EPS else old_end,
            )
            # Before the bounds are written, as :meth:`resize_shot_bounds` does:
            # a seam reads as one only while both its shots stand on it.
            # A GROWING edge ripples from the NEW bound: everything beyond
            # what the shot now covers moves, and the keys it grew over stay
            # where they are -- enclosed, which is the whole point of an
            # extend.  Rippled from the OLD bound (carry_gap's reading of "the
            # pivot's trailing gap rides"), the very keys the grow reached for
            # rode away with the neighbor and landed outside the shot again:
            # measured, extending "S0" [0, 50] over its gap key at 55 grew the
            # shot to 55 and moved the key to 60.  A SHRINKING edge ripples
            # from the new bound too: the frames given up are empty by now
            # (:meth:`_hold_edge_neighbours`), and a key left on the old bound
            # is the pose the gap opens or closes on.
            if "end" in closing:
                closing["end"]()
            elif abs(tail_delta) > _EPS:
                self.ripple_downstream(shot_id, new_end, tail_delta)
            if "start" in closing:
                closing["start"]()
            elif abs(head_delta) > _EPS:
                self.ripple_upstream(shot_id, new_start, head_delta)
            shot.start = new_start
            shot.end = new_end
            self.store.rebase_takes(shot, old_start, old_end)  # its content stayed

        # reconcile, not just enforce: this moved a shot BOUND, which is exactly
        # when a boundary sample the system created has to follow it or be
        # cleaned up.
        self.reconcile_system_edits()
        self.store.mark_dirty()
        return head_delta, tail_delta

    def trim_shot_to_content(
        self, shot_id: int, edge: str = "both"
    ) -> Tuple[float, float]:
        """Shrink shot boundaries inward so they exactly enclose content.

        Empty leading/trailing space is removed; downstream/upstream shots
        ripple to preserve their spacing.  *edge* narrows the operation to
        one end — ``"leading"`` or ``"trailing"`` — leaving the other where
        the animator put it.
        """
        return self.fit_shot_to_content(shot_id, mode="trim", edge=edge)

    def content_end(self, shot_id: int) -> Optional[float]:
        """Where Trim Trailing Space puts *shot_id*'s end, changing nothing
        (:meth:`trim_shot_to_content`, ``edge="trailing"``): the last frame of
        its content inside its range -- the sequences it plays and every key
        it holds (the system's bound samples are no content), and what an
        object it does not list plays there -- snapped up as the trim snaps.
        What Assess reports as the shot's unused tail (``ShotManifest.assess``).

        Returns:
            The frame, or ``None`` when the shot holds nothing the sequencer
            reads (a trim leaves it as it is).

        Raises:
            ValueError: No shot with *shot_id*.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")
        bounds = self._content_bounds(shot)
        if bounds is None:
            return None
        return self.store.snap(
            self._stopped_shrink(shot, shot.start, bounds[1])[1], "up"
        )

    def _content_bounds(self, shot: ShotBlock) -> Optional[Tuple[float, float]]:
        """``(first, last)``: the frames *shot*'s content spans inside its
        range, read as the trim reads them (:meth:`fit_shot_to_content`): the
        sequences it plays and every key it holds, a hold's head and tail
        included (:meth:`_key_extent`), snapped outward.  ``None`` when it
        holds nothing the sequencer reads.  Behind :meth:`content_end` and
        the room a negative pad may take back (:meth:`_empty_room`)."""
        first, last, _out_start, _out_end, _on_bound = self._key_extent(shot, False)
        sequences = self.collect_shot_sequences(shot.shot_id)
        starts = [s["start"] for s in sequences]
        ends = [s["end"] for s in sequences]
        if first is not None:
            starts.append(first)
        if last is not None:
            ends.append(last)
        if not starts or not ends:
            return None
        snap = self.store.snap
        return (
            snap(max(shot.start, min(starts)), "down"),
            snap(min(shot.end, max(ends)), "up"),
        )

    def _opening(
        self, shot: ShotBlock, first: float, sequences: Optional[list] = None
    ) -> float:
        """*first*, the frame *shot*'s content was read to open on -- read past
        the start (:meth:`_first_past_start`) where that is it and the pose
        there is not the shot's own: a flush seam's one sample is the shot
        before's, and a start no member is keyed on holds the system's.
        *sequences*: the shot's (:meth:`collect_shot_sequences`), once read."""
        on_start = (shot.start - _KEY_TOL, shot.start + _KEY_TOL)
        if not on_start[0] <= first <= on_start[1] or not (
            self._is_flush(shot)
            or not any(
                self._animator_times_in(obj, None, on_start) for obj in shot.objects
            )
        ):
            return first
        return self._first_past_start(shot, sequences)

    def _stopped_shrink(
        self,
        shot: ShotBlock,
        new_start: float,
        new_end: float,
        say: bool = False,
        sounds: bool = False,
    ) -> Tuple[float, float]:
        """*shot*'s wanted bounds, each edge moving in held where the frames it
        would give up play something (:meth:`_shrink_stop`): the neighbor
        lands on those frames, for every object in the scene.  An edge with
        no shot beyond it is not held, as nothing lands there.  *sounds*: a
        clip holds an edge too (:meth:`_sound_stop`), for bounds not read off
        the shot's sequences.  *say*: what held an edge goes in an info line."""
        wanted = {"start": new_start, "end": new_end}
        shots = self.sorted_shots()
        ids = [s.shot_id for s in shots]
        for edge, new, shrinks in (
            (
                "start",
                new_start,
                new_start > shot.start + _EPS and shot.shot_id != ids[0],
            ),
            ("end", new_end, new_end < shot.end - _EPS and shot.shot_id != ids[-1]),
        ):
            if not shrinks:
                continue
            stops = [self._shrink_stop(shot, new, edge)]
            if sounds:
                stops.append(self._sound_stop(shot, new, edge))
            stops = [stop for stop in stops if stop is not None]
            if not stops:
                continue
            stop = (max if edge == "end" else min)(stops, key=lambda at: at[0])
            wanted[edge] = stop[0]
            if say:
                _log.info(
                    "%s: its %s stays at frame %g, where %s plays.",
                    shot.name,
                    edge,
                    *stop,
                )
        return wanted["start"], wanted["end"]

    def _shrink_stop(
        self, shot: ShotBlock, new: float, edge: str
    ) -> Optional[Tuple[float, str]]:
        """``(frame, object)``: how far *shot*'s *edge* can move in toward
        *new* before it passes something an object plays, listed by the shot
        or not; ``None`` where nothing plays in between.

        Only a keyed change counts: a key that goes on holding the pose the
        edge plays now is room, and so is motion no key in between shapes.  An
        end stops on the key its last pose is reached at.  A start stops where
        its first pose is left: on the key motion runs from, or on the one
        that changes a held pose -- unless that pose is keyed on the start and
        is the shot's own (no flush shot before it), so its opening."""
        lo, hi = (new, shot.end) if edge == "end" else (shot.start, new)
        if hi - lo <= _KEY_TOL or not self._scene_available():
            return None
        flush = self._is_flush(shot)
        stops = []
        for obj, times, plays in self._curves_keyed_in(
            self._content_objects(), (lo - _KEY_TOL, hi + _KEY_TOL)
        ):
            inside = [t for t in times if t > lo + _KEY_TOL]
            spans = list(zip([lo, *inside], [*inside, hi]))
            pose = plays(hi if edge == "end" else lo)
            if edge == "end":
                spans.reverse()
            moving = next((s for s in spans if not self._holds(plays, *s, pose)), None)
            if moving is None:
                continue
            if edge == "end":
                if inside:
                    stops.append((min(moving[1], inside[-1]), obj))
                continue
            opens = len(times) > len(inside)  # keyed on the start
            keyed = opens or moving[0] > lo  # the span starts on a key
            if opens and not flush:
                at = lo
            elif keyed and not self._holds(
                plays, moving[0], moving[1] - _KEY_TOL, pose
            ):
                at = moving[0]  # moving from there, not a held change
            else:
                at = moving[1]
            stops.append((at, obj))
        if not stops:
            return None
        return (max if edge == "end" else min)(stops, key=lambda stop: stop[0])

    @staticmethod
    def _holds(
        plays: Callable[[float], float], lo: float, hi: float, pose: float
    ) -> bool:
        """Whether a curve with no key between the frames *lo* and *hi* holds
        *pose* over them.  Equal keys are not enough, as their tangents can
        bulge the curve between them: it is read at up to three frames in
        between too, which a cubic cannot bulge past unseen."""
        steps = min(4, max(1, math.ceil(hi - lo - _KEY_TOL)))
        return all(
            abs(plays(lo + (hi - lo) * i / steps) - pose) <= _POSE_TOL
            for i in range(steps + 1)
        )

    def _sound_stop(
        self, shot: ShotBlock, new: float, edge: str
    ) -> Optional[Tuple[float, str]]:
        """``(frame, track)``: how far *shot*'s *edge* can move in toward
        *new* before it passes the start or end of a clip, where a trim stops
        (:meth:`_content_bounds`); ``None`` where there is none.  Passed, that
        event would ripple with the neighbor, and the clip move in its own
        shot, or change its length.  A clip that runs on past both sides of
        the frames given up (music) holds nothing."""
        lo, hi = (new, shot.end) if edge == "end" else (shot.start, new)
        stops = []
        # Read a frame further: a clip with no end of its own is given the
        # range's, which is not to be taken for one on *hi*.
        for clip in self._collect_audio_sequences(lo, hi + 1.0):
            start, end = clip["start"], clip["end"]
            if edge == "end":
                if lo + _EPS < start < hi - _EPS or lo + _EPS < end <= hi + _EPS:
                    stops.append((min(end, hi), clip["obj"]))
            elif lo - _EPS <= start < hi - _EPS or lo + _EPS < end < hi - _EPS:
                stops.append((max(start, lo), clip["obj"]))
        if not stops:
            return None
        return (max if edge == "end" else min)(stops, key=lambda stop: stop[0])

    def extend_shot_to_fit(
        self, shot_id: int, edge: str = "both", reach: Optional[float] = None
    ) -> Tuple[float, float]:
        """Expand shot boundaries outward to enclose all of its sequences.

        If sequences extend past the current head or tail, the shot grows
        to cover them and neighboring shots ripple outward.  *edge* limits
        the growth to one end; *reach* (frames) is the user's "extend to the
        keys I set" form -- keys within *reach* of either bound, in the gaps
        only (see :meth:`fit_shot_to_content`).
        """
        return self.fit_shot_to_content(shot_id, mode="extend", edge=edge, reach=reach)

    # ---- per-object key motion --------------------------------------------

    def move_object_keys(
        self,
        obj: str,
        old_start: float,
        old_end: float,
        new_start: float,
    ) -> List[str]:
        """Offset all keyframes of *obj* that fall within [old_start, old_end]
        so the segment begins at *new_start*.

        Parameters:
            obj: Object name.
            old_start: Original first frame of the segment.
            old_end: Original last frame of the segment.
            new_start: Desired first frame after the move.

        Returns:
            The behaviors whose keys in the segment stayed where they were
            (:meth:`looks_on`).
        """
        looks = self.looks_on(obj, old_start, old_end)
        self.move_attribute_keys(
            obj, None, new_start - old_start, window=(old_start, old_end)
        )
        return looks

    def looks_on(
        self, obj: str, lo: float, hi: float, attr: Optional[str] = None
    ) -> List[str]:
        """The behaviors holding a key on *obj*'s curves (*attr*'s, or every
        one) inside ``[lo, hi]``, sorted.

        A key a behavior wrote (the ledger's ``authored`` claims) is placed
        by its build, over its take.  An edit of one object's own keys (its
        clip scaled or moved, an attribute's row, a key dragged) leaves the
        takes on their frames, so it leaves those keys too: moved with the
        rest, the next build would only put them back.  The hosts' movers
        hold them; this names them for whoever reports the edit.  A whole
        shot's edit carries them, its takes going with it.
        """
        mine = set(self._ledger_curves(obj, attr))
        if not mine:
            return []
        return sorted(
            {
                name
                for crv, keys in self.ledger.authored_in(lo, hi).items()
                if crv in mine
                for _, name in keys
            }
        )

    def only_looks_on(
        self, obj: str, lo: float, hi: float, attr: Optional[str] = None
    ) -> bool:
        """True when every key of *obj* (*attr*'s curves, or all) inside
        ``[lo, hi]`` is a behavior's: an edit of the object's own keys there
        has nothing to move (:meth:`looks_on`), and asks for no room."""
        mine = set(self._ledger_curves(obj, attr))
        led = self.ledger
        held = sum(
            1
            for crv, keys in led.authored_in(lo, hi).items()
            if crv in mine
            for t, _ in keys
            if not led.owns_key(crv, t)  # a bound's sample is no animator key
        )
        if not held:
            return False
        window = (lo - led.eps, hi + led.eps)
        return len(self._animator_times_in(obj, attr, window)) <= held

    def _shot_at(
        self, t: float, dt: float = 0.0, shots: Optional[List[ShotBlock]] = None
    ) -> Optional[int]:
        """The shot a key at *t* is edited as part of: the one holding it.  On
        a seam two flush shots share, the one a move by *dt* goes into -- the
        later shot for a move right, else the earlier -- so a seam key moved
        into a shot grows none.  *shots*: :meth:`sorted_shots`, read once by a
        caller asking for many keys."""
        hits = [
            s.shot_id
            for s in (self.sorted_shots() if shots is None else shots)
            if s.start - _KEY_TOL <= t <= s.end + _KEY_TOL
        ]
        return hits[-1 if dt > 0 else 0] if hits else None

    def _plan_key_edits(
        self, edits: Iterable[Tuple[Any, str, List[Tuple[float, float, float]]]]
    ) -> Tuple[Dict[Any, Tuple[list, list]], Dict[int, tuple], set, int]:
        """Sort an edit of keys by hand -- a graph's move, scale or typed
        value -- into what it writes on each curve.

        A key a behavior wrote takes a new value but no new frame: its build
        places it (:meth:`looks_on`).  A curve named twice (two objects that
        share it) is one curve, and each of its keys is edited once.

        Parameters:
            edits: ``[(curve, ledger key, [(t, dt, dv), ...]), ...]``.

        Returns:
            ``(curves, extents, left, count)``: ``{curve: ([(t, dv), ...],
            [(t, new t, shot_id), ...])}``, the values and the moves;
            ``{shot_id: (lo, hi)}``, where the moved keys of a shot land; the
            behaviors whose keys kept their frames; and the keys edited.
        """
        curves: Dict[Any, Tuple[dict, dict]] = {}
        extents: Dict[int, tuple] = {}
        left: set = set()
        count = 0
        shots = self.sorted_shots()
        for curve, key, rows in edits:
            values, moves = curves.setdefault(curve, ({}, {}))
            for t, dt, dv in rows:
                at, new = round(t, 6), t + dt
                look = abs(dt) > _EPS and self.ledger.behavior_at(key, t)
                if look:
                    left.add(look)
                if abs(dv) > 1e-9:
                    values[at] = (t, dv)
                elif look:
                    continue
                count += 1
                if look or abs(dt) <= _EPS or at in moves:
                    continue
                shot_id = self._shot_at(t, dt, shots)
                moves[at] = (t, new, shot_id)
                if shot_id is not None:
                    lo, hi = extents.get(shot_id, (new, new))
                    extents[shot_id] = (min(lo, new), max(hi, new))
        planned = {
            c: (list(v.values()), list(m.values())) for c, (v, m) in curves.items()
        }
        return planned, extents, left, count

    @_edits(
        lambda self, obj, old_time, attr_name, eps, **_: [
            (old_time - eps, old_time + eps, obj, attr_name)
        ]
    )
    def move_stepped_keys(
        self,
        obj: str,
        old_time: float,
        new_time: float,
        attr_name: Optional[str] = None,
        eps: float = 1e-3,
    ) -> None:
        """Move a point (stepped) clip: the key(s) at *old_time* it stands for.

        A main-track point clip is a MARK (:meth:`_point_segment`): an
        animator's key on a member that holds still in its shot, drawn from
        that object's content channels whether the key steps or not.  So the
        drag moves exactly what the mark was drawn from -- each content
        curve whose own key at *old_time* the shot shows as a mark
        (:meth:`_point_clip_curves`) -- and nothing it did not draw.  The rule
        used to live in each DCC, and they disagreed: mayatk moved only keys
        with a ``step`` out-tangent, so a mark on a plain key (a Move to Shot
        arrival) dragged nothing while the shot still grew to enclose the
        drop; blendertk moved every fcurve keyed on that frame, channels the
        mark never drew included.

        *attr_name* (a sub-row clip) narrows the move to that channel, whose
        keys at *old_time* all go.  Each moves as any other key does
        (:meth:`_shift_keys`): its record and its claims with it, a pose in
        its way pushed clear.  One a behavior wrote stays where its build
        placed it (:meth:`looks_on`).
        """
        if abs(new_time - old_time) < _EPS:
            return
        shot = next(
            (
                s
                for s in self.sorted_shots()
                if s.start - eps <= old_time <= s.end + eps
            ),
            None,
        )
        for key, curve in self._point_clip_curves(obj, old_time, attr_name, shot, eps):
            if not self.ledger.owns_authored(key, old_time):
                self._shift_keys(key, curve, [old_time], new_time - old_time)

    @_edits(
        lambda self, shot_id, obj, old_start, old_end, new_start: [
            (old_start, old_end, obj),
            # A frame more: a landing on a seam steps the bound past it.
            *self._edge_reach(
                shot_id, new_start - 1, new_start + old_end - old_start + 1, grow=True
            ),
        ]
    )
    def move_object_in_shot(
        self,
        shot_id: int,
        obj: str,
        old_start: float,
        old_end: float,
        new_start: float,
    ) -> List[str]:
        """Move one object's keys within a shot, expanding the shot and
        rippling downstream shots when the clip exceeds shot boundaries.

        The shot grows to ENCLOSE the landing, by the rule a key or sub-row
        clip drag grows by (``ShotStore.enclosing_bounds``): outward to whole
        frames, and one frame past a contiguous seam the landing would sit on
        when the object holds a key there -- rounded and unstepped, a clip
        onto the seam opened the neighbor on the dragged pose.

        Parameters:
            shot_id: Shot the object belongs to.
            obj: Object name to move.
            old_start: Original first frame of the object segment.
            old_end: Original last frame of the object segment.
            new_start: Desired first frame after the move.

        Returns:
            The behaviors whose keys in the segment stayed where they were
            (:meth:`looks_on`).
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")
        if self.only_looks_on(obj, old_start, old_end):
            return self.looks_on(obj, old_start, old_end)  # nothing to move

        new_start = self.store.snap(new_start)
        grown_start, grown_end = self.store.enclosing_bounds(
            shot_id,
            new_start,
            new_start + (old_end - old_start),
            self._object_key_probe(obj),
        )

        # Boundaries FIRST, keys second.  Expanding past the next shot's
        # start ripples that shot through its envelope, and a key already
        # landed at/past the envelope's start is swept a SECOND time -- the
        # clip travels the drag distance plus the ripple.  Measured on a
        # production assembly: a segment dragged +20 past the shot end came
        # out +38, its keys interleaved with the next shot's and their
        # auto tangents recomputed flat in the new neighborhood.  Before the
        # move the keys still sit at their old times inside the pivot, which
        # the ripple plan excludes, so nothing can reach them.  (The per-key
        # drag path orders it the same way.)
        #
        # The neighbors first, the shot's own bounds after: a touching
        # neighbor is told by the bound it shares, and a ripple refused for
        # colliding poses has changed nothing.
        prior_start, prior_end = shot.start, shot.end
        if grown_start < prior_start - _EPS:
            self.ripple_upstream(shot_id, prior_start, grown_start - prior_start)
        if grown_end > prior_end + _EPS:
            self.ripple_downstream(shot_id, prior_end, grown_end - prior_end)
        if (grown_start, grown_end) != (prior_start, prior_end):
            shot.start, shot.end = grown_start, grown_end
            self.store.rebase_takes(shot, prior_start, prior_end)  # its content stayed
            self.store.mark_dirty()

        # Move the object's keys into the room just opened for them.
        looks = self.move_object_keys(obj, old_start, old_end, new_start)
        # A bound may have moved and the seam may have: a boundary sample
        # follows its bound or is cleaned up, and a hold the system stepped
        # is released where it no longer belongs and applied where it now
        # does.
        self.reconcile_system_edits()
        return looks

    # ---- whole-shot moves -------------------------------------------------

    def move_shot(self, shot_id: int, new_start: float) -> None:
        """Move an entire shot (all object keys) to *new_start*, rippling downstream.

        The shot's duration is preserved.  All keyframes belonging to
        the shot's objects are shifted by the same delta.  Downstream
        shots are then shifted to maintain their original spacing
        relative to this shot's end.

        Parameters:
            shot_id: The shot to move.
            new_start: Desired new start frame.
        """
        self.slide_shot(shot_id, new_start, direction="downstream")

    def _clamp_slide_start(self, shot, new_start: float, rippled: Optional[str]):
        """Hold *new_start* inside the room the neighbors are NOT making.

        A slide moves the shot whole and ripples ONE side, or neither — so
        the other side has to hold.  Without that the pivot slides straight
        over its neighbor and the store ends up with two shots claiming one
        span, which makes key ownership (and every envelope derived from it)
        ambiguous: exactly the corruption the inner gap-edge drag already
        guards against, reached instead through the gesture that moves a
        whole shot.  Measured on a production assembly: an outer gap drag
        pulled "Step 4.8" 212 frames earlier, from [1605, 2180] to
        [1393, 1968], while "Step 4.4" [1373, 1605] — which the downstream
        ripple never touches — stayed put, so the two shots shared 212 frames
        and the panel drew "Step 4.4" ending mid-content.

        Parameters:
            shot: The shot being slid.
            new_start: The requested start frame.
            rippled: ``"downstream"``, ``"upstream"``, or ``None`` when
                neither side moves and both therefore hold.

        Returns:
            *new_start*, clamped against whichever side is not rippling.
        """
        sorted_s = self.sorted_shots()
        idx = next(
            (i for i, s in enumerate(sorted_s) if s.shot_id == shot.shot_id), None
        )
        if idx is None:
            return new_start
        # Tail first, head second: the head clamp wins a tie, so a shot with
        # nowhere to go stays put rather than swapping which neighbor it
        # overlaps.  (A shot that started inside valid bounds always has
        # room, so the two cannot actually conflict.)
        if rippled != "downstream" and idx + 1 < len(sorted_s):
            nxt = sorted_s[idx + 1]
            # Not just the span: the shot's content -- its trailing tail in
            # the gap included -- must stop short of the neighbor.  Measured
            # 2026-09-07: "Step 6" slid onto "Step 7" arrived with its
            # highlight lead-out (2131.2) inside Step 7's span, and the
            # landing-zone push then moved Step 7's keys by a different
            # delta, tearing the pulse.  A tail lands before the neighbor's
            # start; a shot with no tail may still close the gap entirely
            # (contiguous shots share their boundary sample).
            # The shot's own envelope, read by the ONE content scan
            # (:meth:`_key_extent`): its trailing gap up to the neighbor.
            # A second walk here would be the same question asked twice, and
            # would answer it differently -- it counted a flat bake's keys,
            # which are not content and block no slide.
            _s, _e, _os, outer_end, _ob = self._key_extent(shot, True)
            tail = [shot.end if outer_end is None else max(shot.end, outer_end)]
            # A sound that starts in the gap is the shot's too.
            for clips in self._audio_events().values():
                tail.extend(s for s, _stop in clips if shot.end < s < nxt.start - _EPS)
            reach = max(tail)
            limit = nxt.start - (reach - shot.start)
            if reach > shot.end + _EPS:
                limit -= 1.0
            new_start = min(new_start, limit)
        if rippled != "upstream" and idx > 0:
            new_start = max(new_start, sorted_s[idx - 1].end)
        return new_start

    def slide_shot(
        self,
        shot_id: int,
        new_start: float,
        direction: str = "downstream",
        _enforce: bool = True,
    ) -> float:
        """Slide a shot intact to *new_start*, rippling only in *direction*.

        Unlike :meth:`move_shot` which always ripples downstream, this
        method lets the caller choose which side of the timeline absorbs
        the displacement.  The shot's duration and internal keyframes
        are preserved (translated, not scaled).

        Parameters:
            shot_id: The shot to slide.
            new_start: Desired new start frame.
            direction: ``"downstream"`` ripples shots after this one;
                ``"upstream"`` ripples shots before this one; ``None``
                ripples neither -- the shot slides between its neighbors,
                clamped by both (a gap handle's plain drag).
            _enforce: If True (default), call :meth:`_enforce_gap_holds`
                after the operation.  Pass False when batching multiple
                edits and calling it once at the end.

        Returns:
            The start the shot has afterwards: *new_start*, short of it where
            a neighbor held the slide, its own where it had no room.  What a
            drag's release reads to say how far the shot went.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")

        # Snapped first: a sub-frame ask that rounds back onto the shot's own
        # start moves nothing.
        new_start = self._clamp_slide_start(shot, self.store.snap(new_start), direction)
        new_start = self._closing_slide_start(shot, new_start, direction)
        delta = new_start - shot.start
        if abs(delta) < _EPS:
            return shot.start
        self._slide(shot, new_start, delta, direction, _enforce)
        return self.shot_by_id(shot_id).start

    def _closing_slide_start(
        self, shot: ShotBlock, new_start: float, direction: Optional[str]
    ) -> float:
        """*new_start* for a slide, one frame short of a neighbor it would
        land flush on with a different pose (:meth:`_close_flush_seams`): the
        band move (``move_shot``), a gap handle's slide, the scoped gap
        collapse.  The slide's own layout (:meth:`_slid_bounds`) is the plan:
        the side that ripples keeps its gap, so only the other can close.
        A gap holding the animator's keys keeps its frame too, as a
        respace's does (:meth:`_seams_hold_keys`; maintainer 2026-10-12):
        the keys are retimed into it (:meth:`_retime_closing_gap`)."""
        delta = new_start - shot.start
        if abs(delta) < _EPS:
            return new_start
        shots = self.sorted_shots()
        idx = next(i for i, s in enumerate(shots) if s.shot_id == shot.shot_id)
        nxt = shots[idx + 1] if idx + 1 < len(shots) else None

        def layout(floors: Dict[int, float]) -> Dict[int, Tuple[float, float]]:
            start = new_start + floors.get(shot.shot_id, 0.0)
            if nxt is not None:
                start -= floors.get(nxt.shot_id, 0.0)
            return self._slid_bounds(shot, start - shot.start, direction)

        _plan, apart = self._close_flush_seams(layout, keep=self._seams_hold_keys)
        out = new_start + apart.get(shot.shot_id, 0.0)
        if nxt is not None:
            out -= apart.get(nxt.shot_id, 0.0)
        return out

    def _retime_closing_gap(
        self, left: ShotBlock, right: ShotBlock, new_lo: float, new_hi: float
    ) -> int:
        """The gap between *left* and *right* is about to become ``(new_lo,
        new_hi)``, the frame the closing rule kept for its keys
        (:meth:`_seams_hold_keys`) or one its keys end up in *right* by: the
        poses both bounds play are pinned (:meth:`_pin_bound_poses`), the keys
        retimed into that width at the gap's left edge, as a respace retimes them
        (:meth:`_retime_closing_gaps`; maintainer 2026-10-12, "same as respace"),
        then carried to *new_lo* when that edge moves -- a Shift edge growing
        *left*'s end (:meth:`set_shot_edge`).  Left where they were, a slid shot
        landed over them and played them; pushed ahead of it, a curve keyed all
        along moved in every shot before.  Before anything else moves.  Returns
        the curves retimed (0: no key of the gap in the way, or none in it)."""
        if not self._scene_available():
            return 0
        lo, hi = left.end, right.start
        width = new_hi - new_lo
        one = self.store.snap(1.0) or 1.0
        if hi - lo <= one + _KEY_TOL or width <= -_EPS:
            return 0  # no gap to close
        self._retime_gap_sounds(lo, hi, new_lo, width)
        content = self._content_objects()
        landed_on = (new_hi - _KEY_TOL, hi - _KEY_TOL)
        if width > one + _EPS and (
            new_hi >= hi
            or not any(
                self._key_times(curve, landed_on)
                for _key, curve in self._keyed_curves(content)
            )
        ):
            return 0  # one the edit keeps open, its keys clear of *right*
        if not self._seams_hold_keys([(left.shot_id, right.shot_id)])[0]:
            return 0
        self._pin_bound_poses(
            content,
            (lo + _KEY_TOL, hi - _KEY_TOL),
            [(lo, left.shot_id, "end"), (hi, right.shot_id, "start")],
        )
        done = self._retime_closing_gaps(
            [GapRetime(left.shot_id, right.shot_id, lo, hi, max(0.0, width), 0.0)]
        )
        if done and abs(new_lo - lo) > _EPS:
            # Strictly inside the retimed width: neither bound's key goes.
            self._move_content_keys(content, lo, lo + width, new_lo - lo, lo_open=True)
        return done

    def _slid_bounds(self, shot, delta: float, direction: Optional[str]) -> dict:
        """``{shot_id: (start, end)}`` once *shot* has slid by *delta* and the
        *direction* side rippled with it."""
        shots = self.sorted_shots()
        idx = next(i for i, s in enumerate(shots) if s.shot_id == shot.shot_id)
        moving = [shot]
        if direction == "downstream":
            moving += shots[idx + 1 :]
        elif direction == "upstream":
            moving += shots[:idx]
        snap = self.store.snap  # as the planner lands them
        return {s.shot_id: (snap(s.start + delta), snap(s.end + delta)) for s in moving}

    @_edits(
        lambda self, shot, new_start, direction, **_: self._reach(
            shot.shot_id, direction == "upstream", direction == "downstream", new_start
        )
    )
    def _slide(self, shot, new_start, delta, direction, enforce):
        """The move behind :meth:`slide_shot`: the shot and the side that ripples
        with it as ONE plan, in one content batch."""
        with self._content_batch():
            moving = self._slid_bounds(shot, delta, direction)
            self._run_plan(ShotPlanner.plan_shift(self.store, dict.fromkeys(moving, delta)))
        if enforce:
            self._enforce_gap_holds()
        self.store.mark_dirty()

    def ripple_downstream(self, shot_id: int, after_frame: float, delta: float) -> None:
        """Shift all shots starting at or after *after_frame* by *delta*.

        Routes through :class:`ShotPlanner` and :meth:`_run_plan` so the
        whole downstream topology is resolved before any keyframe is touched
        -- preventing envelope collisions between moved and not-yet-moved
        shots.  The public ripple entry point for callers outside the
        sequencer (settings panel, clip motion).

        Every moved shot's window is its envelope, so it moves WHOLE, and
        so does whatever is keyed between
        *after_frame* and the first moved shot -- the pivot's trailing gap.
        That is the user's rule for a BOUND change (2026-09-06: "only the
        current shot changes, everything else ripples"): a fade tail parked
        in the gap is "everything else".  Left behind, a grow swallowed it
        into the shot and a shrink landed the neighbor on it; a retime's
        stretched keys landed on it too (measured: one Shift drag merged 80
        keys away on every baked curve of the production assembly).  A
        sample ON *after_frame* in the gap stays with the pivot; the carry never
        cuts into a shot it moves, so a bound on or past the neighbor's start
        moves the neighbor whole.
        """
        plan = ShotPlanner.plan_ripple_downstream(
            self.store, shot_id, after_frame, delta, carry_gap=True
        )
        self._run_plan(plan)

    def ripple_upstream(self, shot_id: int, before_frame: float, delta: float) -> None:
        """Shift all shots ending at or before *before_frame* by *delta*.

        Routes through the plan/executor pair, as :meth:`ripple_downstream`
        (here the last moved shot's window is capped at a
        *before_frame* in its trailing gap, so the pivot keeps the sample on
        its bound; a bound on or before that shot's end moves it whole).
        """
        plan = ShotPlanner.plan_ripple_upstream(
            self.store, shot_id, before_frame, delta, carry_gap=True
        )
        self._run_plan(plan)

    @_edits(_plan_reach)
    def _run_plan(self, plan, retime_gaps: bool = False) -> None:
        """Write *plan*, which keeps the shots in their order: the one way there (but
        for :meth:`_remove_head_room`, which keys its own), so that no shot plays
        otherwise than before.

        The gaps that get wider or narrower, and the frames before the first shot,
        do not go along whole.  So, in this order: the plan is refused where it
        lands two poses on one frame; the pose a curve plays where such a gap
        begins and ends is keyed (:meth:`_hold_gaps`); the keys a shot comes to lie
        on are retimed into what is left (:meth:`_retime_closing_gap`,
        :meth:`_clear_ahead`); and the shots move (:meth:`_apply_plan`, which with
        *retime_gaps* does the gaps itself)."""
        if not plan.sequence and not plan.parked:
            return
        first = self.sorted_shots()[0]
        head = plan.moves.get(first.shot_id)
        gaps = self._changed_gaps(plan)
        if self._scene_available() and (gaps or head):
            closing = [gap for gap, *_sides, closes in gaps if closes or retime_gaps]
            ahead = GapRetime(-1, first.shot_id, -_FAR, first.start, 0.0, 0.0)
            self._refuse_collisions(plan, [ahead, *closing])
            if retime_gaps:
                for gap in closing:
                    self._retime_gap_sounds(gap.lo, gap.hi, gap.lo, gap.new_width)
                gaps = closing = []
            self._hold_gaps(gaps)
            for gap in closing:
                sides = self.shot_by_id(gap.left_id), self.shot_by_id(gap.right_id)
                self._retime_closing_gap(*sides, gap.lo, gap.lo + gap.new_width)
            if head:
                self._clear_ahead(first, head.new_start)
        self._apply_plan(plan, retime_gaps)

    def _hold_gaps(self, gaps) -> None:
        """Before *gaps* (:meth:`_changed_gaps`) change: key what each curve plays
        on a side of one it crosses keyless, where the shot after it opens, and
        where the one before closes if the curve has no key of its own in that one.
        One that has holds its last (:meth:`_enforce_gap_holds`).  Where the two
        touch it is one key, claimed as the end of the one before."""
        wanted, owners = [], {}
        for key, curve in self._keyed_curves(self._content_objects()) if gaps else ():
            times = self._key_times(curve)
            for gap, lo, hi, _closes in gaps:
                if not times or times[0] <= self.parked:
                    continue
                before = self.shot_by_id(gap.left_id)
                owners[key, hi] = gap.right_id, "start"
                frames = [hi]
                if hi - lo < _KEY_TOL:
                    owners[key, hi] = gap.left_id, "end"
                elif (gap.shrinks or gap.grows) and all(
                    self.ledger.owns_key(key, t)
                    for t in times
                    if before.start - _KEY_TOL <= t <= lo + _KEY_TOL
                ):
                    owners[key, lo] = gap.left_id, "end"
                    frames.append(lo)
                frames = [t for t in frames if ShotPlanner.keyless_seam(times, t)]
                if frames:
                    wanted.append((key, curve, sorted(frames)))
        for key, t in self._insert_pins(wanted)[0]:
            self.ledger.record_key(key, t, *owners[key, t], stays=True)

    def _clear_ahead(self, shot: ShotBlock, start: float) -> None:
        """Before *shot* opens at *start*, if it is the first: the keys before it
        stay, as a gap's do.  The pose it opens on is keyed on each curve that runs
        in from one, but for a curve whose own keys a drag has parked there
        (:attr:`parked`): it plays something else until they land.  The keys *shot*
        comes to lie on are retimed into what is left before it: from the last one
        it does not reach or, where it reaches them all, into the frame before it."""
        opens, content = shot.start, self._content_objects()
        if self._shot_before(shot) is not None or abs(start - opens) < _EPS:
            return
        keyed = [(key, crv, self._key_times(crv)) for key, crv in self._keyed_curves(content)]
        runs_in = [
            (key, curve, [opens])
            for key, curve, times in keyed
            if times and times[0] > self.parked and ShotPlanner.keyless_seam(times, opens)
        ]
        for key, t in self._insert_pins(runs_in)[0]:
            self.ledger.record_key(key, t, shot.shot_id, "start", stays=True)
        ahead = sorted(
            t for *_, times in keyed for t in times if self.parked < t < opens - _KEY_TOL
        )
        reached = bisect.bisect_left(ahead, start - _KEY_TOL)
        if reached == len(ahead):
            return
        lo = left = ahead[max(reached - 1, 0)]
        if not reached:
            left = start - min(self.store.snap(1.0) or 1.0, opens - lo)
        self._freeze_left_behind(content, (ahead[reached] - _KEY_TOL, opens - _KEY_TOL))
        gap = GapRetime(-1, shot.shot_id, lo, opens, start - left, 0.0)
        self._retime_closing_gaps([gap])
        self._move_content_keys(content, lo, lo + gap.new_width, left - lo)

    # ---- system-edit maintenance ------------------------------------------

    def _enforce_gap_holds(self) -> None:
        """Hold every inter-shot gap, and release the holds that no longer are.

        A gap must not contain interpolated motion, so the last key before it
        is held (a stepped / constant segment).  The release half is what
        keeps those from accumulating: a key the system held that is no
        longer the seam — because the boundary moved, the gap closed, the
        shot was deleted, or the animator dragged the key inward — gets its
        original interpolation back.  Only keys this system held are ever
        restored (see :meth:`_release_gap_holds`).

        A hold must stop where the next shot starts, so before one is written
        the next shot's start is pinned on the held curve
        (:meth:`_hold_pin_bounds`, written by :meth:`_pin_bound_keys`): a
        key at its current value there, so its animation cannot change.
        Without it the hold ran on to that shot's first key and replaced its
        opening frames -- measured in a fresh Blender 5.1 and mayapy alike, a
        no-op respace changed 4 frames of one shot and 6 of the next, by up to
        7.9 units, because only a respace that changed a gap's width pinned.  A shot's start pin is never held itself
        (:meth:`_holdable_seams`): the only key a curve has in that shot, it
        would hold the shot still from its first frame.

        Called automatically after every timeline-modifying operation, and
        idempotent: a second run finds every seam already held and every
        claim still wanted, so it writes nothing.

        Every pass offers every unheld seam its pin, and keeps no memory of
        the last: what a seam needs is read from the scene each time, so an
        edit made by any other path (a Graph Editor key, an undo, a reload)
        can never leave one skipped.  The :meth:`_insert_pins` hook is what
        has to be cheap where there is nothing to write -- measured 2026-10-11
        on a production assembly, a New Shot spent 1.0 of its 1.5 s in 190 pin
        writes that inserted nothing; a DCC declines those from one read of
        the curve.
        """
        if not self._scene_available():
            return
        raw = self._gap_hold_seams()
        seams = self._holdable_seams(raw)
        # A pin moves no seam, but a key a DCC puts ON a bound instead of
        # pinning beside it (its merge distance) can: read the seams again
        # while a pass changed anything.  Each pass also carries a keyless
        # crossing one gap on (:meth:`_through_pins`).
        for _pass in range(len(self.store.shots)):
            pins = self._hold_pin_bounds(seams)
            through = self._through_pins(raw, seams)
            for curve, want in through.items():
                pins[curve] = sorted(set(pins.get(curve, ())) | set(want))
            claimed = {c: self.ledger.key_times(c) for c in through}
            if not pins or not self._pin_bound_keys(pins):
                break
            self._keep_through_ends(through, claimed)
            raw = self._gap_hold_seams()
            seams = self._holdable_seams(raw)
        self._release_gap_holds(seams)
        self._apply_gap_holds(seams)

    def _through_pins(
        self, raw: Dict[str, list], held: Dict[str, list]
    ) -> Dict[str, List[Tuple[float, int, str]]]:
        """``{curve: [(frame, shot_id, edge), ...]}`` for each seam of *raw*
        that :meth:`_holdable_seams` dropped from *held*: a shot's start pin,
        the curve running on through that shot keyless and across the gap
        after it.  That shot's END and the next shot's START are pinned
        (:meth:`_pin_bound_keys`), so the crossing ends on the shot's own
        pose, the gap holds from there like any other (the next pass), and a
        ripple of what follows no longer re-times the segment.

        Unpinned, a ramp running on from a start pin -- a curve no member of
        the shot keys, held from the gap before -- was re-timed by every
        ripple past it: a trim played the next shot 1.2 off, and on SOL
        pulled into Blender a band move played the shots it crossed about 1.0
        off (the LCKR door ramp through 30 shots, a SCREWDRIVER ramp).
        """
        eps = self.ledger.eps
        shots = self.sorted_shots()
        out: Dict[str, List[Tuple[float, int, str]]] = {}
        for curve, times in raw.items():
            kept = held.get(curve, ())
            for t in times:
                if any(abs(t - k) <= eps for k in kept):
                    continue
                i = next(
                    (j for j, s in enumerate(shots) if abs(s.start - t) <= eps), None
                )
                if i is None or i + 1 >= len(shots):
                    continue
                shot, nxt = shots[i], shots[i + 1]
                if nxt.start - shot.end < _EPS:
                    continue  # flush: no gap to hold
                out.setdefault(curve, []).extend(
                    [
                        (float(shot.end), shot.shot_id, "end"),
                        (float(nxt.start), nxt.shot_id, "start"),
                    ]
                )
        return out

    def _keep_through_ends(
        self, through: Dict[str, list], claimed: Dict[str, List[float]]
    ) -> None:
        """Mark the END pins :meth:`_through_pins` just put in ``stays``: each
        is the shot's own pose on its end, so a later move of that end leaves
        it where it is (disowned) instead of carrying it off -- followed, a
        grow re-timed the shot's whole crossing (0.44 off).  *claimed*: each
        curve's claimed times before the pins went in; only new ones are
        marked."""
        led = self.ledger
        for curve, want in through.items():
            before = claimed.get(curve, ())
            for frame, shot_id, edge in want:
                if edge != "end" or any(abs(frame - t) <= led.eps for t in before):
                    continue
                for t, owner, e in led.key_records(curve):
                    if abs(t - frame) <= led.eps and (owner, e) == (shot_id, edge):
                        led.release_key(curve, t)
                        led.record_key(curve, t, owner, e, stays=True)

    def _hold_runs_through_shots(
        self, key_time: float, next_key: Optional[float]
    ) -> bool:
        """Whether a hold from a key at *key_time* to the curve's next key at
        *next_key* (``None``: none, the hold is the curve's own extrapolation)
        runs through the start of a shot -- what that shot plays, so a DCC's
        :meth:`_release_gap_holds` keeps it.

        A gap hold stops at the next shot's start, where it is pinned before
        it is written (:meth:`_hold_pin_bounds`).  A scene held before that
        pin existed has holds running on to the curve's next key, through
        every shot between, and those shots play the held pose: released,
        the restored interpolation re-timed all of them (measured
        2026-10-11 on a production assembly: a respace 10 -> 0 played a held
        door off its hold in 15 shots, by up to 1.22 in "C12", and the
        layout settled only on a second respace).  Kept, the claim still
        goes: the step is the shots' pose now, not a seam's.
        """
        if next_key is None:
            return False
        lo, hi = key_time + _KEY_TOL, next_key - _KEY_TOL
        return any(lo < s.start < hi for s in self.store.shots)

    def _holdable_seams(self, seams: Dict[str, list]) -> Dict[str, list]:
        """*seams* without the ones that are a claimed sample on a shot's START.

        The seam is the last key before the next shot, so a start sample is
        one only when it is the curve's sole key in its shot: the curve passes
        through that shot keyless and was pinned on its start to stop the
        previous gap's hold, or, where the shot before touches it, on the one key
        they share, claimed as that one's end (:meth:`_hold_gaps`).  It has no
        content there to hold, and stepped it would hold the shot still from its
        first frame.
        """
        eps, opens = self.ledger.eps, [s.start for s in self.store.shots]
        out: Dict[str, list] = {}
        for curve, times in seams.items():
            starts = [
                t
                for t, _owner, edge in self.ledger.key_records(curve)
                if edge == "start" or any(abs(t - s) <= eps for s in opens)
            ]
            kept = [t for t in times if not any(abs(t - s) <= eps for s in starts)]
            if kept:
                out[curve] = kept
        return out

    def _hold_pin_bounds(
        self, seams: Dict[str, list]
    ) -> Dict[str, List[Tuple[float, int, str]]]:
        """``{curve: [(frame, shot_id, "start"), ...]}`` -- where each seam's
        hold has to stop: the start of the shot after its gap, the first shot
        to start after the seam.

        A seam the ledger already holds is skipped: its key steps, so the span
        it opens is a hold, which no pin splits.
        """
        shots = self.sorted_shots()
        starts = [s.start for s in shots]
        eps = self.ledger.eps
        pins: Dict[str, set] = {}
        for curve, times in seams.items():
            for t in times:
                if self.ledger.owns_step(curve, t):
                    continue
                i = bisect.bisect_right(starts, t + eps)
                if not 0 < i < len(shots):
                    continue
                before, after = shots[i - 1], shots[i]
                if after.start - before.end < _EPS:
                    continue  # no gap: nothing is held here
                pins.setdefault(curve, set()).add(
                    (float(after.start), after.shot_id, "start")
                )
        return {curve: sorted(want) for curve, want in pins.items()}

    def _reconcile_pending_bounds(
        self, shot_id: int, new_start: float, new_end: float
    ) -> None:
        """Resolve *shot_id*'s claimed samples against the bounds it is ABOUT
        to have, before anything else moves onto the frames they sit on.

        A bound move on this shot is a ripple on its neighbors, and the
        ripple lands their keys on exactly the frames a shrinking bound just
        gave up — where this shot's own end/start samples still sit.  Run
        afterwards, the reconcile finds those samples wedged between the
        neighbor's arrivals: the frame the bound moved to is occupied, and
        the plateau test that would call the sample redundant now reads the
        NEIGHBOR's poses, so it is disowned and left behind as content of a
        shot that never authored it.

        Measured 2026-09-06 on the production assembly, and the report that
        found it ("when i trimmed step 3.1, Step 3.3 became broken -- namely
        the plug animation now jumps"): Trim Trailing Space on "Step 3.1"
        [81, 431] moved the end to 401 and rippled "Shot 3.3" to [416, 604];
        three plug curves kept the claimed 431 sample (0.0) between the landed
        421 (0.0) and 441 (-5.86), so a 20-frame ramp played as a hold and a
        10-frame ramp — 19 frames off on each of the three.  Run first, the
        same sample reads as the flat plateau it is (401 .. 446, both 0.0,
        stepped) and is cut.

        The four-way resolution is :meth:`_reconcile_boundary_keys`'s, called
        with the pending bounds; only this shot's claims are touched.
        """
        self._reconcile_boundary_keys(bounds={shot_id: (new_start, new_end)})

    def reconcile_system_edits(self, follow: bool = True) -> Dict[str, int]:
        """Release every shot-system write whose boundary has moved on.

        The single maintenance entry point, safe to call after any mutation:
        boundary samples follow their bound (or are cleaned up), then gap
        holds are released and re-applied at the current seams.

        Parameters:
            follow: ``False`` for an edit that moves a bound and NOTHING else
                (the Ctrl edge drag): a sample whose bound moved stays where
                it is instead of following (see :meth:`_reconcile_boundary_keys`).

        Returns:
            ``{"keys_moved", "keys_removed", "holds"}`` counts.
        """
        moved, removed = self._reconcile_boundary_keys(follow=follow)
        self._enforce_gap_holds()
        self._forget_deleted_behavior_curves()
        return {
            "keys_moved": moved,
            "keys_removed": removed,
            "holds": self.ledger.step_count,
        }

    def _forget_deleted_behavior_curves(self) -> int:
        """Forget the claims on every behavior curve the scene no longer has.

        The gap-hold and boundary passes forget their own registers' deleted
        curves; a curve holding only behavior keys (a highlight, a fade) is
        neither's, so its claims outlived it, and a key later set on a curve of
        that name at a claimed frame read as the tool's -- the next build
        could replace it.  Renamed claims are followed first
        (:meth:`_follow_unresolved_claims`), so a rename re-keys rather than
        forgets.  Returns how many curves were forgotten.
        """
        led = self.ledger
        self._follow_unresolved_claims(led.authored_curves())
        gone = [c for c in led.authored_curves() if self._curve_for_key(c) is None]
        for curve in gone:
            led.forget_curve(curve)
        return len(gone)

    # ---- resize -------------------------------------------------------------

    @_edits(
        lambda self, shot_id, obj, old_start, old_end, new_start, new_end: [
            (old_start, old_end, obj),
            *self._edge_reach(shot_id, new_start, new_end, grow=True),
        ]
    )
    def resize_object(
        self,
        shot_id: int,
        obj: str,
        old_start: float,
        old_end: float,
        new_start: float,
        new_end: float,
    ) -> List[str]:
        """Scale one object's keys and ripple-shift all downstream shots.

        Only the named *obj* is scaled.  Other objects in the same shot
        are untouched.  Downstream shots are shifted by the end-frame
        delta so the gap is preserved.

        A key a behavior wrote is not scaled (:meth:`looks_on`).

        Parameters:
            shot_id: Shot the object belongs to.
            obj: Object name to resize.
            old_start: Original first frame of the object segment.
            old_end: Original last frame of the object segment.
            new_start: Desired first frame after the resize.
            new_end: Desired last frame after the resize.  An inverted
                range is swapped, and one under a frame keeps a frame
                (:meth:`_floored_span`).

        Returns:
            The behaviors whose keys in the span stayed where they were
            (:meth:`looks_on`).
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")
        if self.only_looks_on(obj, old_start, old_end):
            return self.looks_on(obj, old_start, old_end)  # nothing to scale

        # Normalized as resize_shot does: a reversed span plays the keys
        # backwards.
        snap = self.store.snap
        new_start, new_end = sorted((snap(new_start), snap(new_end)))
        new_start, new_end = self._floored_span(old_start, old_end, new_start, new_end)

        # Ripple FIRST by however much the shot's envelope has to grow, then
        # scale: a key scaled past the old end into the neighbor's window
        # rode the ripple (the order :meth:`resize_shot` fixed the same way).
        prior_start = shot.start
        prior_end = shot.end
        grown_start = min(shot.start, new_start)
        grown_end = max(shot.end, new_end)
        head_delta = grown_start - prior_start
        if abs(head_delta) > _EPS:
            self.ripple_upstream(shot_id, prior_start, head_delta)
        delta = grown_end - prior_end
        if abs(delta) > _EPS:
            self.ripple_downstream(shot_id, prior_end, delta)

        # Scale only this object's keys, and of those only the animator's.
        looks = self.looks_on(obj, old_start, old_end)
        self.scale_object_keys(obj, old_start, old_end, new_start, new_end)
        shot.start = grown_start
        shot.end = grown_end
        # One object retimed: the takes keep their frames.
        self.store.rebase_takes(shot, prior_start, prior_end)
        self.reconcile_system_edits()
        self.store.mark_dirty()
        return looks

    @_edits(
        lambda self, shot_id, new_start, new_end, **_: self._reach(shot_id, on=False)
        + self._edge_reach(shot_id, new_start, new_end)
    )
    def resize_shot(
        self,
        shot_id: int,
        new_start: float,
        new_end: float,
        _enforce: bool = True,
    ) -> None:
        """Resize a shot to [new_start, new_end], scaling all keys and rippling.

        Both edges may move.  Keyframes are scaled from the old range
        into the new one.  Downstream shots are shifted by any change
        in the tail, and upstream shots are shifted by any change in
        the head.  A range under one frame keeps one, the edge that moved
        further giving way (:meth:`_floored_span`).

        Parameters:
            shot_id: ID of the shot to resize.
            new_start: Desired start frame.
            new_end: Desired end frame.
            _enforce: If True (default), call :meth:`_enforce_gap_holds`
                after the operation.  Pass False when batching multiple
                edits and calling it once at the end.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")

        new_start = self.store.snap(new_start)
        new_end = self.store.snap(new_end)
        # Same inversion normalization as resize_shot_bounds — inverted
        # bounds would store start > end and hand the retime an inverted
        # target range.
        if new_end < new_start:
            new_start, new_end = new_end, new_start
        old_start, old_end = shot.start, shot.end
        new_start, new_end = self._floored_span(old_start, old_end, new_start, new_end)
        if abs(new_start - old_start) < _EPS and abs(new_end - old_end) < _EPS:
            return

        # Every GROWING edge ripples FIRST, then the scale, then every
        # SHRINKING edge ripples: the scale must write into an empty span and
        # never reach a neighbor's keys.
        #
        # A grow vacates the room first.  A neighbor's move window is read
        # from ITS start, so a key scaled past the old end into that window
        # rode away with the ripple: measured, doubling [0, 50] to [0, 100]
        # beside a shot at 60 sent the key scaled to 80 on to 130.
        #
        # A shrink closes the room AFTER.  Rippled first, the neighbors --
        # and this shot's own trailing-gap content -- land inside the span its
        # content still occupies whenever the shrink is wider than the gap,
        # and the scale then retimes THEIR keys with its own.  Measured
        # 2026-09-19 on the production assembly: a -6 duration change pulled
        # the gap's baked keys onto the shot's own (the equal-pose merge cut
        # 3 keys from each of 80 curves) and compressed content into the
        # shot that belonged beyond it.
        tail_delta = new_end - old_end
        head_delta = new_start - old_start
        self._hold_beside(shot)
        first = self.sorted_shots()[0]
        self._clear_ahead(first, first.start + head_delta)
        # The retimed content fills the new span, its closing pose landing on
        # the new seam: the ripple's moment of gap is no split to pin
        # (:meth:`pending_bounds`).
        with self.pending_bounds({shot_id: (new_start, new_end)}):
            if tail_delta > _EPS:
                self.ripple_downstream(shot_id, old_end, tail_delta)
            if head_delta < -_EPS:
                self.ripple_upstream(shot_id, old_start, head_delta)

            self.scale_shot_keys(old_start, old_end, new_start, new_end)

        if tail_delta < -_EPS:  # a shot before has yet to follow: no gap to it
            with self.pending_bounds({shot_id: (min(old_start, new_start), new_end)}):
                self.ripple_downstream(shot_id, old_end, tail_delta)
        if head_delta > _EPS:
            with self.pending_bounds({shot_id: (new_start, new_end)}):
                self.ripple_upstream(shot_id, old_start, head_delta)
        shot.start = new_start
        shot.end = new_end
        # Retimed with the keys.
        self.store.rebase_takes(shot, old_start, old_end, scaled=True)

        if _enforce:
            # reconcile, not just enforce: this moved a shot BOUND, which
            # is exactly when a boundary sample the system created has to
            # follow it or be cleaned up.
            self.reconcile_system_edits()
        self.store.mark_dirty()

    @staticmethod
    def _floored_span(
        old_start: float,
        old_end: float,
        new_start: float,
        new_end: float,
        room: Tuple[Optional[float], Optional[float]] = (None, None),
    ) -> Optional[Tuple[float, float]]:
        """``(new_start, new_end)`` for a retime of ``[old_start, old_end]``,
        widened to the least span a retime leaves: one frame, or the old span
        where that is less, so a drag that shrinks never grows a shot.
        Retimed into none, every key would land on one frame and each curve
        keep one of them.  The edge that moved further gives way and stops
        that far from the other, as an editor's clip stops at its least
        length.

        Parameters:
            room: ``(lo, hi)``, the neighbors' facing bounds the span may
                not cross (``None``: open on that side).

        Returns:
            The span, or ``None`` when *room* cannot hold it either way.
        """
        floor = min(_RETIME_FLOOR, max(old_end - old_start, 0.0))
        if new_end - new_start >= floor - _EPS:
            return new_start, new_end
        lo, hi = room
        tries = [(new_start, new_start + floor), (new_end - floor, new_end)]
        if abs(new_end - old_end) < abs(new_start - old_start):
            tries.reverse()  # the start moved further: it gives way
        for start, end in tries:
            if (lo is None or start >= lo - _EPS) and (hi is None or end <= hi + _EPS):
                return start, end
        return None

    def _hold_beside(self, shot, opens: Optional[float] = None) -> None:
        """Before *shot* is retimed: :meth:`_hold_gaps` on both sides of it (*opens*:
        its new start, where the shot before stays).  A curve that crosses a bound
        keyless runs from a key the retime moves to one it does not, on the bound
        that stays put too; and the retime has a key there to keep the neighbor's
        half on."""
        shots, gaps = self.sorted_shots(), []
        for a, b in zip(shots, shots[1:]):
            if shot.shot_id in (a.shot_id, b.shot_id):
                start = opens if opens is not None and b is shot else b.start
                gap = GapRetime(a.shot_id, b.shot_id, a.end, b.start, start - a.end, 0.0)
                gaps.append((gap, a.end, b.start, False))
        self._hold_gaps(gaps)

    def _leave_seams(self, parted) -> None:
        """After a retime has pulled a shot off the one it touched, for each
        ``(old bound, new, that shot's id, its bound)``: that one gets back the key
        the two shared, whose outer half is its own (:meth:`scale_shot_keys`)."""
        for key, curve in self._keyed_curves(self._content_objects()) if parted else ():
            for old, new, owner, side in parted:
                times = self._key_times(curve)
                shared = [t for t in times if abs(t - new) < _KEY_TOL]
                if shared and ShotPlanner.keyless_seam(times, old):
                    self._copy_keys(key, curve, shared, old - new)
                    self.ledger.record_key(key, old, owner, side, stays=True)

    def _hold_edge_neighbours(
        self,
        shot,
        new_start: float,
        new_end: float,
        grow_from_new: bool = False,
        clear: bool = True,
    ) -> Dict[str, Any]:
        """Before a plain edge edit of *shot* to ``[new_start, new_end]``
        ripples its neighbors: what each side plays across every moved edge,
        pinned; and the ripple of each edge a FLUSH neighbor shrinks onto
        (``{"start": apply, "end": apply}``, each a callable running it; an
        edge left out takes the plain ripple).

        On each moved edge, every content curve is keyed
        (:meth:`_pin_bound_poses`, keyless crossings included) where *shot*
        keeps playing to -- its new bound for a shrink; for a grow its old
        one, or the new one when the ripple runs from there
        (*grow_from_new*, :meth:`fit_shot_to_content`: the keys the shot grew
        over stay with it), as far as the gap goes -- a bound past it stands
        among the neighbor's keys -- and on the neighbor's facing bound, each
        claimed for that bound.  A curve crossing the edge keyless ran from a key that stays
        to one the ripple moves, and both shots played it re-timed (BACKLOG
        2026-10-11: SOL "C02_2" 0.096 off over 55 frames after a flush
        shrink; across a gap, a ramp no member of the shot keys -- the gap
        hold never steps a shot's start pin -- played the next shot 1.2 off
        after a trim, "A02" 1.5 in the Blender pull).  A flush GROW is the
        split's to pin (:meth:`_reconcile_boundaries`).

        A flush shrink closes the seam again on the new bound: flush where
        *shot*'s pose there and the neighbor's on the old seam agree, a
        frame short where they differ -- the closing rule
        (:meth:`_close_flush_seams`, maintainer 2026-10-11), so there the
        neighbor moves one frame less than the edge.  The old seam's sample
        is the neighbor's from here: its claims are re-named for it, and the
        neighbor's window reaches over the frames *shot* gave up, so it
        rides.

        Those frames are cleared of every object's keys (*clear*; the caller
        stopped the edge where one plays, :meth:`_stopped_shrink`), a pose
        only they held keyed on the new bound first: left there, they stood
        among the keys the ripple lands.  The old bound's own keys are kept:
        they are the pose the gap opens or closes on, and ride."""
        shots = self.sorted_shots()
        idx = next(i for i, s in enumerate(shots) if s.shot_id == shot.shot_id)
        # (edge, before, after, where before closes, where after opens, flush)
        sides = []
        if idx + 1 < len(shots) and abs(new_end - shot.end) > _EPS:
            nxt = shots[idx + 1]
            flush = abs(nxt.start - shot.end) < _KEY_TOL
            grown = grow_from_new and new_end < nxt.start - _EPS
            close = new_end if grown else min(new_end, shot.end)
            if not (flush and new_end > shot.end):
                sides.append(("end", shot, nxt, close, nxt.start, flush))
        if idx > 0 and abs(new_start - shot.start) > _EPS:
            prev = shots[idx - 1]
            flush = abs(prev.end - shot.start) < _KEY_TOL
            grown = grow_from_new and new_start > prev.end + _EPS
            opening = new_start if grown else max(new_start, shot.start)
            if not (flush and new_start < shot.start):
                sides.append(("start", prev, shot, prev.end, opening, flush))
        plans: Dict[str, Any] = {}
        content = self._content_objects() if sides else []
        for edge, before, after, close, opening, flush in sides:
            # Flush, the old seam's sample changes sides: *shot*'s claim on it
            # is the neighbor's from here.
            if flush and edge == "end":
                self._rename_seam_claims(
                    opening, (shot.shot_id, "end"), (after.shot_id, "start")
                )
            elif flush:
                self._rename_seam_claims(
                    close, (shot.shot_id, "start"), (before.shot_id, "end")
                )
            pins = [(close, before.shot_id, "end"), (opening, after.shot_id, "start")]
            for pin in pins:
                self._pin_bound_poses(
                    content,
                    (pin[0] - _KEY_TOL, pin[0] + _KEY_TOL),
                    [pin],
                    crossing=True,
                )
            if clear and edge == "end" and new_end < shot.end - _EPS:
                self._clear_frames(content, new_end, shot.end, pins)
            elif clear and edge == "start" and new_start > shot.start + _EPS:
                self._clear_frames(content, shot.start, new_start, pins)
            if not flush:
                continue  # the plain ripple keeps the gap: nothing closes

            def layout(floors, edge=edge, after=after, close=close, opening=opening):
                floor = floors.get(after.shot_id, 0.0)
                if edge == "end":  # what follows comes back onto the new end
                    return ShotPlanner.plan_ripple_downstream(
                        self.store,
                        shot.shot_id,
                        close,
                        min(0.0, close - opening + floor),
                        carry_gap=True,
                    )
                return ShotPlanner.plan_ripple_upstream(  # what precedes comes on
                    self.store,
                    shot.shot_id,
                    opening,
                    max(0.0, opening - close - floor),
                    carry_gap=True,
                )

            pair = (before.shot_id, after.shot_id)
            plan, apart = self._close_flush_seams(
                layout,
                seams=lambda _plan, pair=pair: [pair],
                poses=lambda _p, _n, ab=(close, opening): [(ab[0], ab[1], None)],
            )

            # Landed flush, the seam's one sample is the shot before's (the
            # fencepost), whichever pin survived the merge.
            landing = (
                None
                if after.shot_id in apart
                else (close if edge == "end" else opening)
            )

            def apply(plan=plan, pair=pair, landing=landing):
                self._run_plan(plan)
                if landing is not None:
                    self._rename_seam_claims(
                        landing, (pair[1], "start"), (pair[0], "end")
                    )

            plans[edge] = apply
        return plans

    def _clear_frames(
        self, content: list, lo: float, hi: float, pins: List[Tuple[float, int, str]]
    ) -> None:
        """Cut the keys the animator set on *content* between the frames *lo*
        and *hi*, the poses only they held keyed on the bounds *pins* names
        first (:meth:`_pin_bound_poses`).  The system's own samples there are
        the reconcile's."""
        window = (lo + _KEY_TOL, hi - _KEY_TOL)
        if window[1] <= window[0]:
            return
        keyed = sorted({obj for obj, *_ in self._curves_keyed_in(content, window)})
        if not keyed:
            return
        # The start first: keyed, it may close the hold an end stands in.
        self._pin_bound_poses(keyed, window, pins[::-1], cut=True)
        self._freeze_left_behind(keyed, window)
        self._cut_content_keys(keyed, window)

    def _rename_seam_claims(
        self, frame: float, old: tuple, new: tuple, stays: Optional[bool] = None
    ) -> int:
        """Re-name every claim on *frame* made for ``old = (shot_id, edge)`` as
        ``new``'s, keeping whether it stays unless *stays* says: a seam sample
        changing sides (:meth:`_hold_edge_neighbours`), or a bound's sample
        that is the content's pose now (:meth:`add_shot_space`).  Returns the
        claims re-named."""
        renamed = 0
        for crv in self.ledger.keyed_curves():
            for t, owner, edge in self.ledger.key_records(crv):
                if abs(t - frame) > _KEY_TOL or (owner, edge) != tuple(old):
                    continue
                keep = self.ledger.key_stays(crv, t) if stays is None else stays
                self.ledger.release_key(crv, t)
                self.ledger.record_key(crv, t, new[0], new[1], stays=keep)
                renamed += 1
        return renamed

    @_edits(
        lambda self, shot_id, new_start, new_end, **_: self._edge_reach(
            shot_id, new_start, new_end
        )
    )
    def resize_shot_bounds(
        self,
        shot_id: int,
        new_start: float,
        new_end: float,
        _enforce: bool = True,
        clamp: bool = True,
    ) -> None:
        """Move a shot's boundaries to ``[new_start, new_end]`` WITHOUT
        touching its keyframes, rippling neighbors by the edge deltas.

        The counterpart to :meth:`resize_shot`: same envelope bookkeeping,
        but the shot's own content stays exactly where the animator put it.
        Dragging a shot edge means "this shot covers a different span",
        which is a far more common intent than retiming everything inside
        it — retiming is the Shift-modified gesture.

        A shrink cuts the keys in the frames it gives up: it stops where one
        plays something (see below), so those only hold a pose, which is kept
        (:meth:`_hold_edge_neighbours`).  With *clamp* off they are left where
        they are, outside the shot.

        EVERY edge move ripples the neighbors on that side by the same
        delta, so a gap keeps its width unless it is the thing being
        dragged: growing pushes them away, shrinking pulls them in behind
        the bound.  A shrink used to leave them where they were, which
        silently widened the adjacent gap on every resize — the one place
        a gap changed width without anyone asking it to.

        The ripple runs BEFORE the pivot's bounds are written, and that
        order is load-bearing in BOTH directions: a neighbor's move window
        is bounded by the pivot's boundary, so while that boundary is still
        the OLD one the window cannot reach the keys a shrink is about to
        strand.  Write the new bounds first and the window widens over them:
        measured on a two-shot scene sharing one curve, shrinking B's head
        from 60 to 80 swept B's own stranded key at 70 along with the
        upstream ripple, to 90.  Landing positions are unaffected — the
        neighbor ends one gap-width from the pivot's NEW bound either way,
        so a ripple can never run it onto the pivot.  Earlier still, this
        shot's own claimed bound samples are resolved against the bounds it
        is about to have (:meth:`_reconcile_pending_bounds`): the ripple lands
        the neighbor on exactly the frames a shrink gave up, and a sample
        still sitting there afterwards is stranded mid-content.

        Everything beyond the moved bound moves WHOLE: a neighbor's window
        is its envelope (its span and the gap after it), so its head keys and
        the lead-out hanging in the gap before a head grow ride with it, and
        a grow never claims what it covers.  The user's rule (2026-09-06):
        "we should only be modifying the current shot, everything else
        ripples unless ctrl is held" -- keeping the keys a bound is dragged
        over is Ctrl's gesture (the bound-only edge drag, which moves nothing
        else).  Measured on the production assembly with a claim in this
        path: Step 7's start dragged -30 moved Step 6 -30 but left its
        highlight lead-out (2131.2 .. 2142) where it was, inside Step 7; the
        end dragged +30 moved Step 8 +30 but left its first two keys behind.

        A shrink STOPS at the shot's content (*clamp*, the default): the bound
        never passes an animator's key of a curve that moves in the shot --
        the same rule :meth:`fit_shot_to_content` trims by, read from the same
        scan (:meth:`_key_extent`) -- nor a frame where an object the shot does
        not list plays something, or a sound starts or ends
        (:meth:`_stopped_shrink`).  Keys a bound
        passed used to be stranded where the neighbor's ripple then landed,
        interleaving two shots' animation; cutting content off to the neighbor
        is Ctrl's gesture, which moves nothing else.  The one key a shrink may
        pass is a redundant, unclaimed key sitting ON the bound (a disowned
        pin), which is cut as the bound goes by.

        Parameters:
            shot_id: ID of the shot to resize.
            new_start: Desired start frame.
            new_end: Desired end frame.
            _enforce: If True (default), call :meth:`_enforce_gap_holds`
                after the operation.
            clamp: Hold a shrinking bound at the shot's content (see above).
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")

        new_start = self.store.snap(new_start)
        new_end = self.store.snap(new_end)
        if new_end < new_start:
            new_start, new_end = new_end, new_start
        old_start, old_end = shot.start, shot.end
        on_bound: list = []
        if clamp and (new_start > old_start + _EPS or new_end < old_end - _EPS):
            first, last, _o1, _o2, on_bound = self._key_extent(shot, False)
            # Snapped OUTWARD, so the clamp never stops inside fractional
            # content (see fit_shot_to_content).
            if new_start > old_start + _EPS and first is not None:
                new_start = min(new_start, self._opening(shot, first))
            if new_end < old_end - _EPS and last is not None:
                new_end = max(new_end, last)
            new_start, new_end = self._stopped_shrink(
                shot, new_start, new_end, say=True, sounds=True
            )
            new_start = self.store.snap(new_start, "down")
            new_end = self.store.snap(new_end, "up")
        if abs(new_start - old_start) < _EPS and abs(new_end - old_end) < _EPS:
            return

        tail_delta = new_end - old_end
        head_delta = new_start - old_start

        # A redundant key ON a bound moving inward goes first, then the
        # shot's own samples follow the SHRINKING bounds BEFORE the
        # neighbors ripple onto the frames it is giving up
        # (:meth:`_reconcile_pending_bounds`).  A growing edge waits for the
        # reconcile after the ripple: with carry_gap the frames it uncovers
        # are still the gap's until the ripple has moved that content away.
        self._cut_passed_bound_keys(on_bound, old_start, old_end, new_start, new_end)
        # What each side plays across a moved edge is pinned first, and a
        # shrinking edge a neighbor is FLUSH with closes that seam again on
        # the new bound, under the closing rule -- before the pending
        # reconcile, which would move the old seam's sample with this shot's
        # bound when it is the neighbor's now.
        closing = self._hold_edge_neighbours(shot, new_start, new_end, clear=clamp)
        self._reconcile_pending_bounds(
            shot_id,
            new_start if head_delta > _EPS else old_start,
            new_end if tail_delta < -_EPS else old_end,
        )

        # Ripple BEFORE the pivot's bounds are written, in both directions
        # (see the docstring).  A shrink that stopped at the content ripples
        # from its new bound, as a trim does: what is left on the old one
        # opens or closes the gap.
        if "end" in closing:
            closing["end"]()
        elif abs(tail_delta) > _EPS:
            self.ripple_downstream(
                shot_id, min(old_end, new_end) if clamp else old_end, tail_delta
            )
        if "start" in closing:
            closing["start"]()
        elif abs(head_delta) > _EPS:
            self.ripple_upstream(
                shot_id, max(old_start, new_start) if clamp else old_start, head_delta
            )

        shot.start = new_start
        shot.end = new_end
        self.store.rebase_takes(shot, old_start, old_end)  # its content stayed

        if _enforce:
            # reconcile, not just enforce: this moved a shot BOUND, which
            # is exactly when a boundary sample the system created has to
            # follow it or be cleaned up.
            self.reconcile_system_edits()
        self.store.mark_dirty()

    @_edits(
        lambda self, shot_id, new_start, scale, **_: (
            self._reach(shot_id, on=False, opens=new_start) if scale else []
        )
    )
    def set_shot_edge(
        self,
        shot_id: int,
        new_start: Optional[float] = None,
        new_end: Optional[float] = None,
        scale: bool = False,
        push: bool = False,
    ) -> bool:
        """Move a shot's edge(s) with NOTHING rippling: the bound-only edit.

        Behind every edge gesture that moves no other shot -- Ctrl and Shift
        on a gap edge, Ctrl on the active shot's own edge, the inner edge of
        a gap-body drag.  The value is snapped through the store and clamped
        at the shot's opposite edge (zero duration is the floor; a retime
        keeps a frame, :meth:`_floored_span`): an edge dragged past the far
        one would store inverted bounds and hand :meth:`scale_shot_keys` an
        inverted range.

        ``scale=False`` moves the bound and leaves every key where it is, so
        the frames that change hands take their keys with them: an object
        moving in frames the shot gained becomes its member, and one whose
        motion there was its only motion in the shot that gave them up stops
        being that shot's (:meth:`_hand_over_members`).  ``scale=True``
        (Shift) retimes the shot's keys into the new span instead, and
        membership stands.

        Without *push* an edge stops at the neighbor on its side: the shot
        grows into the gap and no further, so at a gap of zero it cannot grow
        at all.  With *push* (the Ctrl drag of a shot's own edge, 2026-10-06:
        neither modifier "allows for me to drag to encompass keys in the
        adjacent shot so they become members of the current shot") the edge
        may cross the neighbor's facing bound, which gives way -- the
        neighbor shrinks, keeping at least one frame, and the keys it gave
        up are this shot's.  A neighbor FLUSH with the edge follows a shrink
        too, so the seam moves and the keys uncovered go to it rather than
        into a gap that was never there.  A retime never pushes: it writes
        keys across its new span, and the neighbor's would be among them.

        Callers reconcile the system's samples afterwards
        (:meth:`reconcile_system_edits`): the gap-body drag edits two edges
        before one reconcile.

        Parameters:
            shot_id: The shot whose edge moves.
            new_start: The start's new frame (``None``: it stays).
            new_end: The end's new frame (``None``: it stays).
            scale: Retime the shot's keys into the new span (Shift).
            push: Let the edge cross the neighbor's facing bound (Ctrl).

        Returns:
            ``True`` when any bound changed.

        Raises:
            ValueError: If *shot_id* does not exist.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")
        snap = self.store.snap
        push = push and not scale
        old_s, old_e = shot.start, shot.end
        ns = old_s if new_start is None else snap(new_start)
        ne = old_e if new_end is None else snap(new_end)
        if ns > ne:
            if new_start is not None and new_end is not None:
                # An inverted range, normalized as resize_shot_bounds does.
                ns, ne = ne, ns
            elif new_start is not None:
                ns = ne  # one edge past the other: zero duration is the floor
            else:
                ne = ns

        ordered = self.sorted_shots()
        idx = next(i for i, s in enumerate(ordered) if s.shot_id == shot_id)
        prev = ordered[idx - 1] if new_start is not None and idx > 0 else None
        nxt = (
            ordered[idx + 1] if new_end is not None and idx + 1 < len(ordered) else None
        )
        wanted_s = ns
        if prev is not None:
            ns = max(ns, prev.end if not push else min(prev.start + 1.0, prev.end))
        if nxt is not None:
            ne = min(ne, nxt.start if not push else max(nxt.end - 1.0, nxt.start))
        if ns > ne:
            # Both edges given, the span asked for lying wholly past a
            # neighbor: the clamp that held one edge carried it past the
            # other.  Zero duration at that neighbor's bound is the floor.
            if ns > wanted_s:
                ne = ns
            else:
                ns = ne
        prev_end = nxt_start = None  # the neighbors' new facing bounds
        if push and prev is not None:
            if ns < prev.end - _EPS or abs(prev.end - old_s) < _EPS:
                prev_end = ns
        if push and nxt is not None:
            if ne > nxt.start + _EPS or abs(nxt.start - old_e) < _EPS:
                nxt_start = ne
        if not scale:
            # An edge closing a GAP onto the neighbor's facing bound stops a
            # frame short where the two poses differ (the closing rule).  A
            # push past that bound is not a closing: the frames it takes are
            # the neighbor's content, one pose each.
            ns, ne = self._closing_edges(
                shot,
                prev if prev_end is None else None,
                nxt if nxt_start is None else None,
                ns,
                ne,
            )
        else:
            # A retime closing a gap that holds the animator's keys stops a
            # frame short too, and the keys are retimed into that frame
            # before the shot's own are (maintainer 2026-10-12, "same rule"):
            # left there, the retimed shot was written across them.
            ns, ne = self._closing_edges(shot, prev, nxt, ns, ne, retime=True)
            floored = self._floored_span(
                old_s,
                old_e,
                ns,
                ne,
                room=(
                    None if prev is None else prev.end,
                    None if nxt is None else nxt.start,
                ),
            )
            if floored is None:
                return False
            ns, ne = floored
        if abs(ns - old_s) < _EPS and abs(ne - old_e) < _EPS:
            return False

        if scale:
            self._hold_beside(shot, ns)
            if prev is not None and ns < old_s - _EPS:
                self._retime_closing_gap(prev, shot, prev.end, ns)
            if nxt is not None and ne > old_e + _EPS:
                self._retime_closing_gap(shot, nxt, ne, nxt.start)
            self._clear_ahead(shot, ns)
            self.scale_shot_keys(old_s, old_e, ns, ne)
            parted = [
                (old, new, beside.shot_id, side)
                for old, new, beside, side in ((old_s, ns, prev, "end"), (old_e, ne, nxt, "start"))
                if beside is not None and abs(getattr(beside, side) - old) < _KEY_TOL
            ]
            self._leave_seams([seam for seam in parted if abs(seam[0] - seam[1]) > _EPS])
        # (giver, receiver, lo, hi): the frames that changed hands, the
        # neighbor's side ``None`` where they came from or went to a gap.
        before = prev if prev_end is not None else None
        after = nxt if nxt_start is not None else None
        handed = []
        if ns < old_s - _EPS:
            handed.append((before, shot, ns, old_s))
        elif ns > old_s + _EPS:
            handed.append((shot, before, old_s, ns))
        if ne > old_e + _EPS:
            handed.append((after, shot, old_e, ne))
        elif ne < old_e - _EPS:
            handed.append((shot, after, ne, old_e))
        shot.start, shot.end = ns, ne
        self.store.rebase_takes(shot, old_s, old_e, scaled=scale)
        # A neighbor giving way moves a bound, never its keys: its takes keep their frames.
        if prev_end is not None:
            old_prev = (prev.start, prev.end)
            prev.end = prev_end
            self.store.rebase_takes(prev, *old_prev)
        if nxt_start is not None:
            old_next = (nxt.start, nxt.end)
            nxt.start = nxt_start
            self.store.rebase_takes(nxt, *old_next)
        if not scale:
            self._hand_over_members(handed)
        self.store.mark_dirty()
        return True

    def _closing_edges(
        self, shot, prev, nxt, ns: float, ne: float, retime: bool = False
    ):
        """``(ns, ne)`` for an edge edit of *shot*, each a frame short of the
        neighbor (*prev* / *nxt*, ``None`` where it moves or is absent) it
        would close a gap onto with a different pose
        (:meth:`_close_flush_seams`).  The edge's own new bounds are the
        plan; the poses are read where each shot ends and starts now.
        *retime* (a Shift edge, which writes its keys across the new span): short
        too where the gap holds the animator's keys (:meth:`_seams_hold_keys`;
        maintainer 2026-10-12, "same rule")."""
        closes_lo = (
            prev is not None
            and abs(ns - prev.end) < _EPS
            and shot.start > prev.end + _EPS
        )
        closes_hi = (
            nxt is not None
            and abs(ne - nxt.start) < _EPS
            and shot.end < nxt.start - _EPS
        )
        if not (closes_lo or closes_hi):
            return ns, ne

        def layout(floors: Dict[int, float]) -> Dict[int, Tuple[float, float]]:
            lo = ns + (floors.get(shot.shot_id, 0.0) if closes_lo else 0.0)
            hi = ne - (floors.get(nxt.shot_id, 0.0) if closes_hi else 0.0)
            return {shot.shot_id: (lo, max(lo, hi))}

        keep = self._seams_hold_keys if retime else None
        plan, _apart = self._close_flush_seams(layout, keep=keep)
        return plan[shot.shot_id]

    def _hand_over_members(self, handed) -> None:
        """Move membership with the frames a bound handed over.

        *handed* is ``[(giver, receiver, lo, hi), ...]``, either shot ``None``
        for a gap.  An object moving inside a span joins the receiver;
        the giver re-decides it from what is left of its own content
        (:meth:`_recompute_shot_objects`), so it stays wherever it still
        moves.
        """
        if not self._scene_available():
            return
        for giver, receiver, lo, hi in handed:
            if hi - lo < _EPS or (giver is None and receiver is None):
                continue
            # Evaluated: the span usually holds ONE key of what moves through
            # it -- the one it moves to or from, the motion running on to the
            # cut -- which a keys-only read never calls motion.
            movers = self._find_keyed_transforms(lo, hi, evaluated=True)
            if not movers:
                continue
            if receiver is not None:
                _listed, unlisted = self._member_names(receiver, movers)
                if unlisted:
                    self.store.update_shot(
                        receiver.shot_id,
                        objects=sorted(set(receiver.objects) | set(unlisted)),
                    )
            if giver is not None:
                listed, _unlisted = self._member_names(giver, movers)
                if listed:
                    self._recompute_shot_objects(giver.shot_id, only=listed)

    def set_shot_start(
        self, shot_id: int, new_start: float, ripple: bool = True
    ) -> None:
        """Move a shot to a new start time.

        Parameters:
            shot_id: ID of the shot to move.
            new_start: New start frame.
            ripple: If True, downstream shots shift by the same delta.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")

        was = shot.start
        # A slide; then a reconcile, not just an enforce: this moved a shot
        # BOUND, which is exactly when a boundary sample the system created has
        # to follow it or be cleaned up.
        self.slide_shot(shot_id, new_start, "downstream" if ripple else None, _enforce=False)
        if shot.start != was:
            self.reconcile_system_edits()
            self.store.mark_dirty()

    # ---- topology -----------------------------------------------------------

    def move_shot_to_position(self, shot_id: int, target_pos: int) -> None:
        """Move a shot to a new 1-based position in the timeline order.

        Other shots shift to accommodate.  Keyframes move with their
        shots.  Durations are preserved; gaps use the store's current
        gap setting (locked gaps are honored).

        Parameters:
            shot_id:    The shot to relocate.
            target_pos: Desired 1-based position (clamped to valid range).

        Raises:
            ValueError: If *shot_id* does not exist.
        """
        if self.shot_by_id(shot_id) is None:
            raise ValueError(f"No shot with id {shot_id}")

        # Routed through the planner rather than a local park/land loop.
        # A hand-rolled version moved each shot's keys over the window
        # ``[shot.start, shot.end]``, which loses anything sitting in the
        # trailing gap (fade tails) and re-derives the collision ordering
        # the planner already solves.  The planner also honors locked gaps
        # by ADJACENCY, so a lock only survives between shots that stay
        # neighbors.
        plan = ShotPlanner.plan_reorder(self.store, shot_id, target_pos, self.store.gap)
        self._apply_order_plan(plan)

    #: The :class:`ShotBlock` fields :meth:`swap_shots` can leave in place
    #: (``retain``): what names or describes a place in the sequence rather
    #: than the animation in it.  ``objects`` is not one -- the members are
    #: what the keys animate, so they travel with the keys.
    SWAP_FIELDS = ("name", "description", "locked", "metadata")

    def swap_shots(
        self, shot_id: int, other_id: int, retain: Iterable[str] = ()
    ) -> None:
        """Exchange two shots' places in the timeline order.

        Each shot takes the other's position with its keys, members and
        duration; every other shot keeps its position, and the order is laid
        out as :meth:`move_shot_to_position` lays one out (the store's gap,
        locked gaps between shots that stay neighbors kept).

        A field named in *retain* stays where it was instead of traveling:
        the two shots exchange its values, so the shot that lands in a place
        takes the field of the shot that left it -- retain ``"name"`` and the
        animation trades places under names that stay in order.  Retained
        ``metadata`` -- the manifest step a place pairs with -- keeps that
        place's members its shot holds no keys for there too, the keyed
        ones traveling with their keys (:meth:`_exchange_place_members`),
        and its take names, over the spans of the animation that lands there
        (``ShotStore.takes_over``: the spans are the keys').

        Parameters:
            shot_id: One shot.
            other_id: The shot it trades places with.
            retain: Fields of :attr:`SWAP_FIELDS` that stay in place.

        Raises:
            ValueError: An unknown shot id, or a field not in
                :attr:`SWAP_FIELDS`.
        """
        for sid in (shot_id, other_id):
            if self.shot_by_id(sid) is None:
                raise ValueError(f"No shot with id {sid}")
        retain = tuple(retain)
        unknown = [f for f in retain if f not in self.SWAP_FIELDS]
        if unknown:
            raise ValueError(
                f"Cannot retain {unknown}: a swap retains only {self.SWAP_FIELDS}"
            )
        if shot_id == other_id:
            return

        order = [s.shot_id for s in self.sorted_shots()]
        i, j = order.index(shot_id), order.index(other_id)
        order[i], order[j] = order[j], order[i]
        plan = ShotPlanner.plan_order(self.store, order, self.store.gap)
        with self.store.batch_update():
            self._apply_order_plan(plan)
            self._exchange_fields(shot_id, other_id, retain)

    @_edits(
        lambda self, source_id, dest_id: self._reach(source_id, on=False)
        + self._reach(dest_id)
    )
    def copy_shot_content(self, source_id: int, dest_id: int) -> int:
        """Replace *dest_id*'s animation with a copy of *source_id*'s.

        No other shot plays anything else after it: while its content is
        replaced the destination stands a frame clear of the shots it touches,
        each shot beside it keys the pose it plays on the bound that faces it
        (:meth:`_pin_bound_poses`), and the frame closes again where the
        two poses agree (the closing rule of every slide).  The destination's
        own keys are cut, it takes the source's duration -- its start stays (or
        stands that frame on), the shots after it ripple by the difference, and
        it stays longer where another object plays on
        (:meth:`resize_shot_bounds`) -- and the source's keys are copied in at
        the same offsets from its start (:meth:`copy_attribute_keys`), with what
        it plays on its two ends from a key outside it (:meth:`_lent_end_keys`).
        The destination keeps its record -- name, description, lock, metadata,
        its take names over the source's take spans
        (``ShotStore.takes_over``) -- and the members it held no keys for; the
        keyed ones give way to what it animates now (pins and locks kept,
        :meth:`_recompute_shot_objects`).  The source is untouched.  Audio is
        not copied: a clip is one placement of its track.

        Parameters:
            source_id: The shot whose animation is copied.
            dest_id: The shot whose animation it replaces.

        Returns:
            The number of objects copied.

        Raises:
            ValueError: An unknown shot id, or the same shot twice.
        """
        for sid in (source_id, dest_id):
            if self.shot_by_id(sid) is None:
                raise ValueError(f"No shot with id {sid}")
        if source_id == dest_id:
            raise ValueError("A shot cannot replace its own animation")
        store = self.store
        # What it animated goes with its keys; its other members (the
        # manifest's, pinned by hand) are the record's and stay.
        replaced = self._keyed_members(dest_id)
        src = self.shot_by_id(source_id)
        # What it keys, a hold alone too, and what moves through it unkeyed.
        frames = [src.start, (src.start + src.end) / 2, src.end]
        copied = self._keyed_members(source_id) | {
            obj
            for obj in src.objects
            for _key, curve in self._keyed_curves([obj])
            if max(poses := self._plays(curve, frames)) - min(poses) > _POSE_TOL
        }
        with self._standing_clear(dest_id):
            dest = self.shot_by_id(dest_id)
            self._hand_on_end_keys(dest, copied | set(self._shot_nodes(dest)))
            self._cut_shot_content(dest_id)
            # Past its end a copied object's keys are not its own to cut.
            opens = self._owned_window(dest_id)[0]
            self._cut_content_keys(copied, (opens, dest.end + _KEY_TOL))
            # Its take names over the copied animation's spans: the spans are the keys'.
            takes = store.takes_over(dest, src)
            if takes is not None:
                store.update_shot(
                    dest_id, metadata=dict(dest.metadata, **{store.TAKES: takes})
                )
            # An edge edit: its end stops where another object plays on, or stays
            # where the shot after it cannot come in.  The gaps are held after
            # the copy, which would take their pins along.
            ended = dest.end
            with contextlib.suppress(ShotBoundaryConflict):
                self.resize_shot_bounds(
                    dest_id, dest.start, dest.start + src.duration, _enforce=False
                )
            self._push_past_last(dest, ended, copied)
            self._reconcile_boundary_keys()  # its own samples to its new end
            # A pose keyed to hold a bound of it gives way to the copy's keys.
            self._cut_content_keys(copied, (opens, dest.end + _KEY_TOL))
            sent: Dict[str, set] = {}
            with self._lent_end_keys(copied, src, dest):
                for obj in sorted(copied):
                    run = dict(kind="anim", obj=obj, start=src.start, end=src.end)
                    self._yield_bound_samples(dest_id, run, dest.start, all_=True)
                    self._copy_sequence(run, dest.start, sent)
        # Re-decided: what it animated, and the copied objects -- kept whether or
        # not they move (a flat key copied in).  Once it stands again: what no
        # shot lists may travel with none.
        self._recompute_shot_objects(
            dest_id, only=(set(dest.objects) & replaced) | copied, keep=copied
        )
        self.reconcile_system_edits()
        store.mark_dirty()
        return len(copied)

    def _exchange_fields(self, shot_id: int, other_id: int, fields) -> None:
        """Trade the values of *fields* between two shots (:meth:`swap_shots`)."""
        if not fields:
            return
        store = self.store
        a, b = self.shot_by_id(shot_id), self.shot_by_id(other_id)
        edits = {
            shot_id: {f: getattr(b, f) for f in fields},
            other_id: {f: getattr(a, f) for f in fields},
        }
        if "metadata" in fields:
            self._exchange_place_members(a, b, edits)
            # The take spans are the keys' and travel with them; the names stay with the place.
            for shot, place in ((a, b), (b, a)):
                meta = dict(edits[shot.shot_id]["metadata"] or {})
                takes = store.takes_over(place, shot)
                if takes is None:
                    meta.pop(store.TAKES, None)
                else:
                    meta[store.TAKES] = takes
                edits[shot.shot_id]["metadata"] = meta
        if "name" in fields:
            # Names are unique: park one on a free name while the other moves.
            store.update_shot(shot_id, name=store.unique_name(a.name + "_swap"))
        store.update_shot(other_id, **edits[other_id])
        store.update_shot(shot_id, **edits[shot_id])

    def _exchange_place_members(self, a, b, edits) -> None:
        """Split two swapped shots' members by what retained metadata keeps.

        Metadata names what belongs to the PLACE -- the manifest step it pairs
        with and that step's objects -- so a member the shot holds no keys
        for (manifest-authored, pinned by hand) stays in the place with it,
        while a keyed one (:meth:`_keyed_members`, flat holds included)
        travels with its keys.  The shot system's member tags
        (:attr:`ShotStore.SYSTEM_MEMBERS`) follow their members.  Without a
        scene nothing is known to be keyed, and every member
        travels.  Fills ``edits[id]["objects"]`` and the tags in
        ``edits[id]["metadata"]``.
        """
        store = self.store
        tag = store.SYSTEM_MEMBERS
        tags = set((a.metadata or {}).get(tag) or ()) | set(
            (b.metadata or {}).get(tag) or ()
        )
        if self._scene_available():
            # Read in the new places: each shot's own keys came with it.
            moving = {s.shot_id: self._keyed_members(s.shot_id) for s in (a, b)}
        else:
            moving = {s.shot_id: set(s.objects) for s in (a, b)}
        for shot, other in ((a, b), (b, a)):
            objects = (set(shot.objects) & moving[shot.shot_id]) | (
                set(other.objects) - moving[other.shot_id]
            )
            meta = dict(edits[shot.shot_id]["metadata"] or {})
            meta.pop(tag, None)
            own = sorted(tags & {store.member_key(o) for o in objects})
            if own:
                meta[tag] = own
            edits[shot.shot_id]["metadata"] = meta
            edits[shot.shot_id]["objects"] = sorted(objects)

    def _keyed_members(self, shot_id: int) -> set:
        """The members *shot_id* holds keys for in its frames -- flat holds
        too: a lone off-state key is content that moves with the shot."""
        return {
            seg["obj"]
            for seg in self.collect_object_segments(shot_id, ignore_holds=False)
        }

    @_edits(_plan_reach)
    def _apply_order_plan(self, plan) -> None:
        """Run a whole-order plan (:meth:`ShotPlanner.plan_order`), if it moves
        anything."""
        if not plan.sequence and not plan.parked:
            return
        # A segment running out of a shot would play on toward whatever comes to
        # lie beside it: the pose the bound shows is keyed first (the one rule:
        # :meth:`_hold_neighbour_poses`), and cut where, in the new order, the
        # curve holds it there without.  Not where another key comes to lie on
        # that frame (one from past the last shot, say).
        pins = [(float(getattr(s, e)), s.shot_id, e) for s, e in self._new_neighbors(plan)]
        frames, taken, windows = {pin[0] for pin in pins}, set(), ShotPlanner.move_windows(plan)

        def pinned(_key, _curve, times):
            put = self._keys_besides(sorted(frames), times)
            for _to, *keys in ShotPlanner.key_collisions(windows, sorted([*times, *put])):
                taken.update(f for f in put if any(f in of for of in keys))
            return times, ()

        self._refuse_collisions(plan, once=pinned)
        had = self._bound_claims()
        pins = [pin for pin in pins if pin[0] not in taken]
        if pins and self._scene_available():
            self._pin_bound_poses(
                self._content_objects(), (-_FAR, _FAR), pins, moving=True
            )
        self._apply_plan(plan)
        self._absorb_new_claims(had)
        self._enforce_gap_holds()
        self.store.mark_dirty()

    def _absorb_new_claims(self, had: set) -> None:
        """Cut each key claimed for a bound since *had* (:meth:`_bound_claims`)
        that holds nothing where it came to lie."""
        new = self._bound_claims() - had
        for key in sorted({key for key, *_ in new}):
            curve = self._curve_for_key(key)
            if curve is not None:
                times = [
                    t for t, *bound in self.ledger.key_records(key) if (key, *bound) in new
                ]
                self._absorb_holds(curve, times, ledger=self.ledger, ledger_key=key)

    def _bound_claims(self) -> set:
        """``{(ledger key, shot id, edge), ...}``: the keys on a bound, and the
        ones the system holds for it, by what stays theirs when it moves."""
        claims = {
            (key, owner, edge)
            for key in self.ledger.keyed_curves()
            for _t, owner, edge in self.ledger.key_records(key)
        }
        ends = [(getattr(s, e), s.shot_id, e) for s in self.shots for e in ("start", "end")]
        for key, curve in self._keyed_curves(self._content_objects()):
            times = self._key_times(curve)
            claims.update(
                (key, sid, edge)
                for frame, sid, edge in ends
                if self._nearest_index(times, frame) is not None
            )
        return claims

    def _new_neighbors(self, plan) -> List[tuple]:
        """The bounds *plan* gives another neighbor, or the one they have at
        another distance.  One it closes flush is left out, and one that shares
        its frame now with such a one: that frame can show one pose alone."""
        old = self.sorted_shots()
        new = sorted(old, key=lambda s: plan.moves[s.shot_id].new_start)
        flush = {
            round(frame, 3)
            for a, b in zip(new, new[1:])
            if plan.moves[b.shot_id].new_start - plan.moves[a.shot_id].new_end < _EPS
            for frame in (a.end, b.start)
        }
        beside = []  # {(shot id, edge): (the shot it faces, how far)}
        for order, at in (
            (old, lambda s: (s.start, s.end)),
            (new, lambda s: (plan.moves[s.shot_id].new_start, plan.moves[s.shot_id].new_end)),
        ):
            faces = {(order[0].shot_id, "start"): None, (order[-1].shot_id, "end"): None}
            for a, b in zip(order, order[1:]):
                gap = round(at(b)[0] - at(a)[1], 3)
                faces[a.shot_id, "end"] = (b.shot_id, gap)
                faces[b.shot_id, "start"] = (a.shot_id, gap)
            beside.append(faces)
        return [
            (shot, edge)
            for shot in old
            for edge in ("start", "end")
            if beside[0][shot.shot_id, edge] != beside[1][shot.shot_id, edge]
            and round(getattr(shot, edge), 3) not in flush
        ]

    def new_shot(
        self,
        after_shot_id: Optional[int] = None,
        at_position: Optional[int] = None,
    ) -> ShotBlock:
        """Make a new, empty shot -- what every panel's New Shot button makes.

        Named ``Shot_<n>`` (the next number the store accepts), as long as the
        store's ``initial_shot_length`` (the Shots window's Initial Length),
        and placed as :meth:`insert_shot` places it, one store gap from its
        neighbor.  One definition for the Shot Sequencer's and the Shots
        window's buttons, so the two cannot drift.

        Parameters:
            after_shot_id: Insert directly after this shot.
            at_position: 1-based slot to occupy instead (1 = first).  With
                neither, the shot is appended after the last one.

        Returns:
            The new :class:`ShotBlock`.
        """
        store = self.store
        name = store.unique_name("Shot", first=len(self.sorted_shots()) + 1)
        duration = float(store.initial_shot_length or store.DEFAULT_INITIAL_SHOT_LENGTH)
        return self.insert_shot(
            name=name,
            duration=duration,
            after_shot_id=after_shot_id,
            at_position=at_position,
        )

    def insert_placement(
        self,
        index: int,
        duration: float,
        gap: Optional[float] = None,
        line: Optional[List[tuple]] = None,
        start: Optional[float] = None,
    ) -> Tuple[float, float, float, Tuple[int, ...]]:
        """Where a shot inserted at *index* lands, and which rows it moves
        how far -- the one placement rule of :meth:`insert_shot`, read before
        anything moves (``ShotManifest.plan_insertions`` plans with it).

        The new shot opens *gap* after the shot before it; before every shot
        it takes the timeline's head frame; appended after the last one it
        also clears that shot's trailing content (fade tails past its end,
        trailing audio: :meth:`_trailing_content_extent`, the +INF-envelope
        content every ripple elsewhere protects).  The rows after it move by
        the push, the new shot's length plus *gap*: by position -- every row
        from *index* on -- when the shot before it ends at or before the next
        one's start, so a zero-length shot on the next one's start frame
        stays before the insert; by frame -- every row starting at or after
        the next shot's start -- when the two overlap, so overlapping shots
        sharing a start move together, each with its keys.

        A row may stand for something that is no shot yet when the insert is
        made (a range a plan will give a shot): it moves with the rows after
        the insert, and a new shot right after it starts *gap* after its end,
        but the shots alone decide the rest -- the head, the last shot and
        its trailing content, the rule the shots move by.

        Parameters:
            index: The 0-based position the new shot takes; ``len(line)``
                appends it.
            duration: Its length in frames.
            gap: Frames after the row before it (default: the store's).
            line: The timeline to insert into, as ``(start, end, shot)`` rows
                in order -- default the store's shots -- or ``(start, end,
                shot, is_shot)``, *is_shot* ``False`` for a row that is no
                shot yet.  A row's bounds may be where a planned ripple moves
                it: its shot (``None`` for one not built yet) is read only for
                the content trailing its end, which moves with it.
            start: Where the new shot starts instead, for a caller that knows
                of content the store does not hold (a shot a plan gives a
                range); the rows move all the same.

        Returns:
            ``(start, end, push, moved)``: the new shot's bounds, how far the
            rows it moves move (``0.0`` when nothing follows it), and the
            indices of those rows in *line*.
        """
        store = self.store
        gap = store.gap if gap is None else gap
        if line is None:
            line = [(s.start, s.end, s) for s in self.sorted_shots()]
        rows = [(r[0], r[1], r[2], r[3] if len(r) > 3 else True) for r in line]
        index = max(0, min(int(index), len(rows)))
        shots = [i for i, row in enumerate(rows) if row[3]]
        prev = max((i for i in shots if i < index), default=None)
        nxt = min((i for i in shots if i >= index), default=None)
        if start is not None:
            start = store.snap(start)
        elif index and not rows[index - 1][3]:  # right after a row no shot yet
            start = store.snap(rows[index - 1][1] + gap)
        elif prev is None:
            # Before every shot: keep the timeline's head frame and push the
            # whole sequence out of the way.
            start = rows[nxt][0] if nxt is not None else store.snap(1.0)
        elif nxt is None:
            _prev_start, prev_end, shot, _is = rows[prev]
            tail = prev_end
            if shot is not None:  # its content, where the row's ripple takes it
                moved = prev_end - shot.end  # 0.0 for the shot where it is
                tail = max(prev_end, self._trailing_content_extent(shot) + moved)
            start = store.snap(tail + gap)
        else:
            start = store.snap(rows[prev][1] + gap)
        end = store.snap(start + duration)
        push = (end - start) + gap
        if index >= len(rows) or abs(push) < _EPS:
            return start, end, (0.0 if index >= len(rows) else push), ()
        if nxt is None or prev is None or rows[prev][1] <= rows[nxt][0]:
            moved = tuple(range(index, len(rows)))
        else:  # the frame rule: what ``plan_ripple_downstream`` moves by frame
            frame = rows[nxt][0]
            moved = tuple(i for i, row in enumerate(rows) if not row[0] < frame)
        return start, end, push, moved

    @_edits(_inserted_reach)
    def insert_shot(
        self,
        name: str,
        duration: float,
        after_shot_id: Optional[int] = None,
        at_position: Optional[int] = None,
        gap: Optional[float] = None,
        objects: Optional[List[str]] = None,
        description: str = "",
        start: Optional[float] = None,
    ) -> ShotBlock:
        """Create a shot BETWEEN existing shots, pushing later ones downstream.

        Appending was the only way to add a shot, so making room in the
        middle meant hand-rippling every following shot.  This opens the
        space first -- the shots after the insertion point (and their
        keyframes and audio) move by ``duration + gap``
        (:meth:`insert_placement`) -- then defines the new shot in the hole.

        Parameters:
            name: Human-readable label.
            duration: Length of the new shot in frames.
            after_shot_id: Insert directly after this shot.  ``None`` with
                *at_position* unset appends at the end.
            at_position: 1-based slot the new shot should occupy, as an
                alternative to *after_shot_id* (1 = before every shot).
            gap: Frames between the preceding shot's content and the new
                shot (defaults to the store's gap).  Downstream shots ripple
                rigidly by ``duration + gap``, so the spacing between the
                new shot and its follower stays whatever the preceding↔
                follower gap was; at position 1 there is no preceding shot
                and the gap falls after the new shot instead.
            objects: Object names to seed the shot with.
            description: Optional description.
            start: Where the new shot starts instead of where the placement
                rule puts it -- for a caller that knows of content the store
                does not hold (``ShotManifest.insert_planned``: a shot a
                plan gives a typed range).  The shots after it still move by
                its length plus *gap*.

        Returns:
            The newly created :class:`ShotBlock`.

        Raises:
            ValueError: If *after_shot_id* does not exist, or the store refuses
                *name* (``ShotStore.name_error``) -- checked BEFORE anything
                moves, so a refused name leaves every shot and key in place.
        """
        self._refuse_name(name)
        gap = self.store.gap if gap is None else gap
        shots = self.sorted_shots()

        if after_shot_id is not None:
            idx = next(
                (i for i, s in enumerate(shots) if s.shot_id == after_shot_id), None
            )
            if idx is None:
                raise ValueError(f"No shot with id {after_shot_id}")
            insert_idx = idx + 1
        elif at_position is not None:
            insert_idx = max(0, min(int(at_position) - 1, len(shots)))
        else:
            insert_idx = len(shots)

        start, new_end, push, moved = self.insert_placement(
            insert_idx, duration, gap=gap, start=start
        )

        # Open the hole before the shot exists, so the ripple can't pick up
        # the new shot as one of the shots it should move.  By position, the
        # shot before the insert is the pivot (at the head every shot is at or
        # after the first one's frame); by frame, no shot is exempt (pivot -1):
        # each moves the shots insert_placement says.
        if moved:
            by_position = moved == tuple(range(insert_idx, len(shots)))
            pivot = shots[insert_idx - 1].shot_id if by_position and insert_idx else -1
            plan = ShotPlanner.plan_ripple_downstream(
                self.store, pivot, shots[insert_idx].start, push
            )
            self._run_plan(plan)

        block = self.define_shot(
            name=name,
            start=start,
            end=new_end,
            objects=objects if objects is not None else [],
            description=description,
        )
        self._enforce_gap_holds()
        self.store.mark_dirty()
        return block

    def _shot_envelope(self, shot_id: int) -> Optional[tuple]:
        """``(lo, hi, lo_open, hi_closed)`` — the key window a shot owns.

        The planner's fencepost rule, resolved for one shot, so every
        lifecycle operation here reads the same window the movers write.
        """
        shots = self.sorted_shots()
        idx = next((i for i, s in enumerate(shots) if s.shot_id == shot_id), None)
        if idx is None:
            return None
        return ShotPlanner.envelope_for(shots, idx)

    def _cut_owned_content(self, shot_id: int) -> int:
        """Cut every key *shot_id* owns, the shots beside it playing as they
        did -- the cut :meth:`delete_shot` and :meth:`copy_shot_content` make.
        Returns the curves the cut reached."""
        self._hold_neighbour_poses(
            shot_id,
            # Every keyed object: what the closing re-times is any curve
            # crossing the span, the shot's members or not.
            self._content_objects(),
            # The cut's own window: a flush closing sample stays, the
            # next shot's opening pose.
            self._owned_window(shot_id),
            cut=True,
        )
        return self._cut_shot_content(shot_id)

    @_edits(
        lambda self, shot_id, delete_contents, close_gap: (
            self._reach(shot_id, on=close_gap) if delete_contents or close_gap else []
        )
    )
    def delete_shot(
        self,
        shot_id: int,
        delete_contents: bool = True,
        close_gap: bool = True,
    ) -> Dict[str, Any]:
        """Remove a shot — by default with its keys, and closing up behind it.

        Removing only the RECORD leaves the shot's animation orphaned in the
        middle of the timeline and a hole where the shot was, which is almost
        never what "delete this shot" means.  The default therefore cuts the
        shot's own content (:meth:`_cut_shot_content`) and slides everything
        downstream back by the span the shot occupied — its own range plus
        the gap that followed it — so the next shot lands where this one
        started.

        Both halves are opt-out for the caller that really does want just the
        record gone (``delete_contents=False``) or the timeline left alone
        (``close_gap=False``).

        Parameters:
            shot_id: The shot to remove.
            delete_contents: Cut the keys the shot owns.
            close_gap: Ripple later shots upstream into the vacated span.

        Returns:
            ``{"curves_cut", "closed", "name"}`` — curves the cut reached,
            frames the timeline closed by, and the removed shot's name.

        Raises:
            ValueError: If *shot_id* does not exist.
            ShotBoundaryConflict: The next shot would land on a pose that
                stays.  Asked before anything is written, so the scene and the
                shots are as they were.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")

        shots = self.sorted_shots()
        idx = next(i for i, s in enumerate(shots) if s.shot_id == shot_id)
        nxt = shots[idx + 1] if idx + 1 < len(shots) else None
        # The span the shot occupies is its range PLUS the gap after it: the
        # next shot slides into both, or the hole simply moves downstream.
        span_end = nxt.start if nxt is not None else shot.end
        vacated = max(0.0, span_end - shot.start)
        name = shot.name
        plan = None
        if close_gap and nxt is not None and vacated > _EPS:
            plan, kept_apart = self._plan_delete(shot, nxt, delete_contents)

        curves_cut = self._cut_owned_content(shot_id) if delete_contents else 0
        if idx and nxt is not None and not delete_contents:
            # Its keys stay, but a gap to hold follows the shot before it now.
            before = shots[idx - 1]
            self._pin_keyless_seams([(before.shot_id, shot_id, before.end, nxt.start)])

        # The shot's own bound samples go with it -- cut where provably
        # redundant, released otherwise -- BEFORE the gap closes.  Disowned
        # in place they sat exactly where the ripple landed the next shot:
        # measured 2026-09-06 (an empty inserted shot, a respace, a delete),
        # "Shot 3.3" played 33 frames differently on four curves because the
        # deleted shot's end pin now stood mid-ramp with a recomputed tangent.
        # The removal disowns what is left (ShotStore.remove_shot).
        self._reconcile_boundary_keys(bounds={shot_id: (None, None)})
        if idx:
            self._leave_hold(shots[idx - 1], math.inf if nxt is None else nxt.start)
        self.store.remove_shot(shot_id)

        closed = 0.0
        if plan is not None and (plan.sequence or plan.parked):
            self._run_plan(plan)
            closed = vacated - kept_apart

        self.reconcile_system_edits()
        self.store.mark_dirty()
        return {"curves_cut": curves_cut, "closed": closed, "name": name}

    def _leave_hold(self, shot: ShotBlock, stop: float) -> None:
        """The shot after *shot* is deleted: on a curve that keeps a key of it,
        before *stop*, or has none left and goes on past its last in a line, the step a
        gap hold wrote in *shot* becomes *shot*'s own.  That key is the last before the
        next shot no longer, so the hold would be released (:meth:`_release_gap_holds`),
        and *shot* run on to what it never played."""
        for key, curve in self._keyed_curves(self._content_objects()):
            times = self._key_times(curve)
            i = bisect.bisect_right(times, shot.end + _KEY_TOL)
            runs_on = i == len(times) and not self._holds_past(curve, True)
            if runs_on or i < len(times) and times[i] < stop - _KEY_TOL:
                for t in self.ledger.step_times(key):
                    if shot.start - _KEY_TOL <= t <= shot.end + _KEY_TOL:
                        self.ledger.release_step(key, t)

    def _plan_delete(self, shot, nxt, delete_contents: bool) -> Tuple[Any, float]:
        """``(plan, kept apart)``: the ripple that closes *shot*'s span once it
        is gone, and the frame *nxt*, the shot after it, keeps to itself there.
        Refused (:class:`ShotBoundaryConflict`) before a key is cut, by the
        keys the scene will hold then (:meth:`_keys_once_deleted`)."""
        window = self._owned_window(shot.shot_id) if delete_contents else None
        # Its record steps out while the plan is made: the plan cannot pick it
        # up as one of the shots to move, and reads its neighbors as neighbors.
        shots = self.store.shots
        at = shots.index(shot)
        shots.pop(at)
        try:

            def kept(seams) -> List[bool]:
                once = self._keys_once_deleted(shot, nxt.start, nxt.start, window)
                stays = bool(self._sounds_between(shot.start, nxt.start)) or any(
                    shot.start + _KEY_TOL < t < nxt.start - _KEY_TOL
                    for key, curve in self._keyed_curves(self._content_objects())
                    for t in once(key, curve, self._key_times(curve))[0]
                )
                return [stays] * len(seams)

            # Pivot -1: no shot is exempt, everything at or after the vacated
            # span comes back by its width.
            # Landing flush on the shot before, the next shot keeps a frame
            # of its own where the two poses differ (maintainer 2026-10-11), or
            # where a key or a sound stays behind (:meth:`_seams_hold_keys`).
            plan, apart = self._close_flush_seams(
                lambda floors: ShotPlanner.plan_ripple_downstream(
                    self.store,
                    -1,
                    nxt.start,
                    shot.start - nxt.start + floors.get(nxt.shot_id, 0.0),
                ),
                keep=kept,
            )
            move = plan.moves.get(nxt.shot_id)
            if move is not None:
                self._refuse_collisions(
                    plan,
                    once=self._keys_once_deleted(
                        shot, nxt.start, nxt.start + move.delta, window
                    ),
                )
        finally:
            shots.insert(at, shot)
        return plan, apart.get(nxt.shot_id, 0.0)

    def merge_shots(self, shot_ids: List[int], name: Optional[str] = None) -> ShotBlock:
        """Fuse two or more shots into one spanning all of them.

        The earliest shot is kept and grown to the union range; the others are
        removed and their objects folded in.  Nothing MOVES — a merge is a
        statement about how the timeline is divided, not about where content
        sits — so any gap between the merged shots becomes ordinary empty
        space inside the result.  The holds that were guarding those gaps stop
        being seams and are released by :meth:`reconcile_system_edits`, which
        is exactly right: there is no longer a cut there.

        Every clip the merged shots exported is kept: each take of each shot
        is carried at its frames under its name (``ShotStore.TAKES``), and a
        shot that declares none -- its own clip -- is one take of its own
        name.  A name another clip has is numbered and said.  Where none of
        them declares takes, the merged shot is its own clip, as each was.

        Parameters:
            shot_ids: Two or more ids.  Unknown and repeated ids are
                ignored; order does not matter (the earliest START wins).
            name: Name for the merged shot.  Defaults to the keeper's.

        Returns:
            The surviving :class:`ShotBlock`.

        Raises:
            ValueError: If fewer than two of *shot_ids* resolve to shots, or
                a shot not among them lies between them (the merged shot
                would swallow it).
        """
        # A repeated id is one shot: each repeat folded in removed the keeper.
        found = (self.shot_by_id(i) for i in shot_ids)
        shots = list({s.shot_id: s for s in found if s is not None}.values())
        if len(shots) < 2:
            raise ValueError("merge_shots needs at least two existing shots")
        shots.sort(key=lambda s: (s.start, s.shot_id))
        keeper = shots[0]

        new_start = min(s.start for s in shots)
        new_end = max(s.end for s in shots)
        merged_ids = {s.shot_id for s in shots}
        between = [
            repr(s.name)
            for s in self.sorted_shots()
            if s.shot_id not in merged_ids
            and s.start < new_end - _EPS
            and s.end > new_start + _EPS
        ]
        if between:
            raise ValueError(
                f"merge_shots: {', '.join(between)} "
                f"{'lies' if len(between) == 1 else 'lie'} between the shots to "
                "merge, and the merged shot would swallow it"
            )
        objects: List[str] = []
        for s in shots:  # union, first-seen order, so track order is stable
            for obj in s.objects:
                if obj not in objects:
                    objects.append(obj)
        notes = [s.description for s in shots if s.description]
        takes = self._merged_takes(shots)

        with self.store.batch_update():
            for s in shots[1:]:
                # Inner bounds vanish with the merge; their pins go too where
                # provably redundant (see delete_shot).
                self._reconcile_boundary_keys(bounds={s.shot_id: (None, None)})
                self.store.remove_shot(s.shot_id)
            # The keeper's own end is inner now too, and is retired the same
            # way.  Left to the reconcile, its sample FOLLOWED the merged end
            # across every key the merge took in: measured 2026-10-05, a pin
            # on A's end carried 40 frames on reshaped 84 frames of the curve.
            if new_end > keeper.end + _EPS:
                self._reconcile_boundary_keys(
                    bounds={keeper.shot_id: (new_start, None)}
                )
            self.store.update_shot(
                keeper.shot_id,
                name=name or keeper.name,
                start=new_start,
                end=new_end,
                objects=objects,
                description=" / ".join(notes),
            )
            if takes is not None:
                self.store.set_takes(keeper.shot_id, takes)

        self.reconcile_system_edits()
        self.store.mark_dirty()
        return self.shot_by_id(keeper.shot_id)

    def _merged_takes(self, shots) -> Optional[List[Tuple[str, float, float]]]:
        """The takes :meth:`merge_shots` leaves on the one shot *shots* (in
        timeline order) become: each one's takes at their frames, a shot that
        declares none being one take of its own name; ``None`` where none
        declares any.  A name another clip outside them has, or one carried
        before it (ignoring case), is numbered (``ShotStore.unique_among``)
        and said."""
        store = self.store
        held = [store.takes_of(s) for s in shots]
        if all(takes is None for takes in held):
            return None
        merged = {s.shot_id for s in shots}
        outside = [s for s in store.shots if s.shot_id not in merged]
        taken = [s.name for s in outside]
        taken += [t["name"] for s in outside for t in store.take_records(s) or ()]
        out: List[Tuple[str, float, float]] = []
        for shot, takes in zip(shots, held):
            clips = [(shot.name, shot.start, shot.end)] if takes is None else takes
            for name, start, end in clips:
                if end - start <= _EPS:
                    continue  # a shot of no length plays no frame
                kept = store.unique_among(name, taken)
                if kept != name:
                    _log.warning(
                        "Merging into %r: the take %r is named %r (its name is another clip's).",
                        shots[0].name,
                        name,
                        kept,
                    )
                taken.append(kept)
                out.append((kept, start, end))
        return out

    def split_shot(
        self,
        shot_id: int,
        at_frame: float,
        name: Optional[str] = None,
        gap: float = 0.0,
    ) -> ShotBlock:
        """Cut a shot in two at *at_frame*, leaving its content where it is.

        The head keeps the original record (name, description, id) and ends at
        the cut; the tail is a new shot from the cut to the original end.  The
        two are contiguous and therefore SHARE the sample on the cut frame,
        which is the same fencepost convention every other operation uses.

        With ``gap`` the tail (and everything after it) ripples downstream by
        that many frames, so the split lands as a real cut with room between
        the halves rather than an invisible division.

        Membership is recomputed per side from the keys actually there, so
        neither half claims objects that only animate in the other.  So are
        its takes (``ShotStore.TAKES``), on the frames they play: one wholly
        before the cut stays, one wholly after it moves to the tail, and one
        across it stays in the head up to the cut while its rest becomes a
        take of the tail, named as ``ShotStore.unique_name`` derives (and
        said) -- every frame a take played is still exported.

        Parameters:
            shot_id: The shot to split.
            at_frame: Frame to cut on.  Must lie strictly inside the shot.
            name: Name for the tail.  Defaults to its family's next
                (``<name>_2``, then ``_3``; :meth:`_tail_name`).
            gap: Frames to open between the halves (0 = contiguous); never
                negative.

        Returns:
            The newly created tail :class:`ShotBlock`.

        Raises:
            ValueError: If *shot_id* does not exist, *at_frame* is not
                strictly inside it (a cut on a bound divides nothing), *gap*
                is negative (the tail would ride back over the head), or the
                store refuses the tail's *name* -- each checked before the
                head is trimmed, so a refusal leaves the shot whole.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")
        at = self.store.snap(float(at_frame))
        if not (shot.start + _EPS < at < shot.end - _EPS):
            raise ValueError(
                f"Split frame {at:g} is not inside {shot.name} "
                f"[{shot.start:g}-{shot.end:g}]"
            )

        tail_end = shot.end
        tail_name = name or self._tail_name(shot)
        self._refuse_name(tail_name)
        return self._split_at(shot, at, tail_name, tail_end, gap)

    @_edits(lambda self, at, gap, **_: [(at, _FAR)] if float(gap) > _EPS else [])
    def _split_at(
        self, shot, at: float, tail_name: str, tail_end: float, gap
    ) -> ShotBlock:
        """The validated half of :meth:`split_shot`: trim, define, ripple.
        A negative *gap* is refused here, before anything is cut, so every
        host's ``split_shot`` shares the check."""
        gap = float(gap)
        if gap < 0:
            raise ValueError(
                f"Split gap {gap:g} is negative: the tail would ride back over "
                "the head"
            )
        shot_id = shot.shot_id
        head_takes, tail_takes = self._split_takes(shot, at, tail_name)
        if head_takes is not None:
            self.store.set_takes(shot_id, head_takes)  # first: the trim then drops none of them
        self.store.update_shot(shot_id, end=at)
        # The tail INHERITS the shot's object list and is then narrowed to
        # what actually animates in it.  Seeding it empty instead makes
        # ``collect_object_segments`` fall back to a scene-wide probe for
        # keyed objects, which adopts objects this shot never claimed.
        # The tail belongs with the step its head is -- by the head's binding,
        # or its own link -- through a NON-binding link (``ShotStore.step_links``):
        # a step has one shot, but the export sections the tail with it.
        step = (shot.metadata or {}).get("step") or self.store.step_links().get(shot_id)
        tail = self.define_shot(
            name=tail_name,
            start=at,
            end=tail_end,
            objects=list(shot.objects),
            description=shot.description,
            metadata={self.store.STEP_LINK: step} if step else None,
        )
        if tail_takes:
            self.store.set_takes(tail.shot_id, tail_takes)  # before a gap ripples it: they ride it
        self._recompute_shot_objects(shot_id)
        self._recompute_shot_objects(tail.shot_id)

        gap = float(gap)
        if abs(gap) > _EPS:
            self._run_plan(ShotPlanner.plan_ripple_downstream(self.store, -1, at, gap))

        self.reconcile_system_edits()
        self.store.mark_dirty()
        return self.shot_by_id(tail.shot_id)

    def _split_takes(self, shot, at: float, tail_name: str):
        """``(head, tail)``: the takes *shot* keeps and its tail gets when it
        is cut at *at* (:meth:`split_shot`), each ``(name, start, end)`` in the
        timeline's frames (a take of the whole shot: ``None``, ``None``);
        ``(None, [])`` where the shot declares none.  A take across the cut is
        cut there, its rest a tail take of a name no clip has
        (``ShotStore.unique_among`` over every clip, *tail_name* and the names
        derived before it), said in a warning."""
        records = self.store.take_records(shot)
        if records is None:
            return None, []
        taken = [s.name for s in self.store.shots] + [tail_name]
        taken += [t["name"] for s in self.store.shots for t in self.store.take_records(s) or ()]
        head, tail = [], []
        for record in records:
            name, whole = record["name"], record.get("start") is None or record.get("end") is None
            lo = shot.start if whole else shot.start + float(record["start"])
            hi = shot.end if whole else shot.start + float(record["end"])
            if hi <= at + _EPS:
                head.append((name, None, None) if whole else (name, lo, hi))
            elif lo >= at - _EPS:
                tail.append((name, lo, hi))
            else:
                rest = ShotStore.unique_among(name, taken)
                taken.append(rest)
                head.append((name, None, None) if whole else (name, lo, at))
                tail.append((rest, None, None) if whole else (rest, at, hi))
                _log.warning(
                    "Shot %r split at %g: its take %r ran across the cut, so the head keeps it "
                    "up to %g and the tail %r plays the rest (%g-%g) as the take %r.",
                    shot.name, at, name, at, tail_name, at, hi, rest,
                )
        return head, tail

    # ---- padding / spacing ----------------------------------------------------

    def _empty_room(self, shot: ShotBlock) -> Tuple[float, float]:
        """``(head, tail)``: the empty frames before *shot*'s content and
        after it (:meth:`_content_bounds`), what a negative pad may take back.
        Past the head room it would drag keys out through the start, a delete
        dressed up as a pad; past the tail room it strands them behind the
        end while the next shot is pulled back onto them.

        A shot that holds nothing has no head room: there is no content to
        pull back toward its start.  Its whole span is tail room, since a
        shrinking end leaves nothing behind (:meth:`add_shot_space` still
        refuses a pad that leaves no shot).

        A pose on the start that is not *shot*'s own is no content
        (:meth:`_opening`).
        """
        bounds = self._content_bounds(shot)
        if bounds is None:
            return 0.0, shot.end - shot.start
        first, last = bounds
        first = self._opening(shot, first)
        return max(0.0, first - shot.start), max(0.0, shot.end - last)

    def _first_past_start(
        self, shot: ShotBlock, sequences: Optional[list] = None
    ) -> float:
        """The frame *shot*'s own content opens on, where the pose on its
        start is not its own.

        A flush seam's one sample is the shot before's closing pose (the
        fencepost), and a clip ending on it is that shot's; across a gap the
        sample is the system's bound pin.  Read as :meth:`_content_bounds`
        reads a start, either was content, so the head of every flush shot
        sharing a curve held no room.  A pose *shot* only goes on holding is
        room.  A member that moves off it plays from the start on, which is
        then what this returns: no room."""
        start, past = shot.start, shot.start + _KEY_TOL
        starts = []
        if sequences is None:
            sequences = self.collect_shot_sequences(shot.shot_id)
        for seq in sequences:
            if seq["start"] > past:
                starts.append(seq["start"])
            elif seq["end"] > past:
                # On the start already: a clip, or keys from the pose there
                # to the run's next (a held one changes only on that key).
                starts.append(start if seq["kind"] == "audio" else seq["end"])
        key = self._key_extent(replace(shot, start=past), False)[0]
        if key is not None:
            starts.append(key)
        if not starts:
            return start
        first = max(start, self.store.snap(min(starts), "down"))
        members = [(obj, None) for obj in shot.objects]
        if self._poses_differ([(start, first - _KEY_TOL)], members)[0]:
            return start
        return first

    def _first_played_key(self, lo: float, hi: float) -> Optional[Tuple[float, str]]:
        """``(frame, object)``: the first key the animator set inside
        ``[lo, hi]`` on content that plays there, listed by a shot or not;
        ``None`` where nothing does.  A key is not animation, a change of
        value is: an object still through the whole window (a proxy baked
        flat) is passed over, and so is a curve that plays through with no key
        of its own there."""
        found = None
        if hi <= lo or not self._scene_available():
            return found
        for obj, times, plays in self._curves_keyed_in(
            self._content_objects(), (lo, hi)
        ):
            if (found is None or times[0] < found[0]) and not all(
                self._holds(plays, *span, plays(lo))
                for span in zip([lo, *times], [*times, hi])
            ):
                found = (times[0], obj)
        return found

    def _head_removal(
        self, shot: ShotBlock, asked: float, room: float
    ) -> Tuple[float, float, bool]:
        """``(frames, first, shared)``: what a removal of *asked* frames takes
        off *shot*'s head (:meth:`add_shot_space`), of the *room* its own
        content leaves (:meth:`_empty_room`); the first frame that plays
        something and so is never cut; and whether the start's frame is not
        *shot*'s to repaint.

        *room* reads the shot's members, and the cut reaches every object, so
        another object's key inside it ends the room too.  The start's frame
        is shared where the shot before closes on it (the fencepost: a flush
        seam's one sample is the preceding shot's) or another object is keyed
        there.  What stops a removal short is said in an info line."""
        start = shot.start
        shared = self._is_flush(shot)
        limit = start + room - _KEY_TOL
        played = self._first_played_key(
            start + (_KEY_TOL if shared else -_KEY_TOL), limit
        )
        if played is not None and played[0] <= start + _KEY_TOL:
            shared = True
            played = self._first_played_key(start + _KEY_TOL, limit)
        frames = min(self.store.snap(asked), room)
        if played is not None:
            room = max(0.0, self.store.snap(played[0], "down") - start)
            if frames > room:
                frames = room
                _log.info(
                    "%s: the room at its head ends at frame %g, where %s is keyed.",
                    shot.name,
                    *played,
                )
        first = start + room
        if (
            shared
            and frames > _EPS
            and frames >= room - _EPS
            and self._poses_differ([(start, first)])[0]
        ):
            frames = max(0.0, room - (self.store.snap(1.0) or 1.0))
            _log.info(
                "%s keeps a frame of room at its head: its first pose differs from "
                "the one already on frame %g.",
                shot.name,
                start,
            )
        return frames, first, shared

    def _remove_head_room(
        self, shot: ShotBlock, frames: float, first: float, shared: bool
    ) -> None:
        """Take *frames* out of *shot*'s head as :meth:`_head_removal` read
        them: a ripple delete, as a deleted shot's span closes
        (:meth:`delete_shot`).  The start's frame stays, the *frames* after it
        are cut, and *shot*'s content and everything downstream come back by
        *frames* in one plan; nothing before the start is touched.

        First every curve is keyed with the pose it plays where the shot
        before closes and on *first* (:meth:`_pin_bound_poses`, keyless
        crossings included), so neither shot plays the shorter way between
        them, and a curve keyed in the room alone keeps its pose.  What a
        curve does across the room that is left (nothing *shot* lists moves
        there) takes the frames left.  Where all the room goes, *first* lands on the start: over the shot's own sample
        there, which is cut with the room, or, *shared*, onto a frame of the
        same pose, which the plan merges."""
        start, sid = shot.start, shot.shot_id
        before = self._shot_before(shot)
        lo = start + _KEY_TOL
        hi = start + frames + _KEY_TOL
        if frames >= first - start - _EPS:  # all of it: *first* is what lands
            hi = first - _KEY_TOL
            if not shared:
                lo = start - _KEY_TOL
        if self._scene_available():
            content = self._content_objects()
            if before is not None:
                end = before.end
                self._pin_bound_poses(
                    content,
                    (end - _KEY_TOL, end + _KEY_TOL),
                    [(end, before.shot_id, "end")],
                    crossing=True,
                )
            self._pin_bound_poses(
                content, (lo, first + _KEY_TOL), [(first, sid, "start")], crossing=True
            )
            self._cut_content_keys(content, (lo, hi))
        shot.start = start + frames
        # The room is off the shot and its content has not moved yet; the
        # plan then moves both, which its takes ride.
        self.store.rebase_takes(shot, start, shot.end)
        self._apply_plan(
            ShotPlanner.plan_ripple_downstream(self.store, -1, shot.start, -frames)
        )
        if self._is_flush(shot):
            # The fencepost, whichever sample survived a merge there.
            self._rename_seam_claims(
                shot.start, (sid, "start"), (before.shot_id, "end")
            )

    def _open_head(self, shot: ShotBlock, frames: float) -> None:
        """Empty room at *shot*'s front: it slides bodily downstream, then its
        start goes back, so the content and every following shot end up
        *frames* later while the head holds.  ``slide_shot`` owns the ordering
        that keeps the pivot's keys out of a neighbor's not-yet-read envelope."""
        start, sid = shot.start, shot.shot_id
        self.slide_shot(sid, start + frames, direction="downstream", _enforce=False)
        # The start's claimed samples rode with the content and are its opening
        # pose now: left to follow the start back, they stretched the shot's
        # first segment (SOL harness: "A01_2" KEYS_translateY 1.65 off over 16
        # frames).  Kept where they landed (``stays``).
        self._rename_seam_claims(
            shot.start, (sid, "start"), (sid, "start"), stays=True
        )
        slid = shot.start
        shot.start = start
        # The start went back; its content stayed.
        self.store.rebase_takes(shot, slid, shot.end)

    def _open_tail(self, shot: ShotBlock, new_end: float) -> None:
        """Empty room after *shot*'s content, up to *new_end* (snapped).  What
        follows makes it first, by what the end moves: with the end written
        first, a flush neighbor read as no neighbor, and both shots played
        differently (2026-10-11: a 10-frame pad moved the shot's own frames 0.16
        and the next 1.10)."""
        self.ripple_downstream(shot.shot_id, shot.end, new_end - shot.end)
        shot.end = new_end

    def _shot_before(self, shot: ShotBlock) -> Optional[ShotBlock]:
        """The shot *shot* follows on the timeline, or ``None``."""
        shots = self.sorted_shots()
        idx = next(i for i, s in enumerate(shots) if s.shot_id == shot.shot_id)
        return shots[idx - 1] if idx else None

    def _is_flush(self, shot: ShotBlock) -> bool:
        """Whether *shot* starts on the frame the shot before it ends on."""
        before = self._shot_before(shot)
        return before is not None and abs(before.end - shot.start) < _KEY_TOL

    @_edits(lambda self, shot_id, **_: self._reach(shot_id))
    def add_shot_space(
        self, shot_id: int, frames: float, edge: str = "leading"
    ) -> Tuple[float, float]:
        """Insert empty room at a shot's head and/or tail, rippling downstream.

        Both edges open room *forward in time* — the shot's start is an
        anchor, never something padding drags backwards:

        * ``"leading"`` — the start stays exactly where it is and everything
          from it onward shifts later by *frames*: this shot's own keys and
          audio, its end, and every downstream shot.  The new room lands at
          the head, in front of the content.
        * ``"trailing"`` — the end moves later by *frames* and the downstream
          shots follow.  The shot's own content stays put; the new room lands
          behind it.
        * ``"both"`` — each of the above, so the shot grows by ``2 * frames``
          and its content sits *frames* further along.

        Spacing between shots is preserved throughout, so the padding is
        genuinely new room rather than an existing gap being eaten.

        A negative *frames* removes that much room, which is how the same
        control does both directions -- but only EMPTY room, read as the trim
        reads content (:meth:`_empty_room`): a removal stops at the first
        key at the head and at the last at the tail.

        At the head it is a ripple delete (:meth:`_remove_head_room`): the
        frames after the start are cut out and what follows them comes back,
        so the start still holds, nothing before it moves, and the gap or the
        shot before it is no obstacle.  The flush-seam rule: the frame a
        flush shot starts on is the shot before's and is never repainted, so
        the content's first key lands on it only where the two poses agree,
        and one frame after it (that much room is kept) where they differ --
        the closing rule (:meth:`_close_flush_seams`) at a seam that stays
        closed.  Across a gap the start is the shot's own, and all of the
        room goes.  The cut reaches every object, so another object's
        key in the room ends it as the shot's own does, and one on the start
        makes that frame shared too (:meth:`_head_removal`).

        Parameters:
            shot_id: The shot to pad.
            frames: Frames of room to add (negative removes).
            edge: ``"leading"``, ``"trailing"`` or ``"both"``.

        Returns:
            ``(head_delta, tail_delta)`` — how far each bound actually moved.
            The head delta is always 0 for a leading pad: that is the point.

        Raises:
            ValueError: If *shot_id* does not exist, or *edge* is none of
                the three.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}")
        self._check_choice("edge", edge, ("leading", "trailing", "both"))
        frames = float(frames)
        if abs(frames) < _EPS:
            return 0.0, 0.0

        head = frames if edge in ("leading", "both") else 0.0
        tail = frames if edge in ("trailing", "both") else 0.0

        old_start, old_end = shot.start, shot.end
        if head < 0 or tail < 0:
            head_room, tail_room = self._empty_room(shot)
            if head < 0:
                cut, first, shared = self._head_removal(shot, -head, head_room)
                head = -cut
            if tail < 0:
                tail = -min(-tail, tail_room)
            if abs(head) < _EPS and abs(tail) < _EPS:
                return 0.0, 0.0
        # A shot may not be padded into nothing; both ends push the tail out,
        # so the guard is on the end alone (removing room is the negative
        # -frames case).
        if self.store.snap(old_end + head + tail) <= old_start:
            return 0.0, 0.0

        with self._content_batch():
            if tail < -_EPS:
                # The plain drag of the end, whose content stays: the head's
                # room, read already, still stands.
                self.resize_shot_bounds(
                    shot_id, old_start, old_end + tail, _enforce=False
                )
            if head < -_EPS:
                self._remove_head_room(shot, -head, first, shared)
            elif head > _EPS:
                self._open_head(shot, head)
            if tail > _EPS:
                self._open_tail(shot, self.store.snap(shot.end + tail))

        head_delta = shot.start - old_start
        tail_delta = shot.end - old_end
        # Holds are deliberately left to the reconcile below rather than
        # enforced per step: the head slide is asked NOT to enforce so the
        # seams are read once, after the start has been put back.
        self.reconcile_system_edits()
        self.store.mark_dirty()
        return head_delta, tail_delta

    def _content_objects(self) -> list:
        """Every object a whole-shot move can reach: what the movers, the pin
        and the retime all act on.

        :meth:`_keyed_transform_times` is the sequencer's OWN definition of
        content (standard transform/visibility and the render-effect
        channels, so a marker attribute never makes an object look animated),
        and this reuses it rather than deciding again — a second rule that
        drifted would pin one set and retime another.  Without a scene
        (:meth:`_scene_available`) it is what the shots claim.

        Union with what the shots claim, which covers the one case the keyed
        walk excludes by design: a shot object animated only on a non-standard
        channel. Stale entries are harmless — the resolution downstream drops
        names nothing resolves.

        Deliberately NOT the shots' object lists: a node no shot claims still
        has its curve cut by the shots' bounds and carried by their envelopes.
        The lists used to be backfilled with everything keyed in a moving
        envelope so the movers would carry it -- which is how a baked rig's
        forty proxy joints became members of all twelve shots of a production
        assembly (531 flat-keyed memberships, each drawing a track).  Handing
        the movers this set keeps the guarantee and leaves membership a label.
        """
        claimed = {obj for shot in self.store.shots for obj in shot.objects}
        if not self._scene_available():
            return sorted(claimed)
        return sorted(claimed | set(self._keyed_transform_times()))

    @_edits(lambda self, **_: [(-_FAR, _FAR)])
    def respace(
        self, gap: float = 0, start_frame: float = 1, respect_locks: bool = True
    ) -> None:
        """Redistribute all shots sequentially with uniform gaps.

        Each shot keeps its current duration but is repositioned so the
        first shot starts at *start_frame* and subsequent shots follow
        with *gap* frames between them.  Locked gaps preserve their
        current width instead of using the uniform *gap* value.
        Keyframes are moved with their shots when a scene is available.

        Delegates to :meth:`ShotPlanner.plan_respace` and :meth:`_apply_plan`
        so the full topology is resolved in memory before any scene write,
        eliminating envelope collisions between moved and not-yet-moved shots.

        Each gap's own content is RETIMED into the gap's new width rather than
        carried rigidly with the shot before it: a gap's width is the thing a
        respace changes, so content living in one has nowhere to be carried to
        (``retime_gaps``; see :meth:`_apply_plan`).

        Every gap is HELD before anything is pinned (:meth:`_enforce_gap_holds`
        first, a no-op where the holds already stand).  A shot's frames after
        its last key hold that key's pose -- the hold rule every other op
        applies -- and the respace pins every bound shape-preservingly, which
        on a tail the hold had not reached yet pinned the curve PLAYED ON
        toward the next shot's first key: the same scene played its tail on
        after a respace and held it after any other op (BACKLOG 2026-10-05;
        maintainer 2026-10-10: tails keep holding, an op on one shot never
        changes what another plays inside its own span).  Held first, the
        tail is a hold segment, which the pin declines, so it stays held at
        its held pose.  Pinning the end instead was measured and rejected:
        padded tails drift toward the next shot's first pose.

        Parameters:
            gap: Frames of gap between consecutive shots.
            start_frame: Timeline frame for the first shot.
            respect_locks: When False, spend *gap* on locked gaps too.  The
                locks are left set either way.
        """
        self._enforce_gap_holds()
        # A seam it closes to 0 stays a frame apart where its poses differ
        # (maintainer 2026-10-11): never refused, never re-timing a shot --
        # and where its gap holds keys, which a zero-width retime would leave
        # inside the next shot (:meth:`_seams_hold_keys`).
        plan, _apart = self._close_flush_seams(
            lambda floors: ShotPlanner.plan_respace(
                self.store,
                gap,
                start_frame,
                respect_locks=respect_locks,
                seam_gaps=floors,
            ),
            keep=self._seams_hold_keys,
        )
        self._run_plan(plan, retime_gaps=True)
        self._enforce_gap_holds()

    def apply_gap(
        self,
        gap: float,
        scope: str = "all",
        shot_id: Optional[int] = None,
        respect_locks: bool = True,
    ) -> bool:
        """Re-space shots so the given *gap* separates them, per *scope*.

        Parameters:
            gap: Desired gap width in frames.
            scope: ``"all"`` respaces every shot from the first shot's
                current start.  ``"start"`` moves *shot_id* so it sits
                *gap* after its predecessor; ``"end"`` moves the
                successor so it sits *gap* after *shot_id*;
                ``"start_end"`` does both.
            shot_id: Anchor shot for the scoped modes (typically the
                active shot).  Ignored for ``"all"``.
            respect_locks: When False, a locked gap is re-spaced like any
                other.  Only ``"all"`` consults the lock table at all -- the
                scoped modes move one shot through ``move_shot``, whose
                ripple never asks -- so it changes nothing for those.

        Returns:
            ``True`` when any shot was repositioned: read from the bounds, so
            shots already that far apart say ``False``.

        Raises:
            ValueError: If *scope* is none of the four.
        """
        self._check_choice("scope", scope, ("all", "start", "end", "start_end"))
        sorted_s = self.sorted_shots()
        if not sorted_s:
            return False
        before = {s.shot_id: (s.start, s.end) for s in sorted_s}

        idx = next((i for i, s in enumerate(sorted_s) if s.shot_id == shot_id), None)
        if scope == "all":
            self.respace(
                gap=gap, start_frame=sorted_s[0].start, respect_locks=respect_locks
            )
        elif idx is not None:
            if scope in ("start", "start_end") and idx > 0:
                self.move_shot(shot_id, sorted_s[idx - 1].end + gap)
                # move_shot ripples neighbors — re-derive the ordering before
                # positioning the successor.
                sorted_s = self.sorted_shots()
                idx = next(
                    (i for i, s in enumerate(sorted_s) if s.shot_id == shot_id),
                    idx,
                )
            if scope in ("end", "start_end") and idx < len(sorted_s) - 1:
                self.move_shot(sorted_s[idx + 1].shot_id, sorted_s[idx].end + gap)
        return {s.shot_id: (s.start, s.end) for s in self.sorted_shots()} != before

    @staticmethod
    def _check_choice(option: str, value: Any, allowed: Tuple[str, ...]) -> None:
        """Raise ``ValueError`` naming *option*'s *allowed* values when *value*
        is none of them: an unknown one fell through to another behavior,
        unsaid (a scope moved nothing, an edge padded nothing or trimmed
        both, a mode fit)."""
        if value not in allowed:
            names = ", ".join(repr(a) for a in allowed)
            raise ValueError(f"{option} must be one of {names}; got {value!r}")

    # ---- serialization --------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize shots and settings to a plain dict."""
        return self.store.to_dict()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ShotSequencer":
        """Restore from serialized data (a store of :attr:`STORE_CLASS`)."""
        return cls(store=cls.STORE_CLASS.from_dict(data))

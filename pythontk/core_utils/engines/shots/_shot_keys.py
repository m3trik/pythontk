# !/usr/bin/python
# coding=utf-8
"""What a scene's keys mean to its shots, over the hooks a DCC adapter supplies.

The scene half of the shot sequencer's core: :class:`_ShotSequencerHooks`, the
contract a DCC's ``ShotSequencer`` fills, and :class:`_ShotKeyRules`, every
rule about keys that is written over it.  The timeline orchestration on top is
:class:`~pythontk.core_utils.engines.shots.shot_sequencer.ShotSequencer`.

Hook contract (override in a DCC subclass; defaults describe an empty scene):

====================================  ========================================
``STORE_CLASS``                       the :class:`ShotStore` class built
                                      when no store is passed
``_scene_available()``                a scene can be read/written
``_content_batch()``                  context grouping a multi-step scene edit
*Which curves*
``_keyed_curves(objects)``            ``(ledger key, curve)`` per keying curve
``_object_curves(obj, attr)``         one object's (one attribute's)
``_content_curves(obj)``              those that drive a content channel
``_curve_for_key(key)``               the curve a ledger key names, or ``None``
``_curve_label(key, curve)``          its name in a refusal
``_shot_nodes(shot)``                 a shot's members the scene still has
``_member_names(shot, names)``        *names* split into listed / unlisted
``_keyed_transform_times()``          the scene's keyed content objects
``_find_keyed_transforms(start, end)``  objects keyed in a range
*What a curve's keys are*
``_key_times`` / ``_key_values``      times and values in a window
``_key_shapes(curve, lo, hi)``        what each key's halves do
``_holds_past(curve, last)``          one value past the first / last key
``_repeats_keys(curve)``              its keys play again past either end
``_curve_moves_in(curve, lo, hi)``    the values vary in a window
``_plays(curve, frames)``             the values it plays at, keyed or not
``_open_curves(curves)``              those whose keys can be moved and cut
``_half_held(lo, hi, obj, attr)``     why an edit there would leave keys behind
``_is_gap_hold(curve, t, claim)``     a key is still the one a hold stepped
*Writing them*
``_cut_keys(curve, lo, hi)``          delete the keys in a window
``_commit_curve_move(curve, ...)``    shift some keys onto clear frames
``recreate_curve_keys(curve, pairs)``  move some keys, each its own way
``_hold_interior_tangents(...)``      keep a moved run's inside as it plays
``_copy_keys(key, curve, ...)``       copy some keys, whole records
``_remember_keys(curve, frames)``     read its keys there; what puts them back
``_insert_pins(wanted)``              key frames without changing what plays
``_key_held_pose(curve, t, ...)``     key the pose where no shape is to split
``_apply_gap_holds`` / ``_take_back_hold``  write a gap hold / undo one
``scale_shot_keys`` / ``scale_object_keys``  retime keys into a new span
``_retime_closing_gaps(retimes)``     retime a closing gap's keys, before moves
``_pin_bound_poses(objs, w, pins)``   key the pose played on bounds, holds too
``_freeze_left_behind(objs, w)``      hold the slopes a leaving run's keys gave
``_hold_moved_slopes(plan, objs)``    hold those a planned move derives again
*One read or write of the whole scene*
``_apply_plan(plan, retime_gaps)``    commit a :class:`MovePlan` (keys + bounds)
``_reconcile_boundaries(plan)``       fencepost reconcile around a plan write
``_curves_keyed_in(objects, w)``      each curve the animator keyed in *w*
``_object_key_times(obj, window)``    the frames an object is keyed on
``_motion_segments(nodes, shot, ...)``  their motion, as segment dicts
``_follow_unresolved_claims(c)``      re-key claims whose owner was renamed
``detect_shots(...)``                 shot regions detected in the scene
*Audio*
``_audio_events()``                   ``{track: [(start, stop), ...]}``
``_move_audio_sequence(seq, delta)``  move one audio sequence
====================================  ========================================

What the keys then MEAN to a shot -- which are content, which the system
planted, which hold nothing, what gives way where moved keys land, where a gap
hold belongs, which sample follows a bound -- is :class:`_ShotKeyRules`, over
those hooks: a rule is not a hook.
"""

from __future__ import annotations

import bisect
import contextlib
import functools
import inspect
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from pythontk.core_utils.engines.shots.shot_apply import ShotApply
from pythontk.core_utils.engines.shots.shot_model import ShotStore
from pythontk.core_utils.engines.shots.shot_plan import (
    GapRetime,
    ShotBoundaryConflict,
    ShotPlanner,
)

# Below this a frame delta is no move at all.
_EPS = 1e-6
# How far past a shot's bounds an unbounded envelope (the first shot's lead-in,
# the last one's tail) is read for content -- the DCC cut's own cap.
_CONTENT_REACH = 1.0e7
# Frames within which a key is ON a frame: the DCC writers' own tolerance.
_KEY_TOL = 1.0e-3
# Values closer than this are one pose, as the DCC hosts compare them.
_POSE_TOL = 1.0e-4


def _edits(touches: Callable) -> Callable:
    """A public method that writes a scene's keys.  Before the outermost one
    writes, it asks whether each key it may touch can go along
    (:meth:`_ShotKeyRules._refuse_half_moves`), so a refusal leaves the scene
    as it was.

    *touches* takes the method's own arguments by name and answers ``[(lo, hi[,
    obj[, attr]]), ...]``: the frames, and the object (its attribute) whose
    keys alone it writes there.  Frames too many refuse an edit that would have
    worked; too few let one stop half way.
    """

    def mark(method: Callable) -> Callable:
        signature = inspect.signature(method)

        @functools.wraps(method)
        def edit(self, *args, **kwargs):
            if self._asked or not self._scene_available():
                return method(self, *args, **kwargs)
            call = signature.bind(self, *args, **kwargs)
            call.apply_defaults()
            for reach in touches(**call.arguments):
                self._refuse_half_moves(*reach)
            self._asked = True
            try:
                return method(self, *args, **kwargs)
            finally:
                self._asked = False

        edit.touches = touches
        return edit

    return mark


def _named_reach(self, obj, attr, times, window, **_) -> List[tuple]:
    """What a move or a copy of named keys touches: the frames
    :meth:`_ShotKeyRules._named_keys` looks for them in."""
    far = ShotPlanner.UNBOUNDED
    lo, hi = (min(times), max(times)) if times else window or (-far, far)
    return [(lo - _KEY_TOL, hi + _KEY_TOL, obj, attr)]


class _ShotSequencerHooks(object):
    """The scene hooks :class:`ShotSequencer` orchestrates, as empty-scene defaults.

    A DCC adapter overrides the ones its scene supports; each default is what
    that hook reports for a scene with no keys, no audio and nothing to hold.
    """

    #: The :class:`ShotStore` class a sequencer builds when handed no store.
    STORE_CLASS = ShotStore

    def _scene_available(self) -> bool:
        """Whether a scene can be read and written (``False``: bounds only)."""
        return False

    def _content_batch(self):
        """Context manager grouping a multi-step scene edit (audio re-sync etc.)."""
        return contextlib.nullcontext()

    def _apply_plan(self, plan, retime_gaps: bool = False) -> None:
        """Commit *plan*: move each shot's content, then its bounds.

        The single chokepoint for every whole-shot mutation (respace, reorder,
        ripple, slide).  *retime_gaps* asks for each changed gap's content to
        be retimed into its new width (:meth:`respace` asks); an adapter
        without gap retiming may ignore it.  The default commits the bounds
        only (``ShotApply.apply`` with no writers).
        """
        ShotApply.apply(plan, self.store)

    @staticmethod
    def _find_keyed_transforms(start: float, end: float, **kwargs) -> List[str]:
        """Objects MOVING inside ``[start, end]`` (``define_shot``'s default
        members).  ``evaluated=True`` also reads each curve's values at the
        window's ends, so one key of a curve moving through it counts."""
        return []

    def _member_names(self, shot, names: List[str]) -> Tuple[List[str], List[str]]:
        """``(listed, unlisted)``: *shot*'s own spelling of the *names* it
        lists, and the *names* it does not list.  A DCC whose members can be
        spelled more than one way (a short name and its long path) matches by
        the object they name; the default compares the names as given."""
        listed = [n for n in names if n in shot.objects]
        return listed, [n for n in names if n not in shot.objects]

    # ---- the scene's curves: what the rules below read and write -----------

    @staticmethod
    def _shot_nodes(shot) -> List[str]:
        """*shot*'s members the scene still has, each under a name that finds
        one object."""
        return list(shot.objects)

    def _keyed_curves(self, objects: Iterable[str]) -> List[Tuple[str, Any]]:
        """``(ledger key, curve)`` for every curve keying *objects*, each once.

        The key is what :attr:`ledger` files the curve's claims under: its
        name, or its identity where a curve has no name of its own.  The curve
        is whatever the hooks below take.  One read for the whole list: a
        question about the whole scene asks this.
        """
        return []

    def _object_curves(
        self, obj: str, attr: Optional[str] = None
    ) -> List[Tuple[str, Any]]:
        """:meth:`_keyed_curves` of one object: those keying *attr*, or all."""
        return []

    def _content_curves(self, obj: str) -> List[Tuple[str, Any]]:
        """*obj*'s curves that drive a content channel: what its marks and its
        motion are read from."""
        return []

    def _curve_for_key(self, key: str) -> Any:
        """The curve a ledger key names, ``None`` when the scene has it no
        longer.  Pure default: the key itself -- without a scene nothing is
        known gone, so nothing is forgotten."""
        return key

    @staticmethod
    def _curve_label(key: str, curve) -> str:
        """The name a refusal shows a person for *curve*."""
        return key

    def _object_key_times(
        self, obj: str, window: Optional[Tuple[float, float]] = None
    ) -> List[float]:
        """The frames *obj* is keyed on (inside *window*), whatever plays the
        keys -- an animation layer's too -- ascending, each once."""
        return []

    @staticmethod
    def _key_times(curve, window: Optional[Tuple[float, float]] = None) -> List[float]:
        """*curve*'s key times (inside *window*, closed; none of one that ends
        before it starts), ascending."""
        return []

    @staticmethod
    def _key_values(curve, lo: float, hi: float) -> List[float]:
        """The values of *curve*'s keys inside ``[lo, hi]``, in time order."""
        return []

    @staticmethod
    def _key_shapes(curve, lo: float, hi: float) -> List[Tuple[bool, str, str]]:
        """``(holds, in half, out half)`` per key of *curve* inside ``[lo,
        hi]``, in time order.

        *holds*: the segment after the key plays flat to a key of the same
        value, whatever the halves say (a step, a straight line).  A half is
        ``"level"``, ``"derived"`` (sloped, and computed from the keys beside
        its own, so the DCC computes it again when one of them goes) or
        ``"set"`` (sloped, and stays as it is).
        """
        return []

    @staticmethod
    def _holds_past(curve, last: bool) -> bool:
        """Whether *curve* holds one value past its *last* (else its first)
        key: a constant extrapolation."""
        return False

    @staticmethod
    def _repeats_keys(curve) -> bool:
        """Whether *curve* plays the span between its first and last key
        again, before the one or after the other: a cycle, an oscillation."""
        return False

    @staticmethod
    def _curve_moves_in(curve, lo: float, hi: float) -> bool:
        """Whether *curve*'s keys inside ``[lo, hi]`` vary in value: a key is
        not animation, a change of value is."""
        return False

    @staticmethod
    def _plays(curve, frames: List[float]) -> List[float]:
        """The value *curve* plays at each of *frames*, keyed or not (a hold,
        an interpolation, its extrapolation), in :meth:`_key_values`' unit."""
        return [0.0] * len(frames)

    @staticmethod
    def _open_curves(curves) -> list:
        """Those of *curves* whose keys an edit can write: the DCC's own edit
        of the others (locked, a locked layer's, referenced) does nothing.
        Asked for a whole pass at once: what is locked can cost a look over
        the scene."""
        return list(curves)

    def _half_held(
        self, lo: float, hi: float, obj: Optional[str] = None, attr: Optional[str] = None
    ) -> str:
        """Why an edit of the keys inside ``[lo, hi]`` would take a channel of
        *obj* (*attr*'s; default: of the scene's content) apart: several curves
        key it (animation layers), and some of them must stay as they are.
        ``""`` where none does."""
        return ""

    @staticmethod
    def _cut_keys(curve, lo: float, hi: float) -> bool:
        """Delete *curve*'s keys inside ``[lo, hi]``; ``False`` when none came
        off (a locked, linked or referenced curve keeps them)."""
        return False

    @classmethod
    def _commit_curve_move(
        cls,
        curve,
        times: List[float],
        delta: float,
        eps: float = _KEY_TOL,
        ledger=None,
        ledger_key: Optional[str] = None,
    ) -> bool:
        """Shift *curve*'s keys at *times* (matched within *eps*) by *delta*:
        whole key records, onto frames a run finds clear
        (:meth:`_clear_destination`); some keys of a run may land on one that
        stays, and replace it.  *ledger*'s claims on *ledger_key* (default:
        the curve) go with the keys that moved: one the DCC keeps where it is
        keeps its claims, and a replaced one loses them.  ``False`` when none
        moved (:meth:`_cut_keys`)."""
        return False

    @classmethod
    def recreate_curve_keys(
        cls,
        curve,
        pairs: List[Tuple[float, float]],
        eps: float = _KEY_TOL,
        ledger=None,
        ledger_key: Optional[str] = None,
    ) -> bool:
        """Move *curve*'s keys by *pairs*, ``[(old, new), ...]``, each its own
        way, so that none lands on another's old frame and is taken for it.
        The rest is :meth:`_commit_curve_move`'s."""
        return False

    @classmethod
    def _hold_interior_tangents(
        cls,
        curve,
        times: List[float],
        delta: float,
        eps: float = _KEY_TOL,
        ledger=None,
        ledger_key: Optional[str] = None,
    ) -> Callable[[], Any]:
        """Read the halves that face INTO the run at *times*, about to move by
        *delta*; returns what puts them back on it once it has.  A derived
        half is computed from the keys on both sides of its own, so a run
        that leaves a neighbor behind comes out with its own first and last
        segment reshaped.  Pure default: nothing to hold."""
        return lambda: None

    def _copy_keys(self, key: str, curve, times: List[float], delta: float) -> int:
        """Copy *curve*'s keys at *times* *delta* frames on, whole records,
        the landing zone cleared first; keys copied.  A copy is the
        animator's: a claim stays on the key it was made for."""
        return 0

    def _remember_keys(self, curve, beside: List[float]) -> Callable[[], Any]:
        """Read the keys of *curve* that one put in on a frame of *beside*
        reshapes; returns what gives those still there the slopes, types and
        values they had."""
        return lambda: None

    def _insert_pins(
        self, wanted: List[Tuple[str, Any, List[float]]]
    ) -> Tuple[List[Tuple[str, float]], int]:
        """Key each ``(key, curve, frames)`` of *wanted* on its frames without
        changing what it plays: only inside its key range, never on a key,
        never inside a hold.  ``(inserted, moved)``: the ``(key, frame)`` pairs
        keyed, and how many curves had a key a hair off a frame put ON it
        instead (a DCC that holds no two keys that close).  Offered every
        unheld seam on every edit, so declining has to be cheap."""
        return [], 0

    def _motion_segments(
        self,
        nodes: List[str],
        shot,
        ignore: Optional[str],
        motion_rate: float,
        ignore_holds: bool,
    ) -> List[Dict[str, Any]]:
        """The motion of *nodes* inside *shot* as segment dicts: the library's
        ``SegmentKeys.collect_segments``."""
        return []

    def _audio_events(self) -> Dict[str, List[Tuple[float, Optional[float]]]]:
        """``{track: [(start, stop), ...]}``, read fresh; a *stop* of ``None``
        is a track that defines none."""
        return {}

    def _is_gap_hold(self, curve, t: float, claim) -> bool:
        """Whether the key at *t* still holds and is still the one a gap hold
        stepped (*claim*, ``ShotEditLedger.is_same_key``)."""
        return False

    def _take_back_hold(self, curve, t: float, claim) -> None:
        """Give the key at *t* what it had before a gap hold stepped it, as
        *claim* recorded it."""

    def _apply_gap_holds(self, seams: Dict[str, list]) -> int:
        """Hold the gaps at *seams*."""
        return 0

    def _pin_bound_poses(
        self,
        objects: List[str],
        window: Tuple[float, float],
        pins: List[Tuple[float, int, str]],
        attr: Optional[str] = None,
        crossing: bool = False,
        cut: bool = False,
        moving: bool = False,
    ) -> int:
        """Key the pose each of *objects*' (*attr*'s) curves plays on every
        bound frame *pins* names (``[(frame, shot_id, edge), ...]``), on the
        curves with a key inside *window* (closed, tolerance already in it)
        -- content about to LEAVE, so the
        shots on those bounds keep what it gave them.  *crossing*: the curves
        whose segment runs across *window* keyless too -- the window is about
        to close (a delete), which re-times that segment.  Unlike
        :meth:`_pin_bound_keys` a held or extrapolated pose is keyed too: the
        key making the hold is the one leaving.  *cut*: the keys inside
        *window* are deleted next, so an end inside a hold that one of them
        closes is keyed too.  *moving*: what lies beside these bounds is about
        to change, so a held or extrapolated pose is keyed on either edge (an
        end the gap's own hold keeps excepted), but on no curve that plays one
        pose all along (:meth:`_plays_one_pose`).  Every key put in is claimed
        for its bound, ``stays``.  Returns the number of keys put in.
        """
        return 0

    def _hold_moved_slopes(self, plan, content) -> Callable[[], Any]:
        """Before *plan* moves its runs of *content*'s keys: read the slopes the
        DCC derives again, on their ends and on the keys they leave beside them.
        Returns the restore, which holds each that came out changed."""
        return lambda: None

    @classmethod
    def _key_held_pose(
        cls, curve, frame: float, edge: Optional[str], times: List[float]
    ) -> bool:
        """Key on *curve*, keyed at *times*, the value it plays at *frame* with
        no shape to split there (a hold, the level or line past an end), for the
        shot bound *edge* (``None``: either).  True when a key went in."""
        return False

    def _freeze_left_behind(
        self,
        objects: List[str],
        window: Tuple[float, float],
        attr: Optional[str] = None,
    ) -> int:
        """Hold, on each of *objects*' (*attr*'s) curves keyed inside
        *window* (a run about to LEAVE), the derived slope of the keys it
        leaves behind: the last key before it keeps its IN half, the first
        after it its OUT half, each at the angle it plays now.  A derived
        slope is computed from both neighbors, so with the run gone those
        keys re-derive and the content they close or open plays differently
        (:meth:`move_sequences_to_shot`; a gap hold's stepped key's IN half
        excepted, BACKLOG 2026-10-11, the held tail).  Returns the halves
        held.  Pure default: nothing to hold."""
        return 0

    def _retime_closing_gaps(self, retimes: List[GapRetime]) -> int:
        """Retime each gap of *retimes* -- one a placement narrows to the
        frame the closing rule kept -- BEFORE anything moves: its keys
        compress toward its left edge, inside the gap they are in, their
        claims with them (the respace's shrink stage, the DCC's own gap
        retime).  Returns the curves retimed.  Pure default: none."""
        return 0

    def _follow_unresolved_claims(self, curves) -> bool:
        """Re-key the claims among *curves* whose owner was renamed, before a
        pass forgets what it cannot resolve: for keys that embed the owner's
        name.  Pure default: nothing to follow."""
        return False

    def _reconcile_boundaries(self, plan) -> Callable[[], None]:
        """Reconcile shared samples around a plan write; returns the finisher.

        The chokepoint every whole-shot move passes (:meth:`_apply_plan`), so it
        is where a split seam is made whole whatever op opened it: a keyed
        shared sample is copied onto the following shot's new start (on a curve
        keyed on one side of it alone, only where the plan parts the two:
        ``_parted``), and a KEYLESS one is first pinned with the preceding
        shot's own pose (:meth:`_opened_seams`,
        :meth:`ShotPlanner.keyless_seam`)."""
        return lambda: None

    def _move_audio_sequence(self, seq: Dict[str, Any], delta: float) -> None:
        """Move one audio sequence (``seq["kind"] == "audio"``) by *delta*."""

    @_edits(lambda self, old_start, old_end, **_: [(old_start, old_end)])
    def scale_shot_keys(
        self, old_start: float, old_end: float, new_start: float, new_end: float
    ) -> None:
        """Retime every content key inside ``[old_start, old_end]`` into the new span."""

    @_edits(lambda self, obj, old_start, old_end, **_: [(old_start, old_end, obj)])
    def scale_object_keys(
        self,
        obj: str,
        old_start: float,
        old_end: float,
        new_start: float,
        new_end: float,
    ) -> None:
        """Retime *obj*'s keys inside ``[old_start, old_end]`` into the new
        span, a behavior's keys left on their frames (:meth:`looks_on`)."""

    @staticmethod
    def _keyed_transform_times() -> dict:
        """``{object: the first and last key time of each curve}`` for the
        scene's keyed content."""
        return {}

    def _curves_keyed_in(
        self, objects: Iterable[str], window: Tuple[float, float]
    ) -> List[Tuple[str, List[float], Callable[[float], float]]]:
        """``(object, times, plays)`` for each curve of *objects* the animator
        keyed inside *window* (closed): those key times in order, and the
        value the curve plays at a frame.  Every curve in one pass: this is
        what a question about the whole scene asks."""
        return []

    def detect_shots(self, **kwargs) -> List[Dict[str, Any]]:
        """Shot-region candidates detected in the scene (none without one)."""
        return []


class _ShotKeyRules(_ShotSequencerHooks):
    """What a scene's keys mean to its shots: which are content, which are the
    system's own, which hold nothing, and which go, stay or follow when a
    bound moves.

    Decided once, over the curve hooks above; a DCC adapter reads and writes
    its scene and decides none of it.  Every rule is the empty scene's answer
    when there is no scene.
    """

    #: How many value-less keys of the animator's own a member may have in a
    #: shot and still be drawn as marks: more is a bake.
    ISOLATED_KEY_LIMIT = 4

    #: An edit has asked about the keys it touches, and is running (:func:`_edits`).
    _asked = False

    def __init_subclass__(cls, **kwargs):
        """An adapter's own form of an edit asks what the edit asks."""
        super().__init_subclass__(**kwargs)
        for name, method in list(vars(cls).items()):
            marked = getattr(super(cls, cls), name, None)
            touches = getattr(marked, "touches", None)
            if touches is not None and not hasattr(method, "touches"):
                setattr(cls, name, _edits(touches)(method))

    # ---- one curve's keys --------------------------------------------------

    @classmethod
    def _runs_past(cls, curve, last: bool) -> bool:
        """Whether *curve* goes on past its *last* (else its first) key in a line
        that slopes: what a shot out there plays moves with that key."""
        times = cls._key_times(curve)
        if not times or cls._holds_past(curve, last) or cls._repeats_keys(curve):
            return False
        end, out = (times[-1], 1.0) if last else (times[0], -1.0)
        pose, beyond = cls._plays(curve, [end, end + out])
        return abs(beyond - pose) > _POSE_TOL

    @classmethod
    def _plays_one_pose(cls, curve, times: List[float]) -> bool:
        """Whether *curve*, keyed at *times*, plays one pose whichever of its keys
        leave: all of one value, and no half slopes (equal keys overshoot, and
        what an end key or a step hides shows beside another key)."""
        if cls._curve_moves_in(curve, times[0], times[-1]):
            return False
        shapes = cls._key_shapes(curve, times[0] - _KEY_TOL, times[-1] + _KEY_TOL)
        return len(shapes) == len(times) and all(
            into == "level" and (holds or out == "level") for holds, into, out in shapes
        )

    @classmethod
    def _keeps_keys(cls, curve) -> bool:
        """Whether *curve*'s keys stay as they are (:meth:`_open_curves`, which
        takes a whole pass)."""
        return not cls._open_curves([curve])

    @classmethod
    def _key_time_at(cls, curve, t: float, eps: float = _KEY_TOL) -> Optional[float]:
        """Time of *curve*'s key within *eps* of *t*, or ``None``.

        A key sits where the last move left it -- the asked frame plus float
        noise -- so every lookup is a window, and the caller works from the
        time it gets BACK, never from the time it asked for.
        """
        found = cls._key_times(curve, (t - eps, t + eps))
        return float(found[0]) if found else None

    @classmethod
    def _any_key_at(cls, curves, frame: float, eps: float = _KEY_TOL) -> bool:
        """Whether any of *curves* holds a key within *eps* of *frame*: the
        ``seam_keyed`` question ``ShotStore.enclosing_bounds`` asks of the
        curves a landing rides on."""
        return any(cls._key_time_at(c, frame, eps) is not None for c in curves)

    @classmethod
    def _same_value(cls, curve, t_a: float, t_b: float, eps: float = _KEY_TOL) -> bool:
        """Whether *curve*'s keys at *t_a* and *t_b* hold the same value (to
        ``1e-6``, relative above 1) -- a pose already waiting at *t_b*."""
        a = cls._key_values(curve, t_a - eps, t_a + eps)
        b = cls._key_values(curve, t_b - eps, t_b + eps)
        if not a or not b:
            return False
        return abs(a[0] - b[0]) <= 1e-6 * max(1.0, abs(a[0]), abs(b[0]))

    @classmethod
    def _sample_is_redundant(cls, curve, t: float, terminal: bool = True) -> bool:
        """True when cutting *curve*'s key at *t* cannot change what it plays.

        Equal values are NOT enough: with smooth halves this key is what PINS
        the plateau (cutting the middle of a spline plateau moved the curve
        0.83 units).  Three conditions, over the key and the one or two beside
        it:

        1. they all carry its value, and the curve plays it from one to the
           next (a half that slopes there is a pose no key shows);
        2. the segment its removal leaves plays flat: the key before it holds
           across the span, or the two halves facing into it are level;
        3. no surviving key is RESHAPED.  A derived half is computed from the
           keys on both sides of its own, so the one facing AWAY from the cut
           is computed again too -- how the damage hid: on a production
           visibility curve the key before stepped (so 2 held) while its
           derived IN half quietly marched 2.12 -> 1.85 -> 1.12 -> 0.81 across
           four unrelated group drags.  A level one is safe: the neighbor it
           gains carries this key's value.

        That is what a released boundary sample satisfies: a copy of the pose
        across the seam, on a curve that was already holding.  Anything else
        carries shape, and shape is never cut to tidy up.

        *terminal* admits the curve's first or last key, which has no neighbor
        on one side: the hold beyond it is shape only while something can
        differ there (:meth:`_holds_past`), and either one times every repeat
        of a curve that plays its keys again (:meth:`_repeats_keys`), those on
        the far side too.  This is where the LAST shot's end
        samples ended up -- never cut, and once disowned they held every
        trailing trim of that shot at its old end.  The MARKER scan turns it
        off: a flat member's bookend on a bound is the animator's own mark to
        draw though the curve would play the same without it.

        A classmethod because the movers ask it of the keys a move is about to
        land on: "is there a pose here, or only a hold?" is one test.
        """
        times = cls._key_times(curve)
        i = bisect.bisect_left(times, t - _KEY_TOL)
        if len(times) < 2 or i >= len(times) or times[i] > t + _KEY_TOL:
            return False
        last = i == len(times) - 1
        if (i == 0 or last) and not (
            terminal and cls._holds_past(curve, last) and not cls._repeats_keys(curve)
        ):
            return False
        first = max(i - 1, 0)
        span = times[first : i + 2]
        lo, hi = span[0] - _KEY_TOL, span[-1] + _KEY_TOL
        # The values first, in one read: most keys fail here.
        values = cls._key_values(curve, lo, hi)
        if len(values) != len(span):
            return False  # something else sits in the span
        if any(abs(v - values[i - first]) > _POSE_TOL for v in values):
            return False
        shapes = cls._key_shapes(curve, lo, hi)
        if len(shapes) != len(span):
            return False  # unreadable: assume the key carries shape
        for a, b in (*zip(shapes, shapes[1:]), (shapes[0], shapes[-1])):
            if not a[0] and (a[2], b[1]) != ("level", "level"):
                return False
        del shapes[i - first]
        return not any("derived" in halves for _holds, *halves in shapes)

    @classmethod
    def _cut_sample(
        cls,
        curve,
        t: float,
        ledger=None,
        ledger_key: Optional[str] = None,
        eps: float = _KEY_TOL,
        keep: int = 2,
    ) -> bool:
        """Cut *curve*'s key at *t* and every claim *ledger* has on it (under
        *ledger_key*, default: the curve) -- a gap hold's step too, or what
        lands on the frame next inherits it.  The one key nearest *t*: another
        a hair from it is another shot's pose, which nobody judged.  Never
        below *keep* keys: a DCC may delete a curve with its last key, and its
        connection along with it.  A curve the DCC refuses to cut keeps its
        key and its claims."""
        times = cls._key_times(curve)
        at = min(times, key=lambda k: abs(k - t), default=t)
        if len(times) <= keep or abs(at - t) > eps:
            return False
        if not cls._cut_keys(curve, at, at):
            return False
        if ledger is not None:
            ledger.release(ledger_key or curve, t)
        return True

    def _cut_carried_sample(self, key: str, curve, t: float, value: float) -> None:
        """Cut the carried seam sample left at *t* once its re-key is down.

        Only a key still holding the carried pose (*value*) is cut -- anything
        else there now is not the sample -- and never a curve's last one.
        """
        landed = self._key_time_at(curve, t)
        held = [] if landed is None else self._key_values(curve, landed, landed)
        if held and abs(float(held[0]) - value) <= _POSE_TOL:
            self._cut_sample(curve, landed, self.ledger, key, keep=1)

    # ---- whose key it is ---------------------------------------------------

    def _animator_key_times(
        self, key: str, curve, window: Optional[Tuple[float, float]] = None
    ) -> List[float]:
        """*curve*'s key times (inside *window*) that are the animator's own.

        The samples the system itself planted for a shot bound -- the
        ledger's claimed keys -- are left out.  Planted BECAUSE a bound is
        there, such a sample follows the bound when it moves, so no scan that
        decides where content begins or ends may count it.  Measured
        2026-09-06 on the production assembly: "Step 9.1.1-3" [2430, 2863]
        would not trim because every one of its 144 curves had its last
        in-range key at 2863, its own end sample; the content ended at 2817.
        A hold the system merely STEPPED onto the animator's key is not a
        claimed key, so that key still counts.
        """
        system = self.ledger.key_times(key)
        eps = self.ledger.eps
        return [
            t
            for t in self._key_times(curve, window)
            if not any(abs(t - k) <= eps for k in system)
        ]

    def _animator_times_in(
        self, obj: str, attr: Optional[str], window: Tuple[float, float]
    ) -> List[float]:
        """The animator's key times on *obj*'s (*attr*'s) curves inside *window*."""
        return [
            t
            for key, curve in self._object_curves(obj, attr)
            for t in self._animator_key_times(key, curve, window)
        ]

    def _ledger_curves(self, obj: str, attr: Optional[str] = None) -> List[str]:
        """The ledger's keys for *obj*'s curves: *attr*'s, or every one."""
        return [key for key, _curve in self._object_curves(obj, attr)]

    def _object_key_probe(self, obj: str) -> Callable[[float], bool]:
        """``frame -> bool``: whether *obj* holds a key at that frame."""
        curves = [curve for _key, curve in self._object_curves(obj)]
        return lambda frame: self._any_key_at(curves, frame)

    def _animator_marks(self, curves: List[Tuple[str, Any]], shot) -> List[float]:
        """The keys of *curves* inside *shot* that are the animator's own marks.

        The samples the system planted for a bound are left out
        (:meth:`_animator_key_times`), and so is an unclaimed key sitting ON
        a bound that provably holds nothing (:meth:`_sample_is_redundant`)
        -- the shape a released bound sample takes.  Measured 2026-09-07 on
        "Step 9.1.1-3" [2358, 2791] of the production assembly: seven of the
        ten members drawn had exactly two keys in the shot, its own two
        bound samples, flat on every channel, and were shown as members on
        the strength of them ("confusing clutter within the shot").
        """
        return sorted(
            {
                float(t)
                for key, curve in curves
                for t in self._animator_key_times(key, curve, (shot.start, shot.end))
                if not (
                    self._on_bound(shot, t)
                    and self._sample_is_redundant(curve, t, terminal=False)
                )
            }
        )

    @staticmethod
    def _on_bound(shot, t: float) -> bool:
        """Whether *t* is one of *shot*'s two bounds."""
        return min(abs(t - shot.start), abs(t - shot.end)) <= _KEY_TOL

    def _point_clip_curves(
        self,
        obj: str,
        t: float,
        attr_name: Optional[str] = None,
        shot=None,
        eps: float = _KEY_TOL,
    ) -> List[Tuple[str, Any]]:
        """``(ledger key, curve)`` per curve a point clip of *obj* at *t*
        stands for (:meth:`move_stepped_keys`).

        *attr_name* (a sub-row clip): that attribute's curves.  Otherwise the
        curves the mark was drawn from: the content curves whose key at *t* is
        one of the marks *shot* shows (:meth:`_animator_marks`), stepped or
        not -- so a claimed bound sample on another channel stays on its
        bound.  Without *shot*, the content curves with an animator's key at
        *t*.
        """
        if attr_name:
            return self._object_curves(obj, attr_name)
        out = []
        for key, curve in self._content_curves(obj):
            if shot is None:
                marks = self._animator_key_times(key, curve, (t - eps, t + eps))
            else:
                marks = self._animator_marks([(key, curve)], shot)
            if any(abs(m - t) <= eps for m in marks):
                out.append((key, curve))
        return out

    # ---- what a shot holds -------------------------------------------------

    def collect_object_segments(
        self,
        shot_id: int,
        ignore: Optional[str] = None,
        motion_rate: float = 1e-3,
        ignore_holds: bool = True,
    ) -> List[Dict[str, Any]]:
        """Collect per-object animation segments within a shot's range.

        A shot with no member the scene still has is filled with what moves
        in its range first (the system's own fill, not a hand edit: the
        manifest's ``edited_by_hand`` reads past it; unresolved members stay).

        Parameters:
            shot_id: The shot whose objects and range to query.
            ignore: Attribute pattern(s) to exclude.
            motion_rate: Per-frame rate-of-change threshold.
            ignore_holds: If True (default), flat-key hold spans are excluded
                so only actual motion is shown.  When False, trailing holds
                are absorbed into adjacent motion segments (wider clips) and
                hold-only objects produce a single segment spanning all keys.

        Returns:
            Segment dicts grouped by object: ``"obj"``, ``"curves"``,
            ``"keyframes"``, ``"start"``, ``"end"``, ``"duration"`` and
            ``"segment_range"``.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None or not self._scene_available():
            return []
        nodes = self._shot_nodes(shot)
        if not nodes:
            discovered = self._find_keyed_transforms(shot.start, shot.end)
            if discovered:
                self.store.add_system_members(shot.shot_id, discovered)
                nodes = self._shot_nodes(shot)
            if not nodes:
                return []
        segments = self._motion_segments(nodes, shot, ignore, motion_rate, ignore_holds)
        if not ignore_holds:
            return segments
        covered = {s["obj"] for s in segments}
        for obj in nodes:
            times = (
                self._object_key_times(obj, (shot.start - _EPS, shot.end + _EPS))
                if obj not in covered
                else []
            )
            if not times:
                continue
            curves = self._content_curves(obj)
            if any(
                self._curve_moves_in(curve, shot.start, shot.end)
                for _key, curve in curves
            ):
                # It MOVES in the shot but produced no segment: its motion sits
                # below *motion_rate* (a slow drift).  One span-of-keys track.
                segments.append(
                    {
                        "obj": obj,
                        "curves": [curve for _key, curve in self._object_curves(obj)],
                        "keyframes": times,
                        "start": times[0],
                        "end": times[-1],
                        "duration": times[-1] - times[0],
                        "segment_range": (times[0], times[-1]),
                    }
                )
                continue
            # Keys that are all flat are not animation: on a baked rig every
            # object has a key in every shot.  A FEW of the animator's OWN are
            # marks -- typically the lone key Move to Shot just brought here --
            # drawn as stepped points so the move is visible where it landed
            # (2026-09-07: "the key did not arrive").
            marks = self._animator_marks(curves, shot)
            if len(marks) <= self.ISOLATED_KEY_LIMIT:
                segments.extend(self._point_segment(obj, t) for t in marks)
        return segments

    def _collect_audio_sequences(
        self, start: float, end: float
    ) -> List[Dict[str, Any]]:
        """Audio overlapping ``[start, end]`` as sequence dicts: ``{"kind":
        "audio", "obj": <track>, "start", "end"}``.  A track with no defined
        stop falls back to *end*, so a finite range can be reported."""
        sequences: List[Dict[str, Any]] = []
        for track, events in self._audio_events().items():
            for ev_start, stop in events:
                ev_end = float(end) if stop is None else stop
                if ev_end < start or ev_start > end:
                    continue
                sequences.append(
                    {"kind": "audio", "obj": track, "start": ev_start, "end": ev_end}
                )
        return sequences

    def _trailing_content_extent(self, shot) -> float:
        """Last frame of *shot*'s content past its end (keys and audio).

        Keys owned by OTHER shots are excluded (shared objects), matching
        the outer-content probe in :meth:`fit_shot_to_content`.  Audio past
        the last shot's end has no other owner, so every trailing event
        counts.  Returns ``shot.end`` when nothing trails.
        """
        extent = shot.end
        if not self._scene_available():
            return extent
        others = [
            (s.start - _EPS, s.end + _EPS)
            for s in self.store.shots
            if s.shot_id != shot.shot_id
        ]
        for obj in self._shot_nodes(shot):
            for t in self._object_key_times(obj):
                if t > extent and not any(lo <= t <= hi for lo, hi in others):
                    extent = t
        for events in self._audio_events().values():
            for ev_start, stop in events:
                extent = max(extent, ev_start if stop is None else stop)
        return extent

    def _key_extent(
        self, shot, probe_outside: bool, reach: Optional[float] = None
    ) -> tuple:
        """Where *shot*'s content actually sits, as the keys tell it.

        Returns ``(inner_start, inner_end, outer_start, outer_end, on_bound)``:
        the first and last animator key inside the shot's span, the same
        outside it when *probe_outside* (the shot's own envelope: the trailing
        gap up to the next shot, and the open timeline before the first
        shot), and the keys that sit ON a bound but hold nothing (below).
        Each is ``None`` when there is no such key.  The one scan behind
        :meth:`fit_shot_to_content` and the plain drag's clamp in
        :meth:`resize_shot_bounds`, so trim and drag agree on what "content"
        is.

        The outer probe reads this shot's ENVELOPE and nothing more: the
        trailing gap up to the next shot's start -- which is what the ripple
        planner moves WITH this shot -- and, only when no shot precedes it,
        the open timeline before its start.  A key anywhere else is some
        other shot's: inside a neighbor's span outright, or in a gap that
        neighbor's envelope carries.  The old probe skipped only the spans,
        so a fade tail parked in a FAR gap -- routine on a shared object --
        read as this shot's own overhang.  Measured on a production assembly:
        one 15-frame Move to Shot into "Step 3.1" [80-430] grew it to
        [66-3468], slid the source shot back 14 frames and rippled the other
        ten shots by 3038.

        Per curve -- every one on a member, not its transform channels only:
        the movers carry them all -- and the animator's keys only: a pin the
        system planted on the bound is not content (see
        :meth:`_animator_key_times`; counting it made a pinned end
        untrimmable).  Content is MOTION -- the model every track and member
        list here follows -- so a curve that never moves inside the probed
        window is a hold, and a hold's keys hold no bound.  The key rule
        protects the hold TAIL of a curve that does move in the shot
        (2026-09-03, "Step 4.1"), not a proxy joint baked flat across the
        whole timeline: forty of those, keyed every two frames, pinned
        "Step 2.1" [34, 66] to 66 while its last clip ended at 64
        (2026-09-06), and deleting the keys on the bound by hand only exposed
        the next baked key two frames back.

        ``on_bound`` (``[(ledger key, time), ...]``) is the one exception to
        the key rule: an UNCLAIMED key sitting exactly on a bound that is
        provably redundant (:meth:`_sample_is_redundant`).  Such a key is what
        a released bound sample becomes -- the system's own pin, disowned by
        an earlier edit and indistinguishable from the animator's key from
        then on -- and it pinned "Step 4.2-3" [975, 1312] to 1312 on four
        channels of ``SIDE_B_LOC`` while their motion ended at 1297 (reported
        2026-09-06: "why can't I trim step 4.2-3?"; the ``SIDE_A_LOC``
        twins still carried their claim at 1312).  It holds no bound, and
        :meth:`_cut_passed_bound_keys` removes it once a bound has moved past
        it, so nothing lands around it later.

        *reach* (frames) is the explicit "extend to the keys I set" probe:
        the outer window becomes BOTH gaps, each cut at *reach* from the
        bound -- the leading gap too, up to (never on) the previous shot's
        end, since the animator who set a key just before the shot means it
        for this shot whatever the ripple planner's envelope says.  A
        neighbor's own span is never read.
        """
        on_bound: List[Tuple[str, float]] = []
        if not shot.objects or not self._scene_available():
            return None, None, None, None, on_bound
        ordered = self.sorted_shots()
        idx = next(i for i, s in enumerate(ordered) if s.shot_id == shot.shot_id)
        head_is_open = idx == 0
        prev_end = ordered[idx - 1].end if idx > 0 else None
        tail_ceiling = ordered[idx + 1].start if idx + 1 < len(ordered) else None
        lo, hi = shot.start, shot.end
        if probe_outside:
            open_lo, open_hi = -ShotPlanner.UNBOUNDED, ShotPlanner.UNBOUNDED
            hi = open_hi if tail_ceiling is None else tail_ceiling
            if reach is not None:
                lo = max(shot.start - reach, open_lo if prev_end is None else prev_end)
                hi = min(shot.end + reach, hi)
            elif head_is_open:
                lo = open_lo
        inner: set = set()
        before: set = set()
        after: set = set()
        for key, curve in self._keyed_curves(self._shot_nodes(shot)):
            if not self._curve_moves_in(curve, lo, hi):
                continue
            for t in self._animator_key_times(key, curve):
                if shot.start <= t <= shot.end:
                    if self._on_bound(shot, t) and self._sample_is_redundant(curve, t):
                        on_bound.append((key, t))
                    else:
                        inner.add(t)
                elif not probe_outside:
                    continue
                elif t < shot.start:
                    if reach is None:
                        mine = head_is_open  # else the gap is the previous shot's
                    else:
                        # Within reach, and past the previous shot's closing
                        # sample (that key is its fencepost, not this gap's).
                        mine = t >= lo - _KEY_TOL and (
                            prev_end is None or t > prev_end + _KEY_TOL
                        )
                    if mine:
                        before.add(t)
                elif (tail_ceiling is None or t < tail_ceiling - _EPS) and (
                    reach is None or t <= hi + _KEY_TOL
                ):
                    after.add(t)
        return (
            min(inner, default=None),
            max(inner, default=None),
            min(before, default=None),
            max(after, default=None),
            on_bound,
        )

    # ---- cuts --------------------------------------------------------------

    def _cut_passed_bound_keys(
        self,
        on_bound: List[Tuple[str, float]],
        old_start: float,
        old_end: float,
        new_start: float,
        new_end: float,
    ) -> int:
        """Cut the redundant on-bound keys (:meth:`_key_extent`) a bound has
        just moved past, so the frames they sit on are clear before anything
        ripples onto them.  A key on a bound that did not move stays.  Returns
        the number cut."""
        cut = 0
        for key, t in on_bound:
            passed = (abs(t - old_end) <= _KEY_TOL and new_end < t - _KEY_TOL) or (
                abs(t - old_start) <= _KEY_TOL and new_start > t + _KEY_TOL
            )
            curve = self._curve_for_key(key) if passed else None
            if curve is not None:
                cut += self._cut_sample(curve, t, self.ledger, key)
        return cut

    def _owned_window(self, shot_id: int) -> Tuple[float, float]:
        """The closed window of the keys *shot_id* owns, tolerance in it: what
        a delete cuts.

        It comes from :meth:`_shot_envelope`, so a sample shared with
        a contiguous NEIGHBOR stays with the neighbor that owns it --
        deleting a shot must not take the previous shot's closing pose with
        it.  A closing sample shared with a flush next shot is that shot's
        opening pose too, and its alone once this one is gone: it stays, and
        the closing rule decides how that shot lands (maintainer 2026-10-11;
        cut, the next shot opened on whatever came before -- KEYS 80 off over
        all 81 frames of a production shot).
        """
        lo, hi, lo_open, _hi_closed = self._shot_envelope(shot_id)
        # The LAST shot owns its trailing content (fade tails past its end),
        # but the planner's sentinel itself must not reach a DCC's cut.
        if hi >= ShotPlanner.UNBOUNDED:
            hi = lo + _CONTENT_REACH
        return (lo + _KEY_TOL if lo_open else lo - _KEY_TOL, hi - _KEY_TOL)

    def _cut_shot_content(self, shot_id: int) -> int:
        """Delete every key inside *shot_id*'s owned window
        (:meth:`_owned_window`).  Audio is out of scope: it is a separate
        store with no per-event delete, and silently clearing whole tracks
        would take more than the shot.

        Returns the number of curves keys were cut from.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None or not self._scene_available():
            return 0
        return self._cut_content_keys(
            self._shot_nodes(shot), self._owned_window(shot_id)
        )

    def _hand_on_end_keys(self, shot, objects) -> None:
        """Before *shot*'s keys of *objects* are cut: the copy of one of the
        animator's on its end that a parted seam made the next shot's opening
        pose is theirs from here on, the one that is left."""
        led, starts = self.ledger, [s.start for s in self.shots if s.start > shot.end]
        for key, curve in self._keyed_curves(objects) if starts else ():
            if (
                led.owns_key(key, min(starts))
                and self._animator_key_times(key, curve, (shot.end - _KEY_TOL, shot.end + _KEY_TOL))
                and self._same_value(curve, shot.end, min(starts))
            ):
                led.release_key(key, min(starts))

    def _cut_content_keys(
        self, objects: Iterable[str], window: Tuple[float, float]
    ) -> int:
        """Delete *objects*' keys inside *window* and the ledger's claims on
        them: a deleted shot's (:meth:`_cut_shot_content`), and the room a
        negative pad takes off a head (:meth:`_remove_head_room`).  A curve
        the DCC refuses to cut keeps its keys and its claims.  Returns the
        number of curves keys were cut from."""
        cut = 0
        if not self._scene_available():
            return cut
        for key, curve in self._keyed_curves(objects):
            if self._key_times(curve, window) and self._cut_keys(curve, *window):
                self.ledger.release(key, *window)
                cut += 1
        return cut

    # ---- what gives way where moved keys land ------------------------------

    #: Frames a displaced key is pushed clear of the arriving keys.  One frame
    #: is the quantum of an animation timeline: less would let the two read as
    #: a single beat, more would invent timing nobody asked for.
    _PUSH_CLEARANCE = 1.0

    @staticmethod
    def _nearest_index(
        sorted_times: List[float], t: float, eps: float = _KEY_TOL
    ) -> Optional[int]:
        """Index into *sorted_times* of the entry within *eps* of *t*, else
        ``None``.

        Times reach a move from two places -- a curve query and a widget's
        drag record -- so they agree only to within rounding: every match is a
        tolerance match, never ``==``.
        """
        i = bisect.bisect_left(sorted_times, t - eps)
        if i < len(sorted_times) and abs(sorted_times[i] - t) <= eps:
            return i
        return None

    @classmethod
    def _keys_besides(
        cls, keys: List[float], times: List[float], eps: float = _KEY_TOL
    ) -> List[float]:
        """Those of *keys*, a curve's key times, that are none of *times*."""
        named, ordered = set(times), sorted(times)
        return [
            t
            for t in keys
            if t not in named and cls._nearest_index(ordered, t, eps) is None
        ]

    @classmethod
    def _is_contiguous_run(
        cls, curve, times: List[float], eps: float = _KEY_TOL
    ) -> bool:
        """Whether *times* is EVERY key of *curve* between its first and last.

        A contiguous run is a clip: it occupies a continuous region of the
        timeline, so anything inside that region is in its way, and a single
        shift can express it.  A sparse set is a hand-picked group of keys
        with others deliberately left behind between them -- it occupies
        discrete frames, nothing more.
        """
        if not times:
            return False
        keys = cls._key_times(curve, (min(times) - eps, max(times) + eps))
        return bool(keys) and not cls._keys_besides(keys, times, eps)

    @classmethod
    def _absorb_holds(
        cls,
        curve,
        times: List[float],
        eps: float = _KEY_TOL,
        ledger=None,
        ledger_key: Optional[str] = None,
    ) -> List[float]:
        """Cut every flat HOLD at *times*; return the times that stayed.

        A hold carries no pose -- both neighbors already sit at its value, so
        the curve plays the same constant with or without it
        (:meth:`_sample_is_redundant`).  Cutting one is therefore free, and it
        is the common case: the frames between two clips are exactly where
        hold samples pile up.
        """
        kept = []
        for t in sorted(times):
            if cls._key_time_at(curve, t, eps) is None:
                continue  # already gone; keeping it would be a phantom
            if not (
                cls._sample_is_redundant(curve, t)
                and cls._cut_sample(curve, t, ledger, ledger_key, eps)
            ):
                kept.append(t)
        return kept

    @classmethod
    def _pose_waits(
        cls, curve, displaced: List[float], push: float, others, eps: float = _KEY_TOL
    ) -> bool:
        """Whether *displaced* is a LONE key that *push* would lay exactly onto one
        of *others* of the SAME value: it merges into that key instead.  The
        pose already waits there, so nothing is lost, while pushing both shifts
        what follows.

        Measured 2026-09-23: a key dragged onto a contiguous seam pushed the
        old seam pose onto the neighbor's identical opening pose, and that
        pose a frame into the neighbor's motion.  Alone, because the rest of
        a block are still pushed by the same delta, PAST the key the merged
        one joined: 50 (5), 55 (8) ahead of 56 (5) came out 56 (5), 61 (8),
        the return to 5 after the 8 gone."""
        return (
            len(displaced) == 1
            and cls._nearest_index(others, displaced[0] + push, eps) is not None
            and cls._same_value(curve, displaced[0], displaced[0] + push, eps)
        )

    @classmethod
    def _clear_destination(
        cls,
        curve,
        times: List[float],
        delta: float,
        eps: float = _KEY_TOL,
        ledger=None,
        ledger_key: Optional[str] = None,
    ) -> None:
        """Make room on *curve* for ``times + delta``, without losing a pose.

        A cluster moved onto occupied frames used to land *interleaved* with
        whatever was already there -- the arriving keys threaded between the
        stationary ones, so the clip played as neither its own motion nor the
        old one.  On an exact frame collision it was worse: the arrival
        overwrites, so the stationary key was simply gone.

        Two rules, in order:

        1. Flat holds in the landing zone are absorbed (:meth:`_absorb_holds`).
        2. Whatever is left carries a pose, so it is PUSHED clear -- in the
           direction of travel, by ONE delta, as a single rigid block -- or,
           when it is one key whose pose already waits where the push would
           lay it, merged into that key.

        The block is grown to a fixpoint before anything moves: a key the
        block would land on joins the block rather than being displaced
        separately.  That is what keeps the displaced material's timing.
        Pushing only the keys that literally overlapped, and letting each
        collision compute its own smaller push, tore a cluster in half
        whenever it straddled the edge of the landing zone -- the earlier half
        stayed put while the later half moved, which is the same "malformed"
        result in miniature.

        CONTIGUOUS RUNS ONLY (:meth:`_is_contiguous_run`).  The landing zone
        is a continuous REGION, which is what a clip is; the span between the
        first and last arrival of a sparse selection is not "occupied" in any
        sense a stationary key can block.  Applying the span rule there
        displaced keys the arrival never touched, and dropping such a key onto
        an occupied frame stays what it has always been -- an overwrite, as in
        the DCCs' own graph editors.
        """
        if not cls._is_contiguous_run(curve, times, eps):
            return
        lo, hi = min(times) + delta, max(times) + delta
        # Ask about the landing window only.  This runs for every curve of
        # every ripple, where the window is almost always empty, and reading
        # the whole curve just to discover that is pure overhead.
        blocking = cls._keys_besides(
            cls._key_times(curve, (lo - eps, hi + eps)), times, eps
        )
        if not blocking:
            return
        claims = {"eps": eps, "ledger": ledger, "ledger_key": ledger_key}
        displaced = cls._absorb_holds(curve, blocking, **claims)
        if not displaced:
            return

        # One delta for the whole block, decided by the member that has to
        # travel furthest to clear the arrival.  Growing the block never
        # changes it: a leftward push only ever reaches EARLIER keys (and a
        # rightward one only later ones), so the deciding member is already in.
        if delta < 0:
            push = lo - cls._PUSH_CLEARANCE - max(displaced)
        else:
            push = hi + cls._PUSH_CLEARANCE - min(displaced)
        if abs(push) < eps:
            return
        # The fixpoint needs the keys OUTSIDE the window too.
        others = cls._keys_besides(cls._key_times(curve), times, eps)

        if cls._pose_waits(curve, displaced, push, others, eps) and cls._cut_sample(
            curve, displaced[0], **claims
        ):
            return

        # Grow to a fixpoint: anything the block would land on travels WITH it.
        # Every candidate is offered once: an absorbed key is still listed in
        # *others*, and offered again it would join the block as a phantom.
        taken = set(displaced)
        while True:
            first, last = min(displaced) + push - eps, max(displaced) + push + eps
            reached = [t for t in others if t not in taken and first <= t <= last]
            if not reached:
                break
            taken.update(reached)
            displaced.extend(cls._absorb_holds(curve, reached, **claims))
        # Nothing gives way twice: the block's own landing zone is clear now.
        cls.move_curve_keys(curve, sorted(displaced), push, **claims)

    @classmethod
    def move_curve_keys(
        cls,
        curve,
        times: List[float],
        delta: float,
        eps: float = _KEY_TOL,
        ledger=None,
        ledger_key: Optional[str] = None,
    ) -> None:
        """Shift *curve*'s keys at *times* by *delta*, whole key records.

        Every key move of the shot system ends here: a shot's content, one
        object's, a panel's key drag.  The landing zone is cleared first
        (:meth:`_clear_destination`): keys already sitting there are absorbed
        when they are flat holds and pushed aside when they carry a pose.
        What the run plays inside itself is read BEFORE that
        (:meth:`_hold_interior_tangents`): absorbing or pushing a key next to
        it reshapes the same halves, so a later read would faithfully preserve
        the damage.

        Parameters:
            curve: The curve, as the DCC's hooks take it.
            times: Times of the keys to move, matched within *eps*.
            delta: Frames to add to each of *times*.
            eps: Half-width of the per-key time window.
            ledger: The :class:`ShotEditLedger` to carry along, so a claim on
                one of *times* travels with its key instead of being stranded
                on the frame it used to sit on.  A key the DCC refuses to move
                keeps its claims.
            ledger_key: What *ledger* files the curve's claims under, for a
                DCC whose curves have no name (default: the curve itself).
        """
        if not times or abs(delta) < _EPS:
            return
        claims = {"eps": eps, "ledger": ledger, "ledger_key": ledger_key}
        put_back = cls._hold_interior_tangents(curve, times, delta, **claims)
        cls._clear_destination(curve, times, delta, **claims)
        if cls._commit_curve_move(curve, times, delta, **claims):
            put_back()

    def _shift_keys(self, key: str, curve, times: List[float], delta: float) -> None:
        """:meth:`move_curve_keys` for some keys of a shot, with
        :attr:`ledger`'s claims on *key*, none pushed out of it
        (:meth:`_squeeze_ahead`)."""
        self._squeeze_ahead(key, curve, times, delta)
        self.move_curve_keys(curve, times, delta, ledger=self.ledger, ledger_key=key)

    def _squeeze_ahead(self, key: str, curve, times: List[float], delta: float) -> None:
        """Retime *curve*'s keys that ``times + delta`` would push onto or past
        a shot's bound (:meth:`_bound_ahead`) into the room before it.

        A push (:meth:`_clear_destination`) carries along every key it reaches,
        so on a curve keyed all along it ran through every shot on that side
        (measured: a key every frame, a clip dragged 3 frames in its shot: the
        shot before played three frames early).  What fits before the bound is
        still pushed as it stands.  Shots that touch leave no room there: the
        keys share the one frame past the bound."""
        if not self._is_contiguous_run(curve, times):
            return
        ends = min(times) + delta, max(times) + delta
        window = (ends[0] - _KEY_TOL, ends[1] + _KEY_TOL)
        blocked = self._keys_besides(self._key_times(curve, window), times)
        way = -1.0 if delta < 0 else 1.0
        edge = ends[delta > 0]
        bound = self._bound_ahead(edge, way) if blocked else None
        if bound is None:
            return
        claims = {"ledger": self.ledger, "ledger_key": key}
        blocked = self._absorb_holds(curve, blocked, **claims)
        if not blocked:
            return
        # All in frames ahead of the arriving edge, which the blocked are not.
        besides = self._keys_besides(self._key_times(curve), times)
        others = sorted(way * (t - edge) for t in besides)
        near, *_, reach = sorted(way * (t - edge) for t in blocked * 2)
        push = self._PUSH_CLEARANCE - near
        if self._pose_waits(curve, blocked, way * push, besides):
            return
        for t in others:
            if reach < t <= reach + push + _KEY_TOL:
                reach = t
        frame, shot_id, name = bound
        room = way * (frame - edge)
        touching = room <= _KEY_TOL
        if touching:
            room += self._PUSH_CLEARANCE
        if reach + push < room + (_KEY_TOL if touching else -_KEY_TOL):
            return
        if touching:  # up to the first key of the shot there
            room = min([room, *(t for t in others if t > _KEY_TOL)])
        else:
            for pin, t in self._insert_pins([(key, curve, [frame])])[0]:
                self.ledger.record_key(pin, t, shot_id, name, stays=True)
        scale = room / (room + push)
        pairs = [
            (edge + way * t, edge + way * (room - (room - t) * scale))
            for t in others
            if near - _KEY_TOL <= t < room - _KEY_TOL
        ]
        self.recreate_curve_keys(curve, pairs, **claims)

    def _move_content_keys(
        self,
        objects: Iterable[str],
        env_lo: float,
        env_hi: float,
        delta: float,
        lo_open: bool = False,
        hi_closed: bool = False,
    ) -> None:
        """Move every key of *objects* inside the envelope by *delta*.

        The window is the plan writer's (bounds plus fencepost flags), so the
        two movers cannot disagree about which shot owns a shared sample.
        Each curve goes through :meth:`move_curve_keys`: a raw window shift
        interleaved a moved shot's keys with a shared curve's gap keys already
        sitting where it landed.
        """
        if abs(delta) < _EPS:
            return
        window = (
            env_lo + _KEY_TOL if lo_open else env_lo - _KEY_TOL,
            env_hi + _KEY_TOL if hi_closed else env_hi - _KEY_TOL,
        )
        for key, curve in self._keyed_curves(objects):
            times = self._key_times(curve, window)
            if times:  # a gap it lands on made room first (_retime_closing_gap)
                self.move_curve_keys(
                    curve, times, delta, ledger=self.ledger, ledger_key=key
                )

    # ---- one object's keys -------------------------------------------------

    @classmethod
    def _commit_key_pairs(
        cls, curve, pairs: Iterable[Tuple[float, float, Any]], sequencer=None, **how
    ) -> None:
        """Land a gesture's moves of *curve*'s keys, ``[(old, new, shot_id),
        ...]``, in one call: two of its keys may cross.  One delta they all
        share travels as a real move, which keeps every tangent, and with
        *sequencer* pushes no key out of its shot (:meth:`_squeeze_ahead`);
        mixed ones go through :meth:`recreate_curve_keys`.  *how*: either's
        tolerance, ledger (*sequencer*'s, where none is given) and ledger key."""
        if sequencer is not None and how.get("ledger") is None:
            how["ledger"] = sequencer.ledger
        pairs = [(old, new) for old, new, _shot_id in pairs]
        deltas = {round(new - old, 6) for old, new in pairs}
        if len(deltas) == 1:
            times, delta = [old for old, _new in pairs], deltas.pop()
            if sequencer is not None:
                key = how.get("ledger_key") or curve
                sequencer._squeeze_ahead(key, curve, times, delta)
            cls.move_curve_keys(curve, times, delta, **how)
        else:
            cls.recreate_curve_keys(curve, pairs, **how)

    @_edits(_named_reach)
    def move_attribute_keys(
        self,
        obj: str,
        attr: Optional[str],
        delta: float,
        times: Optional[List[float]] = None,
        window: Optional[tuple] = None,
    ) -> int:
        """Shift keys of *obj* by *delta* frames -- one attribute's, or all.

        The key-level primitive under :meth:`move_object_keys` (which
        delegates here with ``attr=None``), and what a key selection's Move
        to Shot sends.  A key a behavior wrote is none of them, named or not:
        its build places it (:meth:`looks_on`).  Every curve goes through the
        DCC's one mover (:meth:`_shift_keys`), so the whole key record
        travels, the landing zone is cleared first, and the edit ledger's
        claims ride along.

        Parameters:
            obj: Object name (a name several objects share is resolved toward
                the one that carries anim curves).
            attr: Attribute name, or ``None`` for every animated attribute.
            delta: Frames to add to each key's time.
            times: Key times to move, matched on each curve within a frame
                tolerance.  Takes precedence over *window*.
            window: ``(start, end)`` -- move every key inside it (inclusive).

        Returns:
            The number of keys moved.
        """
        moved = 0
        for key, curve, named, shift in self._named_keys(
            obj, attr, delta, times, window
        ):
            named = [t for t in named if not self.ledger.owns_authored(key, t)]
            if named:
                self._shift_keys(key, curve, named, shift)
                moved += len(named)
        return moved

    @_edits(_named_reach)
    def copy_attribute_keys(
        self,
        obj: str,
        attr: Optional[str],
        delta: float,
        times: Optional[List[float]] = None,
        window: Optional[tuple] = None,
        sent: Optional[Dict[str, set]] = None,
    ) -> int:
        """Copy keys of *obj* *delta* frames on -- one attribute's, or all --
        the originals left where they are.

        :meth:`move_attribute_keys`' twin, naming its keys the same way, and
        what Copy to Shot sends.  Each copy is the whole key record and it is
        the animator's key: a claim the shot system holds on a source key
        stays on that key (:meth:`_copy_keys`).

        *sent*, one dict for a copy of several objects, keeps ``(time, landing)``
        of the keys sent by ledger key: a curve two of them play is copied once.
        Sent there again, it pushed its own first copy out of the way.  One with
        no landing (``None``) is not sent.

        Returns:
            The number of keys copied.
        """
        copied = 0
        for key, curve, named, shift in self._named_keys(
            obj, attr, delta, times, window
        ):
            if sent is not None:
                done = sent.setdefault(key, set())
                to = {t: (t, round(t + shift, 3)) for t in named}
                named = [t for t in named if not done & {to[t], (t, None)}]
                done.update(to[t] for t in named)
            if named:
                held = [(t, self.ledger.claimed_step(key, t)) for t in named]
                self._squeeze_ahead(key, curve, named, shift)
                put_back = self._hold_interior_tangents(
                    curve, named, shift, ledger=self.ledger, ledger_key=key
                )
                copied += self._copy_keys(key, curve, named, shift)
                for t, step in held:
                    # Its in side stays as it plays here.  One a copied key
                    # follows keeps its step for good: no gap is after it.
                    if step is not None and t == max(named):
                        self.ledger.record_step(
                            key, t + shift, *step, out_half=step.out_half
                        )
                put_back()  # beside other keys now, it plays on as the original
                # A bound's sample is content here, or it holds nothing.
                at = [t + shift for t in named if self.ledger.owns_key(key, t)]
                self._absorb_holds(curve, at, ledger=self.ledger, ledger_key=key)
        return copied

    @contextlib.contextmanager
    def _lent_end_keys(self, objects, shot, dest):
        """Inside the block each curve of *objects* is keyed at what it plays on
        *shot*'s ends from a key outside it, for a copy to *dest* to take along;
        after it those keys are out again and their copies *dest*'s claims."""
        ends = {float(shot.end): "end", float(shot.start): "start"}
        lent = []
        try:
            for key, curve in self._keyed_curves(objects):
                times = self._key_times(curve)
                bare = self._keys_besides(sorted(ends), times) if times else ()
                if not bare or self._keeps_keys(curve) or self._plays_one_pose(curve, times):
                    continue
                put: List[float] = []
                lent.append((key, curve, put, self._remember_keys(curve, bare)))
                put += [t for _key, t in self._insert_pins([(key, curve, bare)])[0]]
                for t in self._keys_besides(bare, put):
                    if self._key_held_pose(curve, t, None, self._key_times(curve)):
                        put.append(t)
            yield
        finally:
            for key, curve, put, as_it_was in lent:
                for t in put:
                    self._cut_keys(curve, t - _KEY_TOL, t + _KEY_TOL)
                    at = t - shot.start + dest.start
                    if self._key_time_at(curve, at) is not None:
                        self.ledger.record_key(key, at, dest.shot_id, ends[t], stays=True)
                as_it_was()

    def _named_keys(
        self,
        obj: str,
        attr: Optional[str],
        delta: float,
        times: Optional[List[float]],
        window: Optional[tuple],
    ) -> Iterator[Tuple[str, Any, List[float], float]]:
        """``(ledger key, curve, key times, delta)`` for each curve of *obj*
        (*attr*'s) a move or a copy names a key on -- *times* matched within a
        frame tolerance, since a widget's drag record and a curve query agree
        only to rounding, else every key inside *window*, else all of them --
        with the delta that puts the first named one exactly where the caller
        placed it.

        The curve can answer with a key a fraction of a frame from the time
        the caller named -- a near-duplicate left by an earlier move (measured
        on a production assembly: keys at 2278.0 AND 2278.000000212585 on the
        same channel).  Sending THAT key by the caller's delta lands it the
        same fraction off its target, and for a Move to Shot the target IS the
        destination's first frame: the key ends up a hair before it, in the
        gap, where the shot neither owns nor draws it.  Correcting by the
        earliest matched pair puts the named key exactly where it belongs.
        """
        if abs(delta) < _EPS:
            return
        if window is not None:
            window = (window[0] - _KEY_TOL, window[1] + _KEY_TOL)
        for key, curve in self._object_curves(obj, attr):
            if times is None:
                named, correction = self._key_times(curve, window), 0.0
            else:
                pairs = [
                    (found, t)
                    for t in times
                    if (found := self._key_time_at(curve, t)) is not None
                ]
                named = [found for found, _t in pairs]
                first = min(pairs, key=lambda p: p[0], default=(0.0, 0.0))
                correction = first[1] - first[0]
            if named:
                yield key, curve, named, delta + correction

    # ---- the system's samples on the bounds --------------------------------

    def _pin_bound_keys(self, pins: Dict[str, List[Tuple[float, int, str]]]) -> int:
        """Key each curve at the bound frames *pins* names, changing nothing
        it plays: ``{ledger key: [(frame, shot_id, edge), ...]}``.

        What stops a gap hold where it has to (:meth:`_enforce_gap_holds`).  A
        key goes in only where the curve has shape to keep
        (:meth:`_insert_pins`), and every key inserted is claimed in
        :attr:`ledger` for its ``(shot_id, edge)`` bound -- a pin is the
        system's sample, never content.  Returns the number of keys inserted
        (or otherwise moved onto a bound, which moves a seam too).
        """
        if not self._scene_available():
            return 0
        owners = {
            (key, float(frame)): (shot_id, edge)
            for key, bounds in pins.items()
            for frame, shot_id, edge in reversed(bounds)  # the first one named wins
        }
        inserted, moved = self._insert_pins(
            [
                (key, curve, sorted({float(b[0]) for b in bounds}))
                for key, bounds in pins.items()
                if (curve := self._curve_for_key(key)) is not None
            ]
        )
        for key, t in inserted:
            self.ledger.record_key(key, t, *owners[(key, float(t))])
        return len(inserted) + moved

    def _pin_keyless_seams(self, opened) -> List[Tuple[str, Any, float]]:
        """Key the preceding shot's own pose on every KEYLESS seam *opened*
        pulls apart (``[(prev_id, shot_id, boundary, new_start), ...]``,
        :meth:`_opened_seams`), shape-preservingly, and claim each pin as that
        shot's end.

        The one rule (maintainer 2026-10-10): an op on one shot never changes
        what another shot plays inside its own span.  With no key on the
        seam, the segment crossing it belongs to both shots, so the following
        shot's move re-timed it -- the preceding shot's last key gained a
        moved neighbor and its derived slope was computed again from its first
        frame on, the gap hold then stepped its tail, and the following shot
        opened at a different value (measured 2026-10-07: keys 0/40/100 under
        A [0,50] and B [50,100], B moved 10: A 1.21 off, B 1.10; on a
        production assembly 1 of 16 curves over 4096 samples).  The pin
        (:meth:`_insert_pins`) keys the seam before anything moves, so the
        split copies it onto the following shot's new start like any shared
        sample, and it is A's last key, so the gap hold carries its pose
        across the new gap.

        Pinned HERE, at the chokepoint every whole-shot move passes, and not
        where the seam was made: flush keyless seams come from an open set of
        ops (a Split, ``define_shot``, Build over motion, an animator's keys,
        a deleted seam key, scenes saved before any of this), the seam only
        matters once something pulls it apart, and that is always a plan.

        Claimed ``stays`` (``ShotEditLedger.key_stays``): the pin is a pose of
        A's motion, so when A's end later moves it is disowned where it is
        (cut only where provably redundant), as a Ctrl edge drag leaves every
        sample -- followed, it would re-time the ramp it pins.

        Every content curve is offered (:meth:`_content_objects`, what the
        movers carry), not the two shots' members: a segment can cross the
        seam from a key shots away, through shots that list neither its
        object nor any key of it (2026-10-11, a production door ramp across
        30 shots; :meth:`ShotPlanner.keyless_seam`).

        Returns the pins, ``[(ledger key, curve, frame), ...]``.
        """
        pinned: list = []
        keyed = None
        for prev_id, shot_id, boundary, _new_start in opened:
            if self.shot_by_id(prev_id) is None or self.shot_by_id(shot_id) is None:
                continue
            if keyed is None:  # read once, only when a seam opens
                keyed = [
                    (key, curve, self._key_times(curve))
                    for key, curve in self._keyed_curves(self._content_objects())
                ]
            inserted, _moved = self._insert_pins(
                [
                    (key, curve, [float(boundary)])
                    for key, curve, times in keyed
                    if ShotPlanner.keyless_seam(times, boundary, _KEY_TOL)
                ]
            )
            for key, curve, times in keyed:  # the line past an end is played too
                if not times or times[0] - _KEY_TOL <= boundary <= times[-1] + _KEY_TOL:
                    continue
                if (
                    self._runs_past(curve, boundary > times[-1])
                    and not self._keeps_keys(curve)
                    and self._key_held_pose(curve, float(boundary), None, times)
                ):
                    inserted.append((key, float(boundary)))
            curves = {key: curve for key, curve, _times in keyed}
            for key, t in inserted:
                self.ledger.record_key(key, t, prev_id, "end", stays=True)
                pinned.append((key, curves[key], t))
        return pinned

    def _pins_landed_on(self, plan, pins) -> List[Tuple[str, Any, float]]:
        """The *pins* of :meth:`_pin_keyless_seams` whose frame another key takes
        in *plan* (a shot laid against the one before the seam): that frame shows
        one pose, so once the pin is copied to the following shot it is cut."""
        windows, landed = ShotPlanner.move_windows(plan), {}
        for key, curve, _t in pins:
            if key not in landed:
                found = ShotPlanner.key_collisions(windows, self._key_times(curve))
                landed[key] = sorted(t for _to, *keys in found for t in sum(keys, []))
        return [pin for pin in pins if self._nearest_index(landed[pin[0]], pin[2]) is not None]

    def _merge_losers(self, merges) -> List[Tuple[str, Any, float]]:
        """``[(ledger key, curve, time), ...]``: the keys a lossless merge
        (:meth:`_pose_collisions`) cuts.  The one it keeps is the animator's
        where any of them is: a seam parted and closed again had a copy of their
        key in its place, the system's, which the next bound edit took along
        or cut."""
        losers = []
        for key, curve, _frame, movers, still in merges:
            kept, *cut = movers + still
            if any(not self.ledger.owns_key(key, t) for t in cut):
                self.ledger.release_key(key, kept)
            losers += [(key, curve, t) for t in cut]
        return losers

    def _reconcile_boundary_keys(
        self, bounds: Optional[Dict[int, tuple]] = None, follow: bool = True
    ) -> Tuple[int, int]:
        """Make every claimed boundary sample follow -- or leave -- its bound.

        *bounds* (``{shot_id: (start, end)}``) narrows the pass to those
        shots and resolves their claims against the bounds given instead of
        the ones the store holds -- the PENDING form
        (:meth:`_reconcile_pending_bounds`), for an edit that has not written
        its new bounds yet.

        *follow* ``False`` never MOVES a sample: one whose bound moved is cut
        when provably redundant and disowned in place otherwise.  The Ctrl
        edge drag's rule -- the bound moves and nothing else does -- where
        following re-timed a pin's ramp (measured: 27 frames of changed
        playback for a 3-frame grow) and, dragged past a gap key, slid the
        pin over it.  Nothing moves in that gesture, so nothing can be in a
        sample's way.  A claim made ``stays`` (a split's seam pin,
        :meth:`_pin_keyless_seams`) takes that rule under every gesture.

        A sample the system created exists for ONE shot bound.  Once that
        bound has moved out from under it, it is neither the animator's pose
        nor a fencepost; leaving it is the clutter that builds up on every
        adjust.  Each claim resolves one of four ways:

        * the key is gone (cut, or moved by an edit that carried the claim
          with it) -- drop the claim, on its bound or not;
        * the bound is still under it -- nothing to do;
        * the bound moved and its new frame is free -- MOVE the sample there,
          full key record intact, carrying the claim with it -- unless it
          holds nothing (a flat plateau, provably), in which case it is CUT:
          carried, it would hold nothing at the new bound either, and the
          system plants no such sample any more (:meth:`_insert_pins` declines
          a hold), so this is how the ones already planted drain away;
        * the bound moved onto an occupied frame, or the owning shot is gone
          -- cut the sample if it is provably redundant
          (:meth:`_sample_is_redundant`), otherwise disown it and leave it
          where it is.

        This pass forgets a claim it cannot resolve, so a renamed owner's are
        re-keyed first (:meth:`_follow_unresolved_claims`).

        Returns:
            ``(moved, removed)`` -- samples relocated, and samples cut.
        """
        moved = removed = 0
        if not self._scene_available():
            return moved, removed
        led = self.ledger
        if bounds is None:
            self._follow_unresolved_claims(led.keyed_curves())
        for key in led.keyed_curves():
            records = [
                rec
                for rec in led.key_records(key)
                if bounds is None or rec[1] in bounds
            ]
            if not records:
                continue  # nothing here belongs to the shots named in *bounds*
            curve = self._curve_for_key(key)
            if curve is None:
                if bounds is None:
                    led.forget_curve(key)
                continue
            for t, owner, edge in records:
                shot = self.shot_by_id(owner) if owner >= 0 else None
                bound = None
                if edge in ("start", "end"):
                    if bounds is not None:
                        bound = bounds[owner][0 if edge == "start" else 1]
                    elif shot is not None:
                        bound = shot.start if edge == "start" else shot.end
                # Gone first: a sample deleted ON its bound -- where the system
                # makes them -- would otherwise keep its claim for the next key
                # to land there.
                key_t = self._key_time_at(curve, t)
                if key_t is None:
                    led.release(key, t)  # the key is gone, and every claim with it
                    continue
                if bound is not None and abs(bound - t) <= _KEY_TOL:
                    continue  # still on its bound
                occupied = (
                    bound is not None and self._key_time_at(curve, bound) is not None
                )
                given_up = bound is not None and (
                    (edge == "end" and key_t > bound + _KEY_TOL)
                    or (edge == "start" and key_t < bound - _KEY_TOL)
                )
                # Superseded: the bound already has its own sample claimed for
                # this very edge -- the pose the shot plays there, pinned
                # before the bound moved (:meth:`_hold_edge_neighbours`) -- so
                # this one is a duplicate fencepost (a ``stays`` one too, once
                # it sits on frames the shot gave up).  Disowned in place it
                # was the gap's last key, the gap hold moved onto it, and the
                # shot before played its held tail 1.18 off (SOL "A01_1", a
                # head shrink of "A01_2" at gap 10); or the neighbor rippled
                # onto it.  Pending, frames about to be given up keep none
                # whoever keyed the bound: riding along, it met the animator's
                # key there on one frame, and the edit was refused.
                superseded = (
                    occupied
                    and (given_up or not led.key_stays(key, t))
                    and (
                        (given_up and bounds is not None)
                        or any(
                            abs(rt - bound) <= _KEY_TOL and (ro, re) == (owner, edge)
                            for rt, ro, re in led.key_records(key)
                        )
                    )
                )
                if superseded and self._cut_sample(curve, key_t, led, key):
                    removed += 1
                    continue
                redundant = self._sample_is_redundant(curve, key_t)
                if (
                    follow
                    and bound is not None
                    and not occupied
                    # A seam pin is the shot's own pose: disowned in place,
                    # as follow=False leaves every sample.
                    and not led.key_stays(key, t)
                    and not redundant
                ):
                    self._shift_keys(key, curve, [key_t], bound - key_t)
                    moved += 1
                elif redundant and self._cut_sample(curve, key_t, led, key):
                    removed += 1
                else:
                    led.release_key(key, t)  # kept: disowned; a hold on it stays
        return moved, removed

    # ---- the gaps ----------------------------------------------------------

    def _gap_hold_seams(self) -> Dict[str, list]:
        """``{ledger key: [seam_time, ...]}`` -- where gap holds belong now.

        The seam is the last key before the NEXT shot's start (the envelope
        rule), not the pre-gap shot's end: a bounds-only shrink strands keys
        in the gap, and stepping the last key INSIDE the bounds while stranded
        keys interpolate beyond it puts a permanent step on a mid-content key.
        (Motion BETWEEN stranded keys is the shot's own content under the
        bounds-only contract and is left alone.)

        A LIST per curve, not one time: shot objects are routinely shared, so
        one curve is commonly the seam of several gaps and every one of them
        has to hold.  Collapsing to a single entry left all but one gap
        interpolating across the cut.

        Read over the scene's CONTENT, not each shot's member list: a gap
        must hold on every curve that crosses it, and membership is a motion
        label -- an object posed once in a shot is not listed there, while its
        curve still interpolates across the gap toward its next key.

        A curve with NO key inside the pre-gap shot is skipped entirely.
        Content is per OBJECT, so every curve on a keyed object comes back
        here -- including ones whose first key lands in the gap and whose motion
        runs on into the NEXT shot.  There is nothing for such a curve to hold
        across the gap (it has no pre-gap value), and its first key is the
        next shot's lead-in, not this shot's overhang.  Measured on the
        production assembly: ``PART_LOC`` is a member of "Step 2.1"
        (33-65) through its opacity fade, while its translate/rotate curves
        start in the gap and run on into it -- the seam rule picked that
        first key on each of them and stepped its out-tangent, freezing
        "Step 3.1"'s own animation.  All six carried a system-claimed
        ``step`` there in the saved scene; a synthetic replay of the same
        shape read -16.8 at frame 83 where the curve plays -11.5.
        """
        seams: Dict[str, list] = {}
        ordered = self.sorted_shots()
        gaps = [
            (pre.start - _KEY_TOL, pre.end + _KEY_TOL, nxt.start - _KEY_TOL)
            for pre, nxt in zip(ordered, ordered[1:])
            if nxt.start - pre.end >= _EPS  # else contiguous or overlapping
        ]
        if not gaps or not self._scene_available():
            return seams
        curves = dict(self._keyed_curves(self._content_objects()))
        for key in set(self.ledger.stepped_curves()) - set(curves):
            # Held already, though no shot lists its object any more.
            if (curve := self._curve_for_key(key)) is not None:
                curves[key] = curve
        for key, curve in curves.items():
            times = self._key_times(curve)
            for lo, shot_end, hi in gaps:
                i0, i1 = bisect.bisect_left(times, lo), bisect.bisect_right(times, hi)
                if i1 <= i0 or times[i0] > shot_end:
                    continue  # nothing, or a start inside the gap: lead-in
                seam = float(times[i1 - 1])
                got = seams.setdefault(key, [])
                # Two shots can share a seam (one ends where the probe of the
                # next begins); record it once so the claim count matches the
                # number of held keys.
                if not any(abs(seam - t) <= _KEY_TOL for t in got):
                    got.append(seam)
        return seams

    def _release_gap_holds(self, seams: Dict[str, list]) -> int:
        """Undo every claimed hold that *seams* no longer asks for.

        The CLAIM is dropped whatever the scene says, so a curve that has
        since been deleted, re-tangented by hand, or moved out from under its
        claim cannot leave a permanent entry behind -- once a rename is ruled
        out (:meth:`_follow_unresolved_claims`).  The WRITE is only taken
        back when the key is still the one the system stepped
        (:meth:`_is_gap_hold`): an animator who re-tangented it since owns it
        now, and so does one who pasted a key over it -- releasing onto that
        key un-stepped the animator's own stepped key (2026-10-10, a Graph
        Editor paste).

        Returns:
            The number of keys given back what they had.
        """
        led = self.ledger
        self._follow_unresolved_claims(led.stepped_curves())
        restored = 0
        for key in led.stepped_curves():
            want = seams.get(key, ())
            stale = [
                t
                for t in led.step_times(key)
                if not any(abs(t - w) <= _KEY_TOL for w in want)
            ]
            if want and not stale:
                continue  # a curve the seam scan just read is live, and all hold
            curve = self._curve_for_key(key)
            if curve is None:
                led.forget_curve(key)
                continue
            if stale and self._keeps_keys(curve):
                continue  # it takes no edit now: the claim waits for it
            for t in stale:
                claim = led.claimed_step(key, t)
                if led.release_step(key, t) is None:
                    continue
                key_t = self._key_time_at(curve, t)
                if key_t is None or not self._is_gap_hold(curve, key_t, claim):
                    continue  # gone, or the animator's now; the claim went
                later = [k for k in self._key_times(curve) if k > key_t + _KEY_TOL]
                if self._hold_runs_through_shots(key_t, later[0] if later else None):
                    continue  # other shots play this hold: it stays, unclaimed
                self._take_back_hold(curve, key_t, claim)
                restored += 1
        return restored

    def _gaps_keyed(self, windows: List[Tuple[float, float]]) -> List[bool]:
        """Per ``(start, end)`` window -- a gap's interior -- whether the
        animator keyed anything inside it now (the system's bound samples
        are its bookkeeping, not content), on the curves a respace retimes.
        What :meth:`respace`'s closing rule asks before it closes a gap flush
        (:meth:`_seams_hold_keys`)."""
        out = [False] * len(windows)
        if not windows or not self._scene_available():
            return out
        led = self.ledger
        for key, curve in self._keyed_curves(self._content_objects()):
            times = self._key_times(curve)
            for i, (lo, hi) in enumerate(windows):
                if not out[i] and hi > lo:
                    inside = times[
                        bisect.bisect_left(times, lo) : bisect.bisect_right(times, hi)
                    ]
                    out[i] = any(not led.owns_key(key, t) for t in inside)
        return out

    # ---- two poses on one frame --------------------------------------------

    def _poses_differ(
        self,
        pairs: List[Tuple[float, float]],
        objects: Optional[List[Tuple[str, Optional[str]]]] = None,
    ) -> List[bool]:
        """Per ``(frame_a, frame_b)`` of *pairs*: whether any content curve --
        or any of *objects*' (``[(obj, attr or None), ...]``) -- plays a
        different value at the two frames, keyed or not (:meth:`_plays`); not
        one that keeps its keys, which no edit brings together.  The pose test
        behind the gap-0 closing rule (:meth:`ShotSequencer._close_flush_seams`),
        by the tolerance :meth:`_pose_collisions` refuses by."""
        differ = [False] * len(pairs)
        if objects is None:
            curves = self._keyed_curves(self._content_objects())
        else:
            curves = [c for obj, attr in objects for c in self._object_curves(obj, attr)]
        frames = [frame for pair in pairs for frame in pair]
        for _key, curve in curves if frames else ():
            values = self._plays(curve, frames)
            apart = [
                i
                for i, (a, b) in enumerate(zip(values[::2], values[1::2]))
                if not differ[i] and abs(a - b) > _POSE_TOL
            ]
            if apart and not self._keeps_keys(curve):
                for i in apart:
                    differ[i] = True
        return differ

    def _keys_once_deleted(
        self, shot, opens: float, lands: float, window: Optional[Tuple[float, float]]
    ) -> Callable[[str, Any, List[float]], Tuple[List[float], List[float]]]:
        """The *once* of :meth:`_pose_collisions` for a delete of *shot* that
        has not cut a key yet (:meth:`ShotSequencer.delete_shot`).

        Its members' keys inside *window* (``None``: they are kept) will be
        gone, and its own bound samples that hold nothing.  With its content
        cut, the pose the next shot opens on is keyed first
        (:meth:`_pin_bound_poses`): at *opens*, about to land on *lands*.  A
        curve whose keys the DCC keeps loses none and takes none.
        """
        nodes = self._shot_nodes(shot) if window else ()
        members = {key for key, _curve in self._keyed_curves(nodes)}

        def once(key, curve, times):
            gone = {t for t in times if key in members and window[0] <= t <= window[1]}
            for t, owner, _edge in self.ledger.key_records(key):
                at = self._key_time_at(curve, t) if owner == shot.shot_id else None
                if at is not None and self._sample_is_redundant(curve, at):
                    gone.add(at)
            left = [t for t in times if t not in gone]
            held = []
            if (
                window
                and self._nearest_index(left, lands) is not None
                and self._nearest_index(times, opens) is None
                and (opens < times[-1] or self._holds_at(curve, times[-1], opens))
            ):
                held = [opens]
            if (gone or held) and self._keeps_keys(curve):
                return times, []
            return sorted(left + held), held

        return once

    def _holds_at(self, curve, last: float, t: float) -> bool:
        """Whether *curve* still holds the value of its *last* key at *t*,
        past it: the pose a bound out there is keyed with."""
        value, played = self._plays(curve, [last, t])
        return self._holds_past(curve, True) and abs(played - value) <= _POSE_TOL

    def _refuse_half_moves(self, lo, hi, obj=None, attr=None) -> None:
        """Refuse (:class:`ShotBoundaryConflict`) an edit that would leave some
        of a channel's keys behind (:meth:`_half_held`).  Every edit asks it
        first (:func:`_edits`)."""
        said = self._half_held(lo, hi, obj, attr) if lo <= hi else ""
        if said:
            raise ShotBoundaryConflict(said=said)

    def _refuse_collisions(self, plan, retimes=(), once=None) -> None:
        """Refuse (:class:`ShotBoundaryConflict`) *plan* where it lands two poses
        on one frame: asked by an edit that writes before it applies the plan
        (*retimes*, *once*: :meth:`_pose_collisions`)."""
        conflicts, _merges = self._pose_collisions(plan, retimes, once)
        if conflicts:
            raise ShotBoundaryConflict(conflicts)

    def _pose_collisions(self, plan, retimes=(), once=None) -> Tuple[list, list]:
        """``(conflicts, merges)`` of the keys *plan* lands on one frame:
        ``conflicts`` ``[(label, frame, values), ...]`` where two different
        poses meet, ``merges`` ``[(ledger key, curve, frame, movers, still),
        ...]`` where they agree -- the first mover survives, the rest are cut
        (:meth:`ShotPlanner.key_collisions`) -- the analysis behind every
        refusal (:meth:`_reconcile_boundaries`).

        Asked of every curve the writer moves (:meth:`_content_objects`: every
        envelope moves the whole keyed content), not the moving shots'
        members: a curve a moving shot does not list still has its keys in
        that shot's window moved, and a collision there went unseen --
        measured 2026-10-11 on a production assembly, a slide landed its
        shot's closing sample on the copy the ripple before it had made, and
        pushed the copy a frame into the next shot ("C04_1" SCREW_UPPER 0.375
        off over 59 frames).

        *retimes* names the gaps a later stage RESCALES into their new width:
        a key strictly inside one lands strictly inside the new gap, disjoint
        from every shot, so it cannot collide with a shot's sample (analyzed
        with the rest, a shrinking gap's key read as landing on the next shot
        and refused the respace).  Open intervals: a shot's own bookend ON a
        bound is still analyzed.

        *once* is for an edit that asks before it cuts and pins: ``(ledger key,
        curve, times) -> (times, held)``, the key times a curve will have by
        then, *held* those it has no key on yet and will be keyed on with what
        it plays there.
        """
        conflicts: list = []
        merges: list = []
        windows = ShotPlanner.move_windows(plan)
        if not windows or not self._scene_available():
            return conflicts, merges
        gaps = [(g.lo, g.hi) for g in retimes]
        for key, curve in self._keyed_curves(self._content_objects()):
            times, held = self._key_times(curve), ()
            if once is not None and times:
                times, held = once(key, curve, times)
            times = [t for t in times if not any(lo < t < hi for lo, hi in gaps)]
            for dest, movers, still in ShotPlanner.key_collisions(windows, times):
                values = sorted(
                    float(v)
                    for t in movers + still
                    for v in (
                        self._plays(curve, [t])
                        if t in held
                        else self._key_values(curve, t, t)[:1]
                    )
                )
                if not values:
                    continue
                if values[-1] - values[0] > _POSE_TOL:
                    if once is None and self._keeps_keys(curve):
                        continue  # none of its keys move, so none land
                    label = self._curve_label(key, curve)
                    conflicts.append((label, float(dest), values))
                else:  # lossless: keep one mover, clear what it lands on
                    merges.append((key, curve, float(dest), list(movers), list(still)))
        return conflicts, merges

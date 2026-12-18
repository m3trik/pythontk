# coding=utf-8
"""DCC-agnostic shot data model and persistent store.

Provides :class:`ShotBlock` (the fundamental shot data structure) and
:class:`ShotStore` (CRUD + observer + pluggable persistence).  This is the
shared foundation both mayatk and blendertk consume, and it is ONE store on
every host: the model is engine-free, and every place that would otherwise
reach into a DCC scene is a call on the store's injected **host adapter**, a
:class:`ShotsHost` (mayatk's ``MayaShotsHost``, blendertk's
``BlenderShotsHost``; :class:`PureShotsHost` holds the pure defaults).  What
the hosts do alike -- the hand-off transfer, detection dispatch, the export
publish, persistence install -- is written once here; only the calls that
differ go through the adapter, so the two hosts cannot drift apart behind an
override, and a fake host drives the whole store in plain-Python tests.  The
pure core never imports ``maya`` or ``bpy``.

Persistence is pluggable: call :meth:`ShotStore.set_persistence` with a backend
that implements ``save(data)`` / ``load() -> dict | None`` (a host supplies its
own on first :meth:`ShotStore.active`).  Absent a backend the store runs in
pure in-memory mode.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    ClassVar,
    ContextManager,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Tuple,
    runtime_checkable,
)
from contextlib import contextmanager

from pythontk.core_utils.engines.shots.effect_recipe import EffectRecipe
from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger
from pythontk.core_utils.engines.scene_export.export_snapshot import ExportContext
from pythontk.core_utils.engines.scene_export.scene_records import NodeNames, Record, SceneRecords
from pythontk.str_utils._str_utils import StrUtils

_log = logging.getLogger(__name__)

_DEFAULT_FPS = 24.0

#: How far inside its bounds a key has to sit to count as a shot's own when
#: telling an empty shot (``ShotStore.empty_shots``): at a zero gap the frame a
#: shot starts on is the last of the shot before it, keys and all.
_BOUND_TOL = 1e-3


__all__ = [
    "SHOT_PALETTE",
    "SHOT_STATUS_LEVELS",
    "ShotBlock",
    "ShotStore",
    "StoreEvent",
    "ShotDefined",
    "ShotUpdated",
    "ShotRemoved",
    "ActiveShotChanged",
    "SettingsChanged",
    "BatchComplete",
    "ShotsEdited",
    "MarkersChanged",
    "StoreInvalidated",
    "NativeStepFollowed",
    "ScenePersistence",
    "ShotsHost",
    "ShotTransferHost",
    "PureShotsHost",
    "ShotEditLedger",
]


# ---------------------------------------------------------------------------
# Persistence protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class ScenePersistence(Protocol):
    """Interface for saving / loading ShotStore data."""

    def save(self, data: Dict[str, Any]) -> None: ...

    def load(self) -> Optional[Dict[str, Any]]: ...


# ---------------------------------------------------------------------------
# Host adapter protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class ShotTransferHost(Protocol):
    """How a host's scene meets the hand-off codec (``ShotTransfer``): what
    :meth:`ShotsHost.transfer` returns.

    Each member is one of the codec's callables, with its signature: the
    store hands them to ``ShotTransfer.encode`` / ``decode``
    (:meth:`ShotStore.export_transfer`, :meth:`ShotStore.apply_transfer`).
    """

    def spell(self, name: str) -> str:
        """How the carrier spells a scene name by default."""

    def curve_refs(self) -> Callable[[str], Any]:
        """``curve_ref(ledger key)`` for one encode: the ``(object, channel
        label)`` (or a list of them) a claim's curve drives."""

    def curve_key(self, node: str, label: str) -> Optional[str]:
        """The ledger key of the curve on *node*'s channel *label*."""

    def key_exists(self, curve: str, time: float) -> bool:
        """Whether the curve behind ledger key *curve* holds a key at *time*."""

    def resolve(self, name: str) -> Optional[str]:
        """The one scene node a carrier name lands on, or ``None``."""

    def channels(
        self, names: Optional[List[str]]
    ) -> Optional[Dict[str, Dict[str, Any]]]:
        """The render-effect channels *names* carry (``None``: every object)."""

    def write_channels(self, node: str, records: Dict[str, Any]) -> int:
        """Land received render-effect *records* on *node*; returns how many
        channels were written."""

    def audio(self) -> List[Dict[str, Any]]:
        """The scene's audio clips as the transfer's ``audio`` payload."""

    def write_audio(self, clips: List[Dict[str, Any]]) -> int:
        """Land received audio *clips*; returns how many were added."""


@runtime_checkable
class ShotsHost(Protocol):
    """What the shot store asks of the host it runs in.

    The store is one class on every host (:class:`ShotStore`); everything the
    hosts do alike is written once on it, and only what a host genuinely
    differs by comes through this fixed interface -- each DCC implements it
    (``mtk.MayaShotsHost``, ``btk.BlenderShotsHost``), :class:`PureShotsHost`
    holds the pure defaults, and a fake stands in for either in a plain-Python
    test.  A role with several members of its own is one member returning
    its own object, as :meth:`detection` and :meth:`transfer` do.  A store
    holds its host as :attr:`ShotStore.host`: injected (``ShotStore(host=...)``,
    :meth:`ShotStore.set_host`) or resolved from the running host on first ask
    (:meth:`ShotStore.register_host`).

    A member taking *store* reads or writes that store; the rest ask the host's
    scene.  Each returns what the pure default (:class:`PureShotsHost`) does
    when the host's scene cannot be reached.
    """

    #: Whether a scene's keys keep real TIME when its frame rate changes --
    #: the shots rescale to follow them (Maya) -- or stay on their FRAMES,
    #: so the store records the new rate and moves nothing (Blender):
    #: :meth:`ShotStore.rescale_to_fps`.
    keys_keep_time: bool

    # ---- the scene and the store's lifecycle -----------------------------

    def available(self) -> bool:
        """Whether the host's scene can be reached (its API imports)."""

    def persistence(self) -> Optional[ScenePersistence]:
        """A new scene-persistence backend (:meth:`ShotStore.active` installs
        it once), or ``None``."""

    def store_state(self) -> Any:
        """What the host keeps per store, made with each store
        (:attr:`ShotStore.host_state`): Blender's rename history."""

    def scene_fps(self) -> Optional[float]:
        """The scene's frame rate, or ``None`` with no scene clock."""

    def schedule_flush(self, store: "ShotStore") -> None:
        """Have *store*'s pending write made (``store._flush_dirty``): at once,
        or coalesced into one deferred write."""

    def legacy_prefs(self) -> Optional[Dict[str, Any]]:
        """The detection prefs the host kept before the prefs file existed,
        under the file's keys (Maya's QSettings), or ``None``: read once, when
        the file is absent (:meth:`ShotStore._restore_user_prefs`)."""

    def migrate_ledger(self, store: "ShotStore") -> None:
        """Bring a loaded *store*'s older-format edit ledger up to date."""

    def follow_renames(self, store: "ShotStore") -> bool:
        """Re-point every name *store* holds an object by at the name the
        host now knows it by (:meth:`ShotStore.follow_renames`)."""

    # ---- scene reads -----------------------------------------------------

    def has_animation(self) -> bool:
        """Whether the scene animates anything (:meth:`ShotStore.has_animation`)."""

    def detection(self) -> Any:
        """The host's region detection (``Detection``: ``detect_shot_regions``
        and ``regions_from_selected_keys``), or ``None``."""

    def assess(self, store: "ShotStore") -> Dict[int, str]:
        """``{shot_id: "valid" | "missing_object"}``: each shot's members by
        exact name (:meth:`ShotStore.assess`)."""

    def member_nodes(self, name: str) -> List[str]:
        """Every scene node answering to doc object *name*."""

    def member_lineage(self, member: str) -> List[str]:
        """The names of the node a shot's *member* (as the store keeps it) is,
        from its top level down: what a doc name's path tail is compared with
        (:meth:`ShotStore.names_member`).  A member kept as its path reads it
        (Maya's long name); one kept as a bare name has its path in its
        parents (Blender's object)."""

    def existing_objects(self, store: "ShotStore", names: Iterable[str]) -> set:
        """Which of *names* the scene still holds -- by name, or the node a
        rename the store was not told of left them naming
        (:meth:`ShotStore.stale_shots`)."""

    def member_ids(self, names: Iterable[str]) -> Dict[str, str]:
        """``{name: stable id}`` for each of *names* naming one node -- what
        the store saves to find a renamed member again (Maya: node UUIDs)."""

    def keyed_windows(
        self, store: "ShotStore", windows: List[Tuple[float, float]]
    ) -> List[bool]:
        """Per window, whether anything in the scene is keyed inside it."""

    def members_keyed_windows(
        self, store: "ShotStore", entries: List[Tuple[List[str], Tuple[float, float]]]
    ) -> List[Optional[bool]]:
        """Per ``(names, window)``, whether a curve of the named objects keys
        a frame inside it; ``None`` where none of the names resolves."""

    def audio_spans(self) -> Iterable[Tuple[float, Optional[float]]]:
        """Every audio clip's ``(start, stop)`` in the scene."""

    def curve_ledger_keys(
        self, store: "ShotStore", objects: Optional[Iterable[Any]]
    ) -> Callable[[Any], Iterable[str]]:
        """``keys_of(curve)``: the edit-ledger keys a host curve is claimed
        under (:meth:`ShotStore.release_replaced`)."""

    # ---- the host's undo -------------------------------------------------

    def undo_step(
        self, store: "ShotStore", label: str, snapshot: bool
    ) -> ContextManager["ShotStore.EditHandle"]:
        """Run the block as ONE step of the host's undo queue
        (:meth:`ShotStore.scene_edit` keeps the restore point's books).

        Yields the body's :class:`ShotStore.EditHandle`: ``cancel()`` pushes no
        step.  Before the block ends the store sets the handle's ``changed``
        (the edit changed what only the store holds, so a host that drops an
        empty step keeps this one); when the step closes the host sets its
        ``tag``, ``(paired, marker)`` -- whether the step reached the queue
        and what names it there -- or leaves ``None`` with no native queue.
        *snapshot*: the edit carries a restore point.
        """

    def step_crossed(self, marker: Any, redo: bool) -> bool:
        """Whether the native undo (or redo) that just ran passed over the
        step its tag names *marker* -- ``None``: an untagged (legacy) restore
        point, which a host with a native queue reads as crossed."""

    def install_undo_sync(self, on_step: Callable[..., None]) -> None:
        """Have every host undo / redo run ``on_step(redo=...)``; cheap and
        idempotent per *on_step*."""

    def remove_undo_sync(self, on_step: Callable[..., None]) -> None:
        """Undo :meth:`install_undo_sync` for *on_step*."""

    # ---- export ----------------------------------------------------------

    def publish_records(self, records: Dict[Any, Any]) -> Optional[str]:
        """Commit ``{spec: record or None}`` to the deliverable carrier;
        returns the carrier's name when it holds the shot record."""

    def export_producer(self, enabled: bool) -> None:
        """Opt the shot record into (or out of) every export this session."""

    # ---- the hand-off transfer -------------------------------------------

    def transfer(self) -> ShotTransferHost:
        """How this host's scene meets the hand-off codec
        (:class:`ShotTransferHost`)."""


class _PureShotTransfer:
    """The :class:`ShotTransferHost` with no scene: names pass through, no
    claim travels, nothing is written."""

    def spell(self, name: str) -> str:
        return str(name)

    def curve_refs(self) -> Callable[[str], Any]:
        return lambda key: None

    def curve_key(self, node: str, label: str) -> Optional[str]:
        return None

    def key_exists(self, curve: str, time: float) -> bool:
        return False

    def resolve(self, name: str) -> Optional[str]:
        return name

    def channels(
        self, names: Optional[List[str]]
    ) -> Optional[Dict[str, Dict[str, Any]]]:
        return None

    def write_channels(self, node: str, records: Dict[str, Any]) -> int:
        return 0

    def audio(self) -> List[Dict[str, Any]]:
        return []

    def write_audio(self, clips: List[Dict[str, Any]]) -> int:
        return 0


class PureShotsHost:
    """The :class:`ShotsHost` with no host behind it: the pure defaults.

    What a store runs on when no host registered (plain Python, tests), and
    the base a fake host overrides a few members of.  It never guesses: no
    shot is called missing, stale or empty on a lookup it cannot make.
    """

    keys_keep_time = True

    def available(self) -> bool:
        return False

    def persistence(self) -> Optional[ScenePersistence]:
        return None

    def store_state(self) -> Any:
        return None

    def scene_fps(self) -> Optional[float]:
        return None

    def schedule_flush(self, store: "ShotStore") -> None:
        store._flush_dirty()

    def legacy_prefs(self) -> Optional[Dict[str, Any]]:
        return None

    def migrate_ledger(self, store: "ShotStore") -> None:
        return None

    def follow_renames(self, store: "ShotStore") -> bool:
        return False

    def has_animation(self) -> bool:
        return False

    def detection(self) -> Any:
        return None

    def assess(self, store: "ShotStore") -> Dict[int, str]:
        return {s.shot_id: "valid" for s in store.shots}

    def member_nodes(self, name: str) -> List[str]:
        return [str(name)]

    def member_lineage(self, member: str) -> List[str]:
        return str(member).split("|")

    def existing_objects(self, store: "ShotStore", names: Iterable[str]) -> set:
        return set(names)

    def member_ids(self, names: Iterable[str]) -> Dict[str, str]:
        return {}

    def keyed_windows(
        self, store: "ShotStore", windows: List[Tuple[float, float]]
    ) -> List[bool]:
        return [True] * len(windows)

    def members_keyed_windows(
        self, store: "ShotStore", entries: List[Tuple[List[str], Tuple[float, float]]]
    ) -> List[Optional[bool]]:
        return [True] * len(entries)

    def audio_spans(self) -> Iterable[Tuple[float, Optional[float]]]:
        return ()

    def curve_ledger_keys(
        self, store: "ShotStore", objects: Optional[Iterable[Any]]
    ) -> Callable[[Any], Iterable[str]]:
        # A curve is its own key: Maya claims by anim-curve node name.
        return lambda curve: (str(curve),)

    @contextmanager
    def undo_step(self, store: "ShotStore", label: str, snapshot: bool):
        # No native undo queue: the block is the step, and nothing tags it.
        yield store.EditHandle()

    def step_crossed(self, marker: Any, redo: bool) -> bool:
        return False

    def install_undo_sync(self, on_step: Callable[..., None]) -> None:
        return None

    def remove_undo_sync(self, on_step: Callable[..., None]) -> None:
        return None

    def publish_records(self, records: Dict[Any, Any]) -> Optional[str]:
        return None

    def export_producer(self, enabled: bool) -> None:
        return None

    def transfer(self) -> ShotTransferHost:
        return _PureShotTransfer()


# ---------------------------------------------------------------------------
# Shared shot palette (single source of truth for both UIs)
# ---------------------------------------------------------------------------

#: The severity each shot status is shown at -- a level of
#: ``Palette.status()`` (valid, locked, success, info, warn, error) -- so a UI can
#: mark it by shape as well as color.  ``SHOT_PALETTE`` colors by it.
SHOT_STATUS_LEVELS: Dict[str, str] = {
    "csv_object": "valid",  # expected — no color
    "scene_discovered": "info",  # found in scene, not in CSV
    "missing_object": "error",  # referenced but missing
    "missing_behavior": "warn",  # expected behavior keys absent
    "stale_behavior": "info",  # keyed under an older effect recipe
    "user_animated": "info",  # custom user animation detected
    "additional": "warn",  # unexpected scene objects
    "collision": "error",  # timing overlap
    "missing_shot": "info",  # shot not yet built
    "not_in_shot": "warn",  # in the scene, not a member of its shot
    "ambiguous_object": "warn",  # the doc name matches several nodes
    "behavior_conflict": "error",  # animator keys where a behavior keys
    "unknown_behavior": "warn",  # no behavior template by that name
    "not_in_doc": "info",  # a shot no doc step pairs with
    "no_objects": "info",  # the doc lists no objects for the step
    # Edited by hand since its build: Build keeps it. A tier of its own, so a
    # panel marks it apart from a locked shot (one glyph each).
    "edited": "success",
    "dropped_behavior": "warn",  # keys of a behavior the doc dropped
    "shot_update": "info",  # the step changed since its shot was built
    "no_shot": "valid",  # plays no animation: no shot, nothing to do
    "sheet": "error",  # the sheet's own check found a problem in the step's rows
    "sheet_warning": "warn",  # the same check's warning: read anyway
}

try:
    from pythontk import Palette

    SHOT_PALETTE = Palette.status().alias(SHOT_STATUS_LEVELS)
except ImportError:
    SHOT_PALETTE = {}  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Data Structure
# ---------------------------------------------------------------------------


@dataclass
class ShotBlock:
    """Represents a single shot (contiguous animation range).

    Attributes:
        shot_id: Unique identifier for the shot.
        name: Human-readable label (e.g. "Intro", "Shot_1").
        start: First frame of the shot.
        end: Last frame of the shot.
        objects: Transform node names that belong to this shot.
        metadata: Arbitrary key/value pairs (section, behaviors, …).
        locked: If True, the shot has been finalized by the user and
            should not be flagged/modified by automated assessment.
        description: Free-text description of the shot content.
    """

    shot_id: int
    name: str
    start: float
    end: float
    objects: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    locked: bool = False
    description: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start

    @staticmethod
    def is_audio_entry(entry: Dict[str, Any]) -> bool:
        """Whether a shot's behavior entry (``metadata["behaviors"]``) is an
        audio clip: ``kind`` audio, or naming a ``source_path`` to load."""
        return entry.get("kind") == "audio" or bool(entry.get("source_path"))

    def classify_objects(self) -> Dict[str, str]:
        """Return ``{obj_name: status_key}`` using stored metadata.

        Resolution order per object:

        1. ``metadata["object_status"][obj]`` — written by manifest
           assessment (richest: missing_object / missing_behavior /
           user_animated / valid).
        2. ``metadata["csv_objects"]`` membership — if present and the
           object is *not* listed → ``"scene_discovered"``.
        3. Fallback → ``"valid"``.

        Both the manifest and sequencer use this method so that
        classification logic lives in one place.
        """
        statuses = self.metadata.get("object_status", {})
        raw_csv = self.metadata.get("csv_objects", [])
        csv_objs = set((e["name"] if isinstance(e, dict) else e) for e in raw_csv)
        # Metadata holds the doc's names; shot.objects hold resolved (long,
        # possibly namespaced) nodes -- compare through the one identity rule.
        named: Dict[str, str] = {}
        for name, obj in ShotStore.name_pairs(statuses, self.objects):
            named.setdefault(obj, statuses[name])
        listed = {obj for _name, obj in ShotStore.name_pairs(csv_objs, self.objects)}
        result: Dict[str, str] = {}
        for obj in self.objects:
            if obj in statuses:
                result[obj] = statuses[obj]
            elif obj in named:
                result[obj] = named[obj]
            elif csv_objs and obj not in listed:
                result[obj] = "scene_discovered"
            else:
                result[obj] = "valid"
        return result


# ---------------------------------------------------------------------------
# Export-view helpers (shot → FBX takes + engine metadata)
# ---------------------------------------------------------------------------

CLIP_NAME_STRATEGIES: Dict[str, Callable[[int, "ShotBlock"], str]] = {
    "name": lambda i, shot: shot.name,
    "sequence": lambda i, shot: f"{(i + 1) * 10:03d}_{shot.name}",
}


# ---------------------------------------------------------------------------
# Store events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StoreEvent:
    """Base class for typed :class:`ShotStore` events.

    Each subclass carries event-specific payload as typed fields.
    The ``name`` class variable matches the legacy string event name
    for backward compatibility with the Qt ``app_event`` signal.
    """

    name: ClassVar[str] = ""


@dataclass(frozen=True)
class ShotDefined(StoreEvent):
    """A new shot was created and added to the store."""

    name: ClassVar[str] = "shot_defined"
    shot: ShotBlock


@dataclass(frozen=True)
class ShotUpdated(StoreEvent):
    """An existing shot's fields were modified."""

    name: ClassVar[str] = "shot_updated"
    shot: ShotBlock


@dataclass(frozen=True)
class ShotRemoved(StoreEvent):
    """A shot was removed from the store."""

    name: ClassVar[str] = "shot_removed"
    shot_id: int = 0


@dataclass(frozen=True)
class ActiveShotChanged(StoreEvent):
    """The active (selected) shot changed.

    *previous* is the shot it replaced (``None``: there was none) -- what
    tells a pick that moved from one shot to another from one that only
    filled an empty slot (a panel selecting the first shot once the active
    one was deleted).
    """

    name: ClassVar[str] = "active_shot_changed"
    shot_id: Optional[int] = None
    previous: Optional[int] = None


@dataclass(frozen=True)
class SettingsChanged(StoreEvent):
    """Detection-relevant settings were modified."""

    name: ClassVar[str] = "settings_changed"


@dataclass(frozen=True)
class BatchComplete(StoreEvent):
    """A :meth:`ShotStore.batch_update` context has exited."""

    name: ClassVar[str] = "batch_complete"


@dataclass(frozen=True)
class ShotsEdited(StoreEvent):
    """A :meth:`ShotStore.scene_edit` -- one step of the scene's undo --
    changed the shot records.

    The one event every panel can follow for an edit made anywhere: the
    engine's bound edits (trim, resize, slide, ripple, respace, add space)
    write the shots directly, so this is the only word a panel that did not
    make the edit gets of them.  *label* names the edit.
    """

    name: ClassVar[str] = "shots_edited"
    label: str = ""


@dataclass(frozen=True)
class MarkersChanged(StoreEvent):
    """:meth:`ShotStore.set_markers` changed the timeline markers -- a tool's
    write (the manifest's Build), not a marker edit the sequencer made itself.
    """

    name: ClassVar[str] = "markers_changed"


@dataclass(frozen=True)
class StoreInvalidated(StoreEvent):
    """The active store was discarded (scene change / new scene).

    Listeners should rebind to the new :meth:`ShotStore.active` instance.
    Fired on class-level invalidation listeners registered via
    :meth:`ShotStore.add_invalidation_listener`.
    """

    name: ClassVar[str] = "store_invalidated"


@dataclass(frozen=True)
class NativeStepFollowed(StoreEvent):
    """The DCC's own undo (or redo, *redo*) ran and the active *store*
    followed it (:meth:`ShotStore.follow_native_step`), putting back *applied*
    restore points -- none when the step was somebody else's (*store* is
    ``None`` when no store was active).

    Fired on the class-level listeners of
    :meth:`ShotStore.add_native_step_listener`, after the store's own events:
    the one word a panel needs to redraw after a Ctrl+Z made anywhere.
    """

    name: ClassVar[str] = "native_step_followed"
    redo: bool = False
    applied: int = 0
    store: Any = field(default=None, compare=False)


# ---------------------------------------------------------------------------
# ShotStore
# ---------------------------------------------------------------------------


class _ShotStoreInternal(object):
    """Internal helpers for ShotStore."""

    # ---- the claim hooks (``ShotStore.release_replaced`` / ``remap_moved``) --

    def _release_through(self, keys_of) -> Callable[[Any, Any], int]:
        """The ``on_replace(curve, frames)`` :meth:`ShotStore.release_replaced`
        returns, resolving a curve's ledger keys through *keys_of*."""

        def on_replace(curve, frames) -> int:
            ledger = self.edit_ledger
            if not ledger:  # nothing claimed: no curve's keys need resolving
                return 0
            if frames is not None:
                frames = list(frames)  # read once per ledger key, not once in all
            if frames is None:  # the curve is gone: all of it
                released = sum(
                    ledger.release(key, -math.inf, math.inf) for key in keys_of(curve)
                )
            else:
                released = sum(
                    ledger.release(key, t) for key in keys_of(curve) for t in frames
                )
            if released:
                self.mark_dirty()
            return released

        return on_replace

    def _remap_through(self, keys_of) -> Callable[[Any, Any], int]:
        """The ``on_move(curve, pairs)`` :meth:`ShotStore.remap_moved` returns,
        resolving a curve's ledger keys through *keys_of*."""

        def on_move(curve, pairs) -> int:
            ledger = self.edit_ledger
            if not ledger:  # nothing claimed: no curve's keys need resolving
                return 0
            pairs = list(pairs)
            moved = sum(ledger.remap(key, pairs) for key in keys_of(curve))
            if moved:
                self.mark_dirty()
            return moved

        return on_move

    @staticmethod
    def _spans_overlap(
        spans: Iterable[Tuple[float, Optional[float]]],
        windows: List[Tuple[float, float]],
    ) -> List[bool]:
        """Per window, whether any ``(start, stop)`` span overlaps it -- the DCC
        audio hooks' shared half (:meth:`ShotStore._audio_windows`); a
        ``stop`` of ``None`` plays on past its start, so only its start has to
        fall before the window's end."""
        spans = list(spans)
        return [
            any(s <= b and (e is None or e >= a) for s, e in spans) for a, b in windows
        ]

    @staticmethod
    def _sanitize_clip_name(name: str) -> str:
        """*name* as the clip name every carrier writes.

        A legal name (:attr:`ShotStore.NAME_PATTERN`) is returned VERBATIM --
        that is the contract the store's name validation rests on: whatever
        the tools accept arrives unchanged.  Only a name the store holds from
        before names were validated (a legacy scene, a hand-edited record) is
        respelled, by the legacy rule (alphanumeric + ``_``, case preserved,
        runs of ``_`` collapsed, trailing ones stripped) so those scenes keep
        the clip names their earlier deliverables shipped with.
        """
        if StrUtils.is_legal_name(name):
            return name
        clean = StrUtils.sanitize(name or "", preserve_case=True)
        return clean or "shot"

    @staticmethod
    def _clip_key(name: Any) -> str:
        """The identity two names collide on: their clip spelling, case-folded.

        Compared this way -- not raw -- a legal name cannot be accepted beside
        a legacy one that EXPORTS as it (``Shot_1`` beside ``"Shot 1"``), and
        ``Intro`` / ``intro`` are the one clip an engine's case-insensitive join
        makes them.
        """
        return _ShotStoreInternal._sanitize_clip_name(str(name)).casefold()

    def _check_name(self, name: Any, shot_id: Optional[int] = None) -> None:
        """Raise ``ValueError`` when :meth:`ShotStore.name_error` has a reason."""
        error = self.name_error(name, shot_id)
        if error:
            raise ValueError(error)


class ShotStore(_ShotStoreInternal):
    """Central store for shot data with pluggable persistence.

    The one, DCC-agnostic store every host runs (``mtk.ShotStore`` and
    ``btk.ShotStore`` are this class).  Scene-reaching behavior goes through
    its host adapter (:attr:`host`, a :class:`ShotsHost`): the scene hooks
    (:meth:`_scene_fps`, :meth:`has_animation`, :meth:`assess`,
    :meth:`_existing_objects`, :meth:`_keyed_windows`,
    :meth:`_members_keyed_windows`, :meth:`_audio_windows`,
    :meth:`_curve_ledger_keys`, :meth:`member_nodes`, :meth:`_schedule_flush`)
    each ask it, and what the hosts share -- :meth:`scene_edit`'s restore-point
    books, :meth:`detect_regions`, :meth:`publish_export_view`, the hand-off
    transfer (:meth:`export_transfer`, :meth:`apply_transfer`), the
    persistence :meth:`active` installs -- is written here once over it.

    Parameters:
        shots: Initial shot list.  Copied on construction.
        host: The host adapter; ``None`` takes the running host's
            (:meth:`running_host`).
    """

    _active: Optional["ShotStore"] = None
    _persistence: Optional[ScenePersistence] = None
    _invalidation_listeners: ClassVar[List[Callable[["StoreInvalidated"], None]]] = []
    # Class-level, like the invalidation listeners: they outlive a store swap.
    _native_step_listeners: ClassVar[List[Callable[["NativeStepFollowed"], None]]] = []
    # Depth of :meth:`native_undo_sync_held` blocks.  Held on THIS class, not
    # per subclass: a process has one native undo queue, whichever store
    # class listens to it.
    _native_sync_hold: ClassVar[int] = 0
    # The process's host adapter, once injected (:meth:`set_host`) or resolved
    # (:meth:`running_host`); the name of the resolver it came from (``None``:
    # injected); and the resolvers the host libraries registered, by host
    # name (:meth:`register_host`).  On THIS class: a process runs in one host.
    _host: ClassVar[Optional[ShotsHost]] = None
    _host_source: ClassVar[Optional[str]] = None
    _host_resolvers: ClassVar[Dict[str, Callable[[], Optional[ShotsHost]]]] = {}
    # Directory for the cross-scene prefs JSON. ``None`` → pythontk's user-config
    # root (see :meth:`_prefs_path`); tests point it at a temp dir so they never
    # touch the user's real config. A host that kept them elsewhere before the
    # file existed (Maya's QSettings) hands them over once:
    # :meth:`ShotsHost.legacy_prefs`.
    _prefs_dir_override: ClassVar[Optional[str]] = None
    #: What a shot name may hold.  The name IS the clip every carrier writes --
    #: the FBX take, an engine's animation clip, the glTF animation and the
    #: ``animation`` record's ``clip`` join key -- and this is the set all of them keep
    #: verbatim (proven through an engine by its package's clip-name contract test).
    #: The store refuses anything else rather than let an export respell it.
    #: It is the ecosystem's one legal-name rule
    #: (``StrUtils.LEGAL_NAME_PATTERN``), so a field validating a shot name as
    #: the user types -- uitk's ``set_validator("name")`` -- enforces this set.
    NAME_PATTERN: ClassVar[str] = StrUtils.LEGAL_NAME_PATTERN
    #: :attr:`NAME_PATTERN` in words, for tooltips and refusals.
    NAME_RULE: ClassVar[str] = StrUtils.LEGAL_NAME_RULE
    DETECTION_MODES = ("auto", "all", "skip_zero", "zero_as_end")
    FIT_MODES = ("extend_only", "fit_contents")
    #: The metadata keys the Shot Manifest writes on a step's shot from what
    #: its author wrote in the sheet -- the one declaration of them (the
    #: manifest's ``_STEP_FIELDS`` is keyed by these: ``MANIFEST_METADATA``
    #: is this set).  Declared here, below the manifest, because they are
    #: also what a store ships when it never said what it ships
    #: (:attr:`shipped_metadata`'s default: a new store, and a scene saved
    #: before stores said).  The sheet's pass-through columns are not among
    #: them: a store saved before ``shipped_metadata`` ships those again only
    #: once a Build has read them from the sheet.
    MANIFEST_FIELDS: ClassVar[frozenset] = frozenset(
        ("section", "section_title", "csv_objects", "behaviors", "voice_text", "step")
    )
    #: Behavior names a scene was saved under, and each one's name now: read at
    #: load (:meth:`from_dict`, through :meth:`rename_behaviors`), so a scene
    #: saved before a rename is read under today's names by every reader.
    #: Declared here, below the manifest that owns the behaviors, because an
    #: export and a panel read a store's behaviors without it. A renamed
    #: behavior adds its row; the sheet's own old words
    #: (``ManifestActions.former``, each word file's ``former``) restate these, under test.
    BEHAVIOR_RENAMES: ClassVar[Dict[str, str]] = {"fade_in": "show", "fade_out": "hide"}
    #: Keys a shipped metadata value's entries never carry into the record:
    #: the authoring store's machine paths (a ``behaviors`` entry's
    #: ``source_path``, the author's audio file).  The shot keeps them -- the
    #: manifest re-keys from them -- but a delivery names a clip, never a
    #: file on the author's disk (:meth:`_json_metadata`).
    AUTHORING_ONLY_KEYS: ClassVar[frozenset] = frozenset(("source_path",))
    DEFAULT_INITIAL_SHOT_LENGTH: float = 200.0
    DEFAULT_FIT_MODE: str = "extend_only"
    DEFAULT_SNAP_WHOLE_FRAMES: bool = True
    #: The gap a NEW store starts with: the production spacing, so a new or
    #: split-off shot does not share its seam frame with its neighbor
    #: (maintainer 2026-10-11).  A saved scene keeps the gap it saved.
    DEFAULT_GAP: float = 10.0
    #: The gap a saved payload without one reads as -- the default it was
    #: written under, so an old scene loads exactly as it did.
    LEGACY_GAP: float = 0.0

    def __init__(
        self,
        shots: Optional[List[ShotBlock]] = None,
        host: Optional[ShotsHost] = None,
    ):
        #: The host adapter every scene call goes through (:class:`ShotsHost`).
        self.host: ShotsHost = host if host is not None else self.running_host()
        #: What the host keeps for this store (:meth:`ShotsHost.store_state`;
        #: Blender's rename history), opaque to the store.
        self.host_state: Any = self.host.store_state()
        self.shots: List[ShotBlock] = list(shots) if shots else []
        self.hidden_objects: set = set()
        self.pinned_objects: set = set()
        self.markers: List[Dict[str, Any]] = []
        self.gap: float = self.DEFAULT_GAP
        self.detection_threshold: float = 5.0
        self.detection_mode: str = "auto"  # "auto", "all", "skip_zero", "zero_as_end"
        # Shot construction policy (applies to any caller that builds shots —
        # manifest, sequencer, future tools).  ``fit_mode`` governs whether a
        # shot may shrink below ``initial_shot_length`` to fit its contents.
        self.initial_shot_length: float = self.DEFAULT_INITIAL_SHOT_LENGTH
        self.fit_mode: str = self.DEFAULT_FIT_MODE
        # When enabled, every frame value written through ``snap()`` is
        # rounded to the nearest integer.  Applied at mutation sites so the
        # in-memory model is always valid (see ``ShotStore.snap``).
        self.snap_whole_frames: bool = self.DEFAULT_SNAP_WHOLE_FRAMES
        self.select_on_load: bool = False
        self.frame_on_shot_change: bool = True
        self.locked_gaps: set = set()  # {(left_shot_id, right_shot_id), ...}
        # What the shot system itself wrote on the scene's curves (gap holds,
        # boundary samples).  Persisted with the store because the writes it
        # tracks are persisted with the scene -- a claim that did not survive a
        # reopen would leave its edit behind permanently.
        self.edit_ledger: ShotEditLedger = ShotEditLedger()
        # How each render effect and audio clip is keyed in this scene -- the
        # Render Effects / Audio Clips panels edit it, the manifest's Build
        # keys with it.  A scene setting like ``fit_mode``: saved with the
        # scene and carried by the hand-off, never seeded from user prefs.
        self.effect_recipe: EffectRecipe = EffectRecipe()
        self.locked_objects: set = set()  # object names locked in the sequencer
        self.scene_fps: float = self._scene_fps()
        # Source CSV path (when the store was populated from a manifest CSV).
        # Purely informational — lets the user retrace provenance on reopen.
        self.source_csv: str = ""
        # The Shot Manifest's edit layers, one per source they edit (a sheet's
        # path, or "" for the scene's own shots): ``ManifestEdits.to_dict``
        # payloads, kept apart from the sheet and composed over it on load.
        self.manifest_edits: Dict[str, Dict[str, Any]] = {}
        # The Shot Manifest's color tags, ``{step_id: palette slot}`` per
        # source, keyed as ``manifest_edits``: how the user organizes the
        # table, never an edit (``ManifestTags``).
        self.manifest_tags: Dict[str, Dict[str, str]] = {}
        # How the scene reads each sheet, keyed as ``manifest_edits``:
        # ``{"template": name, "values": {option: value}}`` -- the mapping
        # template and its options travel with the scene, so a reopen reads
        # the sheet the way it was built (``ManifestEdits.sheet_options``).
        self.manifest_options: Dict[str, Dict[str, Any]] = {}
        # The helpers a Shot Manifest build placed (``ShotManifest.place_helpers``),
        # ``{name: {"pose": 16 floats, "checked": bool}}``: the pose it placed
        # each at, under its parent, and whether a person has looked at it
        # since (moved it, or accepted it).  What says a helper is to check, and
        # that Placement placed it (Place Again's to move); the scene's own.
        self.placed_helpers: Dict[str, Dict[str, Any]] = {}
        # A stable id per name the store holds an object by (Maya: the node
        # UUID), captured as it is saved (:meth:`_capture_member_ids`) -- what
        # finds a member a rename the store was not told of left behind
        # (:meth:`_existing_objects`).  Additive: a reader that does not know
        # the key reads the names as before.
        self.member_ids: Dict[str, str] = {}
        # Export-view projection (opt-in).  When True, every save publishes the
        # FBX-takes + engine-metadata channels via the ``publish_export_view``
        # hook so any DCC export can carry them.  Off by default.
        self.auto_publish_export: bool = False
        self.clip_name_strategy: str = "name"
        # Whether an export leaves stale shots (:meth:`stale_shots`) out of
        # the take list it declares.  Off: every shot ships, a stale one as a
        # take that holds still, and an export names them so the user can
        # delete their records or turn this on.
        self.drop_stale_shots: bool = False
        # The metadata keys an export ships, on each shot holding them: the
        # ones the scene's author writes for a reader of the file (the Shot
        # Manifest's Build sets them, :meth:`set_shipped_metadata`; until one
        # does, the manifest's own fields, :attr:`MANIFEST_FIELDS`).  Every
        # other key is the scene's own bookkeeping and stays in the store.
        self.shipped_metadata: frozenset = self.MANIFEST_FIELDS
        self._active_shot_id: Optional[int] = None  # session-only, not persisted
        self._listeners: List[Callable[[StoreEvent], None]] = []
        self._batch_depth: int = 0
        self._batch_events: List[tuple] = []
        self._dirty: bool = False
        # Another store took this one's place as the active store: it writes
        # nothing from then on (_retire_active, save).
        self._replaced: bool = False
        # Boundary-snapshot ledger (session-only, never persisted).  One
        # stack per store — i.e. per scene — shared by every panel that
        # mutates shot boundaries, so an undo after ANY panel's edit
        # restores the right snapshot.  See push_boundary_snapshot().
        # Entries are ``(state, tag)`` — see push_boundary_snapshot().
        self._boundary_undo: List[tuple] = []
        self._boundary_redo: List[tuple] = []
        # Redo branch cleared by the newest push, held so a discard can put
        # it back (see :meth:`discard_boundary_snapshot`).  None = nothing to
        # restore; anything that consumes the redo branch invalidates it --
        # and so does a discard: not None means "the newest push may still be
        # discarded", which keeps a discard to one per push.
        self._boundary_redo_stash: Optional[List[tuple]] = None
        # True while follow_native_step applies restore points.
        self._following_native: bool = False

    # ---- boundary-snapshot ledger ----------------------------------------
    #
    # Scene keyframes ride the DCC's native undo queue; shot BOUNDS live in
    # this store, outside it.  Consumers therefore snapshot bounds before a
    # boundary-mutating edit and restore them when the DCC's undo fires.
    # The ledger lives here — not on a UI controller — because more than one
    # panel mutates boundaries, and per-controller stacks desync from each
    # other and from the DCC queue.

    _BOUNDARY_LEDGER_CAP = 50

    def snapshot_bounds(self) -> list:
        """Return the current shot state for the boundary ledger.

        One record per shot — the FULL identity, not just bounds, so a
        restore can faithfully re-create a shot the mutation removed (redo
        of an insert, undo of a delete).  A shot's keys live in the scene
        and survive both, so reconstruction loses nothing.

        The metadata is copied whole: its take records are edited in place
        (:meth:`rebase_takes`, :meth:`rescale_to_fps`), and a restore point
        sharing them was moved by the very edit it undoes.
        """
        return [
            {
                "shot_id": s.shot_id,
                "name": s.name,
                "start": s.start,
                "end": s.end,
                "objects": list(s.objects),
                "description": s.description,
                "locked": s.locked,
                "metadata": copy.deepcopy(s.metadata),
            }
            for s in self.shots
        ]

    def push_boundary_snapshot(self, tag: Any = None) -> None:
        """Record the current bounds as an undo restore point.

        Call BEFORE mutating (a snapshot taken after records the post-edit
        bounds, so undo would re-apply the very edit it should reverse).
        A new edit invalidates any redo branch, mirroring every undo queue.

        *tag* is an opaque marker the DCC layer may attach (usually via
        :meth:`tag_boundary_snapshot`, once the edit has run and its effect
        on the native queue is known) — see the pairing note below.
        """
        self._boundary_undo.append((self._restore_point(), tag))
        if len(self._boundary_undo) > self._BOUNDARY_LEDGER_CAP:
            self._boundary_undo.pop(0)
        self._boundary_redo_stash = list(self._boundary_redo)
        self._boundary_redo.clear()

    def _restore_point(self) -> dict:
        """Everything a restore has to put back: the shot records, the edit
        ledger AND the gap locks.

        The ledger is a set of ``(curve, frame)`` claims on samples the shot
        system wrote.  An edit moves those claims with the keys; the DCC's
        undo moves the keys back but knows nothing of the claims, so without
        this the ledger points at frames where the animator's own keys now
        sit -- and the next reconcile, believing them its samples, moves or
        cuts them.  Measured on a production assembly: one key drag, undone,
        and the following drag cut 7 of 22 keys off a curve.
        """
        return {
            "shots": self.snapshot_bounds(),
            "ledger": self.edit_ledger.to_dict(),
            # A lock names its gap by the flanking shot ids, so undoing a
            # delete (which re-creates the shot) or an insert has to put the
            # locks of that moment back with it; see _rekey_gap_locks.
            "locked_gaps": sorted(self.locked_gaps),
            # The shot the user was on: undoing a new shot returns to it (and
            # redo to the new one) rather than to whatever survives the
            # restore.
            "active": self._active_shot_id,
            # The markers a tool placed (a Build's), so undoing the build
            # takes them out with its keys.  A hand's markers stay out of it:
            # no marker edit pushes a restore point, so an undo would drop
            # every one placed since.
            "owned_markers": [dict(m) for m in self.markers if self.marker_owner(m)],
        }

    # ---- pairing with the DCC's own undo queue ---------------------------
    #
    # A restore point and the native undo step that accompanies it live in
    # two different stacks, and they do NOT always come in pairs: an edit
    # that moved only BOUNDS (a bounds-only resize, a shot delete) touches
    # no scene data, so the DCC records nothing — and a consumer that then
    # fires a native undo unconditionally pops the user's PREVIOUS,
    # unrelated operation.  The store cannot see the DCC's queue, so it
    # stores whatever opaque marker the DCC layer hands it and gives it
    # back at undo time; interpreting it is that layer's job.

    def tag_boundary_snapshot(self, tag: Any) -> bool:
        """Attach *tag* to the newest restore point.  False if there is none."""
        if not self._boundary_undo:
            return False
        state, _old = self._boundary_undo[-1]
        self._boundary_undo[-1] = (state, tag)
        return True

    def peek_boundary_tag(self, redo: bool = False) -> Any:
        """Return the tag of the restore point the next apply would consume."""
        stack = self._boundary_redo if redo else self._boundary_undo
        return stack[-1][1] if stack else None

    def has_boundary_snapshot(self, redo: bool = False) -> bool:
        """True when a restore point is available in that direction."""
        return bool(self._boundary_redo if redo else self._boundary_undo)

    def changed_since_snapshot(self) -> bool:
        """Whether the store differs from its newest restore point: the shot
        records, the edit ledger, the gap locks or the active shot.  ``False``
        with no restore point.

        What a DCC's :meth:`scene_edit` asks to tell an edit that changed what
        only the store holds -- which the DCC's undo queue cannot see -- from
        one that changed nothing at all.
        """
        if not self._boundary_undo:
            return False
        return self._boundary_undo[-1][0] != self._restore_point()

    def discard_boundary_snapshot(self) -> bool:
        """Drop the most recent restore point without applying it.

        For an edit that pushed up front and then turned out to be a no-op:
        leaving the entry would hand the next undo a restore point for an
        operation that never happened.

        The push also cleared the redo branch — correct for a real edit, but
        a no-op must not cost the user their redo — so this puts it back.

        At most once per push: a second discard, or one after the point was
        applied or the ledger cleared, drops nothing.  A DCC's
        :meth:`scene_edit` drops its own point when the edit changed nothing
        at all, and the caller that then discards "its" no-op point would
        otherwise drop the restore point of the edit before it -- the undo of
        THAT edit then left its shot state behind.

        Returns:
            Whether a restore point was dropped.
        """
        if self._boundary_redo_stash is None:
            return False
        dropped = bool(self._boundary_undo)
        if dropped:
            self._boundary_undo.pop()
        self._boundary_redo = self._boundary_redo_stash
        self._boundary_redo_stash = None
        return dropped

    def restore_boundary_snapshot(self) -> bool:
        """Apply the most recent restore point (the undo direction).

        The pre-restore state moves to the redo side.  Membership is
        restored SYMMETRICALLY: a shot absent from the snapshot is removed
        (undoing an insert must not leave a phantom overlapping the
        restored layout), and a shot the snapshot names but the store no
        longer holds is re-created from its record (undoing a delete —
        the keys were never deleted with the store entry).

        Returns ``True`` when a snapshot was applied.
        """
        if not self._boundary_undo:
            return False
        state, tag = self._boundary_undo.pop()
        # The tag rides across: redoing this edit re-applies the same DCC
        # step (or, when unpaired, again touches nothing).
        self._boundary_redo.append((self._restore_point(), tag))
        self._boundary_redo_stash = None
        self._apply_boundary_snapshot(state)
        return True

    def redo_boundary_snapshot(self) -> bool:
        """Re-apply the state a restore stepped back from (the redo direction).

        Without this, a DCC redo re-applies the scene keys while the bounds
        stay restored — resurrecting the keys-outside-their-shot state.
        Returns ``True`` when a snapshot was applied.
        """
        if not self._boundary_redo:
            return False
        state, tag = self._boundary_redo.pop()
        self._boundary_undo.append((self._restore_point(), tag))
        self._boundary_redo_stash = None
        self._apply_boundary_snapshot(state)
        return True

    def clear_boundary_snapshots(self) -> None:
        """Drop both ledger sides (scene swap: colliding shot_ids across
        scenes would write one scene's boundaries onto another's shots)."""
        self._boundary_undo.clear()
        self._boundary_redo.clear()
        self._boundary_redo_stash = None

    def _apply_boundary_snapshot(self, state: dict) -> None:
        """Put back a :meth:`_restore_point`: the ledger, the shots, then the
        active shot."""
        self.edit_ledger = ShotEditLedger.from_dict(state.get("ledger"))
        owned = state.get("owned_markers")
        locks = state.get("locked_gaps")
        has_active = "active" in state
        active = state.get("active")
        state = state["shots"]
        snap_ids = {rec["shot_id"] for rec in state}
        with self.batch_update():
            if owned is not None:
                # In the batch: one redraw with the shots, never one before.
                self.set_markers(
                    [m for m in self.markers if not self.marker_owner(m)] + owned
                )
            for shot in list(self.shots):
                if shot.shot_id not in snap_ids:
                    self.remove_shot(shot.shot_id)
            for rec in state:
                if self.shot_by_id(rec["shot_id"]) is None:
                    # Re-create a shot the mutation removed — its keys live
                    # in the scene and were never deleted with it.
                    block = ShotBlock(
                        shot_id=rec["shot_id"],
                        name=rec["name"],
                        start=rec["start"],
                        end=rec["end"],
                        objects=list(rec["objects"]),
                        metadata=copy.deepcopy(rec["metadata"]),
                        locked=rec["locked"],
                        description=rec["description"],
                    )
                    self.shots.append(block)
                    self._notify(ShotDefined(shot=block))
                    self.mark_dirty()
                else:
                    # Put back field for field: a restore returns to a state
                    # the store already held.  Nothing is re-validated (part-way
                    # through one two shots can briefly share a name: undoing a
                    # swap), and no take is rebased -- the recorded takes are
                    # already the recorded bounds' (update_shot rebased them by
                    # the undone move, so an undone move shifted every take).
                    shot = self.shot_by_id(rec["shot_id"])
                    shot.name = rec["name"]
                    shot.start, shot.end = rec["start"], rec["end"]
                    shot.objects = list(rec["objects"])
                    shot.description = rec["description"]
                    shot.locked = rec["locked"]
                    shot.metadata = copy.deepcopy(rec["metadata"])
                    self._notify(ShotUpdated(shot=shot))
                    self.mark_dirty()
            if locks is not None:
                restored = {tuple(pair) for pair in locks}
                if restored != self.locked_gaps:
                    self.locked_gaps = restored
                    self.mark_dirty()
            if has_active and (active is None or self.shot_by_id(active)):
                self.set_active_shot(active)

    # ---- following the DCC's own undo --------------------------------------
    #
    # The DCC's undo puts the scene's keys back; the restore points put back
    # what only the store holds.  So the STORE follows every native undo and
    # redo -- one listener per store class, installed by :meth:`active` -- and
    # Ctrl+Z restores the shot state whichever panel is open, or none.  When
    # only a panel listened, an edit made with no Sequencer this session (a
    # Shots-window resize, a key edit's claims, a manifest Build) was undone in
    # its keys and kept in its shots.  A panel redraws off
    # :meth:`add_native_step_listener`.

    def _native_step_crossed(self, redo: bool = False, first: bool = True) -> bool:
        """Whether the native undo (or redo) that just ran passed over the edit
        of the restore point next in that direction (host hook).

        A point is crossed when its edit put a step on the queue (``paired``)
        and the host reads its marker as the step that just ran
        (:meth:`ShotsHost.step_crossed`; mayatk: the undo chunk's name;
        blendertk: an edit serial).  An UNPAIRED point never is: its edit put
        nothing on the queue, so whatever the host just undid was somebody
        else's.  *first*: no point has been applied for this step yet -- an
        untagged point (a legacy push) counts as crossed for the first one
        only, on a host with a native queue.  Pure default: ``False``.
        """
        if not self.has_boundary_snapshot(redo=redo):
            return False
        tag = self.peek_boundary_tag(redo=redo)
        if not isinstance(tag, tuple):
            return first and self.host.step_crossed(None, redo)
        paired, marker = tag
        return bool(paired) and self.host.step_crossed(marker, redo)

    def follow_native_step(self, redo: bool = False) -> int:
        """Apply every restore point the DCC's own undo (or redo) that just
        ran passed over: newest first for an undo, oldest first for a redo --
        the order the stacks hold them.  One step crosses one edit; an undo
        history jump can cross several.

        The store's events fire as for any restore, inside one batch;
        :attr:`following_native_step` is ``True`` while they do.

        Parameters:
            redo: Follow a redo instead of an undo.

        Returns:
            The number of restore points applied (0: the step was not a shot
            edit's).
        """
        apply = self.redo_boundary_snapshot if redo else self.restore_boundary_snapshot
        applied = 0
        self._following_native = True
        try:
            with self.batch_update():
                while self._native_step_crossed(redo, first=applied == 0):
                    if not apply():
                        break
                    applied += 1
        finally:
            self._following_native = False
        return applied

    @property
    def following_native_step(self) -> bool:
        """``True`` while :meth:`follow_native_step` applies restore points.

        A panel that redraws once on :class:`NativeStepFollowed` skips the store
        events raised meanwhile rather than redraw for them too.
        """
        return self._following_native

    @classmethod
    def _on_native_step(cls, redo: bool = False) -> None:
        """What the DCC's undo / redo listener runs: the active store follows
        the step (:meth:`follow_native_step`), then every native-step listener
        hears of it -- also when nothing was applied, so a panel can redraw
        after any undo.  Nothing at all while :meth:`native_undo_sync_held`.
        """
        if ShotStore._native_sync_hold:
            return
        store = cls._active
        applied = 0
        if store is not None:
            try:
                applied = store.follow_native_step(redo)
            except Exception:
                _log.warning(
                    "shot store: native %s not followed",
                    "redo" if redo else "undo",
                    exc_info=True,
                )
        event = NativeStepFollowed(redo=redo, applied=applied, store=store)
        for cb in list(ShotStore._native_step_listeners):
            try:
                cb(event)
            except Exception:
                _log.warning("native-step listener failed", exc_info=True)

    @classmethod
    @contextmanager
    def native_undo_sync_held(cls):
        """Hold the store's native undo sync for the block.

        For a caller that steps the DCC's undo queue itself AND applies the
        restore points it decided on (the Maya Sequencer's Undo / Redo
        buttons, which step past bookkeeping entries first): the store must
        not follow those steps a second time.  Process-wide, and nests.
        """
        ShotStore._native_sync_hold += 1
        try:
            yield
        finally:
            ShotStore._native_sync_hold -= 1

    @classmethod
    def add_native_step_listener(
        cls, callback: Callable[["NativeStepFollowed"], None]
    ) -> None:
        """Register *callback* for every native undo / redo the store followed
        (:class:`NativeStepFollowed`).  Class-level: it survives store swaps,
        as :meth:`add_invalidation_listener` does."""
        if callback not in ShotStore._native_step_listeners:
            ShotStore._native_step_listeners.append(callback)

    @classmethod
    def remove_native_step_listener(
        cls, callback: Callable[["NativeStepFollowed"], None]
    ) -> None:
        """Remove a callback :meth:`add_native_step_listener` registered."""
        try:
            ShotStore._native_step_listeners.remove(callback)
        except ValueError:
            pass

    @classmethod
    def _install_native_undo_sync(cls) -> None:
        """Subscribe this store class to the DCC's undo and redo (host hook):
        each runs :meth:`_on_native_step`.

        Pure default: nothing -- no native queue.  :meth:`active` and
        :meth:`set_active` call it every time, so a host's
        :meth:`ShotsHost.install_undo_sync` is cheap and idempotent;
        :meth:`clear_active` tears it down (:meth:`_remove_native_undo_sync`).
        """
        cls.running_host().install_undo_sync(cls._on_native_step)

    @classmethod
    def _remove_native_undo_sync(cls) -> None:
        """Tear down what :meth:`_install_native_undo_sync` subscribed
        (host hook; pure default: nothing)."""
        cls.running_host().remove_undo_sync(cls._on_native_step)

    # ---- the host adapter ------------------------------------------------

    @classmethod
    def register_host(
        cls, name: str, resolve: Callable[[], Optional[ShotsHost]]
    ) -> None:
        """Register how a host library finds its adapter.

        A host library calls this as its store module is imported (mayatk's
        and blendertk's ``anim_utils.shots._shots``), so a script that reaches
        the store through the toolkit -- no entry point ran -- still gets its
        host: :meth:`running_host` asks each resolver in order on first need.

        A second registration under *name* is the library re-imported (a
        reload, or a test harness purging it between modules): it replaces the
        first, and an adapter the first resolved is dropped
        (:meth:`_drop_host`).  A first host found while the active store runs
        on the pure default -- made before the host library was imported --
        takes that store over (:meth:`_rehome_active`).

        Parameters:
            name: The host (``"maya"``, ``"blender"``).
            resolve: ``resolve() -> ShotsHost | None``: the adapter when its
                host is the one this process runs in, else ``None``.
        """
        ShotStore._host_resolvers[name] = resolve
        if ShotStore._host_source == name:
            cls._drop_host()
        elif ShotStore._host is None:
            active = ShotStore._active
            if active is not None and active.host is _PURE_HOST:
                host = resolve()
                if host is not None:
                    ShotStore._host, ShotStore._host_source = host, name
                    cls._rehome_active(active, host)

    @classmethod
    def _drop_host(cls) -> None:
        """Drop the adapter a re-registered library resolved before.

        Its undo sync goes whatever happens to the store -- left armed, the
        new adapter's would follow every native undo a second time.  The
        active store bound to it goes too, as a scene change drops one: what
        it held but had not written is flushed first, and its backend (the old
        library's ``persistence()``) is torn down, so the next :meth:`active`
        loads the scene's record through the new adapter -- a reload made a
        new store class before there was one store, so its class state
        started over then too.  A store on another host keeps its state, and
        follows the native undo through the new adapter.
        """
        stale = ShotStore._host
        ShotStore._host = ShotStore._host_source = None
        stale.remove_undo_sync(ShotStore._on_native_step)
        active, persistence = ShotStore._active, ShotStore._persistence
        if active is not None and active.host is not stale:
            ShotStore._install_native_undo_sync()
            return
        if active is not None:
            try:
                active._flush_dirty()
            except Exception:
                _log.warning("shot store: unsaved edits not flushed", exc_info=True)
        ShotStore._retire_active()
        ShotStore._persistence = None
        ShotStore._remove_backend_callbacks(persistence)
        if active is not None:
            ShotStore._notify_invalidated()

    @staticmethod
    def _remove_backend_callbacks(persistence: Any) -> None:
        """Tear down a backend's scene callbacks (its ``remove_callbacks``).

        Dropping the reference alone leaks them, and a leaked before-save
        callback can write the old store's data into a new scene: a failure
        is said, and the store goes on.
        """
        remove = getattr(persistence, "remove_callbacks", None)
        if remove is None:
            return
        try:
            remove()
        except Exception:
            _log.warning(
                "shot store: the backend's scene callbacks were not removed; "
                "one left can write these shots into the next scene",
                exc_info=True,
            )

    @classmethod
    def _rehome_active(cls, active: "ShotStore", host: ShotsHost) -> None:
        """Hand *active* -- a store made on the pure default before *host*'s
        library registered -- to *host*, so it reaches the scene.

        A scene that already holds a shot record keeps it: the store never
        read it, so saving over it would lose the scene's shots, and an empty
        store has nothing to keep either -- both are dropped and the next
        :meth:`active` loads the record, as a scene open does.  Otherwise the
        store moves onto the host with its shots, gains the host's backend
        and is saved into the scene.

        Its frames were typed against the scene's clock, so the host's rate is
        recorded as it is, never rescaled to (the pure default's 24 fps saved
        with them would stretch every shot on a keys-keep-time host's next
        load).  Its restore points go, as on a scene swap: none paired with a
        native step, and the host's queue would read an untagged one as
        crossed by the next unrelated undo.
        """
        backend = ShotStore._persistence
        own_backend = backend is None
        if own_backend:
            backend = host.persistence()
        try:
            saved = backend.load() if backend is not None else None
        except Exception:  # an unreadable record is still the scene's: keep it
            saved = True
        if saved or not active.shots:
            ShotStore._retire_active()
            if own_backend:
                ShotStore._persistence = backend
            ShotStore._notify_invalidated()
            return
        active.host = host
        active.host_state = host.store_state()
        active.scene_fps = active._scene_fps()
        active.clear_boundary_snapshots()
        if own_backend:
            ShotStore._persistence = backend
        ShotStore._install_native_undo_sync()
        active.mark_dirty()

    @classmethod
    def set_host(cls, host: Optional[ShotsHost]) -> None:
        """Inject the process's host adapter -- a host's entry point, or a
        test's fake.  ``None`` resolves it again (:meth:`running_host`).

        Stores made from then on use it, and so do the class-level calls
        (:meth:`active`, the undo sync, the transfer); a store made before
        keeps the host it was made with.  The adapter a registered resolver
        answers with (``set_host(MayaShotsHost.resolve())``) stays that
        library's: a re-registration of it still drops it
        (:meth:`register_host`), as when :meth:`running_host` found it.
        """
        ShotStore._host = host
        ShotStore._host_source = next(
            (
                name
                for name, resolve in list(ShotStore._host_resolvers.items())
                if host is not None and resolve() is host
            ),
            None,
        )

    @classmethod
    def running_host(cls) -> ShotsHost:
        """The host adapter this process runs on.

        The injected one (:meth:`set_host`), else the first registered
        resolver's answer (:meth:`register_host`), kept for later asks; with
        neither, :class:`PureShotsHost` -- not kept, so a host that registers
        later is still found.
        """
        host = ShotStore._host
        if host is not None:
            return host
        for name, resolve in list(ShotStore._host_resolvers.items()):
            host = resolve()
            if host is not None:
                ShotStore._host, ShotStore._host_source = host, name
                return host
        return _PURE_HOST

    # ---- scene hooks (asked of the host; pure defaults) ------------------

    def _scene_fps(self) -> float:
        """Return the current scene framerate (host hook).

        The host's (:meth:`ShotsHost.scene_fps`); with no scene clock -- the
        pure default -- the last-known :attr:`scene_fps` or
        :data:`_DEFAULT_FPS` (24.0).  Reads via ``getattr`` so it is safe to
        call before ``scene_fps`` is first assigned in ``__init__``.
        """
        fps = self.host.scene_fps()
        return fps or getattr(self, "scene_fps", None) or _DEFAULT_FPS

    @staticmethod
    def has_animation() -> bool:
        """Return whether the scene contains animation (host hook).

        Pure default: ``False`` — the pure model has no scene to inspect; a
        host detects animCurves / actions driving transforms.
        ``@staticmethod`` (mirroring the Maya original) so a controller's
        class-level ``ShotStore.has_animation()`` call — no instance needed, it
        queries the live scene — resolves on the class, not just an instance:
        it asks the running host (:meth:`running_host`).
        """
        return ShotStore.running_host().has_animation()

    def detect_regions(self) -> List[Dict[str, Any]]:
        """Detect shot candidates using the store's detection settings.

        Dispatches to the host's ``Detection`` (:meth:`ShotsHost.detection`):
        ``regions_from_selected_keys`` for the selected-key filter modes
        (``all`` / ``skip_zero`` / ``zero_as_end``), ``detect_shot_regions``
        for ``auto``, with :attr:`detection_mode` and
        :attr:`detection_threshold`.  Each gathers segments / selected keys
        from its scene and feeds them to the pure
        :meth:`~pythontk.ShotDetection.cluster_segments_by_gap` /
        :meth:`~pythontk.ShotDetection.boundaries_from_key_entries` math.

        Pure default: ``[]`` — region detection needs scene acquisition.

        Returns:
            List of candidate dicts with ``"name"``, ``"start"``,
            ``"end"``, and ``"objects"`` keys.
        """
        detection = self.host.detection()
        if detection is None:
            return []
        if self.detection_mode != "auto":
            return detection.regions_from_selected_keys(
                gap_threshold=self.detection_threshold,
                key_filter=self.detection_mode,
            )
        return detection.detect_shot_regions(gap_threshold=self.detection_threshold)

    def assess(self) -> Dict[int, str]:
        """Assess whether each shot's objects exist in the scene (host hook).

        Pure default: every shot ``"valid"`` — the pure model can't query a
        scene, so nothing is flagged missing.  A host resolves object
        existence and returns ``"missing_object"`` where appropriate.

        Returns:
            Dict mapping ``shot_id`` → status string.
        """
        return self.host.assess(self)

    def _existing_objects(self, names: Iterable[str]) -> set:
        """Which of *names* the scene still holds (host hook).

        Pure default: every one -- the pure model has no scene to lose an
        object from, so :meth:`stale_shots` never finds one here.  A host
        looks each name up as the export view names it: a Maya member is a
        long DAG path, and one whose parent was renamed or reparented is
        still the object its leaf names.  A member renamed with the store not
        told is found too (Maya by its saved node UUID, :attr:`member_ids`;
        Blender by the rename it follows): a HOLD shot -- nothing keyed in its
        frames -- is live only through its members, so without that a renamed
        member made it stale and its take left the export (2026-09-26).
        """
        return self.host.existing_objects(self, names)

    def _keyed_windows(self, windows: List[Tuple[float, float]]) -> List[bool]:
        """Per ``(start, end)`` window, whether anything in the scene is keyed
        inside it (host hook).

        Pure default: every window is -- the pure model cannot tell, and a
        shot is never called stale on a guess.  A host asks every animation
        curve in the scene, whatever it drives.
        """
        return self.host.keyed_windows(self, list(windows))

    def _members_keyed_windows(
        self, entries: List[Tuple[List[str], Tuple[float, float]]]
    ) -> List[Optional[bool]]:
        """Per ``(names, (start, end))``, whether a curve of the named objects
        keys a frame inside the window (host hook, :meth:`empty_shots`).

        ``None`` for an entry none of whose names the scene holds -- the caller
        then asks the whole scene (:meth:`_keyed_windows`).  The shot system's
        own bound samples (:attr:`edit_ledger` keys) are bookkeeping, not
        content, and do not count.  Pure default: every window is keyed -- a
        shot is never called empty on a guess.
        """
        return self.host.members_keyed_windows(self, entries)

    def _audio_windows(self, windows: List[Tuple[float, float]]) -> List[bool]:
        """Per ``(start, end)`` window, whether an audio clip plays in it
        (:meth:`empty_shots`): any of the host's clip spans
        (:meth:`ShotsHost.audio_spans`; ``AudioUtils.read_all_events``)
        overlapping it.

        Pure default: none -- the pure model holds no audio.
        """
        return self._spans_overlap(self.host.audio_spans(), list(windows))

    def _curve_ledger_keys(self, objects=None) -> Callable[[Any], Iterable[str]]:
        """``keys_of(curve)``: the :attr:`edit_ledger` keys a DCC curve is
        claimed under (host hook; see :meth:`release_replaced`).

        Pure default: a curve is its own key (``str(curve)``) -- Maya claims
        by anim-curve node name.  A DCC whose curves have no name keys them
        its own way: blendertk keys an fcurve by its identity (action, slot,
        channel), whichever of *objects* the edit went through.
        """
        return self.host.curve_ledger_keys(self, objects)

    def follow_renames(self) -> bool:
        """Re-point everything this store names an object by at the name the
        host knows it by now (:meth:`ShotsHost.follow_renames`).

        Blender keys what the store holds by object NAME and follows a rename
        by ``ID.session_uid`` (and an action slot's first name); it runs before
        every shot edit (:meth:`scene_edit`), before a hand-off
        (:meth:`export_transfer`) and before a save.  A host whose names need
        no following -- Maya re-resolves a stale path where it reads one --
        answers ``False``, as does the pure default.

        Returns:
            ``True`` if anything was re-pointed.
        """
        return self.host.follow_renames(self)

    def publish_export_view(self, strategy: Optional[str] = None) -> Optional[str]:
        """Publish this store's shot records onto the host's ``data_export``
        carrier.

        The authoring-time publish: the shot record :meth:`export_records`
        builds (per shot its clip, description and metadata) committed through the host
        (:meth:`ShotsHost.publish_records`, ``FbxUtils.publish_authored``),
        handoff block included.  Idempotent; regenerated from the live store so
        it can't go stale.  An empty store **clears** the record (never
        creating the carrier just to hold it) -- deleting the last shot must
        not leave the previous takes riding into the next export.  An export
        pipeline does not call this: its ``FbxUtils.PRODUCERS`` row names
        :meth:`produce_export_records`, and the pipeline's own context (whether
        the write carries animation, :attr:`ExportContext.animated`) reaches
        the record there.

        Returns:
            The carrier's name, or ``None`` outside a host (the pure default)
            and when a clear had nothing to do.
        """
        if not self.host.available():
            return None
        records = {r.spec: r for r in self.export_records(strategy=strategy) or []}
        records.setdefault(SceneRecords.SHOTS, None)  # none = clear
        return self.host.publish_records(records)

    def _schedule_flush(self) -> None:
        """Flush the dirty store to persistence (host hook).

        Pure default: flush immediately.  A host may coalesce rapid mutations
        into a single deferred write (Maya's ``cmds.evalDeferred``, Blender's
        ``bpy.app.timers``).
        """
        self.host.schedule_flush(self)

    class EditHandle:
        """What :meth:`scene_edit` yields: ``cancel()`` declares the body a
        no-op, so the edit leaves no restore point (and, on a DCC host, no
        undo step of its own).

        It also carries the step's books: the store sets ``changed`` once the
        body ran (the edit changed what only the store holds) and ``refused``
        when the planner declined it (the :class:`ShotBoundaryConflict` an
        ``on_refusal`` edit answered), and the host sets ``tag`` when its undo
        step closes (:meth:`ShotsHost.undo_step`).
        """

        __slots__ = ("cancelled", "changed", "refused", "tag")

        def __init__(self):
            self.cancelled = False
            self.changed = False
            self.refused = None
            self.tag = None

        def cancel(self) -> None:
            """Declare the edit a no-op."""
            self.cancelled = True

    @contextmanager
    def scene_edit(
        self,
        label: str = "edit",
        snapshot: bool = True,
        on_refusal: Optional[Callable[[Exception], None]] = None,
    ):
        """Run a shot edit as one step of the scene's undo.

        Renames the host follows are followed first (:meth:`follow_renames`),
        so the edit and its restore point name every object as the scene does
        now; a boundary restore point is pushed (*snapshot*), and the body runs
        as ONE step of the host's undo (:meth:`ShotsHost.undo_step`: Maya a
        named chunk, Blender an undo push; the pure default has no queue).
        When the step closes the point is settled once, here, for every host:

        * cancelled -- the body changed nothing -- it is dropped
          (``discard_boundary_snapshot``: the redo branch comes back);
        * tagged with what the host's queue recorded (Maya: the chunk's name;
          Blender: an edit serial), which is how a native undo is told to be
          this edit's (:meth:`_native_step_crossed`) -- unless nothing reached
          the queue and the store holds what it held (a no-op Snap, a Simplify
          that removed nothing): that point is dropped too, or the native undo
          of the edit before it found it in the way and restored nothing
          (BACKLOG 2026-10-05).  A body that raises takes the same rule: a
          refused drag that already rippled keeps the point that undoes it.

        An edit that changed the shot records since its restore point says so
        (:class:`ShotsEdited`), only after a body that did not raise.  Every
        host yields the same handle, whose ``cancel()`` declares the body a
        no-op -- the one idiom a panel shared by both hosts writes for an edit
        that turned out to change nothing.

        A refusal is an answer, not a crash: an edit the planner declines
        raises :class:`ShotBoundaryConflict` (two shots would have to share a
        sample whose poses disagree), and with *on_refusal* the bracket answers
        it instead of raising.  The step closes and its restore point settles
        by the rule above first -- a staged edit can write before a later stage
        is refused, and its undo must take that back -- then the refusal is
        set on the handle (``refused``) and handed to *on_refusal*, so a panel
        that redraws there sees the scene as the edit left it.  Every other
        error still raises.

        Parameters:
            label: The edit's name (the undo step's, and the event's).
            snapshot: Push a restore point before the body; ``False`` for an
                edit that must not record one (it then only supplies the step).
            on_refusal: ``callable(conflict)`` answering a refused edit (a
                panel: log it, redraw, say why); ``None``: the refusal raises.

        Yields:
            An :class:`EditHandle`.
        """
        # shot_plan imports this module: the refusal is resolved here, lazily.
        from pythontk.core_utils.engines.shots.shot_plan import ShotBoundaryConflict

        self.follow_renames()
        if snapshot:
            self.push_boundary_snapshot()
        edit = None
        try:
            with self.host.undo_step(self, label, snapshot) as edit:
                yield edit
                # Only after a body that did not raise, and never without a
                # point to compare to.
                edit.changed = bool(
                    snapshot and not edit.cancelled and self.changed_since_snapshot()
                )
        except ShotBoundaryConflict as exc:
            if on_refusal is None or edit is None:
                raise
            edit.refused = exc
        finally:
            if snapshot and edit is not None:
                self._settle_restore_point(edit)
            elif snapshot:
                # The host could not open the step, so the body never ran: the
                # point is no edit's (the next undo restored a state no edit
                # had left), and the redo branch the push cleared comes back.
                self.discard_boundary_snapshot()
        if edit.refused is not None:
            on_refusal(edit.refused)
        elif edit.changed:
            self._notify(ShotsEdited(label=label))

    def _settle_restore_point(self, edit: "ShotStore.EditHandle") -> None:
        """Drop or tag the restore point :meth:`scene_edit` pushed, by what
        its step recorded (``edit.tag``; ``None``: no native queue)."""
        if edit.cancelled:
            self.discard_boundary_snapshot()
            return
        if edit.tag is None:
            return
        paired, _marker = edit.tag
        if not paired and not self.changed_since_snapshot():
            self.discard_boundary_snapshot()
        else:
            self.tag_boundary_snapshot(edit.tag)

    # ---- claims on keys a DCC key edit replaced or moved ------------------

    def release_replaced(
        self, objects: Optional[Iterable[Any]] = None
    ) -> Callable[[Any, Optional[Iterable[float]]], int]:
        """An ``on_replace(curve, frames)`` for the DCC key edits that land a
        key on an occupied frame (the ``on_replace`` of mayatk's and
        blendertk's ``AnimUtils`` key edits: Align, Invert, Paste, ...).

        Such an edit REPLACES the key that stood on the frame, and every claim
        the shot system held on that key -- a gap hold's step, a bound sample,
        a behavior's authored key -- goes with it, as with every key a system
        cut drops (:meth:`ShotEditLedger.release`).  Left on the frame, the
        claims passed to the key that landed there, and the next Build deleted
        that animator key as a dropped behavior.  A key a delete edit removes
        goes the same way, so the same callable is that edit's ``on_delete``
        (Delete Keys, Remove Intermediate Keys, Simplify, Optimize, Untie,
        Repair) -- and *frames* ``None`` says the CURVE itself is gone (a
        static curve dropped, a corrupted one deleted): every claim on it goes.

        Parameters:
            objects: The objects the edit runs over, for a DCC that keys a
                claim by the curve's owner (:meth:`_curve_ledger_keys`);
                ``None``: whatever owns the curve.

        Returns:
            ``on_replace(curve, frames)``: drops every claim at each of
            *frames* on *curve* (every claim on it, *frames* ``None``) --
            from the ledger the store holds when it runs, which an undo
            restore may have swapped -- marks the store dirty when any went,
            and returns how many did.
        """
        return self._release_through(self._curve_ledger_keys(objects))

    def remap_moved(
        self, objects: Optional[Iterable[Any]] = None
    ) -> Callable[[Any, Iterable[Tuple[float, float]]], int]:
        """An ``on_move(curve, pairs)`` for the DCC key edits that move keys
        (the ``on_move`` of mayatk's and blendertk's ``AnimUtils`` key edits).

        A claimed key the edit MOVES carries its claims to its new frame, as
        the shot sequencer's own key moves do (:meth:`ShotEditLedger.remap`).
        Left on the old frame, a claim passed to whatever key arrived there
        while the key that moved read as the animator's: the next Build
        deleted the one and keyed the behavior again beside the other.  A
        moved bound sample then follows its bound at the sequencer's next
        reconcile, as a dragged one does.

        Parameters:
            objects: As :meth:`release_replaced`.

        Returns:
            ``on_move(curve, pairs)``: moves every claim on *curve* from the
            ``old`` frame of each ``(old, new)`` pair to its ``new`` -- every
            pair matched against the claims as they stood, so two keys that
            trade frames trade claims -- marks the store dirty when any moved,
            and returns how many did.
        """
        return self._remap_through(self._curve_ledger_keys(objects))

    def claim_hooks(
        self, objects: Optional[Iterable[Any]] = None
    ) -> Tuple[Callable, Callable]:
        """``(on_replace, on_move)`` over *objects*: :meth:`release_replaced`
        and :meth:`remap_moved` sharing ONE key resolution
        (:meth:`_curve_ledger_keys`), so a DCC that resolves a curve's owners
        by scanning the scene pays that once per edit, however many of the
        two hooks the edit calls (and nothing for a hook it never calls).

        Parameters:
            objects: As :meth:`release_replaced`.
        """
        keys_of = self._curve_ledger_keys(objects)
        return self._release_through(keys_of), self._remap_through(keys_of)

    @contextmanager
    def key_edit(self, label: str = "edit", objects: Optional[Iterable[Any]] = None):
        """Run a DCC key edit that may replace or move claimed keys.

        Yields ``(on_replace, on_move)`` -- :meth:`release_replaced` and
        :meth:`remap_moved` over *objects* -- for the edit to take.  When the
        store claims anything, the edit runs inside :meth:`scene_edit`: one
        undo step with a restore point taken before it, so undoing the edit
        puts the claims it released or moved back with its keys.  A store that
        claims nothing records no restore point (a scene with no shots gets
        none), and the edit keeps the undo step its caller gives it.

        Parameters:
            label: The undo step's name.
            objects: As :meth:`release_replaced`.
        """
        hooks = self.claim_hooks(objects)
        if not self.edit_ledger:
            yield hooks
            return
        with self.scene_edit(label):
            yield hooks

    # ---- active shot (session state, not persisted) ----------------------

    @property
    def active_shot_id(self) -> Optional[int]:
        """The currently selected shot, or ``None``."""
        return self._active_shot_id

    def set_active_shot(self, shot_id: Optional[int]) -> None:
        """Set the active shot and notify listeners."""
        previous = self._active_shot_id
        if shot_id == previous:
            return
        self._active_shot_id = shot_id
        self._notify(ActiveShotChanged(shot_id=shot_id, previous=previous))

    def is_empty(self) -> bool:
        """``True`` when the store declares no shots.

        Such a store holds no frame: a frame-rate change only records the new
        rate (:meth:`rescale_to_fps`), so it is never marked dirty and flushed
        onto a scene that had no store data.
        """
        return not self.shots

    # ---- observer --------------------------------------------------------

    def update_effect_recipe(self, **changes: Any) -> bool:
        """Change fields of the scene's :attr:`effect_recipe`.

        The one way a panel writes the recipe: the store is dirtied (so the
        change saves with the scene) and :class:`SettingsChanged` fires, so
        every panel bound to it -- and the manifest, whose Assess compares
        keys against it -- re-reads it.

        Parameters:
            **changes: :class:`EffectRecipe` field values.

        Returns:
            Whether anything changed (an equal value writes nothing).

        Raises:
            TypeError: A name that is not a recipe field.
        """
        recipe = self.effect_recipe.replace(**changes)
        if recipe == self.effect_recipe:
            return False
        self.effect_recipe = recipe
        self.mark_dirty()
        self.notify_settings_changed()
        return True

    def notify_settings_changed(self) -> None:
        """Fire a ``"settings_changed"`` event.

        Call after modifying detection-relevant settings such as
        ``detection_mode``, ``detection_threshold``, or ``gap`` so
        downstream consumers can invalidate cached results and re-detect.
        """
        self._notify(SettingsChanged())

    def add_listener(self, callback: Callable[[StoreEvent], None]) -> None:
        """Register a listener called on store mutations.

        The callback receives a single :class:`StoreEvent` instance.
        Use ``isinstance()`` to dispatch on event type::

            def on_event(event: StoreEvent) -> None:
                if isinstance(event, ShotDefined):
                    print(event.shot)

        Event types: :class:`ShotDefined`, :class:`ShotUpdated`,
        :class:`ShotRemoved`, :class:`ActiveShotChanged`,
        :class:`SettingsChanged`, :class:`BatchComplete`,
        :class:`ShotsEdited`, :class:`MarkersChanged`.
        """
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[StoreEvent], None]) -> None:
        """Remove a previously registered listener."""
        try:
            self._listeners.remove(callback)
        except ValueError:
            pass

    def _notify(self, event: StoreEvent) -> None:
        """Fire all registered listeners (deferred during :meth:`batch_update`)."""
        if self._batch_depth > 0:
            self._batch_events.append(event)
            return
        # A copy: a listener that unsubscribes as it reacts (a panel closing)
        # must not cost the next one this event.
        for cb in list(self._listeners):
            try:
                cb(event)
            except Exception:
                # A broken listener must not break the store, but a
                # silent swallow leaves the UI dead with no trace.
                _log.warning("shot store listener failed", exc_info=True)

    @contextmanager
    def batch_update(self):
        """Defer listener notifications until the block exits.

        On exit a single ``"batch_complete"`` event is fired instead of
        the individual events that were accumulated.
        """
        self._batch_depth += 1
        try:
            yield
        finally:
            self._batch_depth -= 1
            if self._batch_depth == 0:
                if self._batch_events:
                    self._batch_events.clear()
                    self._notify(BatchComplete())
                # Synchronous flush — batch = single atomic write.
                # Runs even with no accumulated events: mark_dirty
                # inside a batch defers its flush to here, and mutators
                # that don't notify (pin/hide/gap-lock) would otherwise
                # leave the dirty store unscheduled for save.
                self._flush_dirty()

    # ---- markers -----------------------------------------------------------

    @staticmethod
    def marker_owner(marker: Dict[str, Any]) -> str:
        """The tool that placed *marker* (its ``data["owner"]``), ``""`` for
        one placed by hand.

        A tool tags the markers it places so it can find them again -- to
        move them or take them out -- and leave everyone else's alone.
        """
        data = marker.get("data") if isinstance(marker, dict) else None
        return str((data or {}).get("owner") or "")

    def set_markers(self, markers: Iterable[Dict[str, Any]]) -> bool:
        """Replace the timeline markers; on a change, mark the store dirty
        and emit :class:`MarkersChanged` so a sequencer showing them redraws.

        For a tool writing markers: the sequencer's own marker edits start in
        its widget and write :attr:`markers` directly.

        Returns:
            Whether the markers changed.
        """
        markers = [dict(m) for m in markers]
        if markers == self.markers:
            return False
        self.markers = markers
        self.mark_dirty()
        self._notify(MarkersChanged())
        return True

    # ---- gap locking -----------------------------------------------------

    def is_gap_locked(self, left_id: int, right_id: int) -> bool:
        """Return whether the gap between two adjacent shots is locked."""
        return (left_id, right_id) in self.locked_gaps

    def lock_gap(self, left_id: int, right_id: int) -> None:
        """Lock a gap so its width is preserved during global respace."""
        key = (left_id, right_id)
        if key not in self.locked_gaps:
            self.locked_gaps.add(key)
            self.mark_dirty()

    def unlock_gap(self, left_id: int, right_id: int) -> None:
        """Unlock a gap so it follows the global gap value."""
        if (left_id, right_id) in self.locked_gaps:
            self.locked_gaps.discard((left_id, right_id))
            self.mark_dirty()

    def lock_all_gaps(self) -> None:
        """Lock every adjacent gap."""
        sorted_shots = self.sorted_shots()
        before = len(self.locked_gaps)
        for i in range(len(sorted_shots) - 1):
            self.locked_gaps.add((sorted_shots[i].shot_id, sorted_shots[i + 1].shot_id))
        if len(self.locked_gaps) != before:
            self.mark_dirty()

    def unlock_all_gaps(self) -> None:
        """Unlock every gap."""
        if self.locked_gaps:
            self.locked_gaps.clear()
            self.mark_dirty()

    # ---- singleton / persistence -----------------------------------------

    @classmethod
    def set_persistence(cls, backend: Optional[ScenePersistence]) -> None:
        """Set the persistence backend used by :meth:`active` and :meth:`save`.

        Pass ``None`` to disable persistence (pure in-memory mode).
        Call *before* :meth:`active` to ensure load picks up the backend.
        """
        cls._persistence = backend

    @classmethod
    def active(cls) -> "ShotStore":
        """Return the current active store, creating one if needed.

        With no backend configured, the running host's is installed once
        (:meth:`ShotsHost.persistence`: Maya's ``MayaScenePersistence``,
        Blender's ``BlenderScenePersistence``), so the call transparently loads
        any store saved in the scene.  If a persistence backend is configured,
        saved data is loaded automatically on first access.  With no backend
        the store runs in pure in-memory mode.
        """
        if cls._active is None and cls._persistence is None:
            backend = cls.running_host().persistence()
            if backend is not None:
                cls.set_persistence(backend)
        if cls._active is None:
            persistence = cls._persistence
            data = persistence.load() if persistence is not None else None
            if data:
                cls._retire_active(cls.from_dict(data))
                # Reconcile FPS: if the scene was saved at a different
                # framerate, rescale shot timings to match the current one
                # (a record with no shots only takes the rate).
                current_fps = cls._active._scene_fps()
                if abs(cls._active.scene_fps - current_fps) > 0.01:
                    cls._active.rescale_to_fps(current_fps)
            else:
                cls._retire_active(cls())
                cls._active._restore_user_prefs()
        # The active store follows the DCC's own undo and redo -- whichever
        # panel is open, or none (see follow_native_step).
        cls._install_native_undo_sync()
        return cls._active

    @classmethod
    def set_active(cls, store: "ShotStore") -> None:
        """Replace the active store instance (which follows the DCC's undo
        from then on, as :meth:`active`'s does)."""
        cls._retire_active(store)
        cls._install_native_undo_sync()

    @classmethod
    def _retire_active(cls, successor: Optional["ShotStore"] = None) -> None:
        """Make *successor* the active store (``None``: none).  The store it
        replaces writes nothing from then on (:meth:`save`): a write it queued
        before (Maya flushes on idle) lands in whatever record the backend
        reaches by then -- the next scene's, when a scene was opened."""
        replaced = cls._active
        if replaced is not None and replaced is not successor:
            replaced._replaced = True
        if successor is not None:
            successor._replaced = False
        cls._active = successor

    @classmethod
    def clear_active(cls) -> None:
        """Reset the active store and persistence backend, and stop following
        the DCC's undo (:meth:`active` subscribes again)."""
        cls._retire_active()
        cls._remove_native_undo_sync()
        if cls._persistence is not None:
            cls._remove_backend_callbacks(cls._persistence)
            cls._persistence = None

    # ---- invalidation listeners (class-level) ----------------------------

    @classmethod
    def add_invalidation_listener(
        cls, callback: Callable[["StoreInvalidated"], None]
    ) -> None:
        """Register a callback fired when the active store is discarded.

        Unlike instance-level :meth:`add_listener`, these survive across
        store instances — useful for UI controllers that need to rebind
        after a scene change.
        """
        if callback not in cls._invalidation_listeners:
            cls._invalidation_listeners.append(callback)

    @classmethod
    def remove_invalidation_listener(
        cls, callback: Callable[["StoreInvalidated"], None]
    ) -> None:
        """Remove a previously registered invalidation listener."""
        try:
            cls._invalidation_listeners.remove(callback)
        except ValueError:
            pass

    @classmethod
    def watch_settings(cls, callback: Callable[[], None]) -> Callable[[], None]:
        """Call *callback* whenever the active store's settings change -- and
        when the active store itself is replaced (a scene opened) -- until the
        returned function is called.

        What a panel showing a store setting (the effect recipe, the fit mode)
        needs, once: a listener on the active store for :class:`SettingsChanged`
        and :class:`BatchComplete`, moved to the next store when the scene
        changes. ``callback`` takes no arguments; it re-reads what it shows.

        Returns:
            ``unsubscribe()`` -- call it when the panel goes away (the
            invalidation registry is class-level and holds the callback).
        """
        state: Dict[str, Any] = {"store": None}

        def on_event(event: StoreEvent) -> None:
            if isinstance(event, (SettingsChanged, BatchComplete)):
                callback()

        def detach() -> None:
            if state["store"] is not None:
                state["store"].remove_listener(on_event)
                state["store"] = None

        def attach() -> None:
            try:
                store = cls.active()
            except Exception:
                return
            store.add_listener(on_event)
            state["store"] = store

        def on_invalidated(_event: StoreInvalidated) -> None:
            detach()
            attach()
            callback()

        attach()
        cls.add_invalidation_listener(on_invalidated)

        def unsubscribe() -> None:
            cls.remove_invalidation_listener(on_invalidated)
            detach()

        return unsubscribe

    @classmethod
    def invalidate(cls) -> None:
        """Drop the active store (the scene changed) and fire the invalidation listeners.

        The backend keeps its subscriptions; the next :meth:`active` reloads
        from it.  This is what a scene-persistence adapter calls from its
        scene-opened job — the same entry point ``KeyStash`` exposes, so one
        adapter can serve either store.
        """
        cls._retire_active()
        cls._notify_invalidated()

    @classmethod
    def flush_pending(cls) -> None:
        """Store what the active store holds but has not written yet.

        A DCC host coalesces the writes (Maya's on idle), so the scene record
        can be an edit behind the live store.  A crossing reads the record
        (the owner hook ``SceneStoreBase`` calls first), and so does any
        caller that must see the store as the user does.
        """
        if cls._active is not None:
            cls._active._flush_dirty()

    @classmethod
    def _notify_invalidated(cls) -> None:
        """Fire all invalidation listeners (a copy: one that unsubscribes as
        it reacts costs the next none)."""
        event = StoreInvalidated()
        for cb in list(cls._invalidation_listeners):
            try:
                cb(event)
            except Exception:
                _log.warning("shot store invalidation listener failed", exc_info=True)

    # ---- cross-scene user preferences ------------------------------------

    @classmethod
    def _prefs_path(cls):
        """Cross-scene prefs JSON location — pythontk's user-config root by default
        (zero-dep, no Qt/QSettings), or ``_prefs_dir_override`` when set (tests)."""
        from pathlib import Path

        if cls._prefs_dir_override is not None:
            return Path(cls._prefs_dir_override) / "shots_prefs.json"
        from pythontk.core_utils.user_config import UserConfig

        return UserConfig.user_config_root() / "shots" / "prefs.json"

    def _restore_user_prefs(self) -> None:
        """Apply detection preferences from the cross-scene prefs file.

        Called when a fresh store is created (no per-scene persistence) so that
        ``detection_mode`` etc. survive scene changes.  An unreadable file
        changes nothing, and ``UserConfig.load_file`` says so.  With no file,
        the prefs a host kept before it existed (:meth:`ShotsHost.legacy_prefs`:
        Maya's QSettings) are applied the same way and written through, so that
        read runs once — pythontk stays zero-dep.
        """
        from pythontk.core_utils.user_config import UserConfig

        try:
            path = self._prefs_path()
            absent = not path.exists()
        except Exception:
            return
        if absent:
            legacy = self.host.legacy_prefs()
            if legacy is not None:
                self._apply_prefs(legacy)
                self.save_user_prefs()
            return
        self._apply_prefs(UserConfig.load_file(path))

    def _apply_prefs(self, data: Dict[str, Any]) -> None:
        """Take each readable value of a prefs document (the file's keys);
        anything else keeps the store's own."""
        dm = data.get("detection_mode")
        if isinstance(dm, str) and dm in self.DETECTION_MODES:
            self.detection_mode = dm
        if data.get("select_on_load"):
            self.select_on_load = True
        dt = data.get("detection_threshold")
        if dt is not None:
            try:
                self.detection_threshold = float(dt)
            except (TypeError, ValueError):
                pass
        fm = data.get("fit_mode")
        if isinstance(fm, str) and fm in self.FIT_MODES:
            self.fit_mode = fm
        isl = data.get("initial_shot_length")
        if isl is not None:
            try:
                self.initial_shot_length = float(isl)
            except (TypeError, ValueError):
                pass
        if "snap_whole_frames" in data:
            self.snap_whole_frames = bool(data.get("snap_whole_frames"))

    def save_user_prefs(self) -> None:
        """Persist detection preferences to the cross-scene prefs file (zero-dep JSON).

        Called by the panel that changes a preference, never by :meth:`save`.
        Atomic (``UserConfig.save_file``): the whole file is rewritten, and a
        plain ``write_text`` cut off mid-write left a truncated file the reader
        discards -- the preferences with it.
        """
        from pythontk.core_utils.user_config import UserConfig

        try:
            UserConfig.save_file(
                self._prefs_path(),
                {
                    "detection_mode": self.detection_mode,
                    "select_on_load": self.select_on_load,
                    "detection_threshold": self.detection_threshold,
                    "fit_mode": self.fit_mode,
                    "initial_shot_length": self.initial_shot_length,
                    "snap_whole_frames": self.snap_whole_frames,
                },
            )
        except Exception:
            _log.warning("shot store: preferences not saved", exc_info=True)

    # ---- frame snapping --------------------------------------------------

    def snap(self, frame: float, direction: str = "nearest") -> float:
        """Return *frame* on a whole frame when snapping is on.

        Single chokepoint for the ``snap_whole_frames`` policy.  Call at
        any site that writes a frame value to a shot, keyframe, or
        timeline range to guarantee the in-memory model stays valid.

        Parameters:
            frame: The frame to snap.
            direction: ``"nearest"`` (the default) rounds.  ``"down"`` /
                ``"up"`` floor / ceil, for a bound that must ENCLOSE content
                -- a start snaps down, an end up.  Rounded, a start could land
                up to half a frame past a shot's first key (a retime leaves
                keys on fractional frames: 984.556 -> 985), putting that key
                in the span the bound gave up and in the neighbor's envelope
                from the next edit on.

        Returns:
            The snapped frame, or *frame* unchanged when snapping is off.

        Raises:
            ValueError: *direction* is none of the three (a typo would
                otherwise round silently).
        """
        if direction not in ("nearest", "down", "up"):
            raise ValueError(
                f"snap direction must be 'nearest', 'down' or 'up', not {direction!r}"
            )
        if not self.snap_whole_frames:
            return float(frame)
        if direction == "down":
            return float(math.floor(frame + 1e-6))
        if direction == "up":
            return float(math.ceil(frame - 1e-6))
        return float(round(frame))

    def enclosing_bounds(
        self,
        shot_id: int,
        lo: float,
        hi: float,
        seam_keyed: Optional[Callable[[float], bool]] = None,
    ) -> Tuple[float, float]:
        """The bounds *shot_id* takes so content landing on ``[lo, hi]`` sits
        INSIDE it -- the grow a key or clip dragged past a bound asks for.

        Outward to whole frames (:meth:`snap`: a start down, an end up) and
        never shrinking. And never onto a contiguous seam: two shots that touch
        share ONE sample, the preceding shot's, so content landing on the frame
        the grown bound shares with a touching neighbor would take that
        neighbor's opening pose (measured 2026-09-23: A [0,50], B [50,100],
        A's key dragged to 60 -- B opened on A's pose and its own slipped a
        frame). The bound goes one frame past such a landing instead
        (maintainer decision, 2026-09-23): the shots still touch, and the
        neighbor keeps its pose. Upstream mirrors it.

        Parameters:
            shot_id: The shot that grows.
            lo, hi: Where the moved content lands, earliest and latest.
            seam_keyed: Whether the moving content holds a key ON a seam
                frame (called with the frame) -- the shared sample a landing
                would take. With none there nothing is displaced, and a step
                would only shift the neighbor a frame for no pose. ``None``
                assumes a key: the side that never loses a pose.

        Returns:
            ``(start, end)`` for the shot; its current bounds when the content
            already fits. An unknown *shot_id* returns ``(lo, hi)`` snapped.
        """
        eps = 1e-6
        shot = self.shot_by_id(shot_id)
        start, end = self.snap(lo, "down"), self.snap(hi, "up")
        if shot is None:
            return start, end
        start, end = min(shot.start, start), max(shot.end, end)
        ordered = self.sorted_shots()
        index = next(i for i, s in enumerate(ordered) if s.shot_id == shot_id)
        before = ordered[index - 1] if index > 0 else None
        after = ordered[index + 1] if index + 1 < len(ordered) else None
        keyed = seam_keyed or (lambda _frame: True)
        if after is not None and abs(after.start - shot.end) <= eps:
            if abs(hi - end) <= eps and keyed(shot.end):
                end += 1.0
        if before is not None and abs(shot.start - before.end) <= eps:
            if abs(lo - start) <= eps and keyed(shot.start):
                start -= 1.0
        return start, end

    # ---- derived queries --------------------------------------------------

    def compute_gap(self) -> float:
        """Derive the predominant inter-shot gap from current shot positions.

        Returns the median gap between consecutive shots (rounded to the
        nearest integer).  When fewer than two shots exist the current
        ``self.gap`` value is returned unchanged.
        """
        shots = self.sorted_shots()
        if len(shots) < 2:
            return self.gap
        gaps = [
            max(0, round(shots[i + 1].start - shots[i].end))
            for i in range(len(shots) - 1)
        ]
        gaps.sort()
        mid = len(gaps) // 2
        median = gaps[mid] if len(gaps) % 2 else round((gaps[mid - 1] + gaps[mid]) / 2)
        return float(median)

    # ---- CRUD ------------------------------------------------------------

    def sorted_shots(self) -> List[ShotBlock]:
        """Return shots ordered by start time."""
        return sorted(self.shots, key=lambda s: s.start)

    def shot_by_id(self, shot_id: int) -> Optional[ShotBlock]:
        for s in self.shots:
            if s.shot_id == shot_id:
                return s
        return None

    def shot_by_name(self, name: str) -> Optional[ShotBlock]:
        """Return the first shot whose name matches *name*, or ``None``."""
        for s in self.shots:
            if s.name == name:
                return s
        return None

    # ---- names -----------------------------------------------------------

    def name_error(self, name: Any, shot_id: Optional[int] = None) -> Optional[str]:
        """Why *name* cannot name a shot in this store, or ``None`` when it can.

        A shot's name is its clip name on every carrier, so it has to be
        written as it will arrive: non-empty, :attr:`NAME_PATTERN` only, and
        unique among the other shots IGNORING CASE -- an engine joins a shot to
        its take's clips ignoring case (its shots importer), so
        ``Intro`` and ``intro`` would be one take there.  :meth:`define_shot` and
        :meth:`update_shot` refuse what this refuses; a UI asks it first to
        say why.

        Parameters:
            name: The candidate name.
            shot_id: The shot being renamed, whose own name is no collision.

        Returns:
            A sentence for the user, or ``None``.
        """
        if not isinstance(name, str) or not name:
            return "A shot needs a name."
        illegal = StrUtils.name_error(
            name,
            subject="shot names",
            reason="because the name is the exported clip name",
        )
        if illegal:
            return illegal
        key = self._clip_key(name)
        for shot in self.shots:
            if shot.shot_id == shot_id or self._clip_key(shot.name) != key:
                continue
            spelled = self._sanitize_clip_name(shot.name)
            other = repr(shot.name)
            if spelled != shot.name:  # a legacy name, respelled on export
                other += f" (exported as {spelled!r})"
            return (
                f"{name!r}: another shot is named {other} -- clip names must "
                "differ by more than case."
            )
        # A take is a clip too: another shot's take of the name is the same collision.
        for shot in self.shots:
            if shot.shot_id == shot_id:
                continue  # its own take may carry its name (a step with one take)
            for take in self.take_records(shot) or ():
                if self._clip_key(take["name"]) == key:
                    return (
                        f"{name!r}: a take of shot {shot.name!r} is named "
                        f"{take['name']!r} -- clip names must differ by more than case."
                    )
        # Legacy case twins export de-duplicated (``Intro`` / ``intro`` ship as
        # ``Intro`` / ``intro_1``), so a name can also collide with a SUFFIXED
        # clip no shot is named.
        others = [s for s in self.sorted_shots() if s.shot_id != shot_id]
        for clip, _start, _end in self.resolve_clip_specs(others):
            if clip.casefold() == name.casefold():
                return (
                    f"{name!r}: another shot already exports as {clip!r} -- "
                    "clip names must differ by more than case."
                )
        return None

    @staticmethod
    def unique_among(
        name: str, taken: Iterable[str], first: Optional[int] = None
    ) -> str:
        """*name* in its clip spelling, or the first ``name_<n>`` that collides
        with nothing in *taken* -- compared as :meth:`name_error` compares, by
        clip spelling ignoring case.

        The spelling comes first, so the result is always a legal name: a
        legacy one (``"Shot 1"``, from a merged store or a split tail) becomes
        ``Shot_1``, never ``Shot 1_2``.

        Parameters:
            name: The wanted name.
            taken: Names already in use.
            first: Number from ``name_<first>`` even when *name* itself is
                free (the ``Shot_<n>`` defaults).  ``None`` keeps *name* when
                free and otherwise numbers from 2.

        Returns:
            A name :attr:`NAME_PATTERN` accepts that collides with nothing in
            *taken*.
        """
        name = _ShotStoreInternal._sanitize_clip_name(name)
        key = _ShotStoreInternal._clip_key
        used = {key(t) for t in taken}
        if first is None:
            if key(name) not in used:
                return name
            n = 2
        else:
            n = int(first)
        while key(f"{name}_{n}") in used:
            n += 1
        return f"{name}_{n}"

    def unique_name(self, base: str = "Shot", first: Optional[int] = None) -> str:
        """A name :meth:`name_error` accepts, derived from *base* by
        :meth:`unique_among` against this store's clip names: every shot's,
        and every take's (a take is a clip too, :attr:`TAKES`).

        Returns:
            The derived name.
        """
        taken = [s.name for s in self.shots]
        taken += [t["name"] for s in self.shots for t in self.take_records(s) or ()]
        return self.unique_among(base, taken, first)

    def default_name(self, wanted: Optional[str] = None) -> str:
        """*wanted* when :meth:`name_error` accepts it, else the store's next
        free default ``Shot_<n>``.

        For a name a TOOL proposes rather than the user types: detection
        numbers its candidates from 1, and a store that already has shots may
        hold those numbers -- the new shot is ``Shot_3``, not ``Shot_1_2``.

        Returns:
            A name this store accepts.
        """
        if wanted and self.name_error(wanted) is None:
            return wanted
        return self.unique_name("Shot", first=1)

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
        """Create a new shot and add it to the store.

        Parameters:
            name: The shot's name, which is also its exported clip name --
                see :meth:`name_error` (:meth:`unique_name` derives one).
            start: First frame.
            end: Last frame.
            objects: Transform node names.  ``None`` → empty list.
            metadata: Arbitrary key/value pairs.
            locked: Mark this shot as user-finalized.

        Returns:
            The newly created :class:`ShotBlock`.

        Raises:
            ValueError: *name* is not one the carriers write verbatim, or
                another shot already has it (:meth:`name_error` says which).
        """
        self._check_name(name)
        if objects is None:
            objects = []
        else:
            # Preserve the caller's name form (short or long).  Live path
            # reconciliation is a DCC concern handled by subclasses.
            objects = list(objects)
        new_id = max((s.shot_id for s in self.shots), default=-1) + 1
        block = ShotBlock(
            shot_id=new_id,
            name=name,
            start=self.snap(start),
            end=self.snap(end),
            objects=sorted(set(objects)),
            metadata=dict(metadata) if metadata else {},
            locked=locked,
            description=description,
        )
        self.shots.append(block)
        self._rekey_gap_locks()
        self._notify(ShotDefined(shot=block))
        self.mark_dirty()
        return block

    def update_shot(
        self,
        shot_id: int,
        *,
        start: Optional[float] = None,
        end: Optional[float] = None,
        name: Optional[str] = None,
        objects: Optional[List[str]] = None,
        description: Optional[str] = None,
        locked: Optional[bool] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[ShotBlock]:
        """Update fields on an existing shot.  Returns the shot, or ``None``.

        Raises:
            ValueError: A new *name* that :meth:`name_error` refuses.  Checked
                before any field changes, so a refused rename edits nothing.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            return None
        if name is not None and name != shot.name:
            self._check_name(name, shot_id)
        was = (shot.start, shot.end)
        if start is not None:
            shot.start = self.snap(start)
        if end is not None:
            shot.end = self.snap(end)
        # Guard against inverted bounds (e.g. an end spinner typed below
        # the shot's start): clamp to a zero-duration shot at the edited
        # edge — downstream envelope/respace math assumes start <= end.
        if shot.end < shot.start:
            if start is not None and end is None:
                shot.start = shot.end
            else:
                shot.end = shot.start
        if name is not None:
            shot.name = name
        if objects is not None:
            # Keep the caller's name form; lazy reconciliation handles renames.
            shot.objects = sorted(set(objects))
        if description is not None:
            shot.description = description
        if locked is not None:
            shot.locked = locked
        if metadata is not None:
            shot.metadata = dict(metadata)
        if (shot.start, shot.end) != was:
            # A bounds write moves no key, so the takes keep their frames (a
            # move of the shot with its content is the sequencer's, which
            # writes the bounds itself and lets them ride).
            self.rebase_takes(shot, *was)
        if objects is not None:
            self._prune_system_members(shot)
        self._notify(ShotUpdated(shot=shot))
        self.mark_dirty()
        return shot

    #: Shot metadata naming the members the shot system added on its own
    #: (:meth:`add_system_members`), by :meth:`member_key`: an empty shot's
    #: members filled in when the sequencer shows it, an object keyed in the
    #: active shot.  A tool comparing a shot's members with what it made -- the
    #: manifest's ``edited_by_hand`` -- reads past them: a member a hand added
    #: or removed is an edit, one the system filled in is not.
    SYSTEM_MEMBERS = "system_members"

    def add_system_members(self, shot_id: int, names: Iterable[str]) -> List[str]:
        """Add *names* to a shot's members as the shot system's own additions
        (:attr:`SYSTEM_MEMBERS`), keeping every member it has -- one the scene
        no longer resolves too (inert; reconciliation re-points, never drops).

        Parameters:
            shot_id: The shot to add to.
            names: The members to add; ones already members are skipped.

        Returns:
            The names added, sorted (none: nothing changed, no event).
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            return []
        added = sorted({str(n) for n in names} - set(shot.objects))
        if not added:
            return []
        meta = dict(shot.metadata or {})
        tagged = set(meta.get(self.SYSTEM_MEMBERS) or ())
        meta[self.SYSTEM_MEMBERS] = sorted(tagged | {self.member_key(n) for n in added})
        self.update_shot(shot_id, objects=list(shot.objects) + added, metadata=meta)
        return added

    #: Shot metadata of a scene that came over from another application:
    #: ``{member: [the names of the members it stands for]}``, each as the hand-off
    #: spelled it, where this application holds those only inside a node of its own
    #: (Maya's joints: the bones of one armature in Blender); under ``""``, the
    #: members nothing here holds.  ``ShotTransfer`` writes it, and turns it back
    #: into the members on the way home.
    STANDS_FOR = "stands_for"

    def _retagged(
        self, shot: ShotBlock, renames: Dict[str, str]
    ) -> Optional[Dict[str, Any]]:
        """*shot*'s metadata with its :attr:`SYSTEM_MEMBERS` and
        :attr:`STANDS_FOR` re-keyed through *renames* (``{old: new}``), or
        ``None`` where none changes: a member the system added stays the
        system's under its new name, where the prune that follows a member edit
        dropped its old key, and one that stands for others goes on doing so."""
        meta = dict(shot.metadata or {})
        tagged, stood = meta.get(self.SYSTEM_MEMBERS), meta.get(self.STANDS_FOR)
        if tagged:
            keys = {
                self.member_key(old): self.member_key(new)
                for old, new in renames.items()
                if old in shot.objects
            }
            meta[self.SYSTEM_MEMBERS] = sorted({keys.get(k, k) for k in tagged})
        if stood:
            meta[self.STANDS_FOR] = moved = {}
            for member, names in stood.items():
                moved.setdefault(renames.get(member, member), []).extend(names)
        return None if meta == (shot.metadata or {}) else meta

    def system_members(self, shot: ShotBlock) -> set:
        """The :meth:`member_key` of every member of *shot* the shot system
        added (:meth:`add_system_members`) that the shot still holds."""
        tagged = (shot.metadata or {}).get(self.SYSTEM_MEMBERS) or ()
        keys = {self.member_key(n) for n in shot.objects}
        return {k for k in tagged if k in keys}

    def _prune_system_members(self, shot: ShotBlock) -> None:
        """Drop the :attr:`SYSTEM_MEMBERS` of members *shot* no longer holds:
        one a hand removes and adds back is the hand's."""
        tagged = (shot.metadata or {}).get(self.SYSTEM_MEMBERS)
        if not tagged:
            return
        kept = sorted(self.system_members(shot))
        if kept == sorted(tagged):
            return
        meta = dict(shot.metadata)
        if kept:
            meta[self.SYSTEM_MEMBERS] = kept
        else:
            meta.pop(self.SYSTEM_MEMBERS)
        shot.metadata = meta

    def remove_shot(self, shot_id: int) -> bool:
        """Remove a shot by ID.  Returns ``True`` if found.

        Records only: the keys the system wrote for the shot stay in the
        scene, so their claims stay too, owned by no shot
        (:meth:`ShotEditLedger.disown_shot`).  Left on the id, they passed to
        the next shot :meth:`define_shot` gave it -- whose Build then deleted
        them as behaviors its doc had dropped.  A restore point holds the
        ledger as it was, so undoing the removal gives them back.  Removing
        the active shot leaves none active (:class:`ActiveShotChanged`).
        """
        for i, s in enumerate(self.shots):
            if s.shot_id == shot_id:
                self.shots.pop(i)
                self.edit_ledger.disown_shot(shot_id)
                self._rekey_gap_locks()
                self._notify(ShotRemoved(shot_id=shot_id))
                if shot_id == self._active_shot_id:
                    # An active id naming no shot is a dangling reference
                    # every reader would have to guard.
                    self.set_active_shot(None)
                self.mark_dirty()
                return True
        return False

    def _rekey_gap_locks(self) -> None:
        """Re-key the gap locks onto the current adjacency after a shot is
        added or removed.

        A lock names its gap by the two shot ids flanking it, and the pair
        went stale the moment the shots around it changed: a shot inserted
        into a locked gap left both gaps that replaced it unlocked, and a
        shot deleted from between two locked gaps took both pairs with it
        while the gap that took their place opened unlocked -- with nothing
        said either time (2026-09-07: "I locked all gaps and they
        automatically became unlocked a few operations later").

        The lock is on the GAP, and the gap is wherever the two shots'
        content now meets.  A locked pair that is still adjacent stands.
        One whose shots both exist but are no longer adjacent becomes every
        adjacent pair between them, so an inserted or split-off shot inherits
        the lock on both sides.  One that lost a shot becomes the gap its
        survivor now flanks on that side -- the gap after a surviving left
        shot, before a surviving right one -- and one that lost both is
        dropped.
        """
        if not self.locked_gaps:
            return
        ordered = self.sorted_shots()
        pos = {shot.shot_id: i for i, shot in enumerate(ordered)}
        adjacent = {(a.shot_id, b.shot_id) for a, b in zip(ordered, ordered[1:])}
        rekeyed: set = set()
        for left, right in self.locked_gaps:
            if (left, right) in adjacent:
                rekeyed.add((left, right))
                continue
            i, j = pos.get(left), pos.get(right)
            if i is not None and j is not None:
                span = range(min(i, j), max(i, j))
            elif i is not None:
                span = range(i, min(i + 1, len(ordered) - 1))
            elif j is not None:
                span = range(max(j - 1, 0), j)
            else:
                continue
            for k in span:
                rekeyed.add((ordered[k].shot_id, ordered[k + 1].shot_id))
        if rekeyed != self.locked_gaps:
            self.locked_gaps = rekeyed
            self.mark_dirty()

    def append_shot(
        self,
        name: str,
        duration: float,
        gap: float = 0,
        start_frame: Optional[float] = None,
        objects: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        locked: bool = False,
        description: str = "",
    ) -> ShotBlock:
        """Append a shot after the last existing shot, with gap-aware placement.

        Parameters:
            name: The shot's name -- its clip name on every carrier, so it
                must pass :meth:`name_error`.
            duration: Shot duration in frames.
            gap: Gap frames after the previous shot.
            start_frame: Explicit start frame.  If ``None``, computed
                from the last shot's end + *gap*.
            objects: Transform node names.
            metadata: Arbitrary key/value pairs.
            locked: Mark this shot as user-finalized.

        Returns:
            The newly created :class:`ShotBlock`.

        Raises:
            ValueError: *name* is one :meth:`name_error` refuses.
        """
        if start_frame is None:
            sorted_s = self.sorted_shots()
            start_frame = (sorted_s[-1].end + gap) if sorted_s else 0.0
        return self.define_shot(
            name=name,
            start=start_frame,
            end=start_frame + duration,
            objects=objects,
            metadata=metadata,
            locked=locked,
            description=description,
        )

    # ---- visibility ------------------------------------------------------

    def is_object_hidden(self, obj_name: str) -> bool:
        """Return True if *obj_name* is hidden in the sequencer UI."""
        return obj_name in self.hidden_objects

    def set_object_hidden(self, obj_name: str, hidden: bool = True) -> None:
        """Show or hide *obj_name* in the sequencer UI."""
        if hidden == (obj_name in self.hidden_objects):
            return
        if hidden:
            self.hidden_objects.add(obj_name)
        else:
            self.hidden_objects.discard(obj_name)
        self.mark_dirty()

    # ---- pinning ---------------------------------------------------------

    def is_object_pinned(self, obj_name: str) -> bool:
        """Return True if *obj_name* is pinned (kept even when missing)."""
        return obj_name in self.pinned_objects

    def set_object_pinned(self, obj_name: str, pinned: bool = True) -> None:
        """Pin or unpin *obj_name*.

        Pinned objects remain visible in the sequencer with a
        'missing' indicator when they no longer exist in the scene.
        Non-pinned objects are silently removed from tracks.
        """
        if pinned == (obj_name in self.pinned_objects):
            return
        if pinned:
            self.pinned_objects.add(obj_name)
        else:
            self.pinned_objects.discard(obj_name)
        self.mark_dirty()

    # ---- object removal --------------------------------------------------

    def remove_object_from_shots(self, obj_name: str) -> None:
        """Remove *obj_name* from every shot's members and from the
        :attr:`OBJECT_SETS`: a member edit like any other, so the listeners
        hear it and a system tag on it goes (:meth:`update_shot`)."""
        with self.batch_update():
            for shot in self.shots:
                if obj_name in shot.objects:
                    self.update_shot(
                        shot.shot_id, objects=[o for o in shot.objects if o != obj_name]
                    )
            for attr in self.OBJECT_SETS:
                held = getattr(self, attr)
                if obj_name in held:
                    held.discard(obj_name)
                    self.mark_dirty()

    # ---- renaming --------------------------------------------------------

    #: The store's object-name sets, re-pointed with the members they name.
    OBJECT_SETS = ("hidden_objects", "pinned_objects", "locked_objects")

    def held_names(self) -> set:
        """Every name the store holds an object by -- shot members and the
        :attr:`OBJECT_SETS` -- which is what :meth:`rename_members` re-points."""
        names = {o for shot in self.shots for o in shot.objects}
        for attr in self.OBJECT_SETS:
            names |= getattr(self, attr)
        return names

    def rename_behaviors(self, renames: Dict[str, str]) -> bool:
        """Re-point every behavior name the store holds: ``{old: new}``.

        A shot's ``behaviors`` entries, the ledger's key claims and each
        sheet's modes (:attr:`manifest_options`). In memory, as an older
        ledger is brought up to date: the next save writes today's names.

        Parameters:
            renames: ``{old name: new name}``; a name it does not list stays.

        Returns:
            ``True`` if anything was re-pointed.
        """
        changed = bool(self.edit_ledger.rename_behaviors(renames))
        for shot in self.shots:
            for entry in (shot.metadata or {}).get("behaviors") or ():
                name = entry.get("behavior") if isinstance(entry, dict) else None
                if isinstance(name, str) and name in renames:
                    entry["behavior"] = renames[name]
                    changed = True
        for record in self.manifest_options.values():
            modes = record.get("behaviors") if isinstance(record, dict) else None
            for mode, names in list(modes.items()) if isinstance(modes, dict) else ():
                renamed = [renames.get(name, name) for name in names]
                if renamed != names:
                    modes[mode] = renamed
                    changed = True
        return changed

    def rename_members(self, renames: Dict[str, str]) -> bool:
        """Re-point every name the store holds an object by: ``{old: new}``.

        Shot members and the :attr:`OBJECT_SETS` alike, so a re-pointed member
        keeps its pin (a pin left on the old name no longer keeps the member)
        and its hidden / locked state.  Two names re-pointed at one node become
        one member: a doc name a build stored while it could not resolve it,
        once the scene scan has added the node beside it, is the same object
        twice.  The host decides what each name now is -- a followed rename,
        a stale path re-resolved, a doc name now found; this applies it.

        Parameters:
            renames: ``{old name: new name}``; an entry naming itself is
                ignored.

        Returns:
            ``True`` when anything was re-pointed.
        """
        renames = {old: new for old, new in renames.items() if old != new}
        if not renames:
            return False
        changed = False
        with self.batch_update():
            for shot in self.shots:
                if not renames.keys() & set(shot.objects):
                    continue
                # update_shot sorts and de-duplicates: two names, one member.
                self.update_shot(
                    shot.shot_id,
                    objects=[renames.get(o, o) for o in shot.objects],
                    metadata=self._retagged(shot, renames),
                )
                changed = True
            for attr in self.OBJECT_SETS:
                held = getattr(self, attr)
                if renames.keys() & held:
                    setattr(self, attr, {renames.get(n, n) for n in held})
                    changed = True
            if renames.keys() & self.placed_helpers.keys():
                self.placed_helpers = {renames.get(n, n): rec for n, rec in self.placed_helpers.items()}
                changed = True
        if changed:
            self.mark_dirty()
        return changed

    # ---- serialization ---------------------------------------------------

    @staticmethod
    def _options_record(rec: Any) -> Optional[Dict[str, Any]]:
        """One ``manifest_options`` record as it is saved and read: its
        ``template`` and ``values`` where it keeps a sheet's options, its
        ``behaviors`` modes (``ManifestEdits.set_behavior_modes``) where it
        keeps those, each read tolerantly; ``None`` for no dict."""
        if not isinstance(rec, dict):
            return None
        out: Dict[str, Any] = {}
        if "template" in rec or "values" in rec:
            template = rec.get("template")
            out["template"] = template if isinstance(template, str) else None
            values = rec.get("values")
            out["values"] = dict(values) if isinstance(values, dict) else {}
        modes = rec.get("behaviors")
        if isinstance(modes, dict):
            lists = [modes.get(k, []) for k in ("key", "marker")]
            if all(isinstance(v, list) and all(isinstance(b, str) for b in v) for v in lists):
                out["behaviors"] = {"key": list(lists[0]), "marker": list(lists[1])}
        return out

    def to_dict(self) -> Dict[str, Any]:
        """Serialize shots and settings to a plain dict.  The helpers a build
        placed (:attr:`placed_helpers`) are written only where there are any:
        a scene with none saves the bytes it always did."""
        out = {
            "shots": [
                {
                    "shot_id": s.shot_id,
                    "name": s.name,
                    "start": s.start,
                    "end": s.end,
                    "objects": list(s.objects),
                    "metadata": dict(s.metadata) if s.metadata else {},
                    "locked": s.locked,
                    "description": s.description,
                }
                for s in self.sorted_shots()
            ],
            "hidden_objects": sorted(self.hidden_objects),
            "pinned_objects": sorted(self.pinned_objects),
            "markers": list(self.markers),
            "gap": self.gap,
            "detection_threshold": self.detection_threshold,
            "detection_mode": self.detection_mode,
            "initial_shot_length": self.initial_shot_length,
            "fit_mode": self.fit_mode,
            "snap_whole_frames": self.snap_whole_frames,
            "select_on_load": self.select_on_load,
            "frame_on_shot_change": self.frame_on_shot_change,
            "locked_gaps": [list(pair) for pair in sorted(self.locked_gaps)],
            "scene_fps": self.scene_fps,
            "source_csv": self.source_csv,
            "manifest_edits": dict(self.manifest_edits),
            "manifest_tags": {k: dict(v) for k, v in self.manifest_tags.items()},
            "manifest_options": {
                k: rec
                for k, rec in (
                    (k, self._options_record(v))
                    for k, v in self.manifest_options.items()
                )
                if rec is not None
            },
            "auto_publish_export": self.auto_publish_export,
            "clip_name_strategy": self.clip_name_strategy,
            "drop_stale_shots": self.drop_stale_shots,
            "shipped_metadata": sorted(self.shipped_metadata),
            "edit_ledger": self.edit_ledger.to_dict(),
            "effect_recipe": self.effect_recipe.to_record(),
            "member_ids": self._capture_member_ids(),
        }
        if self.placed_helpers:
            out["placed_helpers"] = {
                k: {"pose": list(v.get("pose") or []), "checked": bool(v.get("checked"))}
                for k, v in self.placed_helpers.items()
            }
        return out

    def stale_shots(self) -> List[ShotBlock]:
        """The shots that no longer describe anything in the scene, in order.

        A shot names the objects it animates.  One whose every member is gone
        from the scene (:meth:`_existing_objects`), and inside whose window
        nothing at all is keyed (:meth:`_keyed_windows`), holds what the scene
        USED to animate: a Save As copy whose animated objects were deleted
        keeps its source's shots verbatim (2026-09-24: a module forked from an
        18-shot assembly declared all 18 as takes, and its GLB -- nothing in
        it animated -- carried none of them).

        Both halves must hold.  A keyed shot whose members were renamed away
        keeps its keys in the window, so it is not stale.  A hold shot keys
        nothing there, so only its members say it is live -- and members are
        stored by name: a rename the store is not told about (by
        :meth:`update_shot`, as a host's own renaming pass must) leaves it
        naming nothing, and it reads as stale unless the members' lookup
        still finds them (:meth:`_existing_objects`).  A shot that names no
        members is never stale: nothing tells it from a hold.  Asking changes
        nothing: an export declares stale shots like any other unless
        :attr:`drop_stale_shots` is on (:meth:`_dropped_shot_ids`), and only
        :meth:`remove_stale_shots` -- the user's call -- takes them out of the
        store.
        """
        stale, _present = self._scene_scope()
        return [s for s in self.sorted_shots() if s.shot_id in stale]

    def remove_stale_shots(self) -> List[ShotBlock]:
        """Remove every stale shot (:meth:`stale_shots`); return what went.

        Records only.  A stale shot keys nothing in its window and names no
        object the scene holds, so there is nothing of it to cut and nothing
        moves -- where a Shot Sequencer delete cuts a shot's keys and ripples
        every later shot upstream into the space it leaves, which would retime
        the shots that ARE live.  The claims each removed shot held -- its
        bound samples and its behaviors' keys -- go with it rather than being
        disowned: they name keys the scene no longer holds, and a claim left
        behind is inherited by any key later set on that curve and frame.  The
        gap locks re-key onto the shots that remain (:meth:`remove_shot`), and
        listeners hear one batch.
        """
        stale = self.stale_shots()
        if not stale:
            return []
        ids = {s.shot_id for s in stale}
        ledger = self.edit_ledger
        with self.batch_update():
            for curve in ledger.keyed_curves():
                for time, owner, _edge in ledger.key_records(curve):
                    if owner in ids:
                        ledger.release_key(curve, time)
            for shot_id in ids:
                for curve, time in ledger.authored(owner=shot_id):
                    ledger.release_authored(curve, time)
            for shot in stale:
                self.remove_shot(shot.shot_id)
        return stale

    def empty_shots(self) -> List[ShotBlock]:
        """The shots that hold nothing, in order: nothing they name is keyed
        inside their frames -- and, for a shot that names nothing (or nothing
        the scene still holds), nothing in the scene is -- and no audio plays
        in them (:meth:`_audio_windows`).

        What the Shot Sequencer draws as an empty band (2026-10-10: "delete
        empty is leaving behind empty shots").  Naming objects used to keep a
        shot out of this scope, as a hold -- but a new shot names the objects
        keyed on its start (at a zero gap, the shot before's last frame), and
        a shot whose keys were deleted keeps its members: both held nothing
        and stayed.  A hold that keys nothing in its own frames is empty by
        this measure too; the deletes ask first, naming every shot.  A stale
        shot is empty as well (:meth:`stale_shots` is the narrower scope).

        A key ON a bound counts only where no neighbor shares the frame: at
        a zero gap it is the neighbor's as much as this shot's
        (:data:`_BOUND_TOL`).  The pure model cannot see keys
        (:meth:`_members_keyed_windows`, :meth:`_keyed_windows`), so it never
        calls a shot empty.
        """
        shots = self.sorted_shots()
        windows = []
        for i, s in enumerate(shots):
            shared_lo = i > 0 and shots[i - 1].end >= s.start - _BOUND_TOL
            shared_hi = i + 1 < len(shots) and shots[i + 1].start <= s.end + _BOUND_TOL
            lo = s.start + (_BOUND_TOL if shared_lo else -_BOUND_TOL)
            hi = s.end + (-_BOUND_TOL if shared_hi else _BOUND_TOL)
            windows.append((lo, hi) if lo <= hi else (s.start, s.end))
        named = [i for i, s in enumerate(shots) if s.objects]
        keyed: List[Optional[bool]] = [None] * len(shots)
        if named:
            answers = self._members_keyed_windows(
                [(list(shots[i].objects), windows[i]) for i in named]
            )
            for i, answer in zip(named, answers):
                keyed[i] = answer
        # Naming nothing the scene holds: the scene says.
        rest = [i for i, k in enumerate(keyed) if k is None]
        if rest:
            for i, answer in zip(rest, self._keyed_windows([windows[i] for i in rest])):
                keyed[i] = answer
        # Audio is a shot's content too (the Sequencer draws its clips), and a
        # clip can play through a shot with no key of its own inside it.
        quiet = [i for i, k in enumerate(keyed) if not k]
        if quiet:
            for i, plays in zip(
                quiet, self._audio_windows([windows[i] for i in quiet])
            ):
                keyed[i] = plays
        return [s for s, k in zip(shots, keyed) if not k]

    #: What :meth:`shots_in_scope` and :meth:`remove_shots_in_scope` take, in
    #: the order a host offers them: the narrowest first.
    DELETE_SCOPES = ("stale", "empty", "all")

    def shots_in_scope(self, scope: str) -> List[ShotBlock]:
        """The shots a delete of *scope* takes, in order.

        Parameters:
            scope: ``"stale"`` (:meth:`stale_shots`), ``"empty"``
                (:meth:`empty_shots`) or ``"all"``.

        Raises:
            ValueError: *scope* is none of :attr:`DELETE_SCOPES`.
        """
        if scope == "stale":
            return self.stale_shots()
        if scope == "empty":
            return self.empty_shots()
        if scope == "all":
            return self.sorted_shots()
        raise ValueError(
            f"shot delete scope {scope!r} is not one of {self.DELETE_SCOPES}"
        )

    def remove_shots_in_scope(self, scope: str) -> List[ShotBlock]:
        """Remove the shots of *scope* (:meth:`shots_in_scope`); return what
        went.

        Records only, like :meth:`remove_stale_shots` (which the ``"stale"``
        scope is): no key is touched and no other shot moves.  An empty shot
        keys nothing to cut; "all" leaves every shot's animation in the scene,
        the claims it held disowned (:meth:`remove_shot`).  Listeners hear one
        batch.
        """
        if scope == "stale":
            return self.remove_stale_shots()
        doomed = self.shots_in_scope(scope)
        if doomed:
            with self.batch_update():
                for shot in doomed:
                    self.remove_shot(shot.shot_id)
        return doomed

    def _scene_scope(self) -> Tuple[set, Optional[set]]:
        """``(stale shot ids, members the scene still holds)`` -- each hook
        asked once, for :meth:`stale_shots` and the export view it scopes.

        ``None`` for the members means "keep them all".  A hook that raises
        leaves the export as it was before the check -- nothing stale, every
        member kept -- and says so: the check must never cost the shot record,
        or the stale one on the carrier ships in its place.
        """
        listed = [s for s in self.shots if s.objects]
        if not listed:
            return set(), None
        try:
            present = self._existing_objects({o for s in listed for o in s.objects})
            orphaned = [s for s in listed if not any(o in present for o in s.objects)]
            keyed = (
                self._keyed_windows([(s.start, s.end) for s in orphaned])
                if orphaned
                else []
            )
        except Exception:  # a DCC lookup; the record must still be produced
            _log.warning(
                "Shots: could not check the shots against the scene; every shot "
                "is declared as held.",
                exc_info=True,
            )
            return set(), None
        return {s.shot_id for s, k in zip(orphaned, keyed) if not k}, present

    def _dropped_shot_ids(self) -> set:
        """The shot ids an export leaves out: the stale ones when
        :attr:`drop_stale_shots` is on, else none -- the one rule
        :meth:`export_records` and :meth:`declared_range` share, so the take
        list and the range it spans cannot disagree."""
        return self._scene_scope()[0] if self.drop_stale_shots else set()

    @staticmethod
    def _stale_note(stale: List[ShotBlock], dropped: bool) -> str:
        """One sentence naming the stale shots an export left out
        (*dropped*) or shipped."""
        named = [f"{s.name} ({s.start:g}-{s.end:g})" for s in stale]
        shown = ", ".join(named[:8])
        if len(named) > 8:
            shown += f" and {len(named) - 8} more"
        # The remedy is named by what it does, not where a host offers it: a
        # host links its own remedy onto the note (``ExportSnapshot.noted``).
        if dropped:
            return (
                f"{len(stale)} stale shot(s) left out of the export -- every "
                f"object they name is gone from the scene and nothing is keyed "
                f"in their frames: {shown}. Turn off ShotStore.drop_stale_shots "
                "to ship them, or remove their records "
                "(ShotStore.remove_stale_shots) -- no key or other shot moves."
            )
        return (
            f"{len(stale)} stale shot(s) exported as takes that hold still -- "
            f"every object they name is gone from the scene and nothing is "
            f"keyed in their frames: {shown}. A scene saved from another keeps "
            "that scene's shots; if these no longer apply, remove their records "
            "(ShotStore.remove_stale_shots) or leave them out of every export "
            "(ShotStore.drop_stale_shots) -- no key or other shot moves."
        )

    def to_export_view(self, strategy: str = "name") -> Dict[str, Any]:
        """Build the FBX/engine export view from the current shots.

        Returns ``{SceneRecords.SHOTS.key: {...}}``: one entry per shot -- its
        clip name (the FBX take and the ``clip`` join key, from a single
        :func:`resolve_clip_specs` pass, so they cannot drift), and its
        description and the metadata its author wrote for a reader of the
        file (:attr:`shipped_metadata`) only when it has them -- never its
        frames, which the file's take for it holds (one take per shot,
        spanning its range: :meth:`declared_takes`), its members, which no
        reader of the file reads, nor the keys the tools keep on it for
        themselves, which stay in the scene. A metadata value JSON cannot hold
        ships as its string form, warned (:meth:`_json_metadata`).

        Every shot, as the store holds it.  What an export publishes is
        :meth:`export_records`: the same, less the stale shots
        (:meth:`stale_shots`) when :attr:`drop_stale_shots` is on.
        """
        return self._export_view(strategy)

    #: Metadata key of a shot's STEP LINK: the doc step a shot split off a
    #: step's shot belongs with (``ShotSequencer.split_shot`` writes it).
    #: Non-binding -- the step's shot is the one ``metadata["step"]`` binds,
    #: and a step has one -- so the link only says where the shot belongs:
    #: the export gives it the step's section, the manifest shows it there
    #: (:meth:`step_links`).
    STEP_LINK = "step_link"

    def step_links(self) -> Dict[int, str]:
        """``{shot_id: step_id}``: the doc step each shot no step is bound to
        belongs with.  Read only -- asking writes nothing.

        A shot bound to a step (``metadata["step"]``) is that step's own and
        is not listed.  Any other shot is linked by the link the split wrote
        (:attr:`STEP_LINK`), or -- a tail split before the split wrote one --
        by its name: the split names a tail its family's next ``<step>_<n>``
        (``ShotSequencer._tail_name``), so ``<step>_<n>`` where ``<step>`` is a
        step some shot is bound to links it there, one ``_<n>`` stripped at a
        time (a tail split again by an earlier split, ``A01_2_2``, finds
        ``A01``).  Derived on every read,
        never stamped on the scene, so opening a scene changes nothing
        (maintainer 2026-10-11; a production scene's 8 tails, A01_2 ...
        E02_2, carry no link).

        Returns:
            ``{shot_id: step_id}`` for every linked shot.
        """
        shots = self.sorted_shots()
        bound = {
            str((s.metadata or {}).get("step"))
            for s in shots
            if (s.metadata or {}).get("step")
        }
        links: Dict[int, str] = {}
        for shot in shots:
            meta = shot.metadata or {}
            if meta.get("step"):
                continue
            link = meta.get(self.STEP_LINK)
            if not link:
                name = str(shot.name)
                while True:
                    head, sep, n = name.rpartition("_")
                    if not (sep and head and n.isdigit()):
                        break
                    if head in bound:
                        link = head
                        break
                    name = head
            if link:
                links[shot.shot_id] = str(link)
        return links

    def _export_view(
        self, strategy: str, leave_out: Iterable[int] = ()
    ) -> Dict[str, Any]:
        """:meth:`to_export_view`, less the shot ids in *leave_out*.

        Every shot is NAMED before any is left out: the ``sequence`` strategy
        numbers clips by position, and leaving one out first would renumber
        every clip after it. A shot ships what a clip cannot hold -- its
        description and its shipped metadata (:attr:`shipped_metadata`) --
        joined to its take by clip name; its frames are the take's.
        """
        leave_out = set(leave_out)
        sorted_s = self.sorted_shots()
        specs = ShotStore.resolve_clip_specs(sorted_s, strategy=strategy)
        # The store refuses a name the carrier would respell, so a respelling
        # here is a name held from before that rule.  Said, never silent.
        fn = CLIP_NAME_STRATEGIES.get(strategy, CLIP_NAME_STRATEGIES["name"])
        wanted = [fn(i, shot) for i, shot in enumerate(sorted_s)]
        respelled = [
            f"{want!r} -> {clip!r}"
            for want, (clip, _s, _e), shot in zip(wanted, specs, sorted_s)
            if clip != want and shot.shot_id not in leave_out and ShotStore.takes_of(shot) is None
        ]
        if respelled:
            _log.warning(
                "Exporting %d shot name(s) as different clip names: %s. Rename "
                "the shot(s) (%s, unique ignoring case) to ship the names shown.",
                len(respelled),
                ", ".join(respelled),
                self.NAME_RULE,
            )
        shots_meta = []
        # One entry a take (a shot that declares none is its own): each ships
        # its shot's words, joined by its clip.
        for clip, _start, _end, shot in ShotStore.resolve_take_specs(sorted_s, strategy=strategy):
            if shot.shot_id in leave_out:
                continue
            entry: Dict[str, Any] = {"clip": clip}
            if shot.description:
                entry["description"] = shot.description
            metadata = self._json_metadata(shot, self.shipped_metadata)
            if metadata:
                entry["metadata"] = metadata
            shots_meta.append(entry)
        return {
            SceneRecords.SHOTS.key: {
                "version": SceneRecords.SHOTS.version,
                "shots": shots_meta,
                # The scene's rate, the one its takes are cut at: for a reader
                # of a format that holds none (a GLB carries this record as it
                # stands); the FBX states its own, and the two agree.
                "fps": round(float(self._scene_fps()), 6),
            },
        }

    def set_shipped_metadata(self, keys: Iterable[str]) -> bool:
        """Make *keys* the metadata keys an export ships (:attr:`shipped_metadata`).

        What the tool that authors a shot's metadata for a reader of the file
        calls -- the Shot Manifest's Build, with the keys it writes from the
        sheet -- so the record carries those and the tools' own bookkeeping
        stays in the scene.

        Returns:
            Whether the store changed (it is then marked dirty).
        """
        keys = frozenset(str(k) for k in keys)
        if keys == self.shipped_metadata:
            return False
        self.shipped_metadata = keys
        self.mark_dirty()
        return True

    @staticmethod
    def _json_metadata(shot: "ShotBlock", keys: Iterable[str]) -> Dict[str, Any]:
        """*shot*'s metadata as the record ships it: its *keys*, as JSON.

        Only *keys* ship (:attr:`shipped_metadata`): the rest is the tools'
        bookkeeping, kept in the scene's own record.  The dict is the
        scene's, so a value JSON cannot hold (a set, a path, an object) is
        shipped as its string form -- the stored record's own rule
        (``RecordSpec.encode``) -- and warned, naming the shot and the key,
        rather than left to the encoder unsaid. A tuple ships as a list, as
        JSON spells one. An entry's machine path (:attr:`AUTHORING_ONLY_KEYS`)
        never ships.
        """
        keys = set(keys)
        metadata = {k: v for k, v in (shot.metadata or {}).items() if k in keys}
        if not metadata:
            return {}
        odd: List[str] = []

        def spelled(value: Any) -> str:
            odd.append(type(value).__name__)
            return str(value)

        try:
            shipped = json.loads(json.dumps(metadata, default=spelled))
        except (TypeError, ValueError) as error:  # a non-string key, a cycle
            _log.warning(
                "Shot %r: its metadata is not JSON (%s) and ships without it.",
                shot.name,
                error,
            )
            return {}
        if odd:
            _log.warning(
                "Shot %r: %d metadata value(s) JSON cannot hold (%s) ship as "
                "their string form.",
                shot.name,
                len(odd),
                ", ".join(sorted(set(odd))),
            )
        return ShotStore._without_authoring_keys(shipped)

    @staticmethod
    def _without_authoring_keys(value: Any) -> Any:
        """*value* (JSON) less every :attr:`AUTHORING_ONLY_KEYS` key, at any
        depth: what the record carries of the authoring store's metadata."""
        if isinstance(value, dict):
            return {
                k: ShotStore._without_authoring_keys(v)
                for k, v in value.items()
                if k not in ShotStore.AUTHORING_ONLY_KEYS
            }
        if isinstance(value, list):
            return [ShotStore._without_authoring_keys(v) for v in value]
        return value

    def _member_ids(self, names: Iterable[str]) -> Dict[str, str]:
        """``{name: stable id}`` for each of *names* that names ONE node now
        (host hook; Maya: its node UUID).  Pure default: none -- the pure
        model has no scene to give an id."""
        return self.host.member_ids(names)

    def _capture_member_ids(self) -> Dict[str, str]:
        """:attr:`member_ids` brought up to date for :meth:`to_dict`: every
        name the store holds an object by keeps an id -- the one its node has
        now (:meth:`_member_ids`), else the one saved for it (a name a rename
        left behind: the id is what finds the node again).  Names the store
        no longer holds are dropped.  Never raises: a failing lookup keeps
        the ids saved."""
        held = self.held_names()
        ids = {name: uid for name, uid in self.member_ids.items() if name in held}
        try:
            ids.update(self._member_ids(sorted(held)))
        except Exception:  # a DCC lookup; the save must go on
            _log.debug("Shots: member ids not refreshed.", exc_info=True)
        self.member_ids = ids
        return dict(ids)

    def export_records(
        self, ctx: Optional[ExportContext] = None, strategy: Optional[str] = None
    ) -> Optional[List[Record]]:
        """This store's shot records, ready to store -- ``None`` when empty.

        The producer form of :meth:`to_export_view`: the shot record.  An
        empty store yields ``None``, which a commit turns into a CLEAR --
        deleting the last shot must not leave the previous takes riding into
        the next export.

        Every shot ships, a stale one (:meth:`stale_shots`) as a take that
        holds still, unless :attr:`drop_stale_shots` leaves the stale ones out.
        An export (*ctx*) names its stale shots either way
        (``ExportContext.note``); an authoring publish -- after every shot
        edit -- checks the scene only when it has to leave them out, and logs
        what it left. A store left with no shot yields ``None`` like an empty
        one. Every take ships whatever the export set: a shot is a span of
        time, and the frames are the file's whatever it carries.

        A store with no shot to ship still ships the scene's rate to an
        export (*ctx*, not an authoring one) whose write carries animation
        (:attr:`ExportContext.animated`, the writer's) of a scene that
        animates (:meth:`ShotsHost.has_animation`): the rate is the
        animation's, not the shots', and a GLB holds none of its own -- so
        the record is ``{version, shots: [], fps}`` (:meth:`_rate_record`).
        No animation exported, no record: a write with its animation off, or
        of a scene that animates nothing, ships none, and an authoring
        publish (no *ctx*) clears it as before: the export writes the rate
        it holds then.

        Returns:
            ``[shot record]``; ``[rate record]`` for an export of a store with
            no shot to ship in a scene that animates; else ``None``.
        """
        if not self.shots:
            return self._rate_record(ctx)
        stale = (
            self._scene_scope()[0]
            if self.drop_stale_shots or ctx is not None
            else set()
        )
        dropped = stale if self.drop_stale_shots else set()
        view = self._export_view(
            strategy or self.clip_name_strategy, leave_out=dropped
        )
        if stale:
            note = self._stale_note(
                [s for s in self.sorted_shots() if s.shot_id in stale],
                dropped=bool(dropped),
            )
            if ctx is not None:
                ctx.note(note)
            else:  # an authoring publish, after every shot edit: not a warning
                _log.info(note)
        meta = view[SceneRecords.SHOTS.key]
        if not meta["shots"]:
            return self._rate_record(ctx)
        return [SceneRecords.SHOTS.make(meta)]

    def _rate_record(self, ctx: Optional[ExportContext]) -> Optional[List[Record]]:
        """``[{version, shots: [], fps}]`` for an export (*ctx*, not an
        authoring one) whose write carries animation (:attr:`ExportContext.
        animated`; the scene decides only where the writer stated nothing) of
        a scene that animates -- the record of a scene with no shot to ship,
        stating the rate its one whole-timeline take is cut at -- else
        ``None``."""
        if ctx is None or ctx.mode == ExportContext.AUTHORING:
            return None
        if ctx.animated is False or not self.host.has_animation():
            return None
        return [
            SceneRecords.SHOTS.make(
                {
                    "version": SceneRecords.SHOTS.version,
                    "shots": [],
                    "fps": round(float(self._scene_fps()), 6),
                }
            )
        ]

    @classmethod
    def produce_export_records(
        cls, ctx: Optional[ExportContext] = None
    ) -> Optional[List[Record]]:
        """The Shots PRODUCER: the active store's records, or ``None``.

        What a DCC's export producer table names for ``SceneRecords.SHOTS``.
        ``active()`` loads the scene's store when none is live, so an empty
        scene yields ``None`` and the commit clears whatever an earlier scene
        state published -- the same "an empty store still publishes" rule
        :meth:`refresh_export_view` has always had.

        Returns:
            :meth:`export_records` of the active store, or ``None``.
        """
        store = cls.active()
        return store.export_records(ctx) if store is not None else None

    #: How many :meth:`transient_edit` brackets are open in this process --
    #: on ``ShotStore`` itself, so every subclass reads the one count.
    _transient_depth: int = 0

    @staticmethod
    @contextmanager
    def transient_edit():
        """Bracket a batch that edits the scene and puts it back -- an
        export's bake, snap and tie, a bridge send's staged proxies: none of
        its key edits is the user's, so a shot listener credits none of them
        to a shot (:meth:`in_transient_edit`).

        Measured 2026-10-05 (a host's engine-bridge send): the send's
        Action burst banked every animated object, and the Shot Sequencer's
        keying refresh added a non-member keyed in the active shot's frames
        to its members -- after the send had restored the scene.  Re-entrant;
        held while any bracket is open, released if the body raises.
        """
        ShotStore._transient_depth += 1
        try:
            yield
        finally:
            ShotStore._transient_depth = max(ShotStore._transient_depth - 1, 0)

    @staticmethod
    def in_transient_edit() -> bool:
        """Whether a :meth:`transient_edit` bracket is open: a listener that
        follows the user's key edits (a Shot Sequencer's keying refresh)
        ignores the edits made inside one."""
        return ShotStore._transient_depth > 0

    @classmethod
    def refresh_export_view(cls) -> None:
        """Republish the active store's export view.

        The canonical, no-arg pre-export refresh for the Shots system.  A no-op
        when no store is active, and — via :meth:`publish_export_view` — a
        no-op in the pure core, with no host carrier to project onto.  An
        *empty* store still publishes: the projection clears
        any previously published channels (without ever creating a carrier),
        so deleting the last shot can't leave stale takes riding into the
        next export.
        """
        store = cls.active()
        if store is not None:
            store.publish_export_view()

    #: Explicit user opt-out (``disable_auto_export``) — session-global; wins
    #: over the automatic registration that authoring a shot performs.
    _auto_export_disabled = False

    @classmethod
    def enable_auto_export(cls) -> None:
        """Opt every export this session into carrying the active store's shots.

        Registers a before-export preparer (via the :meth:`_register_export_preparer`
        hook) that republishes the export view fresh from whatever store is
        active.  Session-global and idempotent.  Call :meth:`disable_auto_export`
        to remove it.  In the pure core the preparer registration is a no-op:
        no host exporter to hook.
        """
        cls._auto_export_disabled = False
        cls._register_export_preparer()

    @classmethod
    def disable_auto_export(cls) -> None:
        """Remove the before-export preparer for the rest of the session.

        An explicit opt-out: the automatic registration performed by
        :meth:`save` respects it and won't re-install the hook.
        """
        cls._auto_export_disabled = True
        cls._unregister_export_preparer()

    @classmethod
    def _register_export_preparer(cls) -> None:
        """Opt the shot record into the any-export session hook unless the
        user explicitly opted out (host hook).

        The host's ``FbxUtils.PRODUCERS`` already names
        :meth:`produce_export_records`, so enabling the record is all a File >
        Export needs to carry fresh shots (:meth:`ShotsHost.export_producer`;
        Blender has no before-export event and the pure core no exporter, so
        theirs is a no-op).  Never blocks a save.
        """
        if cls._auto_export_disabled:
            return
        try:
            cls.running_host().export_producer(True)
        except Exception:  # hooks unavailable -- never block a save
            _log.debug("shot store: export hook not registered", exc_info=True)

    @classmethod
    def _unregister_export_preparer(cls) -> None:
        """Opt the shot record out of the session hook (host hook; pure
        default: no-op)."""
        cls.running_host().export_producer(False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ShotStore":
        """Restore from serialized data.

        Parameters:
            data: Dict with ``"shots"`` list and optional
                ``"hidden_objects"`` / ``"markers"`` keys.
        """
        shot_list = data.get("shots", [])
        hidden = data.get("hidden_objects", [])
        pinned = data.get("pinned_objects", [])
        shots = [
            ShotBlock(
                shot_id=d["shot_id"],
                name=d["name"],
                start=d["start"],
                end=d["end"],
                objects=d.get("objects", []),
                metadata=d.get("metadata", {}),
                locked=d.get("locked", False),
                description=d.get("description", ""),
            )
            for d in shot_list
        ]
        store = cls(shots)
        store.hidden_objects = set(hidden)
        store.pinned_objects = set(pinned)
        store.markers = data.get("markers", [])
        store.gap = float(data.get("gap", cls.LEGACY_GAP))
        store.detection_threshold = float(data.get("detection_threshold", 5.0))
        # Migrate legacy use_selected_keys + key_filter_mode if present
        dm = data.get("detection_mode")
        if dm is not None:
            store.detection_mode = str(dm)
        elif data.get("use_selected_keys"):
            kf = data.get("key_filter_mode", "all")
            store.detection_mode = (
                str(kf) if kf in ("all", "skip_zero", "zero_as_end") else "all"
            )
        store.select_on_load = bool(data.get("select_on_load", False))
        try:
            store.initial_shot_length = float(
                data.get("initial_shot_length", cls.DEFAULT_INITIAL_SHOT_LENGTH)
            )
        except (TypeError, ValueError):
            store.initial_shot_length = cls.DEFAULT_INITIAL_SHOT_LENGTH
        fm = data.get("fit_mode")
        store.fit_mode = str(fm) if fm in cls.FIT_MODES else cls.DEFAULT_FIT_MODE
        snap = data.get("snap_whole_frames")
        store.snap_whole_frames = (
            bool(snap) if snap is not None else cls.DEFAULT_SNAP_WHOLE_FRAMES
        )
        store.frame_on_shot_change = bool(data.get("frame_on_shot_change", True))
        store.locked_gaps = {tuple(pair) for pair in data.get("locked_gaps", [])}
        stored_fps = data.get("scene_fps")
        if stored_fps is not None:
            store.scene_fps = float(stored_fps)
        store.source_csv = str(data.get("source_csv", "") or "")
        edits = data.get("manifest_edits")
        store.manifest_edits = (
            {str(k): v for k, v in edits.items() if isinstance(v, dict)}
            if isinstance(edits, dict)
            else {}
        )
        tags = data.get("manifest_tags")
        store.manifest_tags = {
            str(source): {
                str(step): slot
                for step, slot in layer.items()
                if isinstance(slot, str) and slot
            }
            for source, layer in (tags.items() if isinstance(tags, dict) else ())
            if isinstance(layer, dict)
        }
        options = data.get("manifest_options")
        store.manifest_options = {
            str(source): rec
            for source, rec in (
                (source, cls._options_record(raw))
                for source, raw in (options.items() if isinstance(options, dict) else ())
            )
            if rec is not None
        }
        ids = data.get("member_ids")
        store.member_ids = {
            str(name): uid
            for name, uid in (ids.items() if isinstance(ids, dict) else ())
            if isinstance(uid, str) and uid
        }
        placed = data.get("placed_helpers")
        store.placed_helpers = {
            str(name): {
                "pose": [float(c) for c in rec["pose"]] if isinstance(rec.get("pose"), list) and all(
                    isinstance(c, (int, float)) for c in rec["pose"]) else [],
                "checked": bool(rec.get("checked")),
            }
            for name, rec in (placed.items() if isinstance(placed, dict) else ())
            if isinstance(rec, dict)
        }
        store.auto_publish_export = bool(data.get("auto_publish_export", False))
        strat = data.get("clip_name_strategy")
        if strat in CLIP_NAME_STRATEGIES:
            store.clip_name_strategy = str(strat)
        store.drop_stale_shots = bool(data.get("drop_stale_shots", False))
        # A scene saved before stores said what they ship (no list) ships the
        # manifest's own fields; its sheet's pass-through columns are not
        # recoverable without the sheet, and ship again from the next Build.
        # A saved list, empty included, is the store's choice, kept.
        shipped = data.get("shipped_metadata")
        store.shipped_metadata = (
            frozenset(str(k) for k in shipped)
            if isinstance(shipped, list)
            else cls.MANIFEST_FIELDS
        )
        store.edit_ledger = ShotEditLedger.from_dict(data.get("edit_ledger"))
        # Claims a removed shot left on its id (data saved before removal
        # disowned them) would pass to the next shot given that id.
        store.edit_ledger.disown_absent(shot.shot_id for shot in store.shots)
        store.effect_recipe = EffectRecipe.from_dict(data.get("effect_recipe"))
        # An older ledger format is the host's to bring up to date (Blender
        # re-keys format-1 claims by their curve's identity), in memory only.
        if store.edit_ledger.source_version < store.edit_ledger.FORMAT_VERSION:
            store.host.migrate_ledger(store)
        # A scene saved before a behavior was renamed reads under its name now.
        store.rename_behaviors(cls.BEHAVIOR_RENAMES)
        return store

    # ---- persistence convenience -----------------------------------------

    def rescale_to_fps(self, new_fps: float) -> None:
        """Scale all shot timings from the current ``scene_fps`` to *new_fps*.

        Called automatically when the scene framerate changes.  Updates
        ``scene_fps``, rescales shot boundaries and their takes, gap, markers and the edit
        ledger's claims (the keys they name moved with the clock), then
        fires a :class:`BatchComplete` so the UI repaints.

        On a host whose keys stay on their FRAMES when the rate changes
        (:attr:`ShotsHost.keys_keep_time` false: Blender), the new rate is
        recorded and nothing moves -- the shots and the ledger's claims stay
        with the keys they bound (the key stash's rule; Maya's keys keep real
        time, so its shots rescale to follow them -- either way, shots stay
        with their keys).

        A store with no shots (:meth:`is_empty`) holds no frame: the new rate
        is recorded as the one its first shots will be typed at, and nothing
        is written (a scene with no shots gets no store record).  Left at the
        old rate, those shots were saved under it, and every reopen stretched
        them by the change.
        """
        if self.is_empty():
            self.scene_fps = float(new_fps)
            return
        if not self.host.keys_keep_time:
            if abs(float(new_fps) - self.scene_fps) < 0.01:
                return
            self.scene_fps = float(new_fps)
            self.mark_dirty()
            return
        old_fps = self.scene_fps
        if not old_fps or abs(new_fps - old_fps) < 0.01:
            return
        ratio = new_fps / old_fps
        # Route through snap() so sub-frame bounds survive a time-unit
        # change when snap_whole_frames is off (bare round() quantized
        # them unconditionally).
        for shot in self.shots:
            old_start = shot.start
            shot.start = self.snap(shot.start * ratio)
            shot.end = self.snap(shot.end * ratio)
            # A take's frames are its keys', which kept their time: each is
            # scaled as the bounds are, snapped alike, from the shot's start.
            for record in self.take_records(shot) or ():
                for edge in ("start", "end"):
                    if record.get(edge) is not None:
                        record[edge] = self.snap((old_start + float(record[edge])) * ratio) - shot.start
        self.gap = round(self.gap * ratio, 2)
        for marker in self.markers:
            if "time" in marker:
                marker["time"] = self.snap(marker["time"] * ratio)
        # Never snapped: a claim follows its key, wherever the clock put it.
        self.edit_ledger.retime(ratio)
        self.scene_fps = new_fps
        self.mark_dirty()
        self._notify(BatchComplete())

    def mark_dirty(self) -> None:
        """Flag the store as needing a save.

        Inside a :meth:`batch_update` block the flush is deferred to the block
        exit.  Otherwise the flush is scheduled via :meth:`_schedule_flush`
        (immediate in the pure core; a DCC host may coalesce).
        """
        self._dirty = True
        if self._batch_depth > 0:
            return
        self._schedule_flush()

    def _flush_dirty(self) -> None:
        """Write to the persistence backend if the dirty flag is set."""
        if not self._dirty:
            return
        self.save()

    def save(self) -> None:
        """Persist via the configured backend (no-op if none set).

        Since saving shots means the user is authoring them, also installs the
        before-export preparer so any DCC export ships the current export view
        (see :meth:`enable_auto_export`).

        The cross-scene prefs file is NOT written here: a save follows every
        edit from every caller (a build, a sequencer drag, a headless script, a
        test), and writing it here copied whatever store saved last over the
        user's own preferences -- every test run reset them to defaults. The
        panel that changes a preference saves it (:meth:`save_user_prefs`).

        A store another took the place of as the active store writes nothing:
        the record the backend reaches is the next store's (a scene opened),
        and a flush it queued before (Maya's, on idle) wrote this one's shots
        over it.
        """
        if self._replaced:
            return
        if self._persistence is not None:
            self._persistence.save(self.to_dict())
        # Clear only after a successful write — clearing first would
        # silently discard the pending changes if the backend raises.
        self._dirty = False
        if self.auto_publish_export:
            try:
                self.publish_export_view()
            except Exception:  # never let export projection break a save
                _log.warning(
                    "shot store: export view not published; the save stands",
                    exc_info=True,
                )
        if self.shots:
            type(self)._register_export_preparer()

    # ---- detection convenience -------------------------------------------

    @property
    def is_detection_relevant(self) -> bool:
        """True when detection settings are actionable.

        Returns False when shots already exist in the store (detection
        settings would have no effect — shots are already defined).
        """
        return not bool(self.shots)

    @staticmethod
    def leaf_name(node) -> str:
        """Leaf name with namespace preserved: ``"|grp|ns:obj"`` -> ``"ns:obj"``.

        Pure, DCC-agnostic ``"|"``-split — the only naming primitive the shot model
        needs.  Mirrors ``mayatk.core_utils.leaf_name`` so classification behaves
        identically whether names are short (Blender / pure) or long DAG paths (Maya).
        """
        return str(node).split("|")[-1]

    @staticmethod
    def member_key(node) -> str:
        """A member's leaf with its namespace dropped (``"|set|AC:door_geo"``
        -> ``"door_geo"``): the key a member's records keep (the shot
        system's own additions, a build's record of its members) and a scene
        discovery leaves out what a shot holds by.  A doc name is compared with
        a member by :meth:`names_member`, which reads a path's tail whole.
        """
        return NodeNames.leaf(str(node))

    @staticmethod
    def member_names(members: Iterable[str]) -> Dict[str, str]:
        """``{member: its name}``: each of *members* by the name a doc writes
        it with -- its :meth:`member_key` where no other of *members* shares
        that, else the fewest trailing names of its path no other's path ends
        with (``PANEL|LATCH`` beside ``DOOR|LATCH``), each namespace-blind, as
        :meth:`names_member` reads it.  What a build records a shot's members
        by and an auto-fill names them by: two members sharing a leaf stay two.
        """
        by_leaf: Dict[str, Dict[str, List[str]]] = {}
        for m in members:
            parts = [p.rsplit(":", 1)[-1] for p in str(m).split("|") if p] or [str(m)]
            by_leaf.setdefault(parts[-1], {})[str(m)] = parts
        out: Dict[str, str] = {}
        for leaf, paths in by_leaf.items():  # only members sharing a leaf can share a tail
            for member, parts in paths.items():
                others = [p for m, p in paths.items() if m != member]
                out[member] = "|".join(NodeNames.tail(parts, others))
        return out

    @staticmethod
    def names_member(name, member, host: Optional[ShotsHost] = None) -> bool:
        """Whether the doc object *name* names *member*: a shot's member as
        stored (a long, referenced path), or a doc name a build recorded.

        The one rule the manifest's planner and Assess and the sequencer's
        classification compare by: *member*'s path ends with *name*'s, each
        name namespace-blind (``ptk.NodeNames.ends``).  So ``door_geo`` names
        ``|set|AC:door_geo``, and ``PANEL|LATCH`` names ``|rig|PANEL|LATCH``
        but not ``|rig|DOOR|LATCH``: two nodes sharing a leaf stay two.  A
        path's tail is compared with the member's lineage as its *host* reads
        it (:meth:`ShotsHost.member_lineage`; default the running host): a
        member a host keeps as a bare name (Blender's ``LATCH``) has its path
        in its parents.  A bare name is compared with the member as stored.
        """
        name = str(name)
        if "|" not in name.strip("|"):
            return NodeNames.ends(name, str(member).split("|"))
        host = host if host is not None else ShotStore.running_host()
        return NodeNames.ends(name, host.member_lineage(str(member)))

    @staticmethod
    def name_pairs(
        names: Iterable[str], members: Iterable[str], host: Optional[ShotsHost] = None
    ) -> List[Tuple[str, str]]:
        """Every ``(name, member)`` where the doc *name* names the *member*
        (:meth:`names_member`, through *host*), found through their leaves (a
        name names only a member of its :meth:`member_key`, or one whose
        lineage ends in that key), so a shot of hundreds of members is compared
        in one pass, not name by member."""
        names = [str(n) for n in names]
        members = list(members)
        lines: Dict[str, List[str]] = {}
        if any("|" in n.strip("|") for n in names):  # a path's tail reads the members' lineage
            host = host if host is not None else ShotStore.running_host()
            lines = {str(m): host.member_lineage(str(m)) for m in members}
        by_key: Dict[str, List[str]] = {}
        for member in members:
            keys = {ShotStore.member_key(member)}
            line = lines.get(str(member))
            if line:
                keys.add(ShotStore.member_key(line[-1]))
            for key in keys:
                by_key.setdefault(key, []).append(member)
        pairs = []
        for name in names:
            pathed = "|" in name.strip("|")
            for member in by_key.get(ShotStore.member_key(name), ()):
                line = lines[str(member)] if pathed else str(member).split("|")
                if NodeNames.ends(name, line):
                    pairs.append((name, member))
        return pairs

    def member_nodes(self, name: str) -> List[str]:
        """Every scene node answering to a doc object *name* (host hook).

        Several is a duplicate name the scene must fix, none a missing object.
        Pure default: the name itself; a host looks it up, namespaces included
        -- a referenced asset, ``AC:door_geo`` for ``door_geo``.
        :meth:`resolve_member` reads one hit as found, several as ambiguous.
        """
        return self.host.member_nodes(name)

    def resolve_member(self, name: str) -> Tuple[str, str]:
        """Resolve a doc object *name* to one scene node.

        Returns ``(node, reason)`` -- *reason* ``"found"`` (*node* is the
        scene's name for it), ``"missing"`` or ``"ambiguous"`` (*node* is
        *name* unchanged): several nodes answering to it (:meth:`member_nodes`)
        is a finding, never a silent pick. A node and the nodes of its name
        inside it are one object, the outermost (a group whose mesh carries
        its name), as a delivery's reader reads such a chain.
        """
        hits = self.member_nodes(name)
        outer = [h for h in hits if not any(o != h and h.startswith(o + "|") for o in hits)]
        if len(outer) == 1:
            return outer[0], "found"
        return str(name), ("ambiguous" if hits else "missing")

    # ---- takes (what a shot's step plays) ----------------------------------

    #: Shot metadata: the takes the shot holds, ``[{"name", "start", "end"}]``.
    #: A take is what one trigger plays and an export's clip: a named span
    #: inside the shot, counted from the shot's start, so it rides every move
    #: of it; one with no span is the whole shot.  Absent, the shot is its own
    #: take (a scene whose takes were cut as shots, a linear production);
    #: empty, the shot plays nothing (a step that only speaks).
    TAKES = "takes"

    @classmethod
    def take_records(cls, shot: "ShotBlock") -> Optional[List[Dict[str, Any]]]:
        """*shot*'s take records as kept (:attr:`TAKES`): ``{"name"}`` with a
        ``start`` and ``end`` counted from the shot's start where it has a
        span (one placed), none where it is the whole shot; ``None`` where it
        declares none.  Anything that is no list of named records reads as
        none declared, never as an error at export time.  The records are the
        store's own: edit them through :meth:`set_takes`."""
        kept = (shot.metadata or {}).get(cls.TAKES)
        if not isinstance(kept, list):
            return None
        return [t for t in kept if isinstance(t, dict) and isinstance(t.get("name"), str) and t["name"]]

    @classmethod
    def takes_of(cls, shot: "ShotBlock") -> Optional[List[Tuple[str, float, float]]]:
        """The takes *shot* holds, as ``(name, start, end)`` in the timeline's
        frames, in the order they run; ``None`` where it declares none (the
        shot is its own take), empty where it plays nothing.

        A take with no span is the whole shot; one reaching past the shot (its
        shot was shortened since) is cut to it, and one the shot leaves no
        frames of is none (:meth:`rebase_takes` drops it, and says so, where
        the bounds change): never a clip of no length.
        """
        records = cls.take_records(shot)
        if records is None:
            return None
        takes = []
        for record in records:
            start, end = record.get("start"), record.get("end")
            if start is None or end is None:
                takes.append((record["name"], shot.start, shot.end))
                continue
            lo = min(max(shot.start + float(start), shot.start), shot.end)
            hi = min(max(shot.start + float(end), shot.start), shot.end)
            if hi - lo > 1e-6:
                takes.append((record["name"], lo, hi))
        return sorted(takes, key=lambda take: (take[1], take[2]))

    def take_error(
        self,
        shot_id: int,
        takes: Iterable[Tuple[str, Optional[float], Optional[float]]],
    ) -> Optional[str]:
        """Why *takes* cannot be the takes of shot *shot_id*, or ``None``.

        A take is a clip: named as a shot is (:attr:`NAME_PATTERN`), unlike
        every other take and every other shot ignoring case (its own shot's
        name is its to use), and, where it has a span, inside its shot with
        some length.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            return f"No shot with id {shot_id}."
        seen: set = set()
        for name, start, end in takes:
            if not isinstance(name, str) or not name:
                return "A take needs a name."
            illegal = StrUtils.name_error(
                name, subject="take names", reason="because the name is the exported clip name"
            )
            if illegal:
                return illegal
            key = self._clip_key(name)
            if key in seen:
                return f"{name!r} is named twice in shot {shot.name!r}: a take is one clip."
            seen.add(key)
            for other in self.shots:
                if other.shot_id == shot_id:
                    continue
                if self._clip_key(other.name) == key:
                    return f"{name!r}: a shot is named {other.name!r} -- clip names must differ by more than case."
                for theirs in self.take_records(other) or ():
                    if self._clip_key(theirs["name"]) == key:
                        return (
                            f"{name!r}: a take of shot {other.name!r} is named "
                            f"{theirs['name']!r} -- clip names must differ by more than case."
                        )
            if (start is None) != (end is None):
                return f"{name!r}: give a take its start and its end, or neither (the whole shot)."
            if start is None:
                continue
            if not (shot.start - 1e-6 <= start < end <= shot.end + 1e-6):
                return (
                    f"{name!r} ({start:g}-{end:g}) is not a span inside shot "
                    f"{shot.name!r} ({shot.start:g}-{shot.end:g})."
                )
        return None

    def set_takes(
        self,
        shot_id: int,
        takes: Optional[Iterable[Tuple[str, Optional[float], Optional[float]]]],
    ) -> bool:
        """Make *takes* the takes shot *shot_id* holds (:attr:`TAKES`).

        Parameters:
            shot_id: The shot.
            takes: ``(name, start, end)`` each, in the timeline's frames; a
                take with no span (``None``, ``None``) is the whole shot.
                Empty: the shot plays nothing.  ``None``: it declares none
                again (the shot is its own take).

        Returns:
            Whether the store changed.

        Raises:
            ValueError: What :meth:`take_error` says of *takes*.
        """
        shot = self.shot_by_id(shot_id)
        if shot is None:
            raise ValueError(f"No shot with id {shot_id}.")
        meta = dict(shot.metadata or {})
        if takes is None:
            if self.TAKES not in meta:
                return False
            del meta[self.TAKES]
        else:
            takes = [tuple(take) for take in takes]
            error = self.take_error(shot_id, takes)
            if error:
                raise ValueError(error)
            records = []
            for name, start, end in takes:
                record: Dict[str, Any] = {"name": name}
                if start is not None:
                    record["start"] = self.snap(start) - shot.start
                    record["end"] = self.snap(end) - shot.start
                records.append(record)
            if meta.get(self.TAKES) == records:
                return False
            meta[self.TAKES] = records
        self.update_shot(shot_id, metadata=meta)
        return True

    def rebase_takes(self, shot: "ShotBlock", old_start: float, old_end: float, scaled: bool = False) -> List[str]:
        """Keep *shot*'s takes on their content after its bounds changed
        without its content moving with them, from ``[old_start, old_end]``.

        A take is counted from its shot's start, so a move of the whole shot
        (the sequencer's, which writes the bounds itself) needs nothing.  This
        is for the edits that do: bounds written while the keys stayed
        (:meth:`update_shot`, an edge drag: each take keeps its frames), and a
        retime (*scaled*: each take is scaled with the keys).  A take the new
        bounds cut is cut to them; one they leave no frames of is dropped and
        said, never kept as a clip of no length.

        Returns:
            The names of the takes dropped.
        """
        records = self.take_records(shot)
        if not records:
            return []
        old, new = float(old_end - old_start), float(shot.end - shot.start)
        changed = False
        dropped: List[Dict[str, Any]] = []
        for record in records:
            if record.get("start") is None or record.get("end") is None:
                continue
            start, end = float(record["start"]), float(record["end"])
            if scaled:
                ratio = new / old if old > 1e-9 else 1.0
                start, end = start * ratio, end * ratio
            else:
                shift = old_start - shot.start
                start, end = start + shift, end + shift
            start, end = min(max(start, 0.0), new), min(max(end, 0.0), new)
            if end - start <= 1e-6:
                dropped.append(record)
            elif (start, end) != (record["start"], record["end"]):
                record["start"], record["end"] = start, end
                changed = True
        names = [record["name"] for record in dropped]
        if dropped:
            meta = dict(shot.metadata)
            meta[self.TAKES] = [r for r in meta[self.TAKES] if all(r is not d for d in dropped)]
            shot.metadata = meta
            changed = True
            _log.warning(
                "Shot %r (%g-%g) holds no frames of its take(s) %s now: dropped, so no "
                "clip of no length is exported. Give the shot those frames back and set "
                "the take again.",
                shot.name,
                shot.start,
                shot.end,
                ", ".join(repr(n) for n in names),
            )
        if changed:
            self.mark_dirty()
        return names

    @classmethod
    def takes_over(cls, place: "ShotBlock", content: "ShotBlock") -> Optional[List[Dict[str, Any]]]:
        """The take records of a shot that keeps *place*'s record over
        *content*'s animation (a swap that keeps its records, a copy over a
        shot): *place*'s take names, in the order they ran, over *content*'s
        spans, in theirs.  The spans are the keys' (counted from the shot's
        start, they travel with the animation); the names are the step's.

        *content* that declares no takes is one span, the whole shot.  Where
        the names and the spans do not pair one to one, no name is given a
        span: each is the whole shot, so every frame still exports, for a
        build or a person to place -- and it is said.

        Returns:
            The records (:attr:`TAKES`); ``None`` where *place* declares none.
        """
        names = cls.take_records(place)
        if names is None:
            return None

        def run(record: Dict[str, Any]) -> Tuple[float, float]:
            start, end = record.get("start"), record.get("end")
            return (0.0, float("inf")) if start is None or end is None else (float(start), float(end))

        held = cls.take_records(content)
        spans = [run(r) for r in sorted(held, key=run)] if held is not None else [(0.0, float("inf"))]
        names = [r["name"] for r in sorted(names, key=run)]
        if len(names) != len(spans):
            if names:
                _log.warning(
                    "Shot %r: its take(s) %s do not pair with the %d span(s) of the animation "
                    "it holds now, so each is the whole shot. Place them again (set the takes, "
                    "or build the sheet).",
                    place.name,
                    ", ".join(repr(n) for n in names),
                    len(spans),
                )
            return [{"name": name} for name in names]
        return [
            {"name": name} if end == float("inf") else {"name": name, "start": start, "end": end}
            for name, (start, end) in zip(names, spans)
        ]

    @staticmethod
    def resolve_take_specs(
        shots: List["ShotBlock"], strategy: str = "name"
    ) -> List[Tuple[str, int, int, "ShotBlock"]]:
        """``[(clip, start, end, shot)]``: every take *shots* declare, in the
        given order -- a shot's own takes (:meth:`takes_of`) in the order they
        run, else the shot itself -- each named by :meth:`resolve_clip_specs`'
        rule, in one pass over them all.  A shot that plays nothing gives none.
        """
        fn = CLIP_NAME_STRATEGIES.get(strategy, CLIP_NAME_STRATEGIES["name"])
        seen: set = set()
        specs: List[Tuple[str, int, int, "ShotBlock"]] = []
        index = 0
        for shot in shots:
            takes = ShotStore.takes_of(shot)
            if takes is None:
                takes = [(shot.name, shot.start, shot.end)]
            for name, start, end in takes:
                # A strategy names a clip from what carries its name: a shot, or a take of one.
                named = shot if name == shot.name else ShotBlock(shot.shot_id, name, start, end)
                clip = _ShotStoreInternal._sanitize_clip_name(fn(index, named))
                index += 1
                if clip.casefold() in seen:
                    n = 1
                    while f"{clip}_{n}".casefold() in seen:
                        n += 1
                    clip = f"{clip}_{n}"
                seen.add(clip.casefold())
                specs.append((clip, int(round(start)), int(round(end)), shot))
        return specs

    @staticmethod
    def resolve_clip_specs(
        shots: List["ShotBlock"], strategy: str = "name"
    ) -> List[Tuple[str, int, int]]:
        """Resolve ``[(clip_name, start, end), …]`` — the single source of truth for
        clip naming.  A legal, unique name passes VERBATIM (every name the store
        accepts is one); a legacy one is respelled and de-duplicated -- ignoring
        case, as an engine joins clips -- *in the given order*, so callers pass
        ``sorted_shots()`` for deterministic, stable results.
        """
        fn = CLIP_NAME_STRATEGIES.get(strategy, CLIP_NAME_STRATEGIES["name"])
        seen: set = set()
        specs: List[Tuple[str, int, int]] = []
        for i, shot in enumerate(shots):
            clip = _ShotStoreInternal._sanitize_clip_name(fn(i, shot))
            if clip.casefold() in seen:
                n = 1
                while f"{clip}_{n}".casefold() in seen:
                    n += 1
                clip = f"{clip}_{n}"
            seen.add(clip.casefold())
            specs.append((clip, int(round(shot.start)), int(round(shot.end))))
        return specs

    @classmethod
    def declared_takes(cls, strategy: Optional[str] = None) -> List[Dict[str, Any]]:
        """The takes an export of the active store's scene splits, as
        ``{"name", "start", "end"}`` entries in timeline order -- one per shot
        the export declares, named by its clip and spanning its range.

        The one source of take ranges at export time: the record publishes no
        frames (each shot's take holds them), so the exporter's take split,
        the audio cues and the render-effect tracks are all scoped against
        this, through the same :meth:`resolve_clip_specs` pass that names the
        record's clips, and so cannot disagree with it. After the write a
        file's takes are its own (``FbxFile.take_spans``). A stale shot is a
        take unless :attr:`drop_stale_shots` leaves it out of
        :meth:`export_records` too.

        Parameters:
            strategy: A :data:`CLIP_NAME_STRATEGIES` key; ``None`` takes the
                store's own (:attr:`clip_name_strategy`), as the record does.

        Returns:
            The takes; empty when no store is active or it declares none.
        """
        store = cls.active()
        if store is None:
            return []
        dropped = store._dropped_shot_ids()
        specs = cls.resolve_take_specs(
            store.sorted_shots(), strategy=strategy or store.clip_name_strategy
        )
        return [
            {"name": name, "start": start, "end": end}
            for name, start, end, shot in specs
            if shot.shot_id not in dropped
        ]

    @classmethod
    def without_narration(
        cls,
        sounds: Iterable[Dict[str, Any]],
        ctx: ExportContext,
        named: Callable[[str], str] = str.casefold,
    ) -> List[Dict[str, Any]]:
        """*sounds* (``AudioUtils.clip_cues``' entries) less the narration: the
        clips a sheet's build placed on the active store's shots.

        A step's line plays from the sheet's own file, so a delivery carrying
        a copy would play it twice and keep the old words when the line is
        rewritten. The scene keeps its clips, which the animation is timed
        by. Both hosts' ``audio`` producers read their timeline through this.

        Parameters:
            sounds: Each ``{"sound": "<track>.<ext>", ...}``.
            ctx: The export's context, told what was left out (the note's
                ``left_out``).
            named: The host's rule from a sheet's clip name to its track's.

        Returns:
            The sounds the delivery carries, in order.
        """
        store = cls.active()
        lines = {
            named(str(entry.get("name") or ""))
            for shot in (store.shots if store is not None else ())
            for entry in (shot.metadata or {}).get("behaviors") or ()
            if isinstance(entry, dict) and entry.get("name") and shot.is_audio_entry(entry)
        }
        kept, left = [], []
        for sound in sounds:
            track = os.path.splitext(str(sound["sound"]))[0]
            (left if named(track) in lines else kept).append(sound)
        if left:
            names = ", ".join(dict.fromkeys(str(sound["sound"]) for sound in left))
            ctx.leave_out(
                SceneRecords.AUDIO, f"the narration, which plays from the sheet's files ({names})"
            )
        return kept

    @classmethod
    def declared_range(cls, strategy: str = "name") -> Optional[Tuple[int, int]]:
        """The ``(start, end)`` frames the active store's shots span, or None.

        Read through :meth:`resolve_clip_specs` rather than off ``ShotBlock``
        directly, so this range and the takes an export publishes are
        rounded by the same code and cannot disagree about a fractional
        boundary.

        The authority is the STORE, not the published ``data_export`` carrier:
        an exporter asking "what do the shots span?" is computing a number, and
        must not stamp a metadata node to find out (the carrier is a
        projection, and publishing it is a scene mutation the user may have
        deliberately switched off).  It covers the takes the export ships: a
        stale shot (:meth:`stale_shots`) is part of it unless
        :attr:`drop_stale_shots` leaves it out of :meth:`export_records` too.

        Returns:
            The union of every shot the export declares, or None when no store
            is active or it declares none -- so a caller can fall back rather
            than treat an empty scene as the range ``(0, 0)``.
        """
        store = cls.active()
        if store is None:
            return None
        dropped = store._dropped_shot_ids()
        specs = [
            spec
            for spec in cls.resolve_take_specs(store.sorted_shots(), strategy)
            if spec[3].shot_id not in dropped
        ]
        if not specs:
            return None
        return min(s for _, s, _, _ in specs), max(e for _, _, e, _ in specs)

    # ---- hand-off transfer (the manifest's ``shots`` section) ---------------
    #
    # Neither FBX nor USD has a form for a shot, so a transfer's manifest
    # (``HandoffManifest``) holds them: ``export_transfer`` writes the section every producer ships
    # (the in-process send and the pull conversion's headless DCC) and
    # ``apply_transfer`` rebuilds the store from it on every door in (the pull,
    # the receiving templates, the reference bake). The codec is
    # ``ShotTransfer``; the host only says how it names a curve and finds a key
    # (:meth:`ShotsHost.transfer`, a :class:`ShotTransferHost`).

    @classmethod
    def export_transfer(
        cls, spell: Optional[Callable[[str], str]] = None, objects=None
    ) -> Optional[Dict[str, Any]]:
        """The active store as a hand-off ``shots`` section (``None`` when
        empty, or outside a host).

        Renames are followed first (:meth:`follow_renames`): the section ships
        under the names the carrier writes, and a stale one would land its
        memberships and claims on nothing.

        Parameters:
            spell: How the carrier spells a scene name -- for FBX the host's
                default (:meth:`ShotTransferHost.spell`: Maya's short name
                with its namespace, Blender's name as is; the Maya side
                respells a Blender name through its importer's ``FBXASC``
                encoding), the sanitized prim for USD
                (``BlenderBridge._manifest_spelling``). It must be the spelling
                the manifest's other sections use, so one resolver serves all.
            objects: The exported objects (names, or objects with a
                ``name``); scopes memberships and ledger claims to what
                actually ships (``None`` = the whole scene).
        """
        # Deferred: shot_transfer imports this module.
        from pythontk.core_utils.engines.shots.shot_transfer import ShotTransfer

        host = cls.running_host()
        if not host.available():
            return None
        names = None
        if objects is not None:
            names = [
                o if isinstance(o, str) else getattr(o, "name", "") for o in objects
            ]
        store = cls.active()
        store.follow_renames()
        hooks = host.transfer()
        curve_ref = hooks.curve_refs()
        return ShotTransfer.encode(
            store.to_dict(),
            spell=spell or hooks.spell,
            curve_ref=curve_ref,
            objects=names,
            channels=hooks.channels(names),
            audio=hooks.audio(),
        )

    @classmethod
    def apply_transfer(
        cls,
        section: Dict[str, Any],
        *,
        resolve: Optional[Callable[[str], Optional[str]]] = None,
        frame_offset: float = 0.0,
        replace: bool = False,
        converted: Optional[Callable[[str], bool]] = None,
        stand_in: Optional[Callable[[str], Optional[str]]] = None,
        ctx: Any = None,
        channels: bool = True,
    ) -> Optional["ShotStore"]:
        """Rebuild the scene's shots from a hand-off ``shots`` section.

        Decodes against this scene (names through *resolve*, claims onto the
        curves now driving the imported nodes, times onto the scene's clock),
        folds the result into the scene's own store
        (:meth:`~pythontk.ShotTransfer.merge_record`: a shot-less scene adopts
        it whole, one with shots gains the incoming shots after its own, and a
        shot that arrives renamed is noted in *ctx*), persists the record and
        reloads the active store from it -- the path a scene open takes, so
        every panel rebinds as it does then. Where the scene holds no shot or
        marker and none arrives, no record is written.

        Parameters:
            section: The manifest's ``shots`` section.
            resolve: Carrier spelling -> imported node; default: the one scene
                node of that name (:meth:`ShotTransferHost.resolve`).
            frame_offset: The importer's frame shift (Blender's FBX
                ``anim_offset``; none for Maya's importers).
            replace: Discard the scene's own shots instead of merging.
            converted: ``converted(node) -> bool``: the importer put *node*
                through the Y-up / Z-up crossing, so its claims' Y and Z
                channels are exchanged (``ShotTransfer.swap_up_axis``); the
                consumers pass "is a root". Default: none was.
            stand_in: The node a member that arrived inside another is listed by
                (``ShotTransfer.decode``'s; a Maya joint's armature).
            ctx: The crossing's ``ptk.TransferContext``: gains a note per shot
                that arrives renamed and the ``shot_id`` renumbering.
            channels: Land the section's attribute keys too; ``False`` where
                they land on their own (:meth:`land_channels`, a hand-off's
                ``channels`` stage).

        Returns:
            The active store after the apply, or ``None`` outside a host.
        """
        # Deferred: shot_transfer imports this module.
        from pythontk.core_utils.engines.shots.shot_transfer import ShotTransfer

        host = cls.running_host()
        if not host.available() or not section:
            return None
        store = cls.active()
        hooks = host.transfer()
        decoded = ShotTransfer.decode(
            section,
            resolve=resolve or hooks.resolve,
            curve_key=hooks.curve_key,
            key_exists=hooks.key_exists,
            scene_fps=store._scene_fps(),
            frame_offset=frame_offset,
            converted=converted,
            stand_in=stand_in,
            write_channels=hooks.write_channels if channels else None,
            write_audio=hooks.write_audio,
        )
        merged = (
            decoded
            if replace
            else ShotTransfer.merge_record(store.to_dict(), decoded, ctx)
        )
        if not replace and not (merged.get("shots") or merged.get("markers")):
            # No shot here and none arrived (the section carried a render
            # effect's keys, landed by the decode): no empty record is written.
            return store
        if cls._persistence is None:
            cls.set_active(cls.from_dict(merged))
        else:
            cls._persistence.save(merged)
            cls.invalidate()
        return cls.active()

    @classmethod
    def land_channels(
        cls,
        section: Dict[str, Any],
        *,
        resolve: Optional[Callable[[str], Optional[str]]] = None,
        frame_offset: float = 0.0,
    ) -> int:
        """Land a hand-off ``shots`` section's attribute keys alone
        (``ShotTransfer.land_channels``), through the running host, on this
        scene's clock; returns the objects landed (0 outside a host).

        A hand-off's ``channels`` stage (``HandoffManifest.LANDING``): before
        the rig, which may read a keyed attribute (an expression driven by a
        control's "spin"), and the shots, which :meth:`transfer_in` lands
        without them.

        Parameters:
            section: The manifest's ``shots`` section.
            resolve: Carrier spelling -> imported node; default: the one scene
                node of that name (:meth:`ShotTransferHost.resolve`).
            frame_offset: The importer's frame shift (:meth:`apply_transfer`'s).
        """
        # Deferred: shot_transfer imports this module.
        from pythontk.core_utils.engines.shots.shot_transfer import ShotTransfer

        host = cls.running_host()
        if not host.available() or not section:
            return 0
        hooks = host.transfer()
        return ShotTransfer.land_channels(
            section,
            write_channels=hooks.write_channels,
            resolve=resolve or hooks.resolve,
            scene_fps=cls.active()._scene_fps(),
            frame_offset=frame_offset,
        )

    # ---- scene-record crossings (the hosts' ``DataNodes.OWNERS``) ----------

    @classmethod
    def transfer_out(cls, ctx: Any) -> Optional[Dict[str, Any]]:
        """The ``shot_store`` record's hand-off payload: :meth:`export_transfer`
        in the carrier's spelling (``ctx.rename``), scoped to what ships."""
        return cls.export_transfer(spell=ctx.rename, objects=ctx.objects)

    @classmethod
    def transfer_in(cls, payload: Dict[str, Any], ctx: Any) -> None:
        """Land a received ``shots`` section: :meth:`apply_transfer`, names
        resolved through ``ctx.rename``, with the importer's ``converted`` /
        ``frame_offset`` / ``stand_in`` adapters. Its attribute keys are not landed here: the
        importer keys them in their own stage, before its rig reads them
        (:meth:`land_channels`; ``HandoffManifest.LANDING`` "channels")."""
        cls.apply_transfer(
            payload,
            resolve=ctx.rename,
            frame_offset=float(ctx.adapter("frame_offset", 0.0) or 0.0),
            converted=ctx.adapter("converted"),
            stand_in=ctx.adapter("stand_in"),
            ctx=ctx,
            channels=False,
        )

    @classmethod
    def merge_carrier(cls, carriers, other, ctx) -> None:
        """Another scene's shots merged into the record: reload the active
        store from what the record holds now, as a scene open does."""
        if SceneRecords.SHOT_STORE in other:
            cls.invalidate()

    @classmethod
    def discard_carrier(cls, carriers, other, ctx) -> None:
        """Another scene's shots were dropped with their carrier: the same
        reload (:meth:`merge_carrier`) -- the active store may hold them, as
        a carrier the import adopted was this scene's own until then.  The
        scene-records dispatcher calls it on a discarded import; without it
        the active store kept the dropped shots."""
        cls.merge_carrier(carriers, other, ctx)


#: The host a store runs on when none is injected or registered.
_PURE_HOST = PureShotsHost()

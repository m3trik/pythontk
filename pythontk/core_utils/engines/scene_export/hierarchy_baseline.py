# !/usr/bin/python
# coding=utf-8
"""The change-detection baseline an exporter diffs a scene's hierarchy against.

ONE baseline per scene, not one per delivered file.  The set algebra lives here
so both DCC exporters run the same rule; each supplies its own storage and its
own path-normalization, which is where they legitimately differ (Maya's
``exportSelected`` ships a node's parent chain, Blender's ``use_selection``
does not).

The record is a flat path set plus a hash, stamped with the scene file that
recorded it (:meth:`HierarchyBaseline.recorded_by`): a Save As copy carries its
source's record verbatim, so the scene data alone cannot tell the copy from the
source, and a copy made into another module must not be diffed against what the
source exported.  Scoping is derived at compare time from the roots being
exported rather than stored, so nothing has to be keyed, migrated or kept in
step when an export is renamed, re-scoped or re-pointed:

- :meth:`HierarchyBaseline.compare` diffs only the part of the baseline this
  export is answerable for (:meth:`HierarchyBaseline.relevant_roots`), so
  exporting asset B never reports asset A as missing -- while a root that was
  merely MOVED stays in scope, because a wrapper group rewrites every path and
  scoping off the current roots alone would call that a clean first export.
- :meth:`HierarchyBaseline.merge` replaces only that part, so one record
  accumulates every scope the scene has exported without them overwriting each
  other.
- A scope with nothing recorded under it is NEW, not wholly "extra" -- the
  first export of an asset has nothing to be diffed against, exactly as a
  missing manifest had nothing to be diffed against before.
- :meth:`HierarchyBaseline.adopt` fills such a scope from what the deliverable
  last shipped, and only such a scope, so a record never loses one
  deliverable's history to another's.

:class:`HierarchyBaselineStore` is the storage half both DCCs share: read,
compare, roll forward and adopt the record through a host's scene store
(``STORE``, a :class:`~pythontk.core_utils.engines.scene_export.scene_store.SceneStoreBase`) and
its deliverable sidecar (``SIDECAR``).  A DCC subclass supplies those two, its
configuration: what a recorded set means on the way out is the sidecar's rule
(``SIDECAR._close``: closed under ancestors where its host ships the parent
chain).
"""

import hashlib
import json
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Eager on purpose: ``HierarchyBaselineStore.ATTR_NAME`` is a class attribute,
# read at definition time.  ``scene_records`` is stdlib-only, so this costs
# nothing and cannot cycle.
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords


class HierarchyBaseline:
    """Pure set algebra over ``|``-delimited hierarchy paths.

    Every method is a function of its arguments -- no scene, no file, no clock
    -- so a consumer can preview a diff, test one, or replay one without a DCC.
    """

    #: Record schema version, stamped into every :meth:`encode`.  A reader that
    #: does not recognize it treats the record as absent (no baseline) rather
    #: than guessing: a wrong baseline reports false structural changes, which
    #: is worse than reporting none.
    FORMAT = 1

    #: The path separator both DCCs normalize to (see ``build_clean_path_set``).
    SEPARATOR = "|"

    @classmethod
    def top_level(cls, paths: Iterable[str]) -> List[str]:
        """The shallowest paths in *paths* -- those with no ancestor also present.

        These are an export's *roots*, and therefore its scope.

        Shallowest first, then alphabetically -- the depth alone is not a total
        order, and the callers pass a SET, so ordering by depth only made the
        result depend on set iteration order. That reached the user: the diff
        report rolls missing/extra up to these roots and shows the first 20, so
        an unchanged scene could name different nodes from run to run.

        Example:
            >>> HierarchyBaseline.top_level({"a|b", "a", "c"})
            ['a', 'c']
        """
        result: List[str] = []
        for path in sorted(paths, key=lambda p: (p.count(cls.SEPARATOR), p)):
            if not any(path.startswith(root + cls.SEPARATOR) for root in result):
                result.append(path)
        return result

    @classmethod
    def in_scope(cls, paths: Iterable[str], roots: Sequence[str]) -> Set[str]:
        """The subset of *paths* at or under any of *roots*.

        Prefix matching is on a whole component (``root`` or ``root|...``), never
        a bare ``startswith``: ``assetA_grp`` must not claim ``assetA_grp_old``.
        """
        roots = list(roots)
        return {
            p
            for p in paths
            if any(p == r or p.startswith(r + cls.SEPARATOR) for r in roots)
        }

    @classmethod
    def relevant_roots(
        cls,
        baseline: Iterable[str],
        current: Iterable[str],
        roots: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """The baseline roots THIS export is answerable for.

        Scope cannot be read off the current roots alone.  Wrapping an export in
        a new group rewrites every path, so the old root lives on as an inner
        component and a roots-only test finds nothing to diff against -- which
        would report a whole scene wrapped in a group as a clean first export,
        the exact accident the check exists to catch.

        A baseline root is in play when it is at or under one of *roots* (the
        ordinary case), when a current root sits under IT (the export narrowed),
        or when its own name still appears as a component of *current* (it moved
        -- it was reparented, wrapped, or regrouped). Matching on the root's name
        rather than on its leaves is deliberate: root names are asset-group
        names and rarely collide, while leaf names (``body``, ``Mesh``) collide
        constantly and would drag an unrelated asset into scope.
        """
        baseline, current = set(baseline), set(current)
        # Nothing exporting: there is no scope to derive, and "no scope" must
        # not read as "nothing to check". An export set that collapsed to empty
        # is the loudest structural change there is, so the WHOLE baseline is in
        # play and every path it holds is reported missing.
        if not current:
            return cls.top_level(baseline)
        if roots is None:
            roots = cls.top_level(current)
        components = {c for p in current for c in p.split(cls.SEPARATOR)}
        in_play = []
        for root in cls.top_level(baseline):
            touches = any(
                root == r
                or root.startswith(r + cls.SEPARATOR)
                or r.startswith(root + cls.SEPARATOR)
                for r in roots
            )
            if touches or root.split(cls.SEPARATOR)[-1] in components:
                in_play.append(root)
        return in_play

    @classmethod
    def compare(
        cls,
        baseline: Iterable[str],
        current: Iterable[str],
        roots: Optional[Sequence[str]] = None,
    ) -> Tuple[bool, List[str], List[str], bool]:
        """Diff *current* against the part of *baseline* in the same scope.

        Parameters:
            baseline: Every path the scene has recorded, across all scopes.
            current: The paths this export ships (already closed under
                ancestors by the caller if its DCC ships them).
            roots: The current export's roots; ``None`` derives them from
                *current* (:meth:`top_level`). The scope actually diffed is
                :meth:`relevant_roots`, which is broader.

        Returns:
            (tuple) ``(match, missing, extra, is_new_scope)``. *is_new_scope* is
            True when the baseline holds nothing in scope -- there was
            nothing to diff, so *match* is True and both lists are empty.  A
            caller reports that differently from a clean diff: one says "checked
            and unchanged", the other "first time, now recorded".
        """
        baseline, current = set(baseline), set(current)
        prior = cls.in_scope(baseline, cls.relevant_roots(baseline, current, roots))
        if not prior:
            return True, [], [], True
        missing = sorted(prior - current)
        extra = sorted(current - prior)
        return (not missing and not extra), missing, extra, False

    #: How much of a diff the check lets through (the Scene Exporter's row,
    #: ``ExportProfile.HIERARCHY_CHECK_OPTIONS``). ``"strict"``: nothing -- a
    #: node missing or new fails. ``"additions"``: new nodes pass, but a node
    #: missing (gone, renamed or moved) still fails, and so does a new node with
    #: the name of one that shipped. An engine that imported the previous export
    #: holds each node by its path (a model importer's ids, a built scene's
    #: references and overrides), so a node that moved or went away breaks what
    #: was built on it; one more node breaks nothing, unless it takes a name a
    #: reader finds a shipped node by: the leaf of exactly one shipped node,
    #: still shipping (a name two shipped nodes share found neither: a tie is
    #: never guessed).
    LEVELS = ("strict", "additions")

    @classmethod
    def blocking(
        cls,
        level: str,
        missing: Iterable[str],
        extra: Iterable[str],
        current: Iterable[str],
    ) -> Tuple[List[str], List[str]]:
        """The part of a diff the check fails at *level* (:attr:`LEVELS`).

        Parameters:
            level: ``"strict"`` or ``"additions"``.
            missing: The diff's missing paths (:meth:`compare`).
            extra: Its new paths.
            current: Every path this export ships (the diff's *current*).

        Returns:
            (tuple) ``(missing, extra)`` that fail, in the order given; a new
            path not returned passed. At ``"additions"`` a new path fails when
            its leaf is the leaf of exactly one shipped node and that node
            still ships (:attr:`LEVELS`).

        Raises:
            ValueError: An unknown *level*.
        """
        if level not in cls.LEVELS:
            raise ValueError(
                f"Unknown hierarchy check level {level!r}; expected one of "
                f"{', '.join(cls.LEVELS)}."
            )
        missing, extra = list(missing), list(extra)
        if level == "strict":
            return missing, extra
        leaf = cls._leaf
        kept = set(current) - set(extra)
        still = {leaf(p) for p in kept}
        shipped = Counter(leaf(p) for p in kept | set(missing))
        return missing, [p for p in extra if leaf(p) in still and shipped[leaf(p)] == 1]

    @classmethod
    def moved(
        cls, missing: Iterable[str], extra: Iterable[str]
    ) -> List[Tuple[str, str]]:
        """``(old, new)`` for each node a diff shows moved: a missing path and
        a new path sharing a leaf no other missing or new path carries (where
        two do, which went where is a guess, and none is paired).

        Parameters:
            missing: The diff's missing paths (:meth:`compare`).
            extra: Its new paths.

        Returns:
            (list) The pairs, in *extra*'s order.
        """
        missing, extra = list(missing), list(extra)
        leaf = cls._leaf
        gone = Counter(leaf(p) for p in missing)
        new = Counter(leaf(p) for p in extra)
        old = {leaf(p): p for p in missing}
        return [
            (old[leaf(p)], p) for p in extra if gone[leaf(p)] == 1 == new[leaf(p)]
        ]

    @classmethod
    def _leaf(cls, path: str) -> str:
        """*path*'s last component: the name a reader finds a node by."""
        return path.rsplit(cls.SEPARATOR, 1)[-1]

    @classmethod
    def merge(
        cls,
        baseline: Iterable[str],
        current: Iterable[str],
        roots: Optional[Sequence[str]] = None,
    ) -> Set[str]:
        """*baseline* with this export's scope replaced by *current*.

        Only the exported scope rolls forward; every other scope the scene has
        recorded is left exactly as it was.  That is what lets one record serve
        every export a scene makes.
        """
        baseline, current = set(baseline), set(current)
        # An export that shipped NOTHING records nothing. :meth:`relevant_roots`
        # puts the whole baseline in play for an empty set -- which is right for
        # the diff (everything is missing) and catastrophic for the merge, which
        # would replace all of it with nothing and erase every scope's history.
        # Worse, the next export would then see a clean slate, hiding the very
        # collapse that just happened.
        if not current:
            return baseline
        # The SAME scope compare used, or the merge would strand paths it just
        # reported as missing.
        scope = cls.relevant_roots(baseline, current, roots)
        return (baseline - cls.in_scope(baseline, scope)) | current

    @classmethod
    def adopt(
        cls, baseline: Iterable[str], shipped: Optional[Iterable[str]]
    ) -> Optional[Set[str]]:
        """*baseline* with a deliverable's last-*shipped* hierarchy adopted,
        or ``None`` when there is nothing to adopt.

        A deliverable's record of what it last shipped (its sidecar) is the
        history of a scope the scene's own baseline may not hold: one set
        aside as another scene's, or recorded before this deliverable was
        exported from here.  Adopted per SCOPE, never all-or-nothing -- a
        scene exporting two deliverables after its baseline was set aside
        records the first one's scope at its first export, and a rule that
        adopted only into an empty baseline then refused the second one's
        history, leaving its next export nothing to diff against.

        ``None`` when *shipped* holds nothing, or when *baseline* already
        records any of its scope (:meth:`relevant_roots`, the scope
        :meth:`compare` diffs): the scene's own record is newer than what the
        deliverable last shipped, and merging the older one over it would
        resurrect paths the scene has since dropped.

        Example:
            >>> sorted(HierarchyBaseline.adopt({"a", "a|x"}, {"b", "b|y"}))
            ['a', 'a|x', 'b', 'b|y']
            >>> HierarchyBaseline.adopt({"a", "a|x"}, {"a", "a|z"}) is None
            True
        """
        shipped, baseline = set(shipped or ()), set(baseline)
        if not shipped or cls.relevant_roots(baseline, shipped):
            return None
        return baseline | shipped

    @staticmethod
    def paths_hash(paths: Iterable[str]) -> str:
        """SHA-256 over the sorted paths -- the fast-path equality check.

        Covers the paths and nothing else, so neither metadata churn nor a
        recorded diff can make an unchanged hierarchy look changed.
        """
        digest = hashlib.sha256()
        for path in sorted(paths):
            digest.update(path.encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    @classmethod
    def encode(cls, paths: Iterable[str], scene: Optional[str] = None) -> Dict:
        """The stored record for *paths*.

        Parameters:
            paths: The hierarchy paths to record.
            scene: The scene file recording it, as the DCC's scene records
                spell a file (relative to the scene's own project), ``""``
                while the scene is unsaved. ``None`` leaves the record
                unstamped. Read back by :meth:`recorded_by`; neither a path
                nor hashed, so it changes no diff.
        """
        ordered = sorted(set(paths))
        record = {
            "format": cls.FORMAT,
            "paths": ordered,
            "hash": cls.paths_hash(ordered),
            "object_count": len(ordered),
        }
        if scene is not None:
            record["scene"] = scene
        return record

    @classmethod
    def _parse(cls, record) -> Optional[Dict]:
        """*record* as a recognized record mapping, else ``None``.

        The one reading of the schema :meth:`is_record`, :meth:`decode` and
        :meth:`recorded_by` share; a JSON string is parsed first.
        """
        if isinstance(record, str):
            try:
                record = json.loads(record)
            except ValueError:
                return None
        if (
            isinstance(record, dict)
            and record.get("format") == cls.FORMAT
            and isinstance(record.get("paths"), list)
        ):
            return record
        return None

    @classmethod
    def is_record(cls, record) -> bool:
        """*record* is a recognizable baseline, even an empty one.

        Separates "no paths recorded" from "nothing readable here", which
        :meth:`decode` alone cannot: both come back as an empty set, but only
        the second means a baseline was LOST. A consumer warns about one and
        not the other.
        """
        return cls._parse(record) is not None

    @classmethod
    def decode(cls, record) -> Set[str]:
        """The path set in *record*; empty for anything unreadable.

        Tolerant by design and silent about it -- the caller decides whether an
        absent baseline is worth a word.  A JSON string is accepted so a
        consumer can hand over a raw channel value without parsing it first.
        """
        parsed = cls._parse(record)
        if parsed is None:
            return set()
        return {p for p in parsed["paths"] if isinstance(p, str)}

    @classmethod
    def recorded_by(cls, record) -> Optional[str]:
        """The scene file *record* was recorded by, as :meth:`encode` stored it.

        ``""`` for a record made while its scene was unsaved; ``None`` for one
        that names no scene -- recorded before records were stamped -- and for
        anything unreadable.  Whether that scene is the one open now is the
        DCC's question (``pythontk.FileDependencies.written_here``): a Save As
        copy holds its source's stamp, and the source is still on disk.
        """
        parsed = cls._parse(record)
        scene = parsed.get("scene") if parsed is not None else None
        return scene if isinstance(scene, str) else None


class HierarchyBaselineStore:
    """The scene-stored baseline: :class:`HierarchyBaseline`'s record, kept in a
    host scene and rolled forward export by export.

    Every method reads or writes through two host collaborators, set as class
    attributes on the DCC subclass:

    - ``STORE`` -- the host's scene store (a
      :class:`~pythontk.core_utils.engines.scene_export.scene_store.SceneStoreBase`: ``read`` /
      ``write`` string channels, ``writer_stamp`` / ``written_here``).  The
      record rides its private carrier under ``SceneRecords.HIERARCHY_BASELINE``.
    - ``SIDECAR`` -- the host's deliverable sidecar (``read_manifest`` /
      ``migrate_legacy``), which records what an export last shipped.

    The record is stamped with the scene file that wrote it, and a record whose
    writer is another scene file still on disk -- the source of a Save As copy --
    is set aside (it reads empty and is replaced, never merged, at this scene's
    first export).  Nothing here raises into its caller: a check must never
    break the scene it inspects, and a baseline that could not be recorded must
    not fail the export that produced it.
    """

    #: The host's scene store (``SceneStoreBase``); set by the DCC subclass.
    STORE = None
    #: The host's deliverable sidecar (``read_manifest`` / ``migrate_legacy``).
    SIDECAR = None
    #: Channel on the private carrier holding the record -- the key of
    #: ``SceneRecords.HIERARCHY_BASELINE``, which every read and write goes
    #: through.
    ATTR_NAME = SceneRecords.HIERARCHY_BASELINE.key

    @classmethod
    def _close(cls, paths: Set[str]) -> Set[str]:
        """What a recorded path set means on the way out: what the host's
        export ships, exactly as its sidecar compares it (``SIDECAR._close``,
        the one rule): closed under ancestors where the export writes every
        node's parent chain (Maya's ``exportSelected``, so a leaves-only record
        -- every v1 sidecar, and anything adopted from one -- describes the
        same hierarchy as a group-selected one); *paths* where it ships exactly
        the set (Blender's ``use_selection``), or with no sidecar.
        """
        return cls.SIDECAR._close(paths) if cls.SIDECAR else paths

    @classmethod
    def read(cls) -> Set[str]:
        """Every path the scene has recorded, across all scopes.

        Empty when there is no record, the channel is unreadable, the schema is
        not recognized, or the record is not this scene's own
        (:meth:`inherited_from`) -- all of which mean the same thing to a
        caller: nothing to diff against.  Passed through :meth:`_close`.
        """
        try:
            record, own = cls._record()
            paths = HierarchyBaseline.decode(record) if own else set()
            return cls._close(paths) if paths else set()
        except Exception:  # a check must never break the scene it inspects
            return set()

    @classmethod
    def inherited_from(cls) -> Optional[str]:
        """Who recorded the baseline this scene holds but does not own.

        The record's writer stamp (``STORE.writer_stamp``) when it names
        another scene file still on disk -- the source of a Save As copy --
        and ``""`` when it names no scene file at all: recorded before records
        were stamped, or while its scene was unsaved, so a copy's cannot be
        told from its source's.  ``None`` when the record is this scene's own,
        or there is no readable record.  :meth:`read` sets such a record aside.
        """
        try:
            record, own = cls._record()
            if own or not HierarchyBaseline.is_record(record):
                return None
            return HierarchyBaseline.recorded_by(record) or ""
        except Exception:  # a check must never break the scene it inspects
            return None

    @classmethod
    def _record(cls) -> Tuple[object, bool]:
        """``(record, own)``: the stored record, and whether this scene owns it
        (``STORE.written_here`` of its writer stamp)."""
        spec = SceneRecords.HIERARCHY_BASELINE
        record = spec.load(cls.STORE)
        stamp = HierarchyBaseline.recorded_by(record)
        return record, cls.STORE.written_here(stamp, in_scene=not spec.stamps_files)

    @classmethod
    def is_unreadable(cls) -> bool:
        """The channel holds something, but no baseline could be read from it.

        "No record" and "a record nothing can be read from" both leave the check
        with nothing to diff, but they are not the same event: the second means
        a baseline was LOST, and the scene should be told rather than quietly
        given a fresh one.
        """
        try:
            raw = SceneRecords.HIERARCHY_BASELINE.read_text(cls.STORE)
        except Exception:
            return False
        # is_record, not read(): a valid record that happens to hold no paths
        # decodes to an empty set exactly as a corrupt one does, and calling
        # that "unreadable" would warn about a baseline nothing had lost.
        return bool(raw) and not HierarchyBaseline.is_record(raw)

    @classmethod
    def compare(
        cls, current_paths: Set[str], roots: Optional[Sequence[str]] = None
    ) -> Tuple[bool, List[str], List[str], bool]:
        """Diff *current_paths* against the baseline, scoped to what is exporting.

        Returns ``(match, missing, extra, is_new_scope)`` -- see
        :meth:`HierarchyBaseline.compare`.
        """
        return HierarchyBaseline.compare(cls.read(), current_paths, roots)

    @classmethod
    def write(
        cls, current_paths: Set[str], roots: Optional[Sequence[str]] = None
    ) -> bool:
        """Roll the exported scope forward, leaving every other scope intact.

        Stamped with this scene (``STORE.writer_stamp``).  A record the scene
        does not own reads empty, so it is replaced rather than merged: a Save
        As copy's first export starts the copy's own record.

        Returns True when the record was written.  Never raises: a baseline the
        scene could not record must not fail the export that produced it -- the
        caller warns instead, because a silently stale baseline is what corrupts
        the NEXT run's diff.
        """
        try:
            merged = HierarchyBaseline.merge(cls.read(), current_paths, roots)
            if not merged:
                # Nothing to record. Writing an empty record would create a
                # channel that says "baseline, no paths" -- indistinguishable
                # from a real one to every reader, and pointless to keep.
                return True
            cls._save(merged)
            return True
        except Exception:
            return False

    @classmethod
    def _save(cls, paths: Set[str]) -> None:
        """Store *paths* as this scene's own record."""
        SceneRecords.HIERARCHY_BASELINE.save(
            cls.STORE,
            HierarchyBaseline.encode(paths, scene=cls.STORE.writer_stamp()),
        )

    @classmethod
    def adopt_sidecar(cls, export_path: str, *, base_stem: bool = False) -> bool:
        """Give the scene what *export_path* last shipped, where its own
        baseline holds nothing of that deliverable.

        The deliverable's sidecar records the hierarchy its last export
        shipped, whichever scene made it: the history of a scene exported
        before the baseline moved into the scene, of a version-up whose record
        is its predecessor's, and of a copy re-exporting its source's
        deliverable.  THIS deliverable's only -- every module of a production
        can export into one folder, and another deliverable's sidecar there is
        another module's history.  The sidecar is brought up to the current
        naming first (``SIDECAR.migrate_legacy``) and is NOT deleted: it
        remains the consumer-facing payload.

        Per scope (:meth:`HierarchyBaseline.adopt`): adopted beside whatever
        the record holds of other deliverables, and never over a scope the
        record already holds, where a stale sidecar would resurrect paths the
        scene has since dropped.

        Parameters:
            export_path: The deliverable being exported.
            base_stem: The Output Filename carries a version counter, so every
                version of the deliverable shares one sidecar.

        Returns:
            bool: True when a sidecar was adopted.
        """
        try:
            cls.SIDECAR.migrate_legacy(export_path, base_stem=base_stem)
            adopted = HierarchyBaseline.adopt(
                cls.read(),
                cls.SIDECAR.read_manifest(export_path, base_stem=base_stem),
            )
            if adopted is None:
                return False
            cls._save(adopted)
            return True
        except Exception:  # a check must never break the scene it inspects
            return False

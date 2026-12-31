# !/usr/bin/python
# coding=utf-8
"""One Hierarchy Sync, from the reference to the repair, with no DCC.

A session loads a reference file and holds what the host has of it, diffs the
scene against it, repairs the scene toward it and pulls from it. What it keeps, when
it loads again, what it reports and in what order it repairs are written here.
The scene is the host's: :class:`HierarchySyncSessionBase` reaches it through
:attr:`~HierarchySyncSessionBase.HOST`, a :class:`HierarchySyncHost`. A host
library's session binds its own and adds the scene calls a panel makes past the
diff (rename, reparent, delete, ...).
"""

import logging
import os
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

from pythontk.core_utils.logging_mixin import LoggingMixin

#: ``(current, total, message)``; its answer ``False`` cancels.
Progress = Callable[..., Optional[bool]]


@runtime_checkable
class HierarchySyncHost(Protocol):
    """What a Hierarchy Sync session asks of the host whose scene it compares.

    A *reference* is the host's own handle on a file (the list of nodes it read
    there, a library it linked into the scene): the session holds it and hands
    it back, and never looks inside. A *node* is whatever the host names one by.
    """

    def loggers(self) -> Sequence[Any]:
        """The loggers the host and its engines report through."""

    def load_reference(self, path: str, progress: Optional[Progress] = None) -> Any:
        """Load the file at *path*: the reference, or ``None`` on failure (logged).
        What of it is in the scene, if anything, is apart from the scene's own
        nodes and left out of every save. *progress* is told how far a load that
        takes its time is; ``pythontk.OperationCancelled`` when that cancels it."""

    def reference_nodes(self, reference: Any) -> List[Any]:
        """The nodes of *reference*, or ``[]`` once they are gone."""

    def release_reference(self, reference: Any) -> None:
        """Take what there is of *reference* out of the scene (``None``: the
        session holds none, and only what an earlier one left behind may go)."""

    def scene_nodes(self, reference: Any) -> List[Any]:
        """The scene's own nodes, those of *reference* (or ``None``) left out."""

    def compare(
        self, reference: Any, fuzzy_matching: bool, dry_run: bool, **filters: bool
    ) -> Tuple[Any, Dict[str, Any]]:
        """Diff the scene against *reference*, less what *filters* leave out
        (``filter_meshes``, ``filter_cameras``, ``filter_lights``).

        Returns:
            ``(engine, differences)``: the differences as
            :meth:`HierarchyAnalyzer.pair_differences` gives them, and the
            engine that repairs them. It has ``fuzzy_matching`` and ``dry_run``,
            and ``fix_fuzzy_renames(items, skip_animated)``,
            ``create_stubs(paths)``, ``fix_reparented(items, skip_animated)``
            and ``quarantine_extras(group, paths, skip_animated)``, each
            returning what it changed (or, dry, would)."""

    def one_undo(self, name: str, edit: Callable[[], Any]) -> Any:
        """Run *edit* as one undo step called *name* and return its answer; a
        falsy answer changed nothing, and needs no step."""

    def pull(
        self,
        reference: Any,
        targets: List[str],
        path: str,
        fuzzy_matching: bool,
        dry_run: bool,
        pull_children: bool,
        pull_mode: str,
    ) -> Tuple[List[str], Dict[str, str]]:
        """Bring *targets* from *reference*, held for the file at *path*, into
        the scene as one undo step (:meth:`HierarchySyncSessionBase.pull` has
        the options). *reference* stays as it is.

        Returns:
            ``(pulled, left)``, as :meth:`HierarchySyncSessionBase.pull` answers
            them and logs them. What goes with its parent is in neither, unless
            it was asked for and lost on the way, or its parent left out."""


class PureHierarchySyncHost:
    """The :class:`HierarchySyncHost` with no scene: it has no nodes, no
    reference loads, and an edit is only run."""

    def loggers(self) -> Sequence[Any]:
        return ()

    def load_reference(self, path: str, progress: Optional[Progress] = None) -> Any:
        return None

    def reference_nodes(self, reference: Any) -> List[Any]:
        return []

    def release_reference(self, reference: Any) -> None:
        pass

    def scene_nodes(self, reference: Any) -> List[Any]:
        return []

    def compare(
        self, reference: Any, fuzzy_matching: bool, dry_run: bool, **filters: bool
    ) -> Tuple[Any, Dict[str, Any]]:
        return None, {}

    def one_undo(self, name: str, edit: Callable[[], Any]) -> Any:
        return edit()

    def pull(
        self,
        reference: Any,
        targets: List[str],
        path: str,
        fuzzy_matching: bool,
        dry_run: bool,
        pull_children: bool,
        pull_mode: str,
    ) -> Tuple[List[str], Dict[str, str]]:
        return [], dict.fromkeys(targets, "there is no scene")


class _HeldReference(NamedTuple):
    """The reference a session holds, and the file it was loaded from."""

    path: str
    #: Its time when the load began, or ``None`` when it could not be read.
    mtime: Optional[float]
    reference: Any


class _PullReport(NamedTuple):
    """What came of a pull; true when anything was pulled."""

    pulled: List[str]
    left: Dict[str, str]

    def __bool__(self) -> bool:
        return bool(self.pulled)


class HierarchySyncSessionBase(LoggingMixin):
    """The reference held for a diff, the last analysis, and what is done with
    them; see the module docstring.

    A reference is held from the call that loaded it (a load, an analysis, a
    pull) until :meth:`release_reference`, :meth:`clear_analysis` or the load of
    another. No save writes it.

    Attributes:
        hierarchy_sync: The engine of the last analysis (``None`` before one).
        diff_result: The last analysis' differences (``None`` before one).
    """

    #: The host adapter (:class:`HierarchySyncHost`) the scene is reached through.
    HOST: HierarchySyncHost = PureHierarchySyncHost()

    def __init__(self):
        super().__init__()
        self.hierarchy_sync = None
        self.diff_result = None
        self._held: Optional[_HeldReference] = None

    @classmethod
    def loggers(cls) -> list:
        """The loggers this session's work reports through: its own, and its
        host's (a panel redirects them into its log)."""
        return [cls.logger, *cls.HOST.loggers()]

    @property
    def fuzzy_matching(self) -> bool:
        """Whether the last analysis matched names fuzzily."""
        return bool(self.hierarchy_sync and self.hierarchy_sync.fuzzy_matching)

    # ------------------------------------------------------------------ reference
    def is_loaded(self, reference_path: str) -> bool:
        """Whether *reference_path* is the reference this session holds."""
        return bool(
            reference_path
            and self._held
            and self._held.path == str(Path(reference_path).resolve())
        )

    def load_reference(
        self, reference_path: str, progress: Optional[Progress] = None
    ) -> Optional[list]:
        """Load *reference_path*, or reuse it when it is held.

        One load serves the tree and the diff. A file changed on disk, or a
        reference whose nodes are gone, is loaded again.

        Parameters:
            reference_path: The reference file.
            progress: ``(current, total, message)``, told how far a load that takes
                its time is; it cancels by answering ``False``.

        Returns:
            The reference's nodes, or ``None`` on failure.

        Raises:
            pythontk.OperationCancelled: *progress* canceled it; nothing is held.
        """
        if self.is_loaded(reference_path):
            nodes = self._held_nodes()
            if nodes:
                self.logger.debug(f"Reusing the held reference ({len(nodes)} nodes)")
                return nodes
        self.release_reference()

        self.logger.progress(f"Loading reference: {os.path.basename(reference_path)}")
        path = str(Path(reference_path).resolve())
        mtime = self._mtime(path)  # before: a save while it loads is a change
        reference = self.HOST.load_reference(reference_path, progress)
        if reference is None:
            return None
        self._held = _HeldReference(path, mtime, reference)
        return self.HOST.reference_nodes(reference)

    @staticmethod
    def _mtime(path: str) -> Optional[float]:
        """The modification time of the file at *path*, or ``None``."""
        try:
            return os.path.getmtime(path)
        except OSError:
            return None

    def _held_nodes(self) -> list:
        """The held reference's nodes, or ``[]`` when it no longer stands for
        its file."""
        mtime = self._mtime(self._held.path)
        if mtime is None or mtime != self._held.mtime:
            self.logger.notice("Reference file changed on disk, loading it again")
            return []
        return self.HOST.reference_nodes(self._held.reference)

    def _hold(self, reference_path: str) -> Any:
        """The host's handle on *reference_path*, loaded or reused, or ``None``
        when it holds nothing."""
        return self._held.reference if self.load_reference(reference_path) else None

    def release_reference(self) -> None:
        """Let go of the held reference, and of what there is of it in the scene."""
        held, self._held = self._held, None
        self.HOST.release_reference(held.reference if held else None)

    # ------------------------------------------------------------------ analysis
    def current_scene_nodes(self) -> list:
        """The scene's own nodes, the held reference's left out."""
        return self.HOST.scene_nodes(self._held.reference if self._held else None)

    def analyze(
        self,
        reference_path: str,
        fuzzy_matching: bool = True,
        dry_run: bool = True,
        filter_meshes: bool = False,
        filter_cameras: bool = False,
        filter_lights: bool = False,
    ) -> bool:
        """Diff the scene against *reference_path* (loaded or reused). An
        earlier analysis goes first, whether or not this one succeeds.

        Parameters:
            reference_path: The reference file.
            fuzzy_matching: Match renamed nodes by name similarity.
            dry_run: The repairs this analysis feeds report without editing.
            filter_meshes: Leave meshes out of the diff.
            filter_cameras: Leave every camera out (a host's own default
                cameras are always left out).
            filter_lights: Leave every light out.

        Returns:
            True if the analysis produced a result (:attr:`diff_result`).
        """
        self._drop_analysis()
        if not reference_path:
            self.logger.error("Please specify a reference scene path.")
            return False
        if not os.path.exists(reference_path):
            self.logger.error(f"Reference scene does not exist: {reference_path}")
            return False

        try:
            self.logger.progress(
                f"Analyzing hierarchy differences with: {os.path.basename(reference_path)}"
            )
            reference = self._hold(reference_path)
            if reference is None:
                self.logger.error("Nothing to compare: the reference did not load")
                return False
            self.hierarchy_sync, self.diff_result = self.HOST.compare(
                reference,
                fuzzy_matching=fuzzy_matching,
                dry_run=dry_run,
                filter_meshes=filter_meshes,
                filter_cameras=filter_cameras,
                filter_lights=filter_lights,
            )
        except Exception as e:
            self.logger.error(f"Error during hierarchy analysis: {e}")
            self.diff_result = None
            return False
        if not self.diff_result:
            self.logger.warning("Analysis returned no results")
        return bool(self.diff_result)

    def _drop_analysis(self) -> None:
        """Forget the last analysis; the reference stays held."""
        self.hierarchy_sync = None
        self.diff_result = None

    def clear_analysis(self) -> None:
        """Drop the last analysis and release the reference."""
        self._drop_analysis()
        self.release_reference()
        self.logger.debug("Analysis cache cleared")

    # ------------------------------------------------------------------ edits
    def repair(
        self,
        differences: Optional[Dict[str, list]] = None,
        create_stubs: bool = True,
        quarantine_extras: bool = True,
        quarantine_group: str = "_QUARANTINE",
        skip_animated: bool = True,
        fix_reparented: bool = True,
        fix_fuzzy_renames: bool = True,
        dry_run: bool = True,
    ) -> bool:
        """Repair the scene toward the reference, from the last analysis.

        Renames run first (a renamed parent makes its children resolvable, so a
        stub never claims the name and is never numbered), then stubs, then
        reparents (before quarantine: quarantining an extra parent moves its
        subtree and would strand a reparented child inside it), then
        quarantine. A live run is one undo step, and it leaves the analysis
        stale, so it drops it. The reference stays held: where it is in the
        scene, taking it out would be an undo step on top, and loading it again
        can empty the host's undo queue.

        Parameters:
            differences: The differences to repair -- the panel's, its ignored
                paths left out; defaults to the whole :attr:`diff_result`.
            create_stubs: Create empty placeholders for missing nodes.
            quarantine_extras: Move extra nodes under *quarantine_group*.
            quarantine_group: The quarantine group's name.
            skip_animated: Leave a node whose motion would change.
            fix_reparented: Move reparented nodes to their reference parent.
            fix_fuzzy_renames: Rename fuzzy-matched nodes to their reference names.
            dry_run: Report what would change, without changing it.

        Returns:
            True if anything was (or, dry, would be) repaired.
        """
        engine = self.hierarchy_sync
        if not engine or not self.diff_result:
            self.logger.error("Please run a diff analysis first.")
            return False

        source = differences if differences is not None else self.diff_result
        effective = {
            key: list(source.get(key, []))
            for key in ("missing", "extra", "reparented", "fuzzy_matches")
        }

        def edit() -> Dict[str, list]:
            """What each repair changed, by its word; the idle ones left out."""
            done: Dict[str, list] = {}
            fuzzy = effective["fuzzy_matches"]
            if fix_fuzzy_renames and fuzzy:
                self.logger.progress(f"Renaming {len(fuzzy)} fuzzy-matched items...")
                done["renamed"] = engine.fix_fuzzy_renames(
                    fuzzy, skip_animated=skip_animated
                )
                if done["renamed"]:
                    self._prune_resolved_by_renames(effective)
            missing = effective["missing"]
            if create_stubs and missing:
                self.logger.progress(f"Creating stubs for {len(missing)} missing items...")
                done["stubs"] = engine.create_stubs(missing)
            reparented = effective["reparented"]
            if fix_reparented and reparented:
                self.logger.progress(f"Fixing {len(reparented)} reparented items...")
                done["reparented"] = engine.fix_reparented(
                    reparented, skip_animated=skip_animated
                )
            extra = effective["extra"]
            if quarantine_extras and extra:
                self.logger.progress(f"Quarantining {len(extra)} extra items...")
                done["quarantined"] = engine.quarantine_extras(
                    group=quarantine_group, paths=extra, skip_animated=skip_animated
                )
            return {word: items for word, items in done.items() if items}

        analysis_dry_run, engine.dry_run = engine.dry_run, dry_run
        try:
            repaired = (
                edit()
                if dry_run
                else self.HOST.one_undo("Hierarchy Sync: Repair Hierarchies", edit)
            )
        finally:
            engine.dry_run = analysis_dry_run

        if not repaired:
            self.logger.notice("No repairs needed or no applicable items found.")
            return False
        mode = "DRY-RUN" if dry_run else "APPLIED"
        counts = ", ".join(f"{word}: {len(items)}" for word, items in repaired.items())
        self.logger.result(f"[{mode}] Repairs — {counts}")
        if not dry_run:
            self._drop_analysis()
        return True

    @staticmethod
    def _prune_resolved_by_renames(effective: Dict[str, list]) -> None:
        """Drop the extras and missing nodes a fuzzy rename resolved: the
        renamed parents' children now sit under the right name."""
        for key, name in (("extra", "current_name"), ("missing", "target_name")):
            renamed = tuple(
                match[name] + "|"
                for match in effective["fuzzy_matches"]
                if match.get(name)
            )
            effective[key] = [p for p in effective[key] if not p.startswith(renamed)]

    def pull(
        self,
        targets: Sequence[str],
        reference_path: str,
        fuzzy_matching: bool = True,
        dry_run: bool = True,
        pull_children: bool = False,
        pull_mode: str = "Add to Scene",
    ) -> _PullReport:
        """Bring reference nodes into the current scene.

        A live run is one undo step, and it leaves the analysis stale, so it
        drops it; the reference stays held, as after a :meth:`repair`.

        Parameters:
            targets: The reference nodes to pull, each by its full path in the
                reference (the host session's ``node_path``): the node there
                and no other, or no match. A host may take a bare name too, for
                every node that has it.
            reference_path: The reference file.
            fuzzy_matching: Match a bare name by similarity when no node has
                it; a path has no use for it.
            dry_run: Report what would be pulled, without pulling it.
            pull_children: Pull each target's whole subtree.
            pull_mode: ``"Add to Scene"`` (beside a node of the same name) or
                ``"Merge Hierarchies"`` (replace the node already at the
                target's path; what hangs under it and the reference has not
                stays, what else it has of its own the new one takes on, and one
                with something to lose, such as animation, is left as it is).

        Returns:
            What came of it, true if anything was (or, dry, would be) pulled:
            ``pulled``, the path in the reference of each object that was, with
            *pull_children* of each hierarchy's root alone; ``left``, why each
            other target was not, by its path there.
        """
        targets = [t for t in dict.fromkeys(targets) if t]
        if not targets:
            self.logger.error("No objects specified for pulling.")
            return _PullReport([], {})
        if not reference_path or not os.path.exists(reference_path):
            self.logger.error("Please specify a valid reference scene path.")
            return _PullReport([], dict.fromkeys(targets, "there is no reference file"))
        try:
            reference = self._hold(reference_path)
            if reference is None:
                self.logger.error("Nothing to pull from: the reference did not load")
                return _PullReport([], dict.fromkeys(targets, "the reference did not load"))
            report = _PullReport(
                *self.HOST.pull(
                    reference,
                    targets,
                    reference_path,
                    fuzzy_matching=fuzzy_matching,
                    dry_run=dry_run,
                    pull_children=pull_children,
                    pull_mode=pull_mode,
                )
            )
        except Exception as e:
            self.logger.error(f"Error pulling objects: {e}")
            return _PullReport([], dict.fromkeys(targets, str(e)))
        self._log_pull(report, dry_run)
        if report and not dry_run:
            self._drop_analysis()
        return report

    def _log_pull(self, report: _PullReport, dry_run: bool) -> None:
        """Log what was pulled and what was left out, a group of each."""
        left = [f"{path}: {why}" for path, why in report.left.items()]
        for level, done, planned, items in (
            ("info", "Pulled", "Would pull", report.pulled),
            ("warning" if report else "error", "Left out", "Would leave out", left),
        ):
            # A group is a raw record, which no level holds back.
            if items and self.logger.isEnabledFor(getattr(logging, level.upper())):
                said = f"[DRY-RUN] {planned}" if dry_run else done
                self.log_group(f"{said} ({len(items)})", items, level=level)
